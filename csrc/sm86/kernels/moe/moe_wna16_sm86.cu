// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM86 WNA16 MoE forward (W4A16 AWQ_QPN, g32, FP16 zero-points).
//
// Two execution paths:
//   * T <= kFusedMaxTokens: one block per (token, top_k) pair, dequant on the
//     fly from the SM86 AWQ_QPN layout; no host sync (CUDA-Graph capturable).
//     Per-slot partials reduce in fixed k order -> deterministic.
//   * T > kFusedMaxTokens (eager prefill only): device-grouped experts using
//     the existing dense onecat_gemm_wna16 kernel per active expert.
// STRICT HYGIENE: Zero Torch / Python. Zero env lookups. lmem == 0.

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"

#include "kernels/common/core_common.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::moe_gated_act_f32;
using onecat::sm70::resolve_device;

constexpr int kFusedBlockThreads = 256;
constexpr int kFusedMaxTokens = 64;

__device__ __forceinline__ size_t qpn_word_index(int row, int kc, int k_chunks,
                                                 int n_rows) {
  const int tile = row >> 5;
  const int rl = row & 31;
  const int full_tiles = n_rows >> 5;
  if (tile < full_tiles) {
    return (static_cast<size_t>(tile) * k_chunks + kc) * 32u + rl;
  }
  const int rem = n_rows - full_tiles * 32;
  return static_cast<size_t>(full_tiles) * k_chunks * 32u +
         static_cast<size_t>(kc) * rem + rl;
}

constexpr int kFusedTileBlockThreads = 128;  // 4 warps = 4 QPN 32-row tiles
constexpr int kFusedTileWarps = 4;

__device__ __forceinline__ unsigned grid_ceil(size_t total, unsigned threads) {
  return static_cast<unsigned>((total + threads - 1u) / threads);
}

template <bool HAS_ZP>
__global__ __launch_bounds__(kFusedTileBlockThreads, 4) void moe_wna16_fused_w13_sm86_kernel(
    const half* __restrict__ x, const uint32_t* __restrict__ w13_q,
    const half* __restrict__ w13_sc, const half* __restrict__ w13_qz,
    const int32_t* __restrict__ ids, half* __restrict__ raw_gu, int T, int top_k,
    int num_experts, int hidden, int inter, int eff_group) {
  const int tk = static_cast<int>(blockIdx.x);
  const int t = tk / top_k;
  if (t >= T) return;
  const int e = ids[tk];
  if (e < 0 || e >= num_experts) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tile = static_cast<int>(blockIdx.y) * kFusedTileWarps + warp;
  const int n13 = 2 * inter;
  const int tiles13 = (n13 + 31) >> 5;
  if (tile >= tiles13) return;
  const int row = (tile << 5) + lane;
  if (row >= n13) return;
  const int ng13 = hidden / eff_group;
  const int cpg = eff_group >> 3;
  const int k13_chunks = hidden >> 3;
  const int full13 = n13 >> 5;
  const bool full = tile < full13;
  const int rem = n13 - (full13 << 5);
  const size_t tile_base = full ? static_cast<size_t>(tile) * k13_chunks * 32u
                                : static_cast<size_t>(full13) * k13_chunks * 32u;
  const uint32_t* q13 =
      w13_q + static_cast<size_t>(e) * (static_cast<size_t>(n13) * k13_chunks);
  const half* sc13 = w13_sc + static_cast<size_t>(e) * ng13 * n13;
  const half* qz13 = HAS_ZP
                         ? (w13_qz + static_cast<size_t>(e) * ng13 * n13)
                         : nullptr;
  const half* xr = x + static_cast<size_t>(t) * hidden;
  float acc = 0.0f;
  for (int g = 0; g < ng13; ++g) {
    const float sc = __half2float(__ldg(sc13 + static_cast<size_t>(g) * n13 + row));
    const float zp = HAS_ZP
                         ? __half2float(__ldg(qz13 + static_cast<size_t>(g) * n13 + row))
                         : 8.0f;
    float dg = 0.0f;
    for (int sub = 0; sub < cpg; ++sub) {
      const int kc = g * cpg + sub;
      const size_t wi = full ? tile_base + static_cast<size_t>(kc) * 32u + lane
                             : tile_base + static_cast<size_t>(kc) * rem + lane;
      const uint32_t w = __ldg(q13 + wi);
      const int k0 = kc * 8;
      float d = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float q = static_cast<float>((w >> (4 * j)) & 0xFu);
        d = fmaf(q - zp, __half2float(__ldg(xr + k0 + j)), d);
      }
      dg += d;
    }
    acc = fmaf(dg, sc, acc);
  }
  raw_gu[static_cast<size_t>(tk) * n13 + row] = __float2half_rn(acc);
}

__global__ void moe_wna16_fused_silu_sm86_kernel(
    const half* __restrict__ raw, half* __restrict__ act, int entries, int inter,
    float limit, int32_t activation) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(entries) * inter) return;
  const int tk = static_cast<int>(idx / inter);
  const int i = static_cast<int>(idx % inter);
  float g = __half2float(raw[static_cast<size_t>(tk) * 2 * inter + i]);
  float u = __half2float(raw[static_cast<size_t>(tk) * 2 * inter + inter + i]);
  apply_swiglu_limit(g, u, limit);
  act[idx] = __float2half_rn(moe_gated_act_f32(g, u, activation));
}

template <bool HAS_ZP>
__global__ __launch_bounds__(kFusedTileBlockThreads, 4) void moe_wna16_fused_w2_sm86_kernel(
    const half* __restrict__ act, const uint32_t* __restrict__ w2_q,
    const half* __restrict__ w2_sc, const half* __restrict__ w2_qz,
    const int32_t* __restrict__ ids, const float* __restrict__ wts,
    const float* __restrict__ per_expert, float* __restrict__ partial, int T,
    int top_k, int num_experts, int hidden, int inter, int eff_group) {
  const int tk = static_cast<int>(blockIdx.x);
  const int t = tk / top_k;
  if (t >= T) return;
  const int e = ids[tk];
  if (e < 0 || e >= num_experts) {
    return;
  }
  const float pscale = (per_expert != nullptr) ? per_expert[e] : 1.0f;
  const float wgt = wts[tk] * pscale;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tile = static_cast<int>(blockIdx.y) * kFusedTileWarps + warp;
  const int n2 = hidden;
  const int tiles2 = (n2 + 31) >> 5;
  if (tile >= tiles2) return;
  const int row = (tile << 5) + lane;
  if (row >= n2) return;
  const int ng2 = inter / eff_group;
  const int cpg = eff_group >> 3;
  const int k2_chunks = inter >> 3;
  const int full2 = n2 >> 5;
  const bool full = tile < full2;
  const int rem = n2 - (full2 << 5);
  const size_t tile_base = full ? static_cast<size_t>(tile) * k2_chunks * 32u
                                : static_cast<size_t>(full2) * k2_chunks * 32u;
  const uint32_t* q2 =
      w2_q + static_cast<size_t>(e) * (static_cast<size_t>(n2) * k2_chunks);
  const half* sc2 = w2_sc + static_cast<size_t>(e) * ng2 * n2;
  const half* qz2 = HAS_ZP
                        ? (w2_qz + static_cast<size_t>(e) * ng2 * n2)
                        : nullptr;
  const half* ar = act + static_cast<size_t>(tk) * inter;
  float acc = 0.0f;
  for (int g = 0; g < ng2; ++g) {
    const float sc = __half2float(__ldg(sc2 + static_cast<size_t>(g) * n2 + row));
    const float zp = HAS_ZP
                         ? __half2float(__ldg(qz2 + static_cast<size_t>(g) * n2 + row))
                         : 8.0f;
    float dg = 0.0f;
    for (int sub = 0; sub < cpg; ++sub) {
      const int kc = g * cpg + sub;
      const size_t wi = full ? tile_base + static_cast<size_t>(kc) * 32u + lane
                             : tile_base + static_cast<size_t>(kc) * rem + lane;
      const uint32_t w = __ldg(q2 + wi);
      const int k0 = kc * 8;
      float d = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float q = static_cast<float>((w >> (4 * j)) & 0xFu);
        d = fmaf(q - zp, __half2float(__ldg(ar + k0 + j)), d);
      }
      dg += d;
    }
    acc = fmaf(dg, sc, acc);
  }
  partial[static_cast<size_t>(tk) * hidden + row] = wgt * acc;
}

// Zero partial rows for invalid expert slots (T > 0 and expert id out of range).
__global__ void moe_wna16_zero_invalid_sm86_kernel(
    const int32_t* __restrict__ ids, float* __restrict__ partial, int T, int top_k,
    int num_experts, int hidden) {
  const int tk = static_cast<int>(blockIdx.x);
  const int t = tk / top_k;
  if (t >= T) return;
  const int e = ids[tk];
  if (e >= 0 && e < num_experts) return;
  for (int r = static_cast<int>(threadIdx.x); r < hidden; r += blockDim.x) {
    partial[static_cast<size_t>(tk) * hidden + r] = 0.0f;
  }
}

__global__ void moe_wna16_reduce_partial_sm86_kernel(
    const float* __restrict__ partial, half* __restrict__ out, int T,
    int top_k, int hidden) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(T) * hidden;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx % hidden);
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    acc += partial[(static_cast<size_t>(t) * top_k + k) * hidden + c];
  }
  out[idx] = __float2half_rn(acc);
}

// ---- Eager grouped-prefill helpers ----

__global__ void moe_wna16_count_sm86_kernel(const int32_t* __restrict__ ids,
                                            int entries, int num_experts,
                                            int* __restrict__ counts) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= entries) return;
  const int e = ids[idx];
  if (e >= 0 && e < num_experts) atomicAdd(counts + e, 1);
}

__global__ void moe_wna16_fill_sm86_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ wts, int entries,
    int top_k, int num_experts, int* __restrict__ cursor,
    int* __restrict__ sorted_tok, float* __restrict__ sorted_w) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= entries) return;
  const int e = ids[idx];
  if (e >= 0 && e < num_experts) {
    const int pos = atomicAdd(cursor + e, 1);
    sorted_tok[pos] = idx / top_k;
    sorted_w[pos] = wts[idx];
  }
}

__global__ void moe_wna16_gather_x_sm86_kernel(
    const half* __restrict__ x, const int* __restrict__ tok_idx,
    half* __restrict__ dst, int m, int hidden) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m) * hidden) return;
  const int r = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx % hidden);
  dst[idx] = x[static_cast<size_t>(tok_idx[r]) * hidden + c];
}

__global__ void moe_wna16_silu_sm86_kernel(const half* __restrict__ raw,
                                           half* __restrict__ act, int m,
                                           int inter, float limit,
                                           int32_t activation) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m) * inter) return;
  const int r = static_cast<int>(idx / inter);
  const int c = static_cast<int>(idx % inter);
  float g = __half2float(raw[static_cast<size_t>(r) * 2 * inter + c]);
  float u = __half2float(raw[static_cast<size_t>(r) * 2 * inter + inter + c]);
  apply_swiglu_limit(g, u, limit);
  act[idx] = __float2half_rn(moe_gated_act_f32(g, u, activation));
}

__global__ void moe_wna16_scatter_sm86_kernel(
    const half* __restrict__ y, const int* __restrict__ tok_idx,
    const float* __restrict__ wrow, float* __restrict__ accum, int m,
    int hidden, float scale) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(m) * hidden) return;
  const int r = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx % hidden);
  accum[static_cast<size_t>(tok_idx[r]) * hidden + c] +=
      wrow[r] * scale * __half2float(y[idx]);
}

__global__ void moe_wna16_cast_half_sm86_kernel(const float* __restrict__ src,
                                                half* __restrict__ dst,
                                                size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half_rn(src[idx]);
}

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }
inline unsigned grid_for(size_t total, int threads) {
  return static_cast<unsigned>((total + threads - 1) / threads);
}

struct GroupedWsOffsets {
  size_t counts, offsets, cursor, sorted_tok, sorted_w;
  size_t accum, buf_x, buf_raw, buf_act, buf_y, gemm_ws;
  size_t gemm_ws_bytes, total_bytes;
};

struct GroupedWs {
  int* counts;
  int* offsets;
  int* cursor;
  int* sorted_tok;
  float* sorted_w;
  float* accum;
  half* buf_x;
  half* buf_raw;
  half* buf_act;
  half* buf_y;
  void* gemm_ws;
  size_t gemm_ws_bytes;
  size_t total_bytes;
};

inline GroupedWsOffsets layout_grouped_ws(int T, int top_k, int E, int H, int I) {
  GroupedWsOffsets o{};
  size_t cur = 0;
  auto rel = [&](size_t bytes) -> size_t {
    cur = align256(cur);
    const size_t r = cur;
    cur += bytes;
    return r;
  };
  o.counts = rel(static_cast<size_t>(E) * sizeof(int));
  o.offsets = rel(static_cast<size_t>(E + 1) * sizeof(int));
  o.cursor = rel(static_cast<size_t>(E) * sizeof(int));
  o.sorted_tok = rel(static_cast<size_t>(T) * top_k * sizeof(int));
  o.sorted_w = rel(static_cast<size_t>(T) * top_k * sizeof(float));
  o.accum = rel(static_cast<size_t>(T) * H * sizeof(float));
  o.buf_x = rel(static_cast<size_t>(T) * H * sizeof(half));
  o.buf_raw = rel(static_cast<size_t>(T) * 2 * I * sizeof(half));
  o.buf_act = rel(static_cast<size_t>(T) * I * sizeof(half));
  o.buf_y = rel(static_cast<size_t>(T) * H * sizeof(half));
  const size_t n13 = static_cast<size_t>(2 * I) * H;
  const size_t n2 = static_cast<size_t>(H) * I;
  o.gemm_ws_bytes = align256(std::max(n13, n2) * sizeof(half));
  o.gemm_ws = rel(o.gemm_ws_bytes);
  o.total_bytes = align256(cur);
  return o;
}

inline GroupedWs rebase_grouped_ws(const GroupedWsOffsets& o, void* base) {
  auto* b = static_cast<unsigned char*>(base);
  GroupedWs w{};
  w.counts = reinterpret_cast<int*>(b + o.counts);
  w.offsets = reinterpret_cast<int*>(b + o.offsets);
  w.cursor = reinterpret_cast<int*>(b + o.cursor);
  w.sorted_tok = reinterpret_cast<int*>(b + o.sorted_tok);
  w.sorted_w = reinterpret_cast<float*>(b + o.sorted_w);
  w.accum = reinterpret_cast<float*>(b + o.accum);
  w.buf_x = reinterpret_cast<half*>(b + o.buf_x);
  w.buf_raw = reinterpret_cast<half*>(b + o.buf_raw);
  w.buf_act = reinterpret_cast<half*>(b + o.buf_act);
  w.buf_y = reinterpret_cast<half*>(b + o.buf_y);
  w.gemm_ws = static_cast<void*>(b + o.gemm_ws);
  w.gemm_ws_bytes = o.gemm_ws_bytes;
  w.total_bytes = o.total_bytes;
  return w;
}

OnecatStatus run_grouped_sm86(OnecatSession sess, const OnecatMoeWna16Desc* desc,
                              OnecatStream stream, cudaStream_t cu_stream, int T,
                              int top_k, int E, int H, int I, int eff_group,
                              size_t w13_q_stride, size_t w13_sc_stride,
                              size_t w2_q_stride, size_t w2_sc_stride) {
  const int entries = T * top_k;
  const GroupedWsOffsets wo = layout_grouped_ws(T, top_k, E, H, I);
  void* ws_base = desc->workspace;
  bool alloc_tmp = false;
  if (ws_base == nullptr || desc->workspace_bytes < wo.total_bytes) {
    void* tmp = nullptr;
    const cudaError_t e = cudaMalloc(&tmp, wo.total_bytes);
    if (e != cudaSuccess) return onecat::detail::check_cuda(e, "moe_wna16_grouped ws");
    ws_base = tmp;
    alloc_tmp = true;
  }
  const GroupedWs ws = rebase_grouped_ws(wo, ws_base);
  auto cleanup = [&]() -> OnecatStatus {
    if (alloc_tmp) {
      cudaStreamSynchronize(cu_stream);
      cudaFree(ws_base);
    }
    return ONECAT_OK;
  };

  cudaError_t ce = cudaMemsetAsync(ws.counts, 0, static_cast<size_t>(E) * sizeof(int),
                                   cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 counts memset");
  ce = cudaMemsetAsync(ws.accum, 0, static_cast<size_t>(T) * H * sizeof(float),
                       cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 accum memset");

  moe_wna16_count_sm86_kernel<<<grid_for(static_cast<size_t>(entries), 256), 256, 0,
                                cu_stream>>>(desc->expert_ids, entries, E, ws.counts);
  OnecatStatus st = check_kernel_launch("moe_wna16_count_sm86");
  if (st != ONECAT_OK) return st;

  std::vector<int> h_counts(static_cast<size_t>(E), 0);
  std::vector<int> h_cursor(static_cast<size_t>(E), 0);
  ce = cudaMemcpyAsync(h_counts.data(), ws.counts, static_cast<size_t>(E) * sizeof(int),
                       cudaMemcpyDeviceToHost, cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 counts d2h");
  ce = cudaStreamSynchronize(cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 counts sync");

  std::vector<int> h_offsets(static_cast<size_t>(E) + 1, 0);
  for (int e = 0; e < E; ++e) {
    h_offsets[e + 1] = h_offsets[e] + h_counts[e];
    h_cursor[e] = h_offsets[e];
  }
  ce = cudaMemcpyAsync(ws.offsets, h_offsets.data(),
                       (static_cast<size_t>(E) + 1) * sizeof(int),
                       cudaMemcpyHostToDevice, cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 offsets h2d");
  ce = cudaMemcpyAsync(ws.cursor, h_cursor.data(), static_cast<size_t>(E) * sizeof(int),
                       cudaMemcpyHostToDevice, cu_stream);
  if (ce != cudaSuccess) return onecat::detail::check_cuda(ce, "moe_wna16 cursor h2d");

  moe_wna16_fill_sm86_kernel<<<grid_for(static_cast<size_t>(entries), 256), 256, 0,
                               cu_stream>>>(desc->expert_ids, desc->expert_weights,
                                            entries, top_k, E, ws.cursor, ws.sorted_tok,
                                            ws.sorted_w);
  st = check_kernel_launch("moe_wna16_fill_sm86");
  if (st != ONECAT_OK) return st;

  const int n13 = 2 * I;
  for (int e = 0; e < E; ++e) {
    const int m = h_counts[e];
    if (m <= 0) continue;
    const int off = h_offsets[e];
    const int* tok_e = ws.sorted_tok + off;
    const float* w_e = ws.sorted_w + off;

    moe_wna16_gather_x_sm86_kernel<<<grid_for(static_cast<size_t>(m) * H, 256), 256,
                                     0, cu_stream>>>(
        static_cast<const half*>(desc->hidden_states), tok_e, ws.buf_x, m, H);
    st = check_kernel_launch("moe_wna16_gather_x_sm86");
    if (st != ONECAT_OK) return st;

    OnecatGemmWna16Desc g13{};
    g13.input = ws.buf_x;
    g13.qweight = static_cast<const uint8_t*>(desc->w13_qweight) +
                  static_cast<size_t>(e) * w13_q_stride;
    g13.scales = static_cast<const uint8_t*>(desc->w13_scales) +
                 static_cast<size_t>(e) * w13_sc_stride;
    g13.qzeros = desc->w13_qzeros ? static_cast<const uint8_t*>(desc->w13_qzeros) +
                                        static_cast<size_t>(e) * w13_sc_stride
                                  : nullptr;
    g13.bias = nullptr;
    g13.output = ws.buf_raw;
    g13.workspace = ws.gemm_ws;
    g13.workspace_bytes = ws.gemm_ws_bytes;
    g13.m = m;
    g13.n = n13;
    g13.k = H;
    g13.bits = desc->bits;
    g13.group_size = desc->group_size;
    g13.has_zero_point = desc->has_zero_point;
    g13.zeros_are_fp16 = desc->zeros_are_fp16;
    g13.fuse_silu_mul = false;
    g13.layout = desc->layout;
    st = onecat_gemm_wna16(sess, &g13, stream);
    if (st != ONECAT_OK) return st;

    moe_wna16_silu_sm86_kernel<<<grid_for(static_cast<size_t>(m) * I, 256), 256, 0,
                                  cu_stream>>>(ws.buf_raw, ws.buf_act, m, I,
                                               desc->swiglu_limit, desc->activation);
    st = check_kernel_launch("moe_wna16_silu_sm86");
    if (st != ONECAT_OK) return st;

    OnecatGemmWna16Desc g2{};
    g2.input = ws.buf_act;
    g2.qweight = static_cast<const uint8_t*>(desc->w2_qweight) +
                 static_cast<size_t>(e) * w2_q_stride;
    g2.scales = static_cast<const uint8_t*>(desc->w2_scales) +
                static_cast<size_t>(e) * w2_sc_stride;
    g2.qzeros = desc->w2_qzeros ? static_cast<const uint8_t*>(desc->w2_qzeros) +
                                      static_cast<size_t>(e) * w2_sc_stride
                                : nullptr;
    g2.bias = nullptr;
    g2.output = ws.buf_y;
    g2.workspace = ws.gemm_ws;
    g2.workspace_bytes = ws.gemm_ws_bytes;
    g2.m = m;
    g2.n = H;
    g2.k = I;
    g2.bits = desc->bits;
    g2.group_size = desc->group_size;
    g2.has_zero_point = desc->has_zero_point;
    g2.zeros_are_fp16 = desc->zeros_are_fp16;
    g2.fuse_silu_mul = false;
    g2.layout = desc->layout;
    st = onecat_gemm_wna16(sess, &g2, stream);
    if (st != ONECAT_OK) return st;

    const float scale =
        (desc->per_expert_scale != nullptr) ? desc->per_expert_scale[e] : 1.0f;
    moe_wna16_scatter_sm86_kernel<<<grid_for(static_cast<size_t>(m) * H, 256), 256, 0,
                                     cu_stream>>>(ws.buf_y, tok_e, w_e, ws.accum, m, H,
                                                  scale);
    st = check_kernel_launch("moe_wna16_scatter_sm86");
    if (st != ONECAT_OK) return st;
  }

  moe_wna16_cast_half_sm86_kernel<<<grid_for(static_cast<size_t>(T) * H, 256), 256, 0,
                                    cu_stream>>>(ws.accum,
                                                 static_cast<half*>(desc->output),
                                                 static_cast<size_t>(T) * H);
  st = check_kernel_launch("moe_wna16_cast_half_sm86");
  if (st != ONECAT_OK) return st;
  return cleanup();
}

}  // namespace

extern "C" OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                                 const OnecatMoeWna16Desc* desc,
                                                 OnecatStream stream) {
  if (!desc || desc->num_tokens < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->hidden_states || !desc->w13_qweight || !desc->w13_scales ||
      !desc->w2_qweight || !desc->w2_scales || !desc->expert_ids ||
      !desc->expert_weights || !desc->output) {
    onecat::detail::set_last_error("onecat_moe_wna16_forward: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int T = desc->num_tokens;
  const int top_k = desc->top_k;
  const int E = desc->num_experts;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const int bits = desc->bits;
  if (T <= 0 || top_k <= 0 || E <= 0 || H <= 0 || I <= 0 || bits != 4 ||
      desc->layout != ONECAT_LAYOUT_AWQ_QPN ||
      (desc->activation != ONECAT_MOE_ACT_SWIGLU &&
       desc->activation != ONECAT_MOE_ACT_GEGLU)) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward(sm86): supports W4A16 AWQ_QPN SwiGLU/GeGLU only");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->has_zero_point &&
      (!desc->zeros_are_fp16 || !desc->w13_qzeros || !desc->w2_qzeros)) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward(sm86): requires FP16 zero-points");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int eff_group = (desc->group_size <= 0) ? H : desc->group_size;
  if (eff_group <= 0 || (eff_group % 8) != 0 || (H % 8) != 0 || (I % 8) != 0 ||
      (H % eff_group) != 0 || (I % eff_group) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_wna16_forward(sm86): unaligned K/group dimensions");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice dg(resolve_device(sess, stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(dg.err, "onecat_moe_wna16_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const size_t n13 = static_cast<size_t>(2 * I);
  const size_t w13_q_stride = n13 * H / 2;
  const size_t w13_sc_stride = (static_cast<size_t>(H) / eff_group) * n13 * 2;
  const size_t w2_q_stride = static_cast<size_t>(H) * I / 2;
  const size_t w2_sc_stride = (static_cast<size_t>(I) / eff_group) * H * 2;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) {
    cap = cudaStreamCaptureStatusNone;
  }
  const bool capturing = cap != cudaStreamCaptureStatusNone;

  if (T > kFusedMaxTokens && !capturing) {
    return run_grouped_sm86(sess, desc, stream, cu_stream, T, top_k, E, H, I, eff_group,
                            w13_q_stride, w13_sc_stride, w2_q_stride, w2_sc_stride);
  }

  const int entries = T * top_k;
  const size_t raw_bytes = static_cast<size_t>(entries) * 2 * I * sizeof(half);
  const size_t act_bytes = static_cast<size_t>(entries) * I * sizeof(half);
  const size_t partial_bytes = static_cast<size_t>(entries) * H * sizeof(float);
  const size_t need = align256(raw_bytes) + align256(act_bytes) +
                      align256(partial_bytes);
  void* base = desc->workspace;
  bool alloc_tmp = false;
  if (base == nullptr || desc->workspace_bytes < need) {
    if (capturing) {
      onecat::detail::set_last_error(
          "onecat_moe_wna16_forward(sm86): workspace too small for fused partials");
      return ONECAT_ERR_INVALID_ARG;
    }
    void* tmp = nullptr;
    const cudaError_t e = cudaMalloc(&tmp, need);
    if (e != cudaSuccess) {
      return onecat::detail::check_cuda(e, "moe_wna16_fused ws");
    }
    base = tmp;
    alloc_tmp = true;
  }
  unsigned char* bp = static_cast<unsigned char*>(base);
  half* raw_gu = reinterpret_cast<half*>(bp);
  half* act = reinterpret_cast<half*>(bp + align256(raw_bytes));
  float* partial = reinterpret_cast<float*>(bp + align256(raw_bytes) +
                                            align256(act_bytes));
  const int tiles13 = (2 * I + 31) >> 5;
  const int tiles2 = (H + 31) >> 5;
  const dim3 grid13(static_cast<unsigned>(entries),
                    static_cast<unsigned>((tiles13 + kFusedTileWarps - 1) /
                                          kFusedTileWarps));
  const dim3 grid2(static_cast<unsigned>(entries),
                   static_cast<unsigned>((tiles2 + kFusedTileWarps - 1) /
                                         kFusedTileWarps));
  if (desc->has_zero_point) {
    moe_wna16_fused_w13_sm86_kernel<true><<<grid13, kFusedTileBlockThreads, 0,
                                            cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint32_t*>(desc->w13_qweight),
        static_cast<const half*>(desc->w13_scales),
        static_cast<const half*>(desc->w13_qzeros), desc->expert_ids, raw_gu, T,
        top_k, E, H, I, eff_group);
  } else {
    moe_wna16_fused_w13_sm86_kernel<false><<<grid13, kFusedTileBlockThreads, 0,
                                             cu_stream>>>(
        static_cast<const half*>(desc->hidden_states),
        static_cast<const uint32_t*>(desc->w13_qweight),
        static_cast<const half*>(desc->w13_scales), nullptr, desc->expert_ids,
        raw_gu, T, top_k, E, H, I, eff_group);
  }
  OnecatStatus st = check_kernel_launch("moe_wna16_fused_w13_sm86");
  if (st == ONECAT_OK) {
    moe_wna16_fused_silu_sm86_kernel<<<grid_for(static_cast<size_t>(entries) * I, 256),
                                       256, 0, cu_stream>>>(
        raw_gu, act, entries, I, desc->swiglu_limit, desc->activation);
    st = check_kernel_launch("moe_wna16_fused_silu_sm86");
  }
  if (st == ONECAT_OK) {
    if (desc->has_zero_point) {
      moe_wna16_fused_w2_sm86_kernel<true><<<grid2, kFusedTileBlockThreads, 0,
                                             cu_stream>>>(
          act, static_cast<const uint32_t*>(desc->w2_qweight),
          static_cast<const half*>(desc->w2_scales),
          static_cast<const half*>(desc->w2_qzeros), desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, partial, T, top_k, E, H,
          I, eff_group);
    } else {
      moe_wna16_fused_w2_sm86_kernel<false><<<grid2, kFusedTileBlockThreads, 0,
                                              cu_stream>>>(
          act, static_cast<const uint32_t*>(desc->w2_qweight),
          static_cast<const half*>(desc->w2_scales), nullptr, desc->expert_ids,
          desc->expert_weights, desc->per_expert_scale, partial, T, top_k, E, H,
          I, eff_group);
    }
    st = check_kernel_launch("moe_wna16_fused_w2_sm86");
  }
  if (st == ONECAT_OK) {
    moe_wna16_zero_invalid_sm86_kernel<<<static_cast<unsigned>(entries), 256, 0,
                                         cu_stream>>>(desc->expert_ids, partial, T,
                                                      top_k, E, H);
    st = check_kernel_launch("moe_wna16_zero_invalid_sm86");
  }
  if (st == ONECAT_OK) {
    moe_wna16_reduce_partial_sm86_kernel<<<grid_for(static_cast<size_t>(T) * H, 256),
                                           256, 0, cu_stream>>>(
        partial, static_cast<half*>(desc->output), T, top_k, H);
    st = check_kernel_launch("moe_wna16_reduce_partial_sm86");
  }
  if (alloc_tmp) {
    cudaStreamSynchronize(cu_stream);
    cudaFree(partial);
  }
  return st;
}
