// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash Rank Runner (Pure Safe Rust, Zero Unsafe, Zero Production Panics).

mod attn_mla;
mod dfly;
mod dfly_layer;
mod dfly_weights;
mod engram;
mod forward;
mod mlp_moe;
mod types;
mod weights;

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};
use onecat_plan::{Hy4FlashConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::{
    LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig, UnifiedLmHead,
    resolve_max_batch,
};
use crate::inkling2::swa_ring::SwaRingManager;
use crate::{
    ForwardOutcome, GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepCancelContext,
    StepInput,
};

use self::dfly_weights::Hy4DflyState;
use self::engram::Hy4EngramChannel;
use self::types::{Hy4IhcWeights, Hy4LayerWeights, Hy4Scratch, SparseKvStorage};
use self::weights::resolve_hy4_weights;

pub(super) const IDX_SCORE_TILE: usize = 256;

pub struct HyV4FlashRank {
    _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) start_layer: usize,
    pub(super) end_layer: usize,
    pub(super) total_layers: usize,
    pub(super) hy4: Hy4FlashConfig,
    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) moe_latent_dim: i32,
    pub(super) moe_routed_scale: f32,
    pub(super) rms_eps: f32,
    pub(super) block_size: i32,
    pub(super) mrope_section: [i32; 3],
    pub(super) usable_kv_blocks: usize,
    pub(super) dummy_kv_block: i32,
    pub(super) usable_state_slots: usize,
    pub(super) dummy_state_slot: i32,
    pub(super) num_prefix_state_slots: usize,
    pub(super) max_idx_groups: i32,
    pub(super) graph_max_kv_len: i32,

    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(self) hc_head: Hy4IhcWeights,
    pub(self) layers: Vec<Hy4LayerWeights>,

    pub(self) sparse_kv: SparseKvStorage,
    pub(super) swa_ring: Option<SwaRingManager>,
    pub(super) idx_caches: Vec<DeviceBuffer>,
    pub(super) idx_tail_rings: Vec<DeviceBuffer>,
    pub(super) idx_tail_pos_rings: Vec<DeviceBuffer>,

    pub(super) d_inv_freq_sparse: DeviceBuffer,
    pub(super) d_inv_freq_swa: DeviceBuffer,

    pub(self) engram_channels: Vec<Hy4EngramChannel>,
    pub(super) engram_d_raw: Vec<DeviceBuffer>,
    pub(super) engram_d_scales: Vec<DeviceBuffer>,
    pub(super) engram_d_owned: Vec<DeviceBuffer>,
    pub(super) engram_d_valid: Vec<DeviceBuffer>,

    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(self) scratch: Hy4Scratch,
    pub(super) d_pp_recv: DeviceBuffer,
    pub(super) d_pp_send: DeviceBuffer,
    pub(super) pp_recv_comm: Option<Comm>,
    pub(super) pp_send_comm: Option<Comm>,
    pub(super) pp_recv_peer: i32,
    pub(super) pp_send_peer: i32,
    pub(super) pp_stage: usize,
    pub(super) pp_size: usize,
    pub(self) dfly: Option<Hy4DflyState>,
    /// Engram lookback tails snapshot taken before Target Verify (all PP stages).
    pub(super) mtp_engram_snap: Vec<Vec<(usize, [i32; 2])>>,
    /// Per-sequence verify tokens `[last_accepted, draft_0..draft_{k-1}]` for sync rollback.
    pub(super) mtp_verify_tokens_snap: Vec<Vec<i32>>,
}

fn compute_inv_freq(rope_dim: usize, theta: f64) -> Vec<f32> {
    let half = rope_dim / 2;
    (0..half)
        .map(|i| (1.0f64 / theta.powf((2 * i) as f64 / (rope_dim as f64))) as f32)
        .collect()
}

impl HyV4FlashRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let hy4 = model_cfg
            .hy4
            .clone()
            .ok_or_else(|| anyhow::anyhow!("HyV4FlashRank requires ModelConfig::hy4"))?;
        let tp_size = plan.tp_size;
        let hidden_size = model_cfg.hidden_size as i32;
        let vocab_size = model_cfg.vocab_size as i32;
        let block_size = plan.block_size as i32;
        let ratio = hy4.compressed_indexer_ratio.max(1) as i32;
        if block_size <= 0 || block_size % ratio != 0 {
            bail!("Hy4 block_size={block_size} must be a positive multiple of ratio={ratio}");
        }

        let resolved = resolve_hy4_weights(&arena, model_cfg, &hy4, plan, rank)?;
        let num_layers = resolved.layers.len();
        let start_layer = resolved.start_layer;
        let end_layer = resolved.end_layer;
        let total_layers = resolved.total_layers;
        let num_sparse = (start_layer..end_layer)
            .filter(|&i| !hy4.is_swa_layer.get(i).copied().unwrap_or(false))
            .count();
        let num_swa = (end_layer - start_layer).saturating_sub(num_sparse);
        let kv_dim = hy4.kv_head_dim();
        let idx_dim = hy4.compressed_indexer_head_dim;
        let max_h_loc = hy4.swa_num_heads.max(hy4.sparse_num_heads) / tp_size;
        let stream = sess.compute_stream();

        let max_batch = resolve_max_batch(plan);
        let max_step_tokens = plan.prefill_chunk.max(max_batch * 8).max(64);
        let usable_state_slots = (max_batch * (plan.mtp_steps + 2)).max(64);
        let dummy_state_slot = usable_state_slots as i32;
        let total_state_slots = usable_state_slots + 1;

        let swa_paired = num_swa.div_ceil(2);
        let swa_window = hy4.sliding_window.max(512);
        let num_prefix_state_slots = if num_swa > 0 && plan.enable_prefix_cache {
            plan.prefix_state.l1_gpu_slots
        } else {
            0
        };
        let swa_layout = (num_swa > 0).then(|| {
            onecat_plan::Inkling2CacheLayout::resolve(
                num_sparse,
                swa_paired,
                0,
                0,
                onecat_plan::KvCodecKind::Fp16,
                block_size as usize,
                1,
                kv_dim,
                swa_window,
                max_step_tokens,
                max_batch,
                num_prefix_state_slots,
            )
        });

        let kv_codec = plan.kv_codec;
        let kv_bytes_per_block =
            hy4.kv_bytes_per_block_for(num_sparse, block_size as u64, kv_codec) as usize;
        // `plan.vram.kv_cache_bytes` includes `swa_fixed_bytes`; `plan.vram.num_kv_blocks`
        // holds the exact post-SWA-ring sparse KV block budget.
        let target_blocks = plan.vram.num_kv_blocks.max(64);
        let total_kv_blocks = target_blocks + 1;
        let usable_kv_blocks = target_blocks;
        let dummy_kv_block = usable_kv_blocks as i32;

        let sparse_kv = match kv_codec {
            KvCodecKind::Fp8E4m3 => {
                let row_bytes = hy4.sparse_kv_bytes_per_token(KvCodecKind::Fp8E4m3) as usize;
                let layer_bytes = total_kv_blocks * (block_size as usize) * row_bytes;
                let mut bufs = Vec::with_capacity(num_sparse);
                for _ in 0..num_sparse {
                    bufs.push(sess.alloc_zeroed(layer_bytes, stream)?);
                }
                SparseKvStorage::Fp8DsMla(bufs)
            }
            KvCodecKind::Int8PerTokenHead => {
                let mut codes = Vec::with_capacity(num_sparse);
                let mut scales = Vec::with_capacity(num_sparse);
                let layer_kv_i8_bytes = total_kv_blocks * (block_size as usize) * kv_dim;
                let layer_kv_scale_bytes = total_kv_blocks * (block_size as usize) * 4;
                for _ in 0..num_sparse {
                    codes.push(sess.alloc_zeroed(layer_kv_i8_bytes, stream)?);
                    scales.push(sess.alloc_zeroed(layer_kv_scale_bytes, stream)?);
                }
                SparseKvStorage::Int8 { codes, scales }
            }
            _ => {
                let layer_bytes = total_kv_blocks * (block_size as usize) * kv_dim * 2;
                let mut bufs = Vec::with_capacity(num_sparse);
                for _ in 0..num_sparse {
                    bufs.push(sess.alloc_zeroed(layer_bytes, stream)?);
                }
                SparseKvStorage::Fp16(bufs)
            }
        };

        let mut idx_caches = Vec::with_capacity(num_sparse);
        let mut idx_tail_rings = Vec::with_capacity(num_sparse);
        let mut idx_tail_pos_rings = Vec::with_capacity(num_sparse);
        let idx_cache_bytes = total_kv_blocks * ((block_size / ratio) as usize) * idx_dim * 2;
        let tail_ring_bytes = total_state_slots * (ratio as usize) * idx_dim * 4;
        let tail_pos_bytes = total_state_slots * 3 * 4;
        for _ in 0..num_sparse {
            let ic = sess.alloc_zeroed(idx_cache_bytes, stream)?;
            idx_caches.push(ic);
            let tr = sess.alloc_zeroed(tail_ring_bytes, stream)?;
            idx_tail_rings.push(tr);
            let tp_ring = sess.alloc_zeroed(tail_pos_bytes, stream)?;
            idx_tail_pos_rings.push(tp_ring);
        }

        let inv_sparse = compute_inv_freq(hy4.qk_rope_head_dim, hy4.sparse_rope_theta);
        let inv_swa = compute_inv_freq(hy4.qk_rope_head_dim, hy4.swa_rope_theta);
        let d_inv_freq_sparse = sess.alloc_buffer(inv_sparse.len() * 4)?;
        let d_inv_freq_swa = sess.alloc_buffer(inv_swa.len() * 4)?;
        d_inv_freq_sparse.copy_from_host_slice(&inv_sparse, stream)?;
        d_inv_freq_swa.copy_from_host_slice(&inv_swa, stream)?;

        let mut engram_channels = Vec::with_capacity(hy4.engram_layers.len());
        let mut engram_d_raw = Vec::with_capacity(hy4.engram_layers.len());
        let mut engram_d_scales = Vec::with_capacity(hy4.engram_layers.len());
        let mut engram_d_owned = Vec::with_capacity(hy4.engram_layers.len());
        let mut engram_d_valid = Vec::with_capacity(hy4.engram_layers.len());
        let total_eng_heads =
            hy4.engram_n_head_per_ngram * hy4.engram_max_ngram_size.saturating_sub(1);
        let local_eng_heads = (total_eng_heads / tp_size).max(1);
        let local_engram_specs: Vec<(usize, &onecat_plan::Hy4EngramLayerSpec)> = hy4
            .engram_layers
            .iter()
            .enumerate()
            .filter(|(_, spec)| {
                spec.layer_idx >= start_layer && spec.layer_idx < end_layer
            })
            .collect();
        for (ch_idx, (_, spec)) in local_engram_specs.iter().enumerate() {
            let lt_ptr = resolved
                .engram_lookup_tables
                .iter()
                .find(|(ci, _)| *ci == ch_idx)
                .map(|(_, p)| *p)
                .ok_or_else(|| anyhow::anyhow!("missing engram lookup_table for ch {ch_idx}"))?;
            let mut h_map = vec![0i32; model_cfg.vocab_size];
            ops_mem::memcpy_d2h_slice_async(&mut h_map, lt_ptr, stream)?;
            ops_mem::stream_sync(stream)?;
            let ch = Hy4EngramChannel::load(
                &model_cfg.sources.pack_dir,
                &model_cfg.sources.model_dir,
                spec,
                &hy4,
                h_map,
                rank,
                tp_size,
                max_step_tokens,
                total_state_slots,
            )?;
            let rows = max_step_tokens * local_eng_heads;
            engram_d_raw.push(sess.alloc_buffer(rows * hy4.engram_head_dim)?);
            engram_d_scales.push(sess.alloc_buffer(rows * 2)?);
            engram_d_owned.push(sess.alloc_buffer(rows)?);
            engram_d_valid.push(sess.alloc_buffer(max_step_tokens)?);
            engram_channels.push(ch);
        }

        let max_blocks_per_seq_cap = plan.max_context.div_ceil(block_size as usize).max(1);
        let swa_ring = match swa_layout {
            Some(l) => Some(SwaRingManager::alloc(
                sess,
                swa_paired,
                l.num_active_rings,
                l.ring_blocks,
                l.tail_blocks,
                swa_window,
                block_size as usize,
                1,
                kv_dim,
                onecat_plan::KvCodecKind::Fp16,
                usable_state_slots + 1 + num_prefix_state_slots,
                dummy_state_slot,
                (usable_state_slots + 1) as i32,
                num_prefix_state_slots,
                max_batch,
                max_step_tokens,
                max_blocks_per_seq_cap,
                stream,
            )?),
            None => None,
        };
        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: (max_batch * (plan.mtp_steps + 1)).max(32),
                max_blocks_per_seq_cap,
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: true,
            },
            stream,
        )?;

        let lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: resolved.vocab_local,
                vocab_offset: resolved.vocab_offset,
                sharded: resolved.lm_head_sharded,
                max_logit_rows: (max_batch * (plan.mtp_steps + 1)).max(8),
                max_full_logit_rows: (max_batch * (plan.mtp_steps + 1)).max(8),
                max_last_hidden_rows: max_batch.max(8),
                alloc_packed_argmax: false,
                alloc_verify_tokens: if plan.mtp_steps > 0 {
                    (max_batch * (plan.mtp_steps + 1)).max(8)
                } else {
                    0
                },
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: if resolved.lm_head.is_null() {
                    LmHeadWeight::Inactive
                } else {
                    LmHeadWeight::RawFp16(resolved.lm_head)
                },
            },
            stream,
        )?;

        let h_u = hidden_size as usize;
        let hc_u = hy4.hc_mult;
        let max_idx_groups = (plan.max_context / (ratio as usize)).max(1) as i32;
        let moe_inter_loc = model_cfg.moe_intermediate_size / tp_size;
        let dense_inter_loc = (resolved.dense_inter_local as usize).max(moe_inter_loc);

        let splitk_ws = 32usize * max_h_loc * 16 * (512 + 2) * 4;
        let moe_ws = max_step_tokens * model_cfg.num_experts_per_tok * (moe_inter_loc * 2 + 4)
            + max_step_tokens * model_cfg.moe_latent_dim * 4
            + max_step_tokens * model_cfg.num_experts * 4
            + 8 * 1024 * 1024;
        let ws_bytes = splitk_ws.max(moe_ws).max(64 * 1024 * 1024);

        let scratch = Hy4Scratch {
            d_streams: sess.alloc_buffer(max_step_tokens * hc_u * h_u * 2)?,
            d_block_in: sess.alloc_buffer(max_step_tokens * h_u * 2)?,
            d_block_out: sess.alloc_buffer(max_step_tokens * h_u * 2)?,
            d_post_gates: sess.alloc_buffer(max_step_tokens * hc_u * 4)?,
            d_q_c: sess.alloc_buffer(max_step_tokens * hy4.q_lora_rank * 2)?,
            d_q_b: sess.alloc_buffer(
                max_step_tokens * max_h_loc * (hy4.qk_nope_head_dim + hy4.qk_rope_head_dim) * 2,
            )?,
            d_q_nope_t: sess
                .alloc_buffer(max_step_tokens * max_h_loc * hy4.qk_nope_head_dim * 2)?,
            d_q_pe: sess.alloc_buffer(max_step_tokens * max_h_loc * hy4.qk_rope_head_dim * 2)?,
            d_q_latent: sess.alloc_buffer(max_step_tokens * max_h_loc * hy4.kv_lora_rank * 2)?,
            d_q_full: sess.alloc_buffer(max_step_tokens * max_h_loc * kv_dim * 2)?,
            d_kv_a: sess.alloc_buffer(max_step_tokens * kv_dim * 2)?,
            d_kv_c: sess.alloc_buffer(max_step_tokens * hy4.kv_lora_rank * 2)?,
            d_k_pe: sess.alloc_buffer(max_step_tokens * hy4.qk_rope_head_dim * 2)?,
            d_attn_latent: sess.alloc_buffer(max_step_tokens * max_h_loc * hy4.kv_lora_rank * 2)?,
            d_attn_v: sess.alloc_buffer(max_step_tokens * max_h_loc * hy4.v_head_dim * 2)?,
            d_attn_gate: sess.alloc_buffer(max_step_tokens * max_h_loc * hy4.v_head_dim * 2)?,
            d_idx_q: sess
                .alloc_buffer(max_step_tokens * hy4.compressed_indexer_num_heads * idx_dim * 2)?,
            d_idx_hw: sess.alloc_buffer(max_step_tokens * hy4.compressed_indexer_num_heads * 2)?,
            d_idx_ktok: sess.alloc_buffer(max_step_tokens * idx_dim * 2)?,
            d_idx_scores: sess.alloc_buffer(
                max_step_tokens.min(IDX_SCORE_TILE) * (max_idx_groups as usize) * 4,
            )?,
            d_topk_indices: sess.alloc_buffer(
                max_step_tokens * hy4.compressed_indexer_group_topk * (ratio as usize) * 4,
            )?,
            d_dense_gu: sess.alloc_buffer(max_step_tokens * 2 * dense_inter_loc * 2)?,
            d_dense_act: sess.alloc_buffer(max_step_tokens * dense_inter_loc * 2)?,
            d_moe_latent_in: sess.alloc_buffer(max_step_tokens * model_cfg.moe_latent_dim * 2)?,
            d_moe_latent_out: sess.alloc_buffer(max_step_tokens * model_cfg.moe_latent_dim * 2)?,
            d_topk_ids: sess.alloc_buffer(max_step_tokens * model_cfg.num_experts_per_tok * 4)?,
            d_topk_weights: sess
                .alloc_buffer(max_step_tokens * model_cfg.num_experts_per_tok * 4)?,
            d_eng_embed: sess
                .alloc_buffer(max_step_tokens * local_eng_heads * hy4.engram_head_dim * 2)?,
            d_eng_kv: sess.alloc_buffer(max_step_tokens * (hc_u + 1) * h_u * 2)?,
            d_eng_keys: sess.alloc_buffer(max_step_tokens * hc_u * h_u * 2)?,
            d_eng_val: sess.alloc_buffer(max_step_tokens * h_u * 2)?,
            d_workspace: sess.alloc_buffer(ws_bytes)?,
        };

        let dfly = if end_layer == total_layers {
            Hy4DflyState::try_load(
                sess,
                &arena,
                model_cfg,
                &hy4,
                plan,
                lm_head.vocab_local as usize,
                stream,
            )?
        } else {
            None
        };
        ops_mem::stream_sync(stream)?;
        let pp_buf_bytes = max_step_tokens * hc_u * h_u * 2;
        let d_pp_recv = sess.alloc_buffer(pp_buf_bytes)?;
        let d_pp_send = sess.alloc_buffer(pp_buf_bytes)?;
        info!(
            rank,
            start_layer,
            end_layer,
            total_layers,
            layers = num_layers,
            sparse_layers = num_sparse,
            usable_kv_blocks,
            kv_codec = %plan.kernels.kv_codec,
            kv_bytes_per_block,
            w8_shared_layers = resolved.w8_shared_layers,
            engram_tables = engram_channels.len(),
            ws_mb = ws_bytes / (1024 * 1024),
            "initialized HyV4FlashRank"
        );

        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            start_layer,
            end_layer,
            total_layers,
            hy4,
            vocab_size,
            hidden_size,
            num_experts: model_cfg.num_experts as i32,
            top_k: model_cfg.num_experts_per_tok as i32,
            moe_latent_dim: model_cfg.moe_latent_dim as i32,
            moe_routed_scale: model_cfg.moe_routed_scale,
            rms_eps: model_cfg.rms_norm_eps,
            block_size,
            mrope_section: model_cfg.mrope_section.unwrap_or([12, 10, 10]),
            usable_kv_blocks,
            dummy_kv_block,
            usable_state_slots,
            dummy_state_slot,
            num_prefix_state_slots,
            max_idx_groups,
            graph_max_kv_len: plan.max_context as i32,
            embed_tokens: resolved.embed_tokens,
            final_norm: resolved.final_norm,
            hc_head: resolved.hc_head,
            layers: resolved.layers,
            sparse_kv,
            swa_ring,
            idx_caches,
            idx_tail_rings,
            idx_tail_pos_rings,
            d_inv_freq_sparse,
            d_inv_freq_swa,
            engram_channels,
            engram_d_raw,
            engram_d_scales,
            engram_d_owned,
            engram_d_valid,
            step_io,
            lm_head,
            scratch,
            d_pp_recv,
            d_pp_send,
            pp_recv_comm: None,
            pp_send_comm: None,
            pp_recv_peer: 0,
            pp_send_peer: 1,
            pp_stage: 0,
            pp_size: plan.pp_size.max(1),
            dfly,
            mtp_engram_snap: Vec::new(),
            mtp_verify_tokens_snap: Vec::new(),
        })
    }
}

impl HyV4FlashRank {
    /// Attaches inter-stage PP NCCL link communicators (rank 0 only) for TP4×PP handoff.
    pub fn attach_pp_comms(
        &mut self,
        pp_recv_comm: Option<Comm>,
        pp_send_comm: Option<Comm>,
        pp_recv_peer: i32,
        pp_send_peer: i32,
        pp_stage: usize,
        pp_size: usize,
    ) {
        self.pp_recv_comm = pp_recv_comm;
        self.pp_send_comm = pp_send_comm;
        self.pp_recv_peer = pp_recv_peer;
        self.pp_send_peer = pp_send_peer;
        self.pp_stage = pp_stage;
        self.pp_size = pp_size.max(1);
    }

    #[inline]
    pub fn stage_layer_range(&self) -> (usize, usize) {
        (self.start_layer, self.end_layer)
    }

    #[inline]
    pub fn is_first_stage(&self) -> bool {
        self.start_layer == 0
    }

    #[inline]
    pub fn is_last_stage(&self) -> bool {
        self.end_layer == self.total_layers
    }

    #[inline]
    pub fn pp_payload_bytes(&self, num_tokens: i32) -> usize {
        if num_tokens <= 0 {
            return 0;
        }
        (num_tokens as usize)
            * (self.hy4.hc_mult as usize)
            * (self.hidden_size as usize)
            * 2
    }

    /// Rank 0 receives the upstream stage's iHC streams `[T, hc, H]` FP16, then broadcasts
    /// them across the local TP group.
    pub fn pp_recv_before_forward(
        &mut self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 {
            return Ok(());
        }
        let nbytes = self.pp_payload_bytes(num_tokens);
        if nbytes > self.d_pp_recv.len() {
            bail!("Hy4 PP recv payload {nbytes} exceeds d_pp_recv capacity");
        }
        if self.rank == 0 {
            let pp_comm = self.pp_recv_comm.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Hy4 PP stage {} rank 0 missing pp_recv_comm", self.pp_stage)
            })?;
            onecat_ops::comm::recv(
                pp_comm,
                DeviceMutPtr::from_buf(&self.d_pp_recv),
                nbytes,
                self.pp_recv_peer,
                stream,
            )?;
        }
        if self.tp_size > 1 {
            let comm = crate::blocks::require_comm(tp_comm, "Hy4 PP recv TP broadcast")?;
            onecat_ops::comm::broadcast(
                comm,
                DeviceMutPtr::from_buf(&self.d_pp_recv),
                nbytes,
                0,
                stream,
            )?;
        }
        Ok(())
    }

    /// Rank 0 sends this stage's packed iHC streams to the next stage.
    pub fn pp_send_after_forward(
        &mut self,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.pp_payload_bytes(num_tokens);
        if nbytes > self.d_pp_send.len() {
            bail!("Hy4 PP send payload {nbytes} exceeds d_pp_send capacity");
        }
        let pp_comm = self.pp_send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Hy4 PP stage {} rank 0 missing pp_send_comm", self.pp_stage)
        })?;
        onecat_ops::comm::send(
            pp_comm,
            DevicePtr::from_buf(&self.d_pp_send),
            nbytes,
            self.pp_send_peer,
            stream,
        )?;
        Ok(())
    }
}

impl HyV4FlashRank {
    /// Whether this stage owns the DFly2.1 drafter (last PP stage).
    #[inline]
    pub fn hy4_has_dfly(&self) -> bool {
        self.dfly.is_some()
    }

    /// PP stage helper: prefill hidden-state handoff into DFly `d_seq_hidden`.
    pub fn hy4_mtp_prefill_sync(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        if !self.hy4_has_dfly() {
            return Ok(());
        }
        self.dfly_prefill_sync_impl(input, stream)
    }

    /// PP stage helper: run the DFly2.1 parallel-block draft proposal on the last stage.
    pub fn hy4_mtp_proposal(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        self.hy4_proposal_impl(sess, comm, round, stream)
    }

    /// PP stage helper: Engram snapshot + Target Verify local prefix + hidden handoff.
    /// Returns `(drafts, verify)` on the last stage and `(drafts, [])` on earlier stages.
    pub fn hy4_mtp_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        drafts: &[i32],
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.hy4_verify_impl(sess, comm, round, drafts, stream)
    }

    /// PP stage helper: commit accepted verify hidden/Engram state on every stage.
    pub fn hy4_mtp_sync(&mut self, sync: &MtpSyncInput, stream: OnecatStream) -> Result<()> {
        self.execute_dfly_sync_impl(sync, stream)
    }
}

impl ModelRunner for HyV4FlashRank {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_step(input, stream)?;
        }
        self.step_io.upload_step(input, |s| s, stream)?;
        for (i, ch) in self.engram_channels.iter_mut().enumerate() {
            ch.prepare_step_and_upload(
                sess,
                input,
                input.num_tokens.max(0) as usize,
                DeviceMutPtr::from_buf(&self.engram_d_raw[i]),
                DeviceMutPtr::from_buf(&self.engram_d_scales[i]),
                DeviceMutPtr::from_buf(&self.engram_d_owned[i]),
                DeviceMutPtr::from_buf(&self.engram_d_valid[i]),
                stream,
            )?;
        }
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        for (i, ch) in self.engram_channels.iter_mut().enumerate() {
            ch.prepare_dummy_capture(
                bucket_size,
                DeviceMutPtr::from_buf(&self.engram_d_owned[i]),
                DeviceMutPtr::from_buf(&self.engram_d_valid[i]),
                stream,
            )?;
        }
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.stage_graph_capture(bucket_size, dims.max_blocks_per_seq as usize, stream)?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        for (i, ch) in self.engram_channels.iter_mut().enumerate() {
            ch.prepare_step_and_upload(
                sess,
                input,
                bucket_size,
                DeviceMutPtr::from_buf(&self.engram_d_raw[i]),
                DeviceMutPtr::from_buf(&self.engram_d_scales[i]),
                DeviceMutPtr::from_buf(&self.engram_d_owned[i]),
                DeviceMutPtr::from_buf(&self.engram_d_valid[i]),
                stream,
            )?;
        }
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            self.step_io.unregister_decode_ring();
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_graph_replay(
                input,
                bucket_size,
                self.step_io.max_blocks_per_seq_cap,
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        _cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            stream,
        )
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_raw(out_token_ids.cast::<c_void>()),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        self.usable_state_slots
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_state_slots
    }

    #[inline]
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_state_slots + 1) as i32
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.validate_prefix_restores(copies)?;
            swa.restore_prefix_tails(copies, None, stream)?;
        }
        Ok(())
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.save_prefix_tails(copies, false, stream)?;
        }
        Ok(())
    }

    fn save_state_tails(&mut self, saves: &[(i32, i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref mut swa) = self.swa_ring {
            swa.save_prefix_tails_at(saves, stream)?;
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        if let Some(ref mut swa) = self.swa_ring {
            swa.release_slots(slots);
        }
    }

    fn has_mtp(&self) -> bool {
        self.dfly.is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.dfly.as_ref().map_or(0, |d| d.steps)
    }

    fn mtp_max_batch(&self) -> usize {
        self.dfly.as_ref().map_or(0, |d| d.max_batch)
    }

    fn can_replay_mtp_graphs(&self, _comm: Option<&Comm>) -> bool {
        false
    }

    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        _sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.dfly_prefill_sync_impl(input, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.execute_dfly_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.execute_dfly_sync_impl(sync, stream)
    }
}
