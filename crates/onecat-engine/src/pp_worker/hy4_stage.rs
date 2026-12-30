// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Hy4 / Hy4.1-Flash PP Stage Pool (TP4 × PP2, eager standard steps).
//
// Minimal pipeline-parallel stage worker for `ModelFamily::HyV4Flash`:
//   * Stage 0 (coordinator process): runs local layers `[0..end)`, exports the iHC streams
//     `[T, hc, H]` FP16 to the next stage over an NCCL link comm (rank 0).
//   * Stages > 0: receive the upstream payload (rank 0) and broadcast it across the local TP
//     group, run local layers, and on the last stage sample tokens.
// No CUDA graphs / DSpark / PD in this first version: every step is executed eagerly and
// synchronously across the local TP ranks.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Barrier};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::{HyV4FlashRank, ModelRunner, MtpSyncInput, StepInput};
use onecat_ops::{Comm, GraphCache, ONECAT_NCCL_ID_BYTES, OnecatStream, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::info;

use crate::engine::sampler::{
    SamplerBuffers, execute_sparse_spec_rejection, sample_standard_step,
};
use crate::request::{SamplingParams, TokenLogprobInfo};

use super::ib_ring::create_pp_link_comms;
use super::hy4_mtp_wire::{
    Hy4MtpWire, decode_sync, encode_proposal_reply,
};
use super::wire::{PpStepWire, PpWireFrame, StageReadyReport, StageStepReply};

#[derive(Clone)]
enum Hy4RankCmd {
    Step(Arc<PpWireFrame>),
    MtpProposal(Arc<Hy4MtpWire>),
    MtpVerify(Arc<Hy4MtpWire>),
    MtpSync(Arc<MtpSyncInput>),
}

struct Hy4RankReply {
    rank: usize,
    reply: Result<StageStepReply>,
}

struct Hy4RankInitInfo {
    usable_kv_blocks: usize,
    usable_gdn_slots: usize,
    num_prefix_slots: usize,
    graph_max_kv_len: i32,
    timings: onecat_weights::LoadTimings,
    captured_buckets: Vec<usize>,
    has_dfly: bool,
}

pub(super) struct Hy4StagePool {
    pub(super) report: StageReadyReport,
    cmd_txs: Vec<std_mpsc::Sender<Hy4RankCmd>>,
    reply_rx: std_mpsc::Receiver<Hy4RankReply>,
    handles: Vec<JoinHandle<()>>,
    tp_size: usize,
    shutdown_done: bool,
    pending: Option<Arc<PpWireFrame>>,
    _vocab_size: i32,
}

impl Hy4StagePool {
    pub(super) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
        t_boot: Instant,
    ) -> Result<Self> {
        let tp_size = plan.devices.len().max(1);
        if tp_size != config.tp_size {
            bail!(
                "Hy4 PP stage {}: device count {} != tp_size {}",
                config.pp_stage,
                tp_size,
                config.tp_size
            );
        }
        let mut sessions = Vec::with_capacity(tp_size);
        for &dev in &plan.devices {
            sessions.push(Session::new(dev).with_context(|| {
                format!("Hy4 PP stage {} failed creating CUDA session on device {dev}", config.pp_stage)
            })?);
        }
        let mut comms: Vec<Option<Comm>> = if tp_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };

        let mut cmd_txs = Vec::with_capacity(tp_size);
        let (reply_tx, reply_rx) = std_mpsc::channel::<Hy4RankReply>();
        let (init_tx, init_rx) = std_mpsc::channel::<Result<Hy4RankInitInfo>>();
        let graph_barrier = Arc::new(Barrier::new(tp_size));
        let graph_abort = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::with_capacity(tp_size);
        for (rank, sess) in sessions.into_iter().enumerate() {
            let comm = comms.remove(0);
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<Hy4RankCmd>();
            cmd_txs.push(cmd_tx);
            let reply_tx = reply_tx.clone();
            let init_tx = init_tx.clone();
            let cfg = config.clone();
            let mcfg = model_cfg.clone();
            let pl = plan.clone();
            let link_uids = link_uids.to_vec();
            let gbar = Arc::clone(&graph_barrier);
            let gabort = Arc::clone(&graph_abort);
            let handle = thread::Builder::new()
                .name(format!("hy4-pp{}-rank{rank}", config.pp_stage))
                .spawn(move || {
                    let init_res = hy4_rank_init(
                        &cfg, &mcfg, &pl, rank, tp_size, sess, comm, &link_uids, gbar, gabort,
                    );
                    match init_res {
                        Ok((mut ctx, info)) => {
                            let _ = init_tx.send(Ok(info));
                            while let Ok(cmd) = cmd_rx.recv() {
                                let reply = hy4_rank_execute_cmd(&cfg, &mut ctx, &cmd);
                                if reply_tx
                                    .send(Hy4RankReply {
                                        rank,
                                        reply,
                                    })
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                        }
                    }
                })
                .with_context(|| format!("failed spawning Hy4 PP rank {rank} thread"))?;
            handles.push(handle);
        }
        drop(init_tx);
        drop(reply_tx);

        let mut collected: Vec<Hy4RankInitInfo> = Vec::with_capacity(tp_size);
        for _ in 0..tp_size {
            let info = init_rx
                .recv()
                .map_err(|_| anyhow::anyhow!("Hy4 PP stage init channel closed unexpectedly"))??;
            collected.push(info);
        }
        let report = StageReadyReport {
            usable_kv_blocks: collected.iter().map(|i| i.usable_kv_blocks).min().unwrap_or(0),
            usable_gdn_slots: collected.iter().map(|i| i.usable_gdn_slots).min().unwrap_or(0),
            num_prefix_slots: collected.iter().map(|i| i.num_prefix_slots).min().unwrap_or(0),
            graph_max_kv_len: collected.iter().map(|i| i.graph_max_kv_len).min().unwrap_or(0),
            captured_buckets: {
                let mut b = collected
                    .iter()
                    .map(|i| i.captured_buckets.clone())
                    .find(|v| !v.is_empty())
                    .unwrap_or_default();
                b.sort_unstable();
                b
            },
            captured_verify_buckets: Vec::new(),
            captured_verify_shapes: Vec::new(),
            has_dspark: collected.iter().any(|i| i.has_dfly),
            boot_s: t_boot.elapsed().as_secs_f64(),
            pread_h2d_s: collected.iter().map(|i| i.timings.pread_h2d_s).fold(0.0_f64, f64::max),
            broadcast_s: collected.iter().map(|i| i.timings.broadcast_s).fold(0.0_f64, f64::max),
            repack_s: collected.iter().map(|i| i.timings.repack_s).fold(0.0_f64, f64::max),
            graph_s: 0.0,
            total_file_bytes: collected.iter().map(|i| i.timings.file_bytes_read).sum(),
        };
        info!(
            pp_stage = config.pp_stage,
            usable_kv_blocks = report.usable_kv_blocks,
            usable_gdn_slots = report.usable_gdn_slots,
            "Hy4 PP stage pool ready"
        );
        Ok(Self {
            report,
            cmd_txs,
            reply_rx,
            handles,
            tp_size,
            shutdown_done: false,
            pending: None,
            _vocab_size: model_cfg.vocab_size as i32,
        })
    }

    pub(super) fn has_vision_tower(&self) -> bool {
        false
    }

    pub(super) fn submit_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<u32> {
        self.pending = Some(frame);
        Ok(0)
    }

    pub(super) fn collect_local_step(&mut self) -> Result<StageStepReply> {
        let frame = self
            .pending
            .take()
            .ok_or_else(|| anyhow::anyhow!("Hy4 PP stage has no pending step"))?;
        self.execute_local_step(frame)
    }

    pub(super) fn execute_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        self.execute_cmd(Hy4RankCmd::Step(frame))
    }

    fn execute_cmd(&mut self, cmd: Hy4RankCmd) -> Result<StageStepReply> {
        for tx in &self.cmd_txs {
            tx.send(cmd.clone())
                .map_err(|_| anyhow::anyhow!("Hy4 PP rank command channel closed"))?;
        }
        let mut last_rank0: Option<StageStepReply> = None;
        let mut got = 0usize;
        while got < self.tp_size {
            let Hy4RankReply { rank, reply } = self
                .reply_rx
                .recv()
                .map_err(|_| anyhow::anyhow!("Hy4 PP rank reply channel closed"))?;
            got += 1;
            let reply = reply?;
            if rank == 0 {
                last_rank0 = Some(reply);
            }
        }
        Ok(last_rank0.unwrap_or(StageStepReply::Empty))
    }

    pub(super) fn hy4_mtp_proposal(&mut self, wire: Arc<Hy4MtpWire>) -> Result<Vec<i32>> {
        match self.execute_cmd(Hy4RankCmd::MtpProposal(wire))? {
            StageStepReply::Standard { tokens, .. } => Ok(tokens),
            other => bail!("Hy4 PP MTP proposal returned unexpected reply {other:?}"),
        }
    }

    pub(super) fn hy4_mtp_verify(
        &mut self,
        wire: Arc<Hy4MtpWire>,
    ) -> Result<(
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Option<Vec<Option<TokenLogprobInfo>>>,
    )> {
        match self.execute_cmd(Hy4RankCmd::MtpVerify(wire))? {
            StageStepReply::Hy4Mtp {
                drafts,
                verify,
                accepted_counts,
                logprobs,
            } => Ok((
                drafts,
                verify,
                accepted_counts,
                (!logprobs.is_empty()).then_some(logprobs),
            )),
            StageStepReply::Empty => Ok((Vec::new(), Vec::new(), Vec::new(), None)),
            other => bail!("Hy4 PP MTP verify returned unexpected reply {other:?}"),
        }
    }

    pub(super) fn hy4_mtp_sync(&mut self, sync: Arc<MtpSyncInput>) -> Result<()> {
        let _ = self.execute_cmd(Hy4RankCmd::MtpSync(sync))?;
        Ok(())
    }

    pub(super) fn shutdown(&mut self) {
        if self.shutdown_done {
            return;
        }
        self.shutdown_done = true;
        self.cmd_txs.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for Hy4StagePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct Hy4RankCtx {
    sess: Session,
    runner: HyV4FlashRank,
    comm: Option<Comm>,
    stream: OnecatStream,
    graph_cache: GraphCache,
    sampler_bufs: SamplerBuffers,
    rank: usize,
    tp_size: usize,
    _pp_stage: usize,
    _pp_size: usize,
    vocab_size: i32,
    _max_batch: usize,
}

#[allow(clippy::too_many_arguments)]
fn hy4_rank_init(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp_size: usize,
    sess: Session,
    comm: Option<Comm>,
    link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
    graph_barrier: Arc<Barrier>,
    graph_abort: Arc<AtomicBool>,
) -> Result<(Hy4RankCtx, Hy4RankInitInfo)> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let load_opts = LoadOptions {
        loader_threads: config.loader_threads,
        ring_slots: 4,
        chunk_bytes: 16 * 1024 * 1024,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
    };
    let arena = WeightArena::load_rank(
        &sess,
        comm.as_ref(),
        &config.pack_dir,
        rank,
        tp_size,
        &load_opts,
    )?;
    let timings = arena.timings.clone();
    let mut runner = HyV4FlashRank::new(&sess, arena, model_cfg, plan, rank)?;

    let (pp_recv_comm, pp_send_comm) = if rank == 0 && config.pp_size > 1 {
        create_pp_link_comms(
            &sess,
            config.pp_stage,
            config.pp_size,
            link_uids,
            stream,
            stream,
        )?
    } else {
        (None, None)
    };
    runner.attach_pp_comms(
        pp_recv_comm,
        pp_send_comm,
        0,
        1,
        config.pp_stage,
        config.pp_size,
    );

    let graph_cache = GraphCache::new(&sess)?;
    let mut captured_buckets = Vec::new();
    if config.enable_cudagraph && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let gkey = bucket as u64;
            graph_barrier.wait();
            let step_res: Result<()> = (|| {
                let dims = runner.prepare_graph_capture(&sess, bucket, stream)?;
                runner.forward_prepared(&sess, comm.as_ref(), dims, None, stream)?;
                stream_sync(stream)?;
                graph_barrier.wait();
                graph_cache.begin_capture(stream)?;
                let r = runner.forward_prepared(&sess, comm.as_ref(), dims, None, stream);
                let e = graph_cache.end_capture(gkey, stream);
                r?;
                e?;
                Ok(())
            })();
            if step_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            graph_barrier.wait();
            if graph_abort.load(Ordering::Acquire) {
                step_res?;
                bail!("Hy4 PP graph capture aborted on rank {rank}");
            }
            captured_buckets.push(bucket);
        }
    }

    let max_batch = plan.max_concurrency.clamp(1, 64).max(1);
    let max_rows = max_batch * (plan.mtp_steps + 1).max(1);
    let sampler_bufs = SamplerBuffers::alloc(
        &sess,
        rank,
        tp_size,
        max_batch,
        max_rows,
        model_cfg.vocab_size,
        stream,
    )?;
    stream_sync(stream)?;

    let info = Hy4RankInitInfo {
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        timings,
        captured_buckets,
        has_dfly: runner.hy4_has_dfly(),
    };
    let ctx = Hy4RankCtx {
        sess,
        runner,
        comm,
        stream,
        graph_cache,
        sampler_bufs,
        rank,
        tp_size,
        _pp_stage: config.pp_stage,
        _pp_size: config.pp_size,
        vocab_size: model_cfg.vocab_size as i32,
        _max_batch: max_batch,
    };
    info!(rank, pp_stage = config.pp_stage, "Hy4 PP rank initialized");
    Ok((ctx, info))
}

fn sampling_params_for(step: &PpStepWire, b: usize) -> Vec<SamplingParams> {
    (0..b)
        .map(|i| SamplingParams {
            temperature: step.temperatures.get(i).copied().unwrap_or(0.0),
            top_p: step.top_ps.get(i).copied().unwrap_or(1.0),
            top_k: step.top_ks.get(i).copied().unwrap_or(-1),
            min_p: step.min_ps.get(i).copied().unwrap_or(0.0),
            repetition_penalty: step.repetition_penalties.get(i).copied().unwrap_or(1.0),
            presence_penalty: step.presence_penalties.get(i).copied().unwrap_or(0.0),
            frequency_penalty: step.frequency_penalties.get(i).copied().unwrap_or(0.0),
            logit_bias: step.logit_bias.get(i).cloned().unwrap_or_default(),
            logprobs: step.want_logprobs.get(i).copied().unwrap_or(false),
            top_logprobs: step.top_logprobs.get(i).copied().unwrap_or(0),
            seed: step.seeds.get(i).copied().unwrap_or(42),
            ..Default::default()
        })
        .collect()
}

fn hy4_rank_execute_cmd(
    config: &EngineConfig,
    ctx: &mut Hy4RankCtx,
    cmd: &Hy4RankCmd,
) -> Result<StageStepReply> {
    match cmd {
        Hy4RankCmd::Step(frame) => hy4_rank_execute_step(config, ctx, frame),
        Hy4RankCmd::MtpProposal(wire) => {
            let drafts =
                ctx.runner
                    .hy4_mtp_proposal(&ctx.sess, ctx.comm.as_ref(), &wire.round, ctx.stream)?;
            stream_sync(ctx.stream)?;
            if ctx.rank == 0 {
                Ok(StageStepReply::Standard {
                    tokens: drafts,
                    logprobs: Vec::new(),
                })
            } else {
                Ok(StageStepReply::Empty)
            }
        }
        Hy4RankCmd::MtpVerify(wire) => hy4_rank_mtp_verify(ctx, wire),
        Hy4RankCmd::MtpSync(sync) => {
            ctx.runner.hy4_mtp_sync(sync, ctx.stream)?;
            stream_sync(ctx.stream)?;
            Ok(StageStepReply::Empty)
        }
    }
}

fn hy4_rank_mtp_verify(ctx: &mut Hy4RankCtx, wire: &Hy4MtpWire) -> Result<StageStepReply> {
    let round = &wire.round;
    let (drafts_out, verify) = ctx.runner.hy4_mtp_verify(
        &ctx.sess,
        ctx.comm.as_ref(),
        round,
        &wire.drafts,
        ctx.stream,
    )?;
    if !ctx.runner.is_last_stage() {
        stream_sync(ctx.stream)?;
        return Ok(StageStepReply::Empty);
    }
    if wire.all_pure_greedy {
        stream_sync(ctx.stream)?;
        return Ok(if ctx.rank == 0 {
            StageStepReply::Hy4Mtp {
                drafts: drafts_out,
                verify,
                accepted_counts: Vec::new(),
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        });
    }
    let sampling: Vec<SamplingParams> = wire
        .sampling
        .iter()
        .enumerate()
        .map(|(i, sp)| SamplingParams {
            temperature: sp.temperature,
            top_p: sp.top_p,
            top_k: sp.top_k,
            min_p: sp.min_p,
            repetition_penalty: sp.repetition_penalty,
            presence_penalty: sp.presence_penalty,
            frequency_penalty: sp.frequency_penalty,
            logit_bias: sp.logit_bias.clone(),
            logprobs: sp.logprobs,
            top_logprobs: sp.top_logprobs,
            seed: wire.seeds.get(i).copied().unwrap_or(42),
            ..Default::default()
        })
        .collect();
    let num_seqs = round.num_seqs;
    let verify_k = round.mtp_steps + 1;
    let (counts, accepted_tokens, logprobs) = execute_sparse_spec_rejection(
        &ctx.sess,
        ctx.rank,
        ctx.tp_size,
        ctx.comm.as_ref(),
        ctx.runner.logits_ptr(),
        ctx.runner.lm_head_is_sharded(),
        &ctx.sampler_bufs,
        &wire.drafts,
        None,
        &sampling,
        wire.penalty_csr.as_ref(),
        num_seqs,
        verify_k,
        ctx.vocab_size,
        &wire.seeds,
        ctx.stream,
    )?;
    stream_sync(ctx.stream)?;
    if ctx.rank == 0 {
        Ok(StageStepReply::Hy4Mtp {
            drafts: wire.drafts.clone(),
            verify: accepted_tokens,
            accepted_counts: counts,
            logprobs: logprobs.unwrap_or_default(),
        })
    } else {
        Ok(StageStepReply::Empty)
    }
}

fn hy4_rank_execute_step(
    config: &EngineConfig,
    ctx: &mut Hy4RankCtx,
    frame: &Arc<PpWireFrame>,
) -> Result<StageStepReply> {
    let _ = config;
    let step = &frame.step;
    let input: &StepInput = &step.input;
    let num_tokens = input.num_tokens;

    // Release finished state slots (keeps the SWA ring slot bookkeeping clean).
    for delta in &frame.prefix_deltas {
        if let super::wire::PrefixControlDelta::ReleaseSlot { slot } = delta {
            ctx.runner.release_gdn_slots(&[*slot]);
        }
    }

    if !step.restore_state_copies.is_empty() {
        ctx.runner
            .restore_gdn_states(&step.restore_state_copies, ctx.stream)?;
    }
    if !step.save_state_copies.is_empty() {
        ctx.runner
            .save_gdn_states(&step.save_state_copies, ctx.stream)?;
    }

    ctx.runner.prepare_step(&ctx.sess, input, ctx.stream)?;

    let use_graph = input.is_pure_decode
        && input.rope_pos_deltas.is_empty()
        && step
            .graph_bucket
            .is_some_and(|b| ctx.graph_cache.has(b as u64));
    let bucket = if use_graph { step.graph_bucket } else { None };
    let effective_tokens = bucket.map_or(num_tokens, |b| b as i32);

    let logit_indices: Option<&[i32]> = if input.is_pure_decode || bucket.is_some() {
        None
    } else {
        Some(input.logit_token_indices.as_slice())
    };

    if let Some(b) = bucket {
        ctx.runner
            .prepare_graph_replay(&ctx.sess, input, b, ctx.stream)?;
        if !ctx.runner.is_first_stage() {
            ctx.runner
                .pp_recv_before_forward(ctx.comm.as_ref(), effective_tokens, ctx.stream)?;
        }
        ctx.graph_cache.launch(b as u64, ctx.stream)?;
    } else {
        // Upstream stage ingress (iHC streams) before running local layers.
        if !ctx.runner.is_first_stage() {
            ctx.runner
                .pp_recv_before_forward(ctx.comm.as_ref(), effective_tokens, ctx.stream)?;
        }
        ctx.runner.forward_prepared(
            &ctx.sess,
            ctx.comm.as_ref(),
            input.forward_dims(),
            logit_indices,
            ctx.stream,
        )?;
    }

    // Egress to the next stage for non-last stages.
    if !ctx.runner.is_last_stage() {
        ctx.runner
            .pp_send_after_forward(effective_tokens, ctx.stream)?;
        stream_sync(ctx.stream)?;
        return Ok(StageStepReply::Empty);
    }

    // Last stage: prefill MTP handoff into the DFly drafter hidden state.
    if !input.is_pure_decode
        && ctx.runner.has_mtp()
        && input.mtp_produces_output.iter().any(|&v| v)
    {
        ctx.runner.hy4_mtp_prefill_sync(input, ctx.stream)?;
    }

    // Last stage: sample (greedy or full sampler) and return tokens from rank 0.
    let b = input.num_seqs.max(0) as usize;
    let skip_logits = !input.is_pure_decode && input.logit_token_indices.is_empty();
    if skip_logits {
        stream_sync(ctx.stream)?;
        return Ok(if ctx.rank == 0 {
            StageStepReply::Standard {
                tokens: vec![0i32; b],
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        });
    }
    if b == 0 {
        stream_sync(ctx.stream)?;
        return Ok(if ctx.rank == 0 {
            StageStepReply::Standard {
                tokens: Vec::new(),
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        });
    }
    if step.has_token_masks() {
        bail!("Hy4 PP stage: token-mask-constrained sampling is not implemented yet");
    }
    let sampling = sampling_params_for(step, b);
    let logprobs: Option<Vec<Option<TokenLogprobInfo>>> = sample_standard_step(
        &ctx.sess,
        ctx.rank,
        ctx.tp_size,
        ctx.comm.as_ref(),
        &mut ctx.runner,
        &ctx.sampler_bufs,
        &sampling,
        None,
        &[],
        &step.seeds,
        ctx.vocab_size,
        ctx.stream,
    )?;

    let mut host_tokens = vec![0i32; b];
    if ctx.rank == 0 {
        ctx.sampler_bufs
            .d_out_tokens
            .copy_to_host_slice(&mut host_tokens[..b], ctx.stream)?;
    }
    stream_sync(ctx.stream)?;
    if ctx.rank == 0 {
        Ok(StageStepReply::Standard {
            tokens: host_tokens,
            logprobs: logprobs.unwrap_or_default(),
        })
    } else {
        let _ = logprobs;
        Ok(StageStepReply::Empty)
    }
}

/// Stage worker entrypoint (`onecat serve --pp 2 --pp-stage 1 ...`) for Hy4.
pub(super) fn run_hy4_stage_worker_loop(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    master: &mut std::net::TcpStream,
    link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
    t_boot: Instant,
) -> Result<()> {
    let pp_stage = config.pp_stage;
    let mut pool = Hy4StagePool::start(config, model_cfg, plan, link_uids, t_boot)?;
    super::wire::write_frame(master, super::wire::TAG_STAGE_READY, &pool.report.encode())?;
    let (ctag, _cpayload) = super::wire::read_frame(master)?;
    if ctag != super::wire::TAG_CLUSTER_READY {
        bail!(
            "expected TAG_CLUSTER_READY from master, got tag {ctag} (Hy4 PP stage {pp_stage})"
        );
    }
    info!(pp_stage, "Hy4 PP stage worker entering step loop");
    let mut mb_counter = 0u32;
    loop {
        let (tag, payload) = match super::wire::read_frame(master) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(pp_stage, error = %e, "Hy4 PP master connection closed");
                break;
            }
        };
        match tag {
            super::wire::TAG_SHUTDOWN => break,
            super::wire::TAG_STEP => {
                let frame = match super::wire::PpWireFrame::decode(&payload) {
                    Ok(f) => Arc::new(f),
                    Err(e) => {
                        let mut w = super::wire::WireWriter::with_capacity(8);
                        w.u8(1u8);
                        let msg = e.to_string();
                        w.u32(msg.len() as u32);
                        w.buf.extend_from_slice(msg.as_bytes());
                        let _ = super::wire::write_frame(master, super::wire::TAG_TOKENS, &w.buf);
                        return Err(e);
                    }
                };
                let mb_id = frame.micro_batch_id;
                match pool.execute_local_step(frame) {
                    Ok(reply) => {
                        super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &reply.encode_tagged(mb_id),
                        )?;
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        let mut w = super::wire::WireWriter::with_capacity(8 + msg.len());
                        w.u8(1u8);
                        w.u32(msg.len() as u32);
                        w.buf.extend_from_slice(msg.as_bytes());
                        let _ = super::wire::write_frame(master, super::wire::TAG_TOKENS, &w.buf);
                        return Err(e);
                    }
                }
                mb_counter = mb_counter.wrapping_add(1);
                let _ = mb_counter;
            }
            super::wire::TAG_HY4_MTP_PROPOSE => {
                let wire = match Hy4MtpWire::decode(&payload) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                };
                match pool.hy4_mtp_proposal(Arc::new(wire)) {
                    Ok(drafts) => {
                        super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &encode_proposal_reply(&drafts),
                        )?;
                    }
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                }
            }
            super::wire::TAG_HY4_MTP_VERIFY => {
                let wire = match Hy4MtpWire::decode(&payload) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                };
                match pool.hy4_mtp_verify(Arc::new(wire)) {
                    Ok((drafts, verify, accepted_counts, logprobs)) => {
                        let reply = StageStepReply::Hy4Mtp {
                            drafts,
                            verify,
                            accepted_counts,
                            logprobs: logprobs.unwrap_or_default(),
                        };
                        super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &reply.encode_tagged(0),
                        )?;
                    }
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                }
            }
            super::wire::TAG_HY4_MTP_SYNC => {
                let sync = match decode_sync(&payload) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                };
                match pool.hy4_mtp_sync(Arc::new(sync)) {
                    Ok(()) => {
                        super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &StageStepReply::Empty.encode_tagged(0),
                        )?;
                    }
                    Err(e) => {
                        let _ = super::wire::write_frame(
                            master,
                            super::wire::TAG_TOKENS,
                            &err_reply_payload(&e.to_string()),
                        );
                        return Err(e);
                    }
                }
            }
            other => {
                bail!("unexpected PP frame tag {other} on Hy4 stage {pp_stage}");
            }
        }
    }
    pool.shutdown();
    Ok(())
}

fn err_reply_payload(msg: &str) -> Vec<u8> {
    let mut w = super::wire::WireWriter::with_capacity(8 + msg.len());
    w.u8(1u8);
    w.u32(msg.len() as u32);
    w.buf.extend_from_slice(msg.as_bytes());
    w.buf
}
