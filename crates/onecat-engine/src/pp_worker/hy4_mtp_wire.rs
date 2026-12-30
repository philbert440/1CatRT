// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT — Hy4 / Hy4.1-Flash PP MTP (DFly2.1) Wire Payloads.
//
// Minimal binary codec for speculative verify rounds exchanged between the PP coordinator
// (stage 0) and downstream stages. Carries the scheduled `MtpRoundInput`, per-sequence
// sampling parameters (for stochastic rejection sampling) and the post-verify sync input.

use anyhow::{Result, bail};
use onecat_models::{DraftSamplingSpec, MtpRoundInput, MtpSyncInput};

use crate::scheduler::PenaltyHistoryCsr;

use super::wire_codec::{WireReader, WireWriter};

#[derive(Debug, Clone)]
pub(crate) struct Hy4SamplingWire {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: Vec<(i32, f32)>,
    pub logprobs: bool,
    pub top_logprobs: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct Hy4MtpWire {
    pub round: MtpRoundInput,
    pub all_pure_greedy: bool,
    pub sampling: Vec<Hy4SamplingWire>,
    pub seeds: Vec<u64>,
    pub penalty_csr: Option<PenaltyHistoryCsr>,
    /// Proposed draft tokens `[num_seqs * k]` (empty on the proposal phase).
    pub drafts: Vec<i32>,
}

fn write_logit_bias(w: &mut WireWriter, bias: &[(i32, f32)]) {
    w.u32(bias.len() as u32);
    for &(id, v) in bias {
        w.i32(id);
        w.f32(v);
    }
}

fn read_logit_bias(r: &mut WireReader<'_>) -> Result<Vec<(i32, f32)>> {
    let n = r.u32()? as usize;
    if n > r.remaining() / 8 {
        bail!("wire frame truncated for logit_bias (count {n})");
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push((r.i32()?, r.f32()?));
    }
    Ok(out)
}

impl Hy4MtpWire {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let rd = &self.round;
        let mut w = WireWriter::with_capacity(
            256 + (rd.last_accepted_tokens.len()
                + rd.base_kv_lens.len()
                + rd.verify_slot_mapping.len()
                + rd.block_table.len()
                + rd.state_slots.len()
                + rd.out_state_slots.len()
                + rd.mtp_seq_slots.len()
                + rd.rope_pos_deltas.len()
                + rd.draft_sampling.len() * 5)
                * 4
                + self.seeds.len() * 8
                + self.sampling.len() * 48,
        );
        w.i32(rd.num_seqs);
        w.i32(rd.mtp_steps);
        w.vec_i32(&rd.last_accepted_tokens);
        w.vec_i32(&rd.base_kv_lens);
        w.vec_i32(&rd.verify_slot_mapping);
        w.vec_i32(&rd.block_table);
        w.i32(rd.max_blocks_per_seq);
        w.i32(rd.max_kv_len);
        w.vec_i32(&rd.state_slots);
        w.vec_i32(&rd.out_state_slots);
        w.vec_i32(&rd.mtp_seq_slots);
        w.u8(u8::from(rd.materialize_logits));
        w.vec_i32(&rd.rope_pos_deltas);
        w.u32(rd.draft_sampling.len() as u32);
        for ds in &rd.draft_sampling {
            w.f32(ds.temperature);
            w.f32(ds.top_p);
            w.i32(ds.top_k);
            w.f32(ds.min_p);
            w.u64(ds.seed);
        }
        w.u8(u8::from(self.all_pure_greedy));
        w.u32(self.sampling.len() as u32);
        for sp in &self.sampling {
            w.f32(sp.temperature);
            w.f32(sp.top_p);
            w.i32(sp.top_k);
            w.f32(sp.min_p);
            w.f32(sp.repetition_penalty);
            w.f32(sp.presence_penalty);
            w.f32(sp.frequency_penalty);
            write_logit_bias(&mut w, &sp.logit_bias);
            w.u8(u8::from(sp.logprobs));
            w.u32(sp.top_logprobs as u32);
        }
        w.u32(self.seeds.len() as u32);
        for &s in &self.seeds {
            w.u64(s);
        }
        match &self.penalty_csr {
            Some(p) => {
                w.u8(1);
                w.vec_i32(&p.offsets);
                w.vec_i32(&p.ids);
                w.vec_i32(&p.counts);
            }
            None => w.u8(0),
        }
        w.vec_i32(&self.drafts);
        w.buf
    }

    pub(crate) fn decode(buf: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(buf);
        let num_seqs = r.i32()?;
        let mtp_steps = r.i32()?;
        let last_accepted_tokens = r.vec_i32()?;
        let base_kv_lens = r.vec_i32()?;
        let verify_slot_mapping = r.vec_i32()?;
        let block_table = r.vec_i32()?;
        let max_blocks_per_seq = r.i32()?;
        let max_kv_len = r.i32()?;
        let state_slots = r.vec_i32()?;
        let out_state_slots = r.vec_i32()?;
        let mtp_seq_slots = r.vec_i32()?;
        let materialize_logits = r.u8()? != 0;
        let rope_pos_deltas = r.vec_i32()?;
        let nd = r.u32()? as usize;
        if nd > r.remaining() / 24 {
            bail!("wire frame truncated for draft_sampling (count {nd})");
        }
        let mut draft_sampling = Vec::with_capacity(nd);
        for _ in 0..nd {
            draft_sampling.push(DraftSamplingSpec {
                temperature: r.f32()?,
                top_p: r.f32()?,
                top_k: r.i32()?,
                min_p: r.f32()?,
                seed: r.u64()?,
            });
        }
        let all_pure_greedy = r.u8()? != 0;
        let ns = r.u32()? as usize;
        if ns > r.remaining() / 40 {
            bail!("wire frame truncated for sampling params (count {ns})");
        }
        let mut sampling = Vec::with_capacity(ns);
        for _ in 0..ns {
            sampling.push(Hy4SamplingWire {
                temperature: r.f32()?,
                top_p: r.f32()?,
                top_k: r.i32()?,
                min_p: r.f32()?,
                repetition_penalty: r.f32()?,
                presence_penalty: r.f32()?,
                frequency_penalty: r.f32()?,
                logit_bias: read_logit_bias(&mut r)?,
                logprobs: r.u8()? != 0,
                top_logprobs: r.u32()? as usize,
            });
        }
        let nseeds = r.u32()? as usize;
        if nseeds > r.remaining() / 8 {
            bail!("wire frame truncated for seeds (count {nseeds})");
        }
        let mut seeds = Vec::with_capacity(nseeds);
        for _ in 0..nseeds {
            seeds.push(r.u64()?);
        }
        let has_penalty = r.u8()? != 0;
        let penalty_csr = if has_penalty {
            Some(PenaltyHistoryCsr {
                offsets: r.vec_i32()?,
                ids: r.vec_i32()?,
                counts: r.vec_i32()?,
            })
        } else {
            None
        };
        let drafts = r.vec_i32()?;
        Ok(Self {
            round: MtpRoundInput {
                num_seqs,
                mtp_steps,
                last_accepted_tokens,
                base_kv_lens,
                verify_slot_mapping,
                block_table,
                max_blocks_per_seq,
                max_kv_len,
                state_slots,
                out_state_slots,
                mtp_seq_slots,
                materialize_logits,
                rope_pos_deltas,
                draft_sampling,
            },
            all_pure_greedy,
            sampling,
            seeds,
            penalty_csr,
            drafts,
        })
    }
}

pub(crate) fn encode_proposal_reply(drafts: &[i32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + drafts.len() * 4);
    w.u8(0);
    w.vec_i32(drafts);
    w.buf
}

pub(crate) fn decode_proposal_reply(buf: &[u8]) -> Result<Vec<i32>> {
    let mut r = WireReader::new(buf);
    let status = r.u8()?;
    if status != 0 {
        bail!("Hy4 PP MTP proposal failed on downstream stage");
    }
    r.vec_i32()
}

pub(crate) fn encode_sync(sync: &MtpSyncInput) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(
        24 + (sync.sync_tokens.len() + sync.accept_indices.len() + sync.mtp_seq_slots.len()) * 4,
    );
    w.i32(sync.num_seqs);
    w.i32(sync.mtp_steps);
    w.vec_i32(&sync.sync_tokens);
    w.vec_i32(&sync.accept_indices);
    w.vec_i32(&sync.mtp_seq_slots);
    w.i32(sync.bucket_size.map_or(-1, |b| b as i32));
    w.buf
}

pub(crate) fn decode_sync(buf: &[u8]) -> Result<MtpSyncInput> {
    let mut r = WireReader::new(buf);
    let num_seqs = r.i32()?;
    let mtp_steps = r.i32()?;
    let sync_tokens = r.vec_i32()?;
    let accept_indices = r.vec_i32()?;
    let mtp_seq_slots = r.vec_i32()?;
    let b = r.i32()?;
    Ok(MtpSyncInput {
        num_seqs,
        mtp_steps,
        sync_tokens,
        accept_indices,
        mtp_seq_slots,
        bucket_size: (b >= 0).then_some(b as usize),
    })
}
