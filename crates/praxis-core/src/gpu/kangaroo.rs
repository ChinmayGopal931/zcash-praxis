#[cfg(target_os = "macos")]
use std::collections::HashMap;

use ark_bn254::Bn254;
#[cfg(target_os = "macos")]
use ark_bn254::Fr;
use ark_ec::pairing::PairingOutput;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::{GpuFq12, GpuKangarooJump, GpuKangarooParams, GpuKangarooWalker};
use crate::groups::{BilinearGroups, Bn254Groups};
#[cfg(target_os = "macos")]
use crate::params::i128_to_fr;
#[cfg(target_os = "macos")]
use crate::search::{DpKey, DpTable, diff_u128_to_i128, parallel_kangaroo_layout};
use crate::search::{find_t_bsgs, find_t_kangaroo_parallel_cpu};

/// Parallel Pollard's Kangaroo discrete-log search in BN254 `GT` using Metal GPU walkers
/// when enabled, falling back cleanly to multi-threaded CPU execution when disabled or unavailable.
pub fn find_t_kangaroo_parallel(
    backend: &GpuBackend,
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
    step_factor: f64,
) -> Option<i128> {
    if Bn254Groups::gt_is_zero(base) {
        return if Bn254Groups::gt_is_zero(target) {
            Some(0)
        } else {
            None
        };
    }
    if Bn254Groups::gt_is_zero(target) {
        return Some(0);
    }
    if max_abs <= 64 {
        return find_t_bsgs::<Bn254Groups>(target, base, max_abs as u64);
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && let Some(res) = try_gpu_kangaroo(ctx, target, base, max_abs, step_factor)
    {
        return res;
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    find_t_kangaroo_parallel_cpu::<Bn254Groups>(
        target,
        base,
        max_abs,
        rayon::current_num_threads(),
        step_factor,
    )
}

#[cfg(target_os = "macos")]
fn try_gpu_kangaroo(
    ctx: &super::GpuContext,
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
    step_factor: f64,
) -> Option<Option<i128>> {
    const NUM_JUMPS: usize = 32;
    const NUM_ESCAPES: usize = 32;

    let w = 2u128.saturating_mul(max_abs);
    let shift = Bn254Groups::gt_scalar_mul(base, Fr::from(max_abs));
    let shifted = Bn254Groups::gt_add(target, &shift);

    let sqrt_w = (w as f64).sqrt().max(4.0);
    let target_walkers = ((sqrt_w / 16.0).round() as usize).clamp(16, 4096);
    let (half_walkers, mean_jump, stride) = parallel_kangaroo_layout(w, target_walkers);
    let n_walkers = 2 * half_walkers;
    let upper = (2 * mean_jump).max(4);

    let mut jumps = Vec::with_capacity(NUM_JUMPS);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-jumps/v1")
        .update(&w.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for idx in 0..NUM_JUMPS {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        let pt = Bn254Groups::gt_scalar_mul(base, Fr::from(j));
        jumps.push(GpuKangarooJump {
            pt: GpuFq12::from_fq12(pt.0),
            dist_lo: j as u64,
            dist_hi: (j >> 64) as u64,
        });
    }

    let mut escape_dists = [0u128; NUM_ESCAPES];
    let mut escape_points = Vec::with_capacity(NUM_ESCAPES);
    let esc_min = (2 * mean_jump).max(1);
    let esc_max = 8u128
        .saturating_mul(mean_jump)
        .max(esc_min.saturating_add(NUM_ESCAPES as u128));
    let esc_range = (esc_max - esc_min).saturating_add(1);
    let mut esc_xof = blake3::Hasher::new()
        .update(b"praxis-kangaroo-escape")
        .update(&w.to_le_bytes())
        .finalize_xof();
    for idx in 0..NUM_ESCAPES {
        let d = loop {
            esc_xof.fill(&mut buf);
            let cand = esc_min + (u128::from_le_bytes(buf) % esc_range);
            if cand > 0 && !escape_dists[..idx].contains(&cand) {
                break cand;
            }
        };
        escape_dists[idx] = d;
        escape_points.push(Bn254Groups::gt_scalar_mul(base, Fr::from(d)));
    }

    let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;
    let steps_per_dispatch = (1u32 << dp_bits).saturating_mul(4).clamp(32, 4096);
    let max_steps_per_walker = ((step_factor * sqrt_w / (n_walkers as f64)).ceil() as u64)
        .saturating_add((1u64 << dp_bits) * 8 + 512);
    let max_dps = (n_walkers * ((steps_per_dispatch as usize >> dp_bits).max(1) * 4 + 8)).max(1024);

    let mut walkers = Vec::with_capacity(n_walkers);
    let stride_pt = Bn254Groups::gt_scalar_mul(base, Fr::from(stride));
    let mut tame_pt = Bn254Groups::gt_scalar_mul(base, Fr::from(w / 2));
    let mut wild_pt = shifted;

    for k_idx_usize in 0..half_walkers {
        let k_idx = k_idx_usize as u128;
        let offset = k_idx.saturating_mul(stride);
        let tame_pos = (w / 2).saturating_add(offset);
        let wild_dist = offset;

        if w == u128::MAX {
            tame_pt = Bn254Groups::gt_scalar_mul(base, Fr::from(tame_pos));
            wild_pt = Bn254Groups::gt_add(
                &shifted,
                &Bn254Groups::gt_scalar_mul(base, Fr::from(wild_dist)),
            );
        }

        let tame_id = (2 * k_idx_usize) as u32;
        walkers.push(GpuKangarooWalker {
            pt: GpuFq12::from_fq12(tame_pt.0),
            dist_lo: tame_pos as u64,
            dist_hi: (tame_pos >> 64) as u64,
            is_tame: 1,
            walker_id: tame_id,
        });

        let wild_id = (2 * k_idx_usize + 1) as u32;
        walkers.push(GpuKangarooWalker {
            pt: GpuFq12::from_fq12(wild_pt.0),
            dist_lo: wild_dist as u64,
            dist_hi: (wild_dist >> 64) as u64,
            is_tame: 0,
            walker_id: wild_id,
        });

        if w != u128::MAX {
            tame_pt = Bn254Groups::gt_add(&tame_pt, &stride_pt);
            wild_pt = Bn254Groups::gt_add(&wild_pt, &stride_pt);
        }
    }

    let params = GpuKangarooParams {
        dp_mask,
        n_walkers: u32::try_from(n_walkers).ok()?,
        steps_per_dispatch,
        max_dps: u32::try_from(max_dps).ok()?,
        _pad: 0,
    };

    let session = ctx
        .metal
        .create_kangaroo_session(&walkers, &jumps, params)?;
    let mut dps: DpTable<PairingOutput<Bn254>> = HashMap::new();
    let mut escapes_taken = vec![0usize; n_walkers];
    let mut steps_run = 0u64;

    while steps_run < max_steps_per_walker {
        let emitted = ctx.metal.step_kangaroo_session(&session)?;
        steps_run = steps_run.saturating_add(steps_per_dispatch as u64);

        let mut need_escape = Vec::new();
        for rec in emitted {
            let pt = PairingOutput(rec.pt.to_fq12());
            let is_tame = rec.is_tame != 0;
            let dist = ((rec.dist_hi as u128) << 64) | (rec.dist_lo as u128);
            let wid = rec.walker_id as usize;
            let key = DpKey(rec.tag, pt);

            if let Some(&(other_tame, other_val)) = dps.get(&key) {
                if other_tame != is_tame {
                    let (tame_pos, wild_dist) = if is_tame {
                        (dist, other_val)
                    } else {
                        (other_val, dist)
                    };
                    if tame_pos >= wild_dist {
                        let s_val = tame_pos - wild_dist;
                        if s_val <= w
                            && let Some(t) = diff_u128_to_i128(s_val, max_abs)
                            && Bn254Groups::gt_scalar_mul(base, i128_to_fr(t)) == *target
                        {
                            return Some(Some(t));
                        }
                    }
                } else if wid < n_walkers {
                    need_escape.push(wid);
                }
            } else {
                dps.insert(key, (is_tame, dist));
            }
        }

        if !need_escape.is_empty() {
            need_escape.sort_unstable();
            need_escape.dedup();
            let mut host_walkers = ctx.metal.read_walkers(&session)?;
            for wid in need_escape {
                let w_state = &mut host_walkers[wid];
                let thread_id = if w_state.is_tame != 0 {
                    wid / 2
                } else {
                    half_walkers + (wid / 2)
                };
                let esc_idx = (thread_id.wrapping_mul(13).wrapping_add(escapes_taken[wid]))
                    & (NUM_ESCAPES - 1);
                escapes_taken[wid] = escapes_taken[wid].wrapping_add(1);

                let cur_pt = PairingOutput(w_state.pt.to_fq12());
                let next_pt = Bn254Groups::gt_add(&cur_pt, &escape_points[esc_idx]);
                let cur_dist = ((w_state.dist_hi as u128) << 64) | (w_state.dist_lo as u128);
                let next_dist = cur_dist.saturating_add(escape_dists[esc_idx]);

                w_state.pt = GpuFq12::from_fq12(next_pt.0);
                w_state.dist_lo = next_dist as u64;
                w_state.dist_hi = (next_dist >> 64) as u64;
            }
            if !ctx.metal.write_walkers(&session, &host_walkers) {
                return None;
            }
        }
    }

    Some(None)
}
