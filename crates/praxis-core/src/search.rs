use ark_bn254::Fr;
use ark_ff::PrimeField;
use rand::Rng;
use std::collections::HashMap;
use std::hash::Hash;

use crate::groups::BilinearGroups;
use crate::params::{Params, i128_to_fr};

/// Uniform sample from `Fin g x (Fin N -> Fin g)`, mirroring `Praxis.SearchSample`
/// (`Praxis/Search.lean` and `Praxis/Algebra/Definitions/Sampler.lean`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchSample {
    pub w0: u64,
    pub w: Vec<u64>,
}

impl SearchSample {
    pub fn random<R: Rng>(params: &Params, rng: &mut R) -> Self {
        let w0 = rng.gen_range(0..params.g);
        let w = (0..params.n_vars)
            .map(|_| rng.gen_range(0..params.g))
            .collect();
        Self { w0, w }
    }

    /// `centerA (widths P) = (N * (g + 1) + 1) / 2` (exact integer division).
    pub fn center_a(params: &Params) -> i128 {
        let num = (params.n_vars as i128) * (params.g as i128 + 1) + 1;
        num / 2
    }

    /// `rInt w = centeredZ (widths P) w`, length `N + 1`.
    pub fn r_int(&self, params: &Params) -> Vec<i128> {
        debug_assert_eq!(self.w.len(), params.n_vars);
        let center_a = Self::center_a(params);
        let sum_tail: i128 = self.w.iter().map(|&wi| 2i128 + wi as i128).sum();
        let r0 = center_a + (2i128 + self.w0 as i128) - (sum_tail / 2);
        let mut out = Vec::with_capacity(params.n_vars + 1);
        out.push(r0);
        for &wi in &self.w {
            out.push(2i128 + wi as i128);
        }
        out
    }

    /// `rField w = centeredF w`, length `N + 1` in BN254 `Fr`.
    pub fn r_field(&self, params: &Params) -> Vec<Fr> {
        self.r_int(params).into_iter().map(i128_to_fr).collect()
    }
}

/// Exact integer floor `cX (toInt x) = floor(muX x)`, mirroring `Praxis.cX` (`Praxis/Search.lean`).
///
/// Works for any `x` with `x[i] in {0, 1}` (or general small non-negative integer coordinates).
pub fn c_x(params: &Params, x: &[Fr]) -> i128 {
    debug_assert_eq!(x.len(), params.n_vars + 1);
    let center_a = SearchSample::center_a(params);
    // Since g is odd, h = (g + 1) / 2 + 1 is an exact integer.
    let h = (params.g as i128 + 1) / 2 + 1;
    let mut sum_2x_minus_1: i128 = 0;
    for &xi in &x[1..] {
        let limbs = xi.into_bigint().0;
        let val = limbs[0] as i128;
        sum_2x_minus_1 += 2 * val - 1;
    }
    let num = 2 * (center_a + h) + sum_2x_minus_1 * h;
    num.div_euclid(2)
}

/// Exact Baby-Step Giant-Step discrete-log search in `B::GT` for `t in [-max_abs, max_abs]`
/// satisfying `target == t * base`.
///
/// Replaces Lean's naive linear scan `findT` (`Praxis/Dec.lean`) with `O(sqrt(max_abs))`
/// group operations while guaranteeing exact agreement on `[-max_abs, max_abs]`.
pub fn find_t_bsgs<B: BilinearGroups>(target: &B::GT, base: &B::GT, max_abs: u64) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }

    let span = 2u128 * (max_abs as u128) + 1;
    let m = (span as f64).sqrt().ceil() as u64 + 1;

    let mut baby: HashMap<B::GT, u64> = HashMap::with_capacity(m as usize);
    let mut cur = B::gt_zero();
    for j in 0..m {
        baby.entry(cur.clone()).or_insert(j);
        cur = B::gt_add(&cur, base);
    }

    let giant_neg = B::gt_neg(&cur);
    let shift = B::gt_scalar_mul(base, i128_to_fr(max_abs as i128));
    let mut gamma = B::gt_add(target, &shift);

    let max_steps = (span / (m as u128)) + 2;
    for i in 0..max_steps {
        if let Some(&j) = baby.get(&gamma) {
            let s = i * (m as u128) + (j as u128);
            if s < span {
                return Some((s as i128) - (max_abs as i128));
            }
        }
        gamma = B::gt_add(&gamma, &giant_neg);
    }
    None
}

/// Deterministic hash of a `B::GT` element used by Pollard's Kangaroo for jump selection
/// and distinguished-point detection.
fn gt_fingerprint<B: BilinearGroups>(elem: &B::GT) -> u64 {
    let bytes = B::serialize_gt(elem);
    let digest = blake3::hash(&bytes);
    u64::from_le_bytes(digest.as_bytes()[0..8].try_into().unwrap())
}

/// Low-memory Pollard's Kangaroo (lambda) discrete-log search in `B::GT` for
/// `t in [-max_abs, max_abs]` satisfying `target == t * base`.
///
/// Uses distinguished points (DP) and symmetric tame/wild walks with `O(sqrt(max_abs))`
/// expected group operations and negligible memory. Supports `max_abs` up to `u128`
/// (needed for `Params::main_bn254()` where `t_bound ~ 6.8e20`).
pub fn find_t_kangaroo<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }
    if max_abs <= 64 {
        return find_t_bsgs::<B>(target, base, max_abs as u64);
    }

    // Shift interval [-max_abs, max_abs] -> [0, W] where W = 2 * max_abs.
    // Solve `shifted = s * base` for `s in [0, W]`, then `t = s - max_abs`.
    let w = 2u128.saturating_mul(max_abs);
    let shift = B::gt_scalar_mul(base, i128_to_fr(max_abs as i128));
    let shifted = B::gt_add(target, &shift);

    // Choose mean jump size ~ sqrt(W) / 2 and 32 jump buckets.
    const NUM_JUMPS: usize = 32;
    let sqrt_w = (w as f64).sqrt().max(4.0);
    let mean_jump = (sqrt_w / 2.0).max(2.0) as u128;

    // Build well-spread pseudorandom jump sizes in [1, 2*mean_jump] with gcd = 1
    // (critical so tame and wild walks are never trapped in disjoint modular cosets!).
    let mut jump_sizes = [0u128; NUM_JUMPS];
    let mut jump_elems = Vec::with_capacity(NUM_JUMPS);
    let upper = (2 * mean_jump).max(4);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-jumps/v1")
        .update(&w.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for (idx, slot) in jump_sizes.iter_mut().enumerate() {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        *slot = j;
        jump_elems.push(B::gt_scalar_mul(base, i128_to_fr(j as i128)));
    }

    // Distinguished point mask: store roughly 1 in 2^dp_bits steps so DP table stays tiny.
    let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;

    // Tame kangaroo starts at W/2 (i.e., t = 0); Wild kangaroo starts at `shifted` (offset 0).
    // Interleave tame and wild steps so we terminate immediately on first DP collision.
    let mut tame_pos: u128 = w / 2;
    let mut tame_pt = B::gt_scalar_mul(base, i128_to_fr(tame_pos as i128));

    let mut wild_dist: u128 = 0;
    let mut wild_pt = shifted.clone();

    // Maps distinguished GT point -> (is_tame, distance_or_pos).
    let mut dps: HashMap<B::GT, (bool, u128)> = HashMap::new();

    // Generous step budget (~16 * sqrt(W) + 256) to make false negatives negligible for valid targets.
    let max_steps = ((16.0 * sqrt_w) as u64).saturating_add(256);

    for _ in 0..max_steps {
        // Step tame kangaroo
        let fp_t = gt_fingerprint::<B>(&tame_pt);
        if (fp_t & dp_mask) == 0 {
            if let Some(&(other_is_tame, other_val)) = dps.get(&tame_pt) {
                if !other_is_tame && tame_pos >= other_val {
                    let s = tame_pos - other_val;
                    if s <= w {
                        let t = (s as i128) - (max_abs as i128);
                        if B::gt_scalar_mul(base, i128_to_fr(t)) == *target {
                            return Some(t);
                        }
                    }
                }
            } else {
                dps.insert(tame_pt.clone(), (true, tame_pos));
            }
        }
        let j_t = (fp_t as usize) & (NUM_JUMPS - 1);
        tame_pos = tame_pos.saturating_add(jump_sizes[j_t]);
        tame_pt = B::gt_add(&tame_pt, &jump_elems[j_t]);

        // Step wild kangaroo
        let fp_w = gt_fingerprint::<B>(&wild_pt);
        if (fp_w & dp_mask) == 0 {
            if let Some(&(other_is_tame, other_val)) = dps.get(&wild_pt) {
                if other_is_tame && other_val >= wild_dist {
                    let s = other_val - wild_dist;
                    if s <= w {
                        let t = (s as i128) - (max_abs as i128);
                        if B::gt_scalar_mul(base, i128_to_fr(t)) == *target {
                            return Some(t);
                        }
                    }
                }
            } else {
                dps.insert(wild_pt.clone(), (false, wild_dist));
            }
        }
        let j_w = (fp_w as usize) & (NUM_JUMPS - 1);
        wild_dist = wild_dist.saturating_add(jump_sizes[j_w]);
        wild_pt = B::gt_add(&wild_pt, &jump_elems[j_w]);
    }

    None
}

/// Multi-threaded Pollard's Kangaroo discrete-log search using `num_threads` parallel
/// walkers sharing a synchronized distinguished-point table.
pub fn find_t_kangaroo_parallel<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    num_threads: usize,
) -> Option<i128>
where
    B::GT: Eq + Hash + Send + Sync,
{
    if num_threads <= 1 || max_abs <= 1_000 {
        return find_t_kangaroo::<B>(target, base, max_abs);
    }
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }

    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    let w = 2u128.saturating_mul(max_abs);
    let shift = B::gt_scalar_mul(base, i128_to_fr(max_abs as i128));
    let shifted = B::gt_add(target, &shift);

    const NUM_JUMPS: usize = 32;
    let sqrt_w = (w as f64).sqrt().max(4.0);
    let mean_jump = (sqrt_w / 2.0).max(2.0) as u128;
    let upper = (2 * mean_jump).max(4);

    let mut jump_sizes = [0u128; NUM_JUMPS];
    let mut jump_elems = Vec::with_capacity(NUM_JUMPS);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-jumps/v1")
        .update(&w.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for (idx, slot) in jump_sizes.iter_mut().enumerate() {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        *slot = j;
        jump_elems.push(B::gt_scalar_mul(base, i128_to_fr(j as i128)));
    }

    let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;
    let max_steps_per_thread =
        ((16.0 * sqrt_w / (num_threads as f64)).ceil() as u64).saturating_add(512);

    let dps: Mutex<HashMap<B::GT, (bool, u128)>> = Mutex::new(HashMap::new());
    let found_flag = AtomicBool::new(false);
    let answer: Mutex<Option<i128>> = Mutex::new(None);

    let half_threads = (num_threads / 2).max(1);
    std::thread::scope(|s| {
        for tid in 0..(2 * half_threads) {
            let is_tame = tid % 2 == 0;
            let k_idx = (tid / 2) as u128;
            let dps = &dps;
            let found_flag = &found_flag;
            let answer = &answer;
            let jump_elems = &jump_elems;
            let shifted = &shifted;

            s.spawn(move || {
                // Stagger starting positions across threads so each walker explores a fresh trail.
                let offset = k_idx.saturating_mul(mean_jump / (half_threads as u128 + 1) + 1);
                let mut pos_or_dist = if is_tame {
                    (w / 2).saturating_add(offset)
                } else {
                    offset
                };
                let mut pt = if is_tame {
                    B::gt_scalar_mul(base, i128_to_fr(pos_or_dist as i128))
                } else {
                    B::gt_add(shifted, &B::gt_scalar_mul(base, i128_to_fr(offset as i128)))
                };

                for _ in 0..max_steps_per_thread {
                    if found_flag.load(Ordering::Relaxed) {
                        return;
                    }
                    let fp = gt_fingerprint::<B>(&pt);
                    if (fp & dp_mask) == 0 {
                        let mut guard = dps.lock().unwrap();
                        if let Some(&(other_tame, other_val)) = guard.get(&pt) {
                            if other_tame != is_tame {
                                let (tame_pos, wild_dist) = if is_tame {
                                    (pos_or_dist, other_val)
                                } else {
                                    (other_val, pos_or_dist)
                                };
                                if tame_pos >= wild_dist {
                                    let s_val = tame_pos - wild_dist;
                                    if s_val <= w {
                                        let t = (s_val as i128) - (max_abs as i128);
                                        if B::gt_scalar_mul(base, i128_to_fr(t)) == *target {
                                            *answer.lock().unwrap() = Some(t);
                                            found_flag.store(true, Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                }
                            }
                        } else {
                            guard.insert(pt.clone(), (is_tame, pos_or_dist));
                        }
                    }
                    let j = (fp as usize) & (NUM_JUMPS - 1);
                    pos_or_dist = pos_or_dist.saturating_add(jump_sizes[j]);
                    pt = B::gt_add(&pt, &jump_elems[j]);
                }
            });
        }
    });

    answer.into_inner().unwrap()
}

/// Automatically select exact BSGS for small bounds (`<= 2^20`) or low-memory
/// Pollard's Kangaroo for larger bounds.
pub fn find_t_auto<B: BilinearGroups>(target: &B::GT, base: &B::GT, max_abs: u128) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if max_abs <= (1u128 << 20) {
        find_t_bsgs::<B>(target, base, max_abs as u64)
    } else {
        find_t_kangaroo::<B>(target, base, max_abs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groups::{Bn254Groups, ExpGroups};

    #[test]
    fn bsgs_finds_positive_negative_and_zero_t() {
        let base = Fr::from(1234567u64);
        for t in [-30i128, -17, -1, 0, 1, 13, 30] {
            let target = i128_to_fr(t) * base;
            let found = find_t_bsgs::<ExpGroups>(&target, &base, 30);
            assert_eq!(found, Some(t));
        }
        let out_of_range = i128_to_fr(35) * base;
        assert_eq!(find_t_bsgs::<ExpGroups>(&out_of_range, &base, 30), None);
    }

    #[test]
    fn kangaroo_finds_signed_offsets_in_exp_groups() {
        let base = Fr::from(987654321u64);
        let max_abs = 50_000u128;
        for t in [-42_123i128, -1337, -1, 0, 1, 7777, 49_999] {
            let target = i128_to_fr(t) * base;
            let found = find_t_kangaroo::<ExpGroups>(&target, &base, max_abs);
            assert_eq!(found, Some(t), "kangaroo failed at t={t}");
        }
    }

    #[test]
    fn kangaroo_finds_signed_offsets_on_real_bn254_gt() {
        let base = Bn254Groups::enc_t(Fr::from(42u64));
        let max_abs = 1_000u128;
        for t in [-512i128, 0, 389] {
            let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
            let found = find_t_kangaroo::<Bn254Groups>(&target, &base, max_abs);
            assert_eq!(found, Some(t), "BN254 kangaroo failed at t={t}");
        }
    }

    #[test]
    fn parallel_kangaroo_finds_signed_offsets() {
        let base = Fr::from(314159265u64);
        let max_abs = 80_000u128;
        for t in [-71_234i128, -99, 0, 65_432] {
            let target = i128_to_fr(t) * base;
            let found = find_t_kangaroo_parallel::<ExpGroups>(&target, &base, max_abs, 4);
            assert_eq!(found, Some(t), "parallel kangaroo failed at t={t}");
        }
    }
}
