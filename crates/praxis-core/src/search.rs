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
        // Extract canonical integer representative (for Boolean witness this is 0 or 1).
        let limbs = xi.into_bigint().0;
        let val = limbs[0] as i128;
        sum_2x_minus_1 += 2 * val - 1;
    }
    // muX = (center_a + h) + (sum_2x_minus_1 * h) / 2
    // floor(muX) = (2 * (center_a + h) + sum_2x_minus_1 * h).div_euclid(2)
    let num = 2 * (center_a + h) + sum_2x_minus_1 * h;
    num.div_euclid(2)
}

/// Exact Baby-Step Giant-Step discrete-log search in `B::GT` for `t in [-max_abs, max_abs]`
/// satisfying `target == t * base`.
///
/// Replaces Lean's naive linear scan `findT` (`Praxis/Dec.lean`) with `O(sqrt(max_abs))`
/// group operations while guaranteeing exact agreement on `[-t_bound, t_bound]`.
pub fn find_t_bsgs<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u64,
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

    // Search in [0, max_abs] and [-max_abs, -1] simultaneously by shifting:
    // Let shifted = target + max_abs * base, and find s in [0, 2 * max_abs] such that
    // shifted == s * base, then t = s - max_abs.
    let span = 2u128 * (max_abs as u128) + 1;
    let m = (span as f64).sqrt().ceil() as u64 + 1;

    // Baby steps: table[j * base] = j for j in 0..m
    let mut baby: HashMap<B::GT, u64> = HashMap::with_capacity(m as usize);
    let mut cur = B::gt_zero();
    for j in 0..m {
        baby.entry(cur.clone()).or_insert(j);
        cur = B::gt_add(&cur, base);
    }

    // Giant step: -m * base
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groups::ExpGroups;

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
}
