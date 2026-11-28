use ark_bn254::Fr;
use ark_ff::{PrimeField, Zero};

use crate::params::Params;

/// 256-bit seed (`Seed P` in `Praxis/Forms.lean`).
pub type Seed = [u8; 32];

/// Ring element in `R_q = F_q[Y] / (Y^d + 1)`, represented by its `d` coefficients.
pub type Rq = Vec<Fr>;

/// Negacyclic multiplication in `F_q[Y] / (Y^d + 1)`, mirroring `Praxis.rqMul` (`Praxis/Forms.lean`).
pub fn rq_mul(a: &[Fr], b: &[Fr], d: usize) -> Rq {
    debug_assert_eq!(a.len(), d);
    debug_assert_eq!(b.len(), d);
    let mut out = vec![Fr::zero(); d];
    for (j, &aj) in a.iter().enumerate().take(d) {
        if aj.is_zero() {
            continue;
        }
        for (k, &bk) in b.iter().enumerate().take(d) {
            let prod = aj * bk;
            let s = j + k;
            if s < d {
                out[s] += prod;
            } else {
                out[s - d] -= prod;
            }
        }
    }
    out
}

/// Matrix of ring elements `(rows x (1 + cols))`, mirroring `Praxis.FormMatrix`.
/// - `const_col[row]` corresponds to `A(row, none)`
/// - `mat[row][col]` corresponds to `A(row, some col)`
#[derive(Clone, Debug)]
pub struct FormMatrix {
    pub const_col: Vec<Rq>,
    pub mat: Vec<Vec<Rq>>,
}

/// Random oracle `H_seed : Seed -> FormMatrix`, mirroring `Praxis.FormOracle`.
pub trait FormOracle {
    fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix;
}

/// Concrete domain-separated BLAKE3 XOF instantiation of `H_seed`.
#[derive(Clone, Debug, Default)]
pub struct Blake3FormOracle;

impl Blake3FormOracle {
    fn sample_rq(seed: &Seed, row: usize, col: Option<usize>, d: usize) -> Rq {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"zcash-praxis/H_seed/v1");
        hasher.update(seed);
        hasher.update(&(row as u64).to_le_bytes());
        match col {
            None => {
                hasher.update(&[0u8]);
            }
            Some(c) => {
                hasher.update(&[1u8]);
                hasher.update(&(c as u64).to_le_bytes());
            }
        }
        let mut reader = hasher.finalize_xof();
        let mut out = Vec::with_capacity(d);
        let mut buf = [0u8; 64];
        for _ in 0..d {
            reader.fill(&mut buf);
            out.push(Fr::from_le_bytes_mod_order(&buf));
        }
        out
    }
}

impl FormOracle for Blake3FormOracle {
    fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
        let mut const_col = Vec::with_capacity(params.rows);
        let mut mat = Vec::with_capacity(params.rows);
        for row in 0..params.rows {
            const_col.push(Self::sample_rq(seed, row, None, params.ring_d));
            let mut cols = Vec::with_capacity(params.cols);
            for col in 0..params.cols {
                cols.push(Self::sample_rq(seed, row, Some(col), params.ring_d));
            }
            mat.push(cols);
        }
        FormMatrix { const_col, mat }
    }
}

/// Pack witness slice into `slotPoly x j`, mirroring `Praxis.slotPoly` (`Praxis/Forms.lean`).
pub fn slot_poly(params: &Params, x: &[Fr], j: usize) -> Rq {
    let d = params.ring_d;
    let mut out = vec![Fr::zero(); d];
    for (s, slot) in out.iter_mut().enumerate().take(d) {
        let idx = 1 + d * j + s;
        if idx < params.n_vars + 1 {
            *slot = x[idx];
        }
    }
    out
}

/// Evaluate the `e`-th linear form `phi A e x`, mirroring `Praxis.phi` (`Praxis/Forms.lean`).
pub fn phi(params: &Params, a: &FormMatrix, e: usize, x: &[Fr]) -> Fr {
    let d = params.ring_d;
    let block = e / d;
    let offset = e % d;
    if block == 0 {
        if offset == 0 { x[0] } else { Fr::zero() }
    } else if block - 1 < params.rows {
        let row = block - 1;
        let mut acc = x[0] * a.const_col[row][offset];
        for j in 0..params.cols {
            let slot = slot_poly(params, x, j);
            let prod = rq_mul(&a.mat[row][j], &slot, d);
            acc += prod[offset];
        }
        acc
    } else {
        Fr::zero()
    }
}

/// Expand `FormMatrix` into explicit form vectors `v[e][c]` (`e in 0..n`, `c in 0..=N`),
/// mirroring `Praxis.formVec` (`Praxis/Forms.lean`).
///
/// Computed directly from the negacyclic multiplication structure in `O(n * N)` rather than
/// calling `phi` on unit vectors.
pub fn expand_form_vecs(params: &Params, a: &FormMatrix) -> Vec<Vec<Fr>> {
    let d = params.ring_d;
    let n_cols = params.n_vars + 1;
    let mut v = vec![vec![Fr::zero(); n_cols]; params.n];

    // Block 0: e = 0 has v[0][0] = 1, all other entries 0.
    v[0][0] = Fr::from(1u64);

    // Blocks 1..=rows
    for row in 0..params.rows {
        let base_e = (row + 1) * d;
        // Constant column c = 0
        for offset in 0..d {
            v[base_e + offset][0] = a.const_col[row][offset];
        }
        // For column j and slot s, c = 1 + d*j + s contributes to offset = (t + s) mod d
        // with sign +1 if t + s < d, -1 if t + s >= d.
        for j in 0..params.cols {
            let poly = &a.mat[row][j];
            for s in 0..d {
                let c = 1 + d * j + s;
                if c >= n_cols {
                    break;
                }
                for offset in 0..d {
                    if offset >= s {
                        v[base_e + offset][c] = poly[offset - s];
                    } else {
                        v[base_e + offset][c] = -poly[offset + d - s];
                    }
                }
            }
        }
    }

    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_form_vecs_matches_phi_exactly() {
        let params = Params::toy_bn254();
        let oracle = Blake3FormOracle;
        let seed = [42u8; 32];
        let a = oracle.sample_forms(&params, &seed);
        let v = expand_form_vecs(&params, &a);

        let x: Vec<Fr> = (0..=params.n_vars)
            .map(|i| Fr::from((i + 7) as u64))
            .collect();
        for (e, ve) in v.iter().enumerate().take(params.n) {
            let via_phi = phi(&params, &a, e, &x);
            let via_dot: Fr = ve.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            assert_eq!(via_phi, via_dot, "mismatch at form index e={e}");
        }
    }
}
