use ark_bn254::Fr;
use ark_ff::{Field, One, Zero};

use crate::forms::{FormOracle, Seed};
use crate::params::Params;

/// Element of the Kummer extension `F_q[X] / (X^n - c0)`, mirroring `Praxis.KPoly`.
pub type KPoly = Vec<Fr>;

/// Raw polynomial product of two `KPoly`s of length `n` (output length `2*n - 1`).
/// Mirrors `Praxis.rawMul` (`Praxis/Kummer.lean`).
pub fn raw_mul(a: &[Fr], b: &[Fr]) -> Vec<Fr> {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    let mut out = vec![Fr::zero(); 2 * n];
    for i in 0..n {
        let ai = a[i];
        if ai.is_zero() {
            continue;
        }
        for j in 0..n {
            out[i + j] += ai * b[j];
        }
    }
    out
}

/// Reduce modulo `X^n - c0`, mirroring `Praxis.reduceP` (`Praxis/Kummer.lean`).
pub fn reduce_p(n: usize, c0: Fr, p: &[Fr]) -> KPoly {
    let mut out = vec![Fr::zero(); n];
    for (e, slot) in out.iter_mut().enumerate().take(n) {
        let lo = p.get(e).copied().unwrap_or_else(Fr::zero);
        let hi = p.get(e + n).copied().unwrap_or_else(Fr::zero);
        *slot = lo + c0 * hi;
    }
    out
}

/// Kummer quotient `e -> p[e + n]`, mirroring `Praxis.quotP` (`Praxis/Kummer.lean`).
pub fn quot_p(n: usize, p: &[Fr]) -> Vec<Fr> {
    let mut out = vec![Fr::zero(); n.saturating_sub(1)];
    for (e, slot) in out.iter_mut().enumerate() {
        *slot = p.get(e + n).copied().unwrap_or_else(Fr::zero);
    }
    out
}

/// Galois / Frobenius automorphism `sigma_s(a)[e] = beta^(s * e) * a[e]`,
/// mirroring `Praxis.frob` / `Praxis.sigma` (`Praxis/Kummer.lean`).
pub fn sigma(beta: Fr, s: usize, a: &[Fr]) -> KPoly {
    let step = beta.pow([s as u64]);
    let mut cur = Fr::one();
    let mut out = Vec::with_capacity(a.len());
    for &ae in a {
        out.push(cur * ae);
        cur *= step;
    }
    out
}

/// Galois automorphism on a vector of vectors (like `v : Fin n -> Vec Fq N`).
pub fn sigma_vecs(beta: Fr, s: usize, a: &[Vec<Fr>]) -> Vec<Vec<Fr>> {
    let step = beta.pow([s as u64]);
    let mut cur = Fr::one();
    let mut out = Vec::with_capacity(a.len());
    for row in a {
        out.push(row.iter().map(|&x| cur * x).collect());
        cur *= step;
    }
    out
}

/// Multiplication in the Kummer field `F_q[X] / (X^n - c0)`, mirroring `Praxis.kmul`.
pub fn kmul(params: &Params, a: &[Fr], b: &[Fr]) -> KPoly {
    reduce_p(params.n, params.c0_fr(), &raw_mul(a, b))
}

/// `zOf v x : Fin n -> F_q` given by `e -> dot(v[e], x)`, mirroring `Praxis.zOf`.
pub fn z_of(v: &[Vec<Fr>], x: &[Fr]) -> KPoly {
    v.iter()
        .map(|ve| ve.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum())
        .collect()
}

/// `lam v s = ∑_{e=0}^{n-1} s^e * v[e]`, mirroring `Praxis.lam` (`Praxis/Kummer.lean`).
pub fn lam(v: &[Vec<Fr>], s: Fr) -> Vec<Fr> {
    let n_cols = v[0].len();
    let mut out = vec![Fr::zero(); n_cols];
    let mut sp = Fr::one();
    for ve in v {
        for (dst, &val) in out.iter_mut().zip(ve.iter()) {
            *dst += sp * val;
        }
        sp *= s;
    }
    out
}

/// Precomputed `U` and `V` weight polynomials for an honest witness `x`:
/// - `u_poly = kmul(z, sigma_{m-1}(z))` (`Uw v x k = u_poly[k]`)
/// - `v_poly = kmul(z, sigma_m(z))` (`Vw v x j = v_poly[2*j]`)
///
/// Mirrors `Praxis.Uw` and `Praxis.Vw` (`Praxis/Kummer.lean`).
#[derive(Clone, Debug)]
pub struct HonestWeights {
    pub z: KPoly,
    pub u_poly: KPoly,
    pub v_poly: KPoly,
}

impl HonestWeights {
    pub fn compute_from_z(params: &Params, beta: Fr, z: KPoly) -> Self {
        let zm1 = sigma(beta, params.m - 1, &z);
        let zm = sigma(beta, params.m, &z);
        let u_poly = kmul(params, &z, &zm1);
        let v_poly = kmul(params, &z, &zm);
        Self { z, u_poly, v_poly }
    }

    pub fn compute_streaming<H: FormOracle + ?Sized>(
        params: &Params,
        beta: Fr,
        form_oracle: &H,
        seed: &Seed,
        x: &[Fr],
    ) -> Self {
        let z = form_oracle.eval_z(params, seed, x);
        Self::compute_from_z(params, beta, z)
    }

    pub fn compute(params: &Params, beta: Fr, v: &[Vec<Fr>], x: &[Fr]) -> Self {
        let z = z_of(v, x);
        Self::compute_from_z(params, beta, z)
    }

    pub fn uw(&self, k: usize) -> Fr {
        self.u_poly.get(k).copied().unwrap_or_else(Fr::zero)
    }

    pub fn vw(&self, j: usize) -> Fr {
        self.v_poly.get(2 * j).copied().unwrap_or_else(Fr::zero)
    }

    /// `wKey v x = Uw v x 0`.
    pub fn w_key(&self) -> Fr {
        self.uw(0)
    }
}
