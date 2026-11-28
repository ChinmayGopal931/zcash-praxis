use ark_bn254::Fr;
use ark_ff::{Field, One, Zero, batch_inversion};
use ark_poly::{DenseUVPolynomial, Polynomial, univariate::DensePolynomial};
use rayon::prelude::*;
use std::collections::HashSet;

use crate::error::{PraxisError, Result};
use crate::params::{Params, compute_bn254_primitive_root, prime_factors};
use crate::relation::{Relation, dot_sparse, form_coeff};

/// Evaluation points for the QAP domain, mirroring `Praxis.RowPoints` (`Praxis/Domain.lean`).
///
/// We use the canonical `place` bijection:
/// - `j = 0 => None` (linear term slot)
/// - `j > 0 => Some(j - 1)` (product term slot `f = j - 1`).
#[derive(Clone, Debug)]
pub struct RowPoints {
    pub col_pt: Vec<Fr>,
    pub rho: Fr,
    pub delta: Vec<Fr>,
    pub mu: Fr,
    pub u: usize,
}

impl RowPoints {
    /// Deterministic construction of an admissible `RowPoints` over BN254 `Fr`
    /// satisfying `RowPoints.Admissible` (`Praxis/Domain.lean`).
    pub fn construct_bn254(params: &Params) -> Result<Self> {
        let mu = compute_bn254_primitive_root(params.c0, params.u)?;
        let n_cols = params.n_vars + 1;

        // Pick col_pt = 1, 2, ..., N + 1, rho = N + 2.
        let mut used: HashSet<Fr> = HashSet::with_capacity(params.d_deg);
        let mut col_pt = Vec::with_capacity(n_cols);
        let mut cursor: u64 = 1;
        for _ in 0..n_cols {
            let pt = Fr::from(cursor);
            used.insert(pt);
            col_pt.push(pt);
            cursor += 1;
        }
        let rho = Fr::from(cursor);
        used.insert(rho);
        cursor += 1;

        // Pick delta_t such that:
        // 1. delta_t^U are pairwise distinct (cosets_distinct),
        // 2. all gate points delta_t * mu^j are disjoint from col_pt, rho, and prior gate points.
        let mut used_cosets: HashSet<Fr> = HashSet::with_capacity(params.gates_max);
        let mut delta = Vec::with_capacity(params.gates_max);
        let mut mu_pows = Vec::with_capacity(params.u);
        let mut cur_mu = Fr::one();
        for _ in 0..params.u {
            mu_pows.push(cur_mu);
            cur_mu *= mu;
        }

        while delta.len() < params.gates_max {
            let cand = Fr::from(cursor);
            cursor += 1;
            if cand.is_zero() {
                continue;
            }
            let coset = cand.pow([params.u as u64]);
            if used_cosets.contains(&coset) {
                continue;
            }
            let mut clash = false;
            for &mp in &mu_pows {
                if used.contains(&(cand * mp)) {
                    clash = true;
                    break;
                }
            }
            if clash {
                continue;
            }
            used_cosets.insert(coset);
            for &mp in &mu_pows {
                used.insert(cand * mp);
            }
            delta.push(cand);
        }

        let pts = Self {
            col_pt,
            rho,
            delta,
            mu,
            u: params.u,
        };
        pts.check_admissible(params)?;
        Ok(pts)
    }

    /// Gate evaluation point `delta[t] * mu^j`.
    pub fn gate_point(&self, t: usize, j: usize) -> Fr {
        self.delta[t] * self.mu.pow([j as u64])
    }

    /// All `D = N + 2 + U * gates_max` points in deterministic order:
    /// `[col_pt[0..=N], rho, gate_point(0, 0..U), ...]`.
    pub fn all_points(&self) -> Vec<Fr> {
        let mut pts = Vec::with_capacity(self.col_pt.len() + 1 + self.delta.len() * self.u);
        pts.extend_from_slice(&self.col_pt);
        pts.push(self.rho);
        for t in 0..self.delta.len() {
            let mut cur = self.delta[t];
            for _ in 0..self.u {
                pts.push(cur);
                cur *= self.mu;
            }
        }
        pts
    }

    /// Verify `RowPoints.Admissible` (`Praxis/Domain.lean`):
    /// - `orderOf mu == U`
    /// - `delta[t]^U` pairwise distinct
    /// - all `D` domain points pairwise distinct.
    pub fn check_admissible(&self, params: &Params) -> Result<()> {
        if self.col_pt.len() != params.n_vars + 1 || self.delta.len() != params.gates_max {
            return Err(PraxisError::InvalidDomain(
                "RowPoints dimensions do not match Params".into(),
            ));
        }
        if self.mu.pow([params.u as u64]) != Fr::one() {
            return Err(PraxisError::InvalidDomain("mu^U != 1".into()));
        }
        for l in prime_factors(params.u as u64) {
            if self.mu.pow([params.u as u64 / l]) == Fr::one() {
                return Err(PraxisError::InvalidDomain(format!(
                    "mu does not have exact order U (failed at prime factor {l})"
                )));
            }
        }
        let mut cosets = HashSet::with_capacity(self.delta.len());
        for &d in &self.delta {
            if !cosets.insert(d.pow([params.u as u64])) {
                return Err(PraxisError::InvalidDomain(
                    "cosets_distinct failed: duplicate delta_t^U".into(),
                ));
            }
        }
        let all = self.all_points();
        let mut seen = HashSet::with_capacity(all.len());
        for &p in &all {
            if !seen.insert(p) {
                return Err(PraxisError::InvalidDomain(
                    "distinct failed: duplicate domain point".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Complete QAP polynomials for a relation `S` on an admissible domain,
/// mirroring `Praxis.QAPData` (`Praxis/QAP.lean`).
#[derive(Clone, Debug)]
pub struct QapData {
    pub points: RowPoints,
    pub a_polys: Vec<DensePolynomial<Fr>>,
    pub b_polys: Vec<DensePolynomial<Fr>>,
    pub z0: DensePolynomial<Fr>,
    pub z: DensePolynomial<Fr>,
    pub l_rho: DensePolynomial<Fr>,
}

/// Honest decryption quotient triple `(hk, ho, R)` satisfying `Praxis.HonestQuotient`.
#[derive(Clone, Debug)]
pub struct HonestQuotient {
    pub hk: DensePolynomial<Fr>,
    pub ho: DensePolynomial<Fr>,
    pub r: DensePolynomial<Fr>,
}

impl QapData {
    /// Build `QapData` via exact Lagrange interpolation (matching `RowPoints.toQAP`).
    ///
    /// Suitable for small/medium circuits and KATs; for full `Params.main` (`D = 3.86M`),
    /// an evaluation-domain / streaming FFT builder should be used instead of dense `O(D^2)`
    /// Lagrange interpolation.
    pub fn from_relation(params: &Params, points: RowPoints, rel: &Relation<Fr>) -> Result<Self> {
        rel.check_in_shape(params)?;
        points.check_admissible(params)?;

        let all_pts = points.all_points();
        let d_deg = all_pts.len();
        debug_assert_eq!(d_deg, params.d_deg);

        // Z0(X) = (X - rho) * prod_j (X - col_pt[j])
        let mut z0_roots = Vec::with_capacity(points.col_pt.len() + 1);
        z0_roots.push(points.rho);
        z0_roots.extend_from_slice(&points.col_pt);
        let z0 = poly_from_roots(&z0_roots);

        // Z(X) = prod_{p in all_pts \ {rho}} (X - p)
        let mut z_roots = Vec::with_capacity(d_deg - 1);
        z_roots.extend_from_slice(&points.col_pt);
        for t in 0..params.gates_max {
            for j in 0..params.u {
                z_roots.push(points.gate_point(t, j));
            }
        }
        let z = poly_from_roots(&z_roots);

        // Precompute Lagrange basis polynomials on `all_pts` in O(D^2) using
        // `L_k(X) = (W(X) / (X - x_k)) / W'(x_k)` where `W(X) = prod (X - x_m)`.
        let w_all = poly_from_roots(&all_pts);
        let w_deriv = poly_derivative(&w_all);
        let mut basis = Vec::with_capacity(d_deg);
        for &xk in &all_pts {
            let (q_k, rem) = poly_div_linear(&w_all, xk);
            debug_assert!(rem.is_zero());
            let inv_denom = w_deriv.evaluate(&xk).inverse().expect("distinct points");
            basis.push(poly_scale(&q_k, inv_denom));
        }

        let rho_idx = params.n_vars + 1;
        let l_rho = basis[rho_idx].clone();

        // Precompute Z0(gate_point(t, j))
        let mut z0_gate = vec![vec![Fr::zero(); params.u]; params.gates_max];
        for (t, row) in z0_gate.iter_mut().enumerate().take(params.gates_max) {
            for (j, slot) in row.iter_mut().enumerate().take(params.u) {
                *slot = z0.evaluate(&points.gate_point(t, j));
            }
        }

        // Build A_i and B_i via linear combinations of Lagrange basis polynomials.
        let n_cols = params.n_vars + 1;
        let mut a_polys = Vec::with_capacity(n_cols);
        let mut b_polys = Vec::with_capacity(n_cols);

        for i in 0..n_cols {
            let mut a_vals = vec![Fr::zero(); d_deg];
            let mut b_vals = vec![Fr::zero(); d_deg];

            // Column points (indices 0..=N)
            for j in 0..n_cols {
                a_vals[j] = if j == 0 {
                    Fr::zero()
                } else if i == j {
                    Fr::one()
                } else if i == 0 {
                    -Fr::one()
                } else {
                    Fr::zero()
                };
                b_vals[j] = if i == j { Fr::one() } else { Fr::zero() };
            }

            // rho (index N + 1)
            let e0_i = if i == 0 { Fr::one() } else { Fr::zero() };
            a_vals[rho_idx] = e0_i;
            b_vals[rho_idx] = e0_i;

            // Gate points (index N + 2 + t * U + j)
            for (t, z0_row) in z0_gate.iter().enumerate().take(params.gates_max) {
                let gate = &rel.gates[t];
                for (j, &z0d) in z0_row.iter().enumerate().take(params.u) {
                    let idx = rho_idx + 1 + t * params.u + j;
                    if j == 0 {
                        // place(0) = None => (z0d * e0(i), -linear[i])
                        a_vals[idx] = z0d * e0_i;
                        b_vals[idx] = -form_coeff(&gate.linear, i);
                    } else {
                        let f = j - 1;
                        if f < gate.products() {
                            a_vals[idx] = z0d * form_coeff(&gate.left[f], i);
                            b_vals[idx] = form_coeff(&gate.right[f], i);
                        }
                    }
                }
            }

            a_polys.push(linear_comb_polys(&basis, &a_vals));
            b_polys.push(linear_comb_polys(&basis, &b_vals));
        }

        Ok(Self {
            points,
            a_polys,
            b_polys,
            z0,
            z,
            l_rho,
        })
    }

    /// Evaluate `zCell(is_key_cell)` at `tau`: `Z(tau) * (tau - rho)` if key cell, else `Z(tau)`.
    pub fn eval_z_cell(&self, is_key_cell: bool, tau: Fr) -> Fr {
        let z_tau = self.z.evaluate(&tau);
        if is_key_cell {
            z_tau * (tau - self.points.rho)
        } else {
            z_tau
        }
    }

    /// Compute `Ax(X) = ∑ x_i A_i(X)`.
    pub fn ax(&self, x: &[Fr]) -> DensePolynomial<Fr> {
        linear_comb_polys(&self.a_polys, x)
    }

    /// Compute `Bx(X) = ∑ x_i B_i(X)`.
    pub fn bx(&self, x: &[Fr]) -> DensePolynomial<Fr> {
        linear_comb_polys(&self.b_polys, x)
    }

    /// Constructively compute `(hk, ho, R)` satisfying `Praxis.HonestQuotient` (`Praxis/QAP.lean`):
    /// - `Ax * Bx - L_rho = hk * (Z * (X - rho)) + Z0 * R`
    /// - `Ax * Bx = ho * Z + Z0 * R`
    /// - `AllowedRem R`: `deg(R) < U * gates_max` and `R.coeff(k) == 0` whenever `U | k`.
    pub fn honest_quot(
        &self,
        params: &Params,
        rel: &Relation<Fr>,
        x: &[Fr],
    ) -> Result<HonestQuotient> {
        if !rel.is_witness(x) {
            return Err(PraxisError::InvalidWitness(
                "x does not satisfy relation Sat".into(),
            ));
        }

        // 1. Interpolate R on the gate points {delta_t * mu^j} with target values
        //    val(t, j) = (Ax(p) * Bx(p)) / Z0(p).
        let n_gate_pts = params.gates_max * params.u;
        let mut gate_pts = Vec::with_capacity(n_gate_pts);
        let mut r_vals = Vec::with_capacity(n_gate_pts);
        for t in 0..params.gates_max {
            let gate = &rel.gates[t];
            for j in 0..params.u {
                gate_pts.push(self.points.gate_point(t, j));
                let val = if j == 0 {
                    -(x[0] * dot_sparse(&gate.linear, x))
                } else {
                    let f = j - 1;
                    if f < gate.products() {
                        dot_sparse(&gate.left[f], x) * dot_sparse(&gate.right[f], x)
                    } else {
                        Fr::zero()
                    }
                };
                r_vals.push(val);
            }
        }
        let r = lagrange_interpolate(&gate_pts, &r_vals);

        // Verify AllowedRem R
        if r.coeffs.len() > n_gate_pts {
            return Err(PraxisError::DecryptionError(
                "AllowedRem violated: deg(R) >= U * gates_max".into(),
            ));
        }
        for (k, &c) in r.coeffs.iter().enumerate() {
            if k % params.u == 0 && !c.is_zero() {
                return Err(PraxisError::DecryptionError(format!(
                    "AllowedRem violated: non-zero R coeff at multiple {k} of U"
                )));
            }
        }

        // 2. Exact polynomial division for ho and hk.
        let ax = self.ax(x);
        let bx = self.bx(x);
        let ax_bx = &ax * &bx;
        let z0_r = &self.z0 * &r;

        let num_o = &ax_bx - &z0_r;
        let (ho, rem_o) = poly_div_rem(&num_o, &self.z);
        if !rem_o.is_zero() {
            return Err(PraxisError::DecryptionError(
                "HonestQuotient failed: Z does not divide Ax*Bx - Z0*R".into(),
            ));
        }

        let x_minus_rho = DensePolynomial::from_coefficients_vec(vec![-self.points.rho, Fr::one()]);
        let z_key = &self.z * &x_minus_rho;
        let num_k = &num_o - &self.l_rho;
        let (hk, rem_k) = poly_div_rem(&num_k, &z_key);
        if !rem_k.is_zero() {
            return Err(PraxisError::DecryptionError(
                "HonestQuotient failed: Z*(X-rho) does not divide Ax*Bx - L_rho - Z0*R".into(),
            ));
        }

        Ok(HonestQuotient { hk, ho, r })
    }
}

/// Evaluations of all QAP polynomials at a single point `tau`, computed in `O(D + nnz(S))`
/// without ever materializing dense `A_i(X)` / `B_i(X)` polynomials.
#[derive(Clone, Debug)]
pub struct QapTauEval {
    pub a_tau: Vec<Fr>,
    pub b_tau: Vec<Fr>,
    pub z0_tau: Fr,
    pub z_tau: Fr,
    pub l_rho_tau: Fr,
    pub tau_minus_rho: Fr,
}

impl QapTauEval {
    pub fn z_cell(&self, is_key_cell: bool) -> Fr {
        if is_key_cell {
            self.z_tau * self.tau_minus_rho
        } else {
            self.z_tau
        }
    }
}

/// Scalable barycentric / sparse QAP representation (`O(D)` memory instead of `O(N * D)`),
/// supporting `O(D + nnz(S))` encryption evaluation at any `tau` and direct witness-only
/// `honest_quot` computation for decryption.
#[derive(Clone, Debug)]
pub struct SparseQap {
    pub points: RowPoints,
    pub all_pts: Vec<Fr>,
    /// Barycentric weights `w_k = 1 / W'(x_k)` where `W(X) = prod_{m=0}^{D-1} (X - x_m)`.
    pub bary_weights: Vec<Fr>,
    /// Precomputed `Z0(gate_point(t, j))` (`gates_max x U`).
    pub z0_gate: Vec<Vec<Fr>>,
    pub z0: DensePolynomial<Fr>,
    pub z: DensePolynomial<Fr>,
    pub w_all: DensePolynomial<Fr>,
}

impl SparseQap {
    /// Build a `SparseQap` for an admissible `RowPoints` domain (independent of the specific relation `S`).
    pub fn new(params: &Params, points: RowPoints) -> Result<Self> {
        points.check_admissible(params)?;
        let all_pts = points.all_points();

        // Z0(X) = (X - rho) * prod_j (X - col_pt[j])
        let mut z0_roots = Vec::with_capacity(points.col_pt.len() + 1);
        z0_roots.push(points.rho);
        z0_roots.extend_from_slice(&points.col_pt);
        let z0 = poly_from_roots(&z0_roots);

        // Z(X) = prod_{p != rho} (X - p)
        let mut z_roots = Vec::with_capacity(all_pts.len() - 1);
        z_roots.extend_from_slice(&points.col_pt);
        for t in 0..params.gates_max {
            for j in 0..params.u {
                z_roots.push(points.gate_point(t, j));
            }
        }
        let z = poly_from_roots(&z_roots);

        let x_minus_rho = DensePolynomial::from_coefficients_vec(vec![-points.rho, Fr::one()]);
        let w_all = &z * &x_minus_rho;
        let w_deriv = poly_derivative(&w_all);

        let mut bary_weights: Vec<Fr> = all_pts.par_iter().map(|pt| w_deriv.evaluate(pt)).collect();
        batch_inversion(&mut bary_weights);

        let z0_gate: Vec<Vec<Fr>> = (0..params.gates_max)
            .into_par_iter()
            .map(|t| {
                (0..params.u)
                    .map(|j| z0.evaluate(&points.gate_point(t, j)))
                    .collect()
            })
            .collect();

        Ok(Self {
            points,
            all_pts,
            bary_weights,
            z0_gate,
            z0,
            z,
            w_all,
        })
    }

    /// Evaluate `A_0(tau)..A_N(tau)`, `B_0(tau)..B_N(tau)`, `Z0(tau)`, `Z(tau)`, and `L_rho(tau)`
    /// in `O(D + nnz(S))` field operations using barycentric Lagrange weights.
    pub fn eval_at_tau(&self, params: &Params, rel: &Relation<Fr>, tau: Fr) -> Result<QapTauEval> {
        rel.check_in_shape(params)?;
        let d_deg = self.all_pts.len();
        let n_cols = params.n_vars + 1;
        let rho_idx = n_cols;

        let mut diffs: Vec<Fr> = self.all_pts.iter().map(|&pt| tau - pt).collect();
        if diffs.iter().any(|d| d.is_zero()) {
            return Err(PraxisError::EncryptionError(
                "tau coincides with a QAP domain point".into(),
            ));
        }
        let mut w_tau = Fr::one();
        for &d in &diffs {
            w_tau *= d;
        }
        let mut z0_tau = diffs[rho_idx];
        for &d in &diffs[0..n_cols] {
            z0_tau *= d;
        }
        let tau_minus_rho = diffs[rho_idx];

        // Batch-invert all (tau - x_k) in one inversion!
        batch_inversion(&mut diffs);
        let l_vals: Vec<Fr> = (0..d_deg)
            .map(|k| w_tau * self.bary_weights[k] * diffs[k])
            .collect();
        let z_tau = w_tau * diffs[rho_idx];
        let l_rho_tau = l_vals[rho_idx];

        let mut a_tau = vec![Fr::zero(); n_cols];
        let mut b_tau = vec![Fr::zero(); n_cols];

        // Column points j = 0..=N
        for j in 0..n_cols {
            let lj = l_vals[j];
            if j > 0 {
                a_tau[j] += lj;
                a_tau[0] -= lj;
            }
            b_tau[j] += lj;
        }

        // rho point
        a_tau[0] += l_rho_tau;
        b_tau[0] += l_rho_tau;

        // Gate points (sparse single pass!)
        for t in 0..params.gates_max {
            let gate = &rel.gates[t];
            for j in 0..params.u {
                let k = rho_idx + 1 + t * params.u + j;
                let lk = l_vals[k];
                let z0d = self.z0_gate[t][j];
                if j == 0 {
                    a_tau[0] += z0d * lk;
                    for &(i, c) in &gate.linear {
                        b_tau[i] -= c * lk;
                    }
                } else {
                    let f = j - 1;
                    if f < gate.products() {
                        let scale_a = z0d * lk;
                        for &(i, c) in &gate.left[f] {
                            a_tau[i] += c * scale_a;
                        }
                        for &(i, c) in &gate.right[f] {
                            b_tau[i] += c * lk;
                        }
                    }
                }
            }
        }

        Ok(QapTauEval {
            a_tau,
            b_tau,
            z0_tau,
            z_tau,
            l_rho_tau,
            tau_minus_rho,
        })
    }

    /// Compute `(hk, ho, R)` for an honest witness `x` directly from `SparseQap`
    /// (interpolating only `Ax`, `Bx`, `L_rho`, and `R` instead of all `2*(N+1)` polynomials).
    pub fn honest_quot(
        &self,
        params: &Params,
        rel: &Relation<Fr>,
        x: &[Fr],
    ) -> Result<HonestQuotient> {
        if !rel.is_witness(x) {
            return Err(PraxisError::InvalidWitness(
                "x does not satisfy relation Sat".into(),
            ));
        }
        let d_deg = self.all_pts.len();
        let n_cols = params.n_vars + 1;
        let rho_idx = n_cols;

        // 1. Evaluate Ax, Bx on all D points, and R on the gate points
        let mut ax_vals = vec![Fr::zero(); d_deg];
        let mut bx_vals = vec![Fr::zero(); d_deg];
        for j in 0..n_cols {
            ax_vals[j] = if j == 0 { Fr::zero() } else { x[j] - x[0] };
            bx_vals[j] = x[j];
        }
        ax_vals[rho_idx] = x[0];
        bx_vals[rho_idx] = x[0];

        let n_gate_pts = params.gates_max * params.u;
        let mut gate_pts = Vec::with_capacity(n_gate_pts);
        let mut r_vals = Vec::with_capacity(n_gate_pts);
        for t in 0..params.gates_max {
            let gate = &rel.gates[t];
            for j in 0..params.u {
                let k = rho_idx + 1 + t * params.u + j;
                let z0d = self.z0_gate[t][j];
                gate_pts.push(self.all_pts[k]);
                if j == 0 {
                    let lin = dot_sparse(&gate.linear, x);
                    ax_vals[k] = z0d * x[0];
                    bx_vals[k] = -lin;
                    r_vals.push(-(x[0] * lin));
                } else {
                    let f = j - 1;
                    if f < gate.products() {
                        let lv = dot_sparse(&gate.left[f], x);
                        let rv = dot_sparse(&gate.right[f], x);
                        ax_vals[k] = z0d * lv;
                        bx_vals[k] = rv;
                        r_vals.push(lv * rv);
                    } else {
                        r_vals.push(Fr::zero());
                    }
                }
            }
        }

        // 2. Interpolate R on gate_pts, and Ax, Bx on all_pts using precomputed w_all & bary_weights
        let r = lagrange_interpolate(&gate_pts, &r_vals);
        for (k, &c) in r.coeffs.iter().enumerate() {
            if k % params.u == 0 && !c.is_zero() {
                return Err(PraxisError::DecryptionError(format!(
                    "AllowedRem violated at k={k}"
                )));
            }
        }

        let ax = self.interpolate_on_all_pts(&ax_vals);
        let bx = self.interpolate_on_all_pts(&bx_vals);

        let (q_rho, _) = poly_div_linear(&self.w_all, self.all_pts[rho_idx]);
        let l_rho = poly_scale(&q_rho, self.bary_weights[rho_idx]);

        let ax_bx = &ax * &bx;
        let z0_r = &self.z0 * &r;
        let num_o = &ax_bx - &z0_r;
        let (ho, rem_o) = poly_div_rem(&num_o, &self.z);
        if !rem_o.is_zero() {
            return Err(PraxisError::DecryptionError(
                "SparseQap::honest_quot: Z does not divide Ax*Bx - Z0*R".into(),
            ));
        }

        let num_k = &num_o - &l_rho;
        let (hk, rem_k) = poly_div_rem(&num_k, &self.w_all);
        if !rem_k.is_zero() {
            return Err(PraxisError::DecryptionError(
                "SparseQap::honest_quot: Z*(X-rho) does not divide Ax*Bx - L_rho - Z0*R".into(),
            ));
        }

        Ok(HonestQuotient { hk, ho, r })
    }

    fn interpolate_on_all_pts(&self, vals: &[Fr]) -> DensePolynomial<Fr> {
        let d_deg = self.all_pts.len();
        let acc: Vec<Fr> = (0..d_deg)
            .into_par_iter()
            .filter(|&k| !vals[k].is_zero())
            .fold(
                || vec![Fr::zero(); d_deg],
                |mut local, k| {
                    let (q_k, _) = poly_div_linear(&self.w_all, self.all_pts[k]);
                    let scale = vals[k] * self.bary_weights[k];
                    for (i, &c) in q_k.coeffs.iter().enumerate() {
                        local[i] += scale * c;
                    }
                    local
                },
            )
            .reduce(
                || vec![Fr::zero(); d_deg],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += src;
                    }
                    a
                },
            );
        DensePolynomial::from_coefficients_vec(acc)
    }
}

/// Return coefficient `k` of a polynomial (0 if `k >= coeffs.len()`).
pub fn poly_coeff(p: &DensePolynomial<Fr>, k: usize) -> Fr {
    p.coeffs.get(k).copied().unwrap_or_else(Fr::zero)
}

/// Build monic polynomial `prod_i (X - roots[i])`.
pub fn poly_from_roots(roots: &[Fr]) -> DensePolynomial<Fr> {
    if roots.is_empty() {
        return DensePolynomial::from_coefficients_vec(vec![Fr::one()]);
    }
    if roots.len() == 1 {
        return DensePolynomial::from_coefficients_vec(vec![-roots[0], Fr::one()]);
    }
    let mid = roots.len() / 2;
    let left = poly_from_roots(&roots[..mid]);
    let right = poly_from_roots(&roots[mid..]);
    &left * &right
}

/// Formal derivative `p'(X)`.
pub fn poly_derivative(p: &DensePolynomial<Fr>) -> DensePolynomial<Fr> {
    if p.coeffs.len() <= 1 {
        return DensePolynomial::zero();
    }
    let mut coeffs = Vec::with_capacity(p.coeffs.len() - 1);
    for (i, &c) in p.coeffs.iter().enumerate().skip(1) {
        coeffs.push(c * Fr::from(i as u64));
    }
    DensePolynomial::from_coefficients_vec(coeffs)
}

/// Synthetic division of `p(X)` by `(X - a)`, returning `(quotient, remainder)`.
pub fn poly_div_linear(p: &DensePolynomial<Fr>, a: Fr) -> (DensePolynomial<Fr>, Fr) {
    if p.coeffs.is_empty() {
        return (DensePolynomial::zero(), Fr::zero());
    }
    let n = p.coeffs.len();
    if n == 1 {
        return (DensePolynomial::zero(), p.coeffs[0]);
    }
    let mut q = vec![Fr::zero(); n - 1];
    let mut carry = p.coeffs[n - 1];
    q[n - 2] = carry;
    for i in (1..n - 1).rev() {
        carry = p.coeffs[i] + carry * a;
        q[i - 1] = carry;
    }
    let rem = p.coeffs[0] + carry * a;
    (DensePolynomial::from_coefficients_vec(q), rem)
}

/// Scale polynomial by scalar `s`.
pub fn poly_scale(p: &DensePolynomial<Fr>, s: Fr) -> DensePolynomial<Fr> {
    if s.is_zero() || p.is_zero() {
        return DensePolynomial::zero();
    }
    DensePolynomial::from_coefficients_vec(p.coeffs.iter().map(|&c| c * s).collect())
}

/// Compute `∑ weights[k] * polys[k]`.
pub fn linear_comb_polys(polys: &[DensePolynomial<Fr>], weights: &[Fr]) -> DensePolynomial<Fr> {
    let max_len = polys.iter().map(|p| p.coeffs.len()).max().unwrap_or(0);
    let mut acc = vec![Fr::zero(); max_len];
    for (p, &w) in polys.iter().zip(weights.iter()) {
        if w.is_zero() {
            continue;
        }
        for (i, &c) in p.coeffs.iter().enumerate() {
            acc[i] += w * c;
        }
    }
    DensePolynomial::from_coefficients_vec(acc)
}

/// Lagrange interpolation through `(xs[k], ys[k])` in `O(m^2)`.
pub fn lagrange_interpolate(xs: &[Fr], ys: &[Fr]) -> DensePolynomial<Fr> {
    debug_assert_eq!(xs.len(), ys.len());
    let m = xs.len();
    if m == 0 {
        return DensePolynomial::zero();
    }
    let w = poly_from_roots(xs);
    let w_deriv = poly_derivative(&w);
    let mut acc = vec![Fr::zero(); m];
    for k in 0..m {
        if ys[k].is_zero() {
            continue;
        }
        let (q_k, _) = poly_div_linear(&w, xs[k]);
        let scale = ys[k] * w_deriv.evaluate(&xs[k]).inverse().expect("distinct xs");
        for (i, &c) in q_k.coeffs.iter().enumerate() {
            acc[i] += scale * c;
        }
    }
    DensePolynomial::from_coefficients_vec(acc)
}

/// Exact polynomial long division `a = q * b + r` with `deg(r) < deg(b)`.
pub fn poly_div_rem(
    a: &DensePolynomial<Fr>,
    b: &DensePolynomial<Fr>,
) -> (DensePolynomial<Fr>, DensePolynomial<Fr>) {
    assert!(!b.is_zero(), "division by zero polynomial");
    if a.is_zero() || a.degree() < b.degree() {
        return (DensePolynomial::zero(), a.clone());
    }
    let b_deg = b.degree();
    let b_lead_inv = b.coeffs[b_deg].inverse().expect("non-zero leading coeff");
    let mut rem = a.coeffs.clone();
    let q_len = a.degree() - b_deg + 1;
    let mut q = vec![Fr::zero(); q_len];

    for i in (b_deg..rem.len()).rev() {
        let c = rem[i];
        if c.is_zero() {
            continue;
        }
        let factor = c * b_lead_inv;
        let shift = i - b_deg;
        q[shift] = factor;
        for (j, &bj) in b.coeffs.iter().enumerate().take(b_deg + 1) {
            rem[shift + j] -= factor * bj;
        }
    }

    (
        DensePolynomial::from_coefficients_vec(q),
        DensePolynomial::from_coefficients_vec(rem),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_qap_matches_dense_qap_exactly() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        rel.gates[1].linear = vec![
            (0, -Fr::one()),
            (1, Fr::one()),
            (2, Fr::one()),
            (4, -Fr::one()),
        ];
        let x = Relation::<Fr>::witness_from_bits(&[true, false, false, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse = SparseQap::new(&params, pts).unwrap();

        let tau = Fr::from(999_999u64);
        let ev = sparse.eval_at_tau(&params, &rel, tau).unwrap();
        for i in 0..=params.n_vars {
            assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau), "A_{i}(tau)");
            assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau), "B_{i}(tau)");
        }
        assert_eq!(ev.z0_tau, dense.z0.evaluate(&tau));
        assert_eq!(ev.z_tau, dense.z.evaluate(&tau));
        assert_eq!(ev.l_rho_tau, dense.l_rho.evaluate(&tau));

        let q_dense = dense.honest_quot(&params, &rel, &x).unwrap();
        let q_sparse = sparse.honest_quot(&params, &rel, &x).unwrap();
        assert_eq!(q_dense.hk, q_sparse.hk);
        assert_eq!(q_dense.ho, q_sparse.ho);
        assert_eq!(q_dense.r, q_sparse.r);
    }
}
