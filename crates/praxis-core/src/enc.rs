use ark_bn254::Fr;
use ark_ff::{FftField, Field, One, PrimeField, Zero};
use ark_poly::Polynomial;
use rand::Rng;
use rayon::prelude::*;

use crate::error::{PraxisError, Result};
use crate::forms::{FormOracle, Seed};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::BilinearGroups;
use crate::keys::{Header, Kdf, Msg};
use crate::params::Params;
use crate::published::{CrossIdx, Sector, count_g1, count_g2};
use crate::qap::{QapData, RowPoints, SparseQap};
use crate::relation::Relation;
use crate::search::SearchSample;

/// Scalable public parameters backed by `SparseQap` (`O(D)` memory instead of `O(N * D)`).
#[derive(Clone, Debug)]
pub struct SparsePublicParams<F: PrimeField + FftField = Fr> {
    pub params: Params,
    pub relation: Relation<F>,
    pub qap: SparseQap<F>,
    pub beta: F,
}

impl<F: PrimeField + FftField> SparsePublicParams<F> {
    pub fn setup(params: Params, relation: Relation<F>, qap: SparseQap<F>) -> Result<Self> {
        params.validate_for_field::<F>()?;
        relation.check_in_shape(&params)?;
        qap.points.check_admissible(&params)?;
        let beta = params.beta_field::<F>()?;
        Ok(Self {
            params,
            relation,
            qap,
            beta,
        })
    }
}

/// Public parameters `pp = (S, qap)`, mirroring `Praxis.PublicParams` (`Praxis/Enc.lean`).
#[derive(Clone, Debug)]
pub struct PublicParams<F: PrimeField + FftField = Fr> {
    pub params: Params,
    pub relation: Relation<F>,
    pub qap: QapData<F>,
    pub beta: F,
}

impl<F: PrimeField + FftField> PublicParams<F> {
    pub fn setup(params: Params, relation: Relation<F>, qap: QapData<F>) -> Result<Self> {
        params.validate_for_field::<F>()?;
        relation.check_in_shape(&params)?;
        qap.points.check_admissible(&params)?;
        let beta = params.beta_field::<F>()?;
        Ok(Self {
            params,
            relation,
            qap,
            beta,
        })
    }
}

/// All 16 scalar coins of `Praxis.ScalarCoin` (`Praxis/Enc.lean`).
#[derive(Clone, Debug)]
pub struct ScalarCoins<F: PrimeField + FftField = Fr> {
    pub tau: F,
    pub om12: F,
    pub om22: F,
    pub zeta: F,
    pub zeta_p: F,
    pub zeta4: F,
    pub pi: F,
    pub b_e: F,
    pub b_o: F,
    pub b_v: F,
    pub c1: F,
    pub c2: F,
    pub c3: F,
    pub u: F,
    pub alpha: F,
    pub eps: F,
}

/// Full encryption randomness `Coins P = (y, r_sample, scalars)`, mirroring `Praxis.Coins`.
#[derive(Clone, Debug)]
pub struct Coins<F: PrimeField + FftField = Fr> {
    pub y: Vec<F>,
    pub search: SearchSample,
    pub s: ScalarCoins<F>,
}

/// `O(1)`-allocation exact membership test `cand in points.all_points()`.
///
/// For any admissible `RowPoints`, `mu` has exact order `u` in `F*`, so the `u` roots of
/// `X^u - delta[t]^u = 0` are precisely `{delta[t] * mu^j : 0 <= j < u}`.
pub(crate) fn row_points_contains<F: PrimeField + FftField>(
    points: &RowPoints<F>,
    cand: F,
) -> bool {
    if cand == points.rho {
        return true;
    }
    if points.u > 0 {
        let u_exp = [points.u as u64];
        let cand_u = cand.pow(u_exp);
        let in_gates = if points.delta.len() >= 1024 {
            points.delta.par_iter().any(|d| d.pow(u_exp) == cand_u)
        } else {
            points.delta.iter().any(|d| d.pow(u_exp) == cand_u)
        };
        if in_gates {
            return true;
        }
    }
    if points.col_pt.len() >= 16_384 {
        points.col_pt.par_iter().any(|&p| p == cand)
    } else {
        points.col_pt.contains(&cand)
    }
}

/// Zero-inversion test for `eps == 0 || exists j in 0..k1, eps == -(beta^(2*j))^-1`.
/// Since `beta != 0`, `eps == -(beta^(2*j))^-1 <=> eps * beta^(2*j) == -1`.
pub(crate) fn is_forbidden_eps<F: Field>(eps: F, beta: F, k1: usize) -> bool {
    if eps.is_zero() {
        return true;
    }
    let beta2 = beta.square();
    let neg_one = -F::one();
    let mut val = eps;
    for _ in 0..k1 {
        if val == neg_one {
            return true;
        }
        val *= beta2;
    }
    false
}

impl<F: PrimeField + FftField> Coins<F> {
    /// Sample uniformly random valid coins satisfying `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn sample_valid<R: Rng>(pp: &PublicParams<F>, rng: &mut R) -> Self {
        let p = &pp.params;

        let y: Vec<F> = (0..=p.n_vars).map(|_| F::rand(rng)).collect();
        let search = SearchSample::random(p, rng);

        let sample_nonzero = |rng: &mut R| -> F {
            loop {
                let v = F::rand(rng);
                if !v.is_zero() {
                    return v;
                }
            }
        };

        let tau = loop {
            let cand = F::rand(rng);
            if !row_points_contains(&pp.qap.points, cand) {
                break cand;
            }
        };

        let eps = loop {
            let cand = F::rand(rng);
            if !is_forbidden_eps(cand, pp.beta, p.k1) {
                break cand;
            }
        };

        let s = ScalarCoins {
            tau,
            om12: F::rand(rng),
            om22: sample_nonzero(rng),
            zeta: sample_nonzero(rng),
            zeta_p: sample_nonzero(rng),
            zeta4: sample_nonzero(rng),
            pi: sample_nonzero(rng),
            b_e: sample_nonzero(rng),
            b_o: sample_nonzero(rng),
            b_v: sample_nonzero(rng),
            c1: sample_nonzero(rng),
            c2: sample_nonzero(rng),
            c3: sample_nonzero(rng),
            u: sample_nonzero(rng),
            alpha: sample_nonzero(rng),
            eps,
        };

        let coins = Self { y, search, s };
        debug_assert!(coins.check_valid(pp).is_ok());
        coins
    }

    /// Sample uniformly random valid coins satisfying `Praxis.ValidCoins` for `SparsePublicParams`.
    pub fn sample_valid_sparse<R: Rng>(pp: &SparsePublicParams<F>, rng: &mut R) -> Self {
        let p = &pp.params;
        let y: Vec<F> = (0..=p.n_vars).map(|_| F::rand(rng)).collect();
        let search = SearchSample::random(p, rng);

        let sample_nonzero = |rng: &mut R| -> F {
            loop {
                let v = F::rand(rng);
                if !v.is_zero() {
                    return v;
                }
            }
        };

        let tau = loop {
            let cand = F::rand(rng);
            if !row_points_contains(&pp.qap.points, cand) {
                break cand;
            }
        };

        let eps = loop {
            let cand = F::rand(rng);
            if !is_forbidden_eps(cand, pp.beta, p.k1) {
                break cand;
            }
        };

        Self {
            y,
            search,
            s: ScalarCoins {
                tau,
                om12: F::rand(rng),
                om22: sample_nonzero(rng),
                zeta: sample_nonzero(rng),
                zeta_p: sample_nonzero(rng),
                zeta4: sample_nonzero(rng),
                pi: sample_nonzero(rng),
                b_e: sample_nonzero(rng),
                b_o: sample_nonzero(rng),
                b_v: sample_nonzero(rng),
                c1: sample_nonzero(rng),
                c2: sample_nonzero(rng),
                c3: sample_nonzero(rng),
                u: sample_nonzero(rng),
                alpha: sample_nonzero(rng),
                eps,
            },
        }
    }

    fn check_scalar_coins(&self, p: &Params, beta: F) -> Result<()> {
        let must_be_nonzero = [
            self.s.om22,
            self.s.zeta,
            self.s.zeta_p,
            self.s.zeta4,
            self.s.pi,
            self.s.b_e,
            self.s.b_o,
            self.s.b_v,
            self.s.c1,
            self.s.c2,
            self.s.c3,
            self.s.u,
            self.s.alpha,
            self.s.eps,
        ];
        if must_be_nonzero.iter().any(|x| x.is_zero()) {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: unit scalar coin is zero".into(),
            ));
        }
        if is_forbidden_eps(self.s.eps, beta, p.k1) {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: eps == -(beta^(2*k1))^-1".into(),
            ));
        }
        Ok(())
    }

    /// Check `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn check_valid_against(&self, p: &Params, beta: F, all_pts: &[F]) -> Result<()> {
        if self.y.len() != p.n_vars + 1 || self.search.w.len() != p.n_vars {
            return Err(PraxisError::EncryptionError(
                "coin vector lengths do not match Params".into(),
            ));
        }
        let tau_in_pts = if all_pts.len() >= 16_384 {
            all_pts.par_iter().any(|&pt| pt == self.s.tau)
        } else {
            all_pts.contains(&self.s.tau)
        };
        if tau_in_pts {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: tau is in QAP domain".into(),
            ));
        }
        self.check_scalar_coins(p, beta)
    }

    /// Check `Praxis.ValidCoins` (`Praxis/Enc.lean`) using `RowPoints` without scanning `all_pts`.
    pub fn check_valid_sparse(&self, pp: &SparsePublicParams<F>) -> Result<()> {
        let p = &pp.params;
        if self.y.len() != p.n_vars + 1 || self.search.w.len() != p.n_vars {
            return Err(PraxisError::EncryptionError(
                "coin vector lengths do not match Params".into(),
            ));
        }
        if row_points_contains(&pp.qap.points, self.s.tau) {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: tau is in QAP domain".into(),
            ));
        }
        self.check_scalar_coins(p, pp.beta)
    }

    /// Check `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn check_valid(&self, pp: &PublicParams<F>) -> Result<()> {
        let p = &pp.params;
        if self.y.len() != p.n_vars + 1 || self.search.w.len() != p.n_vars {
            return Err(PraxisError::EncryptionError(
                "coin vector lengths do not match Params".into(),
            ));
        }
        if row_points_contains(&pp.qap.points, self.s.tau) {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: tau is in QAP domain".into(),
            ));
        }
        self.check_scalar_coins(p, pp.beta)
    }
}

/// Structured sector of `G2` ciphertext elements, mirroring `Praxis.G2Idx` for a fixed `Sector`.
#[derive(Clone, Debug)]
pub struct SectorG2<G2> {
    /// `r1[leg_idx][j]` (`ZeroCoordinate` / `R1`)
    pub r1: Vec<Vec<G2>>,
    /// `r2[leg_idx][j]`
    pub r2: Vec<Vec<G2>>,
    /// `tot_r1[leg_idx]`
    pub tot_r1: Vec<G2>,
    /// `tot_r2[leg_idx]`
    pub tot_r2: Vec<G2>,
    /// `qb[cell_idx][j]` (`j in 0..Mq`)
    pub qb: Vec<Vec<G2>>,
    /// `rb[cell_idx][j]` (`j in 0..Wr`)
    pub rb: Vec<Vec<G2>>,
    /// `sc[leg_idx]`
    pub sc: Vec<G2>,
    /// `gb[cross_idx][e]` (`e in 0..(2*n - 1)`)
    pub gb: [Vec<G2>; 5],
    /// `gm[tie_idx][e]` (`e in 0..(n - 1)`)
    pub gm: [Vec<G2>; 3],
}

/// Praxis ciphertext over a bilinear group `B`, mirroring `Praxis.Ciphertext` (`Praxis/Enc.lean`).
#[derive(Clone, Debug)]
pub struct Ciphertext<B: BilinearGroups> {
    /// `l1[k1][i]`
    pub l1: Vec<Vec<B::G1>>,
    /// `l2[k1][i]`
    pub l2: Vec<Vec<B::G1>>,
    /// `tot_l1[k1]`
    pub tot_l1: Vec<B::G1>,
    /// `tot_l2[k1]`
    pub tot_l2: Vec<B::G1>,
    /// `qp[s]` (`s in 0..E1`)
    pub qp: Vec<B::G1>,
    /// `rp` stored for all `s in 0..(U * E1p)` with `None` when `U | s` and `Some(G1)` otherwise
    pub rp: Vec<Option<B::G1>>,
    /// `gy[i]` (`i in 0..=N`)
    pub gy: Vec<B::G1>,

    pub g2_plain: SectorG2<B::G2>,
    pub g2_alpha: SectorG2<B::G2>,

    pub gt: B::GT,
    pub header: Header,
}

impl<B: BilinearGroups> Ciphertext<B> {
    pub fn sector(&self, sector: Sector) -> &SectorG2<B::G2> {
        match sector {
            Sector::Plain => &self.g2_plain,
            Sector::Alpha => &self.g2_alpha,
        }
    }

    /// Verify element counts match `count_g1` / `count_g2` from `Praxis/Published.lean`.
    pub fn check_counts(&self, params: &Params) -> bool {
        let g1_count = self.l1.iter().map(Vec::len).sum::<usize>()
            + self.l2.iter().map(Vec::len).sum::<usize>()
            + self.tot_l1.len()
            + self.tot_l2.len()
            + self.qp.len()
            + self.rp.iter().filter(|x| x.is_some()).count()
            + self.gy.len();
        let count_sector = |s: &SectorG2<B::G2>| -> usize {
            s.r1.iter().map(Vec::len).sum::<usize>()
                + s.r2.iter().map(Vec::len).sum::<usize>()
                + s.tot_r1.len()
                + s.tot_r2.len()
                + s.qb.iter().map(Vec::len).sum::<usize>()
                + s.rb.iter().map(Vec::len).sum::<usize>()
                + s.sc.len()
                + s.gb.iter().map(Vec::len).sum::<usize>()
                + s.gm.iter().map(Vec::len).sum::<usize>()
        };
        let g2_count = count_sector(&self.g2_plain) + count_sector(&self.g2_alpha);
        g1_count == count_g1(params) && g2_count == count_g2(params)
    }
}

pub(crate) fn pi_at_raw<F: PrimeField + FftField>(beta: F, c: &Coins<F>, k1: usize) -> F {
    let theta_at = beta.pow([(2 * k1) as u64]);
    c.s.pi * c.s.u.pow([(2 * k1) as u64]) * (F::one() + c.s.eps * theta_at)
}

fn pi_at<F: PrimeField + FftField>(pp: &PublicParams<F>, c: &Coins<F>, k1: usize) -> F {
    pi_at_raw(pp.beta, c, k1)
}

pub(crate) fn b_of<F: PrimeField + FftField>(c: &Coins<F>, kind: LegKind) -> F {
    match kind {
        LegKind::E => c.s.b_e,
        LegKind::O => c.s.b_o,
        LegKind::V => c.s.b_v,
    }
}

pub(crate) fn leg_scale_raw<F: PrimeField + FftField>(
    params: &Params,
    c: &Coins<F>,
    leg: Leg,
) -> F {
    b_of(c, leg.kind) * c.s.u.pow([leg.exp(params) as u64])
}

fn leg_scale<F: PrimeField + FftField>(pp: &PublicParams<F>, c: &Coins<F>, leg: Leg) -> F {
    leg_scale_raw(&pp.params, c, leg)
}

pub(crate) fn gamma_cell_raw<F: PrimeField + FftField>(
    params: &Params,
    beta: F,
    c: &Coins<F>,
    cell: Cell,
) -> F {
    pi_at_raw(beta, c, cell.k1) * leg_scale_raw(params, c, cell.leg)
}

fn gamma_cell<F: PrimeField + FftField>(pp: &PublicParams<F>, c: &Coins<F>, cell: Cell) -> F {
    gamma_cell_raw(&pp.params, pp.beta, c, cell)
}

pub(crate) fn cross_val<F: PrimeField + FftField>(c: &Coins<F>, cross: CrossIdx) -> F {
    match cross {
        CrossIdx::C1Eps => c.s.c1 * c.s.eps,
        CrossIdx::C2Eps => c.s.c2 * c.s.eps,
        CrossIdx::C3Eps => c.s.c3 * c.s.eps,
        CrossIdx::C2Div => c.s.c2 * c.s.eps.inverse().expect("eps != 0"),
        CrossIdx::C3Div => c.s.c3 * c.s.eps.inverse().expect("eps != 0"),
    }
}

pub(crate) fn c_tie<F: PrimeField + FftField>(c: &Coins<F>, tie: TieIdx) -> F {
    match tie {
        TieIdx::T1 => c.s.c1,
        TieIdx::T2 => c.s.c2,
        TieIdx::T3 => c.s.c3,
    }
}

/// Deterministic encryption `encrypt` given explicit `(seed, coins)`,
/// mirroring `Praxis.encrypt` (`Praxis/Enc.lean`).
pub fn encrypt_with_coins<B: BilinearGroups, H: FormOracle<B::Scalar>, K: Kdf>(
    pp: &PublicParams<B::Scalar>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins<B::Scalar>,
) -> Result<Ciphertext<B>> {
    type F<B> = <B as BilinearGroups>::Scalar;

    coins.check_valid(pp)?;
    let p = &pp.params;
    let n_cols = p.n_vars + 1;

    // 1. Precompute QAP evaluations at tau
    let tau = coins.s.tau;
    let a_tau: Vec<F<B>> = pp
        .qap
        .a_polys
        .iter()
        .map(|poly| poly.evaluate(&tau))
        .collect();
    let b_tau: Vec<F<B>> = pp
        .qap
        .b_polys
        .iter()
        .map(|poly| poly.evaluate(&tau))
        .collect();
    let z0_tau = pp.qap.z0.evaluate(&tau);
    let l_rho_tau = pp.qap.l_rho.evaluate(&tau);

    // 2. Precompute Kummer lambda evaluations for legMask without materializing v:
    //    L(-u), L(-beta * u), L(beta^(m - 1) * u)
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let [lam_neg_u, lam_bprime_u, lam_betam1_u]: [Vec<F<B>>; 3] = form_oracle
        .eval_lam_batch(
            p,
            &seed,
            &[-u, b_prime * u, pp.beta.pow([(p.m - 1) as u64]) * u],
        )
        .try_into()
        .expect("eval_lam_batch returns 3 vectors");
    let eps_inv = coins.s.eps.inverse().expect("eps != 0");

    // 4. Precompute rField
    let r_field: Vec<F<B>> = coins.search.r_field(p);

    // 5. Compute G1 elements
    let mut l1 = Vec::with_capacity(p.k1);
    let mut l2 = Vec::with_capacity(p.k1);
    let mut tot_l1 = Vec::with_capacity(p.k1);
    let mut tot_l2 = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at(pp, coins, k1);
        let mut row1 = Vec::with_capacity(n_cols);
        let mut row2 = Vec::with_capacity(n_cols);
        let mut sum1 = F::<B>::zero();
        let mut sum2 = F::<B>::zero();
        for (&yi, &ai) in coins.y.iter().zip(a_tau.iter()).take(n_cols) {
            let e1 = pk1 * yi;
            let e2 = pk1 * (coins.s.om12 * yi + coins.s.om22 * ai);
            sum1 += e1;
            sum2 += e2;
            row1.push(B::enc1(e1));
            row2.push(B::enc1(e2));
        }
        l1.push(row1);
        l2.push(row2);
        tot_l1.push(B::enc1(sum1));
        tot_l2.push(B::enc1(sum2));
    }

    let mut qp = Vec::with_capacity(p.e1);
    let mut tau_pow = F::<B>::one();
    for _ in 0..p.e1 {
        qp.push(B::enc1(coins.s.zeta * tau_pow));
        tau_pow *= tau;
    }

    let mut rp = Vec::with_capacity(p.u * p.e1p);
    tau_pow = F::<B>::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(B::enc1(coins.s.zeta_p * tau_pow)));
        }
        tau_pow *= tau;
    }

    let gy: Vec<B::G1> = (0..n_cols)
        .map(|i| B::enc1(coins.s.zeta4 * coins.y[i]))
        .collect();

    // 6. Compute plain G2 exponents first, then scale by 1 and alpha for the two sectors.
    let legs = leg_list(p);
    let cells = cell_list(p);
    let om22_inv = coins.s.om22.inverse().expect("om22 != 0");
    let om12_div_om22 = coins.s.om12 * om22_inv;
    let zeta_inv = coins.s.zeta.inverse().expect("zeta != 0");
    let zeta_p_inv = coins.s.zeta_p.inverse().expect("zeta' != 0");
    let zeta4_inv = coins.s.zeta4.inverse().expect("zeta4 != 0");
    let kummer_at_u = u.pow([p.n as u64]) - p.c0_field::<F<B>>();

    // Plain r1_exp, r2_exp, tot_r1, tot_r2, sc
    let mut r1_plain_exp = Vec::with_capacity(legs.len());
    let mut r2_plain_exp = Vec::with_capacity(legs.len());
    let mut tot_r1_plain_exp = Vec::with_capacity(legs.len());
    let mut tot_r2_plain_exp = Vec::with_capacity(legs.len());
    let mut sc_plain_exp = Vec::with_capacity(legs.len());

    for &leg in &legs {
        let lscale = leg_scale(pp, coins, leg);
        sc_plain_exp.push(lscale);

        let x_exp = leg.exp(p) as u64;
        let ux = u.pow([x_exp]);
        let bp_ux = (b_prime * u).pow([x_exp]);

        let mut row1 = Vec::with_capacity(n_cols);
        let mut row2 = Vec::with_capacity(n_cols);
        let mut sum1 = F::<B>::zero();
        let mut sum2 = F::<B>::zero();

        for j in 0..n_cols {
            let mask_j = match leg.kind {
                LegKind::V => ux * (coins.s.c3 * lam_bprime_u[j] - coins.s.c1 * lam_betam1_u[j]),
                LegKind::E | LegKind::O => {
                    ux * (coins.s.c1 * lam_neg_u[j] + coins.s.c2 * lam_bprime_u[j])
                        - (eps_inv * bp_ux)
                            * (coins.s.c2 * lam_betam1_u[j] + coins.s.c3 * lam_neg_u[j])
                }
            };
            let h1_j = lscale * (r_field[j] + a_tau[j]) + mask_j;
            let h2_j = lscale * (b_tau[j] - coins.y[j]);
            let r1_j = h1_j - om12_div_om22 * h2_j;
            let r2_j = h2_j * om22_inv;
            sum1 += r1_j;
            sum2 += r2_j;
            row1.push(r1_j);
            row2.push(r2_j);
        }
        r1_plain_exp.push(row1);
        r2_plain_exp.push(row2);
        tot_r1_plain_exp.push(sum1);
        tot_r2_plain_exp.push(sum2);
    }

    // Plain qb and rb exponents
    let tau_e1 = tau.pow([p.e1 as u64]);
    let tau_u_e1p = tau.pow([(p.u * p.e1p) as u64]);
    let mut qb_plain_exp = Vec::with_capacity(cells.len());
    let mut rb_plain_exp = Vec::with_capacity(cells.len());
    for &cell in &cells {
        let g_cl = gamma_cell(pp, coins, cell);
        let z_cl_tau = pp.qap.eval_z_cell(cell.is_key_cell(), tau);

        let mut qb_row = Vec::with_capacity(p.mq);
        let mut t_pow = F::<B>::one();
        let qb_base = g_cl * z_cl_tau * zeta_inv;
        for _ in 0..p.mq {
            qb_row.push(qb_base * t_pow);
            t_pow *= tau_e1;
        }
        qb_plain_exp.push(qb_row);

        let mut rb_row = Vec::with_capacity(p.wr);
        t_pow = F::<B>::one();
        let rb_base = g_cl * z0_tau * zeta_p_inv;
        for _ in 0..p.wr {
            rb_row.push(rb_base * t_pow);
            t_pow *= tau_u_e1p;
        }
        rb_plain_exp.push(rb_row);
    }

    // Plain gb and gm exponents
    let mut gb_plain_exp: [Vec<F<B>>; 5] = std::array::from_fn(|_| Vec::with_capacity(2 * p.n - 1));
    for cross in CrossIdx::ALL {
        let base = coins.s.pi * cross_val(coins, cross) * zeta4_inv;
        let mut u_pow = F::<B>::one();
        let dst = &mut gb_plain_exp[cross.index()];
        for _ in 0..(2 * p.n - 1) {
            dst.push(base * u_pow);
            u_pow *= u;
        }
    }

    let mut gm_plain_exp: [Vec<F<B>>; 3] = std::array::from_fn(|_| Vec::with_capacity(p.n - 1));
    for (idx, tie) in TieIdx::ALL.into_iter().enumerate() {
        let base = coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
        let mut u_pow = F::<B>::one();
        let dst = &mut gm_plain_exp[idx];
        for _ in 0..(p.n - 1) {
            dst.push(base * u_pow);
            u_pow *= u;
        }
    }

    let encode_sector = |scale: F<B>| -> SectorG2<B::G2> {
        let enc_vec =
            |v: &[F<B>]| -> Vec<B::G2> { v.iter().map(|&e| B::enc2(scale * e)).collect() };
        let enc_mat =
            |m: &[Vec<F<B>>]| -> Vec<Vec<B::G2>> { m.iter().map(|r| enc_vec(r)).collect() };
        SectorG2 {
            r1: enc_mat(&r1_plain_exp),
            r2: enc_mat(&r2_plain_exp),
            tot_r1: enc_vec(&tot_r1_plain_exp),
            tot_r2: enc_vec(&tot_r2_plain_exp),
            qb: enc_mat(&qb_plain_exp),
            rb: enc_mat(&rb_plain_exp),
            sc: enc_vec(&sc_plain_exp),
            gb: std::array::from_fn(|i| enc_vec(&gb_plain_exp[i])),
            gm: std::array::from_fn(|i| enc_vec(&gm_plain_exp[i])),
        }
    };

    let g2_plain = encode_sector(F::<B>::one());
    let g2_alpha = encode_sector(coins.s.alpha);

    // 7. Compute kappa, gT = [alpha * kappa]_T, and header
    let key_cell = Cell {
        k1: 0,
        leg: Leg {
            kind: LegKind::E,
            k2: 0,
        },
    };
    let gamma_key = gamma_cell(pp, coins, key_cell);
    let kappa = gamma_key * l_rho_tau;
    let gt = B::enc_t(coins.s.alpha * kappa);
    let key_gt = B::enc_t(kappa);
    let cm = kdf.mask_msg::<B>(&key_gt, msg);

    Ok(Ciphertext {
        l1,
        l2,
        tot_l1,
        tot_l2,
        qp,
        rp,
        gy,
        g2_plain,
        g2_alpha,
        gt,
        header: Header { seed, cm },
    })
}

/// Randomized witness encryption `Enc`, mirroring `Praxis.Enc` (`Praxis/Enc.lean`).
pub fn encrypt<B: BilinearGroups, H: FormOracle<B::Scalar>, K: Kdf, R: Rng>(
    pp: &PublicParams<B::Scalar>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Ciphertext<B>> {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid(pp, rng);
    encrypt_with_coins(pp, form_oracle, kdf, msg, seed, &coins)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qap::SparseQap;
    use crate::relation::Relation;
    use ark_ff::UniformRand;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn row_points_contains_matches_all_points_canonical_and_custom() {
        let params = Params::toy_bn254();
        let canonical = RowPoints::construct_bn254(&params).unwrap();
        let all_can = canonical.all_points();
        for &pt in &all_can {
            assert!(row_points_contains(&canonical, pt));
        }
        let mut rng = StdRng::seed_from_u64(0xE4C0_0001);
        for _ in 0..64 {
            let cand = Fr::rand(&mut rng);
            assert_eq!(
                row_points_contains(&canonical, cand),
                all_can.contains(&cand)
            );
        }

        // Non-canonical admissible RowPoints (shifted col_pt, rho, and delta)
        let shift = Fr::from(10_000u64);
        let custom = RowPoints {
            col_pt: canonical.col_pt.iter().map(|&p| p + shift).collect(),
            rho: canonical.rho + shift,
            delta: canonical
                .delta
                .iter()
                .map(|&d| d * Fr::from(7u64))
                .collect(),
            mu: canonical.mu,
            u: canonical.u,
        };
        custom.check_admissible(&params).unwrap();
        let all_cust = custom.all_points();
        for &pt in &all_cust {
            assert!(row_points_contains(&custom, pt));
        }
        for _ in 0..64 {
            let cand = Fr::rand(&mut rng);
            assert_eq!(row_points_contains(&custom, cand), all_cust.contains(&cand));
        }
    }

    #[test]
    fn is_forbidden_eps_matches_inverse_definition() {
        let params = Params::toy_bn254();
        let beta = params.beta_fr().unwrap();
        let beta2 = beta.square();
        let mut forbidden = vec![Fr::zero()];
        let mut cur = Fr::one();
        for _ in 0..params.k1 {
            forbidden.push(-cur.inverse().unwrap());
            cur *= beta2;
        }
        for &eps in &forbidden {
            assert!(is_forbidden_eps(eps, beta, params.k1));
        }
        let mut rng = StdRng::seed_from_u64(0xE4C0_0002);
        for _ in 0..64 {
            let cand = Fr::rand(&mut rng);
            assert_eq!(
                is_forbidden_eps(cand, beta, params.k1),
                forbidden.contains(&cand)
            );
        }
    }

    #[test]
    fn sample_valid_sparse_preserves_exact_rng_stream() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let pts = RowPoints::construct_bn254(&params).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let reference_sample = |pp: &SparsePublicParams, rng: &mut StdRng| -> Coins {
            let p = &pp.params;
            let all_pts = &pp.qap.all_pts;
            let y: Vec<Fr> = (0..=p.n_vars).map(|_| Fr::rand(rng)).collect();
            let search = SearchSample::random(p, rng);
            let sample_nonzero = |rng: &mut StdRng| -> Fr {
                loop {
                    let v = Fr::rand(rng);
                    if !v.is_zero() {
                        return v;
                    }
                }
            };
            let tau = loop {
                let cand = Fr::rand(rng);
                if !all_pts.contains(&cand) {
                    break cand;
                }
            };
            let beta2 = pp.beta.square();
            let mut forbidden_eps = Vec::with_capacity(p.k1 + 1);
            forbidden_eps.push(Fr::zero());
            let mut cur = Fr::one();
            for _ in 0..p.k1 {
                forbidden_eps.push(-cur.inverse().expect("beta != 0"));
                cur *= beta2;
            }
            let eps = loop {
                let cand = Fr::rand(rng);
                if !forbidden_eps.contains(&cand) {
                    break cand;
                }
            };
            Coins {
                y,
                search,
                s: ScalarCoins {
                    tau,
                    om12: Fr::rand(rng),
                    om22: sample_nonzero(rng),
                    zeta: sample_nonzero(rng),
                    zeta_p: sample_nonzero(rng),
                    zeta4: sample_nonzero(rng),
                    pi: sample_nonzero(rng),
                    b_e: sample_nonzero(rng),
                    b_o: sample_nonzero(rng),
                    b_v: sample_nonzero(rng),
                    c1: sample_nonzero(rng),
                    c2: sample_nonzero(rng),
                    c3: sample_nonzero(rng),
                    u: sample_nonzero(rng),
                    alpha: sample_nonzero(rng),
                    eps,
                },
            }
        };

        let mut rng_fast = StdRng::seed_from_u64(0x5EED_CAFE);
        let mut rng_ref = StdRng::seed_from_u64(0x5EED_CAFE);
        let fast = Coins::sample_valid_sparse(&pp, &mut rng_fast);
        let expected = reference_sample(&pp, &mut rng_ref);

        assert_eq!(fast.y, expected.y);
        assert_eq!(fast.search.w0, expected.search.w0);
        assert_eq!(fast.search.w, expected.search.w);
        assert_eq!(fast.s.tau, expected.s.tau);
        assert_eq!(fast.s.om12, expected.s.om12);
        assert_eq!(fast.s.om22, expected.s.om22);
        assert_eq!(fast.s.zeta, expected.s.zeta);
        assert_eq!(fast.s.zeta_p, expected.s.zeta_p);
        assert_eq!(fast.s.zeta4, expected.s.zeta4);
        assert_eq!(fast.s.pi, expected.s.pi);
        assert_eq!(fast.s.b_e, expected.s.b_e);
        assert_eq!(fast.s.b_o, expected.s.b_o);
        assert_eq!(fast.s.b_v, expected.s.b_v);
        assert_eq!(fast.s.c1, expected.s.c1);
        assert_eq!(fast.s.c2, expected.s.c2);
        assert_eq!(fast.s.c3, expected.s.c3);
        assert_eq!(fast.s.u, expected.s.u);
        assert_eq!(fast.s.alpha, expected.s.alpha);
        assert_eq!(fast.s.eps, expected.s.eps);
        // Subsequent RNG draw must also match
        assert_eq!(Fr::rand(&mut rng_fast), Fr::rand(&mut rng_ref));
        fast.check_valid_sparse(&pp).unwrap();
    }
}
