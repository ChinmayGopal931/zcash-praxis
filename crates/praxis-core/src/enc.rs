use ark_bn254::Fr;
use ark_ff::{Field, One, UniformRand, Zero};
use ark_poly::Polynomial;
use rand::Rng;

use crate::error::{PraxisError, Result};
use crate::forms::{FormOracle, Seed, expand_form_vecs};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::BilinearGroups;
use crate::keys::{Header, Kdf, Msg};
use crate::kummer::lam;
use crate::params::Params;
use crate::published::{CrossIdx, Sector, count_g1, count_g2};
use crate::qap::{QapData, SparseQap};
use crate::relation::Relation;
use crate::search::SearchSample;

/// Scalable public parameters backed by `SparseQap` (`O(D)` memory instead of `O(N * D)`).
#[derive(Clone, Debug)]
pub struct SparsePublicParams {
    pub params: Params,
    pub relation: Relation<Fr>,
    pub qap: SparseQap,
    pub beta: Fr,
}

impl SparsePublicParams {
    pub fn setup(params: Params, relation: Relation<Fr>, qap: SparseQap) -> Result<Self> {
        params.validate_bn254()?;
        relation.check_in_shape(&params)?;
        qap.points.check_admissible(&params)?;
        let beta = params.beta_fr()?;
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
pub struct PublicParams {
    pub params: Params,
    pub relation: Relation<Fr>,
    pub qap: QapData,
    pub beta: Fr,
}

impl PublicParams {
    pub fn setup(params: Params, relation: Relation<Fr>, qap: QapData) -> Result<Self> {
        params.validate_bn254()?;
        relation.check_in_shape(&params)?;
        qap.points.check_admissible(&params)?;
        let beta = params.beta_fr()?;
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
pub struct ScalarCoins {
    pub tau: Fr,
    pub om12: Fr,
    pub om22: Fr,
    pub zeta: Fr,
    pub zeta_p: Fr,
    pub zeta4: Fr,
    pub pi: Fr,
    pub b_e: Fr,
    pub b_o: Fr,
    pub b_v: Fr,
    pub c1: Fr,
    pub c2: Fr,
    pub c3: Fr,
    pub u: Fr,
    pub alpha: Fr,
    pub eps: Fr,
}

/// Full encryption randomness `Coins P = (y, r_sample, scalars)`, mirroring `Praxis.Coins`.
#[derive(Clone, Debug)]
pub struct Coins {
    pub y: Vec<Fr>,
    pub search: SearchSample,
    pub s: ScalarCoins,
}

impl Coins {
    /// Sample uniformly random valid coins satisfying `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn sample_valid<R: Rng>(pp: &PublicParams, rng: &mut R) -> Self {
        let p = &pp.params;
        let all_pts = pp.qap.points.all_points();

        let y: Vec<Fr> = (0..=p.n_vars).map(|_| Fr::rand(rng)).collect();
        let search = SearchSample::random(p, rng);

        let sample_nonzero = |rng: &mut R| -> Fr {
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

        // Precompute forbidden eps values: 0 and -(beta^(2*k1))^-1 for k1 in 0..K1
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

        let s = ScalarCoins {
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
        };

        let coins = Self { y, search, s };
        debug_assert!(coins.check_valid(pp).is_ok());
        coins
    }

    /// Sample uniformly random valid coins satisfying `Praxis.ValidCoins` for `SparsePublicParams`.
    pub fn sample_valid_sparse<R: Rng>(pp: &SparsePublicParams, rng: &mut R) -> Self {
        let p = &pp.params;
        let all_pts = &pp.qap.all_pts;
        let y: Vec<Fr> = (0..=p.n_vars).map(|_| Fr::rand(rng)).collect();
        let search = SearchSample::random(p, rng);

        let sample_nonzero = |rng: &mut R| -> Fr {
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

        Self {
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
    }

    /// Check `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn check_valid_against(&self, p: &Params, beta: Fr, all_pts: &[Fr]) -> Result<()> {
        if self.y.len() != p.n_vars + 1 || self.search.w.len() != p.n_vars {
            return Err(PraxisError::EncryptionError(
                "coin vector lengths do not match Params".into(),
            ));
        }
        if all_pts.contains(&self.s.tau) {
            return Err(PraxisError::EncryptionError(
                "ValidCoins failed: tau is in QAP domain".into(),
            ));
        }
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
        let beta2 = beta.square();
        let mut cur = Fr::one();
        for _ in 0..p.k1 {
            if self.s.eps == -cur.inverse().expect("beta != 0") {
                return Err(PraxisError::EncryptionError(
                    "ValidCoins failed: eps == -(beta^(2*k1))^-1".into(),
                ));
            }
            cur *= beta2;
        }
        Ok(())
    }

    /// Check `Praxis.ValidCoins` (`Praxis/Enc.lean`).
    pub fn check_valid(&self, pp: &PublicParams) -> Result<()> {
        self.check_valid_against(&pp.params, pp.beta, &pp.qap.points.all_points())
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

pub(crate) fn pi_at_raw(beta: Fr, c: &Coins, k1: usize) -> Fr {
    let theta_at = beta.pow([(2 * k1) as u64]);
    c.s.pi * c.s.u.pow([(2 * k1) as u64]) * (Fr::one() + c.s.eps * theta_at)
}

fn pi_at(pp: &PublicParams, c: &Coins, k1: usize) -> Fr {
    pi_at_raw(pp.beta, c, k1)
}

pub(crate) fn b_of(c: &Coins, kind: LegKind) -> Fr {
    match kind {
        LegKind::E => c.s.b_e,
        LegKind::O => c.s.b_o,
        LegKind::V => c.s.b_v,
    }
}

pub(crate) fn leg_scale_raw(params: &Params, c: &Coins, leg: Leg) -> Fr {
    b_of(c, leg.kind) * c.s.u.pow([leg.exp(params) as u64])
}

fn leg_scale(pp: &PublicParams, c: &Coins, leg: Leg) -> Fr {
    leg_scale_raw(&pp.params, c, leg)
}

pub(crate) fn gamma_cell_raw(params: &Params, beta: Fr, c: &Coins, cell: Cell) -> Fr {
    pi_at_raw(beta, c, cell.k1) * leg_scale_raw(params, c, cell.leg)
}

fn gamma_cell(pp: &PublicParams, c: &Coins, cell: Cell) -> Fr {
    gamma_cell_raw(&pp.params, pp.beta, c, cell)
}

pub(crate) fn cross_val(c: &Coins, cross: CrossIdx) -> Fr {
    match cross {
        CrossIdx::C1Eps => c.s.c1 * c.s.eps,
        CrossIdx::C2Eps => c.s.c2 * c.s.eps,
        CrossIdx::C3Eps => c.s.c3 * c.s.eps,
        CrossIdx::C2Div => c.s.c2 * c.s.eps.inverse().expect("eps != 0"),
        CrossIdx::C3Div => c.s.c3 * c.s.eps.inverse().expect("eps != 0"),
    }
}

pub(crate) fn c_tie(c: &Coins, tie: TieIdx) -> Fr {
    match tie {
        TieIdx::T1 => c.s.c1,
        TieIdx::T2 => c.s.c2,
        TieIdx::T3 => c.s.c3,
    }
}

/// Deterministic encryption `encrypt` given explicit `(seed, coins)`,
/// mirroring `Praxis.encrypt` (`Praxis/Enc.lean`).
pub fn encrypt_with_coins<B: BilinearGroups, H: FormOracle, K: Kdf>(
    pp: &PublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Ciphertext<B>> {
    coins.check_valid(pp)?;
    let p = &pp.params;
    let n_cols = p.n_vars + 1;

    // 1. Expand random forms v = formsOf HF seed
    let form_mat = form_oracle.sample_forms(p, &seed);
    let v = expand_form_vecs(p, &form_mat);

    // 2. Precompute QAP evaluations at tau
    let tau = coins.s.tau;
    let a_tau: Vec<Fr> = pp
        .qap
        .a_polys
        .iter()
        .map(|poly| poly.evaluate(&tau))
        .collect();
    let b_tau: Vec<Fr> = pp
        .qap
        .b_polys
        .iter()
        .map(|poly| poly.evaluate(&tau))
        .collect();
    let z0_tau = pp.qap.z0.evaluate(&tau);
    let l_rho_tau = pp.qap.l_rho.evaluate(&tau);

    // 3. Precompute Kummer lambda evaluations for legMask:
    //    L(-u), L(-beta * u), L(beta^(m - 1) * u)
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let lam_neg_u = lam(&v, -u);
    let lam_bprime_u = lam(&v, b_prime * u);
    let lam_betam1_u = lam(&v, pp.beta.pow([(p.m - 1) as u64]) * u);
    let eps_inv = coins.s.eps.inverse().expect("eps != 0");

    // 4. Precompute rField
    let r_field = coins.search.r_field(p);

    // 5. Compute G1 elements
    let mut l1 = Vec::with_capacity(p.k1);
    let mut l2 = Vec::with_capacity(p.k1);
    let mut tot_l1 = Vec::with_capacity(p.k1);
    let mut tot_l2 = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at(pp, coins, k1);
        let mut row1 = Vec::with_capacity(n_cols);
        let mut row2 = Vec::with_capacity(n_cols);
        let mut sum1 = Fr::zero();
        let mut sum2 = Fr::zero();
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
    let mut tau_pow = Fr::one();
    for _ in 0..p.e1 {
        qp.push(B::enc1(coins.s.zeta * tau_pow));
        tau_pow *= tau;
    }

    let mut rp = Vec::with_capacity(p.u * p.e1p);
    tau_pow = Fr::one();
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
    let kummer_at_u = u.pow([p.n as u64]) - p.c0_fr();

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
        let mut sum1 = Fr::zero();
        let mut sum2 = Fr::zero();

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
        let mut t_pow = Fr::one();
        let qb_base = g_cl * z_cl_tau * zeta_inv;
        for _ in 0..p.mq {
            qb_row.push(qb_base * t_pow);
            t_pow *= tau_e1;
        }
        qb_plain_exp.push(qb_row);

        let mut rb_row = Vec::with_capacity(p.wr);
        t_pow = Fr::one();
        let rb_base = g_cl * z0_tau * zeta_p_inv;
        for _ in 0..p.wr {
            rb_row.push(rb_base * t_pow);
            t_pow *= tau_u_e1p;
        }
        rb_plain_exp.push(rb_row);
    }

    // Plain gb and gm exponents
    let mut gb_plain_exp: [Vec<Fr>; 5] = std::array::from_fn(|_| Vec::with_capacity(2 * p.n - 1));
    for cross in CrossIdx::ALL {
        let base = coins.s.pi * cross_val(coins, cross) * zeta4_inv;
        let mut u_pow = Fr::one();
        let dst = &mut gb_plain_exp[cross.index()];
        for _ in 0..(2 * p.n - 1) {
            dst.push(base * u_pow);
            u_pow *= u;
        }
    }

    let mut gm_plain_exp: [Vec<Fr>; 3] = std::array::from_fn(|_| Vec::with_capacity(p.n - 1));
    for (idx, tie) in TieIdx::ALL.into_iter().enumerate() {
        let base = coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
        let mut u_pow = Fr::one();
        let dst = &mut gm_plain_exp[idx];
        for _ in 0..(p.n - 1) {
            dst.push(base * u_pow);
            u_pow *= u;
        }
    }

    let encode_sector = |scale: Fr| -> SectorG2<B::G2> {
        let enc_vec = |v: &[Fr]| -> Vec<B::G2> { v.iter().map(|&e| B::enc2(scale * e)).collect() };
        let enc_mat = |m: &[Vec<Fr>]| -> Vec<Vec<B::G2>> { m.iter().map(|r| enc_vec(r)).collect() };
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

    let g2_plain = encode_sector(Fr::one());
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
pub fn encrypt<B: BilinearGroups, H: FormOracle, K: Kdf, R: Rng>(
    pp: &PublicParams,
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
