use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{CurveGroup, pairing::PairingOutput};
use ark_ff::{Field, One, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rand::Rng;
use rayon::prelude::*;
use std::io::{Read, Write};

use crate::dec::honest_cross_scalars;
use crate::enc::{
    Ciphertext, Coins, SectorG2, SparsePublicParams, c_tie, cross_val, gamma_cell_raw,
    leg_scale_raw, pi_at_raw,
};
use crate::error::{PraxisError, Result};
use crate::forms::{FormOracle, Seed, expand_form_vecs};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::{BilinearGroups, Bn254Groups};
use crate::keys::{Header, Kdf, Msg};
use crate::kummer::{HonestWeights, lam};
use crate::params::{Params, i128_to_fr};
use crate::published::{CrossIdx, count_g1, count_g2};
use crate::qap::poly_coeff;
use crate::search::{c_x, find_t_auto};
use crate::stack::honest_tie_scalars;

/// Magic header for canonical `zcash-praxis` ciphertext streams.
pub const WIRE_MAGIC: [u8; 4] = *b"ZCPX";
/// Wire format version 1.
pub const WIRE_VERSION: u16 = 1;

/// Compressed BN254 group element sizes in bytes (`ark-serialize` canonical compressed format).
pub const BN254_G1_COMPRESSED_BYTES: usize = 32;
pub const BN254_G2_COMPRESSED_BYTES: usize = 64;
pub const BN254_GT_COMPRESSED_BYTES: usize = 384;
/// Fixed framing header: magic (4) + version (2) + params_hash (32) + seed (32) + cm (32) = 102 bytes.
pub const WIRE_HEADER_BYTES: usize = 4 + 2 + 32 + 32 + 32;

/// Deterministic 256-bit fingerprint of a `Params` instance, embedded in every ciphertext header.
pub fn params_fingerprint(params: &Params) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/params/v1");
    for v in [
        params.n_vars as u64,
        params.gates_max as u64,
        params.products_max as u64,
        params.u as u64,
        params.d_deg as u64,
        params.mq as u64,
        params.wr as u64,
        params.e1 as u64,
        params.e1p as u64,
        params.n as u64,
        params.m as u64,
        params.c0,
        params.ring_d as u64,
        params.reserved as u64,
        params.rows as u64,
        params.cols as u64,
        params.k1 as u64,
        params.k2 as u64,
        params.g,
    ] {
        h.update(&v.to_le_bytes());
    }
    h.update(params.beta_dec.as_bytes());
    *h.finalize().as_bytes()
}

/// Exact serialized byte size of a compressed BN254 ciphertext for `params`,
/// following `Praxis.g1Order` and `Praxis.g2Order` (`Praxis/Published.lean`).
pub const fn wire_byte_len(params: &Params) -> usize {
    WIRE_HEADER_BYTES
        + count_g1(params) * BN254_G1_COMPRESSED_BYTES
        + count_g2(params) * BN254_G2_COMPRESSED_BYTES
        + BN254_GT_COMPRESSED_BYTES
}

fn write_g1<W: Write>(w: &mut W, pt: &G1Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))
}

fn read_g1<R: Read>(r: &mut R) -> Result<G1Projective> {
    let aff = G1Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("G1 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_g2<W: Write>(w: &mut W, pt: &G2Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))
}

fn read_g2<R: Read>(r: &mut R) -> Result<G2Projective> {
    let aff = G2Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("G2 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_sector_g2<W: Write>(w: &mut W, sec: &SectorG2<G2Projective>) -> Result<()> {
    // Exact order of Praxis.g2OrderSector (`Praxis/Published.lean`):
    // R1, R2, totR1, totR2, QB, RB, SC, GB, GM
    for row in &sec.r1 {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.r2 {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for pt in &sec.tot_r1 {
        write_g2(w, pt)?;
    }
    for pt in &sec.tot_r2 {
        write_g2(w, pt)?;
    }
    for row in &sec.qb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.rb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for pt in &sec.sc {
        write_g2(w, pt)?;
    }
    for row in &sec.gb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.gm {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    Ok(())
}

fn read_sector_g2<R: Read>(r: &mut R, params: &Params) -> Result<SectorG2<G2Projective>> {
    let n_legs = leg_list(params).len();
    let n_cells = cell_list(params).len();
    let n_cols = params.n_vars + 1;

    let mut read_vec = |len: usize| -> Result<Vec<G2Projective>> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(read_g2(r)?);
        }
        Ok(out)
    };

    let mut r1 = Vec::with_capacity(n_legs);
    for _ in 0..n_legs {
        r1.push(read_vec(n_cols)?);
    }
    let mut r2 = Vec::with_capacity(n_legs);
    for _ in 0..n_legs {
        r2.push(read_vec(n_cols)?);
    }
    let tot_r1 = read_vec(n_legs)?;
    let tot_r2 = read_vec(n_legs)?;

    let mut qb = Vec::with_capacity(n_cells);
    for _ in 0..n_cells {
        qb.push(read_vec(params.mq)?);
    }
    let mut rb = Vec::with_capacity(n_cells);
    for _ in 0..n_cells {
        rb.push(read_vec(params.wr)?);
    }
    let sc = read_vec(n_legs)?;

    let mut gb_vec = Vec::with_capacity(5);
    for _ in 0..5 {
        gb_vec.push(read_vec(2 * params.n - 1)?);
    }
    let gb: [Vec<G2Projective>; 5] = gb_vec.try_into().unwrap();

    let mut gm_vec = Vec::with_capacity(3);
    for _ in 0..3 {
        gm_vec.push(read_vec(params.n - 1)?);
    }
    let gm: [Vec<G2Projective>; 3] = gm_vec.try_into().unwrap();

    Ok(SectorG2 {
        r1,
        r2,
        tot_r1,
        tot_r2,
        qb,
        rb,
        sc,
        gb,
        gm,
    })
}

/// Stream a BN254 Praxis ciphertext to any `Write` sink in canonical `g1Order` / `g2Order` order.
pub fn write_ciphertext_bn254<W: Write>(
    w: &mut W,
    params: &Params,
    ct: &Ciphertext<Bn254Groups>,
) -> Result<()> {
    if !ct.check_counts(params) {
        return Err(PraxisError::EncryptionError(
            "ciphertext element counts do not match Params".into(),
        ));
    }
    let io_err = |e: std::io::Error| PraxisError::EncryptionError(format!("write failed: {e}"));

    w.write_all(&WIRE_MAGIC).map_err(io_err)?;
    w.write_all(&WIRE_VERSION.to_le_bytes()).map_err(io_err)?;
    w.write_all(&params_fingerprint(params)).map_err(io_err)?;
    w.write_all(&ct.header.seed).map_err(io_err)?;
    w.write_all(&ct.header.cm).map_err(io_err)?;

    // Exact order of Praxis.g1Order (`Praxis/Published.lean`):
    // L1, L2, totL1, totL2, QP, RP (non-multiples of U), GY
    for row in &ct.l1 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for row in &ct.l2 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for pt in &ct.tot_l1 {
        write_g1(w, pt)?;
    }
    for pt in &ct.tot_l2 {
        write_g1(w, pt)?;
    }
    for pt in &ct.qp {
        write_g1(w, pt)?;
    }
    for pt in ct.rp.iter().flatten() {
        write_g1(w, pt)?;
    }
    for pt in &ct.gy {
        write_g1(w, pt)?;
    }

    // Exact order of Praxis.g2Order: Plain sector then Alpha sector
    write_sector_g2(w, &ct.g2_plain)?;
    write_sector_g2(w, &ct.g2_alpha)?;

    // gT in compressed Fq12 form
    ct.gt
        .0
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(())
}

/// Read a BN254 Praxis ciphertext from any `Read` source, validating magic, version,
/// parameter fingerprint, and curve subgroup membership via `ark-serialize`.
pub fn read_ciphertext_bn254<R: Read>(
    r: &mut R,
    params: &Params,
) -> Result<Ciphertext<Bn254Groups>> {
    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if magic != WIRE_MAGIC {
        return Err(PraxisError::DecryptionError(
            "invalid ciphertext magic".into(),
        ));
    }

    let mut ver_bytes = [0u8; 2];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    let ver = u16::from_le_bytes(ver_bytes);
    if ver != WIRE_VERSION {
        return Err(PraxisError::DecryptionError(format!(
            "unsupported wire version {ver}"
        )));
    }

    let mut fp = [0u8; 32];
    r.read_exact(&mut fp).map_err(io_err)?;
    if fp != params_fingerprint(params) {
        return Err(PraxisError::DecryptionError(
            "ciphertext Params fingerprint mismatch".into(),
        ));
    }

    let mut seed = [0u8; 32];
    let mut cm = [0u8; 32];
    r.read_exact(&mut seed).map_err(io_err)?;
    r.read_exact(&mut cm).map_err(io_err)?;

    let n_cols = params.n_vars + 1;
    let mut l1 = Vec::with_capacity(params.k1);
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l1.push(row);
    }
    let mut l2 = Vec::with_capacity(params.k1);
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l2.push(row);
    }
    let mut tot_l1 = Vec::with_capacity(params.k1);
    for _ in 0..params.k1 {
        tot_l1.push(read_g1(r)?);
    }
    let mut tot_l2 = Vec::with_capacity(params.k1);
    for _ in 0..params.k1 {
        tot_l2.push(read_g1(r)?);
    }
    let mut qp = Vec::with_capacity(params.e1);
    for _ in 0..params.e1 {
        qp.push(read_g1(r)?);
    }
    let mut rp = Vec::with_capacity(params.u * params.e1p);
    for s in 0..(params.u * params.e1p) {
        if s % params.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(read_g1(r)?));
        }
    }
    let mut gy = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        gy.push(read_g1(r)?);
    }

    let g2_plain = read_sector_g2(r, params)?;
    let g2_alpha = read_sector_g2(r, params)?;

    let gt_fq12 = <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    let gt = PairingOutput::<Bn254>(gt_fq12);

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

/// True streaming BN254 encryption directly to any `Write` sink using `SparsePublicParams`
/// and `rayon` row-level parallelism — produces the exact byte-for-byte canonical `ZCPX`
/// stream without holding the full ciphertext in RAM or materializing dense QAP polynomials.
pub fn encrypt_streaming_bn254_with_coins<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Header> {
    let p = &pp.params;
    coins.check_valid_against(p, pp.beta, &pp.qap.all_pts)?;
    let n_cols = p.n_vars + 1;

    // 1. Sparse QAP evaluation at tau in O(D + nnz(S))
    let qap_ev = pp.qap.eval_at_tau(p, &pp.relation, coins.s.tau)?;
    let form_mat = form_oracle.sample_forms(p, &seed);
    let v = expand_form_vecs(p, &form_mat);

    // 2. Compute kappa, gT, header, and write framing header first
    let key_cell = Cell {
        k1: 0,
        leg: Leg {
            kind: LegKind::E,
            k2: 0,
        },
    };
    let kappa = gamma_cell_raw(p, pp.beta, coins, key_cell) * qap_ev.l_rho_tau;
    let gt = Bn254Groups::enc_t(coins.s.alpha * kappa);
    let key_gt = Bn254Groups::enc_t(kappa);
    let cm = kdf.mask_msg::<Bn254Groups>(&key_gt, msg);
    let header = Header { seed, cm };

    let io_err = |e: std::io::Error| PraxisError::EncryptionError(format!("write failed: {e}"));
    w.write_all(&WIRE_MAGIC).map_err(io_err)?;
    w.write_all(&WIRE_VERSION.to_le_bytes()).map_err(io_err)?;
    w.write_all(&params_fingerprint(p)).map_err(io_err)?;
    w.write_all(&header.seed).map_err(io_err)?;
    w.write_all(&header.cm).map_err(io_err)?;

    let write_g1_batch = |w: &mut W, exps: &[Fr]| -> Result<()> {
        let aff = Bn254Groups::batch_enc1_affine(exps);
        let mut buf = vec![0u8; aff.len() * 32];
        aff.par_iter()
            .zip(buf.par_chunks_exact_mut(32))
            .try_for_each(|(pt, mut slot)| {
                pt.serialize_compressed(&mut slot)
                    .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))
            })?;
        w.write_all(&buf)
            .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
        Ok(())
    };

    let write_g2_batch = |w: &mut W, exps: &[Fr]| -> Result<()> {
        let aff = Bn254Groups::batch_enc2_affine(exps);
        let mut buf = vec![0u8; aff.len() * 64];
        aff.par_iter()
            .zip(buf.par_chunks_exact_mut(64))
            .try_for_each(|(pt, mut slot)| {
                pt.serialize_compressed(&mut slot)
                    .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))
            })?;
        w.write_all(&buf)
            .map_err(|e| PraxisError::EncryptionError(format!("G2 write failed: {e}")))?;
        Ok(())
    };

    // 3. Stream G1 in exact `g1Order`: L1, L2, totL1, totL2, QP, RP, GY
    let mut tot_l1_exps = Vec::with_capacity(p.k1);
    let mut tot_l2_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        let row: Vec<Fr> = (0..n_cols).map(|i| pk1 * coins.y[i]).collect();
        tot_l1_exps.push(row.iter().copied().sum::<Fr>());
        write_g1_batch(w, &row)?;
    }
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        let row: Vec<Fr> = (0..n_cols)
            .map(|i| pk1 * (coins.s.om12 * coins.y[i] + coins.s.om22 * qap_ev.a_tau[i]))
            .collect();
        tot_l2_exps.push(row.iter().copied().sum::<Fr>());
        write_g1_batch(w, &row)?;
    }
    write_g1_batch(w, &tot_l1_exps)?;
    write_g1_batch(w, &tot_l2_exps)?;

    let mut qp_exps = Vec::with_capacity(p.e1);
    let mut tau_pow = Fr::one();
    for _ in 0..p.e1 {
        qp_exps.push(coins.s.zeta * tau_pow);
        tau_pow *= coins.s.tau;
    }
    write_g1_batch(w, &qp_exps)?;

    let mut rp_exps = Vec::with_capacity((p.u - 1) * p.e1p);
    tau_pow = Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            rp_exps.push(coins.s.zeta_p * tau_pow);
        }
        tau_pow *= coins.s.tau;
    }
    write_g1_batch(w, &rp_exps)?;

    let gy_exps: Vec<Fr> = (0..n_cols).map(|i| coins.s.zeta4 * coins.y[i]).collect();
    write_g1_batch(w, &gy_exps)?;

    // 4. Precompute shared G2 scalar ingredients and stream Plain then Alpha sector
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let lam_neg_u = lam(&v, -u);
    let lam_bprime_u = lam(&v, b_prime * u);
    let lam_betam1_u = lam(&v, pp.beta.pow([(p.m - 1) as u64]) * u);
    let eps_inv = coins.s.eps.inverse().expect("eps != 0");
    let r_field = coins.search.r_field(p);

    let legs = leg_list(p);
    let cells = cell_list(p);
    let om22_inv = coins.s.om22.inverse().expect("om22 != 0");
    let om12_div_om22 = coins.s.om12 * om22_inv;
    let zeta_inv = coins.s.zeta.inverse().expect("zeta != 0");
    let zeta_p_inv = coins.s.zeta_p.inverse().expect("zeta' != 0");
    let zeta4_inv = coins.s.zeta4.inverse().expect("zeta4 != 0");
    let kummer_at_u = u.pow([p.n as u64]) - p.c0_fr();
    let tau_e1 = coins.s.tau.pow([p.e1 as u64]);
    let tau_u_e1p = coins.s.tau.pow([(p.u * p.e1p) as u64]);

    for sector_scale in [Fr::one(), coins.s.alpha] {
        // R1 rows
        let mut tot_r1 = Vec::with_capacity(legs.len());
        let mut tot_r2 = Vec::with_capacity(legs.len());
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let x_exp = leg.exp(p) as u64;
            let ux = u.pow([x_exp]);
            let bp_ux = (b_prime * u).pow([x_exp]);
            let row1: Vec<Fr> = (0..n_cols)
                .map(|j| {
                    let mask_j = match leg.kind {
                        LegKind::V => {
                            ux * (coins.s.c3 * lam_bprime_u[j] - coins.s.c1 * lam_betam1_u[j])
                        }
                        LegKind::E | LegKind::O => {
                            ux * (coins.s.c1 * lam_neg_u[j] + coins.s.c2 * lam_bprime_u[j])
                                - (eps_inv * bp_ux)
                                    * (coins.s.c2 * lam_betam1_u[j] + coins.s.c3 * lam_neg_u[j])
                        }
                    };
                    let h1_j = lscale * (r_field[j] + qap_ev.a_tau[j]) + mask_j;
                    let h2_j = lscale * (qap_ev.b_tau[j] - coins.y[j]);
                    sector_scale * (h1_j - om12_div_om22 * h2_j)
                })
                .collect();
            tot_r1.push(row1.iter().copied().sum::<Fr>());
            write_g2_batch(w, &row1)?;
        }
        // R2 rows
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let row2: Vec<Fr> = (0..n_cols)
                .map(|j| {
                    let h2_j = lscale * (qap_ev.b_tau[j] - coins.y[j]);
                    sector_scale * (h2_j * om22_inv)
                })
                .collect();
            tot_r2.push(row2.iter().copied().sum::<Fr>());
            write_g2_batch(w, &row2)?;
        }
        write_g2_batch(w, &tot_r1)?;
        write_g2_batch(w, &tot_r2)?;

        // QB
        let mut qb_exps = Vec::with_capacity(cells.len() * p.mq);
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z_cell(cell.is_key_cell()) * zeta_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.mq {
                qb_exps.push(base * t_pow);
                t_pow *= tau_e1;
            }
        }
        write_g2_batch(w, &qb_exps)?;

        // RB
        let mut rb_exps = Vec::with_capacity(cells.len() * p.wr);
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z0_tau * zeta_p_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.wr {
                rb_exps.push(base * t_pow);
                t_pow *= tau_u_e1p;
            }
        }
        write_g2_batch(w, &rb_exps)?;

        // SC
        let sc_exps: Vec<Fr> = legs
            .iter()
            .map(|&leg| sector_scale * leg_scale_raw(p, coins, leg))
            .collect();
        write_g2_batch(w, &sc_exps)?;

        // GB
        for cross in CrossIdx::ALL {
            let base = sector_scale * coins.s.pi * cross_val(coins, cross) * zeta4_inv;
            let mut row = Vec::with_capacity(2 * p.n - 1);
            let mut u_pow = Fr::one();
            for _ in 0..(2 * p.n - 1) {
                row.push(base * u_pow);
                u_pow *= u;
            }
            write_g2_batch(w, &row)?;
        }

        // GM
        for tie in TieIdx::ALL {
            let base = sector_scale * coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
            let mut row = Vec::with_capacity(p.n - 1);
            let mut u_pow = Fr::one();
            for _ in 0..(p.n - 1) {
                row.push(base * u_pow);
                u_pow *= u;
            }
            write_g2_batch(w, &row)?;
        }
    }

    // 5. Write gT
    gt.0.serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(header)
}

/// Randomized streaming BN254 encryption directly to a `Write` sink.
pub fn encrypt_streaming_bn254<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(pp, rng);
    encrypt_streaming_bn254_with_coins(w, pp, form_oracle, kdf, msg, seed, &coins)
}

/// True constant-memory streaming BN254 decryption directly from any `Read` source.
///
/// Folds every `G1` and `G2` ciphertext block on the fly into witness projections and
/// uses the `2*K1 + 2*Mq + Wr + 1` pairing factoring (418 pairings per sector at full
/// 100-bit `Params.main`, keeping RAM in the tens of megabytes even for 7.88 GiB streams).
pub fn decrypt_streaming_bn254<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
) -> Result<Option<Msg>> {
    let p = &pp.params;
    if !pp.relation.is_witness(x) {
        return Err(PraxisError::InvalidWitness(
            "x is not a valid witness for relation".into(),
        ));
    }

    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if magic != WIRE_MAGIC {
        return Err(PraxisError::DecryptionError(
            "invalid ciphertext magic".into(),
        ));
    }
    let mut ver_bytes = [0u8; 2];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    if u16::from_le_bytes(ver_bytes) != WIRE_VERSION {
        return Err(PraxisError::DecryptionError(
            "unsupported wire version".into(),
        ));
    }
    let mut fp = [0u8; 32];
    r.read_exact(&mut fp).map_err(io_err)?;
    if fp != params_fingerprint(p) {
        return Err(PraxisError::DecryptionError(
            "ciphertext Params fingerprint mismatch".into(),
        ));
    }
    let mut seed = [0u8; 32];
    let mut cm = [0u8; 32];
    r.read_exact(&mut seed).map_err(io_err)?;
    r.read_exact(&mut cm).map_err(io_err)?;

    // Compute witness-side scalars up front before streaming group elements
    let form_mat = form_oracle.sample_forms(p, &seed);
    let v = expand_form_vecs(p, &form_mat);
    let weights = HonestWeights::compute(p, pp.beta, &v, x);
    let wk = weights.w_key();
    if wk.is_zero() {
        return Ok(None);
    }
    let quot = pp.qap.honest_quot(p, &pp.relation, x)?;
    let (_tp, tie_quot) = honest_tie_scalars(p, pp.beta, &weights);
    let cross_scalars = honest_cross_scalars(p, pp.beta, &weights);

    let n_cols = p.n_vars + 1;
    let legs = leg_list(p);
    let cells = cell_list(p);

    // Helper: fold a streamed G1 row of length n_cols into ∑ x[i] * pt[i] in parallel with rayon
    let mut g1_row_buf = vec![0u8; n_cols * BN254_G1_COMPRESSED_BYTES];
    let mut fold_g1_row = |r: &mut R| -> Result<G1Projective> {
        r.read_exact(&mut g1_row_buf).map_err(io_err)?;
        g1_row_buf
            .par_chunks_exact(BN254_G1_COMPRESSED_BYTES)
            .zip(x[..n_cols].par_iter())
            .try_fold(G1Projective::zero, |mut acc, (chunk, &xi)| {
                if !xi.is_zero() {
                    let aff = G1Affine::deserialize_compressed(chunk).map_err(|e| {
                        PraxisError::DecryptionError(format!("G1 deserialize failed: {e}"))
                    })?;
                    let pt: G1Projective = aff.into();
                    if xi.is_one() {
                        acc += pt;
                    } else {
                        acc += pt * xi;
                    }
                }
                Ok(acc)
            })
            .try_reduce(G1Projective::zero, |a, b| Ok(a + b))
    };

    // 1. Stream G1 block
    let mut l1_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l1_x.push(fold_g1_row(r)?);
    }
    let mut l2_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l2_x.push(fold_g1_row(r)?);
    }
    for _ in 0..(2 * p.k1) {
        let _ = read_g1(r)?; // totL1, totL2
    }

    // Stream QP[a] and immediately accumulate hk_qp[j], ho_qp[j] (only 2 * Mq G1 points in RAM!)
    let mut hk_qp = vec![G1Projective::zero(); p.mq];
    let mut ho_qp = vec![G1Projective::zero(); p.mq];
    for a in 0..p.e1 {
        let qp_a = read_g1(r)?;
        for j in 0..p.mq {
            let ck = poly_coeff(&quot.hk, a + p.e1 * j);
            if !ck.is_zero() {
                hk_qp[j] += qp_a * (-ck);
            }
            let co = poly_coeff(&quot.ho, a + p.e1 * j);
            if !co.is_zero() {
                ho_qp[j] += qp_a * (-co);
            }
        }
    }

    // Stream RP[s] (non-multiples of U) and immediately accumulate r_rp[j] (only Wr G1 points!)
    let mut r_rp = vec![G1Projective::zero(); p.wr];
    for a in 0..(p.u * p.e1p) {
        if a % p.u == 0 {
            continue;
        }
        let rp_a = read_g1(r)?;
        for (j, acc) in r_rp.iter_mut().enumerate().take(p.wr) {
            let c = poly_coeff(&quot.r, a + p.u * p.e1p * j);
            if !c.is_zero() {
                *acc += rp_a * (-c);
            }
        }
    }

    let gy_x = fold_g1_row(r)?;

    // 2. Stream Plain then Alpha G2 sectors and evaluate (lam0, psi0), (lam1, psi1)
    let mut g2_row_buf = vec![0u8; n_cols * BN254_G2_COMPRESSED_BYTES];
    let mut eval_sector = |r: &mut R| -> Result<(PairingOutput<Bn254>, PairingOutput<Bn254>)> {
        let mut fold_g2_row = |r: &mut R| -> Result<G2Projective> {
            r.read_exact(&mut g2_row_buf).map_err(io_err)?;
            g2_row_buf
                .par_chunks_exact(BN254_G2_COMPRESSED_BYTES)
                .zip(x[..n_cols].par_iter())
                .try_fold(G2Projective::zero, |mut acc, (chunk, &xj)| {
                    if !xj.is_zero() {
                        let aff = G2Affine::deserialize_compressed(chunk).map_err(|e| {
                            PraxisError::DecryptionError(format!("G2 deserialize failed: {e}"))
                        })?;
                        let pt: G2Projective = aff.into();
                        if xj.is_one() {
                            acc += pt;
                        } else {
                            acc += pt * xj;
                        }
                    }
                    Ok(acc)
                })
                .try_reduce(G2Projective::zero, |a, b| Ok(a + b))
        };

        let mut r1_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r1_x.push(fold_g2_row(r)?);
        }
        let mut r2_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r2_x.push(fold_g2_row(r)?);
        }
        for _ in 0..(2 * legs.len()) {
            let _ = read_g2(r)?; // totR1, totR2
        }

        // Fold QB directly into qb_key[j] and qb_other[j]
        let mut qb_key = vec![G2Projective::zero(); p.mq];
        let mut qb_other = vec![G2Projective::zero(); p.mq];
        for &cell in &cells {
            let is_key = cell.is_key_cell();
            let w = if is_key { wk } else { cell.weight(p, &weights) };
            for j in 0..p.mq {
                let pt = read_g2(r)?;
                if !w.is_zero() {
                    if is_key {
                        qb_key[j] += pt * w;
                    } else {
                        qb_other[j] += pt * w;
                    }
                }
            }
        }

        // Fold RB directly into rb_sum[j]
        let mut rb_sum = vec![G2Projective::zero(); p.wr];
        for &cell in &cells {
            let w = cell.weight(p, &weights);
            for slot in rb_sum.iter_mut().take(p.wr) {
                let pt = read_g2(r)?;
                if !w.is_zero() {
                    *slot += pt * w;
                }
            }
        }

        // Read SC
        let mut sc = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            sc.push(read_g2(r)?);
        }

        // Fold GB and GM directly into a single G2 point acc_gy_g2!
        let mut acc_gy_g2 = G2Projective::zero();
        for row in &cross_scalars {
            for &c in row.iter().take(2 * p.n - 1) {
                let pt = read_g2(r)?;
                if !c.is_zero() {
                    acc_gy_g2 += pt * (-c);
                }
            }
        }
        for row in &tie_quot {
            for &c in row.iter().take(p.n - 1) {
                let pt = read_g2(r)?;
                if !c.is_zero() {
                    acc_gy_g2 += pt * (-c);
                }
            }
        }

        // Assemble multi-pairing for Lambda (2*K1 + 2*Mq + Wr + 1 pairings total)
        let mut g1_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
        let mut g2_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
        let mut g1_psi = Vec::with_capacity(p.k1);
        let mut g2_psi = Vec::with_capacity(p.k1);

        for k1 in 0..p.k1 {
            let mut acc_r1 = G2Projective::zero();
            let mut acc_r2 = G2Projective::zero();
            let mut acc_sc = G2Projective::zero();
            for (l_idx, &leg) in legs.iter().enumerate() {
                let w = Cell { k1, leg }.weight(p, &weights);
                if !w.is_zero() {
                    acc_r1 += r1_x[l_idx] * w;
                    acc_r2 += r2_x[l_idx] * w;
                    acc_sc += sc[l_idx] * w;
                }
            }
            g1_lam.push(l1_x[k1]);
            g2_lam.push(acc_r1);
            g1_lam.push(l2_x[k1]);
            g2_lam.push(acc_r2);
            g1_psi.push(l1_x[k1]);
            g2_psi.push(acc_sc);
        }

        for j in 0..p.mq {
            g1_lam.push(hk_qp[j]);
            g2_lam.push(qb_key[j]);
            g1_lam.push(ho_qp[j]);
            g2_lam.push(qb_other[j]);
        }
        for j in 0..p.wr {
            g1_lam.push(r_rp[j]);
            g2_lam.push(rb_sum[j]);
        }
        g1_lam.push(gy_x);
        g2_lam.push(acc_gy_g2);

        let lam_val = Bn254Groups::multi_pairing(&g1_lam, &g2_lam);
        let psi_val = Bn254Groups::multi_pairing(&g1_psi, &g2_psi);
        Ok((lam_val, psi_val))
    };

    let (lam0, psi0) = eval_sector(r)?;
    let (lam1, psi1) = eval_sector(r)?;

    let gt_fq12 = <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    let gt = PairingOutput::<Bn254>(gt_fq12);

    // 3. Recover t via BSGS / Kangaroo and unmask message
    let cx = c_x(p, x);
    let h_prime = Bn254Groups::gt_sub(
        &Bn254Groups::gt_sub(&lam1, &Bn254Groups::gt_scalar_mul(&gt, wk)),
        &Bn254Groups::gt_scalar_mul(&psi1, i128_to_fr(cx)),
    );
    let Some(t) = find_t_auto::<Bn254Groups>(&h_prime, &psi1, p.t_bound) else {
        return Ok(None);
    };
    let key_gt = Bn254Groups::gt_scalar_mul(
        &Bn254Groups::gt_sub(
            &lam0,
            &Bn254Groups::gt_scalar_mul(&psi0, i128_to_fr(cx + t)),
        ),
        wk.inverse().expect("wk != 0"),
    );

    Ok(Some(kdf.mask_msg::<Bn254Groups>(&key_gt, &cm)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Blake3FormOracle, Blake3Kdf, PublicParams, QapData, Relation, RowPoints, decrypt, encrypt,
    };
    use ark_bn254::Fr;
    use ark_ff::One;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn main_bn254_wire_size_is_about_7_88_gib() {
        let p = Params::main_bn254();
        let bytes = wire_byte_len(&p);
        let gib = (bytes as f64) / ((1u64 << 30) as f64);
        // Compressed BN254 G1=32B, G2=64B gives ~7.88 GiB matching Table 4 of the Praxis paper!
        assert!(
            (7.5..=8.2).contains(&gib),
            "expected ~7.88 GiB ciphertext at Params.main, got {gib:.3} GiB ({bytes} bytes)"
        );
    }

    #[test]
    fn wire_roundtrip_preserves_bn254_ciphertext_and_decrypts() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x9999);
        let msg = *b"streaming-wire-roundtrip-bn254!!";
        let ct =
            encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
                .unwrap();

        let mut buf = Vec::new();
        write_ciphertext_bn254(&mut buf, &params, &ct).unwrap();
        assert_eq!(buf.len(), wire_byte_len(&params));

        let decoded = read_ciphertext_bn254(&mut buf.as_slice(), &params).unwrap();
        let plain =
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &decoded, &witness)
                .unwrap()
                .expect("decoded ciphertext must decrypt");
        assert_eq!(plain, msg);
    }

    #[test]
    fn streaming_encrypt_matches_buffered_bytes_and_streaming_decrypt_recovers_msg() {
        use crate::encrypt_with_coins;
        use crate::qap::SparseQap;

        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense_qap = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp_dense = PublicParams::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xABCD_EF01);
        let seed = [0x55u8; 32];
        let coins = Coins::sample_valid(&pp_dense, &mut rng);
        let msg = *b"true-streaming-encrypt-decrypt!!";

        // Buffered path
        let ct = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buffered_bytes = Vec::new();
        write_ciphertext_bn254(&mut buffered_bytes, &params, &ct).unwrap();

        // Streaming path
        let mut streamed_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut streamed_bytes,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();

        assert_eq!(
            streamed_bytes, buffered_bytes,
            "streaming wire bytes must match buffered bytes bit-for-bit"
        );

        // Constant-RAM streaming decryption
        let recovered = decrypt_streaming_bn254(
            &mut streamed_bytes.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("streaming decrypt must recover exact message");
        assert_eq!(recovered, msg);
    }
}
