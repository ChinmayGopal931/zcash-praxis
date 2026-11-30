use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM, pairing::PairingOutput};
use ark_ff::{BigInt, Field, One, Zero};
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
use crate::forms::{FormOracle, Seed};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::{BilinearGroups, Bn254Groups};
use crate::keys::{Header, Kdf, Msg};
use crate::kummer::HonestWeights;
use crate::params::{Params, i128_to_fr};
use crate::published::{CrossIdx, count_g1, count_g2};
use crate::qap::poly_coeff;
use crate::search::{c_x, find_t_auto_windowed};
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
/// Cap upfront Vec reservations on untrusted wire reads before reading elements from `r`.
const INITIAL_WIRE_VEC_CAP: usize = 4096;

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
        let mut out = Vec::with_capacity(len.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..len {
            out.push(read_g2(r)?);
        }
        Ok(out)
    };

    let mut r1 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r1.push(read_vec(n_cols)?);
    }
    let mut r2 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r2.push(read_vec(n_cols)?);
    }
    let tot_r1 = read_vec(n_legs)?;
    let tot_r2 = read_vec(n_legs)?;

    let mut qb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cells {
        qb.push(read_vec(params.mq)?);
    }
    let mut rb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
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
    params.validate_bn254()?;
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
    params.validate_bn254()?;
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
    let mut l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l1.push(row);
    }
    let mut l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l2.push(row);
    }
    let mut tot_l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l1.push(read_g1(r)?);
    }
    let mut tot_l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l2.push(read_g1(r)?);
    }
    let mut qp = Vec::with_capacity(params.e1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.e1 {
        qp.push(read_g1(r)?);
    }
    let rp_len = params.u.saturating_mul(params.e1p);
    let mut rp = Vec::with_capacity(rp_len.min(INITIAL_WIRE_VEC_CAP));
    for s in 0..rp_len {
        if s % params.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(read_g1(r)?));
        }
    }
    let mut gy = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cols {
        gy.push(read_g1(r)?);
    }

    let g2_plain = read_sector_g2(r, params)?;
    let g2_alpha = read_sector_g2(r, params)?;

    let gt_fq12 = <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    if gt_fq12.is_zero() {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }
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

const G1_ENC_CHUNK_ELEMS: usize = 65_536; // 2 MiB serialized G1 wire chunk
const G2_ENC_CHUNK_ELEMS: usize = 32_768; // 2 MiB serialized G2 wire chunk
const DEC_G1_CHUNK_PTS: usize = 8_192;
const DEC_G2_CHUNK_PTS: usize = 8_192;
const DEC_ROW_FOLD_CHUNK_PTS: usize = 16_384;
const PAR_FILL_THRESHOLD: usize = 2048;
const PAR_FOLD_THRESHOLD: usize = 512;

struct G1BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Fr>,
    proj: Vec<G1Projective>,
    z: Vec<ark_bn254::Fq>,
    out: Vec<u8>,
}

impl<'a, W: Write> G1BatchWriter<'a, W> {
    fn new(w: &'a mut W) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        Bn254Groups::batch_enc1_compressed_into(
            &self.exps,
            &mut self.proj,
            &mut self.z,
            &mut self.out,
        )
        .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))?;
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == G1_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = G1_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = G1_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }
}

struct G2BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Fr>,
    proj: Vec<G2Projective>,
    z: Vec<ark_bn254::Fq2>,
    out: Vec<u8>,
}

impl<'a, W: Write> G2BatchWriter<'a, W> {
    fn new(w: &'a mut W) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        Bn254Groups::batch_enc2_compressed_into(
            &self.exps,
            &mut self.proj,
            &mut self.z,
            &mut self.out,
        )
        .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))?;
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G2 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == G2_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_r1_v_row(
        &mut self,
        s_a: Fr,
        s_b: Fr,
        s_m: Fr,
        r_plus_a: &[Fr],
        b_minus_y: &[Fr],
        mask_v: &[Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                }
            }
            offset = end;
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_r1_eo_row(
        &mut self,
        s_a: Fr,
        s_b: Fr,
        s_m1: Fr,
        s_m2: Fr,
        r_plus_a: &[Fr],
        b_minus_y: &[Fr],
        mask_eo1: &[Fr],
        mask_eo2: &[Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j]
                            + s_b * b_minus_y[j]
                            + s_m1 * mask_eo1[j]
                            + s_m2 * mask_eo2[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j]
                        + s_b * b_minus_y[j]
                        + s_m1 * mask_eo1[j]
                        + s_m2 * mask_eo2[j];
                }
            }
            offset = end;
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }
}

fn skip_exact<R: Read>(r: &mut R, mut n_bytes: usize, scratch: &mut [u8]) -> Result<()> {
    debug_assert!(!scratch.is_empty());
    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    while n_bytes > 0 {
        let step = n_bytes.min(scratch.len());
        r.read_exact(&mut scratch[..step]).map_err(io_err)?;
        n_bytes -= step;
    }
    Ok(())
}

#[inline]
fn validate_g2_affine(aff: G2Affine) -> Result<G2Affine> {
    if !aff.is_on_curve() {
        return Err(PraxisError::DecryptionError(
            "G2 point is not on curve".into(),
        ));
    }
    Ok(aff)
}

fn deser_g1_chunk(raw: &[u8]) -> Result<Vec<G1Affine>> {
    debug_assert_eq!(raw.len() % BN254_G1_COMPRESSED_BYTES, 0);
    if raw.len() < PAR_FOLD_THRESHOLD * BN254_G1_COMPRESSED_BYTES {
        return raw
            .chunks_exact(BN254_G1_COMPRESSED_BYTES)
            .map(|slot| {
                G1Affine::deserialize_compressed(slot).map_err(|e| {
                    PraxisError::DecryptionError(format!("G1 deserialize failed: {e}"))
                })
            })
            .collect();
    }
    raw.par_chunks_exact(BN254_G1_COMPRESSED_BYTES)
        .map(|slot| {
            G1Affine::deserialize_compressed(slot)
                .map_err(|e| PraxisError::DecryptionError(format!("G1 deserialize failed: {e}")))
        })
        .collect()
}

fn deser_g2_chunk_unchecked(raw: &[u8]) -> Result<Vec<G2Affine>> {
    debug_assert_eq!(raw.len() % BN254_G2_COMPRESSED_BYTES, 0);
    if raw.len() < PAR_FOLD_THRESHOLD * BN254_G2_COMPRESSED_BYTES {
        return raw
            .chunks_exact(BN254_G2_COMPRESSED_BYTES)
            .map(|slot| {
                let aff = G2Affine::deserialize_compressed_unchecked(slot).map_err(|e| {
                    PraxisError::DecryptionError(format!("G2 deserialize failed: {e}"))
                })?;
                validate_g2_affine(aff)
            })
            .collect();
    }
    raw.par_chunks_exact(BN254_G2_COMPRESSED_BYTES)
        .map(|slot| {
            let aff = G2Affine::deserialize_compressed_unchecked(slot)
                .map_err(|e| PraxisError::DecryptionError(format!("G2 deserialize failed: {e}")))?;
            validate_g2_affine(aff)
        })
        .collect()
}

fn msm_g1(pts: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return G1Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = G1Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += G1Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    G1Projective::msm_unchecked(pts, scalars)
}

fn msm_g2(pts: &[G2Affine], scalars: &[Fr]) -> G2Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return G2Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = G2Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += G2Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    G2Projective::msm_unchecked(pts, scalars)
}

struct G2SubgroupChecker {
    acc: G2Projective,
    pts_buf: Vec<G2Affine>,
    bigints_buf: Vec<BigInt<4>>,
}

impl G2SubgroupChecker {
    fn new() -> Self {
        Self {
            acc: G2Projective::zero(),
            pts_buf: Vec::with_capacity(DEC_G2_CHUNK_PTS),
            bigints_buf: Vec::with_capacity(DEC_G2_CHUNK_PTS),
        }
    }

    fn flush(&mut self) {
        if self.pts_buf.is_empty() {
            return;
        }
        let mut rng = rand::thread_rng();
        self.bigints_buf.clear();
        self.bigints_buf.reserve(self.pts_buf.len());
        for _ in 0..self.pts_buf.len() {
            let r = loop {
                let v = rng.r#gen::<u128>();
                if v != 0 {
                    break v;
                }
            };
            self.bigints_buf
                .push(BigInt::new([r as u64, (r >> 64) as u64, 0, 0]));
        }
        if self.pts_buf.len() <= 4 {
            for (&pt, bi) in self.pts_buf.iter().zip(self.bigints_buf.iter()) {
                self.acc += pt.mul_bigint(bi.0);
            }
        } else {
            self.acc += G2Projective::msm_bigint(&self.pts_buf, &self.bigints_buf);
        }
        self.pts_buf.clear();
    }

    fn record_slice(&mut self, pts: &[G2Affine]) {
        let mut slice = pts;
        while !slice.is_empty() {
            let avail = DEC_G2_CHUNK_PTS - self.pts_buf.len();
            let take = avail.min(slice.len());
            self.pts_buf.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.pts_buf.len() == DEC_G2_CHUNK_PTS {
                self.flush();
            }
        }
    }

    fn verify_and_reset(&mut self) -> Result<()> {
        self.flush();
        let aff = self.acc.into_affine();
        if !aff.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::DecryptionError(
                "G2 subgroup check failed".into(),
            ));
        }
        self.acc = G2Projective::zero();
        Ok(())
    }
}

fn fold_g1_row<R: Read>(r: &mut R, x: &[Fr], chunk_buf: &mut [u8]) -> Result<G1Projective> {
    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    let n_cols = x.len();
    let mut acc = G1Projective::zero();
    let mut offset = 0usize;
    while offset < n_cols {
        let chunk_cols = (n_cols - offset).min(DEC_ROW_FOLD_CHUNK_PTS);
        let byte_len = chunk_cols * BN254_G1_COMPRESSED_BYTES;
        r.read_exact(&mut chunk_buf[..byte_len]).map_err(io_err)?;
        let raw = &chunk_buf[..byte_len];
        let x_slice = &x[offset..offset + chunk_cols];
        if chunk_cols < PAR_FOLD_THRESHOLD {
            for (slot, &xi) in raw
                .chunks_exact(BN254_G1_COMPRESSED_BYTES)
                .zip(x_slice.iter())
            {
                if !xi.is_zero() {
                    let aff = G1Affine::deserialize_compressed(slot).map_err(|e| {
                        PraxisError::DecryptionError(format!("G1 deserialize failed: {e}"))
                    })?;
                    if xi.is_one() {
                        acc += &aff;
                    } else {
                        acc += G1Projective::from(aff) * xi;
                    }
                }
            }
        } else {
            let chunk_acc = raw
                .par_chunks_exact(BN254_G1_COMPRESSED_BYTES)
                .zip(x_slice.par_iter())
                .try_fold(G1Projective::zero, |mut a, (slot, &xi)| {
                    if !xi.is_zero() {
                        let aff = G1Affine::deserialize_compressed(slot).map_err(|e| {
                            PraxisError::DecryptionError(format!("G1 deserialize failed: {e}"))
                        })?;
                        if xi.is_one() {
                            a += &aff;
                        } else {
                            a += G1Projective::from(aff) * xi;
                        }
                    }
                    Ok(a)
                })
                .try_reduce(G1Projective::zero, |a, b| Ok(a + b))?;
            acc += chunk_acc;
        }
        offset += chunk_cols;
    }
    Ok(acc)
}

fn fold_g2_row<R: Read>(
    r: &mut R,
    x: &[Fr],
    chunk_buf: &mut [u8],
    decoded_affs: &mut Vec<G2Affine>,
    decoded_scalars: &mut Vec<Fr>,
    g2_checker: &mut G2SubgroupChecker,
) -> Result<G2Projective> {
    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    let n_cols = x.len();
    let mut acc = G2Projective::zero();
    let mut offset = 0usize;
    while offset < n_cols {
        let chunk_cols = (n_cols - offset).min(DEC_ROW_FOLD_CHUNK_PTS);
        let byte_len = chunk_cols * BN254_G2_COMPRESSED_BYTES;
        r.read_exact(&mut chunk_buf[..byte_len]).map_err(io_err)?;
        let raw = &chunk_buf[..byte_len];
        let x_slice = &x[offset..offset + chunk_cols];
        decoded_affs.clear();
        decoded_scalars.clear();
        if chunk_cols < PAR_FOLD_THRESHOLD {
            for (slot, &xj) in raw
                .chunks_exact(BN254_G2_COMPRESSED_BYTES)
                .zip(x_slice.iter())
            {
                if !xj.is_zero() {
                    let aff = G2Affine::deserialize_compressed_unchecked(slot).map_err(|e| {
                        PraxisError::DecryptionError(format!("G2 deserialize failed: {e}"))
                    })?;
                    let aff = validate_g2_affine(aff)?;
                    decoded_affs.push(aff);
                    decoded_scalars.push(xj);
                }
            }
            g2_checker.record_slice(decoded_affs);
            for (&aff, &xj) in decoded_affs.iter().zip(decoded_scalars.iter()) {
                if xj.is_one() {
                    acc += &aff;
                } else {
                    acc += G2Projective::from(aff) * xj;
                }
            }
        } else {
            let pairs: Vec<(G2Affine, Fr)> = raw
                .par_chunks_exact(BN254_G2_COMPRESSED_BYTES)
                .zip(x_slice.par_iter())
                .filter_map(|(slot, &xj)| {
                    if xj.is_zero() {
                        None
                    } else {
                        Some(
                            G2Affine::deserialize_compressed_unchecked(slot)
                                .map_err(|e| {
                                    PraxisError::DecryptionError(format!(
                                        "G2 deserialize failed: {e}"
                                    ))
                                })
                                .and_then(validate_g2_affine)
                                .map(|aff| (aff, xj)),
                        )
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            for &(aff, xj) in &pairs {
                decoded_affs.push(aff);
                decoded_scalars.push(xj);
            }
            g2_checker.record_slice(decoded_affs);
            let chunk_acc = pairs
                .par_iter()
                .fold(G2Projective::zero, |mut a, &(aff, xj)| {
                    if xj.is_one() {
                        a += &aff;
                    } else {
                        a += G2Projective::from(aff) * xj;
                    }
                    a
                })
                .reduce(G2Projective::zero, |a, b| a + b);
            acc += chunk_acc;
        }
        offset += chunk_cols;
    }
    Ok(acc)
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
    p.validate_bounds()?;
    coins.check_valid_sparse(pp)?;
    let n_cols = p.n_vars + 1;

    // 1. Sparse QAP evaluation at tau in O(D + nnz(S))
    let qap_ev = pp.qap.eval_at_tau(p, &pp.relation, coins.s.tau)?;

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

    // 3. Stream G1 in exact `g1Order`: L1, L2, totL1, totL2, QP, RP, GY
    let mut g1_writer = G1BatchWriter::new(w);
    let y_slice = &coins.y[..n_cols];
    let sum_y: Fr = y_slice.iter().copied().sum();
    let mut tot_l1_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l1_exps.push(pk1 * sum_y);
        g1_writer.push_scaled(pk1, y_slice)?;
    }

    let mut l2_base = vec![Fr::zero(); n_cols];
    if n_cols >= PAR_FILL_THRESHOLD {
        l2_base
            .par_iter_mut()
            .zip(y_slice.par_iter())
            .zip(qap_ev.a_tau.par_iter())
            .for_each(|((dst, &yi), &ai)| {
                *dst = coins.s.om12 * yi + coins.s.om22 * ai;
            });
    } else {
        for i in 0..n_cols {
            l2_base[i] = coins.s.om12 * y_slice[i] + coins.s.om22 * qap_ev.a_tau[i];
        }
    }
    let sum_l2_base: Fr = l2_base.iter().copied().sum();
    let mut tot_l2_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l2_exps.push(pk1 * sum_l2_base);
        g1_writer.push_scaled(pk1, &l2_base)?;
    }
    drop(l2_base);

    g1_writer.extend_from_slice(&tot_l1_exps)?;
    g1_writer.extend_from_slice(&tot_l2_exps)?;

    let mut tau_pow = Fr::one();
    for _ in 0..p.e1 {
        g1_writer.push(coins.s.zeta * tau_pow)?;
        tau_pow *= coins.s.tau;
    }

    tau_pow = Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            g1_writer.push(coins.s.zeta_p * tau_pow)?;
        }
        tau_pow *= coins.s.tau;
    }

    g1_writer.push_scaled(coins.s.zeta4, y_slice)?;
    g1_writer.flush()?;
    drop(g1_writer);

    // 4. Precompute shared G2 scalar ingredients and stream Plain then Alpha sector
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let [lam_neg_u, lam_bprime_u, lam_betam1_u]: [Vec<Fr>; 3] = form_oracle
        .eval_lam_batch(
            p,
            &seed,
            &[-u, b_prime * u, pp.beta.pow([(p.m - 1) as u64]) * u],
        )
        .try_into()
        .expect("eval_lam_batch returns 3 vectors");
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

    let mut r_plus_a = vec![Fr::zero(); n_cols];
    let mut b_minus_y = vec![Fr::zero(); n_cols];
    let mut mask_v_base = vec![Fr::zero(); n_cols];
    let mut mask_eo1 = vec![Fr::zero(); n_cols];
    let mut mask_eo2 = vec![Fr::zero(); n_cols];
    if n_cols >= PAR_FILL_THRESHOLD {
        r_plus_a
            .par_iter_mut()
            .zip(r_field.par_iter())
            .zip(qap_ev.a_tau.par_iter())
            .for_each(|((dst, &r), &a)| *dst = r + a);
        b_minus_y
            .par_iter_mut()
            .zip(qap_ev.b_tau.par_iter())
            .zip(y_slice.par_iter())
            .for_each(|((dst, &b), &y)| *dst = b - y);
        mask_v_base
            .par_iter_mut()
            .zip(lam_bprime_u.par_iter())
            .zip(lam_betam1_u.par_iter())
            .for_each(|((dst, &lb), &lm)| *dst = coins.s.c3 * lb - coins.s.c1 * lm);
        mask_eo1
            .par_iter_mut()
            .zip(lam_neg_u.par_iter())
            .zip(lam_bprime_u.par_iter())
            .for_each(|((dst, &ln), &lb)| *dst = coins.s.c1 * ln + coins.s.c2 * lb);
        mask_eo2
            .par_iter_mut()
            .zip(lam_betam1_u.par_iter())
            .zip(lam_neg_u.par_iter())
            .for_each(|((dst, &lm), &ln)| *dst = coins.s.c2 * lm + coins.s.c3 * ln);
    } else {
        for j in 0..n_cols {
            r_plus_a[j] = r_field[j] + qap_ev.a_tau[j];
            b_minus_y[j] = qap_ev.b_tau[j] - y_slice[j];
            mask_v_base[j] = coins.s.c3 * lam_bprime_u[j] - coins.s.c1 * lam_betam1_u[j];
            mask_eo1[j] = coins.s.c1 * lam_neg_u[j] + coins.s.c2 * lam_bprime_u[j];
            mask_eo2[j] = coins.s.c2 * lam_betam1_u[j] + coins.s.c3 * lam_neg_u[j];
        }
    }
    let sum_r_plus_a: Fr = r_plus_a.iter().copied().sum();
    let sum_b_minus_y: Fr = b_minus_y.iter().copied().sum();
    let sum_mask_v: Fr = mask_v_base.iter().copied().sum();
    let sum_mask_eo1: Fr = mask_eo1.iter().copied().sum();
    let sum_mask_eo2: Fr = mask_eo2.iter().copied().sum();

    let mut g2_writer = G2BatchWriter::new(w);
    for sector_scale in [Fr::one(), coins.s.alpha] {
        // R1 rows
        let mut tot_r1 = Vec::with_capacity(legs.len());
        let mut tot_r2 = Vec::with_capacity(legs.len());
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let x_exp = leg.exp(p) as u64;
            let ux = u.pow([x_exp]);
            let bp_ux = (b_prime * u).pow([x_exp]);
            let s_a = sector_scale * lscale;
            let s_b = -(s_a * om12_div_om22);
            let s_m1 = sector_scale * ux;
            match leg.kind {
                LegKind::V => {
                    tot_r1.push(s_a * sum_r_plus_a + s_b * sum_b_minus_y + s_m1 * sum_mask_v);
                    g2_writer.push_r1_v_row(s_a, s_b, s_m1, &r_plus_a, &b_minus_y, &mask_v_base)?;
                }
                LegKind::E | LegKind::O => {
                    let s_m2 = -(sector_scale * eps_inv * bp_ux);
                    tot_r1.push(
                        s_a * sum_r_plus_a
                            + s_b * sum_b_minus_y
                            + s_m1 * sum_mask_eo1
                            + s_m2 * sum_mask_eo2,
                    );
                    g2_writer.push_r1_eo_row(
                        s_a, s_b, s_m1, s_m2, &r_plus_a, &b_minus_y, &mask_eo1, &mask_eo2,
                    )?;
                }
            }
        }
        // R2 rows
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let s_r2 = sector_scale * lscale * om22_inv;
            tot_r2.push(s_r2 * sum_b_minus_y);
            g2_writer.push_scaled(s_r2, &b_minus_y)?;
        }
        g2_writer.extend_from_slice(&tot_r1)?;
        g2_writer.extend_from_slice(&tot_r2)?;

        // QB
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z_cell(cell.is_key_cell()) * zeta_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.mq {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_e1;
            }
        }

        // RB
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z0_tau * zeta_p_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.wr {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_u_e1p;
            }
        }

        // SC
        for &leg in &legs {
            g2_writer.push(sector_scale * leg_scale_raw(p, coins, leg))?;
        }

        // GB
        for cross in CrossIdx::ALL {
            let base = sector_scale * coins.s.pi * cross_val(coins, cross) * zeta4_inv;
            let mut u_pow = Fr::one();
            for _ in 0..(2 * p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }

        // GM
        for tie in TieIdx::ALL {
            let base = sector_scale * coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
            let mut u_pow = Fr::one();
            for _ in 0..(p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }
    }
    g2_writer.flush()?;
    drop(g2_writer);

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
    p.validate_bounds()?;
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

    // Compute witness-side scalars up front before streaming group elements without materializing v
    let weights = HonestWeights::compute_streaming(p, pp.beta, form_oracle, &seed, x);
    let wk = weights.w_key();
    if wk.is_zero() {
        return Ok(None);
    }
    let quot = pp.qap.honest_quot(p, &pp.relation, x)?;
    let (_tp, tie_quot) = honest_tie_scalars(p, pp.beta, &weights);
    let cross_scalars = honest_cross_scalars(p, pp.beta, &weights);

    let n_cols = p.n_vars + 1;
    let x_slice = &x[..n_cols];
    let legs = leg_list(p);
    let cells = cell_list(p);
    let mut skip_scratch = [0u8; 4096];

    // 1. Stream G1 block using bounded <= 512 KiB row-fold and <= 1.1 MiB MSM chunks
    let mut g1_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G1_COMPRESSED_BYTES];
    let mut l1_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l1_x.push(fold_g1_row(r, x_slice, &mut g1_chunk_buf)?);
    }
    let mut l2_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l2_x.push(fold_g1_row(r, x_slice, &mut g1_chunk_buf)?);
    }
    skip_exact(r, 2 * p.k1 * BN254_G1_COMPRESSED_BYTES, &mut skip_scratch)?;

    // Stream QP[a] in bounded chunks and accumulate hk_qp[j], ho_qp[j] via VariableBaseMSM
    let mut hk_qp = vec![G1Projective::zero(); p.mq];
    let mut ho_qp = vec![G1Projective::zero(); p.mq];
    let mut g1_raw_buf = vec![0u8; p.e1.min(DEC_G1_CHUNK_PTS) * BN254_G1_COMPRESSED_BYTES];
    let mut g1_scalars = Vec::with_capacity(p.e1.min(DEC_G1_CHUNK_PTS));
    for start in (0..p.e1).step_by(DEC_G1_CHUNK_PTS) {
        let len = (p.e1 - start).min(DEC_G1_CHUNK_PTS);
        let byte_len = len * BN254_G1_COMPRESSED_BYTES;
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = deser_g1_chunk(&g1_raw_buf[..byte_len])?;
        for j in 0..p.mq {
            g1_scalars.clear();
            let mut any_nz = false;
            for a in start..start + len {
                let ck = poly_coeff(&quot.hk, a + p.e1 * j);
                if !ck.is_zero() {
                    any_nz = true;
                }
                g1_scalars.push(-ck);
            }
            if any_nz {
                hk_qp[j] += msm_g1(&pts, &g1_scalars);
            }

            g1_scalars.clear();
            let mut any_nz_ho = false;
            for a in start..start + len {
                let co = poly_coeff(&quot.ho, a + p.e1 * j);
                if !co.is_zero() {
                    any_nz_ho = true;
                }
                g1_scalars.push(-co);
            }
            if any_nz_ho {
                ho_qp[j] += msm_g1(&pts, &g1_scalars);
            }
        }
    }

    // Stream RP[s] (non-multiples of U) in bounded chunks and accumulate r_rp[j] via VariableBaseMSM
    let mut r_rp = vec![G1Projective::zero(); p.wr];
    let mut a_cursor = 0usize;
    let mut remaining_rp = (p.u - 1) * p.e1p;
    let mut a_indices = Vec::with_capacity(remaining_rp.min(DEC_G1_CHUNK_PTS));
    while remaining_rp > 0 {
        let len = remaining_rp.min(DEC_G1_CHUNK_PTS);
        let byte_len = len * BN254_G1_COMPRESSED_BYTES;
        if g1_raw_buf.len() < byte_len {
            g1_raw_buf.resize(byte_len, 0);
        }
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = deser_g1_chunk(&g1_raw_buf[..byte_len])?;
        a_indices.clear();
        for _ in 0..len {
            while a_cursor.is_multiple_of(p.u) {
                a_cursor += 1;
            }
            a_indices.push(a_cursor);
            a_cursor += 1;
        }
        for (j, acc) in r_rp.iter_mut().enumerate().take(p.wr) {
            g1_scalars.clear();
            let mut any_nz = false;
            for &a in &a_indices {
                let c = poly_coeff(&quot.r, a + p.u * p.e1p * j);
                if !c.is_zero() {
                    any_nz = true;
                }
                g1_scalars.push(-c);
            }
            if any_nz {
                *acc += msm_g1(&pts, &g1_scalars);
            }
        }
        remaining_rp -= len;
    }

    let gy_x = fold_g1_row(r, x_slice, &mut g1_chunk_buf)?;
    drop(g1_chunk_buf);
    drop(g1_raw_buf);
    drop(g1_scalars);
    drop(a_indices);

    // Pre-normalize G1 points once and reuse across both Plain and Alpha multi-pairings
    let mut g1_lam_proj = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
    for k1 in 0..p.k1 {
        g1_lam_proj.push(l1_x[k1]);
        g1_lam_proj.push(l2_x[k1]);
    }
    for j in 0..p.mq {
        g1_lam_proj.push(hk_qp[j]);
        g1_lam_proj.push(ho_qp[j]);
    }
    g1_lam_proj.extend_from_slice(&r_rp);
    g1_lam_proj.push(gy_x);
    let g1_lam_aff = G1Projective::normalize_batch(&g1_lam_proj);
    let g1_psi_aff: Vec<G1Affine> = (0..p.k1).map(|k1| g1_lam_aff[2 * k1]).collect();
    drop(g1_lam_proj);

    // 2. Stream Plain then Alpha G2 sectors and evaluate (lam0, psi0), (lam1, psi1)
    let mut g2_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G2_COMPRESSED_BYTES];
    let mut g2_checker = G2SubgroupChecker::new();
    let mut decoded_affs = Vec::with_capacity(n_cols.min(DEC_ROW_FOLD_CHUNK_PTS));
    let mut decoded_scalars = Vec::with_capacity(n_cols.min(DEC_ROW_FOLD_CHUNK_PTS));
    let mut g2_raw_buf = Vec::new();
    let mut g2_col_pts = Vec::new();
    let mut g2_scalars = Vec::new();

    let mut eval_sector = |r: &mut R| -> Result<(PairingOutput<Bn254>, PairingOutput<Bn254>)> {
        let mut r1_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r1_x.push(fold_g2_row(
                r,
                x_slice,
                &mut g2_chunk_buf,
                &mut decoded_affs,
                &mut decoded_scalars,
                &mut g2_checker,
            )?);
        }
        let mut r2_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r2_x.push(fold_g2_row(
                r,
                x_slice,
                &mut g2_chunk_buf,
                &mut decoded_affs,
                &mut decoded_scalars,
                &mut g2_checker,
            )?);
        }
        skip_exact(
            r,
            2 * legs.len() * BN254_G2_COMPRESSED_BYTES,
            &mut skip_scratch,
        )?;

        // Fold QB directly into qb_key[j] and qb_other[j], skipping zero-weight cells
        let mut qb_key = vec![G2Projective::zero(); p.mq];
        let mut qb_other = vec![G2Projective::zero(); p.mq];
        if !cells.is_empty() {
            debug_assert!(cells[0].is_key_cell());
            let key_bytes = p.mq * BN254_G2_COMPRESSED_BYTES;
            g2_raw_buf.resize(key_bytes, 0);
            r.read_exact(&mut g2_raw_buf[..key_bytes]).map_err(io_err)?;
            let key_pts = deser_g2_chunk_unchecked(&g2_raw_buf[..key_bytes])?;
            g2_checker.record_slice(&key_pts);
            for (j, &pt) in key_pts.iter().enumerate() {
                if wk.is_one() {
                    qb_key[j] += &pt;
                } else {
                    qb_key[j] += G2Projective::from(pt) * wk;
                }
            }

            let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.mq.max(1)).max(1);
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let flush_qb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Fr>,
                            col_pts: &mut Vec<G2Affine>,
                            checker: &mut G2SubgroupChecker,
                            qb_other: &mut [G2Projective]|
             -> Result<()> {
                if weights_buf.is_empty() {
                    return Ok(());
                }
                let pts = deser_g2_chunk_unchecked(raw)?;
                checker.record_slice(&pts);
                for (j, slot) in qb_other.iter_mut().enumerate().take(p.mq) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.mq + j]);
                    }
                    *slot += msm_g2(col_pts, weights_buf);
                }
                raw.clear();
                weights_buf.clear();
                Ok(())
            };

            for &cell in &cells[1..] {
                let w = cell.weight(p, &weights);
                if w.is_zero() {
                    skip_bytes += key_bytes;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + key_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(w);
                    if g2_scalars.len() == cells_per_chunk {
                        flush_qb(
                            &mut g2_raw_buf,
                            &mut g2_scalars,
                            &mut g2_col_pts,
                            &mut g2_checker,
                            &mut qb_other,
                        )?;
                    }
                }
            }
            flush_qb(
                &mut g2_raw_buf,
                &mut g2_scalars,
                &mut g2_col_pts,
                &mut g2_checker,
                &mut qb_other,
            )?;
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        // Fold RB directly into rb_sum[j], skipping zero-weight cells
        let mut rb_sum = vec![G2Projective::zero(); p.wr];
        {
            let cell_bytes = p.wr * BN254_G2_COMPRESSED_BYTES;
            let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.wr.max(1)).max(1);
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let flush_rb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Fr>,
                            col_pts: &mut Vec<G2Affine>,
                            checker: &mut G2SubgroupChecker,
                            rb_sum: &mut [G2Projective]|
             -> Result<()> {
                if weights_buf.is_empty() {
                    return Ok(());
                }
                let pts = deser_g2_chunk_unchecked(raw)?;
                checker.record_slice(&pts);
                for (j, slot) in rb_sum.iter_mut().enumerate().take(p.wr) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.wr + j]);
                    }
                    *slot += msm_g2(col_pts, weights_buf);
                }
                raw.clear();
                weights_buf.clear();
                Ok(())
            };

            for &cell in &cells {
                let w = cell.weight(p, &weights);
                if w.is_zero() {
                    skip_bytes += cell_bytes;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + cell_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(w);
                    if g2_scalars.len() == cells_per_chunk {
                        flush_rb(
                            &mut g2_raw_buf,
                            &mut g2_scalars,
                            &mut g2_col_pts,
                            &mut g2_checker,
                            &mut rb_sum,
                        )?;
                    }
                }
            }
            flush_rb(
                &mut g2_raw_buf,
                &mut g2_scalars,
                &mut g2_col_pts,
                &mut g2_checker,
                &mut rb_sum,
            )?;
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        // Read SC
        let sc_bytes = legs.len() * BN254_G2_COMPRESSED_BYTES;
        g2_raw_buf.resize(sc_bytes, 0);
        r.read_exact(&mut g2_raw_buf[..sc_bytes]).map_err(io_err)?;
        let sc_aff = deser_g2_chunk_unchecked(&g2_raw_buf[..sc_bytes])?;
        g2_checker.record_slice(&sc_aff);

        // Fold GB and GM directly into acc_gy_g2 via bounded chunked MSM, skipping zero scalars
        let mut acc_gy_g2 = G2Projective::zero();
        {
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let gb_gm_scalars = cross_scalars
                .iter()
                .flat_map(|row| row.iter().take(2 * p.n - 1))
                .chain(tie_quot.iter().flat_map(|row| row.iter().take(p.n - 1)));
            for &c in gb_gm_scalars {
                if c.is_zero() {
                    skip_bytes += BN254_G2_COMPRESSED_BYTES;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + BN254_G2_COMPRESSED_BYTES, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(-c);
                    if g2_scalars.len() == DEC_G2_CHUNK_PTS {
                        let pts = deser_g2_chunk_unchecked(&g2_raw_buf)?;
                        g2_checker.record_slice(&pts);
                        acc_gy_g2 += msm_g2(&pts, &g2_scalars);
                        g2_raw_buf.clear();
                        g2_scalars.clear();
                    }
                }
            }
            if !g2_scalars.is_empty() {
                let pts = deser_g2_chunk_unchecked(&g2_raw_buf)?;
                g2_checker.record_slice(&pts);
                acc_gy_g2 += msm_g2(&pts, &g2_scalars);
                g2_raw_buf.clear();
                g2_scalars.clear();
            }
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        // Verify batched 128-bit RLC G2 subgroup check for the entire sector before multi_pairing
        g2_checker.verify_and_reset()?;

        // Assemble G2 inputs for Lambda (2*K1 + 2*Mq + Wr + 1 pairings total) and Psi (K1 pairings)
        let mut g2_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
        let mut g2_psi = Vec::with_capacity(p.k1);

        for k1 in 0..p.k1 {
            let mut acc_r1 = G2Projective::zero();
            let mut acc_r2 = G2Projective::zero();
            let mut acc_sc = G2Projective::zero();
            for (l_idx, &leg) in legs.iter().enumerate() {
                let w = Cell { k1, leg }.weight(p, &weights);
                if !w.is_zero() {
                    if w.is_one() {
                        acc_r1 += r1_x[l_idx];
                        acc_r2 += r2_x[l_idx];
                        acc_sc += &sc_aff[l_idx];
                    } else {
                        acc_r1 += r1_x[l_idx] * w;
                        acc_r2 += r2_x[l_idx] * w;
                        acc_sc += G2Projective::from(sc_aff[l_idx]) * w;
                    }
                }
            }
            g2_lam.push(acc_r1);
            g2_lam.push(acc_r2);
            g2_psi.push(acc_sc);
        }

        for j in 0..p.mq {
            g2_lam.push(qb_key[j]);
            g2_lam.push(qb_other[j]);
        }
        for slot in rb_sum.iter().take(p.wr) {
            g2_lam.push(*slot);
        }
        g2_lam.push(acc_gy_g2);

        let lam_val = Bn254Groups::multi_pairing_g1_affine(&g1_lam_aff, &g2_lam);
        let psi_val = Bn254Groups::multi_pairing_g1_affine(&g1_psi_aff, &g2_psi);
        Ok((lam_val, psi_val))
    };

    let (lam0, psi0) = eval_sector(r)?;
    let (lam1, psi1) = eval_sector(r)?;

    let gt_fq12 = <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    if gt_fq12.is_zero() {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }
    let gt = PairingOutput::<Bn254>(gt_fq12);
    if Bn254Groups::gt_is_invalid(&lam0)
        || Bn254Groups::gt_is_invalid(&lam1)
        || Bn254Groups::gt_is_invalid(&psi0)
        || Bn254Groups::gt_is_invalid(&psi1)
    {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }

    // 3. Recover t via BSGS / Kangaroo and unmask message
    let cx = c_x(p, x);
    let h_prime = Bn254Groups::gt_sub(
        &Bn254Groups::gt_sub(&lam1, &Bn254Groups::gt_scalar_mul(&gt, wk)),
        &Bn254Groups::gt_scalar_mul(&psi1, i128_to_fr(cx)),
    );
    let Some(t) = find_t_auto_windowed::<Bn254Groups>(&h_prime, &psi1, p.n_vars, p.g, p.t_bound)
    else {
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

    #[test]
    fn unaligned_n_buffered_and_streaming_roundtrip_and_non_send_oracle() {
        use crate::forms::FormMatrix;
        use crate::qap::SparseQap;
        use crate::{decrypt, encrypt_with_coins};
        use std::rc::Rc;

        // n_vars = 5, ring_d = 4 -> cols = 2, cols * ring_d = 8 > 5 (unaligned N)
        let params = Params::for_bn254_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(5, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, false, false, true]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense_qap = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp_dense = PublicParams::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x1357_2468);
        let seed = [0x88u8; 32];
        let coins = Coins::sample_valid(&pp_dense, &mut rng);
        let msg = *b"unaligned-n-streaming-roundtrip!";

        // Deliberately non-Send/non-Sync custom FormOracle using default trait fallbacks
        struct CustomOracle {
            _not_send: Rc<()>,
        }
        impl FormOracle for CustomOracle {
            fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
                Blake3FormOracle.sample_forms(params, seed)
            }
        }
        let custom = CustomOracle {
            _not_send: Rc::new(()),
        };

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
        assert_eq!(streamed_bytes, buffered_bytes);

        let mut custom_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut custom_bytes,
            &pp_sparse,
            &custom,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(custom_bytes, buffered_bytes);

        let dec_buf =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("buffered decrypt must succeed");
        assert_eq!(dec_buf, msg);

        let dec_stream = decrypt_streaming_bn254(
            &mut streamed_bytes.as_slice(),
            &pp_sparse,
            &custom,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("streaming decrypt with custom oracle must succeed");
        assert_eq!(dec_stream, msg);
    }

    fn setup_toy_sparse_stream() -> (
        Params,
        SparsePublicParams,
        Vec<Fr>,
        Msg,
        Seed,
        Coins,
        Vec<u8>,
    ) {
        use crate::qap::SparseQap;

        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xDECA_FBAD);
        let seed = [0x42u8; 32];
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let msg = *b"g2-subgroup-security-test-vector";
        let mut bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        (params, pp, witness, msg, seed, coins, bytes)
    }

    fn find_wrong_subgroup_g2_point() -> G2Affine {
        use ark_bn254::{Fq, Fq2};
        for k in 1u64..10_000 {
            let x = Fq2::new(Fq::from(k), Fq::one());
            if let Some(q) = G2Affine::get_point_from_x_unchecked(x, false)
                && q.is_on_curve()
                && !q.is_in_correct_subgroup_assuming_on_curve()
            {
                return q;
            }
        }
        panic!("failed to find wrong-subgroup G2 point");
    }

    #[test]
    fn decrypt_streaming_rejects_off_curve_g2_point() {
        use ark_bn254::{Fq, Fq2};
        use ark_ec::short_weierstrass::SWFlags;
        use ark_serialize::CanonicalSerializeWithFlags;

        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;

        // 1. Wire-level off-curve compressed x (no sqrt for x^3 + b in Fq2)
        let bad_x = (1u64..10_000)
            .map(|k| Fq2::new(Fq::from(k), Fq::zero()))
            .find(|&x| G2Affine::get_ys_from_x_unchecked(x).is_none())
            .expect("must find x with x^3 + b non-residue");
        let mut bad_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        bad_x
            .serialize_with_flags(&mut bad_bytes, SWFlags::YIsPositive)
            .unwrap();
        assert_eq!(bad_bytes.len(), BN254_G2_COMPRESSED_BYTES);

        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&bad_bytes);
        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(res.is_err(), "off-curve G2 x coordinate must be rejected");

        // 2. Direct validate_g2_affine defense-in-depth check on bad (x, y)
        let g2_gen = G2Affine::generator();
        let bad_pt = G2Affine::new_unchecked(g2_gen.x, g2_gen.y + Fq2::one());
        assert!(!bad_pt.is_on_curve());
        assert!(validate_g2_affine(bad_pt).is_err());
    }

    #[test]
    fn decrypt_streaming_rejects_single_wrong_subgroup_g2_point() {
        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        let q = find_wrong_subgroup_g2_point();

        let mut q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        q.serialize_compressed(&mut q_bytes).unwrap();
        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&q_bytes);

        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(
            res.is_err(),
            "single on-curve wrong-subgroup G2 point must be rejected"
        );
    }

    #[test]
    fn decrypt_streaming_rejects_cancelling_wrong_subgroup_g2_pair() {
        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        // witness is [1, 1, 1, 1, 0], so R1[0][0] and R1[0][1] both have x[0] == x[1] == 1,
        // meaning Q + (-Q) = 0 in the folded R1 accumulator, defeated by random 128-bit RLC.
        assert!(witness[0].is_one() && witness[1].is_one());
        let q = find_wrong_subgroup_g2_point();
        let neg_q = -q;

        let mut q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        let mut neg_q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        q.serialize_compressed(&mut q_bytes).unwrap();
        neg_q.serialize_compressed(&mut neg_q_bytes).unwrap();

        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&q_bytes);
        bytes[g2_plain_offset + BN254_G2_COMPRESSED_BYTES
            ..g2_plain_offset + 2 * BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&neg_q_bytes);

        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(
            res.is_err(),
            "cancelling (Q, -Q) wrong-subgroup G2 pair must be rejected"
        );
    }

    #[test]
    fn decrypt_streaming_rejects_truncated_skipped_stream() {
        use crate::forms::FormMatrix;

        let (params, pp, witness, msg, seed, coins, bytes) = setup_toy_sparse_stream();
        let n_cols = params.n_vars + 1;
        let n_legs = leg_list(&params).len();
        let n_cells = cell_list(&params).len();

        // 1. Truncate inside skipped totL1 / totL2 section
        let tot_l1_start = WIRE_HEADER_BYTES + (2 * params.k1 * n_cols) * BN254_G1_COMPRESSED_BYTES;
        let trunc_tot_l = &bytes[..tot_l1_start + BN254_G1_COMPRESSED_BYTES / 2];
        assert!(
            decrypt_streaming_bn254(
                &mut &*trunc_tot_l,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err(),
            "truncated stream inside skipped totL1 must error"
        );

        // 2. Construct a sparse-weight FormOracle (only const_col[0][0] = 1, rest 0 => wk = 1,
        //    all cell.exp > 0 weights and tail GB/GM entries are 0) to hit skipped QB/RB/GB!
        struct SparseZeroWeightOracle;
        impl FormOracle for SparseZeroWeightOracle {
            fn sample_forms(&self, p: &Params, _seed: &Seed) -> FormMatrix {
                let mut const_col = vec![vec![Fr::zero(); p.ring_d]; p.rows];
                const_col[0][0] = Fr::one();
                let mat = vec![vec![vec![Fr::zero(); p.ring_d]; p.cols]; p.rows];
                FormMatrix { const_col, mat }
            }
        }
        let mut sparse_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut sparse_bytes,
            &pp,
            &SparseZeroWeightOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        // Untruncated stream with trailing skipped entries must decrypt cleanly
        let recovered = decrypt_streaming_bn254(
            &mut sparse_bytes.as_slice(),
            &pp,
            &SparseZeroWeightOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("full sparse-weight stream must decrypt");
        assert_eq!(recovered, msg);

        let g2_plain_start = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        let qb_start =
            g2_plain_start + (2 * n_legs * n_cols + 2 * n_legs) * BN254_G2_COMPRESSED_BYTES;
        let rb_start = qb_start + n_cells * params.mq * BN254_G2_COMPRESSED_BYTES;
        let gb_start = rb_start + (n_cells * params.wr + n_legs) * BN254_G2_COMPRESSED_BYTES;

        // Truncate inside skipped QB (cell 1+), skipped RB (cell 1+), and skipped GB (tail)
        for (name, cut) in [
            ("QB", qb_start + params.mq * BN254_G2_COMPRESSED_BYTES + 16),
            ("RB", rb_start + params.wr * BN254_G2_COMPRESSED_BYTES + 16),
            (
                "GB",
                gb_start + (5 * (2 * params.n - 1) - 1) * BN254_G2_COMPRESSED_BYTES + 16,
            ),
        ] {
            let res = decrypt_streaming_bn254(
                &mut &sparse_bytes[..cut],
                &pp,
                &SparseZeroWeightOracle,
                &Blake3Kdf,
                &witness,
            );
            assert!(
                res.is_err(),
                "truncated stream inside skipped {name} must error"
            );
        }
    }

    #[test]
    fn read_ciphertext_bn254_truncated_max_safe_params_fails_immediately_without_large_reserve() {
        let max_safe_params =
            Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
                .unwrap();
        let mut header_only = Vec::with_capacity(WIRE_HEADER_BYTES);
        header_only.extend_from_slice(&WIRE_MAGIC);
        header_only.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        header_only.extend_from_slice(&params_fingerprint(&max_safe_params));
        header_only.extend_from_slice(&[0u8; 32]); // seed
        header_only.extend_from_slice(&[0u8; 32]); // cm
        assert_eq!(header_only.len(), WIRE_HEADER_BYTES);

        let res = read_ciphertext_bn254(&mut header_only.as_slice(), &max_safe_params);
        assert!(matches!(res, Err(PraxisError::DecryptionError(_))));
    }
}
