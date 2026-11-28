use ark_bn254::{Bn254, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{CurveGroup, pairing::PairingOutput};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use std::io::{Read, Write};

use crate::enc::{Ciphertext, SectorG2};
use crate::error::{PraxisError, Result};
use crate::grid::{cell_list, leg_list};
use crate::groups::Bn254Groups;
use crate::keys::Header;
use crate::params::Params;
use crate::published::{count_g1, count_g2};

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
    for slot in &ct.rp {
        if let Some(pt) = slot {
            write_g1(w, pt)?;
        }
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
        return Err(PraxisError::DecryptionError("invalid ciphertext magic".into()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Blake3FormOracle, Blake3Kdf, PublicParams, QapData, Relation, RowPoints, decrypt, encrypt};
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
        let ct = encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();

        let mut buf = Vec::new();
        write_ciphertext_bn254(&mut buf, &params, &ct).unwrap();
        assert_eq!(buf.len(), wire_byte_len(&params));

        let decoded = read_ciphertext_bn254(&mut buf.as_slice(), &params).unwrap();
        let plain = decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &decoded, &witness)
            .unwrap()
            .expect("decoded ciphertext must decrypt");
        assert_eq!(plain, msg);
    }
}
