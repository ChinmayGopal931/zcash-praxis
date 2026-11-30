//! Canonical JSON Known-Answer Tests (KATs) and differential verifiers bridging:
//! - `psivesely/praxis-lean` @ `60d3defeebd77caa0e57babe97991e672b948bb6` (`Lean v4.33.1`)
//! - `zcash/ironwood` @ `ab5d90f510a4d1bc9833c139600caeac4dbd19dd` (`Lean v4.30.0`)
//!
//! All 254/255-bit field elements (`BN254 Fr`, `Pallas Fp`, `Pallas Fq`) are canonically
//! encoded as 64-character lowercase little-endian hex strings (no `0x` prefix). Large integers
//! (`q_dec`, `t_bound_dec`, `c_x_dec`, `t_dec`) use decimal strings to avoid 53-bit JSON
//! precision loss. Optional Pallas points serialize `None` (`⊥`) as JSON `null`.

use ark_bn254::Fr;
use ark_ff::{BigInt, BigInteger, Field, One, PrimeField, Zero};
use ark_serialize::CanonicalDeserialize;
use ff::{Field as FfField, PrimeField as FfPrimeField};
use group::Group;
use pasta_curves::{arithmetic::CurveAffine, pallas};
use praxis_core::{
    BilinearGroups, Blake3Kdf, Ciphertext, Coins, ExpGroups, FormOracle, Gate, Kdf, Msg, Params,
    PublicParams, QapData, Relation, RowPoints, Seed, SparseQap,
    dec::{eval_lambda_comb, honest_cross_scalars},
    decrypt,
    enc::{ScalarCoins, SectorG2, encrypt_with_coins},
    forms::{FormMatrix, Rq, expand_form_vecs, rq_mul},
    grid::{Cell, leg_list},
    kummer::{HonestWeights, kmul, lam, sigma, z_of},
    params::{BN254_Q_DEC, i128_to_fr},
    published::{count_g1, count_g2},
    search::{SearchSample, c_x, find_t_bsgs},
    stack::honest_tie_scalars,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ironwood_crypto::{
    base_to_scalar_mod_q, commit_ivk_r, derive_nullifier, extract_p, fp_from_raw, ivk_q, merkle_q,
    note_commit_r, note_q, nullifier_k, poseidon_hash_2, poseidon_permute, spend_auth_g,
    value_commit_r, value_commit_v,
};
use crate::sinsemilla::{
    affine_coords, commit_ivk, commit_ivk_chunks, compute_merkle_root, fp_lsb, incomplete_add,
    merkle_chunks, merkle_crh, note_commit, note_commit_chunks, sinsemilla_hash,
    sinsemilla_hash_to_point, sinsemilla_s, sinsemilla_step,
};
use crate::types::MERKLE_DEPTH;

pub const KAT_VERSION: u32 = 1;
pub const PRAXIS_LEAN_REPO: &str = "https://github.com/psivesely/praxis-lean";
pub const PRAXIS_LEAN_COMMIT: &str = "60d3defeebd77caa0e57babe97991e672b948bb6";
pub const PRAXIS_LEAN_TOOLCHAIN: &str = "leanprover/lean4:v4.33.1";

pub const IRONWOOD_REPO: &str = "https://github.com/zcash/ironwood";
pub const IRONWOOD_COMMIT: &str = "ab5d90f510a4d1bc9833c139600caeac4dbd19dd";
pub const IRONWOOD_TOOLCHAIN: &str = "leanprover/lean4:v4.30.0";

/// Errors produced during KAT decoding, generation, or differential verification.
#[derive(Debug, Error)]
pub enum KatError {
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("KAT schema version mismatch: expected {expected}, got {actual}")]
    SchemaVersionMismatch { expected: u32, actual: u32 },

    #[error("KAT metadata mismatch for {field}: expected {expected}, got {actual}")]
    MetadataMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },

    #[error("hex decode error ({context}): {message}")]
    HexDecode { context: String, message: String },

    #[error("decimal decode error ({context}): {message}")]
    DecDecode { context: String, message: String },

    #[error("invalid off-curve or non-canonical Pallas point ({context})")]
    InvalidPoint { context: String },

    #[error("Params KAT mismatch for '{name}': {detail}")]
    ParamsMismatch { name: String, detail: String },

    #[error("RowPoints KAT mismatch: {detail}")]
    RowPointsMismatch { detail: String },

    #[error("QAP KAT mismatch: {detail}")]
    QapMismatch { detail: String },

    #[error("Kummer KAT mismatch: {detail}")]
    KummerMismatch { detail: String },

    #[error("Enc/Dec KAT mismatch: {detail}")]
    EncDecMismatch { detail: String },

    #[error("Ironwood KAT mismatch in '{section}' ({vector}): {detail}")]
    IronwoodMismatch {
        section: &'static str,
        vector: String,
        detail: String,
    },

    #[error("praxis-core error: {0}")]
    Praxis(#[from] praxis_core::PraxisError),
}

// ---------------------------------------------------------------------------
// Deterministic ZeroKdf and KatFormOracle for Lean-aligned algebraic testing
// ---------------------------------------------------------------------------

/// Zero-mask KDF (`derive_mask = [0u8; 32]`) isolating algebraic `ExpGroups`
/// encryption/decryption and `kappa` recovery from `Blake3Kdf` vs `Sym2`.
#[derive(Clone, Debug, Default)]
pub struct ZeroKdf;

impl Kdf for ZeroKdf {
    fn derive_mask<B: BilinearGroups>(&self, _key_elem: &B::GT) -> Msg {
        [0u8; 32]
    }
}

/// Deterministic `FormOracle` returning a fixed `FormMatrix`.
#[derive(Clone, Debug)]
pub struct KatFormOracle {
    pub matrix: FormMatrix,
}

impl FormOracle for KatFormOracle {
    fn sample_forms(&self, _params: &Params, _seed: &Seed) -> FormMatrix {
        self.matrix.clone()
    }
}

// ---------------------------------------------------------------------------
// Canonical hex, decimal, and Pallas point encoding/decoding helpers
// ---------------------------------------------------------------------------

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_32(s: &str, context: &str) -> Result<[u8; 32], KatError> {
    if s.len() != 64 {
        return Err(KatError::HexDecode {
            context: context.to_string(),
            message: format!("expected 64 lowercase hex chars, got {}", s.len()),
        });
    }
    if !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(KatError::HexDecode {
            context: context.to_string(),
            message: "hex string must contain only lowercase [0-9a-f]".into(),
        });
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| KatError::HexDecode {
            context: context.to_string(),
            message: format!("invalid hex byte {i}: {e}"),
        })?;
    }
    Ok(out)
}

/// Encode 32 bytes as 64-char lowercase hex.
pub fn bytes32_to_hex(bytes: &[u8; 32]) -> String {
    encode_hex_lower(bytes)
}

/// Decode 32 bytes from 64-char lowercase hex.
pub fn hex_to_bytes32(s: &str, context: &str) -> Result<[u8; 32], KatError> {
    decode_hex_32(s, context)
}

/// Encode BN254 `Fr` as 64-char lowercase little-endian hex.
pub fn fr_to_le_hex(x: &Fr) -> String {
    let bytes = x.into_bigint().to_bytes_le();
    encode_hex_lower(&bytes)
}

/// Decode BN254 `Fr` from canonical 64-char lowercase little-endian hex (rejecting `>= q`).
pub fn fr_from_le_hex(s: &str, context: &str) -> Result<Fr, KatError> {
    let bytes = decode_hex_32(s, context)?;
    let bi =
        BigInt::<4>::deserialize_uncompressed(&bytes[..]).map_err(|e| KatError::HexDecode {
            context: context.to_string(),
            message: format!("failed to deserialize Fr bigint: {e}"),
        })?;
    Fr::from_bigint(bi).ok_or_else(|| KatError::HexDecode {
        context: context.to_string(),
        message: "non-canonical Fr value (>= BN254 q)".into(),
    })
}

/// Encode `pallas::Base` (`Fp`) as 64-char lowercase little-endian hex.
pub fn fp_to_le_hex(x: &pallas::Base) -> String {
    encode_hex_lower(x.to_repr().as_ref())
}

/// Decode `pallas::Base` (`Fp`) from canonical 64-char lowercase little-endian hex.
pub fn fp_from_le_hex(s: &str, context: &str) -> Result<pallas::Base, KatError> {
    let bytes = decode_hex_32(s, context)?;
    Option::<pallas::Base>::from(pallas::Base::from_repr(bytes)).ok_or_else(|| {
        KatError::HexDecode {
            context: context.to_string(),
            message: "non-canonical Pallas Fp encoding".into(),
        }
    })
}

/// Encode `pallas::Scalar` (`Fq`) as 64-char lowercase little-endian hex.
pub fn fq_to_le_hex(x: &pallas::Scalar) -> String {
    encode_hex_lower(x.to_repr().as_ref())
}

/// Decode `pallas::Scalar` (`Fq`) from canonical 64-char lowercase little-endian hex.
pub fn fq_from_le_hex(s: &str, context: &str) -> Result<pallas::Scalar, KatError> {
    let bytes = decode_hex_32(s, context)?;
    Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(bytes)).ok_or_else(|| {
        KatError::HexDecode {
            context: context.to_string(),
            message: "non-canonical Pallas Fq encoding".into(),
        }
    })
}

/// Canonical affine Pallas point KAT representation.
/// `(00..00, 00..00)` represents the group identity when non-`Option`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PallasPointKat {
    pub x: String,
    pub y: String,
}

/// Encode `pallas::Point` into `PallasPointKat` (`(0..0, 0..0)` for identity).
pub fn point_to_kat(pt: &pallas::Point) -> PallasPointKat {
    match affine_coords(pt) {
        Some((x, y)) => PallasPointKat {
            x: fp_to_le_hex(&x),
            y: fp_to_le_hex(&y),
        },
        None => PallasPointKat {
            x: fp_to_le_hex(&pallas::Base::ZERO),
            y: fp_to_le_hex(&pallas::Base::ZERO),
        },
    }
}

/// Decode `PallasPointKat` into verified on-curve `pallas::Point`.
pub fn point_from_kat(kat: &PallasPointKat, context: &str) -> Result<pallas::Point, KatError> {
    let x = fp_from_le_hex(&kat.x, &format!("{context}.x"))?;
    let y = fp_from_le_hex(&kat.y, &format!("{context}.y"))?;
    if bool::from(x.is_zero()) && bool::from(y.is_zero()) {
        return Ok(pallas::Point::identity());
    }
    let aff = pallas::Affine::from_xy(x, y);
    if bool::from(aff.is_some()) {
        Ok(pallas::Point::from(aff.unwrap()))
    } else {
        Err(KatError::InvalidPoint {
            context: context.to_string(),
        })
    }
}

/// Encode `Option<pallas::Point>` into `Option<PallasPointKat>` (`None` -> JSON `null`).
pub fn point_opt_to_kat(pt: Option<&pallas::Point>) -> Option<PallasPointKat> {
    pt.map(point_to_kat)
}

/// Decode `Option<PallasPointKat>` into `Option<pallas::Point>` (rejecting explicit `(0,0)` inside `Some`).
pub fn point_opt_from_kat(
    kat: Option<&PallasPointKat>,
    context: &str,
) -> Result<Option<pallas::Point>, KatError> {
    match kat {
        None => Ok(None),
        Some(p) => {
            let pt = point_from_kat(p, context)?;
            if bool::from(pt.is_identity()) {
                return Err(KatError::InvalidPoint {
                    context: format!("{context}: expected null for identity, got Some((0, 0))"),
                });
            }
            Ok(Some(pt))
        }
    }
}

// ---------------------------------------------------------------------------
// Praxis-Lean Canonical KAT Schema (`kats/praxis_lean_kats.json`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PraxisLeanKatBundle {
    pub kat_version: u32,
    pub upstream_repo: String,
    pub upstream_commit: String,
    pub lean_toolchain: String,
    pub bn254_q_dec: String,
    pub params: Vec<ParamsKat>,
    pub row_points: RowPointsKat,
    pub qap: QapKat,
    pub kummer: KummerKat,
    pub enc_dec: EncDecKat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamsKat {
    pub name: String,
    pub n_vars: usize,
    pub gates_max: usize,
    pub products_max: usize,
    pub u: usize,
    pub d_deg: usize,
    pub mq: usize,
    pub wr: usize,
    pub e1: usize,
    pub e1p: usize,
    pub n: usize,
    pub m: usize,
    pub c0: u64,
    pub beta_dec: String,
    pub beta_hex: String,
    pub ring_d: usize,
    pub reserved: usize,
    pub rows: usize,
    pub cols: usize,
    pub k1: usize,
    pub k2: usize,
    pub seed_bits: usize,
    pub message_bits: usize,
    pub label_bits: usize,
    pub name_bits: usize,
    pub g: u64,
    pub t_bound_dec: String,
    pub count_g1: usize,
    pub count_g2: usize,
    pub valid: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowPointsKat {
    pub params_name: String,
    pub col_pt: Vec<String>,
    pub rho: String,
    pub delta: Vec<String>,
    pub mu: String,
    pub u: usize,
    pub all_points: Vec<String>,
    pub admissible: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseTermKat {
    pub var_idx: usize,
    pub coeff: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateKat {
    pub left: Vec<Vec<SparseTermKat>>,
    pub right: Vec<Vec<SparseTermKat>>,
    pub linear: Vec<SparseTermKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationKat {
    pub n_vars: usize,
    pub gates: Vec<GateKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HonestQuotientKat {
    pub hk: Vec<String>,
    pub ho: Vec<String>,
    pub r: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QapKat {
    pub params_name: String,
    pub relation: RelationKat,
    pub witness: Vec<String>,
    pub bad_witness: Vec<String>,
    pub a_polys: Vec<Vec<String>>,
    pub b_polys: Vec<Vec<String>>,
    pub z0: Vec<String>,
    pub z: Vec<String>,
    pub l_rho: Vec<String>,
    pub honest_quotient: HonestQuotientKat,
    pub tau: String,
    pub a_tau: Vec<String>,
    pub b_tau: Vec<String>,
    pub z0_tau: String,
    pub z_tau: String,
    pub l_rho_tau: String,
    pub ax_tau: String,
    pub bx_tau: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormMatrixKat {
    pub const_col: Vec<Vec<String>>,
    pub mat: Vec<Vec<Vec<String>>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KummerKat {
    pub params_name: String,
    pub beta: String,
    pub a: Vec<String>,
    pub b: Vec<String>,
    pub sigma_s: usize,
    pub sigma_a: Vec<String>,
    pub kmul_ab: Vec<String>,
    pub rq_a: Vec<String>,
    pub rq_b: Vec<String>,
    pub rq_mul_ab: Vec<String>,
    pub form_matrix: FormMatrixKat,
    pub v_expanded: Vec<Vec<String>>,
    pub x: Vec<String>,
    pub z: Vec<String>,
    pub u_poly: Vec<String>,
    pub v_poly: Vec<String>,
    pub w_key: String,
    pub lam_s: String,
    pub lam_at_s: Vec<String>,
    pub tie_poly_scalars: [Vec<String>; 3],
    pub tie_quot_scalars: [Vec<String>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoinsKat {
    pub y: Vec<String>,
    pub search_w0: u64,
    pub search_w: Vec<u64>,
    pub tau: String,
    pub om12: String,
    pub om22: String,
    pub zeta: String,
    pub zeta_p: String,
    pub zeta4: String,
    pub pi: String,
    pub b_e: String,
    pub b_o: String,
    pub b_v: String,
    pub c1: String,
    pub c2: String,
    pub c3: String,
    pub u: String,
    pub alpha: String,
    pub eps: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorG2ExpKat {
    pub r1: Vec<Vec<String>>,
    pub r2: Vec<Vec<String>>,
    pub tot_r1: Vec<String>,
    pub tot_r2: Vec<String>,
    pub qb: Vec<Vec<String>>,
    pub rb: Vec<Vec<String>>,
    pub sc: Vec<String>,
    pub gb: [Vec<String>; 5],
    pub gm: [Vec<String>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CiphertextExpKat {
    pub l1: Vec<Vec<String>>,
    pub l2: Vec<Vec<String>>,
    pub tot_l1: Vec<String>,
    pub tot_l2: Vec<String>,
    pub qp: Vec<String>,
    pub rp: Vec<Option<String>>,
    pub gy: Vec<String>,
    pub g2_plain: SectorG2ExpKat,
    pub g2_alpha: SectorG2ExpKat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecTraceKat {
    pub cross_scalars: [Vec<String>; 5],
    pub lam0: String,
    pub lam1: String,
    pub psi0: String,
    pub psi1: String,
    pub c_x_dec: String,
    pub t_dec: String,
    pub recovered_kappa: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncDecKat {
    pub params_name: String,
    pub seed_hex: String,
    pub msg_hex: String,
    pub coins: CoinsKat,
    pub form_matrix: FormMatrixKat,
    pub kappa: String,
    pub ct_gt: String,
    pub cm_zero_kdf_hex: String,
    pub ciphertext_exp: CiphertextExpKat,
    pub dec_trace: DecTraceKat,
}

// ---------------------------------------------------------------------------
// Ironwood Canonical KAT Schema (`kats/ironwood_lean_kats.json`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IronwoodLeanKatBundle {
    pub kat_version: u32,
    pub upstream_repo: String,
    pub upstream_commit: String,
    pub lean_toolchain: String,
    pub fixed_bases: FixedBasesKat,
    pub poseidon_permute: Vec<PoseidonPermuteKat>,
    pub poseidon_hash_2: Vec<PoseidonHash2Kat>,
    pub incomplete_add: Vec<IncompleteAddKat>,
    pub sinsemilla_step: Vec<SinsemillaStepKat>,
    pub sinsemilla_hash: Vec<SinsemillaHashKat>,
    pub commit_ivk: Vec<CommitIvkKat>,
    pub note_commit: Vec<NoteCommitKat>,
    pub derive_nullifier: Vec<DeriveNullifierKat>,
    pub merkle_crh: Vec<MerkleCrhKat>,
    pub merkle_root: Vec<MerkleRootKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinsemillaGeneratorSampleKat {
    pub index: u16,
    pub point: PallasPointKat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixedBasesKat {
    pub nullifier_k: PallasPointKat,
    pub value_commit_v: PallasPointKat,
    pub value_commit_r: PallasPointKat,
    pub spend_auth_g: PallasPointKat,
    pub merkle_q: PallasPointKat,
    pub ivk_q: PallasPointKat,
    pub note_q: PallasPointKat,
    pub commit_ivk_r: PallasPointKat,
    pub note_commit_r: PallasPointKat,
    pub sinsemilla_s_samples: Vec<SinsemillaGeneratorSampleKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoseidonPermuteKat {
    pub name: String,
    pub input: [String; 3],
    pub output: [String; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoseidonHash2Kat {
    pub name: String,
    pub a: String,
    pub b: String,
    pub output: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncompleteAddKat {
    pub name: String,
    pub a: Option<PallasPointKat>,
    pub b: Option<PallasPointKat>,
    pub output: Option<PallasPointKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinsemillaStepKat {
    pub name: String,
    pub acc: Option<PallasPointKat>,
    pub m: u16,
    pub output: Option<PallasPointKat>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinsemillaHashKat {
    pub name: String,
    pub q: Option<PallasPointKat>,
    pub chunks: Vec<u16>,
    pub output_point: Option<PallasPointKat>,
    pub output_fp: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitIvkKat {
    pub name: String,
    pub ak_x: String,
    pub nk: String,
    pub rivk: String,
    pub chunks: Vec<u16>,
    pub output_point: Option<PallasPointKat>,
    pub output_ivk: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoteCommitKat {
    pub name: String,
    pub gd: Option<PallasPointKat>,
    pub pkd: Option<PallasPointKat>,
    pub value: u64,
    pub rho: String,
    pub psi: String,
    pub rcm: String,
    pub chunks: Option<Vec<u16>>,
    pub output_point: Option<PallasPointKat>,
    pub output_cmx: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeriveNullifierKat {
    pub name: String,
    pub nk: String,
    pub rho: String,
    pub psi: String,
    pub cm: Option<PallasPointKat>,
    pub output: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleCrhKat {
    pub name: String,
    pub level: u16,
    pub left: String,
    pub right: String,
    pub chunks: Vec<u16>,
    pub output: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleRootKat {
    pub name: String,
    pub leaf_cmx: String,
    pub pos_u32: u32,
    pub siblings: Vec<String>,
    pub position_bits: Vec<bool>,
    pub level_hashes: Vec<String>,
    pub output: Option<String>,
}

// ---------------------------------------------------------------------------
// Internal helpers for Praxis generation & verification
// ---------------------------------------------------------------------------

fn params_to_kat(name: &str, p: &Params) -> Result<ParamsKat, KatError> {
    let beta = p.beta_fr()?;
    let valid = p.validate_bn254().is_ok();
    Ok(ParamsKat {
        name: name.to_string(),
        n_vars: p.n_vars,
        gates_max: p.gates_max,
        products_max: p.products_max,
        u: p.u,
        d_deg: p.d_deg,
        mq: p.mq,
        wr: p.wr,
        e1: p.e1,
        e1p: p.e1p,
        n: p.n,
        m: p.m,
        c0: p.c0,
        beta_dec: p.beta_dec.clone(),
        beta_hex: fr_to_le_hex(&beta),
        ring_d: p.ring_d,
        reserved: p.reserved,
        rows: p.rows,
        cols: p.cols,
        k1: p.k1,
        k2: p.k2,
        seed_bits: p.seed_bits,
        message_bits: p.message_bits,
        label_bits: p.label_bits,
        name_bits: p.name_bits,
        g: p.g,
        t_bound_dec: p.t_bound.to_string(),
        count_g1: count_g1(p),
        count_g2: count_g2(p),
        valid,
    })
}

fn fr_slice_to_hex(xs: &[Fr]) -> Vec<String> {
    xs.iter().map(fr_to_le_hex).collect()
}

fn fr_slice_from_hex(xs: &[String], context: &str) -> Result<Vec<Fr>, KatError> {
    xs.iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("{context}[{i}]")))
        .collect()
}

fn poly_to_hex(coeffs: &[Fr]) -> Vec<String> {
    coeffs.iter().map(fr_to_le_hex).collect()
}

fn poly_from_hex(xs: &[String], context: &str) -> Result<Vec<Fr>, KatError> {
    let coeffs = fr_slice_from_hex(xs, context)?;
    if coeffs.last().is_some_and(Zero::is_zero) {
        return Err(KatError::QapMismatch {
            detail: format!("{context}: polynomial has non-canonical trailing zero coefficient"),
        });
    }
    Ok(coeffs)
}

fn horner_eval(coeffs: &[Fr], x: Fr) -> Fr {
    let mut acc = Fr::zero();
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn form_matrix_to_kat(fm: &FormMatrix) -> FormMatrixKat {
    FormMatrixKat {
        const_col: fm.const_col.iter().map(|r| fr_slice_to_hex(r)).collect(),
        mat: fm
            .mat
            .iter()
            .map(|row| row.iter().map(|r| fr_slice_to_hex(r)).collect())
            .collect(),
    }
}

fn form_matrix_from_kat(
    kat: &FormMatrixKat,
    params: &Params,
    context: &str,
) -> Result<FormMatrix, KatError> {
    if kat.const_col.len() != params.rows {
        return Err(KatError::KummerMismatch {
            detail: format!(
                "{context}.const_col length {} != params.rows {}",
                kat.const_col.len(),
                params.rows
            ),
        });
    }
    if kat.mat.len() != params.rows {
        return Err(KatError::KummerMismatch {
            detail: format!(
                "{context}.mat rows {} != params.rows {}",
                kat.mat.len(),
                params.rows
            ),
        });
    }
    let mut const_col: Vec<Rq> = Vec::with_capacity(params.rows);
    for (r, row) in kat.const_col.iter().enumerate() {
        if row.len() != params.ring_d {
            return Err(KatError::KummerMismatch {
                detail: format!(
                    "{context}.const_col[{r}] len {} != ring_d {}",
                    row.len(),
                    params.ring_d
                ),
            });
        }
        const_col.push(fr_slice_from_hex(
            row,
            &format!("{context}.const_col[{r}]"),
        )?);
    }
    let mut mat: Vec<Vec<Rq>> = Vec::with_capacity(params.rows);
    for (r, row) in kat.mat.iter().enumerate() {
        if row.len() != params.cols {
            return Err(KatError::KummerMismatch {
                detail: format!(
                    "{context}.mat[{r}] cols {} != params.cols {}",
                    row.len(),
                    params.cols
                ),
            });
        }
        let mut out_row = Vec::with_capacity(params.cols);
        for (c, cell) in row.iter().enumerate() {
            if cell.len() != params.ring_d {
                return Err(KatError::KummerMismatch {
                    detail: format!(
                        "{context}.mat[{r}][{c}] len {} != ring_d {}",
                        cell.len(),
                        params.ring_d
                    ),
                });
            }
            out_row.push(fr_slice_from_hex(
                cell,
                &format!("{context}.mat[{r}][{c}]"),
            )?);
        }
        mat.push(out_row);
    }
    Ok(FormMatrix { const_col, mat })
}

fn sector_g2_to_kat(sec: &SectorG2<Fr>) -> SectorG2ExpKat {
    SectorG2ExpKat {
        r1: sec.r1.iter().map(|r| fr_slice_to_hex(r)).collect(),
        r2: sec.r2.iter().map(|r| fr_slice_to_hex(r)).collect(),
        tot_r1: fr_slice_to_hex(&sec.tot_r1),
        tot_r2: fr_slice_to_hex(&sec.tot_r2),
        qb: sec.qb.iter().map(|r| fr_slice_to_hex(r)).collect(),
        rb: sec.rb.iter().map(|r| fr_slice_to_hex(r)).collect(),
        sc: fr_slice_to_hex(&sec.sc),
        gb: std::array::from_fn(|i| fr_slice_to_hex(&sec.gb[i])),
        gm: std::array::from_fn(|i| fr_slice_to_hex(&sec.gm[i])),
    }
}

fn ciphertext_exp_to_kat(ct: &Ciphertext<ExpGroups>) -> CiphertextExpKat {
    CiphertextExpKat {
        l1: ct.l1.iter().map(|r| fr_slice_to_hex(r)).collect(),
        l2: ct.l2.iter().map(|r| fr_slice_to_hex(r)).collect(),
        tot_l1: fr_slice_to_hex(&ct.tot_l1),
        tot_l2: fr_slice_to_hex(&ct.tot_l2),
        qp: fr_slice_to_hex(&ct.qp),
        rp: ct
            .rp
            .iter()
            .map(|opt| opt.as_ref().map(fr_to_le_hex))
            .collect(),
        gy: fr_slice_to_hex(&ct.gy),
        g2_plain: sector_g2_to_kat(&ct.g2_plain),
        g2_alpha: sector_g2_to_kat(&ct.g2_alpha),
    }
}

fn deterministic_toy_relation(params: &Params) -> (Relation<Fr>, Vec<Fr>, Vec<Fr>) {
    let mut rel = Relation::new(params.n_vars, params.gates_max);

    // Gate 0: x1 * x2 = x3
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];

    // Gate 1: (x1 + x3) * x2 = 2 * x4
    rel.gates[1].add_product(vec![(1, Fr::one()), (3, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[1].linear = vec![(4, Fr::from(2u64))];

    // Gate 2: x1 * x3 + x2 * x4 = 2 * x1  (multi-product gate: products = 2)
    rel.gates[2].add_product(vec![(1, Fr::one())], vec![(3, Fr::one())]);
    rel.gates[2].add_product(vec![(2, Fr::one())], vec![(4, Fr::one())]);
    rel.gates[2].linear = vec![(1, Fr::from(2u64))];

    // Gate 3: 0 = x0 * (x1 + x4 - 2 * x0)
    rel.gates[3].linear = vec![(0, -Fr::from(2u64)), (1, Fr::one()), (4, Fr::one())];

    let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, true]);
    let bad_witness = Relation::<Fr>::witness_from_bits(&[true, true, false, true]);
    (rel, witness, bad_witness)
}

fn deterministic_form_matrix(params: &Params) -> FormMatrix {
    let mut const_col = Vec::with_capacity(params.rows);
    let mut mat = Vec::with_capacity(params.rows);
    for r in 0..params.rows {
        let mut cc = Vec::with_capacity(params.ring_d);
        for d in 0..params.ring_d {
            cc.push(Fr::from((3 * r + d + 1) as u64));
        }
        const_col.push(cc);
        let mut row = Vec::with_capacity(params.cols);
        for c in 0..params.cols {
            let mut poly = Vec::with_capacity(params.ring_d);
            for d in 0..params.ring_d {
                poly.push(Fr::from((7 * r + 5 * c + d + 2) as u64));
            }
            row.push(poly);
        }
        mat.push(row);
    }
    FormMatrix { const_col, mat }
}

fn deterministic_coins(params: &Params) -> Coins {
    Coins {
        y: (0..=params.n_vars)
            .map(|i| Fr::from((10 + i) as u64))
            .collect(),
        search: SearchSample {
            w0: 3,
            w: vec![1, 4, 0, 2],
        },
        s: ScalarCoins {
            tau: Fr::from(1001u64),
            om12: Fr::from(3u64),
            om22: Fr::from(5u64),
            zeta: Fr::from(7u64),
            zeta_p: Fr::from(11u64),
            zeta4: Fr::from(13u64),
            pi: Fr::from(17u64),
            b_e: Fr::from(19u64),
            b_o: Fr::from(23u64),
            b_v: Fr::from(29u64),
            c1: Fr::from(31u64),
            c2: Fr::from(37u64),
            c3: Fr::from(41u64),
            u: Fr::from(43u64),
            alpha: Fr::from(47u64),
            eps: Fr::from(53u64),
        },
    }
}

fn eval_psi_exp(
    pp: &PublicParams,
    ct: &Ciphertext<ExpGroups>,
    sector: praxis_core::published::Sector,
    x: &[Fr],
    weights: &HonestWeights,
) -> Fr {
    let p = &pp.params;
    let sec = ct.sector(sector);
    let legs = leg_list(p);
    let mut acc = Fr::zero();
    for k1 in 0..p.k1 {
        let mut l1_x = Fr::zero();
        for (&pt, &xi) in ct.l1[k1].iter().zip(x.iter()) {
            l1_x += pt * xi;
        }
        let mut sc_sum = Fr::zero();
        for (l_idx, &leg) in legs.iter().enumerate() {
            let cell = Cell { k1, leg };
            sc_sum += cell.weight(p, weights) * sec.sc[l_idx];
        }
        acc += l1_x * sc_sum;
    }
    acc
}

fn relation_to_kat(rel: &Relation<Fr>) -> RelationKat {
    let map_form = |f: &[(usize, Fr)]| -> Vec<SparseTermKat> {
        f.iter()
            .map(|&(var_idx, c)| SparseTermKat {
                var_idx,
                coeff: fr_to_le_hex(&c),
            })
            .collect()
    };
    RelationKat {
        n_vars: rel.n_vars,
        gates: rel
            .gates
            .iter()
            .map(|g| GateKat {
                left: g.left.iter().map(|f| map_form(f)).collect(),
                right: g.right.iter().map(|f| map_form(f)).collect(),
                linear: map_form(&g.linear),
            })
            .collect(),
    }
}

fn relation_from_kat(kat: &RelationKat, context: &str) -> Result<Relation<Fr>, KatError> {
    let parse_form = |terms: &[SparseTermKat], fctx: &str| -> Result<Vec<(usize, Fr)>, KatError> {
        terms
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let c = fr_from_le_hex(&t.coeff, &format!("{fctx}[{idx}].coeff"))?;
                Ok((t.var_idx, c))
            })
            .collect()
    };
    let mut gates = Vec::with_capacity(kat.gates.len());
    for (t, g) in kat.gates.iter().enumerate() {
        let mut left = Vec::with_capacity(g.left.len());
        for (f, lf) in g.left.iter().enumerate() {
            left.push(parse_form(lf, &format!("{context}.gates[{t}].left[{f}]"))?);
        }
        let mut right = Vec::with_capacity(g.right.len());
        for (f, rf) in g.right.iter().enumerate() {
            right.push(parse_form(rf, &format!("{context}.gates[{t}].right[{f}]"))?);
        }
        let linear = parse_form(&g.linear, &format!("{context}.gates[{t}].linear"))?;
        gates.push(Gate {
            left,
            right,
            linear,
        });
    }
    Ok(Relation {
        n_vars: kat.n_vars,
        gates,
    })
}

// ---------------------------------------------------------------------------
// Deterministic Generators
// ---------------------------------------------------------------------------

/// Deterministically generate the canonical `praxis-lean` KAT bundle.
pub fn generate_praxis_lean_kat_bundle() -> Result<PraxisLeanKatBundle, KatError> {
    let main_p = Params::main_bn254();
    let toy_p = Params::toy_bn254();

    let params_vec = vec![
        params_to_kat("main_bn254", &main_p)?,
        params_to_kat("toy_bn254", &toy_p)?,
    ];

    let pts = RowPoints::construct_bn254(&toy_p)?;
    let row_points = RowPointsKat {
        params_name: "toy_bn254".to_string(),
        col_pt: fr_slice_to_hex(&pts.col_pt),
        rho: fr_to_le_hex(&pts.rho),
        delta: fr_slice_to_hex(&pts.delta),
        mu: fr_to_le_hex(&pts.mu),
        u: pts.u,
        all_points: fr_slice_to_hex(&pts.all_points()),
        admissible: pts.check_admissible(&toy_p).is_ok(),
    };

    let (rel, witness, bad_witness) = deterministic_toy_relation(&toy_p);
    let qap_data = QapData::from_relation(&toy_p, pts.clone(), &rel)?;
    let quot = qap_data.honest_quot(&toy_p, &rel, &witness)?;
    let tau_qap = Fr::from(997u64);
    let sparse_qap = SparseQap::new(&toy_p, pts)?;
    let tau_eval = sparse_qap.eval_at_tau(&toy_p, &rel, tau_qap)?;
    let ax_tau: Fr = tau_eval
        .a_tau
        .iter()
        .zip(witness.iter())
        .map(|(&a, &x)| a * x)
        .sum();
    let bx_tau: Fr = tau_eval
        .b_tau
        .iter()
        .zip(witness.iter())
        .map(|(&b, &x)| b * x)
        .sum();

    let qap = QapKat {
        params_name: "toy_bn254".to_string(),
        relation: relation_to_kat(&rel),
        witness: fr_slice_to_hex(&witness),
        bad_witness: fr_slice_to_hex(&bad_witness),
        a_polys: qap_data
            .a_polys
            .iter()
            .map(|p| poly_to_hex(&p.coeffs))
            .collect(),
        b_polys: qap_data
            .b_polys
            .iter()
            .map(|p| poly_to_hex(&p.coeffs))
            .collect(),
        z0: poly_to_hex(&qap_data.z0.coeffs),
        z: poly_to_hex(&qap_data.z.coeffs),
        l_rho: poly_to_hex(&qap_data.l_rho.coeffs),
        honest_quotient: HonestQuotientKat {
            hk: poly_to_hex(&quot.hk.coeffs),
            ho: poly_to_hex(&quot.ho.coeffs),
            r: poly_to_hex(&quot.r.coeffs),
        },
        tau: fr_to_le_hex(&tau_qap),
        a_tau: fr_slice_to_hex(&tau_eval.a_tau),
        b_tau: fr_slice_to_hex(&tau_eval.b_tau),
        z0_tau: fr_to_le_hex(&tau_eval.z0_tau),
        z_tau: fr_to_le_hex(&tau_eval.z_tau),
        l_rho_tau: fr_to_le_hex(&tau_eval.l_rho_tau),
        ax_tau: fr_to_le_hex(&ax_tau),
        bx_tau: fr_to_le_hex(&bx_tau),
    };

    let beta = toy_p.beta_fr()?;
    let k_a: Vec<Fr> = (0..toy_p.n).map(|i| Fr::from((i + 1) as u64)).collect();
    let k_b: Vec<Fr> = (0..toy_p.n).map(|i| Fr::from((2 * i + 3) as u64)).collect();
    let sigma_s = 3usize;
    let sigma_a = sigma(beta, sigma_s, &k_a);
    let kmul_ab = kmul(&toy_p, &k_a, &k_b);
    let rq_a = vec![Fr::from(5u64), Fr::from(9u64)];
    let rq_b = vec![Fr::from(11u64), Fr::from(13u64)];
    let rq_mul_ab = rq_mul(&rq_a, &rq_b, toy_p.ring_d);

    let form_matrix = deterministic_form_matrix(&toy_p);
    let v_expanded = expand_form_vecs(&toy_p, &form_matrix);
    let weights = HonestWeights::compute(&toy_p, beta, &v_expanded, &witness);
    let lam_s = Fr::from(17u64);
    let lam_at_s = lam(&v_expanded, lam_s);
    let (tie_poly_scalars, tie_quot_scalars) = honest_tie_scalars(&toy_p, beta, &weights);

    let kummer = KummerKat {
        params_name: "toy_bn254".to_string(),
        beta: fr_to_le_hex(&beta),
        a: fr_slice_to_hex(&k_a),
        b: fr_slice_to_hex(&k_b),
        sigma_s,
        sigma_a: fr_slice_to_hex(&sigma_a),
        kmul_ab: fr_slice_to_hex(&kmul_ab),
        rq_a: fr_slice_to_hex(&rq_a),
        rq_b: fr_slice_to_hex(&rq_b),
        rq_mul_ab: fr_slice_to_hex(&rq_mul_ab),
        form_matrix: form_matrix_to_kat(&form_matrix),
        v_expanded: v_expanded.iter().map(|r| fr_slice_to_hex(r)).collect(),
        x: fr_slice_to_hex(&witness),
        z: fr_slice_to_hex(&weights.z),
        u_poly: fr_slice_to_hex(&weights.u_poly),
        v_poly: fr_slice_to_hex(&weights.v_poly),
        w_key: fr_to_le_hex(&weights.w_key()),
        lam_s: fr_to_le_hex(&lam_s),
        lam_at_s: fr_slice_to_hex(&lam_at_s),
        tie_poly_scalars: std::array::from_fn(|i| fr_slice_to_hex(&tie_poly_scalars[i])),
        tie_quot_scalars: std::array::from_fn(|i| fr_slice_to_hex(&tie_quot_scalars[i])),
    };

    let seed: Seed = std::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(1));
    let msg: Msg = *b"praxis-lean-kat-test-message-32b";
    let coins = deterministic_coins(&toy_p);
    let pp = PublicParams::setup(toy_p.clone(), rel.clone(), qap_data)?;
    let oracle = KatFormOracle {
        matrix: form_matrix.clone(),
    };
    let ct = encrypt_with_coins::<ExpGroups, _, _>(&pp, &oracle, &ZeroKdf, &msg, seed, &coins)?;

    let l_rho_tau_enc = horner_eval(&pp.qap.l_rho.coeffs, coins.s.tau);
    let gamma_key = coins.s.pi * (Fr::one() + coins.s.eps) * coins.s.b_e;
    let kappa = gamma_key * l_rho_tau_enc;

    let cross_scalars = honest_cross_scalars(&toy_p, beta, &weights);
    let lam0 = eval_lambda_comb::<ExpGroups>(
        &pp,
        &ct,
        praxis_core::published::Sector::Plain,
        &witness,
        &weights,
        &quot,
        &tie_quot_scalars,
        &cross_scalars,
    );
    let lam1 = eval_lambda_comb::<ExpGroups>(
        &pp,
        &ct,
        praxis_core::published::Sector::Alpha,
        &witness,
        &weights,
        &quot,
        &tie_quot_scalars,
        &cross_scalars,
    );
    let psi0 = eval_psi_exp(
        &pp,
        &ct,
        praxis_core::published::Sector::Plain,
        &witness,
        &weights,
    );
    let psi1 = eval_psi_exp(
        &pp,
        &ct,
        praxis_core::published::Sector::Alpha,
        &witness,
        &weights,
    );
    let cx = c_x(&toy_p, &witness);
    let wk = weights.w_key();
    let h_prime = lam1 - wk * ct.gt - i128_to_fr(cx) * psi1;
    let t = find_t_bsgs::<ExpGroups>(&h_prime, &psi1, toy_p.t_bound as u64).ok_or_else(|| {
        KatError::EncDecMismatch {
            detail: "find_t_bsgs failed during KAT generation".into(),
        }
    })?;
    let recovered_kappa =
        (lam0 - i128_to_fr(cx + t) * psi0) * wk.inverse().expect("w_key must be non-zero");

    let enc_dec = EncDecKat {
        params_name: "toy_bn254".to_string(),
        seed_hex: bytes32_to_hex(&seed),
        msg_hex: bytes32_to_hex(&msg),
        coins: CoinsKat {
            y: fr_slice_to_hex(&coins.y),
            search_w0: coins.search.w0,
            search_w: coins.search.w.clone(),
            tau: fr_to_le_hex(&coins.s.tau),
            om12: fr_to_le_hex(&coins.s.om12),
            om22: fr_to_le_hex(&coins.s.om22),
            zeta: fr_to_le_hex(&coins.s.zeta),
            zeta_p: fr_to_le_hex(&coins.s.zeta_p),
            zeta4: fr_to_le_hex(&coins.s.zeta4),
            pi: fr_to_le_hex(&coins.s.pi),
            b_e: fr_to_le_hex(&coins.s.b_e),
            b_o: fr_to_le_hex(&coins.s.b_o),
            b_v: fr_to_le_hex(&coins.s.b_v),
            c1: fr_to_le_hex(&coins.s.c1),
            c2: fr_to_le_hex(&coins.s.c2),
            c3: fr_to_le_hex(&coins.s.c3),
            u: fr_to_le_hex(&coins.s.u),
            alpha: fr_to_le_hex(&coins.s.alpha),
            eps: fr_to_le_hex(&coins.s.eps),
        },
        form_matrix: form_matrix_to_kat(&form_matrix),
        kappa: fr_to_le_hex(&kappa),
        ct_gt: fr_to_le_hex(&ct.gt),
        cm_zero_kdf_hex: bytes32_to_hex(&ct.header.cm),
        ciphertext_exp: ciphertext_exp_to_kat(&ct),
        dec_trace: DecTraceKat {
            cross_scalars: std::array::from_fn(|i| fr_slice_to_hex(&cross_scalars[i])),
            lam0: fr_to_le_hex(&lam0),
            lam1: fr_to_le_hex(&lam1),
            psi0: fr_to_le_hex(&psi0),
            psi1: fr_to_le_hex(&psi1),
            c_x_dec: cx.to_string(),
            t_dec: t.to_string(),
            recovered_kappa: fr_to_le_hex(&recovered_kappa),
        },
    };

    Ok(PraxisLeanKatBundle {
        kat_version: KAT_VERSION,
        upstream_repo: PRAXIS_LEAN_REPO.to_string(),
        upstream_commit: PRAXIS_LEAN_COMMIT.to_string(),
        lean_toolchain: PRAXIS_LEAN_TOOLCHAIN.to_string(),
        bn254_q_dec: BN254_Q_DEC.to_string(),
        params: params_vec,
        row_points,
        qap,
        kummer,
        enc_dec,
    })
}

/// Deterministically generate the canonical `zcash/ironwood` KAT bundle.
pub fn generate_ironwood_lean_kat_bundle() -> Result<IronwoodLeanKatBundle, KatError> {
    let fixed_bases = FixedBasesKat {
        nullifier_k: point_to_kat(&nullifier_k()),
        value_commit_v: point_to_kat(&value_commit_v()),
        value_commit_r: point_to_kat(&value_commit_r()),
        spend_auth_g: point_to_kat(&spend_auth_g()),
        merkle_q: point_to_kat(&merkle_q()),
        ivk_q: point_to_kat(&ivk_q()),
        note_q: point_to_kat(&note_q()),
        commit_ivk_r: point_to_kat(&commit_ivk_r()),
        note_commit_r: point_to_kat(&note_commit_r()),
        sinsemilla_s_samples: [0u16, 1, 511, 1023]
            .into_iter()
            .map(|index| SinsemillaGeneratorSampleKat {
                index,
                point: point_to_kat(&sinsemilla_s(index)),
            })
            .collect(),
    };

    let p_in_0 = [pallas::Base::ZERO; 3];
    let p_in_1 = [
        pallas::Base::from(1u64),
        pallas::Base::from(2u64),
        pallas::Base::from(3u64),
    ];
    let p_in_2 = [
        fp_from_raw([
            0x1111_2222_3333_4444,
            0x5555_6666_7777_8888,
            0x9999_aaaa_bbbb_cccc,
            0x1234_5678_9abc_def0,
        ]),
        fp_from_raw([
            0xfedc_ba98_7654_3210,
            0x0123_4567_89ab_cdef,
            0x1357_9bdf_0246_8ace,
            0x2020_3030_4040_5050,
        ]),
        fp_from_raw([
            0xaaaa_bbbb_cccc_dddd,
            0x1111_1111_2222_2222,
            0x3333_3333_4444_4444,
            0x0505_0505_0606_0606,
        ]),
    ];
    let poseidon_permute_vecs = [
        ("zero_state", p_in_0),
        ("small_123", p_in_1),
        ("large_254bit", p_in_2),
    ]
    .into_iter()
    .map(|(name, input)| {
        let out = poseidon_permute(input);
        PoseidonPermuteKat {
            name: name.to_string(),
            input: std::array::from_fn(|i| fp_to_le_hex(&input[i])),
            output: std::array::from_fn(|i| fp_to_le_hex(&out[i])),
        }
    })
    .collect();

    let large_a = fp_from_raw([
        0x0123_4567_89ab_cdef,
        0xfedc_ba98_7654_3210,
        0x5555_aaaa_3333_cccc,
        0x2222_1111_0000_7777,
    ]);
    let large_b = fp_from_raw([
        0x9988_7766_5544_3322,
        0x1100_ffee_ddcc_bbaa,
        0xdead_beef_cafe_babe,
        0x1f2e_3d4c_5b6a_7988,
    ]);
    let poseidon_hash_2_vecs = [
        ("zeros", pallas::Base::ZERO, pallas::Base::ZERO),
        (
            "small_1_2",
            pallas::Base::from(1u64),
            pallas::Base::from(2u64),
        ),
        ("large_254bit", large_a, large_b),
    ]
    .into_iter()
    .map(|(name, a, b)| PoseidonHash2Kat {
        name: name.to_string(),
        a: fp_to_le_hex(&a),
        b: fp_to_le_hex(&b),
        output: fp_to_le_hex(&poseidon_hash_2(a, b)),
    })
    .collect();

    let s0 = sinsemilla_s(0);
    let s1 = sinsemilla_s(1);
    let s7 = sinsemilla_s(7);
    let s11 = sinsemilla_s(11);
    let inv2 = pallas::Scalar::from(2u64)
        .invert()
        .expect("2 invertible mod q");

    let incomplete_add_vecs = [
        ("valid_sum_s0_s1", Some(s0), Some(s1)),
        ("identity_lhs", None, Some(s0)),
        ("identity_rhs", Some(s0), None),
        ("doubling_same_x", Some(s0), Some(s0)),
        ("negation_same_x", Some(s0), Some(-s0)),
    ]
    .into_iter()
    .map(|(name, a, b)| {
        let out = match (a, b) {
            (Some(pa), Some(pb)) => incomplete_add(&pa, &pb),
            _ => None,
        };
        IncompleteAddKat {
            name: name.to_string(),
            a: point_opt_to_kat(a.as_ref()),
            b: point_opt_to_kat(b.as_ref()),
            output: point_opt_to_kat(out.as_ref()),
        }
    })
    .collect();

    let acc_second_add_collision = -(s7 * inv2);
    let sinsemilla_step_vecs = [
        ("valid_step_merkle_q_42", Some(merkle_q()), 42u16),
        ("acc_identity", None, 7u16),
        ("acc_equals_s_m", Some(s7), 7u16),
        ("acc_equals_neg_s_m", Some(-s7), 7u16),
        ("second_add_collision", Some(acc_second_add_collision), 7u16),
    ]
    .into_iter()
    .map(|(name, acc, m)| {
        let out = acc.and_then(|pt| sinsemilla_step(&pt, m));
        SinsemillaStepKat {
            name: name.to_string(),
            acc: point_opt_to_kat(acc.as_ref()),
            m,
            output: point_opt_to_kat(out.as_ref()),
        }
    })
    .collect();

    // Two-chunk collision vectors where chunk 0 succeeds and chunk 1 hits ⊥
    let q_two_chunk_1st_add = (s11 - s7) * inv2;
    let q_two_chunk_2nd_add = (-(s11 * inv2) - s7) * inv2;
    let sinsemilla_hash_vecs = [
        (
            "valid_multi_chunk",
            Some(merkle_q()),
            vec![0u16, 1, 42, 511, 1023],
        ),
        ("q_identity", None, vec![7u16]),
        ("q_equals_s_m", Some(s7), vec![7u16]),
        ("q_equals_neg_s_m", Some(-s7), vec![7u16]),
        (
            "two_chunk_collision_at_chunk_1",
            Some(q_two_chunk_1st_add),
            vec![7u16, 11],
        ),
        (
            "two_chunk_second_add_collision_at_chunk_1",
            Some(q_two_chunk_2nd_add),
            vec![7u16, 11],
        ),
    ]
    .into_iter()
    .map(|(name, q, chunks)| {
        let out_pt = q.and_then(|pt| sinsemilla_hash_to_point(&pt, &chunks));
        let out_fp = out_pt.as_ref().map(extract_p);
        SinsemillaHashKat {
            name: name.to_string(),
            q: point_opt_to_kat(q.as_ref()),
            chunks,
            output_point: point_opt_to_kat(out_pt.as_ref()),
            output_fp: out_fp.map(|fp| fp_to_le_hex(&fp)),
        }
    })
    .collect();

    let commit_ivk_vecs = [
        (
            "small_values",
            pallas::Base::from(12345u64),
            pallas::Base::from(67890u64),
            pallas::Scalar::from(999u64),
        ),
        (
            "large_254bit",
            large_a,
            large_b,
            pallas::Scalar::from_raw([
                0x1234_5678_9abc_def0,
                0x0fed_cba9_8765_4321,
                0x1111_2222_3333_4444,
                0x1010_2020_3030_4040,
            ]),
        ),
        (
            "boundary_max_fp_zero_rivk",
            -pallas::Base::ONE,
            -pallas::Base::ONE,
            pallas::Scalar::ZERO,
        ),
    ]
    .into_iter()
    .map(|(name, ak_x, nk, rivk)| {
        let chunks = commit_ivk_chunks(ak_x, nk);
        let out_pt =
            sinsemilla_hash_to_point(&ivk_q(), &chunks).map(|bp| bp + commit_ivk_r() * rivk);
        let out_ivk = out_pt.as_ref().map(extract_p);
        CommitIvkKat {
            name: name.to_string(),
            ak_x: fp_to_le_hex(&ak_x),
            nk: fp_to_le_hex(&nk),
            rivk: fq_to_le_hex(&rivk),
            chunks,
            output_point: point_opt_to_kat(out_pt.as_ref()),
            output_ivk: out_ivk.map(|fp| fp_to_le_hex(&fp)),
        }
    })
    .collect();

    // Ensure both y % 2 == 0 and y % 2 == 1 are explicitly covered for NoteCommit
    let (_, s0_y) = affine_coords(&s0).expect("S(0) non-identity");
    let (pt_even_y, pt_odd_y) = if fp_lsb(s0_y) { (-s0, s0) } else { (s0, -s0) };
    let (_, s1_y) = affine_coords(&s1).expect("S(1) non-identity");
    let (pt2_even_y, pt2_odd_y) = if fp_lsb(s1_y) { (-s1, s1) } else { (s1, -s1) };

    let note_commit_vecs = [
        (
            "gd_even_y_pkd_odd_y",
            Some(pt_even_y),
            Some(pt2_odd_y),
            50_000_000u64,
            pallas::Base::from(111u64),
            pallas::Base::from(222u64),
            pallas::Scalar::from(333u64),
        ),
        (
            "gd_odd_y_pkd_even_y_large",
            Some(pt_odd_y),
            Some(pt2_even_y),
            2_100_000_000_000_000u64,
            large_a,
            large_b,
            pallas::Scalar::from(777_888_999u64),
        ),
        (
            "gd_identity_bot",
            None,
            Some(pt2_even_y),
            100u64,
            pallas::Base::from(1u64),
            pallas::Base::from(2u64),
            pallas::Scalar::from(3u64),
        ),
        (
            "pkd_identity_bot",
            Some(pt_even_y),
            None,
            100u64,
            pallas::Base::from(1u64),
            pallas::Base::from(2u64),
            pallas::Scalar::from(3u64),
        ),
    ]
    .into_iter()
    .map(|(name, gd, pkd, value, rho, psi, rcm)| {
        let (chunks, output_point, output_cmx) = match (gd, pkd) {
            (Some(g), Some(p)) => {
                let c = note_commit_chunks(&g, &p, value, rho, psi);
                let pt = note_commit(&g, &p, value, rho, psi, rcm);
                let cmx = pt.as_ref().map(extract_p);
                (c, pt, cmx)
            }
            _ => (None, None, None),
        };
        NoteCommitKat {
            name: name.to_string(),
            gd: point_opt_to_kat(gd.as_ref()),
            pkd: point_opt_to_kat(pkd.as_ref()),
            value,
            rho: fp_to_le_hex(&rho),
            psi: fp_to_le_hex(&psi),
            rcm: fq_to_le_hex(&rcm),
            chunks,
            output_point: point_opt_to_kat(output_point.as_ref()),
            output_cmx: output_cmx.map(|fp| fp_to_le_hex(&fp)),
        }
    })
    .collect();

    // DeriveNullifier including wrap and exact identity-hit
    let id_nk = pallas::Base::from(77u64);
    let id_rho = pallas::Base::from(88u64);
    let id_psi = pallas::Base::from(99u64);
    let id_scalar = base_to_scalar_mod_q(poseidon_hash_2(id_nk, id_rho) + id_psi);
    let id_cm = -(nullifier_k() * id_scalar);
    let wrap_psi = -pallas::Base::from(5u64);
    let derive_nullifier_vecs = [
        (
            "normal_derivation",
            pallas::Base::from(11u64),
            pallas::Base::from(22u64),
            pallas::Base::from(33u64),
            Some(s0),
        ),
        ("fp_sum_wrap_mod_p", large_a, large_b, wrap_psi, Some(s1)),
        (
            "identity_hit_returns_zero",
            id_nk,
            id_rho,
            id_psi,
            Some(id_cm),
        ),
    ]
    .into_iter()
    .map(|(name, nk, rho, psi, cm)| {
        let cm_pt = cm.unwrap_or_else(pallas::Point::identity);
        let out = derive_nullifier(nk, rho, psi, cm_pt);
        DeriveNullifierKat {
            name: name.to_string(),
            nk: fp_to_le_hex(&nk),
            rho: fp_to_le_hex(&rho),
            psi: fp_to_le_hex(&psi),
            cm: point_opt_to_kat(cm.as_ref()),
            output: fp_to_le_hex(&out),
        }
    })
    .collect();

    let merkle_crh_vecs = [
        (
            "level_0",
            0u16,
            pallas::Base::from(100u64),
            pallas::Base::from(200u64),
        ),
        ("level_15", 15u16, large_a, large_b),
        (
            "level_31",
            31u16,
            pallas::Base::from(42u64),
            -pallas::Base::ONE,
        ),
    ]
    .into_iter()
    .map(|(name, level, left, right)| {
        let chunks = merkle_chunks(level, left, right);
        let out = merkle_crh(level, left, right);
        MerkleCrhKat {
            name: name.to_string(),
            level,
            left: fp_to_le_hex(&left),
            right: fp_to_le_hex(&right),
            chunks,
            output: out.map(|fp| fp_to_le_hex(&fp)),
        }
    })
    .collect();

    let siblings: [pallas::Base; MERKLE_DEPTH] = std::array::from_fn(|lvl| {
        poseidon_hash_2(
            pallas::Base::from(1000u64 + lvl as u64),
            pallas::Base::from(2000u64 + lvl as u64),
        )
    });
    let leaf_cmx = pallas::Base::from(987654321u64);
    let merkle_root_vecs = [
        ("pos_zero", 0u32),
        ("pos_alternating_a5a55a5a", 0xa5a5_5a5au32),
    ]
    .into_iter()
    .map(|(name, pos_u32)| {
        let position_bits: [bool; MERKLE_DEPTH] =
            std::array::from_fn(|lvl| ((pos_u32 >> lvl) & 1) == 1);
        let mut cur = leaf_cmx;
        let mut level_hashes = Vec::with_capacity(MERKLE_DEPTH);
        for level in 0..MERKLE_DEPTH {
            let (left, right) = if position_bits[level] {
                (siblings[level], cur)
            } else {
                (cur, siblings[level])
            };
            cur = merkle_crh(level as u16, left, right).expect("merkle_crh must succeed");
            level_hashes.push(fp_to_le_hex(&cur));
        }
        let root = compute_merkle_root(leaf_cmx, &siblings, &position_bits);
        MerkleRootKat {
            name: name.to_string(),
            leaf_cmx: fp_to_le_hex(&leaf_cmx),
            pos_u32,
            siblings: siblings.iter().map(fp_to_le_hex).collect(),
            position_bits: position_bits.to_vec(),
            level_hashes,
            output: root.map(|fp| fp_to_le_hex(&fp)),
        }
    })
    .collect();

    Ok(IronwoodLeanKatBundle {
        kat_version: KAT_VERSION,
        upstream_repo: IRONWOOD_REPO.to_string(),
        upstream_commit: IRONWOOD_COMMIT.to_string(),
        lean_toolchain: IRONWOOD_TOOLCHAIN.to_string(),
        fixed_bases,
        poseidon_permute: poseidon_permute_vecs,
        poseidon_hash_2: poseidon_hash_2_vecs,
        incomplete_add: incomplete_add_vecs,
        sinsemilla_step: sinsemilla_step_vecs,
        sinsemilla_hash: sinsemilla_hash_vecs,
        commit_ivk: commit_ivk_vecs,
        note_commit: note_commit_vecs,
        derive_nullifier: derive_nullifier_vecs,
        merkle_crh: merkle_crh_vecs,
        merkle_root: merkle_root_vecs,
    })
}

// ---------------------------------------------------------------------------
// Differential Verifiers
// ---------------------------------------------------------------------------

fn check_metadata(
    kat_version: u32,
    upstream_repo: &str,
    upstream_commit: &str,
    lean_toolchain: &str,
    exp_repo: &str,
    exp_commit: &str,
    exp_toolchain: &str,
) -> Result<(), KatError> {
    if kat_version != KAT_VERSION {
        return Err(KatError::SchemaVersionMismatch {
            expected: KAT_VERSION,
            actual: kat_version,
        });
    }
    if upstream_repo != exp_repo {
        return Err(KatError::MetadataMismatch {
            field: "upstream_repo",
            expected: exp_repo.to_string(),
            actual: upstream_repo.to_string(),
        });
    }
    if upstream_commit != exp_commit {
        return Err(KatError::MetadataMismatch {
            field: "upstream_commit",
            expected: exp_commit.to_string(),
            actual: upstream_commit.to_string(),
        });
    }
    if lean_toolchain != exp_toolchain {
        return Err(KatError::MetadataMismatch {
            field: "lean_toolchain",
            expected: exp_toolchain.to_string(),
            actual: lean_toolchain.to_string(),
        });
    }
    Ok(())
}

fn params_from_kat(pk: &ParamsKat) -> Result<Params, KatError> {
    let t_bound = pk
        .t_bound_dec
        .parse::<u128>()
        .map_err(|e| KatError::DecDecode {
            context: format!("params[{}].t_bound_dec", pk.name),
            message: e.to_string(),
        })?;
    Ok(Params {
        n_vars: pk.n_vars,
        gates_max: pk.gates_max,
        products_max: pk.products_max,
        u: pk.u,
        d_deg: pk.d_deg,
        mq: pk.mq,
        wr: pk.wr,
        e1: pk.e1,
        e1p: pk.e1p,
        n: pk.n,
        m: pk.m,
        c0: pk.c0,
        beta_dec: pk.beta_dec.clone(),
        ring_d: pk.ring_d,
        reserved: pk.reserved,
        rows: pk.rows,
        cols: pk.cols,
        k1: pk.k1,
        k2: pk.k2,
        seed_bits: pk.seed_bits,
        message_bits: pk.message_bits,
        label_bits: pk.label_bits,
        name_bits: pk.name_bits,
        g: pk.g,
        t_bound,
    })
}

fn verify_sector_g2(got: &SectorG2<Fr>, kat: &SectorG2ExpKat, label: &str) -> Result<(), KatError> {
    let check_vec = |exp: &[Fr], raw: &[String], field: &str| -> Result<(), KatError> {
        let dec = fr_slice_from_hex(raw, &format!("{label}.{field}"))?;
        if dec != exp {
            return Err(KatError::EncDecMismatch {
                detail: format!("{label}.{field} mismatch"),
            });
        }
        Ok(())
    };
    let check_mat = |exp: &[Vec<Fr>], raw: &[Vec<String>], field: &str| -> Result<(), KatError> {
        if exp.len() != raw.len() {
            return Err(KatError::EncDecMismatch {
                detail: format!("{label}.{field} outer len {} != {}", raw.len(), exp.len()),
            });
        }
        for (i, (e_row, r_row)) in exp.iter().zip(raw.iter()).enumerate() {
            check_vec(e_row, r_row, &format!("{field}[{i}]"))?;
        }
        Ok(())
    };

    check_mat(&got.r1, &kat.r1, "r1")?;
    check_mat(&got.r2, &kat.r2, "r2")?;
    check_vec(&got.tot_r1, &kat.tot_r1, "tot_r1")?;
    check_vec(&got.tot_r2, &kat.tot_r2, "tot_r2")?;
    check_mat(&got.qb, &kat.qb, "qb")?;
    check_mat(&got.rb, &kat.rb, "rb")?;
    check_vec(&got.sc, &kat.sc, "sc")?;
    for i in 0..5 {
        check_vec(&got.gb[i], &kat.gb[i], &format!("gb[{i}]"))?;
    }
    for i in 0..3 {
        check_vec(&got.gm[i], &kat.gm[i], &format!("gm[{i}]"))?;
    }
    Ok(())
}

/// Verify all `praxis-lean` KAT sections against `praxis-core`.
pub fn verify_praxis_lean_kat_bundle(bundle: &PraxisLeanKatBundle) -> Result<(), KatError> {
    check_metadata(
        bundle.kat_version,
        &bundle.upstream_repo,
        &bundle.upstream_commit,
        &bundle.lean_toolchain,
        PRAXIS_LEAN_REPO,
        PRAXIS_LEAN_COMMIT,
        PRAXIS_LEAN_TOOLCHAIN,
    )?;
    if bundle.bn254_q_dec != BN254_Q_DEC {
        return Err(KatError::MetadataMismatch {
            field: "bn254_q_dec",
            expected: BN254_Q_DEC.to_string(),
            actual: bundle.bn254_q_dec.clone(),
        });
    }

    // 1. Params (`main_bn254` and `toy_bn254`, excluding `for_bn254_in_bn254`)
    if bundle.params.len() != 2 {
        return Err(KatError::ParamsMismatch {
            name: "bundle.params".into(),
            detail: format!(
                "expected 2 profiles (main_bn254, toy_bn254), got {}",
                bundle.params.len()
            ),
        });
    }
    let expected_profiles = [
        ("main_bn254", Params::main_bn254()),
        ("toy_bn254", Params::toy_bn254()),
    ];
    for (pk, (exp_name, exp_params)) in bundle.params.iter().zip(expected_profiles.iter()) {
        if pk.name != *exp_name {
            return Err(KatError::ParamsMismatch {
                name: pk.name.clone(),
                detail: format!("expected profile '{exp_name}'"),
            });
        }
        let parsed = params_from_kat(pk)?;
        if parsed != *exp_params {
            return Err(KatError::ParamsMismatch {
                name: pk.name.clone(),
                detail: "Params fields do not match canonical profile".into(),
            });
        }
        let beta_from_dec = parsed.beta_fr()?;
        let beta_from_hex = fr_from_le_hex(&pk.beta_hex, &format!("params[{}].beta_hex", pk.name))?;
        if beta_from_dec != beta_from_hex {
            return Err(KatError::ParamsMismatch {
                name: pk.name.clone(),
                detail: "beta_hex != beta_dec".into(),
            });
        }
        if parsed.validate_bn254().is_err() || !pk.valid {
            return Err(KatError::ParamsMismatch {
                name: pk.name.clone(),
                detail: "Params validation failed or valid != true".into(),
            });
        }
        if pk.count_g1 != count_g1(&parsed) || pk.count_g2 != count_g2(&parsed) {
            return Err(KatError::ParamsMismatch {
                name: pk.name.clone(),
                detail: "count_g1 / count_g2 mismatch".into(),
            });
        }
    }

    let toy_p = Params::toy_bn254();

    // 2. RowPoints (`toy_bn254`)
    if bundle.row_points.params_name != "toy_bn254" {
        return Err(KatError::RowPointsMismatch {
            detail: format!("expected toy_bn254, got {}", bundle.row_points.params_name),
        });
    }
    let rp_col_pt = fr_slice_from_hex(&bundle.row_points.col_pt, "row_points.col_pt")?;
    let rp_rho = fr_from_le_hex(&bundle.row_points.rho, "row_points.rho")?;
    let rp_delta = fr_slice_from_hex(&bundle.row_points.delta, "row_points.delta")?;
    let rp_mu = fr_from_le_hex(&bundle.row_points.mu, "row_points.mu")?;
    let rp_all = fr_slice_from_hex(&bundle.row_points.all_points, "row_points.all_points")?;
    let pts = RowPoints {
        col_pt: rp_col_pt,
        rho: rp_rho,
        delta: rp_delta,
        mu: rp_mu,
        u: bundle.row_points.u,
    };
    if !bundle.row_points.admissible || pts.check_admissible(&toy_p).is_err() {
        return Err(KatError::RowPointsMismatch {
            detail: "RowPoints admissibility failed".into(),
        });
    }
    if pts.all_points() != rp_all {
        return Err(KatError::RowPointsMismatch {
            detail: "all_points order/values mismatch".into(),
        });
    }
    let canonical_pts = RowPoints::construct_bn254(&toy_p)?;
    if pts.col_pt != canonical_pts.col_pt
        || pts.rho != canonical_pts.rho
        || pts.delta != canonical_pts.delta
        || pts.mu != canonical_pts.mu
        || pts.u != canonical_pts.u
    {
        return Err(KatError::RowPointsMismatch {
            detail: "RowPoints differs from RowPoints::construct_bn254(&toy)".into(),
        });
    }

    // 3. QAP (`toy_bn254`)
    if bundle.qap.params_name != "toy_bn254" {
        return Err(KatError::QapMismatch {
            detail: format!("expected toy_bn254, got {}", bundle.qap.params_name),
        });
    }
    let rel = relation_from_kat(&bundle.qap.relation, "qap.relation")?;
    rel.check_in_shape(&toy_p)?;
    let witness = fr_slice_from_hex(&bundle.qap.witness, "qap.witness")?;
    let bad_witness = fr_slice_from_hex(&bundle.qap.bad_witness, "qap.bad_witness")?;
    if !rel.is_witness(&witness) {
        return Err(KatError::QapMismatch {
            detail: "qap.witness does not satisfy relation".into(),
        });
    }
    if rel.is_witness(&bad_witness) {
        return Err(KatError::QapMismatch {
            detail: "qap.bad_witness unexpectedly satisfies relation".into(),
        });
    }
    let qap_data = QapData::from_relation(&toy_p, pts.clone(), &rel)?;
    if bundle.qap.a_polys.len() != qap_data.a_polys.len()
        || bundle.qap.b_polys.len() != qap_data.b_polys.len()
    {
        return Err(KatError::QapMismatch {
            detail: "a_polys / b_polys count mismatch".into(),
        });
    }
    for (i, (raw, exp)) in bundle
        .qap
        .a_polys
        .iter()
        .zip(qap_data.a_polys.iter())
        .enumerate()
    {
        if poly_from_hex(raw, &format!("qap.a_polys[{i}]"))? != exp.coeffs {
            return Err(KatError::QapMismatch {
                detail: format!("a_polys[{i}] mismatch"),
            });
        }
    }
    for (i, (raw, exp)) in bundle
        .qap
        .b_polys
        .iter()
        .zip(qap_data.b_polys.iter())
        .enumerate()
    {
        if poly_from_hex(raw, &format!("qap.b_polys[{i}]"))? != exp.coeffs {
            return Err(KatError::QapMismatch {
                detail: format!("b_polys[{i}] mismatch"),
            });
        }
    }
    if poly_from_hex(&bundle.qap.z0, "qap.z0")? != qap_data.z0.coeffs {
        return Err(KatError::QapMismatch {
            detail: "z0 mismatch".into(),
        });
    }
    if poly_from_hex(&bundle.qap.z, "qap.z")? != qap_data.z.coeffs {
        return Err(KatError::QapMismatch {
            detail: "z mismatch".into(),
        });
    }
    if poly_from_hex(&bundle.qap.l_rho, "qap.l_rho")? != qap_data.l_rho.coeffs {
        return Err(KatError::QapMismatch {
            detail: "l_rho mismatch".into(),
        });
    }
    let quot = qap_data.honest_quot(&toy_p, &rel, &witness)?;
    if poly_from_hex(&bundle.qap.honest_quotient.hk, "qap.honest_quotient.hk")? != quot.hk.coeffs
        || poly_from_hex(&bundle.qap.honest_quotient.ho, "qap.honest_quotient.ho")?
            != quot.ho.coeffs
        || poly_from_hex(&bundle.qap.honest_quotient.r, "qap.honest_quotient.r")? != quot.r.coeffs
    {
        return Err(KatError::QapMismatch {
            detail: "honest_quotient (hk, ho, r) mismatch".into(),
        });
    }
    let tau_qap = fr_from_le_hex(&bundle.qap.tau, "qap.tau")?;
    let sparse_qap = SparseQap::new(&toy_p, pts)?;
    let tau_eval = sparse_qap.eval_at_tau(&toy_p, &rel, tau_qap)?;
    if fr_slice_from_hex(&bundle.qap.a_tau, "qap.a_tau")? != tau_eval.a_tau
        || fr_slice_from_hex(&bundle.qap.b_tau, "qap.b_tau")? != tau_eval.b_tau
        || fr_from_le_hex(&bundle.qap.z0_tau, "qap.z0_tau")? != tau_eval.z0_tau
        || fr_from_le_hex(&bundle.qap.z_tau, "qap.z_tau")? != tau_eval.z_tau
        || fr_from_le_hex(&bundle.qap.l_rho_tau, "qap.l_rho_tau")? != tau_eval.l_rho_tau
    {
        return Err(KatError::QapMismatch {
            detail: "tau evaluation mismatch against SparseQap::eval_at_tau".into(),
        });
    }
    let exp_ax_tau = horner_eval(&qap_data.ax(&witness).coeffs, tau_qap);
    let exp_bx_tau = horner_eval(&qap_data.bx(&witness).coeffs, tau_qap);
    if fr_from_le_hex(&bundle.qap.ax_tau, "qap.ax_tau")? != exp_ax_tau
        || fr_from_le_hex(&bundle.qap.bx_tau, "qap.bx_tau")? != exp_bx_tau
    {
        return Err(KatError::QapMismatch {
            detail: "ax_tau / bx_tau mismatch".into(),
        });
    }

    // 4. Kummer
    if bundle.kummer.params_name != "toy_bn254" {
        return Err(KatError::KummerMismatch {
            detail: format!("expected toy_bn254, got {}", bundle.kummer.params_name),
        });
    }
    let beta = toy_p.beta_fr()?;
    if fr_from_le_hex(&bundle.kummer.beta, "kummer.beta")? != beta {
        return Err(KatError::KummerMismatch {
            detail: "kummer.beta mismatch".into(),
        });
    }
    let k_a = fr_slice_from_hex(&bundle.kummer.a, "kummer.a")?;
    let k_b = fr_slice_from_hex(&bundle.kummer.b, "kummer.b")?;
    if k_a.len() != toy_p.n || k_b.len() != toy_p.n {
        return Err(KatError::KummerMismatch {
            detail: "kummer.a / kummer.b length != n".into(),
        });
    }
    if fr_slice_from_hex(&bundle.kummer.sigma_a, "kummer.sigma_a")?
        != sigma(beta, bundle.kummer.sigma_s, &k_a)
    {
        return Err(KatError::KummerMismatch {
            detail: "sigma_a mismatch".into(),
        });
    }
    if fr_slice_from_hex(&bundle.kummer.kmul_ab, "kummer.kmul_ab")? != kmul(&toy_p, &k_a, &k_b) {
        return Err(KatError::KummerMismatch {
            detail: "kmul_ab mismatch".into(),
        });
    }
    let rq_a = fr_slice_from_hex(&bundle.kummer.rq_a, "kummer.rq_a")?;
    let rq_b = fr_slice_from_hex(&bundle.kummer.rq_b, "kummer.rq_b")?;
    if rq_a.len() != toy_p.ring_d || rq_b.len() != toy_p.ring_d {
        return Err(KatError::KummerMismatch {
            detail: "rq_a / rq_b length != ring_d".into(),
        });
    }
    if fr_slice_from_hex(&bundle.kummer.rq_mul_ab, "kummer.rq_mul_ab")?
        != rq_mul(&rq_a, &rq_b, toy_p.ring_d)
    {
        return Err(KatError::KummerMismatch {
            detail: "rq_mul_ab mismatch".into(),
        });
    }
    let k_fm = form_matrix_from_kat(&bundle.kummer.form_matrix, &toy_p, "kummer.form_matrix")?;
    let exp_v = expand_form_vecs(&toy_p, &k_fm);
    if bundle.kummer.v_expanded.len() != exp_v.len() {
        return Err(KatError::KummerMismatch {
            detail: "v_expanded row count mismatch".into(),
        });
    }
    for (i, (raw_row, exp_row)) in bundle
        .kummer
        .v_expanded
        .iter()
        .zip(exp_v.iter())
        .enumerate()
    {
        if fr_slice_from_hex(raw_row, &format!("kummer.v_expanded[{i}]"))? != *exp_row {
            return Err(KatError::KummerMismatch {
                detail: format!("v_expanded[{i}] mismatch"),
            });
        }
    }
    let k_x = fr_slice_from_hex(&bundle.kummer.x, "kummer.x")?;
    if k_x.len() != toy_p.n_vars + 1 {
        return Err(KatError::KummerMismatch {
            detail: "kummer.x length != n_vars + 1".into(),
        });
    }
    let exp_z = z_of(&exp_v, &k_x);
    if fr_slice_from_hex(&bundle.kummer.z, "kummer.z")? != exp_z {
        return Err(KatError::KummerMismatch {
            detail: "kummer.z mismatch".into(),
        });
    }
    let weights = HonestWeights::compute(&toy_p, beta, &exp_v, &k_x);
    if fr_slice_from_hex(&bundle.kummer.u_poly, "kummer.u_poly")? != weights.u_poly
        || fr_slice_from_hex(&bundle.kummer.v_poly, "kummer.v_poly")? != weights.v_poly
        || fr_from_le_hex(&bundle.kummer.w_key, "kummer.w_key")? != weights.w_key()
    {
        return Err(KatError::KummerMismatch {
            detail: "u_poly / v_poly / w_key mismatch".into(),
        });
    }
    let lam_s = fr_from_le_hex(&bundle.kummer.lam_s, "kummer.lam_s")?;
    if fr_slice_from_hex(&bundle.kummer.lam_at_s, "kummer.lam_at_s")? != lam(&exp_v, lam_s) {
        return Err(KatError::KummerMismatch {
            detail: "lam_at_s mismatch".into(),
        });
    }
    let (exp_tie_poly, exp_tie_quot) = honest_tie_scalars(&toy_p, beta, &weights);
    for i in 0..3 {
        if fr_slice_from_hex(
            &bundle.kummer.tie_poly_scalars[i],
            &format!("kummer.tie_poly_scalars[{i}]"),
        )? != exp_tie_poly[i]
            || fr_slice_from_hex(
                &bundle.kummer.tie_quot_scalars[i],
                &format!("kummer.tie_quot_scalars[{i}]"),
            )? != exp_tie_quot[i]
        {
            return Err(KatError::KummerMismatch {
                detail: format!("tie_poly_scalars / tie_quot_scalars[{i}] mismatch"),
            });
        }
    }

    // 5. Enc / Dec (`ExpGroups` + `KatFormOracle` + `ZeroKdf` + `Blake3Kdf` roundtrip)
    if bundle.enc_dec.params_name != "toy_bn254" {
        return Err(KatError::EncDecMismatch {
            detail: format!("expected toy_bn254, got {}", bundle.enc_dec.params_name),
        });
    }
    let seed = hex_to_bytes32(&bundle.enc_dec.seed_hex, "enc_dec.seed_hex")?;
    let msg = hex_to_bytes32(&bundle.enc_dec.msg_hex, "enc_dec.msg_hex")?;
    let ck = &bundle.enc_dec.coins;
    let coins = Coins {
        y: fr_slice_from_hex(&ck.y, "enc_dec.coins.y")?,
        search: SearchSample {
            w0: ck.search_w0,
            w: ck.search_w.clone(),
        },
        s: ScalarCoins {
            tau: fr_from_le_hex(&ck.tau, "enc_dec.coins.tau")?,
            om12: fr_from_le_hex(&ck.om12, "enc_dec.coins.om12")?,
            om22: fr_from_le_hex(&ck.om22, "enc_dec.coins.om22")?,
            zeta: fr_from_le_hex(&ck.zeta, "enc_dec.coins.zeta")?,
            zeta_p: fr_from_le_hex(&ck.zeta_p, "enc_dec.coins.zeta_p")?,
            zeta4: fr_from_le_hex(&ck.zeta4, "enc_dec.coins.zeta4")?,
            pi: fr_from_le_hex(&ck.pi, "enc_dec.coins.pi")?,
            b_e: fr_from_le_hex(&ck.b_e, "enc_dec.coins.b_e")?,
            b_o: fr_from_le_hex(&ck.b_o, "enc_dec.coins.b_o")?,
            b_v: fr_from_le_hex(&ck.b_v, "enc_dec.coins.b_v")?,
            c1: fr_from_le_hex(&ck.c1, "enc_dec.coins.c1")?,
            c2: fr_from_le_hex(&ck.c2, "enc_dec.coins.c2")?,
            c3: fr_from_le_hex(&ck.c3, "enc_dec.coins.c3")?,
            u: fr_from_le_hex(&ck.u, "enc_dec.coins.u")?,
            alpha: fr_from_le_hex(&ck.alpha, "enc_dec.coins.alpha")?,
            eps: fr_from_le_hex(&ck.eps, "enc_dec.coins.eps")?,
        },
    };
    if coins.search.w0 >= toy_p.g || coins.search.w.iter().any(|&wi| wi >= toy_p.g) {
        return Err(KatError::EncDecMismatch {
            detail: "search_w0 or search_w out of [0, g)".into(),
        });
    }
    let enc_fm = form_matrix_from_kat(&bundle.enc_dec.form_matrix, &toy_p, "enc_dec.form_matrix")?;
    let pp = PublicParams::setup(toy_p.clone(), rel, qap_data)?;
    coins.check_valid(&pp)?;
    let oracle = KatFormOracle { matrix: enc_fm };

    let ct = encrypt_with_coins::<ExpGroups, _, _>(&pp, &oracle, &ZeroKdf, &msg, seed, &coins)?;
    if !ct.check_counts(&toy_p) {
        return Err(KatError::EncDecMismatch {
            detail: "ciphertext element counts mismatch".into(),
        });
    }

    let l_rho_tau_enc = horner_eval(&pp.qap.l_rho.coeffs, coins.s.tau);
    let gamma_key = coins.s.pi * (Fr::one() + coins.s.eps) * coins.s.b_e;
    let exp_kappa = gamma_key * l_rho_tau_enc;
    if fr_from_le_hex(&bundle.enc_dec.kappa, "enc_dec.kappa")? != exp_kappa {
        return Err(KatError::EncDecMismatch {
            detail: "kappa mismatch".into(),
        });
    }
    if fr_from_le_hex(&bundle.enc_dec.ct_gt, "enc_dec.ct_gt")? != ct.gt {
        return Err(KatError::EncDecMismatch {
            detail: "ct_gt mismatch".into(),
        });
    }
    if hex_to_bytes32(&bundle.enc_dec.cm_zero_kdf_hex, "enc_dec.cm_zero_kdf_hex")? != ct.header.cm {
        return Err(KatError::EncDecMismatch {
            detail: "cm_zero_kdf_hex mismatch".into(),
        });
    }

    let cte = &bundle.enc_dec.ciphertext_exp;
    if ct.l1.len() != cte.l1.len() || ct.l2.len() != cte.l2.len() {
        return Err(KatError::EncDecMismatch {
            detail: "l1 / l2 outer len mismatch".into(),
        });
    }
    for (k1, (got_row, raw_row)) in ct.l1.iter().zip(cte.l1.iter()).enumerate() {
        if fr_slice_from_hex(raw_row, &format!("enc_dec.ciphertext_exp.l1[{k1}]"))? != *got_row {
            return Err(KatError::EncDecMismatch {
                detail: format!("l1[{k1}] mismatch"),
            });
        }
    }
    for (k1, (got_row, raw_row)) in ct.l2.iter().zip(cte.l2.iter()).enumerate() {
        if fr_slice_from_hex(raw_row, &format!("enc_dec.ciphertext_exp.l2[{k1}]"))? != *got_row {
            return Err(KatError::EncDecMismatch {
                detail: format!("l2[{k1}] mismatch"),
            });
        }
    }
    if fr_slice_from_hex(&cte.tot_l1, "enc_dec.ciphertext_exp.tot_l1")? != ct.tot_l1
        || fr_slice_from_hex(&cte.tot_l2, "enc_dec.ciphertext_exp.tot_l2")? != ct.tot_l2
        || fr_slice_from_hex(&cte.qp, "enc_dec.ciphertext_exp.qp")? != ct.qp
        || fr_slice_from_hex(&cte.gy, "enc_dec.ciphertext_exp.gy")? != ct.gy
    {
        return Err(KatError::EncDecMismatch {
            detail: "tot_l1 / tot_l2 / qp / gy mismatch".into(),
        });
    }
    if cte.rp.len() != ct.rp.len() {
        return Err(KatError::EncDecMismatch {
            detail: "rp len mismatch".into(),
        });
    }
    for (s, (got_rp, raw_rp)) in ct.rp.iter().zip(cte.rp.iter()).enumerate() {
        let dec_rp = match raw_rp {
            None => None,
            Some(hex) => Some(fr_from_le_hex(
                hex,
                &format!("enc_dec.ciphertext_exp.rp[{s}]"),
            )?),
        };
        if dec_rp != *got_rp {
            return Err(KatError::EncDecMismatch {
                detail: format!("rp[{s}] mismatch"),
            });
        }
    }
    verify_sector_g2(&ct.g2_plain, &cte.g2_plain, "ciphertext_exp.g2_plain")?;
    verify_sector_g2(&ct.g2_alpha, &cte.g2_alpha, "ciphertext_exp.g2_alpha")?;

    // Decryption trace verification
    let dt = &bundle.enc_dec.dec_trace;
    let dec_weights = HonestWeights::compute_streaming(&toy_p, beta, &oracle, &seed, &witness);
    let dec_wk = dec_weights.w_key();
    if dec_wk.is_zero() {
        return Err(KatError::EncDecMismatch {
            detail: "dec_trace w_key is zero".into(),
        });
    }
    let (_, dec_tie_quot) = honest_tie_scalars(&toy_p, beta, &dec_weights);
    let exp_cross = honest_cross_scalars(&toy_p, beta, &dec_weights);
    for (i, exp_row) in exp_cross.iter().enumerate() {
        if fr_slice_from_hex(
            &dt.cross_scalars[i],
            &format!("enc_dec.dec_trace.cross_scalars[{i}]"),
        )? != *exp_row
        {
            return Err(KatError::EncDecMismatch {
                detail: format!("cross_scalars[{i}] mismatch"),
            });
        }
    }
    let exp_lam0 = eval_lambda_comb::<ExpGroups>(
        &pp,
        &ct,
        praxis_core::published::Sector::Plain,
        &witness,
        &dec_weights,
        &quot,
        &dec_tie_quot,
        &exp_cross,
    );
    let exp_lam1 = eval_lambda_comb::<ExpGroups>(
        &pp,
        &ct,
        praxis_core::published::Sector::Alpha,
        &witness,
        &dec_weights,
        &quot,
        &dec_tie_quot,
        &exp_cross,
    );
    let exp_psi0 = eval_psi_exp(
        &pp,
        &ct,
        praxis_core::published::Sector::Plain,
        &witness,
        &dec_weights,
    );
    let exp_psi1 = eval_psi_exp(
        &pp,
        &ct,
        praxis_core::published::Sector::Alpha,
        &witness,
        &dec_weights,
    );
    if fr_from_le_hex(&dt.lam0, "dec_trace.lam0")? != exp_lam0
        || fr_from_le_hex(&dt.lam1, "dec_trace.lam1")? != exp_lam1
        || fr_from_le_hex(&dt.psi0, "dec_trace.psi0")? != exp_psi0
        || fr_from_le_hex(&dt.psi1, "dec_trace.psi1")? != exp_psi1
    {
        return Err(KatError::EncDecMismatch {
            detail: "lam0 / lam1 / psi0 / psi1 mismatch".into(),
        });
    }
    let exp_cx = c_x(&toy_p, &witness);
    let parsed_cx = dt
        .c_x_dec
        .parse::<i128>()
        .map_err(|e| KatError::DecDecode {
            context: "dec_trace.c_x_dec".into(),
            message: e.to_string(),
        })?;
    if parsed_cx != exp_cx {
        return Err(KatError::EncDecMismatch {
            detail: format!("c_x_dec mismatch: expected {exp_cx}, got {parsed_cx}"),
        });
    }
    let h_prime = exp_lam1 - dec_wk * ct.gt - i128_to_fr(exp_cx) * exp_psi1;
    let exp_t =
        find_t_bsgs::<ExpGroups>(&h_prime, &exp_psi1, toy_p.t_bound as u64).ok_or_else(|| {
            KatError::EncDecMismatch {
                detail: "find_t_bsgs failed in dec_trace verification".into(),
            }
        })?;
    let parsed_t = dt.t_dec.parse::<i128>().map_err(|e| KatError::DecDecode {
        context: "dec_trace.t_dec".into(),
        message: e.to_string(),
    })?;
    if parsed_t != exp_t {
        return Err(KatError::EncDecMismatch {
            detail: format!("t_dec mismatch: expected {exp_t}, got {parsed_t}"),
        });
    }
    let exp_rec_kappa =
        (exp_lam0 - i128_to_fr(exp_cx + exp_t) * exp_psi0) * dec_wk.inverse().unwrap();
    if fr_from_le_hex(&dt.recovered_kappa, "dec_trace.recovered_kappa")? != exp_rec_kappa
        || exp_rec_kappa != exp_kappa
    {
        return Err(KatError::EncDecMismatch {
            detail: "recovered_kappa mismatch".into(),
        });
    }

    // End-to-end decrypt check with ZeroKdf AND Blake3Kdf roundtrip
    let dec_zero =
        decrypt::<ExpGroups, _, _>(&pp, &oracle, &ZeroKdf, &ct, &witness)?.ok_or_else(|| {
            KatError::EncDecMismatch {
                detail: "ZeroKdf decrypt returned None".into(),
            }
        })?;
    if dec_zero != msg {
        return Err(KatError::EncDecMismatch {
            detail: "ZeroKdf decrypted message mismatch".into(),
        });
    }
    let ct_blake3 =
        encrypt_with_coins::<ExpGroups, _, _>(&pp, &oracle, &Blake3Kdf, &msg, seed, &coins)?;
    let dec_blake3 = decrypt::<ExpGroups, _, _>(&pp, &oracle, &Blake3Kdf, &ct_blake3, &witness)?
        .ok_or_else(|| KatError::EncDecMismatch {
            detail: "Blake3Kdf decrypt returned None".into(),
        })?;
    if dec_blake3 != msg {
        return Err(KatError::EncDecMismatch {
            detail: "Blake3Kdf decrypted message mismatch".into(),
        });
    }

    Ok(())
}

/// Verify all `zcash/ironwood` KAT sections against `praxis-ironwood`.
pub fn verify_ironwood_lean_kat_bundle(bundle: &IronwoodLeanKatBundle) -> Result<(), KatError> {
    check_metadata(
        bundle.kat_version,
        &bundle.upstream_repo,
        &bundle.upstream_commit,
        &bundle.lean_toolchain,
        IRONWOOD_REPO,
        IRONWOOD_COMMIT,
        IRONWOOD_TOOLCHAIN,
    )?;

    // 1. Fixed bases & Sinsemilla S samples
    let fb = &bundle.fixed_bases;
    let check_base =
        |kat: &PallasPointKat, expected: pallas::Point, name: &str| -> Result<(), KatError> {
            let pt = point_from_kat(kat, &format!("fixed_bases.{name}"))?;
            if pt != expected {
                return Err(KatError::IronwoodMismatch {
                    section: "fixed_bases",
                    vector: name.to_string(),
                    detail: "point does not match deployed Orchard/Ironwood fixed base".into(),
                });
            }
            Ok(())
        };
    check_base(&fb.nullifier_k, nullifier_k(), "nullifier_k")?;
    check_base(&fb.value_commit_v, value_commit_v(), "value_commit_v")?;
    check_base(&fb.value_commit_r, value_commit_r(), "value_commit_r")?;
    check_base(&fb.spend_auth_g, spend_auth_g(), "spend_auth_g")?;
    check_base(&fb.merkle_q, merkle_q(), "merkle_q")?;
    check_base(&fb.ivk_q, ivk_q(), "ivk_q")?;
    check_base(&fb.note_q, note_q(), "note_q")?;
    check_base(&fb.commit_ivk_r, commit_ivk_r(), "commit_ivk_r")?;
    check_base(&fb.note_commit_r, note_commit_r(), "note_commit_r")?;
    if fb.sinsemilla_s_samples.len() < 4 {
        return Err(KatError::IronwoodMismatch {
            section: "fixed_bases",
            vector: "sinsemilla_s_samples".into(),
            detail: "expected >= 4 generator samples".into(),
        });
    }
    for s in &fb.sinsemilla_s_samples {
        if s.index >= 1024 {
            return Err(KatError::IronwoodMismatch {
                section: "fixed_bases",
                vector: format!("S({})", s.index),
                detail: "index >= 1024".into(),
            });
        }
        let pt = point_from_kat(&s.point, &format!("fixed_bases.S({})", s.index))?;
        if pt != sinsemilla_s(s.index) {
            return Err(KatError::IronwoodMismatch {
                section: "fixed_bases",
                vector: format!("S({})", s.index),
                detail: "Sinsemilla S generator mismatch".into(),
            });
        }
    }

    // 2. Poseidon permute
    if bundle.poseidon_permute.len() < 2 {
        return Err(KatError::IronwoodMismatch {
            section: "poseidon_permute",
            vector: "count".into(),
            detail: "expected >= 2 vectors".into(),
        });
    }
    for v in &bundle.poseidon_permute {
        let inp = [
            fp_from_le_hex(
                &v.input[0],
                &format!("poseidon_permute.{}.input[0]", v.name),
            )?,
            fp_from_le_hex(
                &v.input[1],
                &format!("poseidon_permute.{}.input[1]", v.name),
            )?,
            fp_from_le_hex(
                &v.input[2],
                &format!("poseidon_permute.{}.input[2]", v.name),
            )?,
        ];
        let exp = [
            fp_from_le_hex(
                &v.output[0],
                &format!("poseidon_permute.{}.output[0]", v.name),
            )?,
            fp_from_le_hex(
                &v.output[1],
                &format!("poseidon_permute.{}.output[1]", v.name),
            )?,
            fp_from_le_hex(
                &v.output[2],
                &format!("poseidon_permute.{}.output[2]", v.name),
            )?,
        ];
        if poseidon_permute(inp) != exp {
            return Err(KatError::IronwoodMismatch {
                section: "poseidon_permute",
                vector: v.name.clone(),
                detail: "poseidon_permute output mismatch".into(),
            });
        }
    }

    // 3. Poseidon hash 2
    if bundle.poseidon_hash_2.len() < 3 {
        return Err(KatError::IronwoodMismatch {
            section: "poseidon_hash_2",
            vector: "count".into(),
            detail: "expected >= 3 vectors".into(),
        });
    }
    for v in &bundle.poseidon_hash_2 {
        let a = fp_from_le_hex(&v.a, &format!("poseidon_hash_2.{}.a", v.name))?;
        let b = fp_from_le_hex(&v.b, &format!("poseidon_hash_2.{}.b", v.name))?;
        let exp = fp_from_le_hex(&v.output, &format!("poseidon_hash_2.{}.output", v.name))?;
        if poseidon_hash_2(a, b) != exp {
            return Err(KatError::IronwoodMismatch {
                section: "poseidon_hash_2",
                vector: v.name.clone(),
                detail: "poseidon_hash_2 output mismatch".into(),
            });
        }
    }

    // 4. incomplete_add
    if bundle.incomplete_add.len() < 5 {
        return Err(KatError::IronwoodMismatch {
            section: "incomplete_add",
            vector: "count".into(),
            detail: "expected >= 5 vectors".into(),
        });
    }
    for v in &bundle.incomplete_add {
        let a = point_opt_from_kat(v.a.as_ref(), &format!("incomplete_add.{}.a", v.name))?;
        let b = point_opt_from_kat(v.b.as_ref(), &format!("incomplete_add.{}.b", v.name))?;
        let exp = point_opt_from_kat(
            v.output.as_ref(),
            &format!("incomplete_add.{}.output", v.name),
        )?;
        let got = match (a, b) {
            (Some(pa), Some(pb)) => incomplete_add(&pa, &pb),
            _ => None,
        };
        if got != exp {
            return Err(KatError::IronwoodMismatch {
                section: "incomplete_add",
                vector: v.name.clone(),
                detail: "incomplete_add output mismatch".into(),
            });
        }
    }

    // 5. sinsemilla_step
    if bundle.sinsemilla_step.len() < 5 {
        return Err(KatError::IronwoodMismatch {
            section: "sinsemilla_step",
            vector: "count".into(),
            detail: "expected >= 5 vectors".into(),
        });
    }
    for v in &bundle.sinsemilla_step {
        if v.m >= 1024 {
            return Err(KatError::IronwoodMismatch {
                section: "sinsemilla_step",
                vector: v.name.clone(),
                detail: "chunk m >= 1024".into(),
            });
        }
        let acc = point_opt_from_kat(v.acc.as_ref(), &format!("sinsemilla_step.{}.acc", v.name))?;
        let exp = point_opt_from_kat(
            v.output.as_ref(),
            &format!("sinsemilla_step.{}.output", v.name),
        )?;
        let got = acc.and_then(|pt| sinsemilla_step(&pt, v.m));
        if got != exp {
            return Err(KatError::IronwoodMismatch {
                section: "sinsemilla_step",
                vector: v.name.clone(),
                detail: "sinsemilla_step output mismatch".into(),
            });
        }
    }

    // 6. sinsemilla_hash
    if bundle.sinsemilla_hash.len() < 4 {
        return Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            vector: "count".into(),
            detail: "expected >= 4 vectors".into(),
        });
    }
    for v in &bundle.sinsemilla_hash {
        if v.chunks.iter().any(|&c| c >= 1024) {
            return Err(KatError::IronwoodMismatch {
                section: "sinsemilla_hash",
                vector: v.name.clone(),
                detail: "chunk >= 1024".into(),
            });
        }
        let q = point_opt_from_kat(v.q.as_ref(), &format!("sinsemilla_hash.{}.q", v.name))?;
        let exp_pt = point_opt_from_kat(
            v.output_point.as_ref(),
            &format!("sinsemilla_hash.{}.output_point", v.name),
        )?;
        let exp_fp = v
            .output_fp
            .as_deref()
            .map(|s| fp_from_le_hex(s, &format!("sinsemilla_hash.{}.output_fp", v.name)))
            .transpose()?;
        let got_pt = q.and_then(|pt| sinsemilla_hash_to_point(&pt, &v.chunks));
        let got_fp = q.and_then(|pt| sinsemilla_hash(&pt, &v.chunks));
        if got_pt != exp_pt || got_fp != exp_fp {
            return Err(KatError::IronwoodMismatch {
                section: "sinsemilla_hash",
                vector: v.name.clone(),
                detail: "sinsemilla_hash output_point or output_fp mismatch".into(),
            });
        }
    }

    // 7. commit_ivk
    if bundle.commit_ivk.len() < 2 {
        return Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            vector: "count".into(),
            detail: "expected >= 2 vectors".into(),
        });
    }
    for v in &bundle.commit_ivk {
        let ak_x = fp_from_le_hex(&v.ak_x, &format!("commit_ivk.{}.ak_x", v.name))?;
        let nk = fp_from_le_hex(&v.nk, &format!("commit_ivk.{}.nk", v.name))?;
        let rivk = fq_from_le_hex(&v.rivk, &format!("commit_ivk.{}.rivk", v.name))?;
        let exp_chunks = commit_ivk_chunks(ak_x, nk);
        if v.chunks != exp_chunks {
            return Err(KatError::IronwoodMismatch {
                section: "commit_ivk",
                vector: v.name.clone(),
                detail: "commit_ivk_chunks mismatch".into(),
            });
        }
        let exp_pt = point_opt_from_kat(
            v.output_point.as_ref(),
            &format!("commit_ivk.{}.output_point", v.name),
        )?;
        let exp_ivk = v
            .output_ivk
            .as_deref()
            .map(|s| fp_from_le_hex(s, &format!("commit_ivk.{}.output_ivk", v.name)))
            .transpose()?;
        let got_pt =
            sinsemilla_hash_to_point(&ivk_q(), &exp_chunks).map(|bp| bp + commit_ivk_r() * rivk);
        let got_ivk = commit_ivk(ak_x, nk, rivk);
        if got_pt != exp_pt || got_ivk != exp_ivk {
            return Err(KatError::IronwoodMismatch {
                section: "commit_ivk",
                vector: v.name.clone(),
                detail: "commit_ivk output_point or output_ivk mismatch".into(),
            });
        }
    }

    // 8. note_commit
    if bundle.note_commit.len() < 3 {
        return Err(KatError::IronwoodMismatch {
            section: "note_commit",
            vector: "count".into(),
            detail: "expected >= 3 vectors".into(),
        });
    }
    for v in &bundle.note_commit {
        let gd = point_opt_from_kat(v.gd.as_ref(), &format!("note_commit.{}.gd", v.name))?;
        let pkd = point_opt_from_kat(v.pkd.as_ref(), &format!("note_commit.{}.pkd", v.name))?;
        let rho = fp_from_le_hex(&v.rho, &format!("note_commit.{}.rho", v.name))?;
        let psi = fp_from_le_hex(&v.psi, &format!("note_commit.{}.psi", v.name))?;
        let rcm = fq_from_le_hex(&v.rcm, &format!("note_commit.{}.rcm", v.name))?;
        let exp_pt = point_opt_from_kat(
            v.output_point.as_ref(),
            &format!("note_commit.{}.output_point", v.name),
        )?;
        let exp_cmx = v
            .output_cmx
            .as_deref()
            .map(|s| fp_from_le_hex(s, &format!("note_commit.{}.output_cmx", v.name)))
            .transpose()?;

        match (gd, pkd) {
            (Some(g), Some(p)) => {
                let got_chunks = note_commit_chunks(&g, &p, v.value, rho, psi);
                if v.chunks != got_chunks {
                    return Err(KatError::IronwoodMismatch {
                        section: "note_commit",
                        vector: v.name.clone(),
                        detail: "note_commit_chunks mismatch".into(),
                    });
                }
                let got_pt = note_commit(&g, &p, v.value, rho, psi, rcm);
                let got_cmx = got_pt.as_ref().map(extract_p);
                if got_pt != exp_pt || got_cmx != exp_cmx {
                    return Err(KatError::IronwoodMismatch {
                        section: "note_commit",
                        vector: v.name.clone(),
                        detail: "note_commit output_point or output_cmx mismatch".into(),
                    });
                }
            }
            _ => {
                if v.chunks.is_some() || exp_pt.is_some() || exp_cmx.is_some() {
                    return Err(KatError::IronwoodMismatch {
                        section: "note_commit",
                        vector: v.name.clone(),
                        detail: "expected null outputs when gd or pkd is null".into(),
                    });
                }
            }
        }
    }

    // 9. derive_nullifier
    if bundle.derive_nullifier.len() < 3 {
        return Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            vector: "count".into(),
            detail: "expected >= 3 vectors".into(),
        });
    }
    for v in &bundle.derive_nullifier {
        let nk = fp_from_le_hex(&v.nk, &format!("derive_nullifier.{}.nk", v.name))?;
        let rho = fp_from_le_hex(&v.rho, &format!("derive_nullifier.{}.rho", v.name))?;
        let psi = fp_from_le_hex(&v.psi, &format!("derive_nullifier.{}.psi", v.name))?;
        let cm = point_opt_from_kat(v.cm.as_ref(), &format!("derive_nullifier.{}.cm", v.name))?
            .unwrap_or_else(pallas::Point::identity);
        let exp = fp_from_le_hex(&v.output, &format!("derive_nullifier.{}.output", v.name))?;
        if derive_nullifier(nk, rho, psi, cm) != exp {
            return Err(KatError::IronwoodMismatch {
                section: "derive_nullifier",
                vector: v.name.clone(),
                detail: "derive_nullifier output mismatch".into(),
            });
        }
    }

    // 10a. merkle_crh
    if bundle.merkle_crh.len() < 3 {
        return Err(KatError::IronwoodMismatch {
            section: "merkle_crh",
            vector: "count".into(),
            detail: "expected >= 3 vectors".into(),
        });
    }
    for v in &bundle.merkle_crh {
        if v.level >= 1024 {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_crh",
                vector: v.name.clone(),
                detail: "level >= 1024".into(),
            });
        }
        let left = fp_from_le_hex(&v.left, &format!("merkle_crh.{}.left", v.name))?;
        let right = fp_from_le_hex(&v.right, &format!("merkle_crh.{}.right", v.name))?;
        let exp_chunks = merkle_chunks(v.level, left, right);
        if v.chunks != exp_chunks {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_crh",
                vector: v.name.clone(),
                detail: "merkle_chunks mismatch".into(),
            });
        }
        let exp = v
            .output
            .as_deref()
            .map(|s| fp_from_le_hex(s, &format!("merkle_crh.{}.output", v.name)))
            .transpose()?;
        if merkle_crh(v.level, left, right) != exp {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_crh",
                vector: v.name.clone(),
                detail: "merkle_crh output mismatch".into(),
            });
        }
    }

    // 10b. merkle_root (depth 32)
    if bundle.merkle_root.len() < 2 {
        return Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            vector: "count".into(),
            detail: "expected >= 2 depth-32 vectors".into(),
        });
    }
    for v in &bundle.merkle_root {
        if v.siblings.len() != MERKLE_DEPTH || v.position_bits.len() != MERKLE_DEPTH {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_root",
                vector: v.name.clone(),
                detail: "siblings or position_bits length != 32".into(),
            });
        }
        let leaf = fp_from_le_hex(&v.leaf_cmx, &format!("merkle_root.{}.leaf_cmx", v.name))?;
        let siblings_vec = v
            .siblings
            .iter()
            .enumerate()
            .map(|(lvl, s)| fp_from_le_hex(s, &format!("merkle_root.{}.siblings[{lvl}]", v.name)))
            .collect::<Result<Vec<_>, _>>()?;
        let siblings: [pallas::Base; MERKLE_DEPTH] = siblings_vec.try_into().unwrap();
        let position_bits: [bool; MERKLE_DEPTH] = v.position_bits.clone().try_into().unwrap();
        for (lvl, &bit) in position_bits.iter().enumerate() {
            let expected_bit = ((v.pos_u32 >> lvl) & 1) == 1;
            if bit != expected_bit {
                return Err(KatError::IronwoodMismatch {
                    section: "merkle_root",
                    vector: v.name.clone(),
                    detail: format!("position_bits[{lvl}] != bit {lvl} of pos_u32"),
                });
            }
        }
        if v.level_hashes.len() != MERKLE_DEPTH {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_root",
                vector: v.name.clone(),
                detail: "level_hashes length != 32".into(),
            });
        }
        let mut cur = leaf;
        for lvl in 0..MERKLE_DEPTH {
            let (left, right) = if position_bits[lvl] {
                (siblings[lvl], cur)
            } else {
                (cur, siblings[lvl])
            };
            let next =
                merkle_crh(lvl as u16, left, right).ok_or_else(|| KatError::IronwoodMismatch {
                    section: "merkle_root",
                    vector: v.name.clone(),
                    detail: format!("merkle_crh failed at level {lvl}"),
                })?;
            let exp_lvl = fp_from_le_hex(
                &v.level_hashes[lvl],
                &format!("merkle_root.{}.level_hashes[{lvl}]", v.name),
            )?;
            if next != exp_lvl {
                return Err(KatError::IronwoodMismatch {
                    section: "merkle_root",
                    vector: v.name.clone(),
                    detail: format!("level_hashes[{lvl}] mismatch"),
                });
            }
            cur = next;
        }
        let exp_root = v
            .output
            .as_deref()
            .map(|s| fp_from_le_hex(s, &format!("merkle_root.{}.output", v.name)))
            .transpose()?;
        if compute_merkle_root(leaf, &siblings, &position_bits) != exp_root {
            return Err(KatError::IronwoodMismatch {
                section: "merkle_root",
                vector: v.name.clone(),
                detail: "compute_merkle_root output mismatch".into(),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kat_hex_helpers_roundtrip_and_reject_noncanonical() {
        let fr = Fr::from(0x1234_5678_9abc_def0u64);
        let hex = fr_to_le_hex(&fr);
        assert_eq!(hex.len(), 64);
        assert_eq!(fr_from_le_hex(&hex, "test").unwrap(), fr);
        // Uppercase rejected
        assert!(fr_from_le_hex(&hex.to_uppercase(), "upper").is_err());
        // 0xff..ff >= BN254 q rejected
        assert!(fr_from_le_hex(&"ff".repeat(32), "overflow").is_err());

        let fp = pallas::Base::from(999_999u64);
        let fp_hex = fp_to_le_hex(&fp);
        assert_eq!(fp_from_le_hex(&fp_hex, "fp").unwrap(), fp);
        assert!(fp_from_le_hex(&"ff".repeat(32), "fp_overflow").is_err());

        let fq = pallas::Scalar::from(888_888u64);
        let fq_hex = fq_to_le_hex(&fq);
        assert_eq!(fq_from_le_hex(&fq_hex, "fq").unwrap(), fq);
        assert!(fq_from_le_hex(&"ff".repeat(32), "fq_overflow").is_err());
    }

    #[test]
    fn generated_praxis_and_ironwood_kat_bundles_verify() {
        let praxis = generate_praxis_lean_kat_bundle().expect("generate praxis KAT bundle");
        verify_praxis_lean_kat_bundle(&praxis).expect("verify praxis KAT bundle");

        let ironwood = generate_ironwood_lean_kat_bundle().expect("generate ironwood KAT bundle");
        verify_ironwood_lean_kat_bundle(&ironwood).expect("verify ironwood KAT bundle");
    }
}
