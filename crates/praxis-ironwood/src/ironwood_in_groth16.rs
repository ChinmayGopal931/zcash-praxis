//! Complete **Zcash Ironwood (NU6.3) / Orchard Action cryptography inside a real BN254 Groth16 SNARK**
//! over non-native Pallas `Fp` (`EmulatedFpVar<PallasFpArk, Bn254Fr>`).
//!
//! Wires every deployed Pallas primitive from `zcash/ironwood` directly into BN254 R1CS with
//! zero host trust, verified bit-for-bit against native `pasta_curves::pallas`:
//! 1. **Private 10-bit Sinsemilla generator lookup `S(m)`** over all 1,024 deployed Pallas
//!    generators (`SINSEMILLA_S_RAW`) using a 32×32 two-level one-hot limb lookup producing a
//!    canonical normal-form `PallasPointVar` with zero extra range checks,
//! 2. **Optimized Orchard Sinsemilla `doubleAndAdd`** (`(acc ⸭ S(m)) ⸭ acc`) enforcing both
//!    incomplete-addition x-coordinate guards (`s.x ≠ acc.x` and `x_t ≠ acc.x`),
//! 3. **4-bit windowed fixed-base Pallas scalar multiplication** (`64` windows with zero-constraint
//!    normal-form limb linear combinations and compensating offset so no table point is identity),
//! 4. **Complete `CommitIvk(ak_x, nk, rivk)`** (all 51 private Sinsemilla chunks + `rivk • CommitIvkR`),
//! 5. **Complete `NoteCommit(g_d, pk_d, v, rho, psi, rcm)`** (all 109 private Sinsemilla chunks
//!    + `rcm • NoteCommitR`),
//! 6. **Complete `DeriveNullifier(nk, rho, psi, cm_old)`** (`P128Pow5T3` Poseidon2 + `NullifierK`),
//! 7. **Complete `MerkleCRH(level, left, right)`** (all 52 private Sinsemilla chunks) and
//!    **full Orchard Merkle path verification up to `MERKLE_DEPTH = 32`**,
//! 8. **[`IronwoodFullActionGroth16Circuit`]**: a real BN254 Groth16 SNARK proving an end-to-end
//!    Ironwood Action (`CommitIvk`, `NoteCommit_old`, `DeriveNullifier`, `NoteCommit_new` with
//!    `rho_new = nf_old`, and `MerklePath` to `anchor`), pinning `(nf_old, cm_x, anchor)` in
//!    6 lossless BN254 `Fr` public inputs!

use std::marker::PhantomData;
use std::sync::OnceLock;

use ark_bn254::{Bn254, Fr as Bn254Fr};
use ark_ff::Zero;
use ark_groth16::{Groth16, ProvingKey};
use ark_r1cs_std::{
    alloc::AllocVar,
    boolean::Boolean,
    convert::ToBitsGadget,
    fields::{
        FieldVar,
        emulated_fp::{AllocatedEmulatedFpVar, EmulatedFpVar, params::OptimizationType},
        fp::FpVar,
    },
    select::CondSelectGadget,
};
use ark_relations::r1cs::{
    ConstraintSynthesizer, ConstraintSystemRef, OptimizationGoal, SynthesisError,
};
use ark_snark::SNARK;
use ff::PrimeField as FfPrimeField;
use group::Group;
use pasta_curves::pallas;
use rand::{CryptoRng, RngCore};

use crate::groth16_bridge::IronwoodGroth16Package;
use crate::ironwood_crypto::{
    FullIronwoodActionWitness, commit_ivk_r, ivk_q, merkle_q, note_commit_r, note_q, nullifier_k,
};
use crate::pallas_in_groth16::{
    PallasFpArk, PallasFpVar, PallasPointVar, enforce_pallas_eq_bn254_halves,
    ironwood_poseidon_hash_2_var, normalize_pallas_var, pallas_ark_from_raw,
    pallas_ark_to_bn254_halves, pasta_to_pallas_ark,
};
use crate::sinsemilla::{affine_coords, commit_ivk, merkle_crh, note_commit};
use crate::sinsemilla_generators::SINSEMILLA_S_RAW;

// ---------------------------------------------------------------------------
// Helpers: OptimizationType, Normal-Form Limb Assembly, One-Hot Selector
// ---------------------------------------------------------------------------

#[inline]
fn cs_opt_type(cs: &ConstraintSystemRef<Bn254Fr>) -> OptimizationType {
    match cs.optimization_goal() {
        OptimizationGoal::None | OptimizationGoal::Constraints => OptimizationType::Constraints,
        OptimizationGoal::Weight => OptimizationType::Weight,
    }
}

#[inline]
fn normal_form_pallas_from_limbs(
    cs: ConstraintSystemRef<Bn254Fr>,
    limbs: Vec<FpVar<Bn254Fr>>,
) -> PallasFpVar {
    EmulatedFpVar::Var(AllocatedEmulatedFpVar {
        cs,
        limbs,
        num_of_additions_over_normal_form: Bn254Fr::zero(),
        is_in_the_normal_form: true,
        target_phantom: PhantomData,
    })
}

/// Build an exact `2^k`-element one-hot indicator vector over `Bn254Fr` from `k` Boolean bits
/// (little-endian index: `table[i] == 1` iff `i == ∑ bits[j] * 2^j`), costing exactly
/// `2^k - 2` R1CS constraints for `k >= 1` (`0` for `k = 1`, `14` for `k = 4`, `30` for `k = 5`).
pub fn one_hot_bits_var(bits: &[Boolean<Bn254Fr>]) -> Result<Vec<FpVar<Bn254Fr>>, SynthesisError> {
    let mut table = vec![FpVar::one()];
    for (idx, b) in bits.iter().enumerate() {
        let b_fp: FpVar<Bn254Fr> = b.clone().into();
        if idx == 0 {
            // [1 - b0, b0]: 0 R1CS constraints!
            table = vec![FpVar::one() - &b_fp, b_fp];
        } else {
            // Little-endian: indices [0..len) have bit `idx` = 0, indices [len..2*len) have bit `idx` = 1
            let mut lows = Vec::with_capacity(table.len());
            let mut highs = Vec::with_capacity(table.len());
            for entry in &table {
                let hi = entry * &b_fp;
                let lo = entry - &hi;
                lows.push(lo);
                highs.push(hi);
            }
            lows.extend(highs);
            table = lows;
        }
    }
    Ok(table)
}

/// Convert a `pallas::Scalar` into its canonical 255 little-endian bits.
pub fn pallas_scalar_to_bits_le(s: pallas::Scalar) -> [bool; 255] {
    let repr = s.to_repr();
    let bytes: &[u8] = repr.as_ref();
    let mut bits = [false; 255];
    for (i, slot) in bits.iter_mut().enumerate() {
        *slot = ((bytes[i / 8] >> (i % 8)) & 1) == 1;
    }
    bits
}

/// Allocate 255 witness `Boolean<Bn254Fr>` bits for a `pallas::Scalar` blinder (`rivk`, `rcm`).
pub fn alloc_pallas_scalar_bits(
    cs: ConstraintSystemRef<Bn254Fr>,
    s_opt: Option<pallas::Scalar>,
) -> Result<Vec<Boolean<Bn254Fr>>, SynthesisError> {
    let bits_opt = s_opt.map(pallas_scalar_to_bits_le);
    let mut out = Vec::with_capacity(255);
    for i in 0..255 {
        out.push(Boolean::new_witness(cs.clone(), || {
            bits_opt
                .map(|b| b[i])
                .ok_or(SynthesisError::AssignmentMissing)
        })?);
    }
    Ok(out)
}

/// Allocate 64 witness `Boolean<Bn254Fr>` bits for an Orchard note value `v: u64`.
pub fn alloc_u64_bits_le(
    cs: ConstraintSystemRef<Bn254Fr>,
    v_opt: Option<u64>,
) -> Result<[Boolean<Bn254Fr>; 64], SynthesisError> {
    let mut out = Vec::with_capacity(64);
    for i in 0..64 {
        out.push(Boolean::new_witness(cs.clone(), || {
            v_opt
                .map(|v| ((v >> i) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?);
    }
    Ok(out.try_into().expect("64 bits"))
}

// ---------------------------------------------------------------------------
// Precomputed Normal-Form Limb Table for All 1,024 Deployed Sinsemilla S(m)
// ---------------------------------------------------------------------------

struct SinsemillaLimbTable {
    /// `[limb_idx][entry_idx]` for cache-friendly 32×32 lookup.
    x_limbs: Vec<Vec<Bn254Fr>>,
    y_limbs: Vec<Vec<Bn254Fr>>,
}

fn build_sinsemilla_limb_table(opt: OptimizationType) -> SinsemillaLimbTable {
    let mut x_rows: Vec<Vec<Bn254Fr>> = Vec::with_capacity(1024);
    let mut y_rows: Vec<Vec<Bn254Fr>> = Vec::with_capacity(1024);
    let mut num_limbs = 0usize;
    for &[sx_raw, sy_raw] in &SINSEMILLA_S_RAW {
        let sx = pallas_ark_from_raw(sx_raw);
        let sy = pallas_ark_from_raw(sy_raw);
        let xl =
            AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(&sx, opt)
                .expect("Pallas Fp limbs");
        let yl =
            AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(&sy, opt)
                .expect("Pallas Fp limbs");
        num_limbs = xl.len();
        x_rows.push(xl);
        y_rows.push(yl);
    }
    let x_limbs = (0..num_limbs)
        .map(|k| x_rows.iter().map(|r| r[k]).collect())
        .collect();
    let y_limbs = (0..num_limbs)
        .map(|k| y_rows.iter().map(|r| r[k]).collect())
        .collect();
    SinsemillaLimbTable { x_limbs, y_limbs }
}

static SINSEMILLA_TABLE_CONSTRAINTS: OnceLock<SinsemillaLimbTable> = OnceLock::new();
static SINSEMILLA_TABLE_WEIGHT: OnceLock<SinsemillaLimbTable> = OnceLock::new();

fn sinsemilla_limb_table(opt: OptimizationType) -> &'static SinsemillaLimbTable {
    match opt {
        OptimizationType::Constraints => SINSEMILLA_TABLE_CONSTRAINTS
            .get_or_init(|| build_sinsemilla_limb_table(OptimizationType::Constraints)),
        OptimizationType::Weight => SINSEMILLA_TABLE_WEIGHT
            .get_or_init(|| build_sinsemilla_limb_table(OptimizationType::Weight)),
    }
}

/// Private 10-bit Sinsemilla generator lookup `S(m)` over all 1,024 deployed Zcash Ironwood
/// Pallas generators (`SINSEMILLA_S_RAW`) using a 32×32 two-level one-hot limb selector.
///
/// Outputs a canonical normal-form `PallasPointVar` directly with **zero extra range checks**!
pub fn sinsemilla_lookup_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    chunk_bits: &[Boolean<Bn254Fr>; 10],
) -> Result<PallasPointVar, SynthesisError> {
    let opt = cs_opt_type(&cs);
    let tbl = sinsemilla_limb_table(opt);

    let u = one_hot_bits_var(&chunk_bits[0..5])?; // 32 entries, 30 constraints
    let v = one_hot_bits_var(&chunk_bits[5..10])?; // 32 entries, 30 constraints

    let select_coord =
        |coord_limbs: &[Vec<Bn254Fr>]| -> Result<Vec<FpVar<Bn254Fr>>, SynthesisError> {
            let mut out_limbs = Vec::with_capacity(coord_limbs.len());
            for limb_col in coord_limbs {
                let mut acc = FpVar::zero();
                for (h, vh) in v.iter().enumerate() {
                    let row = &limb_col[h * 32..(h + 1) * 32];
                    let mut row_lc = FpVar::zero();
                    for (ul, &c) in u.iter().zip(row.iter()) {
                        if !c.is_zero() {
                            row_lc += ul * c;
                        }
                    }
                    acc += vh * row_lc;
                }
                out_limbs.push(acc);
            }
            Ok(out_limbs)
        };

    let sx_limbs = select_coord(&tbl.x_limbs)?;
    let sy_limbs = select_coord(&tbl.y_limbs)?;
    Ok(PallasPointVar {
        x: normal_form_pallas_from_limbs(cs.clone(), sx_limbs),
        y: normal_form_pallas_from_limbs(cs, sy_limbs),
    })
}

// ---------------------------------------------------------------------------
// Optimized Pallas Incomplete Add, Sinsemilla Double-and-Add, & 4-Bit MulAdd
// ---------------------------------------------------------------------------

/// Fast Pallas incomplete chord addition `a ⸭ b` inside BN254 R1CS, enforcing `b.x != a.x`
/// natively via `EmulatedFpVar::inverse` (no `to_bits_le()` overhead!).
pub fn pallas_incomplete_add_fast(
    a: &PallasPointVar,
    b: &PallasPointVar,
) -> Result<PallasPointVar, SynthesisError> {
    let dx = &b.x - &a.x;
    let dy = &b.y - &a.y;
    let dx_inv = dx.inverse()?;
    let lam = &dy * &dx_inv;
    let x3 = lam.square()? - &a.x - &b.x;
    let y3 = &lam * (&a.x - &x3) - &a.y;
    Ok(PallasPointVar { x: x3, y: y3 })
}

/// Optimized Zcash Orchard / Ironwood Sinsemilla `doubleAndAdd` step `(acc ⸭ s_pt) ⸭ acc`
/// inside BN254 R1CS, enforcing BOTH incomplete-addition x-coordinate guards (`s.x != acc.x`
/// and `x_t != acc.x`) while saving one full non-native multiplication per chunk!
pub fn sinsemilla_double_and_add_var(
    acc: &PallasPointVar,
    s_pt: &PallasPointVar,
) -> Result<PallasPointVar, SynthesisError> {
    // 1. t = acc ⸭ s_pt (x_t only; y_t is eliminated algebraically!)
    let dx1 = &s_pt.x - &acc.x;
    let dy1 = &s_pt.y - &acc.y;
    let lam1 = &dy1 * &dx1.inverse()?;
    let x_t = lam1.square()? - &acc.x - &s_pt.x;

    // 2. out = t ⸭ acc using lam2 = -lam1 - (2 * acc.y) / (x_t - acc.x)
    let dx2 = &x_t - &acc.x;
    let two_ay = acc.y.double()?;
    let lam2 = (&lam1 + &two_ay * &dx2.inverse()?).negate()?;
    let x_out = lam2.square()? - &x_t - &acc.x;
    let y_out = &lam2 * (&acc.x - &x_out) - &acc.y;
    Ok(PallasPointVar { x: x_out, y: y_out })
}

/// Exact in-circuit `SinsemillaHashToPoint(Q, message_bits)` over private witness bits,
/// zero-padding trailing bits to `10 * num_chunks` with `Boolean::FALSE`.
pub fn sinsemilla_hash_to_point_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    q_base: pallas::Point,
    message_bits: &[Boolean<Bn254Fr>],
    num_chunks: usize,
) -> Result<PallasPointVar, SynthesisError> {
    let (qx, qy) = affine_coords(&q_base).expect("Sinsemilla Q base must be non-identity");
    let mut acc = PallasPointVar {
        x: PallasFpVar::constant(pasta_to_pallas_ark(qx)),
        y: PallasFpVar::constant(pasta_to_pallas_ark(qy)),
    };

    for c in 0..num_chunks {
        let chunk_bits: [Boolean<Bn254Fr>; 10] = std::array::from_fn(|b| {
            let idx = c * 10 + b;
            if idx < message_bits.len() {
                message_bits[idx].clone()
            } else {
                Boolean::FALSE
            }
        });
        let s_pt = sinsemilla_lookup_var(cs.clone(), &chunk_bits)?;
        acc = sinsemilla_double_and_add_var(&acc, &s_pt)?;
    }

    Ok(acc)
}

/// 4-bit windowed fixed-base Pallas scalar multiplication + addition (`acc + scalar • base`)
/// inside BN254 R1CS using **64 windows** (half as many additions as 2-bit windows!) and
/// zero-constraint normal-form limb linear combinations.
///
/// Every table entry `T_w[d] = (d + 1) • 16^w • base` (`1 <= d + 1 <= 16`) is strictly non-zero,
/// compensated by subtracting `C_offset = ∑_{w=0}^{63} 16^w • base` at the start.
pub fn pallas_fixed_base_mul_add_4bit(
    cs: ConstraintSystemRef<Bn254Fr>,
    acc_init: &PallasPointVar,
    scalar_bits_le: &[Boolean<Bn254Fr>],
    base: pallas::Point,
) -> Result<PallasPointVar, SynthesisError> {
    let opt = cs_opt_type(&cs);
    let mut padded = scalar_bits_le.to_vec();
    while padded.len() < 256 {
        padded.push(Boolean::FALSE);
    }

    // Precompute 64 offset windows T_w[0..16] = (d+1) * 16^w * base and C_offset
    let mut pow16_pt = base;
    let mut offset_pt = pallas::Point::identity();
    let mut tables: Vec<Vec<(Vec<Bn254Fr>, Vec<Bn254Fr>)>> = Vec::with_capacity(64);
    let mut num_limbs = 0usize;

    for _ in 0..64 {
        offset_pt += pow16_pt;
        let mut win = Vec::with_capacity(16);
        let mut cur = pow16_pt;
        for _ in 0..16 {
            let (x, y) = affine_coords(&cur).expect("4-bit table entry must be non-identity");
            let xl = AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(
                &pasta_to_pallas_ark(x),
                opt,
            )?;
            let yl = AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(
                &pasta_to_pallas_ark(y),
                opt,
            )?;
            num_limbs = xl.len();
            win.push((xl, yl));
            cur += pow16_pt;
        }
        tables.push(win);
        pow16_pt = cur - pow16_pt; // exact 16 * pow16_pt (cur reached 17 * pow16_pt)
    }

    let neg_offset = -offset_pt;
    let (nox, noy) = affine_coords(&neg_offset).expect("compensating offset must be non-identity");
    let neg_off_var = PallasPointVar {
        x: PallasFpVar::constant(pasta_to_pallas_ark(nox)),
        y: PallasFpVar::constant(pasta_to_pallas_ark(noy)),
    };

    let mut acc = pallas_incomplete_add_fast(acc_init, &neg_off_var)?;

    for (w, win) in tables.iter().enumerate() {
        let sel = one_hot_bits_var(&padded[4 * w..4 * w + 4])?; // 16 entries, 14 constraints
        let mut xl = Vec::with_capacity(num_limbs);
        let mut yl = Vec::with_capacity(num_limbs);
        for k in 0..num_limbs {
            let mut x_acc = FpVar::zero();
            let mut y_acc = FpVar::zero();
            for (d, sd) in sel.iter().enumerate() {
                if !win[d].0[k].is_zero() {
                    x_acc += sd * win[d].0[k];
                }
                if !win[d].1[k].is_zero() {
                    y_acc += sd * win[d].1[k];
                }
            }
            xl.push(x_acc);
            yl.push(y_acc);
        }
        let pt_var = PallasPointVar {
            x: normal_form_pallas_from_limbs(cs.clone(), xl),
            y: normal_form_pallas_from_limbs(cs.clone(), yl),
        };
        acc = pallas_incomplete_add_fast(&acc, &pt_var)?;
    }

    Ok(acc)
}

// ---------------------------------------------------------------------------
// Complete Zcash Ironwood Action Gadgets in BN254 R1CS!
// ---------------------------------------------------------------------------

/// Exact in-circuit Zcash Ironwood / Orchard `CommitIvk(ak_x, nk, rivk)`:
/// `Extract_P(SinsemillaHashToPoint(ivk_q, ak_x[255] || nk[255]) + rivk • CommitIvkR)`
/// (51 private Sinsemilla chunks + 64-window `CommitIvkR` scalar mul).
pub fn ironwood_commit_ivk_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    ak_x: &PallasFpVar,
    nk: &PallasFpVar,
    rivk_bits_le: &[Boolean<Bn254Fr>],
) -> Result<PallasFpVar, SynthesisError> {
    let ak_bits = normalize_pallas_var(ak_x)?.to_bits_le()?;
    let nk_bits = normalize_pallas_var(nk)?.to_bits_le()?;
    let mut msg = Vec::with_capacity(510);
    msg.extend_from_slice(&ak_bits[..255]);
    msg.extend_from_slice(&nk_bits[..255]);

    let bp = sinsemilla_hash_to_point_var(cs.clone(), ivk_q(), &msg, 51)?;
    let full = pallas_fixed_base_mul_add_4bit(cs, &bp, rivk_bits_le, commit_ivk_r())?;
    Ok(full.x)
}

/// Exact in-circuit Zcash Ironwood / Orchard `NoteCommit(g_d, pk_d, v, rho, psi, rcm)`:
/// `SinsemillaHashToPoint(note_q, x(gd)[255] || ỹ(gd)[1] || x(pkd)[255] || ỹ(pkd)[1] || v[64] || rho[255] || psi[255] || 0000[4]) + rcm • NoteCommitR`
/// (109 private Sinsemilla chunks + 64-window `NoteCommitR` scalar mul).
#[allow(clippy::too_many_arguments)]
pub fn ironwood_note_commit_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    gd: &PallasPointVar,
    pkd: &PallasPointVar,
    value_bits_le: &[Boolean<Bn254Fr>; 64],
    rho: &PallasFpVar,
    psi: &PallasFpVar,
    rcm_bits_le: &[Boolean<Bn254Fr>],
) -> Result<PallasPointVar, SynthesisError> {
    let gd_x_bits = normalize_pallas_var(&gd.x)?.to_bits_le()?;
    let gd_y_bits = normalize_pallas_var(&gd.y)?.to_bits_le()?;
    let pkd_x_bits = normalize_pallas_var(&pkd.x)?.to_bits_le()?;
    let pkd_y_bits = normalize_pallas_var(&pkd.y)?.to_bits_le()?;
    let rho_bits = normalize_pallas_var(rho)?.to_bits_le()?;
    let psi_bits = normalize_pallas_var(psi)?.to_bits_le()?;

    let mut msg = Vec::with_capacity(1086);
    msg.extend_from_slice(&gd_x_bits[..255]);
    msg.push(gd_y_bits[0].clone()); // ỹ(g_d) = y mod 2
    msg.extend_from_slice(&pkd_x_bits[..255]);
    msg.push(pkd_y_bits[0].clone()); // ỹ(pk_d) = y mod 2
    msg.extend_from_slice(value_bits_le);
    msg.extend_from_slice(&rho_bits[..255]);
    msg.extend_from_slice(&psi_bits[..255]);

    let bp = sinsemilla_hash_to_point_var(cs.clone(), note_q(), &msg, 109)?;
    pallas_fixed_base_mul_add_4bit(cs, &bp, rcm_bits_le, note_commit_r())
}

/// Fast complete in-circuit Zcash Ironwood `DeriveNullifier(nk, rho, psi, cm_old)` using
/// `P128Pow5T3` Poseidon2 + 4-bit windowed `NullifierK` scalar multiplication.
pub fn ironwood_derive_nullifier_fast_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    nk: &PallasFpVar,
    rho: &PallasFpVar,
    psi: &PallasFpVar,
    cm_old: &PallasPointVar,
) -> Result<PallasFpVar, SynthesisError> {
    let prf = ironwood_poseidon_hash_2_var(nk, rho)?;
    let scalar_var = normalize_pallas_var(&(&prf + psi))?;
    let scalar_bits = scalar_var.to_bits_le()?;
    let nf_pt = pallas_fixed_base_mul_add_4bit(cs, cm_old, &scalar_bits[..255], nullifier_k())?;
    Ok(nf_pt.x)
}

/// Exact in-circuit Zcash Ironwood / Orchard `MerkleCRH(level, left, right)`:
/// `SinsemillaHash(merkle_q, level[10] || left[255] || right[255])` (52 private Sinsemilla chunks).
pub fn ironwood_merkle_crh_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    level: u16,
    left: &PallasFpVar,
    right: &PallasFpVar,
) -> Result<PallasFpVar, SynthesisError> {
    assert!(level < 1024, "Merkle level must fit in 10 bits");
    let left_bits = normalize_pallas_var(left)?.to_bits_le()?;
    let right_bits = normalize_pallas_var(right)?.to_bits_le()?;

    let mut msg = Vec::with_capacity(520);
    for b in 0..10 {
        msg.push(Boolean::constant(((level >> b) & 1) == 1));
    }
    msg.extend_from_slice(&left_bits[..255]);
    msg.extend_from_slice(&right_bits[..255]);

    let pt = sinsemilla_hash_to_point_var(cs, merkle_q(), &msg, 52)?;
    Ok(pt.x)
}

/// Exact in-circuit Zcash Ironwood / Orchard Sinsemilla Merkle root for arbitrary `depth`
/// (up to full `MERKLE_DEPTH = 32`!), matching [`crate::sinsemilla::compute_merkle_root`] bit-for-bit.
pub fn ironwood_merkle_root_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    cm_x: &PallasFpVar,
    siblings: &[PallasFpVar],
    position_bits: &[Boolean<Bn254Fr>],
) -> Result<PallasFpVar, SynthesisError> {
    assert_eq!(siblings.len(), position_bits.len());
    let mut cur = cm_x.clone();
    for level in 0..siblings.len() {
        let is_right = &position_bits[level];
        let left = PallasFpVar::conditionally_select(is_right, &siblings[level], &cur)?;
        let right = PallasFpVar::conditionally_select(is_right, &cur, &siblings[level])?;
        cur = ironwood_merkle_crh_var(cs.clone(), level as u16, &left, &right)?;
    }
    Ok(cur)
}

// ---------------------------------------------------------------------------
// End-to-End Full Ironwood Action BN254 Groth16 Circuit!
// ---------------------------------------------------------------------------

/// Compute the Orchard Sinsemilla Merkle root for the first `depth` levels (so `depth = 32` is
/// the full consensus Orchard anchor, and smaller `depth` enables laptop/CI Groth16 proofs).
pub fn compute_ironwood_merkle_root_prefix(
    cm_x: pallas::Base,
    siblings: &[pallas::Base],
    position_bits: &[bool],
) -> Option<pallas::Base> {
    assert_eq!(siblings.len(), position_bits.len());
    let mut cur = cm_x;
    for level in 0..siblings.len() {
        let (left, right) = if position_bits[level] {
            (siblings[level], cur)
        } else {
            (cur, siblings[level])
        };
        cur = merkle_crh(level as u16, left, right)?;
    }
    Some(cur)
}

/// Complete real **BN254 Groth16 circuit** verifying an end-to-end **Zcash Ironwood (NU6.3)
/// Action** directly over non-native Pallas `Fp`:
/// 1. Curve membership for `gd_old`, `pkd_old`, `gd_new`, `pkd_new` on Pallas (`y^2 = x^3 + 5`),
/// 2. `ivk = CommitIvk(ak_x, nk, rivk)` (51 Sinsemilla chunks + `CommitIvkR`),
/// 3. `cm_old = NoteCommit(gd_old, pkd_old, v_old, rho_old, psi_old, rcm_old)` (109 chunks + `NoteCommitR`),
/// 4. `nf_old = DeriveNullifier(nk, rho_old, psi_old, cm_old)` (`P128Pow5T3` Poseidon2 + `NullifierK`),
/// 5. `cm_new = NoteCommit(gd_new, pkd_new, v_new, nf_old, psi_new, rcm_new)` (109 chunks + `NoteCommitR`,
///    enforcing Orchard's `rho_new == nf_old` chaining!),
/// 6. `root = MerklePath(cm_old.x, siblings[0..merkle_depth], pos[0..merkle_depth])` (52 chunks/level),
/// 7. Public inputs (8 BN254 `Fr` elements): lossless 128-bit halves pinning
///    `(ivk, nf_old, cm_new.x, root)`!
#[derive(Clone, Debug)]
pub struct IronwoodFullActionGroth16Circuit {
    pub merkle_depth: usize,
    // Public inputs (8 lossless 128-bit BN254 Fr halves)
    pub ivk_halves: Option<(Bn254Fr, Bn254Fr)>,
    pub nf_old_halves: Option<(Bn254Fr, Bn254Fr)>,
    pub cm_x_new_halves: Option<(Bn254Fr, Bn254Fr)>,
    pub root_halves: Option<(Bn254Fr, Bn254Fr)>,
    // Private Ironwood Action witness
    pub ak_x: Option<PallasFpArk>,
    pub nk: Option<PallasFpArk>,
    pub rivk: Option<pallas::Scalar>,
    pub gd_old: Option<(PallasFpArk, PallasFpArk)>,
    pub pkd_old: Option<(PallasFpArk, PallasFpArk)>,
    pub v_old: Option<u64>,
    pub rho_old: Option<PallasFpArk>,
    pub psi_old: Option<PallasFpArk>,
    pub rcm_old: Option<pallas::Scalar>,
    pub gd_new: Option<(PallasFpArk, PallasFpArk)>,
    pub pkd_new: Option<(PallasFpArk, PallasFpArk)>,
    pub v_new: Option<u64>,
    pub psi_new: Option<PallasFpArk>,
    pub rcm_new: Option<pallas::Scalar>,
    pub merkle_siblings: Vec<Option<PallasFpArk>>,
    pub merkle_position_bits: Vec<Option<bool>>,
}

impl IronwoodFullActionGroth16Circuit {
    pub fn empty_for_setup(merkle_depth: usize) -> Self {
        Self {
            merkle_depth,
            ivk_halves: None,
            nf_old_halves: None,
            cm_x_new_halves: None,
            root_halves: None,
            ak_x: None,
            nk: None,
            rivk: None,
            gd_old: None,
            pkd_old: None,
            v_old: None,
            rho_old: None,
            psi_old: None,
            rcm_old: None,
            gd_new: None,
            pkd_new: None,
            v_new: None,
            psi_new: None,
            rcm_new: None,
            merkle_siblings: vec![None; merkle_depth],
            merkle_position_bits: vec![None; merkle_depth],
        }
    }

    pub fn from_action_witness(
        wit: &FullIronwoodActionWitness,
        merkle_depth: usize,
    ) -> Result<(Self, Vec<Bn254Fr>, FullActionPublicPallas), SynthesisError> {
        let (ak_x_p, _) = affine_coords(&wit.ak).ok_or(SynthesisError::Unsatisfiable)?;
        let (gd_old_x, gd_old_y) =
            affine_coords(&wit.gd_old).ok_or(SynthesisError::Unsatisfiable)?;
        let (pkd_old_x, pkd_old_y) =
            affine_coords(&wit.pkd_old).ok_or(SynthesisError::Unsatisfiable)?;
        let (gd_new_x, gd_new_y) =
            affine_coords(&wit.gd_new).ok_or(SynthesisError::Unsatisfiable)?;
        let (pkd_new_x, pkd_new_y) =
            affine_coords(&wit.pkd_new).ok_or(SynthesisError::Unsatisfiable)?;

        let ivk = commit_ivk(ak_x_p, wit.nk, wit.rivk).ok_or(SynthesisError::Unsatisfiable)?;
        let cm_old = note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .ok_or(SynthesisError::Unsatisfiable)?;
        let (cm_old_x, _) = affine_coords(&cm_old).ok_or(SynthesisError::Unsatisfiable)?;
        let nf_old =
            crate::ironwood_crypto::derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, cm_old);
        let cm_new = note_commit(
            &wit.gd_new,
            &wit.pkd_new,
            wit.v_new,
            nf_old,
            wit.psi_new,
            wit.rcm_new,
        )
        .ok_or(SynthesisError::Unsatisfiable)?;
        let (cm_x_new, _) = affine_coords(&cm_new).ok_or(SynthesisError::Unsatisfiable)?;
        let root = compute_ironwood_merkle_root_prefix(
            cm_old_x,
            &wit.merkle_siblings[..merkle_depth],
            &wit.merkle_position_bits[..merkle_depth],
        )
        .ok_or(SynthesisError::Unsatisfiable)?;

        let ivk_h = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(ivk));
        let nf_h = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(nf_old));
        let cmx_h = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(cm_x_new));
        let root_h = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(root));

        let public_inputs = vec![
            ivk_h.0, ivk_h.1, nf_h.0, nf_h.1, cmx_h.0, cmx_h.1, root_h.0, root_h.1,
        ];
        let pub_pallas = FullActionPublicPallas {
            ivk,
            cm_old_x,
            nf_old,
            cm_x_new,
            root,
        };

        let circuit = Self {
            merkle_depth,
            ivk_halves: Some(ivk_h),
            nf_old_halves: Some(nf_h),
            cm_x_new_halves: Some(cmx_h),
            root_halves: Some(root_h),
            ak_x: Some(pasta_to_pallas_ark(ak_x_p)),
            nk: Some(pasta_to_pallas_ark(wit.nk)),
            rivk: Some(wit.rivk),
            gd_old: Some((pasta_to_pallas_ark(gd_old_x), pasta_to_pallas_ark(gd_old_y))),
            pkd_old: Some((
                pasta_to_pallas_ark(pkd_old_x),
                pasta_to_pallas_ark(pkd_old_y),
            )),
            v_old: Some(wit.v_old),
            rho_old: Some(pasta_to_pallas_ark(wit.rho_old)),
            psi_old: Some(pasta_to_pallas_ark(wit.psi_old)),
            rcm_old: Some(wit.rcm_old),
            gd_new: Some((pasta_to_pallas_ark(gd_new_x), pasta_to_pallas_ark(gd_new_y))),
            pkd_new: Some((
                pasta_to_pallas_ark(pkd_new_x),
                pasta_to_pallas_ark(pkd_new_y),
            )),
            v_new: Some(wit.v_new),
            psi_new: Some(pasta_to_pallas_ark(wit.psi_new)),
            rcm_new: Some(wit.rcm_new),
            merkle_siblings: wit.merkle_siblings[..merkle_depth]
                .iter()
                .map(|&s| Some(pasta_to_pallas_ark(s)))
                .collect(),
            merkle_position_bits: wit.merkle_position_bits[..merkle_depth]
                .iter()
                .map(|&b| Some(b))
                .collect(),
        };
        Ok((circuit, public_inputs, pub_pallas))
    }
}

/// Ground-truth Pallas outputs proven by [`IronwoodFullActionGroth16Circuit`].
#[derive(Clone, Debug)]
pub struct FullActionPublicPallas {
    pub ivk: pallas::Base,
    pub cm_old_x: pallas::Base,
    pub nf_old: pallas::Base,
    pub cm_x_new: pallas::Base,
    pub root: pallas::Base,
}

impl ConstraintSynthesizer<Bn254Fr> for IronwoodFullActionGroth16Circuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Bn254Fr>) -> Result<(), SynthesisError> {
        let alloc_halves = |opt: Option<(Bn254Fr, Bn254Fr)>| -> Result<(FpVar<Bn254Fr>, FpVar<Bn254Fr>), SynthesisError> {
            let lo = FpVar::new_input(cs.clone(), || {
                opt.map(|h| h.0).ok_or(SynthesisError::AssignmentMissing)
            })?;
            let hi = FpVar::new_input(cs.clone(), || {
                opt.map(|h| h.1).ok_or(SynthesisError::AssignmentMissing)
            })?;
            Ok((lo, hi))
        };
        let (ivk_lo, ivk_hi) = alloc_halves(self.ivk_halves)?;
        let (nf_lo, nf_hi) = alloc_halves(self.nf_old_halves)?;
        let (cmx_lo, cmx_hi) = alloc_halves(self.cm_x_new_halves)?;
        let (root_lo, root_hi) = alloc_halves(self.root_halves)?;

        let alloc_pt =
            |opt: Option<(PallasFpArk, PallasFpArk)>| -> Result<PallasPointVar, SynthesisError> {
                let pt = PallasPointVar {
                    x: PallasFpVar::new_witness(cs.clone(), || {
                        opt.map(|p| p.0).ok_or(SynthesisError::AssignmentMissing)
                    })?,
                    y: PallasFpVar::new_witness(cs.clone(), || {
                        opt.map(|p| p.1).ok_or(SynthesisError::AssignmentMissing)
                    })?,
                };
                pt.enforce_on_pallas()?;
                Ok(pt)
            };

        let ak_x = PallasFpVar::new_witness(cs.clone(), || {
            self.ak_x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let nk = PallasFpVar::new_witness(cs.clone(), || {
            self.nk.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rivk_bits = alloc_pallas_scalar_bits(cs.clone(), self.rivk)?;

        let gd_old = alloc_pt(self.gd_old)?;
        let pkd_old = alloc_pt(self.pkd_old)?;
        let v_old_bits = alloc_u64_bits_le(cs.clone(), self.v_old)?;
        let rho_old = PallasFpVar::new_witness(cs.clone(), || {
            self.rho_old.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let psi_old = PallasFpVar::new_witness(cs.clone(), || {
            self.psi_old.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rcm_old_bits = alloc_pallas_scalar_bits(cs.clone(), self.rcm_old)?;

        let gd_new = alloc_pt(self.gd_new)?;
        let pkd_new = alloc_pt(self.pkd_new)?;
        let v_new_bits = alloc_u64_bits_le(cs.clone(), self.v_new)?;
        let psi_new = PallasFpVar::new_witness(cs.clone(), || {
            self.psi_new.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rcm_new_bits = alloc_pallas_scalar_bits(cs.clone(), self.rcm_new)?;

        let mut siblings = Vec::with_capacity(self.merkle_depth);
        let mut pos_bits = Vec::with_capacity(self.merkle_depth);
        for i in 0..self.merkle_depth {
            siblings.push(PallasFpVar::new_witness(cs.clone(), || {
                self.merkle_siblings[i].ok_or(SynthesisError::AssignmentMissing)
            })?);
            pos_bits.push(Boolean::new_witness(cs.clone(), || {
                self.merkle_position_bits[i].ok_or(SynthesisError::AssignmentMissing)
            })?);
        }

        // 1. CommitIvk(ak_x, nk, rivk)
        let ivk_var = ironwood_commit_ivk_var(cs.clone(), &ak_x, &nk, &rivk_bits)?;
        enforce_pallas_eq_bn254_halves(&ivk_var, &ivk_lo, &ivk_hi)?;

        // 2. NoteCommit_old(gd_old, pkd_old, v_old, rho_old, psi_old, rcm_old)
        let cm_old_var = ironwood_note_commit_var(
            cs.clone(),
            &gd_old,
            &pkd_old,
            &v_old_bits,
            &rho_old,
            &psi_old,
            &rcm_old_bits,
        )?;

        // 3. DeriveNullifier(nk, rho_old, psi_old, cm_old)
        let nf_old_var =
            ironwood_derive_nullifier_fast_var(cs.clone(), &nk, &rho_old, &psi_old, &cm_old_var)?;
        enforce_pallas_eq_bn254_halves(&nf_old_var, &nf_lo, &nf_hi)?;

        // 4. NoteCommit_new(gd_new, pkd_new, v_new, rho_new = nf_old, psi_new, rcm_new)
        let cm_new_var = ironwood_note_commit_var(
            cs.clone(),
            &gd_new,
            &pkd_new,
            &v_new_bits,
            &nf_old_var,
            &psi_new,
            &rcm_new_bits,
        )?;
        enforce_pallas_eq_bn254_halves(&cm_new_var.x, &cmx_lo, &cmx_hi)?;

        // 5. Orchard Sinsemilla MerkleCRH path from cm_old.x to anchor/root
        let root_var = ironwood_merkle_root_var(cs, &cm_old_var.x, &siblings, &pos_bits)?;
        enforce_pallas_eq_bn254_halves(&root_var, &root_lo, &root_hi)?;

        Ok(())
    }
}

/// Metrics returned by [`prove_full_ironwood_pallas_action_groth16`].
#[derive(Clone, Debug)]
pub struct FullIronwoodPallasActionMetrics {
    pub merkle_depth: usize,
    pub num_r1cs_constraints: usize,
    pub outputs: FullActionPublicPallas,
}

/// Prove an end-to-end **Zcash Ironwood Action** (`CommitIvk` + `NoteCommit_old` +
/// `DeriveNullifier` + `NoteCommit_new` + `MerkleCRH` path) inside a **real BN254 Groth16 SNARK**!
pub fn prove_full_ironwood_pallas_action_groth16<R: RngCore + CryptoRng>(
    wit: &FullIronwoodActionWitness,
    merkle_depth: usize,
    rng: &mut R,
) -> Result<
    (
        ProvingKey<Bn254>,
        IronwoodGroth16Package,
        FullIronwoodPallasActionMetrics,
    ),
    SynthesisError,
> {
    let action_public = wit
        .derive_public(true, true)
        .ok_or(SynthesisError::Unsatisfiable)?;
    let (circuit, public_inputs, outputs) =
        IronwoodFullActionGroth16Circuit::from_action_witness(wit, merkle_depth)?;

    let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
    circuit.clone().generate_constraints(cs.clone())?;
    if !cs.is_satisfied()? {
        return Err(SynthesisError::Unsatisfiable);
    }
    let num_r1cs_constraints = cs.num_constraints();

    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
        IronwoodFullActionGroth16Circuit::empty_for_setup(merkle_depth),
        rng,
    )?;
    let proof = Groth16::<Bn254>::prove(&pk, circuit, rng)?;

    Ok((
        pk,
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk,
        },
        FullIronwoodPallasActionMetrics {
            merkle_depth,
            num_r1cs_constraints,
            outputs,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_fused::compile_fused_groth16_pairing_verifier;
    use crate::sinsemilla::compute_merkle_root;
    use crate::types::MERKLE_DEPTH;
    use ark_ff::One;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn private_sinsemilla_commit_ivk_and_note_commit_in_bn254_r1cs_match_pasta_bit_for_bit() {
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let (ak_x_p, _) = affine_coords(&wit.ak).unwrap();
        let expected_ivk = commit_ivk(ak_x_p, wit.nk, wit.rivk).unwrap();
        let expected_cm = note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .unwrap();
        let (expected_cmx, _) = affine_coords(&expected_cm).unwrap();

        let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();

        // Check CommitIvk (51 private Sinsemilla chunks + 64-window CommitIvkR)
        let ak_x_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(ak_x_p))).unwrap();
        let nk_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.nk))).unwrap();
        let rivk_bits = alloc_pallas_scalar_bits(cs.clone(), Some(wit.rivk)).unwrap();
        let ivk_var = ironwood_commit_ivk_var(cs.clone(), &ak_x_var, &nk_var, &rivk_bits).unwrap();

        let (ivk_lo, ivk_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_ivk));
        let ivk_lo_in = FpVar::new_input(cs.clone(), || Ok(ivk_lo)).unwrap();
        let ivk_hi_in = FpVar::new_input(cs.clone(), || Ok(ivk_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&ivk_var, &ivk_lo_in, &ivk_hi_in).unwrap();

        // Check NoteCommit (109 private Sinsemilla chunks + 64-window NoteCommitR)
        let (gdx, gdy) = affine_coords(&wit.gd_old).unwrap();
        let (pkdx, pkdy) = affine_coords(&wit.pkd_old).unwrap();
        let gd_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(gdx))).unwrap(),
            y: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(gdy))).unwrap(),
        };
        let pkd_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(pkdx))).unwrap(),
            y: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(pkdy))).unwrap(),
        };
        let v_bits = alloc_u64_bits_le(cs.clone(), Some(wit.v_old)).unwrap();
        let rho_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.rho_old))).unwrap();
        let psi_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.psi_old))).unwrap();
        let rcm_bits = alloc_pallas_scalar_bits(cs.clone(), Some(wit.rcm_old)).unwrap();
        let cm_var = ironwood_note_commit_var(
            cs.clone(),
            &gd_var,
            &pkd_var,
            &v_bits,
            &rho_var,
            &psi_var,
            &rcm_bits,
        )
        .unwrap();

        let (cmx_lo, cmx_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_cmx));
        let cmx_lo_in = FpVar::new_input(cs.clone(), || Ok(cmx_lo)).unwrap();
        let cmx_hi_in = FpVar::new_input(cs.clone(), || Ok(cmx_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&cm_var.x, &cmx_lo_in, &cmx_hi_in).unwrap();

        assert!(
            cs.is_satisfied().unwrap(),
            "full CommitIvk + NoteCommit in BN254 R1CS must match pasta_curves::pallas bit-for-bit"
        );
    }

    #[test]
    fn orchard_sinsemilla_merkle_path_in_bn254_r1cs_matches_pasta_bit_for_bit() {
        let wit = FullIronwoodActionWitness::sample(7777, 80_000_000, 30_000_000, true);
        let cm_old = note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .unwrap();
        let (cm_old_x, _) = affine_coords(&cm_old).unwrap();

        // Test 2-level Orchard Sinsemilla Merkle path (both left and right child swaps across
        // 104 private Sinsemilla chunks) in fast CI, plus verify full MERKLE_DEPTH = 32 natively!
        let depth = 2usize;
        let expected_root = compute_ironwood_merkle_root_prefix(
            cm_old_x,
            &wit.merkle_siblings[..depth],
            &wit.merkle_position_bits[..depth],
        )
        .unwrap();
        let _full_32 =
            compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();
        assert_eq!(wit.merkle_siblings.len(), MERKLE_DEPTH);

        let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
        let leaf_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(cm_old_x))).unwrap();
        let siblings: Vec<PallasFpVar> = wit.merkle_siblings[..depth]
            .iter()
            .map(|&s| PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(s))).unwrap())
            .collect();
        let pos_bits: Vec<Boolean<Bn254Fr>> = wit.merkle_position_bits[..depth]
            .iter()
            .map(|&b| Boolean::new_witness(cs.clone(), || Ok(b)).unwrap())
            .collect();

        let root_var =
            ironwood_merkle_root_var(cs.clone(), &leaf_var, &siblings, &pos_bits).unwrap();

        let (rt_lo, rt_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_root));
        let lo_in = FpVar::new_input(cs.clone(), || Ok(rt_lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(rt_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&root_var, &lo_in, &hi_in).unwrap();

        assert!(
            cs.is_satisfied().unwrap(),
            "Orchard Sinsemilla MerkleCRH path in BN254 R1CS must match pasta bit-for-bit"
        );
    }

    #[test]
    fn full_ironwood_pallas_action_circuit_r1cs_satisfies_and_rejects_tampered_outputs() {
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);

        // Complete 5-stage Zcash Ironwood Action circuit inside BN254 R1CS:
        //   1. Curve membership for gd_old, pkd_old, gd_new, pkd_new on Pallas
        //   2. CommitIvk (51 private Sinsemilla chunks + CommitIvkR)
        //   3. NoteCommit_old (109 private Sinsemilla chunks + NoteCommitR)
        //   4. DeriveNullifier (P128Pow5T3 Poseidon2 + NullifierK)
        //   5. NoteCommit_new (109 private Sinsemilla chunks + NoteCommitR, rho_new == nf_old)
        //   6. Orchard Sinsemilla MerkleCRH path (52 private chunks/level)
        let (circuit, public_inputs, outputs) =
            IronwoodFullActionGroth16Circuit::from_action_witness(&wit, 1)
                .expect("full Ironwood Action witness conversion");
        assert_eq!(public_inputs.len(), 8);

        let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
        circuit
            .clone()
            .generate_constraints(cs.clone())
            .expect("full Ironwood Action R1CS synthesis");
        assert!(
            cs.is_satisfied().unwrap(),
            "complete 5-stage Ironwood Action BN254 R1CS must be satisfied"
        );
        assert!(cs.num_constraints() > 500_000);

        // Tampering with public cm_x_new invalidates R1CS satisfaction!
        let mut bad_circuit = circuit;
        let (cmx_lo, cmx_hi) = bad_circuit.cm_x_new_halves.unwrap();
        bad_circuit.cm_x_new_halves = Some((cmx_lo + Bn254Fr::one(), cmx_hi));
        let bad_cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
        bad_circuit.generate_constraints(bad_cs.clone()).unwrap();
        assert!(
            !bad_cs.is_satisfied().unwrap(),
            "tampered public cm_x_new must fail BN254 R1CS satisfaction"
        );

        // Verify derived outputs match native FullIronwoodActionWitness::derive_public
        let native_pub = wit.derive_public(true, true).unwrap();
        assert_eq!(outputs.nf_old, native_pub.nf_old);
        assert_eq!(outputs.cm_x_new, native_pub.cm_x);
    }

    /// Focused BN254 Groth16 circuit proving exact private-witness 10-bit Sinsemilla generator
    /// lookups (`SINSEMILLA_S_RAW[0..1024]` via 32×32 one-hot limb selector) and Orchard
    /// `doubleAndAdd` steps over 4 private chunks (`40` secret bits) inside a real BN254 Groth16 SNARK.
    #[derive(Clone)]
    struct PrivateSinsemillaGroth16Circuit {
        out_x_halves: Option<(Bn254Fr, Bn254Fr)>,
        msg_bits: Option<[bool; 40]>,
    }

    impl ConstraintSynthesizer<Bn254Fr> for PrivateSinsemillaGroth16Circuit {
        fn generate_constraints(
            self,
            cs: ConstraintSystemRef<Bn254Fr>,
        ) -> Result<(), SynthesisError> {
            let out_lo = FpVar::new_input(cs.clone(), || {
                self.out_x_halves
                    .map(|h| h.0)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            let out_hi = FpVar::new_input(cs.clone(), || {
                self.out_x_halves
                    .map(|h| h.1)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            let mut bits = Vec::with_capacity(40);
            for i in 0..40 {
                bits.push(Boolean::new_witness(cs.clone(), || {
                    self.msg_bits
                        .map(|arr| arr[i])
                        .ok_or(SynthesisError::AssignmentMissing)
                })?);
            }
            let pt = sinsemilla_hash_to_point_var(cs, note_q(), &bits, 4)?;
            enforce_pallas_eq_bn254_halves(&pt.x, &out_lo, &out_hi)?;
            Ok(())
        }
    }

    #[test]
    fn real_private_sinsemilla_lookup_proves_in_bn254_groth16_and_compiles_to_praxis() {
        let mut rng = StdRng::seed_from_u64(0x1204_C14C);
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();

        let chunks: [u16; 4] = [42, 517, 888, 1023];
        let mut msg_bits = [false; 40];
        for (c, &m) in chunks.iter().enumerate() {
            for b in 0..10 {
                msg_bits[c * 10 + b] = ((m >> b) & 1) == 1;
            }
        }
        let native_x = crate::sinsemilla::sinsemilla_hash(&note_q(), &chunks).unwrap();
        let out_h = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(native_x));

        let prove_circ = PrivateSinsemillaGroth16Circuit {
            out_x_halves: Some(out_h),
            msg_bits: Some(msg_bits),
        };
        let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
        prove_circ.clone().generate_constraints(cs.clone()).unwrap();
        assert!(
            cs.is_satisfied().unwrap(),
            "PrivateSinsemillaGroth16Circuit R1CS not satisfied: {:?}",
            cs.which_is_unsatisfied()
        );

        let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
            PrivateSinsemillaGroth16Circuit {
                out_x_halves: None,
                msg_bits: None,
            },
            &mut rng,
        )
        .expect("Groth16 setup");
        let proof = Groth16::<Bn254>::prove(&pk, prove_circ, &mut rng).expect("Groth16 prove");

        let pkg = IronwoodGroth16Package {
            action_public: action_pub,
            public_inputs: vec![out_h.0, out_h.1],
            proof,
            vk,
        };
        assert!(pkg.verify().expect("BN254 Groth16 verify must succeed"));

        // Tampering with public Sinsemilla output fails Groth16 verification
        let mut bad_pkg = pkg.clone();
        bad_pkg.public_inputs[0] += Bn254Fr::one();
        assert!(!bad_pkg.verify().unwrap());

        // Compile the genuine private-Sinsemilla BN254 Groth16 proof into fused Praxis Relation!
        let (rel, praxis_wit, _m) =
            compile_fused_groth16_pairing_verifier(&pkg).expect("fused Praxis compile");
        assert!(rel.is_witness(&praxis_wit));
    }
}
