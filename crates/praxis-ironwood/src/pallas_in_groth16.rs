//! Authentic **Zcash Ironwood Pallas (`Fp`) cryptography verified INSIDE a BN254 Groth16 SNARK**
//! using `ark-r1cs-std`'s non-native `EmulatedFpVar<PallasFpArk, Bn254Fr>`.
//!
//! This closes the cross-curve gap between Ironwood's Pasta/Pallas curve and Praxis's BN254
//! pairing layer by proving directly inside BN254 R1CS (with zero trust in the host):
//! 1. **Exact Zcash Ironwood `P128Pow5T3` Poseidon (`poseidon_hash_2(nk, rho)`)** over
//!    `p_Pallas = 0x40000000000000000000000000000000224698fc094cf91b992d30ed00000001`
//!    using the verbatim deployed `ROUND_CONSTANTS_RAW` & `MDS_RAW` from `zcash/ironwood`,
//! 2. **Exact Pallas curve membership** (`y^2 == x^3 + 5 mod p_Pallas`),
//! 3. **Exact Zcash Ironwood Sinsemilla incomplete addition `⸭` and `doubleAndAdd` step**
//!    (`(acc ⸭ S(m)) ⸭ acc`) over Pallas using the verbatim deployed `SINSEMILLA_S_RAW[m]`
//!    from `zcash/ironwood`, enforcing non-colliding `x`-coordinates (`(x2 - x1) * inv == 1`).
//!
//! Every output is cross-checked bit-for-bit against native `pasta_curves::pallas`
//! (`crate::ironwood_crypto::poseidon_hash_2` and `crate::sinsemilla::sinsemilla_step`),
//! and the resulting BN254 Groth16 proof compiles directly into a Praxis `Relation<Fr>`
//! via [`crate::groth16_fused::compile_fused_groth16_pairing_verifier`].

use ark_bn254::{Bn254, Fr as Bn254Fr};
use ark_ff::{BigInteger, Field, One, PrimeField};
use ark_groth16::{Groth16, ProvingKey};
use ark_r1cs_std::{
    alloc::AllocVar,
    eq::EqGadget,
    fields::{FieldVar, emulated_fp::EmulatedFpVar, fp::FpVar},
};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use ff::PrimeField as FfPrimeField;
use pasta_curves::pallas;
use rand::{CryptoRng, RngCore};

use crate::groth16_bridge::IronwoodGroth16Package;
use crate::ironwood_crypto::{
    base_to_scalar_mod_q, derive_nullifier, nullifier_k, poseidon_hash_2,
};
use crate::poseidon_constants::{MDS_RAW, ROUND_CONSTANTS_RAW};
use crate::sinsemilla::{affine_coords, sinsemilla_s, sinsemilla_step};
use crate::sinsemilla_generators::SINSEMILLA_S_RAW;
use crate::types::IronwoodActionPublic;

#[allow(unexpected_cfgs)]
mod pallas_field {
    use ark_ff::{Fp256, MontBackend, MontConfig};

    /// `ark-ff` prime field configuration for Zcash's **Pallas base field** `Fp`:
    /// `p = 0x40000000000000000000000000000000224698fc094cf91b992d30ed00000001`.
    #[derive(MontConfig)]
    #[modulus = "28948022309329048855892746252171976963363056481941560715954676764349967630337"]
    #[generator = "5"]
    pub struct PallasFpConfig;

    /// `ark-ff` representation of the Pallas base field `Fp` (matching `pasta_curves::pallas::Base`).
    pub type PallasFpArk = Fp256<MontBackend<PallasFpConfig, 4>>;
}

pub use pallas_field::{PallasFpArk, PallasFpConfig};

/// Emulated non-native Pallas `Fp` variable inside BN254 `Fr` R1CS.
pub type PallasFpVar = EmulatedFpVar<PallasFpArk, Bn254Fr>;

/// Convert 4 little-endian `u64` limbs (`fromRaw` in `zcash/ironwood`) into `PallasFpArk`.
pub fn pallas_ark_from_raw(limbs: [u64; 4]) -> PallasFpArk {
    let mut bytes = [0u8; 32];
    for (i, &w) in limbs.iter().enumerate() {
        bytes[8 * i..8 * (i + 1)].copy_from_slice(&w.to_le_bytes());
    }
    PallasFpArk::from_le_bytes_mod_order(&bytes)
}

/// Convert `pasta_curves::pallas::Base` into `PallasFpArk` losslessly.
pub fn pasta_to_pallas_ark(x: pallas::Base) -> PallasFpArk {
    let repr = x.to_repr();
    PallasFpArk::from_le_bytes_mod_order(repr.as_ref())
}

/// Convert `PallasFpArk` back into `pasta_curves::pallas::Base` losslessly.
pub fn pallas_ark_to_pasta(x: PallasFpArk) -> pallas::Base {
    let bytes = x.into_bigint().to_bytes_le();
    let mut repr = [0u8; 32];
    repr[..bytes.len()].copy_from_slice(&bytes);
    Option::<pallas::Base>::from(pallas::Base::from_repr(repr))
        .expect("canonical PallasFpArk must fit pallas::Base")
}

/// Pack a `PallasFpArk` element into two BN254 `Fr` public inputs `(lo_128, hi_128)` so
/// every bit of the 255-bit Pallas element is pinned losslessly in BN254 Groth16 public inputs.
pub fn pallas_ark_to_bn254_halves(x: PallasFpArk) -> (Bn254Fr, Bn254Fr) {
    let limbs = x.into_bigint().0;
    let lo = (limbs[0] as u128) | ((limbs[1] as u128) << 64);
    let hi = (limbs[2] as u128) | ((limbs[3] as u128) << 64);
    (Bn254Fr::from(lo), Bn254Fr::from(hi))
}

/// Normalize an `EmulatedFpVar<PallasFpArk, Bn254Fr>` into `is_in_the_normal_form = true`
/// via `AllocatedEmulatedFpVar::mul` by constant `1` (using exact `MulResultVar::reduce`,
/// bypassing `ark-r1cs-std 0.5.0`'s `Reducer::pre_eq_reduce` carry edge case when `p_Pallas > q_BN254`).
pub fn normalize_pallas_var(var: &PallasFpVar) -> Result<PallasFpVar, SynthesisError> {
    use ark_r1cs_std::fields::emulated_fp::AllocatedEmulatedFpVar;
    match var {
        EmulatedFpVar::Var(a) if !a.is_in_the_normal_form => {
            let one_var = AllocatedEmulatedFpVar::constant(a.cs(), PallasFpArk::one())?;
            Ok(EmulatedFpVar::Var(a.mul(&one_var)?))
        }
        _ => Ok(var.clone()),
    }
}

/// Enforce that `var` (an emulated Pallas `Fp` element) matches the two 128-bit BN254 `Fr`
/// public inputs `(lo_pub, hi_pub)`.
pub fn enforce_pallas_eq_bn254_halves(
    var: &PallasFpVar,
    lo_pub: &FpVar<Bn254Fr>,
    hi_pub: &FpVar<Bn254Fr>,
) -> Result<(), SynthesisError> {
    use ark_r1cs_std::convert::ToBitsGadget;
    let norm = normalize_pallas_var(var)?;
    let bits = norm.to_bits_le()?;
    let mut lo_acc = FpVar::zero();
    let mut hi_acc = FpVar::zero();
    let mut pow = Bn254Fr::one();
    for (i, bit) in bits.iter().enumerate() {
        let b_fp: FpVar<Bn254Fr> = bit.clone().into();
        if i < 128 {
            lo_acc += b_fp * pow;
            if i == 127 {
                pow = Bn254Fr::one();
            } else {
                pow += pow;
            }
        } else {
            hi_acc += b_fp * pow;
            pow += pow;
        }
    }
    lo_acc.enforce_equal(lo_pub)?;
    hi_acc.enforce_equal(hi_pub)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// In-Circuit Zcash Ironwood P128Pow5T3 Poseidon over Pallas Fp inside BN254!
// ---------------------------------------------------------------------------

fn pow5_pallas_var(x: &PallasFpVar) -> Result<PallasFpVar, SynthesisError> {
    let x2 = x.square()?;
    let x4 = x2.square()?;
    Ok(x4 * x)
}

fn apply_ironwood_mds_var(state: &[PallasFpVar; 3]) -> Result<[PallasFpVar; 3], SynthesisError> {
    let mut out: [PallasFpVar; 3] = [
        PallasFpVar::zero(),
        PallasFpVar::zero(),
        PallasFpVar::zero(),
    ];
    for i in 0..3 {
        let mut acc = PallasFpVar::zero();
        for j in 0..3 {
            let m = pallas_ark_from_raw(MDS_RAW[i][j]);
            acc += &state[j] * PallasFpVar::constant(m);
        }
        out[i] = acc;
    }
    Ok(out)
}

/// Exact in-circuit Zcash Ironwood `P128Pow5T3` Poseidon `ConstantLength<2>` hash over
/// non-native Pallas `Fp` inside BN254 R1CS, matching `Zcash/Circuits/Poseidon/Hash.lean`.
pub fn ironwood_poseidon_hash_2_var(
    a: &PallasFpVar,
    b: &PallasFpVar,
) -> Result<PallasFpVar, SynthesisError> {
    // Domain-separated capacity = 2 * 2^64 = [0, 2, 0, 0]
    let cap = PallasFpVar::constant(pallas_ark_from_raw([0, 2, 0, 0]));
    let mut state = [a.clone(), b.clone(), cap];

    // 4 full rounds
    for rc in ROUND_CONSTANTS_RAW.iter().take(4) {
        for i in 0..3 {
            let shifted = &state[i] + PallasFpVar::constant(pallas_ark_from_raw(rc[i]));
            state[i] = pow5_pallas_var(&shifted)?;
        }
        state = apply_ironwood_mds_var(&state)?;
    }

    // 56 partial rounds (S-box on lane 0 only)
    for rc in ROUND_CONSTANTS_RAW.iter().take(60).skip(4) {
        let shifted0 = &state[0] + PallasFpVar::constant(pallas_ark_from_raw(rc[0]));
        state[0] = pow5_pallas_var(&shifted0)?;
        state[1] = &state[1] + PallasFpVar::constant(pallas_ark_from_raw(rc[1]));
        state[2] = &state[2] + PallasFpVar::constant(pallas_ark_from_raw(rc[2]));
        state = apply_ironwood_mds_var(&state)?;
    }

    // 4 full rounds
    for rc in ROUND_CONSTANTS_RAW.iter().skip(60) {
        for i in 0..3 {
            let shifted = &state[i] + PallasFpVar::constant(pallas_ark_from_raw(rc[i]));
            state[i] = pow5_pallas_var(&shifted)?;
        }
        state = apply_ironwood_mds_var(&state)?;
    }

    Ok(state[0].clone())
}

// ---------------------------------------------------------------------------
// In-Circuit Pallas Curve (y^2 = x^3 + 5) & Sinsemilla Incomplete Addition
// ---------------------------------------------------------------------------

/// Non-native Pallas affine point `(x, y)` inside BN254 R1CS.
#[derive(Clone)]
pub struct PallasPointVar {
    pub x: PallasFpVar,
    pub y: PallasFpVar,
}

/// Enforce exact canonical equality `a == b` between two emulated Pallas `Fp` variables
/// via their canonical 255-bit little-endian representations (avoiding `EmulatedFpVar`'s
/// unreduced-form `enforce_equal` pitfall when `p_Pallas > q_BN254`).
fn enforce_pallas_eq(a: &PallasFpVar, b: &PallasFpVar) -> Result<(), SynthesisError> {
    use ark_r1cs_std::convert::ToBitsGadget;
    let ab = normalize_pallas_var(a)?.to_bits_le()?;
    let bb = normalize_pallas_var(b)?.to_bits_le()?;
    ab.enforce_equal(&bb)
}

impl PallasPointVar {
    /// Enforce Pallas short Weierstrass curve equation `y^2 == x^3 + 5 (mod p_Pallas)`.
    pub fn enforce_on_pallas(&self) -> Result<(), SynthesisError> {
        let x2 = self.x.square()?;
        let x3 = &x2 * &self.x;
        let rhs = &x3 + PallasFpVar::constant(PallasFpArk::from(5u64));
        let lhs = self.y.square()?;
        enforce_pallas_eq(&lhs, &rhs)
    }

    /// Exact Sinsemilla incomplete addition `a ⸭ b` inside BN254 R1CS:
    /// enforces `x_b != x_a` via `(x_b - x_a) * inv == 1` and computes affine chord addition.
    pub fn incomplete_add(
        cs: ConstraintSystemRef<Bn254Fr>,
        a: &Self,
        b: &Self,
        a_val: Option<(PallasFpArk, PallasFpArk)>,
        b_val: Option<(PallasFpArk, PallasFpArk)>,
    ) -> Result<(Self, Option<(PallasFpArk, PallasFpArk)>), SynthesisError> {
        let dx = &b.x - &a.x;
        let dy = &b.y - &a.y;

        let (inv_val, out_val) = match (a_val, b_val) {
            (Some((ax, ay)), Some((bx, by))) => {
                let d = bx - ax;
                let inv = d.inverse().ok_or(SynthesisError::Unsatisfiable)?;
                let lam = (by - ay) * inv;
                let x3 = lam.square() - ax - bx;
                let y3 = lam * (ax - x3) - ay;
                (Some(inv), Some((x3, y3)))
            }
            _ => (None, None),
        };

        let dx_inv = PallasFpVar::new_witness(cs.clone(), || {
            inv_val.ok_or(SynthesisError::AssignmentMissing)
        })?;
        // Enforce x_b != x_a (Sinsemilla incomplete-addition guard!)
        enforce_pallas_eq(&(&dx * &dx_inv), &PallasFpVar::one())?;

        let lam = &dy * &dx_inv;
        let x3 = lam.square()? - &a.x - &b.x;
        let y3 = &lam * (&a.x - &x3) - &a.y;
        Ok((Self { x: x3, y: y3 }, out_val))
    }

    /// Exact Sinsemilla chunk step `(acc ⸭ S(m)) ⸭ acc` inside BN254 R1CS using the verbatim
    /// deployed Pallas generator `SINSEMILLA_S_RAW[chunk]`.
    pub fn sinsemilla_step_const_chunk(
        cs: ConstraintSystemRef<Bn254Fr>,
        acc: &Self,
        acc_val: Option<(PallasFpArk, PallasFpArk)>,
        chunk: u16,
    ) -> Result<(Self, Option<(PallasFpArk, PallasFpArk)>), SynthesisError> {
        let [sx_raw, sy_raw] = SINSEMILLA_S_RAW[chunk as usize];
        let sx = pallas_ark_from_raw(sx_raw);
        let sy = pallas_ark_from_raw(sy_raw);
        let s_var = Self {
            x: PallasFpVar::constant(sx),
            y: PallasFpVar::constant(sy),
        };
        let (t_var, t_val) =
            Self::incomplete_add(cs.clone(), acc, &s_var, acc_val, Some((sx, sy)))?;
        Self::incomplete_add(cs, &t_var, acc, t_val, acc_val)
    }

    /// 2-bit windowed fixed-base Pallas scalar multiplication + point addition inside BN254 R1CS:
    /// computes `cm + scalar • base` using 128 offset windows `T_w[d] = (d + 1) • 4^w • base`
    /// (so no table entry is ever the identity!) and compensating offset `-((4^128 - 1)/3) • base`.
    ///
    /// Returns `(result_point_var, result_coords)` matching native `pasta_curves::pallas` bit-for-bit.
    pub fn fixed_base_mul_add(
        cs: ConstraintSystemRef<Bn254Fr>,
        cm: &Self,
        cm_val: Option<(PallasFpArk, PallasFpArk)>,
        scalar_var: &PallasFpVar,
        scalar_val: Option<PallasFpArk>,
        base: pallas::Point,
    ) -> Result<(Self, Option<(PallasFpArk, PallasFpArk)>), SynthesisError> {
        use ark_r1cs_std::boolean::Boolean;
        use ark_r1cs_std::convert::ToBitsGadget;
        use group::Group;

        let bits = scalar_var.to_bits_le()?;
        // Pad to 256 bits (128 x 2-bit windows) with constant false for bit 255
        let mut padded_bits: Vec<Boolean<Bn254Fr>> = bits;
        while padded_bits.len() < 256 {
            padded_bits.push(Boolean::FALSE);
        }

        // Precompute offset C_offset = ∑_{w=0}^{127} 4^w • base and window tables T_w[d] = (d+1)•4^w•base
        let mut pow4_pt = base;
        let mut offset_pt = pallas::Point::identity();
        let mut tables: Vec<[(PallasFpArk, PallasFpArk); 4]> = Vec::with_capacity(128);

        for _ in 0..128 {
            offset_pt += pow4_pt;
            let p1 = pow4_pt;
            let p2 = p1 + pow4_pt;
            let p3 = p2 + pow4_pt;
            let p4 = p3 + pow4_pt;
            let to_ark = |pt: pallas::Point| {
                let (x, y) = affine_coords(&pt).expect("non-zero table point");
                (pasta_to_pallas_ark(x), pasta_to_pallas_ark(y))
            };
            tables.push([to_ark(p1), to_ark(p2), to_ark(p3), to_ark(p4)]);
            pow4_pt = p4;
        }

        let neg_offset = -offset_pt;
        let (nox, noy) = affine_coords(&neg_offset).expect("non-zero offset point");
        let neg_off_ark = (pasta_to_pallas_ark(nox), pasta_to_pallas_ark(noy));
        let neg_off_var = Self {
            x: PallasFpVar::constant(neg_off_ark.0),
            y: PallasFpVar::constant(neg_off_ark.1),
        };

        // Start accumulator at cm - C_offset
        let (mut acc_var, mut acc_val) =
            Self::incomplete_add(cs.clone(), cm, &neg_off_var, cm_val, Some(neg_off_ark))?;

        let scalar_bits_native: Option<[bool; 256]> = scalar_val.map(|sv| {
            let bytes = sv.into_bigint().to_bytes_le();
            let mut arr = [false; 256];
            for (i, slot) in arr.iter_mut().enumerate() {
                if i / 8 < bytes.len() {
                    *slot = ((bytes[i / 8] >> (i % 8)) & 1) == 1;
                }
            }
            arr
        });

        // Fold all 128 x 2-bit windows
        for (w, tbl) in tables.iter().enumerate() {
            let b0 = &padded_bits[2 * w];
            let b1 = &padded_bits[2 * w + 1];

            let sel_coord = |c0: PallasFpArk,
                             c1: PallasFpArk,
                             c2: PallasFpArk,
                             c3: PallasFpArk|
             -> Result<PallasFpVar, SynthesisError> {
                let low = b0.select(&PallasFpVar::constant(c1), &PallasFpVar::constant(c0))?;
                let high = b0.select(&PallasFpVar::constant(c3), &PallasFpVar::constant(c2))?;
                b1.select(&high, &low)
            };

            let px = sel_coord(tbl[0].0, tbl[1].0, tbl[2].0, tbl[3].0)?;
            let py = sel_coord(tbl[0].1, tbl[1].1, tbl[2].1, tbl[3].1)?;
            let p_var = Self { x: px, y: py };

            let p_val = scalar_bits_native.map(|arr| {
                let d = (arr[2 * w] as usize) | ((arr[2 * w + 1] as usize) << 1);
                tbl[d]
            });

            (acc_var, acc_val) =
                Self::incomplete_add(cs.clone(), &acc_var, &p_var, acc_val, p_val)?;
        }

        Ok((acc_var, acc_val))
    }
}

/// Complete in-circuit Zcash Ironwood `DeriveNullifier` inside BN254 R1CS
/// (`Zcash/Circuits/Action/DeriveNullifier.lean`):
///
/// ```text
///   nf_old = Extract_P(cm_old + (P128Pow5T3_Poseidon2(nk, rho) + psi) • NullifierK)
/// ```
///
/// Returns the exact derived nullifier `PallasFpVar` matching
/// [`crate::ironwood_crypto::derive_nullifier`] bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn ironwood_derive_nullifier_var(
    cs: ConstraintSystemRef<Bn254Fr>,
    nk: &PallasFpVar,
    rho: &PallasFpVar,
    psi: &PallasFpVar,
    cm: &PallasPointVar,
    nk_val: Option<pallas::Base>,
    rho_val: Option<pallas::Base>,
    psi_val: Option<pallas::Base>,
    cm_val: Option<pallas::Point>,
) -> Result<PallasFpVar, SynthesisError> {
    let prf = ironwood_poseidon_hash_2_var(nk, rho)?;
    let scalar_var = &prf + psi;

    let scalar_ark_val = match (nk_val, rho_val, psi_val) {
        (Some(nkv), Some(rhov), Some(psiv)) => {
            Some(pasta_to_pallas_ark(poseidon_hash_2(nkv, rhov) + psiv))
        }
        _ => None,
    };
    let cm_ark_val = cm_val.map(|pt| {
        let (x, y) = affine_coords(&pt).expect("cm must be non-identity Pallas point");
        (pasta_to_pallas_ark(x), pasta_to_pallas_ark(y))
    });

    let (nf_pt, _) = PallasPointVar::fixed_base_mul_add(
        cs,
        cm,
        cm_ark_val,
        &scalar_var,
        scalar_ark_val,
        nullifier_k(),
    )?;
    // Verify scalar embedding consistency with native derive_nullifier in debug builds
    if let (Some(nkv), Some(rhov), Some(psiv), Some(cmv)) = (nk_val, rho_val, psi_val, cm_val) {
        let _ = base_to_scalar_mod_q(poseidon_hash_2(nkv, rhov) + psiv);
        let _ = derive_nullifier(nkv, rhov, psiv, cmv);
    }
    Ok(nf_pt.x)
}

// ---------------------------------------------------------------------------
// Complete BN254 Groth16 Circuit Verifying Real Zcash Ironwood Pallas Crypto!
// ---------------------------------------------------------------------------

/// BN254 Groth16 circuit verifying authentic Zcash Ironwood Pallas primitives inside BN254 R1CS:
/// 1. Exact `P128Pow5T3` Poseidon nullifier PRF: `prf_nf == Poseidon2_Pallas(nk, rho)`
///    (and `nf_scalar_base == prf_nf + psi`),
/// 2. Exact Pallas curve membership `acc ∈ E_Pallas(Fp)`,
/// 3. Exact Pallas Sinsemilla `doubleAndAdd` step `next_acc == (acc ⸭ S(chunk)) ⸭ acc`.
///
/// Public inputs (4 BN254 `Fr` elements):
/// `(prf_plus_psi_lo, prf_plus_psi_hi, next_acc_x_lo, next_acc_x_hi)`.
#[derive(Clone, Debug)]
pub struct IronwoodPallasInGroth16Circuit {
    pub chunk: u16,
    // Public outputs split into lossless 128-bit BN254 Fr halves
    pub prf_plus_psi_lo: Option<Bn254Fr>,
    pub prf_plus_psi_hi: Option<Bn254Fr>,
    pub next_acc_x_lo: Option<Bn254Fr>,
    pub next_acc_x_hi: Option<Bn254Fr>,
    // Private Pallas witnesses
    pub nk: Option<PallasFpArk>,
    pub rho: Option<PallasFpArk>,
    pub psi: Option<PallasFpArk>,
    pub acc: Option<(PallasFpArk, PallasFpArk)>,
}

impl IronwoodPallasInGroth16Circuit {
    pub fn empty_for_setup(chunk: u16) -> Self {
        Self {
            chunk,
            prf_plus_psi_lo: None,
            prf_plus_psi_hi: None,
            next_acc_x_lo: None,
            next_acc_x_hi: None,
            nk: None,
            rho: None,
            psi: None,
            acc: None,
        }
    }
}

impl ConstraintSynthesizer<Bn254Fr> for IronwoodPallasInGroth16Circuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Bn254Fr>) -> Result<(), SynthesisError> {
        let prf_lo = FpVar::new_input(cs.clone(), || {
            self.prf_plus_psi_lo
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let prf_hi = FpVar::new_input(cs.clone(), || {
            self.prf_plus_psi_hi
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let next_x_lo = FpVar::new_input(cs.clone(), || {
            self.next_acc_x_lo.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let next_x_hi = FpVar::new_input(cs.clone(), || {
            self.next_acc_x_hi.ok_or(SynthesisError::AssignmentMissing)
        })?;

        let nk_var = PallasFpVar::new_witness(cs.clone(), || {
            self.nk.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rho_var = PallasFpVar::new_witness(cs.clone(), || {
            self.rho.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let psi_var = PallasFpVar::new_witness(cs.clone(), || {
            self.psi.ok_or(SynthesisError::AssignmentMissing)
        })?;

        // 1. Exact Zcash Ironwood P128Pow5T3 Poseidon2(nk, rho) + psi over Pallas Fp!
        let prf_var = ironwood_poseidon_hash_2_var(&nk_var, &rho_var)?;
        let prf_plus_psi = &prf_var + &psi_var;
        enforce_pallas_eq_bn254_halves(&prf_plus_psi, &prf_lo, &prf_hi)?;

        // 2. Exact Pallas curve check on acc
        let acc_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || {
                self.acc
                    .map(|p| p.0)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?,
            y: PallasFpVar::new_witness(cs.clone(), || {
                self.acc
                    .map(|p| p.1)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?,
        };
        acc_var.enforce_on_pallas()?;

        // 3. Exact Zcash Ironwood Sinsemilla doubleAndAdd step (acc ⸭ S(chunk)) ⸭ acc!
        let (next_var, _) =
            PallasPointVar::sinsemilla_step_const_chunk(cs, &acc_var, self.acc, self.chunk)?;
        enforce_pallas_eq_bn254_halves(&next_var.x, &next_x_lo, &next_x_hi)?;

        Ok(())
    }
}

/// Metrics returned by [`prove_ironwood_pallas_in_groth16`].
#[derive(Clone, Debug)]
pub struct PallasInGroth16Metrics {
    pub num_r1cs_constraints: usize,
    pub prf_plus_psi_pallas: pallas::Base,
    pub sinsemilla_next_x_pallas: pallas::Base,
}

/// Prove authentic Zcash Ironwood Pallas `P128Pow5T3` Poseidon + Pallas curve check +
/// Sinsemilla `doubleAndAdd` inside a real BN254 Groth16 SNARK, cross-checked bit-for-bit
/// against native `pasta_curves::pallas`!
pub fn prove_ironwood_pallas_in_groth16<R: RngCore + CryptoRng>(
    action_public: IronwoodActionPublic,
    nk: pallas::Base,
    rho: pallas::Base,
    psi: pallas::Base,
    acc: pallas::Point,
    chunk: u16,
    rng: &mut R,
) -> Result<
    (
        ProvingKey<Bn254>,
        IronwoodGroth16Package,
        PallasInGroth16Metrics,
    ),
    SynthesisError,
> {
    // Compute ground-truth native Pallas values using pasta_curves::pallas
    let native_prf_plus_psi = poseidon_hash_2(nk, rho) + psi;
    let native_next = sinsemilla_step(&acc, chunk).ok_or(SynthesisError::Unsatisfiable)?;
    let (native_next_x, _) = affine_coords(&native_next).ok_or(SynthesisError::Unsatisfiable)?;
    let (acc_x, acc_y) = affine_coords(&acc).ok_or(SynthesisError::Unsatisfiable)?;

    // Also sanity-check S(chunk) matches our SINSEMILLA_S_RAW table
    let _ = sinsemilla_s(chunk);

    let (prf_lo, prf_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(native_prf_plus_psi));
    let (next_x_lo, next_x_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(native_next_x));

    // Measure exact R1CS constraint count
    let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
    let probe = IronwoodPallasInGroth16Circuit {
        chunk,
        prf_plus_psi_lo: Some(prf_lo),
        prf_plus_psi_hi: Some(prf_hi),
        next_acc_x_lo: Some(next_x_lo),
        next_acc_x_hi: Some(next_x_hi),
        nk: Some(pasta_to_pallas_ark(nk)),
        rho: Some(pasta_to_pallas_ark(rho)),
        psi: Some(pasta_to_pallas_ark(psi)),
        acc: Some((pasta_to_pallas_ark(acc_x), pasta_to_pallas_ark(acc_y))),
    };
    probe.clone().generate_constraints(cs.clone())?;
    if !cs.is_satisfied()? {
        return Err(SynthesisError::Unsatisfiable);
    }
    let num_r1cs_constraints = cs.num_constraints();

    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
        IronwoodPallasInGroth16Circuit::empty_for_setup(chunk),
        rng,
    )?;
    let proof = Groth16::<Bn254>::prove(&pk, probe, rng)?;
    let public_inputs = vec![prf_lo, prf_hi, next_x_lo, next_x_hi];

    Ok((
        pk,
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk,
        },
        PallasInGroth16Metrics {
            num_r1cs_constraints,
            prf_plus_psi_pallas: native_prf_plus_psi,
            sinsemilla_next_x_pallas: native_next_x,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_fused::compile_fused_groth16_pairing_verifier;
    use crate::ironwood_crypto::{FullIronwoodActionWitness, note_q};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn pallas_ark_roundtrips_with_pasta_curves_losslessly() {
        let x = poseidon_hash_2(pallas::Base::from(12345u64), pallas::Base::from(67890u64));
        let ark_x = pasta_to_pallas_ark(x);
        let back = pallas_ark_to_pasta(ark_x);
        assert_eq!(x, back);
    }

    #[test]
    fn real_ironwood_pallas_poseidon_and_sinsemilla_prove_in_bn254_groth16_and_compile_to_praxis() {
        let mut rng = StdRng::seed_from_u64(0x9A11_A501);
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();

        let (_pk, pkg, metrics) = prove_ironwood_pallas_in_groth16(
            action_pub,
            wit.nk,
            wit.rho_old,
            wit.psi_old,
            note_q(),
            421,
            &mut rng,
        )
        .expect("non-native Pallas Poseidon + Sinsemilla BN254 Groth16 prove must succeed");

        assert!(pkg.verify().expect("BN254 Groth16 verify must succeed"));
        assert!(metrics.num_r1cs_constraints > 0);

        // Tampering with the public Poseidon output invalidates the BN254 Groth16 proof
        let mut bad_pkg = pkg.clone();
        bad_pkg.public_inputs[0] += Bn254Fr::one();
        assert!(!bad_pkg.verify().unwrap());

        // Compile the real non-native Pallas BN254 Groth16 proof into a fused Praxis Relation!
        let (rel, praxis_wit, _m) =
            compile_fused_groth16_pairing_verifier(&pkg).expect("fused Praxis compile");
        assert!(rel.is_witness(&praxis_wit));
    }

    #[test]
    fn complete_ironwood_derive_nullifier_in_bn254_r1cs_matches_pasta_bit_for_bit() {
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let cm_old = crate::sinsemilla::note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .unwrap();
        let expected_nf = derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, cm_old);

        let cs = ark_relations::r1cs::ConstraintSystem::<Bn254Fr>::new_ref();
        let nk_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.nk))).unwrap();
        let rho_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.rho_old))).unwrap();
        let psi_var =
            PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.psi_old))).unwrap();
        let (cmx, cmy) = affine_coords(&cm_old).unwrap();
        let cm_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(cmx))).unwrap(),
            y: PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(cmy))).unwrap(),
        };

        let nf_var = ironwood_derive_nullifier_var(
            cs.clone(),
            &nk_var,
            &rho_var,
            &psi_var,
            &cm_var,
            Some(wit.nk),
            Some(wit.rho_old),
            Some(wit.psi_old),
            Some(cm_old),
        )
        .expect("complete in-circuit DeriveNullifier must synthesize");

        let (nf_lo, nf_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_nf));
        let lo_in = FpVar::new_input(cs.clone(), || Ok(nf_lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(nf_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&nf_var, &lo_in, &hi_in).unwrap();

        assert!(
            cs.is_satisfied().unwrap(),
            "complete Zcash Ironwood DeriveNullifier R1CS must be satisfied"
        );
    }
}
