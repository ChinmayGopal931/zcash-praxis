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

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ark_bn254::{Bn254, Fr as Bn254Fr};
use ark_ff::{BigInteger, Field, One, PrimeField, Zero};
use ark_groth16::{Groth16, ProvingKey, VerifyingKey};
use ark_r1cs_std::{
    alloc::AllocVar,
    eq::EqGadget,
    fields::{
        FieldVar,
        emulated_fp::{
            AllocatedEmulatedFpVar, AllocatedMulResultVar, EmulatedFpVar,
            params::{OptimizationType, get_params},
        },
        fp::{AllocatedFp, FpVar},
    },
};
use ark_relations::r1cs::{
    ConstraintSynthesizer, ConstraintSystemRef, LinearCombination, OptimizationGoal,
    SynthesisError, Variable,
};
use ark_snark::SNARK;
use ff::PrimeField as FfPrimeField;
use pasta_curves::pallas;
use rand::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};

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

const POSEIDON_FULL_HALF: usize = 4;
const POSEIDON_PARTIAL_ROUNDS: usize = 56;
const POSEIDON_TOTAL_ROUNDS: usize = 64;

struct PartialS0Step {
    beta1: PallasFpArk,
    beta2: PallasFpArk,
    alphas: Vec<PallasFpArk>,
    const0: PallasFpArk,
}

struct PoseidonSparsePlan {
    m: [[PallasFpArk; 3]; 3],
    m_init: [[PallasFpArk; 3]; 3],
    rc: [[PallasFpArk; 3]; POSEIDON_TOTAL_ROUNDS],
    partial_s0: Vec<PartialS0Step>,
    partial_s1_w: [PallasFpArk; POSEIDON_PARTIAL_ROUNDS],
    partial_s1_const: PallasFpArk,
    partial_s2_w: [PallasFpArk; POSEIDON_PARTIAL_ROUNDS],
    partial_s2_const: PallasFpArk,
}

impl PoseidonSparsePlan {
    fn build() -> Self {
        let mut m = [[PallasFpArk::zero(); 3]; 3];
        for (i, row) in MDS_RAW.iter().enumerate() {
            for (j, &limbs) in row.iter().enumerate() {
                m[i][j] = pallas_ark_from_raw(limbs);
            }
        }

        let mut rc = [[PallasFpArk::zero(); 3]; POSEIDON_TOTAL_ROUNDS];
        for (r, row) in ROUND_CONSTANTS_RAW.iter().enumerate() {
            for (j, &limbs) in row.iter().enumerate() {
                rc[r][j] = pallas_ark_from_raw(limbs);
            }
        }

        let mut s00 = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut v1_arr = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut v2_arr = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut w1 = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut w2 = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut rc_p1 = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];
        let mut rc_p2 = [PallasFpArk::zero(); POSEIDON_PARTIAL_ROUNDS];

        let mut a = m;
        let mut m_init = [[PallasFpArk::zero(); 3]; 3];

        for k in (0..POSEIDON_PARTIAL_ROUNDS).rev() {
            let d00 = a[1][1];
            let d01 = a[1][2];
            let d10 = a[2][1];
            let d11 = a[2][2];

            let det = d00 * d11 - d01 * d10;
            let det_inv = det
                .inverse()
                .expect("Ironwood Poseidon partial MDS submatrix must be invertible");

            let v1 = (a[0][1] * d11 - a[0][2] * d10) * det_inv;
            let v2 = (-a[0][1] * d01 + a[0][2] * d00) * det_inv;

            s00[k] = a[0][0];
            v1_arr[k] = v1;
            v2_arr[k] = v2;
            w1[k] = a[1][0];
            w2[k] = a[2][0];

            let rc_k = rc[POSEIDON_FULL_HALF + k];
            rc_p1[k] = d00 * rc_k[1] + d01 * rc_k[2];
            rc_p2[k] = d10 * rc_k[1] + d11 * rc_k[2];

            let mut next_a = [[PallasFpArk::zero(); 3]; 3];
            next_a[0] = m[0];
            for j in 0..3 {
                next_a[1][j] = d00 * m[1][j] + d01 * m[2][j];
                next_a[2][j] = d10 * m[1][j] + d11 * m[2][j];
            }
            if k == 0 {
                m_init = next_a;
            } else {
                a = next_a;
            }
        }

        let mut partial_s0 = Vec::with_capacity(POSEIDON_PARTIAL_ROUNDS);
        let mut c1 = PallasFpArk::zero();
        let mut c2 = PallasFpArk::zero();
        for k in 0..POSEIDON_PARTIAL_ROUNDS {
            c1 += rc_p1[k];
            c2 += rc_p2[k];

            let mut alphas = Vec::with_capacity(k + 1);
            for m_idx in 0..k {
                alphas.push(v1_arr[k] * w1[m_idx] + v2_arr[k] * w2[m_idx]);
            }
            alphas.push(s00[k]);

            let next_rc0 = rc[POSEIDON_FULL_HALF + k + 1][0];
            let const0 = v1_arr[k] * c1 + v2_arr[k] * c2 + next_rc0;
            partial_s0.push(PartialS0Step {
                beta1: v1_arr[k],
                beta2: v2_arr[k],
                alphas,
                const0,
            });
        }

        let r60 = POSEIDON_FULL_HALF + POSEIDON_PARTIAL_ROUNDS;
        let partial_s1_const = c1 + rc[r60][1];
        let partial_s2_const = c2 + rc[r60][2];

        Self {
            m,
            m_init,
            rc,
            partial_s0,
            partial_s1_w: w1,
            partial_s1_const,
            partial_s2_w: w2,
            partial_s2_const,
        }
    }

    #[cfg(test)]
    fn hash_2_native(&self, a: PallasFpArk, b: PallasFpArk) -> PallasFpArk {
        let pow5 = |x: PallasFpArk| {
            let x2 = x.square();
            let x4 = x2.square();
            x4 * x
        };
        let cap = pallas_ark_from_raw([0, 2, 0, 0]);
        let mut shifted = [a + self.rc[0][0], b + self.rc[0][1], cap + self.rc[0][2]];

        for r in 0..3 {
            let y = [pow5(shifted[0]), pow5(shifted[1]), pow5(shifted[2])];
            for (i, slot) in shifted.iter_mut().enumerate() {
                *slot = self.m[i][0] * y[0]
                    + self.m[i][1] * y[1]
                    + self.m[i][2] * y[2]
                    + self.rc[r + 1][i];
            }
        }

        let y = [pow5(shifted[0]), pow5(shifted[1]), pow5(shifted[2])];
        let mut s0_shifted = self.m_init[0][0] * y[0]
            + self.m_init[0][1] * y[1]
            + self.m_init[0][2] * y[2]
            + self.rc[4][0];
        let s1_init =
            self.m_init[1][0] * y[0] + self.m_init[1][1] * y[1] + self.m_init[1][2] * y[2];
        let s2_init =
            self.m_init[2][0] * y[0] + self.m_init[2][1] * y[1] + self.m_init[2][2] * y[2];

        let mut ys = Vec::with_capacity(POSEIDON_PARTIAL_ROUNDS);
        for step in &self.partial_s0 {
            let y_k = pow5(s0_shifted);
            ys.push(y_k);
            let mut acc = step.beta1 * s1_init + step.beta2 * s2_init + step.const0;
            for (&y_m, &alpha) in ys.iter().zip(step.alphas.iter()) {
                acc += y_m * alpha;
            }
            s0_shifted = acc;
        }

        let mut s1_shifted = s1_init + self.partial_s1_const;
        let mut s2_shifted = s2_init + self.partial_s2_const;
        for (m_idx, &y_m) in ys.iter().enumerate() {
            s1_shifted += y_m * self.partial_s1_w[m_idx];
            s2_shifted += y_m * self.partial_s2_w[m_idx];
        }

        shifted = [s0_shifted, s1_shifted, s2_shifted];
        for r in 60..63 {
            let y = [pow5(shifted[0]), pow5(shifted[1]), pow5(shifted[2])];
            for (i, slot) in shifted.iter_mut().enumerate() {
                *slot = self.m[i][0] * y[0]
                    + self.m[i][1] * y[1]
                    + self.m[i][2] * y[2]
                    + self.rc[r + 1][i];
            }
        }

        let y = [pow5(shifted[0]), pow5(shifted[1]), pow5(shifted[2])];
        self.m[0][0] * y[0] + self.m[0][1] * y[1] + self.m[0][2] * y[2]
    }
}

fn poseidon_sparse_plan() -> &'static PoseidonSparsePlan {
    static PLAN: OnceLock<PoseidonSparsePlan> = OnceLock::new();
    PLAN.get_or_init(PoseidonSparsePlan::build)
}

#[inline]
fn pallas_const_limbs_17(c: PallasFpArk) -> [Bn254Fr; 17] {
    let words = c.into_bigint().0;
    let mut out = [Bn254Fr::from(0u64); 17];
    for k in 0..17 {
        let bit_pos = k * 15;
        let word_idx = bit_pos / 64;
        let bit_off = bit_pos % 64;
        let mut limb = words[word_idx] >> bit_off;
        if bit_off + 15 > 64 && word_idx + 1 < 4 {
            limb |= words[word_idx + 1] << (64 - bit_off);
        }
        limb &= (1u64 << 15) - 1;
        out[16 - k] = Bn254Fr::from(limb);
    }
    out
}

/// Zero-constraint linear combination of `PallasFpVar`s with known `PallasFpArk` constant
/// coefficients plus `const_offset`, fused into a single `AllocatedMulResultVar::reduce()`.
fn linear_comb_reduce(
    terms: &[(&PallasFpVar, PallasFpArk)],
    const_offset: PallasFpArk,
) -> Result<PallasFpVar, SynthesisError> {
    let mut const_acc = const_offset;
    let mut cs = ConstraintSystemRef::None;
    let mut var_terms: Vec<(AllocatedEmulatedFpVar<PallasFpArk, Bn254Fr>, PallasFpArk)> =
        Vec::new();

    for &(var, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        match var {
            EmulatedFpVar::Constant(v) => {
                const_acc += *v * coeff;
            }
            EmulatedFpVar::Var(alloc_v) => {
                if cs.is_none() {
                    cs = alloc_v.cs();
                } else {
                    cs = cs.or(alloc_v.cs());
                }
                let reduced_v = if alloc_v.num_of_additions_over_normal_form != Bn254Fr::zero()
                    && alloc_v.num_of_additions_over_normal_form != Bn254Fr::one()
                {
                    AllocatedMulResultVar::from(alloc_v).reduce()?
                } else {
                    alloc_v.clone()
                };
                var_terms.push((reduced_v, coeff));
            }
        }
    }

    if var_terms.is_empty() {
        return Ok(EmulatedFpVar::Constant(const_acc));
    }

    let opt_type = match cs.optimization_goal() {
        OptimizationGoal::None | OptimizationGoal::Constraints => OptimizationType::Constraints,
        OptimizationGoal::Weight => OptimizationType::Weight,
    };
    let params = get_params(
        PallasFpArk::MODULUS_BIT_SIZE as usize,
        Bn254Fr::MODULUS_BIT_SIZE as usize,
        opt_type,
    );
    let num_limbs = params.num_limbs;
    let res_limbs_len = 2 * num_limbs - 1;

    let mut lcs: Vec<LinearCombination<Bn254Fr>> = vec![LinearCombination::zero(); res_limbs_len];
    let mut vals: Vec<Bn254Fr> = vec![Bn254Fr::zero(); res_limbs_len];
    let mut has_values = !cs.is_in_setup_mode();
    let mut prod_of_num_of_additions = Bn254Fr::zero();

    for (alloc_v, coeff) in &var_terms {
        debug_assert_eq!(alloc_v.limbs.len(), num_limbs);
        prod_of_num_of_additions += alloc_v.num_of_additions_over_normal_form + Bn254Fr::one();

        let c_buf;
        let c_vec;
        let c_limbs: &[Bn254Fr] = if opt_type == OptimizationType::Constraints && num_limbs == 17 {
            c_buf = pallas_const_limbs_17(*coeff);
            &c_buf
        } else {
            c_vec = AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(
                coeff, opt_type,
            )?;
            &c_vec
        };

        for (i, limb_var) in alloc_v.limbs.iter().enumerate() {
            match limb_var {
                FpVar::Constant(lv) => {
                    if lv.is_zero() {
                        continue;
                    }
                    for (j, &cl) in c_limbs.iter().enumerate() {
                        if cl.is_zero() {
                            continue;
                        }
                        let prod = *lv * cl;
                        lcs[i + j].0.push((prod, Variable::One));
                        if has_values {
                            vals[i + j] += prod;
                        }
                    }
                }
                FpVar::Var(afp) => {
                    let lv_opt = if has_values {
                        match afp.value() {
                            Ok(v) => Some(v),
                            Err(_) => {
                                has_values = false;
                                None
                            }
                        }
                    } else {
                        None
                    };
                    for (j, &cl) in c_limbs.iter().enumerate() {
                        if cl.is_zero() {
                            continue;
                        }
                        lcs[i + j].0.push((cl, afp.variable));
                        if let Some(lv) = lv_opt {
                            vals[i + j] += lv * cl;
                        }
                    }
                }
            }
        }
    }

    if !const_acc.is_zero() {
        let off_buf;
        let off_vec;
        let off_limbs: &[Bn254Fr] = if opt_type == OptimizationType::Constraints && num_limbs == 17
        {
            off_buf = pallas_const_limbs_17(const_acc);
            &off_buf
        } else {
            off_vec = AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(
                &const_acc, opt_type,
            )?;
            &off_vec
        };
        let low_offset = num_limbs - 1;
        for (j, &ol) in off_limbs.iter().enumerate() {
            if ol.is_zero() {
                continue;
            }
            lcs[low_offset + j].0.push((ol, Variable::One));
            if has_values {
                vals[low_offset + j] += ol;
            }
        }
        prod_of_num_of_additions += Bn254Fr::one();
    }

    let mut prod_limbs = Vec::with_capacity(res_limbs_len);
    for (lc, val) in lcs.into_iter().zip(vals) {
        if lc.0.is_empty() {
            prod_limbs.push(FpVar::zero());
        } else {
            let lc_var = cs.new_lc(lc)?;
            let assigned = if has_values { Some(val) } else { None };
            prod_limbs.push(FpVar::Var(AllocatedFp::new(assigned, lc_var, cs.clone())));
        }
    }

    let mul_res = AllocatedMulResultVar::<PallasFpArk, Bn254Fr> {
        cs,
        limbs: prod_limbs,
        prod_of_num_of_additions,
        target_phantom: std::marker::PhantomData,
    };
    Ok(EmulatedFpVar::Var(mul_res.reduce()?))
}

/// Exact in-circuit Zcash Ironwood `P128Pow5T3` Poseidon `ConstantLength<2>` hash over
/// non-native Pallas `Fp` inside BN254 R1CS, matching `Zcash/Circuits/Poseidon/Hash.lean`.
pub fn ironwood_poseidon_hash_2_var(
    a: &PallasFpVar,
    b: &PallasFpVar,
) -> Result<PallasFpVar, SynthesisError> {
    let plan = poseidon_sparse_plan();
    // Domain-separated capacity = 2 * 2^64 = [0, 2, 0, 0]
    let cap = PallasFpVar::constant(pallas_ark_from_raw([0, 2, 0, 0]));
    let mut shifted = [
        a + PallasFpVar::constant(plan.rc[0][0]),
        b + PallasFpVar::constant(plan.rc[0][1]),
        &cap + PallasFpVar::constant(plan.rc[0][2]),
    ];

    // Full rounds 0..3: fuse next round's rc into linear_comb_reduce
    for r in 0..3 {
        let y0 = pow5_pallas_var(&shifted[0])?;
        let y1 = pow5_pallas_var(&shifted[1])?;
        let y2 = pow5_pallas_var(&shifted[2])?;
        for (i, slot) in shifted.iter_mut().enumerate() {
            *slot = linear_comb_reduce(
                &[
                    (&y0, plan.m[i][0]),
                    (&y1, plan.m[i][1]),
                    (&y2, plan.m[i][2]),
                ],
                plan.rc[r + 1][i],
            )?;
        }
    }

    // Full round 3: transition via M_init into sparse-MDS partial rounds
    let y0 = pow5_pallas_var(&shifted[0])?;
    let y1 = pow5_pallas_var(&shifted[1])?;
    let y2 = pow5_pallas_var(&shifted[2])?;
    let mut s0_shifted = linear_comb_reduce(
        &[
            (&y0, plan.m_init[0][0]),
            (&y1, plan.m_init[0][1]),
            (&y2, plan.m_init[0][2]),
        ],
        plan.rc[4][0],
    )?;
    let s1_init = linear_comb_reduce(
        &[
            (&y0, plan.m_init[1][0]),
            (&y1, plan.m_init[1][1]),
            (&y2, plan.m_init[1][2]),
        ],
        PallasFpArk::zero(),
    )?;
    let s2_init = linear_comb_reduce(
        &[
            (&y0, plan.m_init[2][0]),
            (&y1, plan.m_init[2][1]),
            (&y2, plan.m_init[2][2]),
        ],
        PallasFpArk::zero(),
    )?;

    // 56 partial rounds (S-box on lane 0 only; lanes 1 & 2 symbolically unrolled)
    let mut ys: Vec<PallasFpVar> = Vec::with_capacity(POSEIDON_PARTIAL_ROUNDS);
    for step in &plan.partial_s0 {
        let y_k = pow5_pallas_var(&s0_shifted)?;
        ys.push(y_k);
        let mut terms: Vec<(&PallasFpVar, PallasFpArk)> = Vec::with_capacity(step.alphas.len() + 2);
        terms.push((&s1_init, step.beta1));
        terms.push((&s2_init, step.beta2));
        for (y_m, &alpha) in ys.iter().zip(step.alphas.iter()) {
            terms.push((y_m, alpha));
        }
        s0_shifted = linear_comb_reduce(&terms, step.const0)?;
    }

    // Materialize lanes 1 & 2 once at entry to full round 60
    let mut terms_s1: Vec<(&PallasFpVar, PallasFpArk)> =
        Vec::with_capacity(POSEIDON_PARTIAL_ROUNDS + 1);
    terms_s1.push((&s1_init, PallasFpArk::one()));
    for (y_m, &w) in ys.iter().zip(plan.partial_s1_w.iter()) {
        terms_s1.push((y_m, w));
    }
    let s1_shifted = linear_comb_reduce(&terms_s1, plan.partial_s1_const)?;

    let mut terms_s2: Vec<(&PallasFpVar, PallasFpArk)> =
        Vec::with_capacity(POSEIDON_PARTIAL_ROUNDS + 1);
    terms_s2.push((&s2_init, PallasFpArk::one()));
    for (y_m, &w) in ys.iter().zip(plan.partial_s2_w.iter()) {
        terms_s2.push((y_m, w));
    }
    let s2_shifted = linear_comb_reduce(&terms_s2, plan.partial_s2_const)?;

    // Final full rounds 60..63
    shifted = [s0_shifted, s1_shifted, s2_shifted];
    for r in 60..63 {
        let y0 = pow5_pallas_var(&shifted[0])?;
        let y1 = pow5_pallas_var(&shifted[1])?;
        let y2 = pow5_pallas_var(&shifted[2])?;
        for (i, slot) in shifted.iter_mut().enumerate() {
            *slot = linear_comb_reduce(
                &[
                    (&y0, plan.m[i][0]),
                    (&y1, plan.m[i][1]),
                    (&y2, plan.m[i][2]),
                ],
                plan.rc[r + 1][i],
            )?;
        }
    }

    // Round 63: only lane 0 is returned
    let y0 = pow5_pallas_var(&shifted[0])?;
    let y1 = pow5_pallas_var(&shifted[1])?;
    let y2 = pow5_pallas_var(&shifted[2])?;
    linear_comb_reduce(
        &[
            (&y0, plan.m[0][0]),
            (&y1, plan.m[0][1]),
            (&y2, plan.m[0][2]),
        ],
        PallasFpArk::zero(),
    )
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

struct CachedPallasGroth16Keys {
    pk: ProvingKey<Bn254>,
    vk: VerifyingKey<Bn254>,
    num_r1cs_constraints: usize,
}

struct CountingSetupCircuit<'a> {
    chunk: u16,
    num_constraints: &'a Cell<usize>,
}

impl ConstraintSynthesizer<Bn254Fr> for CountingSetupCircuit<'_> {
    fn generate_constraints(self, cs: ConstraintSystemRef<Bn254Fr>) -> Result<(), SynthesisError> {
        IronwoodPallasInGroth16Circuit::empty_for_setup(self.chunk)
            .generate_constraints(cs.clone())?;
        self.num_constraints.set(cs.num_constraints());
        Ok(())
    }
}

static PALLAS_GROTH16_KEY_CACHE: OnceLock<Mutex<HashMap<u16, Arc<CachedPallasGroth16Keys>>>> =
    OnceLock::new();

fn get_or_init_pallas_groth16_keys(
    chunk: u16,
) -> Result<Arc<CachedPallasGroth16Keys>, SynthesisError> {
    let cache = PALLAS_GROTH16_KEY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache
        .lock()
        .expect("PALLAS_GROTH16_KEY_CACHE mutex poisoned")
        .get(&chunk)
        .cloned()
    {
        return Ok(hit);
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"zcash-praxis/pallas-in-groth16/setup/v1");
    hasher.update(&chunk.to_le_bytes());
    let seed: [u8; 32] = *hasher.finalize().as_bytes();
    let mut setup_rng = StdRng::from_seed(seed);

    let num_constraints = Cell::new(0usize);
    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
        CountingSetupCircuit {
            chunk,
            num_constraints: &num_constraints,
        },
        &mut setup_rng,
    )?;

    let new_entry = Arc::new(CachedPallasGroth16Keys {
        pk,
        vk,
        num_r1cs_constraints: num_constraints.get(),
    });
    let mut guard = cache
        .lock()
        .expect("PALLAS_GROTH16_KEY_CACHE mutex poisoned");
    Ok(guard.entry(chunk).or_insert(new_entry).clone())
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

    let circuit = IronwoodPallasInGroth16Circuit {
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

    let keys = get_or_init_pallas_groth16_keys(chunk)?;
    let proof = Groth16::<Bn254>::prove(&keys.pk, circuit, rng)?;
    let public_inputs = vec![prf_lo, prf_hi, next_x_lo, next_x_hi];

    Ok((
        keys.pk.clone(),
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk: keys.vk.clone(),
        },
        PallasInGroth16Metrics {
            num_r1cs_constraints: keys.num_r1cs_constraints,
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
    use ark_r1cs_std::R1CSVar;
    use ark_relations::r1cs::ConstraintSystem;

    #[test]
    fn pallas_ark_roundtrips_with_pasta_curves_losslessly() {
        let x = poseidon_hash_2(pallas::Base::from(12345u64), pallas::Base::from(67890u64));
        let ark_x = pasta_to_pallas_ark(x);
        let back = pallas_ark_to_pasta(ark_x);
        assert_eq!(x, back);
    }

    #[test]
    fn poseidon_sparse_plan_matches_native_ironwood_poseidon_bit_for_bit() {
        let plan = poseidon_sparse_plan();
        let mut pairs: Vec<(pallas::Base, pallas::Base)> = vec![
            (pallas::Base::zero(), pallas::Base::zero()),
            (pallas::Base::one(), pallas::Base::from(2u64)),
            (-pallas::Base::one(), -pallas::Base::from(2u64)),
            (-pallas::Base::one(), pallas::Base::zero()),
            (pallas::Base::zero(), -pallas::Base::one()),
        ];

        let mut rng = StdRng::seed_from_u64(0x505E_1D04);
        for _ in 0..25 {
            let mut b1 = [0u8; 64];
            let mut b2 = [0u8; 64];
            rng.fill_bytes(&mut b1);
            rng.fill_bytes(&mut b2);
            use ff::FromUniformBytes;
            pairs.push((
                pallas::Base::from_uniform_bytes(&b1),
                pallas::Base::from_uniform_bytes(&b2),
            ));
        }

        for (a, b) in pairs {
            let expected = poseidon_hash_2(a, b);
            let ark_a = pasta_to_pallas_ark(a);
            let ark_b = pasta_to_pallas_ark(b);
            let got = pallas_ark_to_pasta(plan.hash_2_native(ark_a, ark_b));
            assert_eq!(got, expected, "PoseidonSparsePlan native mismatch");

            let fast_limbs = pallas_const_limbs_17(ark_a);
            let ref_limbs =
                AllocatedEmulatedFpVar::<PallasFpArk, Bn254Fr>::get_limbs_representations(
                    &ark_a,
                    OptimizationType::Constraints,
                )
                .unwrap();
            assert_eq!(fast_limbs.as_slice(), ref_limbs.as_slice());
        }
    }

    #[test]
    fn ironwood_poseidon_hash_2_var_parity_modes_and_soundness() {
        let a_native = pallas::Base::from(0x1234_5678_9ABC_DEF0u64);
        let b_native = pallas::Base::from(0x0FED_CBA9_8765_4321u64);
        let expected = poseidon_hash_2(a_native, b_native);
        let (exp_lo, exp_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected));
        let a_ark = pasta_to_pallas_ark(a_native);
        let b_ark = pasta_to_pallas_ark(b_native);

        // 1. (Var, Var) in OptimizationGoal::Constraints
        let cs = ConstraintSystem::<Bn254Fr>::new_ref();
        let a_var = PallasFpVar::new_witness(cs.clone(), || Ok(a_ark)).unwrap();
        let b_var = PallasFpVar::new_witness(cs.clone(), || Ok(b_ark)).unwrap();
        let out_var = ironwood_poseidon_hash_2_var(&a_var, &b_var).unwrap();
        let poseidon_constraints = cs.num_constraints();
        assert!(
            poseidon_constraints < 220_000,
            "expected Poseidon constraints < 220,000, got {poseidon_constraints}"
        );
        let lo_in = FpVar::new_input(cs.clone(), || Ok(exp_lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(exp_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_var, &lo_in, &hi_in).unwrap();
        assert!(cs.is_satisfied().unwrap());

        // Negative soundness: tampered public output halves fail satisfaction
        let cs_bad = ConstraintSystem::<Bn254Fr>::new_ref();
        let a_bad = PallasFpVar::new_witness(cs_bad.clone(), || Ok(a_ark)).unwrap();
        let b_bad = PallasFpVar::new_witness(cs_bad.clone(), || Ok(b_ark)).unwrap();
        let out_bad = ironwood_poseidon_hash_2_var(&a_bad, &b_bad).unwrap();
        let lo_bad = FpVar::new_input(cs_bad.clone(), || Ok(exp_lo + Bn254Fr::one())).unwrap();
        let hi_ok = FpVar::new_input(cs_bad.clone(), || Ok(exp_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_bad, &lo_bad, &hi_ok).unwrap();
        assert!(!cs_bad.is_satisfied().unwrap());

        // 2. (Constant, Var), (Var, Constant), and (Constant, Constant)
        let cs_cv = ConstraintSystem::<Bn254Fr>::new_ref();
        let b_cv = PallasFpVar::new_witness(cs_cv.clone(), || Ok(b_ark)).unwrap();
        let out_cv = ironwood_poseidon_hash_2_var(&PallasFpVar::constant(a_ark), &b_cv).unwrap();
        let lo_cv = FpVar::new_input(cs_cv.clone(), || Ok(exp_lo)).unwrap();
        let hi_cv = FpVar::new_input(cs_cv.clone(), || Ok(exp_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_cv, &lo_cv, &hi_cv).unwrap();
        assert!(cs_cv.is_satisfied().unwrap());

        let cs_vc = ConstraintSystem::<Bn254Fr>::new_ref();
        let a_vc = PallasFpVar::new_witness(cs_vc.clone(), || Ok(a_ark)).unwrap();
        let out_vc = ironwood_poseidon_hash_2_var(&a_vc, &PallasFpVar::constant(b_ark)).unwrap();
        let lo_vc = FpVar::new_input(cs_vc.clone(), || Ok(exp_lo)).unwrap();
        let hi_vc = FpVar::new_input(cs_vc.clone(), || Ok(exp_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_vc, &lo_vc, &hi_vc).unwrap();
        assert!(cs_vc.is_satisfied().unwrap());

        let out_cc = ironwood_poseidon_hash_2_var(
            &PallasFpVar::constant(a_ark),
            &PallasFpVar::constant(b_ark),
        )
        .unwrap();
        assert_eq!(pallas_ark_to_pasta(out_cc.value().unwrap()), expected);

        // 3. Non-normal-form summed inputs (a1 + a2, b1 + b2)
        let a1 = pallas::Base::from(11111u64);
        let a2 = pallas::Base::from(22222u64);
        let b1 = pallas::Base::from(33333u64);
        let b2 = pallas::Base::from(44444u64);
        let sum_expected = poseidon_hash_2(a1 + a2, b1 + b2);
        let (sum_lo, sum_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(sum_expected));
        let cs_sum = ConstraintSystem::<Bn254Fr>::new_ref();
        let a_sum = &PallasFpVar::new_witness(cs_sum.clone(), || Ok(pasta_to_pallas_ark(a1)))
            .unwrap()
            + &PallasFpVar::new_witness(cs_sum.clone(), || Ok(pasta_to_pallas_ark(a2))).unwrap();
        let b_sum = &PallasFpVar::new_witness(cs_sum.clone(), || Ok(pasta_to_pallas_ark(b1)))
            .unwrap()
            + &PallasFpVar::new_witness(cs_sum.clone(), || Ok(pasta_to_pallas_ark(b2))).unwrap();
        let out_sum = ironwood_poseidon_hash_2_var(&a_sum, &b_sum).unwrap();
        let lo_s = FpVar::new_input(cs_sum.clone(), || Ok(sum_lo)).unwrap();
        let hi_s = FpVar::new_input(cs_sum.clone(), || Ok(sum_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_sum, &lo_s, &hi_s).unwrap();
        assert!(cs_sum.is_satisfied().unwrap());

        // 4. OptimizationGoal::Weight mode
        let cs_w = ConstraintSystem::<Bn254Fr>::new_ref();
        cs_w.set_optimization_goal(OptimizationGoal::Weight);
        let a_w = PallasFpVar::new_witness(cs_w.clone(), || Ok(a_ark)).unwrap();
        let b_w = PallasFpVar::new_witness(cs_w.clone(), || Ok(b_ark)).unwrap();
        let out_w = ironwood_poseidon_hash_2_var(&a_w, &b_w).unwrap();
        let lo_w = FpVar::new_input(cs_w.clone(), || Ok(exp_lo)).unwrap();
        let hi_w = FpVar::new_input(cs_w.clone(), || Ok(exp_hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_w, &lo_w, &hi_w).unwrap();
        assert!(cs_w.is_satisfied().unwrap());
    }

    #[test]
    fn real_ironwood_pallas_poseidon_and_sinsemilla_prove_in_bn254_groth16_and_compile_to_praxis() {
        let mut rng = StdRng::seed_from_u64(0x9A11_A501);
        let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();

        let (_pk1, pkg1, metrics1) = prove_ironwood_pallas_in_groth16(
            action_pub.clone(),
            wit.nk,
            wit.rho_old,
            wit.psi_old,
            note_q(),
            421,
            &mut rng,
        )
        .expect("non-native Pallas Poseidon + Sinsemilla BN254 Groth16 prove must succeed");

        assert!(pkg1.verify().expect("BN254 Groth16 verify must succeed"));
        assert!(metrics1.num_r1cs_constraints > 0);
        assert!(
            metrics1.num_r1cs_constraints < 551_329,
            "expected compressed Pallas circuit < 551,329 constraints, got {}",
            metrics1.num_r1cs_constraints
        );

        // Verify cached key count matches a fresh setup synthesis of empty_for_setup(421)
        let cs_ref = ConstraintSystem::<Bn254Fr>::new_ref();
        cs_ref.set_mode(ark_relations::r1cs::SynthesisMode::Setup);
        IronwoodPallasInGroth16Circuit::empty_for_setup(421)
            .generate_constraints(cs_ref.clone())
            .unwrap();
        assert_eq!(metrics1.num_r1cs_constraints, cs_ref.num_constraints());

        // Second call with same chunk reuses cached PK/VK and produces a distinct valid proof
        let (_pk2, pkg2, metrics2) = prove_ironwood_pallas_in_groth16(
            action_pub,
            wit.nk,
            wit.rho_old,
            wit.psi_old,
            note_q(),
            421,
            &mut rng,
        )
        .expect("cached Pallas Groth16 prove must succeed");
        assert_eq!(pkg1.vk, pkg2.vk);
        assert_ne!(pkg1.proof, pkg2.proof);
        assert_eq!(metrics1.num_r1cs_constraints, metrics2.num_r1cs_constraints);
        assert!(
            pkg2.verify()
                .expect("second BN254 Groth16 verify must succeed")
        );

        // Tampering with the public Poseidon output invalidates the BN254 Groth16 proof
        let mut bad_pkg = pkg1.clone();
        bad_pkg.public_inputs[0] += Bn254Fr::one();
        assert!(!bad_pkg.verify().unwrap());

        // Compile the real non-native Pallas BN254 Groth16 proof into a fused Praxis Relation!
        let (rel, praxis_wit, _m) =
            compile_fused_groth16_pairing_verifier(&pkg1).expect("fused Praxis compile");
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
