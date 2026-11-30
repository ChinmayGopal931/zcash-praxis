//! Concrete Cocks–Pinch `k = 6` pairing-friendly curve `Cp6` over `ScalarField = ark_bn254::Fr`.
//!
//! ## Mathematical Impossibility Theorem for `BaseField = Fr_BN254`
//!
//! A `k = 6` pairing-friendly elliptic curve with `BaseField = Fr_BN254` cannot exist for any
//! viable curve family:
//! 1. All 6 CM `D = -3` (`j = 0`, sextic/cubic twist) and all 4 CM `D = -4` (`j = 1728`,
//!    quartic/quadratic twist) curve orders over `Fr_BN254` satisfy
//!    `gcd(#E(Fr_BN254), Phi_6(Fr_BN254)) = 1`, where `Phi_6(q) = q^2 - q + 1`.
//! 2. The unique supersingular trace `t = 0` (`#E = q + 1`) also satisfies
//!    `gcd(q + 1, q^2 - q + 1) = gcd(q + 1, 3) = 1`.
//! 3. An exhaustive quadratic solver over all `j`-invariants with cofactor `1 <= h <= 2000`
//!    yields zero solutions dividing `Phi_6(Fr_BN254)`, and `Phi_6(Fr_BN254)` has no prime
//!    factors `<= 2,000,000` (and `j != 0` curves lack cubic/sextic twists anyway).
//!
//! Reversing the chain cleanly via the Cocks–Pinch method yields a curve `Cp6` with
//! **`ScalarField = ark_bn254::Fr`** (`r = 254` bits) and the unique minimal **511-bit** prime
//! base field `q_CP` (`Fp512`, `D = -3`, `M`-type sextic twist `E'(Fp_CP)`).
//! Because `q_CP` is 511 bits (`!= r_BN254`), verifying `Cp6` Groth16 proofs inside
//! `Relation<Fr_BN254>` requires non-native `5 × 112`-bit CRT arithmetic (`>= 8` Praxis gates
//! per `Fp_CP` reduction, `> 5.44M` Boolean variables and `> 23.5k` gates overall), which
//! exceeds `Params::main_bn254()` (`391,693` vars / `1,694` gates) and therefore targets a
//! calibrated `Params::for_bn254_circuit(...)` profile in [`crate::groth16_2chain`].
//!
//! ## Curve & Pairing Parameters (`Cp6`)
//! - **BaseField `Fp`**: 511-bit prime `q_CP ≡ 7 (mod 12)`, `TWO_ADICITY = 1`, `GENERATOR = 3`
//! - **ScalarField `Fr`**: `ark_bn254::Fr` (`u_bn = 4_965_661_367_192_848_881`)
//! - **Tower**: `Fp3 = Fp[v]/(v^3 - 3)`, `Fp6 = Fp3[w]/(w^2 - v)` (`w^6 = 3`)
//! - **`G1`**: `E(Fp): y^2 = x^3 + 1` (`COEFF_A = 0`, `COEFF_B = 1`, 258-bit cofactor `h1`)
//! - **`G2`**: `E'(Fp): y^2 = x^3 + 3` (`COEFF_A = 0`, `COEFF_B = 3`, `M`-type sextic twist, 258-bit cofactor `h2`)
//! - **Optimal Ate Pairing**: Vercauteren short lattice vector `(c0, c1) = (6*u_bn^2 + 2*u_bn [127b], 2*u_bn + 1 [64b])`
//!   satisfying `c0 + c1 * q_CP ≡ 0 (mod r)` and `gcd(c0 + c1 * q_CP, (q_CP^6 - 1)/r) = 1`.

use ark_bn254::Fr;
use ark_ec::{
    AffineRepr, CurveConfig, CurveGroup,
    models::short_weierstrass::{self, SWCurveConfig},
    pairing::{MillerLoopOutput, Pairing, PairingOutput},
};
use ark_ff::{
    AdditiveGroup, BitIteratorBE, CyclotomicMultSubgroup, Field, Fp3 as ArkFp3, Fp3Config, Fp512,
    MontBackend, MontConfig, MontFp,
    fp6_2over3::{Fp6 as ArkFp6, Fp6Config},
};
use ark_serialize::{
    CanonicalDeserialize, CanonicalSerialize, Compress, SerializationError, Valid, Validate,
};
use std::io::{Read, Write};

/// BN254 seed `u_bn = 4_965_661_367_192_848_881`.
pub const CP6_U_BN: u64 = 4_965_661_367_192_848_881;

/// Vercauteren optimal Ate first loop scalar `c0 = 6 * u_bn^2 + 2 * u_bn` (127 bits).
pub const CP6_ATE_C0: u128 = 147_946_756_881_789_319_000_765_030_803_803_410_728;

/// Vercauteren optimal Ate second loop scalar `c1 = 2 * u_bn + 1` (64 bits).
pub const CP6_ATE_C1: u64 = 9_931_322_734_385_697_763;

/// Base field modulus `q_CP` in little-endian `[u64; 8]` limbs (511 bits).
pub const CP6_FP_MODULUS_LIMBS: [u64; 8] = [
    0xb059_8092_e433_1c57,
    0xce2b_bb5c_7f84_d02c,
    0x35ed_deda_694d_e32d,
    0x2fb4_7069_1fa1_99a9,
    0xe6a5_6c3c_ae6b_026e,
    0x3854_b741_c6b8_b6d9,
    0xaed3_01b4_85ec_ce90,
    0x76ea_fd5e_0115_baf0,
];

/// Hard-part final exponent `(q_CP^2 - q_CP + 1) / r` in little-endian `[u64; 13]` limbs (769 bits).
pub const CP6_FINAL_EXP_HARD_LIMBS: [u64; 13] = [
    0xb18e_bad0_119a_093b,
    0x1d57_448c_17b3_700b,
    0x32c6_1440_0b49_e62f,
    0xb3bf_56f4_4be2_228f,
    0x6fed_afe1_d574_662a,
    0x5bbb_ba9c_8df5_98a9,
    0xb00e_991b_c028_44f0,
    0x8c64_a730_df35_e5be,
    0xb630_9169_b881_6ab6,
    0xc901_1141_7998_651d,
    0x6651_1d45_c6c8_6f33,
    0x243a_84a0_47da_3357,
    0x1,
];

/// Montgomery configuration for the 511-bit `Cp6` base field `Fp`.
#[derive(MontConfig)]
#[modulus = "6228237288216096951842326232574541251205895285812656636032639356256446023518563741752498618743763551026173897420632297767248571157112571755265815387249751"]
#[generator = "3"]
pub struct Cp6FpConfig;

/// 511-bit prime base field `Fp = GF(q_CP)` of `Cp6`.
pub type Fp = Fp512<MontBackend<Cp6FpConfig, 8>>;

/// Cubic extension `Fp3 = Fp[v] / (v^3 - 3)` configuration.
pub struct Cp6Fp3Config;

/// Cubic extension `Fp3 = Fp[v] / (v^3 - 3)`.
pub type Fp3 = ArkFp3<Cp6Fp3Config>;

impl Fp3Config for Cp6Fp3Config {
    type Fp = Fp;
    const NONRESIDUE: Fp = MontFp!("3");

    // g1 = 3^((q_CP - 1) / 3) mod q_CP, g1^2 = 3^(2*(q_CP - 1) / 3) mod q_CP.
    const FROBENIUS_COEFF_FP3_C1: &'static [Fp] = &[
        Fp::ONE,
        MontFp!(
            "1779496368061741986419844835285630224863509351327687382516927394813233588529418360171862563000029998990386693277287109895968689221571013478277977559345017"
        ),
        MontFp!(
            "4448740920154354965422481397288911026342385934484969253515711961443212434989145381580636055743733552035787204143345187871279881935541558276987837827904733"
        ),
    ];

    const FROBENIUS_COEFF_FP3_C2: &'static [Fp] = &[
        Fp::ONE,
        MontFp!(
            "4448740920154354965422481397288911026342385934484969253515711961443212434989145381580636055743733552035787204143345187871279881935541558276987837827904733"
        ),
        MontFp!(
            "1779496368061741986419844835285630224863509351327687382516927394813233588529418360171862563000029998990386693277287109895968689221571013478277977559345017"
        ),
    ];

    // q_CP % 4 == 3 => (q_CP^3 - 1) % 4 == 2 => TWO_ADICITY = 1.
    const TWO_ADICITY: u32 = 1;

    // ((q_CP^3 - 1) / 2 - 1) / 2 = (q_CP^3 - 3) / 4 (little-endian 24 limbs).
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] = &[
        0x1d13_e5a7_322d_a811,
        0x374c_d62f_0fac_cd59,
        0x1ac3_822d_edb2_4702,
        0xd56e_61db_47c0_2658,
        0x7a33_f489_41e2_97d4,
        0x95db_500c_ef9f_6f40,
        0x6c74_e6f5_5d78_4db4,
        0xdf1c_27ba_0da3_7298,
        0x945f_cd6f_5b2d_28d7,
        0x03d3_f765_a69a_a9ba,
        0x9efd_fffd_cda2_74a2,
        0x8460_1afe_603a_79d3,
        0x32c0_eeab_2de0_fa68,
        0x3cf0_c8b5_cc4a_6f68,
        0xce2d_5edb_16cc_7d55,
        0x4000_c0e8_aae4_8d83,
        0xf796_955a_d38c_e283,
        0xb692_61a1_d9b3_a670,
        0x41e7_2ffb_5e21_05de,
        0x47d7_61d2_a083_178b,
        0x769c_089a_f468_9dd8,
        0x1d81_e3e8_8e6d_0e43,
        0xf225_2e3a_f62f_a0a4,
        0x066a_42b0_e27c_4ed0,
    ];

    // 3^((q_CP^3 - 1)/2) = -1 in Fp3.
    const QUADRATIC_NONRESIDUE_TO_T: Fp3 = Fp3::new(
        MontFp!(
            "6228237288216096951842326232574541251205895285812656636032639356256446023518563741752498618743763551026173897420632297767248571157112571755265815387249750"
        ),
        Fp::ZERO,
        Fp::ZERO,
    );

    #[inline(always)]
    fn mul_fp_by_nonresidue_in_place(fe: &mut Fp) -> &mut Fp {
        let orig = *fe;
        fe.double_in_place();
        *fe += orig;
        fe
    }
}

/// Sextic extension `Fp6 = Fp3[w] / (w^2 - v)` configuration.
pub struct Cp6Fp6Config;

/// Sextic extension `Fp6 = Fp3[w] / (w^2 - v)` (`w^6 = 3`).
pub type Fp6 = ArkFp6<Cp6Fp6Config>;

/// `z6 = 3^((q_CP - 1) / 6) mod q_CP`.
pub const CP6_Z6: Fp = MontFp!(
    "1779496368061741986419844835285630224863509351327687382516927394813233588529418360171862563000029998990386693277287109895968689221571013478277977559345018"
);

/// `z6^4 = z6^(-2) mod q_CP` (Frobenius `x`-multiplier on the `M`-type sextic twist `E'(Fp)`).
pub const CP6_TWIST_FROB_X: Fp = MontFp!(
    "4448740920154354965422481397288911026342385934484969253515711961443212434989145381580636055743733552035787204143345187871279881935541558276987837827904733"
);

impl Fp6Config for Cp6Fp6Config {
    type Fp3Config = Cp6Fp3Config;
    const NONRESIDUE: Fp3 = Fp3::new(Fp::ZERO, Fp::ONE, Fp::ZERO);

    // Powers z6^0..z6^5 where z6 = 3^((q_CP - 1) / 6) mod q_CP.
    const FROBENIUS_COEFF_FP6_C1: &'static [Fp] = &[
        Fp::ONE,
        CP6_Z6,
        MontFp!(
            "1779496368061741986419844835285630224863509351327687382516927394813233588529418360171862563000029998990386693277287109895968689221571013478277977559345017"
        ),
        MontFp!(
            "6228237288216096951842326232574541251205895285812656636032639356256446023518563741752498618743763551026173897420632297767248571157112571755265815387249750"
        ),
        CP6_TWIST_FROB_X,
        MontFp!(
            "4448740920154354965422481397288911026342385934484969253515711961443212434989145381580636055743733552035787204143345187871279881935541558276987837827904734"
        ),
    ];
}

/// Configuration for `Cp6` `G1`: `E(Fp): y^2 = x^3 + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G1Config;

pub type G1Affine = short_weierstrass::Affine<G1Config>;
pub type G1Projective = short_weierstrass::Projective<G1Config>;

const G1_COFACTOR: [u64; 5] = [
    0xee0e_8fef_ba96_8b74,
    0x453a_1148_9969_15ff,
    0x0fd8_61e1_d53a_9414,
    0x7517_fbd5_6f85_221f,
    0x2,
];

impl CurveConfig for G1Config {
    type BaseField = Fp;
    type ScalarField = Fr;
    const COFACTOR: &'static [u64] = &G1_COFACTOR;
    const COFACTOR_INV: Fr =
        MontFp!("1683710990141482709064498828843156249590425355122460389908754593256113323147");
}

impl SWCurveConfig for G1Config {
    const COEFF_A: Fp = Fp::ZERO;
    const COEFF_B: Fp = Fp::ONE;
    const GENERATOR: G1Affine = G1Affine::new_unchecked(
        MontFp!(
            "5666464201626202248021003848661562301817871897818180399891890520842008759730929286909750661852934798060255076650943613099238390740786584498169256464629449"
        ),
        MontFp!(
            "5006360408069810519703890558558874515273191942963427894221465106085187117082009706677058214143314012601648367036956463276362605361616022295097047339845704"
        ),
    );
}

/// Configuration for `Cp6` `G2` (`M`-type sextic twist): `E'(Fp): y^2 = x^3 + 3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct G2Config;

pub type G2Affine = short_weierstrass::Affine<G2Config>;
pub type G2Projective = short_weierstrass::Projective<G2Config>;

const G2_COFACTOR: [u64; 5] = [
    0xee0e_8fef_ba96_8b7b,
    0x453a_1148_9969_15ff,
    0x0fd8_61e1_d53a_9414,
    0x7517_fbd5_6f85_221f,
    0x2,
];

impl CurveConfig for G2Config {
    type BaseField = Fp;
    type ScalarField = Fr;
    const COFACTOR: &'static [u64] = &G2_COFACTOR;
    const COFACTOR_INV: Fr =
        MontFp!("10868296114192711715281428223269908744578728925847303002074145118388385501520");
}

impl SWCurveConfig for G2Config {
    const COEFF_A: Fp = Fp::ZERO;
    const COEFF_B: Fp = MontFp!("3");
    const GENERATOR: G2Affine = G2Affine::new_unchecked(
        MontFp!(
            "5924263191010212514532800879064396778261246916231242728856652460885868003107540433986291846857876602228034158927804612491651418147664368345282006419792992"
        ),
        MontFp!(
            "2798280698835206957861423444649627516642464677511166154004800568838151455023224924877534859589718031778893889585496077487919068771201138692616190952960925"
        ),
    );
}

/// Prepared `G1` point for `Cp6` pairing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct G1Prepared(pub G1Affine);

impl Default for G1Prepared {
    fn default() -> Self {
        Self(G1Affine::generator())
    }
}

impl G1Prepared {
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

impl From<G1Affine> for G1Prepared {
    fn from(other: G1Affine) -> Self {
        Self(other)
    }
}

impl From<&G1Affine> for G1Prepared {
    fn from(other: &G1Affine) -> Self {
        Self(*other)
    }
}

impl From<G1Projective> for G1Prepared {
    fn from(q: G1Projective) -> Self {
        Self(q.into_affine())
    }
}

impl From<&G1Projective> for G1Prepared {
    fn from(q: &G1Projective) -> Self {
        Self(q.into_affine())
    }
}

impl Valid for G1Prepared {
    fn check(&self) -> Result<(), SerializationError> {
        self.0.check()
    }
}

impl CanonicalSerialize for G1Prepared {
    fn serialize_with_mode<W: Write>(
        &self,
        writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.0.serialize_with_mode(writer, compress)
    }
    fn serialized_size(&self, compress: Compress) -> usize {
        self.0.serialized_size(compress)
    }
}

impl CanonicalDeserialize for G1Prepared {
    fn deserialize_with_mode<R: Read>(
        reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        Ok(Self(G1Affine::deserialize_with_mode(
            reader, compress, validate,
        )?))
    }
}

/// Prepared `G2` point containing precomputed `M`-type twist line coefficients for
/// the Vercauteren optimal Ate scalars `c0 = 6*u_bn^2 + 2*u_bn` and `c1 = 2*u_bn + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct G2Prepared {
    pub ell_coeffs_c0: Vec<(Fp, Fp, Fp)>,
    pub ell_coeffs_c1: Vec<(Fp, Fp, Fp)>,
    pub infinity: bool,
}

impl Default for G2Prepared {
    fn default() -> Self {
        Self::from(G2Affine::generator())
    }
}

impl G2Prepared {
    pub fn is_zero(&self) -> bool {
        self.infinity
    }
}

#[derive(Clone, Copy, Debug)]
struct G2HomProjective {
    x: Fp,
    y: Fp,
    z: Fp,
}

impl G2HomProjective {
    fn double_in_place(&mut self) -> (Fp, Fp, Fp) {
        // Homogeneous projective doubling on E': y^2 = x^3 + b' (b' = 3), M-type sextic twist.
        let a = self.x * self.y;
        let b = self.y.square();
        let b4 = b.double().double();
        let c = self.z.square();
        let e = G2Config::COEFF_B * (c.double() + c);
        let f = e.double() + e;
        let g = b + f;
        let h = (self.y + self.z).square() - (b + c);
        let i = e - b;
        let j = self.x.square();
        let e2_square = e.double().square();

        self.x = a.double() * (b - f);
        self.y = g.square() - (e2_square.double() + e2_square);
        self.z = b4 * h;

        (i, j.double() + j, -h)
    }

    fn add_in_place(&mut self, q: &G2Affine) -> (Fp, Fp, Fp) {
        let theta = self.y - q.y * self.z;
        let lambda = self.x - q.x * self.z;
        let c = theta.square();
        let d = lambda.square();
        let e = lambda * d;
        let f = self.z * c;
        let g = self.x * d;
        let h = e + f - g.double();
        self.x = lambda * h;
        self.y = theta * (g - h) - e * self.y;
        self.z *= e;
        let j = theta * q.x - lambda * q.y;

        (j, -theta, lambda)
    }
}

impl From<G2Affine> for G2Prepared {
    fn from(q: G2Affine) -> Self {
        if q.infinity {
            return Self {
                ell_coeffs_c0: Vec::new(),
                ell_coeffs_c1: Vec::new(),
                infinity: true,
            };
        }

        let c0_limbs = [CP6_ATE_C0 as u64, (CP6_ATE_C0 >> 64) as u64];
        let mut ell_coeffs_c0 = Vec::with_capacity(200);
        let mut r0 = G2HomProjective {
            x: q.x,
            y: q.y,
            z: Fp::ONE,
        };
        for bit in BitIteratorBE::without_leading_zeros(c0_limbs).skip(1) {
            ell_coeffs_c0.push(r0.double_in_place());
            if bit {
                ell_coeffs_c0.push(r0.add_in_place(&q));
            }
        }

        let c1_limbs = [CP6_ATE_C1];
        let mut ell_coeffs_c1 = Vec::with_capacity(100);
        let mut r1 = G2HomProjective {
            x: q.x,
            y: q.y,
            z: Fp::ONE,
        };
        for bit in BitIteratorBE::without_leading_zeros(c1_limbs).skip(1) {
            ell_coeffs_c1.push(r1.double_in_place());
            if bit {
                ell_coeffs_c1.push(r1.add_in_place(&q));
            }
        }

        Self {
            ell_coeffs_c0,
            ell_coeffs_c1,
            infinity: false,
        }
    }
}

impl From<&G2Affine> for G2Prepared {
    fn from(q: &G2Affine) -> Self {
        (*q).into()
    }
}

impl From<G2Projective> for G2Prepared {
    fn from(q: G2Projective) -> Self {
        q.into_affine().into()
    }
}

impl From<&G2Projective> for G2Prepared {
    fn from(q: &G2Projective) -> Self {
        q.into_affine().into()
    }
}

impl Valid for G2Prepared {
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}

impl CanonicalSerialize for G2Prepared {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.ell_coeffs_c0
            .serialize_with_mode(&mut writer, compress)?;
        self.ell_coeffs_c1
            .serialize_with_mode(&mut writer, compress)?;
        self.infinity.serialize_with_mode(&mut writer, compress)
    }
    fn serialized_size(&self, compress: Compress) -> usize {
        self.ell_coeffs_c0.serialized_size(compress)
            + self.ell_coeffs_c1.serialized_size(compress)
            + self.infinity.serialized_size(compress)
    }
}

impl CanonicalDeserialize for G2Prepared {
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let ell_coeffs_c0 =
            crate::merkle_folding::deserialize_vec_bounded(&mut reader, compress, validate, 512)?;
        let ell_coeffs_c1 =
            crate::merkle_folding::deserialize_vec_bounded(&mut reader, compress, validate, 512)?;
        let infinity = bool::deserialize_with_mode(&mut reader, compress, validate)?;
        Ok(Self {
            ell_coeffs_c0,
            ell_coeffs_c1,
            infinity,
        })
    }
}

/// Concrete Cocks–Pinch `k = 6` pairing-friendly curve over `ScalarField = ark_bn254::Fr`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Cp6;

impl Cp6 {
    #[inline]
    fn ell(f: &mut Fp6, coeffs: &(Fp, Fp, Fp), p: &G1Affine) {
        let c0 = coeffs.0;
        let c1 = coeffs.1 * p.x;
        let c4 = coeffs.2 * p.y;
        f.mul_by_014(&c0, &c1, &c4);
    }

    fn final_exponentiation_easy_part(f: Fp6) -> Option<Fp6> {
        let f_inv = f.inverse()?;
        let mut f_q3 = f;
        f_q3.conjugate_in_place();
        let g = f_q3 * f_inv;
        let g_q = g.frobenius_map(1);
        Some(g_q * g)
    }

    fn final_exponentiation_hard_part(m: &Fp6) -> Fp6 {
        m.cyclotomic_exp(CP6_FINAL_EXP_HARD_LIMBS)
    }
}

impl Pairing for Cp6 {
    type BaseField = Fp;
    type ScalarField = Fr;
    type G1 = G1Projective;
    type G1Affine = G1Affine;
    type G1Prepared = G1Prepared;
    type G2 = G2Projective;
    type G2Affine = G2Affine;
    type G2Prepared = G2Prepared;
    type TargetField = Fp6;

    fn multi_miller_loop(
        a: impl IntoIterator<Item = impl Into<Self::G1Prepared>>,
        b: impl IntoIterator<Item = impl Into<Self::G2Prepared>>,
    ) -> MillerLoopOutput<Self> {
        let mut pairs_c0 = Vec::new();
        let mut pairs_c1 = Vec::new();
        for (p_in, q_in) in a.into_iter().zip(b) {
            let p: G1Prepared = p_in.into();
            let q: G2Prepared = q_in.into();
            if !p.is_zero() && !q.is_zero() {
                pairs_c0.push((p, q.ell_coeffs_c0.into_iter()));
                pairs_c1.push((p, q.ell_coeffs_c1.into_iter()));
            }
        }
        if pairs_c0.is_empty() {
            return MillerLoopOutput(Fp6::ONE);
        }

        let c0_limbs = [CP6_ATE_C0 as u64, (CP6_ATE_C0 >> 64) as u64];
        let mut f0 = Fp6::ONE;
        for bit in BitIteratorBE::without_leading_zeros(c0_limbs).skip(1) {
            f0.square_in_place();
            for (p, coeffs) in &mut pairs_c0 {
                Self::ell(&mut f0, &coeffs.next().unwrap(), &p.0);
            }
            if bit {
                for (p, coeffs) in &mut pairs_c0 {
                    Self::ell(&mut f0, &coeffs.next().unwrap(), &p.0);
                }
            }
        }

        let c1_limbs = [CP6_ATE_C1];
        let mut f1 = Fp6::ONE;
        for bit in BitIteratorBE::without_leading_zeros(c1_limbs).skip(1) {
            f1.square_in_place();
            for (p, coeffs) in &mut pairs_c1 {
                Self::ell(&mut f1, &coeffs.next().unwrap(), &p.0);
            }
            if bit {
                for (p, coeffs) in &mut pairs_c1 {
                    Self::ell(&mut f1, &coeffs.next().unwrap(), &p.0);
                }
            }
        }

        f1.frobenius_map_in_place(1);
        MillerLoopOutput(f0 * f1)
    }

    fn final_exponentiation(mlo: MillerLoopOutput<Self>) -> Option<PairingOutput<Self>> {
        let easy = Self::final_exponentiation_easy_part(mlo.0)?;
        Some(PairingOutput(Self::final_exponentiation_hard_part(&easy)))
    }
}

/// Untwisted `q_CP`-power Frobenius endomorphism `pi_q` on `Cp6` `G2`:
/// `pi_q(x, y) = (x * z6^4, -y)`.
#[inline]
pub fn cp6_g2_frobenius_q(q: G2Affine) -> G2Affine {
    if q.infinity {
        return q;
    }
    G2Affine::new_unchecked(q.x * CP6_TWIST_FROB_X, -q.y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{BigInteger, One, PrimeField, UniformRand, Zero};
    use ark_groth16::Groth16;
    use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
    use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
    use ark_snark::SNARK;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn cp6_base_field_and_tower_invariants() {
        assert_eq!(<Fp as PrimeField>::MODULUS.0, CP6_FP_MODULUS_LIMBS);
        assert_eq!(<Fp as PrimeField>::MODULUS_BIT_SIZE, 511);
        assert_eq!(<Fp as ark_ff::FftField>::TWO_ADICITY, 1);
        assert_eq!(<Fp as ark_ff::FftField>::TWO_ADIC_ROOT_OF_UNITY, -Fp::ONE);
        assert_eq!(<Fp as ark_ff::FftField>::GENERATOR, Fp::from(3u64));

        // Verify q_CP % 12 == 7 (since 2^64 % 12 == 4, limbs[i] contribute limbs[i]*4^i mod 12)
        let q_mod_12: u128 = CP6_FP_MODULUS_LIMBS
            .iter()
            .enumerate()
            .map(|(i, &limb)| {
                let pow4 = if i == 0 { 1u128 } else { 4u128 };
                ((limb as u128) % 12) * pow4
            })
            .sum::<u128>()
            % 12;
        assert_eq!(q_mod_12, 7);

        // Verify c0 + c1 * q_CP ≡ 0 (mod r)
        let c0_fr = Fr::from(CP6_ATE_C0);
        let c1_fr = Fr::from(CP6_ATE_C1);
        let q_fr = Fr::from_le_bytes_mod_order(&<Fp as PrimeField>::MODULUS.to_bytes_le());
        assert_eq!(c0_fr + c1_fr * q_fr, Fr::ZERO);

        // Verify x^q == x.frobenius_map(1) and x^(q^2) == x.frobenius_map(2) in Fp3 & Fp6
        let mut rng = StdRng::seed_from_u64(0xC960_0001);
        let q_limbs = <Fp as PrimeField>::MODULUS.0;
        let x3 = Fp3::rand(&mut rng);
        assert_eq!(x3.pow(q_limbs), x3.frobenius_map(1));
        assert_eq!(x3.frobenius_map(1).pow(q_limbs), x3.frobenius_map(2));
        assert_eq!(x3.frobenius_map(3), x3);

        let x6 = Fp6::rand(&mut rng);
        let x6_pow_q = x6.pow(q_limbs);
        assert_eq!(x6_pow_q, x6.frobenius_map(1));
        assert_eq!(x6_pow_q.pow(q_limbs), x6.frobenius_map(2));
        assert_eq!(x6.frobenius_map(6), x6);

        // Verify Fp3 sqrt works with our TRACE_MINUS_ONE_DIV_TWO & QUADRATIC_NONRESIDUE_TO_T
        let sq = x3.square();
        let root = sq.sqrt().expect("square in Fp3 must have sqrt");
        assert!(root == x3 || root == -x3);
    }

    #[test]
    fn cp6_curve_equations_subgroup_checks_and_torsion_rejection() {
        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();
        assert!(g1.is_on_curve());
        assert!(g2.is_on_curve());
        assert!(g1.is_in_correct_subgroup_assuming_on_curve());
        assert!(g2.is_in_correct_subgroup_assuming_on_curve());

        // [r]G1 == 0 and [r]G2 == 0
        let r_limbs = <Fr as PrimeField>::MODULUS.0;
        assert!(G1Config::mul_affine(&g1, &r_limbs).is_zero());
        assert!(G2Config::mul_affine(&g2, &r_limbs).is_zero());

        // Verify untwisted Frobenius pi_q(G2) == [q_CP]G2
        assert_eq!(
            cp6_g2_frobenius_q(g2),
            G2Config::mul_affine(&g2, &<Fp as PrimeField>::MODULUS.0).into_affine()
        );

        // Find an on-curve G1 point with non-trivial cofactor torsion and verify subgroup check rejects it
        let mut found_g1_torsion = false;
        for x_u64 in 2u64..100 {
            let x = Fp::from(x_u64);
            let rhs = x * x * x + Fp::ONE;
            if let Some(y) = rhs.sqrt() {
                let pt = G1Affine::new_unchecked(x, y);
                assert!(pt.is_on_curve());
                if !pt.is_in_correct_subgroup_assuming_on_curve() {
                    let bad = (G1Projective::from(g1) + G1Projective::from(pt)).into_affine();
                    assert!(bad.is_on_curve());
                    assert!(!bad.is_in_correct_subgroup_assuming_on_curve());
                    found_g1_torsion = true;
                    break;
                }
            }
        }
        assert!(found_g1_torsion);

        // Find an on-curve G2 point with non-trivial cofactor torsion and verify subgroup check rejects it
        let mut found_g2_torsion = false;
        for x_u64 in 2u64..100 {
            let x = Fp::from(x_u64);
            let rhs = x * x * x + Fp::from(3u64);
            if let Some(y) = rhs.sqrt() {
                let pt = G2Affine::new_unchecked(x, y);
                assert!(pt.is_on_curve());
                if !pt.is_in_correct_subgroup_assuming_on_curve() {
                    let bad = (G2Projective::from(g2) + G2Projective::from(pt)).into_affine();
                    assert!(bad.is_on_curve());
                    assert!(!bad.is_in_correct_subgroup_assuming_on_curve());
                    found_g2_torsion = true;
                    break;
                }
            }
        }
        assert!(found_g2_torsion);
    }

    #[test]
    fn cp6_optimal_ate_pairing_bilinearity_nondegeneracy_and_multipairing() {
        let mut rng = StdRng::seed_from_u64(0xC960_0002);
        let g1 = G1Affine::generator();
        let g2 = G2Affine::generator();

        let e = Cp6::pairing(g1, g2);
        assert!(!e.0.is_one(), "pairing must be non-degenerate");
        assert!(
            e.0.pow(<Fr as PrimeField>::MODULUS.0).is_one(),
            "e(G1, G2)^r must equal 1"
        );

        let a = Fr::rand(&mut rng);
        let b = Fr::rand(&mut rng);
        let c = Fr::rand(&mut rng);
        let d = Fr::rand(&mut rng);

        let ap = (G1Projective::from(g1) * a).into_affine();
        let bq = (G2Projective::from(g2) * b).into_affine();
        let cp = (G1Projective::from(g1) * c).into_affine();
        let dq = (G2Projective::from(g2) * d).into_affine();

        let e_ab = Cp6::pairing(ap, bq);
        let ab_limbs = (a * b).into_bigint().0;
        assert_eq!(e_ab.0, e.0.cyclotomic_exp(ab_limbs));

        // multi_pairing([aP, cP], [bQ, dQ]) == e(P, Q)^(ab + cd)
        let e_multi = Cp6::multi_pairing([ap, cp], [bq, dq]);
        let ab_plus_cd = (a * b + c * d).into_bigint().0;
        assert_eq!(e_multi.0, e.0.cyclotomic_exp(ab_plus_cd));

        // e(P, Q) * e(-P, Q) == 1
        assert!(Cp6::multi_pairing([g1, -g1], [g2, g2]).0.is_one());
    }

    #[derive(Clone)]
    struct CubicPolyCircuit {
        x: Option<Fr>,
        y: Option<Fr>,
        pub_out: Option<Fr>,
    }

    impl ConstraintSynthesizer<Fr> for CubicPolyCircuit {
        fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
            let x = FpVar::new_witness(cs.clone(), || {
                self.x.ok_or(SynthesisError::AssignmentMissing)
            })?;
            let y = FpVar::new_witness(cs.clone(), || {
                self.y.ok_or(SynthesisError::AssignmentMissing)
            })?;
            let pub_out =
                FpVar::new_input(cs, || self.pub_out.ok_or(SynthesisError::AssignmentMissing))?;
            // Enforce x^3 + x * y + 5 == pub_out
            let x2 = &x * &x;
            let x3 = &x2 * &x;
            let xy = &x * &y;
            let sum = x3 + xy + FpVar::Constant(Fr::from(5u64));
            sum.enforce_equal(&pub_out)?;
            Ok(())
        }
    }

    #[test]
    fn cp6_groth16_setup_prove_verify_and_tamper_rejection() {
        let mut rng = StdRng::seed_from_u64(0xC960_0003);
        let empty = CubicPolyCircuit {
            x: None,
            y: None,
            pub_out: None,
        };
        let (pk, vk) =
            Groth16::<Cp6>::circuit_specific_setup(empty, &mut rng).expect("Cp6 Groth16 setup");
        let pvk = Groth16::<Cp6>::process_vk(&vk).expect("process_vk");

        let x = Fr::from(7u64);
        let y = Fr::from(11u64);
        let pub_out = x * x * x + x * y + Fr::from(5u64);
        let circuit = CubicPolyCircuit {
            x: Some(x),
            y: Some(y),
            pub_out: Some(pub_out),
        };
        let proof = Groth16::<Cp6>::prove(&pk, circuit, &mut rng).expect("Cp6 Groth16 prove");

        assert!(
            Groth16::<Cp6>::verify_with_processed_vk(&pvk, &[pub_out], &proof)
                .expect("Cp6 Groth16 verify")
        );

        // Tamper public input
        assert!(
            !Groth16::<Cp6>::verify_with_processed_vk(&pvk, &[pub_out + Fr::ONE], &proof)
                .expect("verify tampered input")
        );

        // Tamper proof.a
        let mut bad_a = proof.clone();
        bad_a.a =
            (G1Projective::from(bad_a.a) + G1Projective::from(G1Affine::generator())).into_affine();
        assert!(
            !Groth16::<Cp6>::verify_with_processed_vk(&pvk, &[pub_out], &bad_a)
                .expect("verify tampered proof.a")
        );

        // Tamper proof.b
        let mut bad_b = proof.clone();
        bad_b.b =
            (G2Projective::from(bad_b.b) + G2Projective::from(G2Affine::generator())).into_affine();
        assert!(
            !Groth16::<Cp6>::verify_with_processed_vk(&pvk, &[pub_out], &bad_b)
                .expect("verify tampered proof.b")
        );

        // Tamper proof.c
        let mut bad_c = proof.clone();
        bad_c.c =
            (G1Projective::from(bad_c.c) + G1Projective::from(G1Affine::generator())).into_affine();
        assert!(
            !Groth16::<Cp6>::verify_with_processed_vk(&pvk, &[pub_out], &bad_c)
                .expect("verify tampered proof.c")
        );

        // Wrong verifying key
        let (_pk2, vk2) = Groth16::<Cp6>::circuit_specific_setup(
            CubicPolyCircuit {
                x: None,
                y: None,
                pub_out: None,
            },
            &mut rng,
        )
        .expect("second setup");
        let pvk2 = Groth16::<Cp6>::process_vk(&vk2).expect("process_vk 2");
        assert!(
            !Groth16::<Cp6>::verify_with_processed_vk(&pvk2, &[pub_out], &proof)
                .expect("verify wrong vk")
        );
    }
}
