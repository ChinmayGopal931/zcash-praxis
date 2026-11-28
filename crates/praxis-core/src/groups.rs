use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup,
    pairing::{Pairing, PairingOutput},
};
use ark_ff::{One, Zero};
use ark_serialize::CanonicalSerialize;
use std::hash::Hash;

/// Abstract Type-3 bilinear group over BN254's scalar field `Fr`,
/// mirroring `Praxis.BilinearGroups` (`Praxis/Setting.lean`).
pub trait BilinearGroups: Sized {
    type G1: Clone + PartialEq + Eq;
    type G2: Clone + PartialEq + Eq;
    type GT: Clone + PartialEq + Eq + Hash;

    fn enc1(s: Fr) -> Self::G1;
    fn enc2(s: Fr) -> Self::G2;
    fn enc_t(s: Fr) -> Self::GT;

    fn g1_zero() -> Self::G1;
    fn g2_zero() -> Self::G2;
    fn gt_zero() -> Self::GT;

    fn g1_add(a: &Self::G1, b: &Self::G1) -> Self::G1;
    fn g2_add(a: &Self::G2, b: &Self::G2) -> Self::G2;
    fn gt_add(a: &Self::GT, b: &Self::GT) -> Self::GT;

    fn gt_sub(a: &Self::GT, b: &Self::GT) -> Self::GT;
    fn gt_neg(a: &Self::GT) -> Self::GT;
    fn gt_is_zero(a: &Self::GT) -> bool;

    fn g1_scalar_mul(a: &Self::G1, s: Fr) -> Self::G1;
    fn g2_scalar_mul(a: &Self::G2, s: Fr) -> Self::G2;
    fn gt_scalar_mul(a: &Self::GT, s: Fr) -> Self::GT;

    fn pair(a: &Self::G1, b: &Self::G2) -> Self::GT;

    /// Batched multi-pairing `∑_i pair(a[i], b[i])`.
    fn multi_pairing(a: &[Self::G1], b: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = Self::gt_zero();
        for (ai, bi) in a.iter().zip(b.iter()) {
            acc = Self::gt_add(&acc, &Self::pair(ai, bi));
        }
        acc
    }

    /// Canonical byte serialization of a `GT` element for KDF key derivation.
    fn serialize_gt(a: &Self::GT) -> Vec<u8>;
}

/// Exponent-space bilinear group (`G1 = G2 = GT = Fr`, `pair(a, b) = a * b`),
/// mirroring `Praxis.expGroups` (`Praxis/Setting.lean`).
///
/// Useful for instant algebraic verification and KAT cross-checking against `praxis-lean`.
#[derive(Clone, Copy, Debug)]
pub struct ExpGroups;

impl BilinearGroups for ExpGroups {
    type G1 = Fr;
    type G2 = Fr;
    type GT = Fr;

    fn enc1(s: Fr) -> Fr {
        s
    }
    fn enc2(s: Fr) -> Fr {
        s
    }
    fn enc_t(s: Fr) -> Fr {
        s
    }

    fn g1_zero() -> Fr {
        Fr::zero()
    }
    fn g2_zero() -> Fr {
        Fr::zero()
    }
    fn gt_zero() -> Fr {
        Fr::zero()
    }

    fn g1_add(a: &Fr, b: &Fr) -> Fr {
        *a + *b
    }
    fn g2_add(a: &Fr, b: &Fr) -> Fr {
        *a + *b
    }
    fn gt_add(a: &Fr, b: &Fr) -> Fr {
        *a + *b
    }

    fn gt_sub(a: &Fr, b: &Fr) -> Fr {
        *a - *b
    }
    fn gt_neg(a: &Fr) -> Fr {
        -*a
    }
    fn gt_is_zero(a: &Fr) -> bool {
        a.is_zero()
    }

    fn g1_scalar_mul(a: &Fr, s: Fr) -> Fr {
        *a * s
    }
    fn g2_scalar_mul(a: &Fr, s: Fr) -> Fr {
        *a * s
    }
    fn gt_scalar_mul(a: &Fr, s: Fr) -> Fr {
        *a * s
    }

    fn pair(a: &Fr, b: &Fr) -> Fr {
        *a * *b
    }

    fn serialize_gt(a: &Fr) -> Vec<u8> {
        let mut out = Vec::new();
        a.serialize_compressed(&mut out)
            .expect("Fr serialization cannot fail");
        out
    }
}

/// Real BN254 elliptic-curve bilinear pairing group via `ark-bn254`.
///
/// Uses additive notation for `GT = PairingOutput<Bn254>` (which wraps `Fq12` multiplicatively).
#[derive(Clone, Copy, Debug)]
pub struct Bn254Groups;

impl BilinearGroups for Bn254Groups {
    type G1 = G1Projective;
    type G2 = G2Projective;
    type GT = PairingOutput<Bn254>;

    fn enc1(s: Fr) -> Self::G1 {
        G1Projective::generator() * s
    }

    fn enc2(s: Fr) -> Self::G2 {
        G2Projective::generator() * s
    }

    fn enc_t(s: Fr) -> Self::GT {
        Bn254::pairing(G1Affine::generator(), G2Affine::generator()) * s
    }

    fn g1_zero() -> Self::G1 {
        G1Projective::zero()
    }

    fn g2_zero() -> Self::G2 {
        G2Projective::zero()
    }

    fn gt_zero() -> Self::GT {
        PairingOutput::zero()
    }

    fn g1_add(a: &Self::G1, b: &Self::G1) -> Self::G1 {
        *a + *b
    }

    fn g2_add(a: &Self::G2, b: &Self::G2) -> Self::G2 {
        *a + *b
    }

    fn gt_add(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a + *b
    }

    fn gt_sub(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a - *b
    }

    fn gt_neg(a: &Self::GT) -> Self::GT {
        -*a
    }

    fn gt_is_zero(a: &Self::GT) -> bool {
        a.0.is_one()
    }

    fn g1_scalar_mul(a: &Self::G1, s: Fr) -> Self::G1 {
        *a * s
    }

    fn g2_scalar_mul(a: &Self::G2, s: Fr) -> Self::G2 {
        *a * s
    }

    fn gt_scalar_mul(a: &Self::GT, s: Fr) -> Self::GT {
        *a * s
    }

    fn pair(a: &Self::G1, b: &Self::G2) -> Self::GT {
        Bn254::pairing(a.into_affine(), b.into_affine())
    }

    fn multi_pairing(a: &[Self::G1], b: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let a_aff = G1Projective::normalize_batch(a);
        let b_aff = G2Projective::normalize_batch(b);
        Bn254::multi_pairing(a_aff, b_aff)
    }

    fn serialize_gt(a: &Self::GT) -> Vec<u8> {
        let mut out = Vec::new();
        a.0.serialize_compressed(&mut out)
            .expect("Fq12 serialization cannot fail");
        out
    }
}
