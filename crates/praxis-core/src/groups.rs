use std::hash::Hash;
use std::sync::OnceLock;

use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup,
    pairing::{Pairing, PairingOutput},
};
use ark_ff::{AdditiveGroup, One, PrimeField, Zero};
use ark_serialize::CanonicalSerialize;
use rayon::prelude::*;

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

/// Precomputed 8-bit fixed-base comb table (`32` byte-windows × `256` affine multiples)
/// for BN254 `G1Projective::generator()` (~512 KiB, L2-cache resident).
///
/// Replaces 254 doublings + ~127 projective adds (~381 ops) with at most **32 mixed
/// projective-affine additions** and zero heap allocations per scalar.
struct G1FixedTable {
    windows: Vec<[G1Affine; 256]>,
}

impl G1FixedTable {
    fn build() -> Self {
        let mut bases = Vec::with_capacity(32);
        let mut cur = G1Projective::generator();
        for _ in 0..32 {
            bases.push(cur);
            for _ in 0..8 {
                cur.double_in_place();
            }
        }
        let windows: Vec<[G1Affine; 256]> = bases
            .into_par_iter()
            .map(|base| {
                let mut proj = Vec::with_capacity(256);
                let mut acc = G1Projective::zero();
                for _ in 0..256 {
                    proj.push(acc);
                    acc += base;
                }
                let aff = G1Projective::normalize_batch(&proj);
                aff.try_into().expect("256 affine points")
            })
            .collect();
        Self { windows }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G1Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G1Projective::zero();
        for (limb_idx, &word) in limbs.iter().enumerate() {
            let bytes = word.to_le_bytes();
            let base_w = limb_idx * 8;
            for (b_idx, &byte) in bytes.iter().enumerate() {
                if byte != 0 {
                    acc += self.windows[base_w + b_idx][byte as usize];
                }
            }
        }
        acc
    }
}

/// Precomputed 8-bit fixed-base comb table (`32` byte-windows × `256` affine multiples)
/// for BN254 `G2Projective::generator()` (~1 MiB, L2-cache resident).
struct G2FixedTable {
    windows: Vec<[G2Affine; 256]>,
}

impl G2FixedTable {
    fn build() -> Self {
        let mut bases = Vec::with_capacity(32);
        let mut cur = G2Projective::generator();
        for _ in 0..32 {
            bases.push(cur);
            for _ in 0..8 {
                cur.double_in_place();
            }
        }
        let windows: Vec<[G2Affine; 256]> = bases
            .into_par_iter()
            .map(|base| {
                let mut proj = Vec::with_capacity(256);
                let mut acc = G2Projective::zero();
                for _ in 0..256 {
                    proj.push(acc);
                    acc += base;
                }
                let aff = G2Projective::normalize_batch(&proj);
                aff.try_into().expect("256 affine points")
            })
            .collect();
        Self { windows }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G2Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G2Projective::zero();
        for (limb_idx, &word) in limbs.iter().enumerate() {
            let bytes = word.to_le_bytes();
            let base_w = limb_idx * 8;
            for (b_idx, &byte) in bytes.iter().enumerate() {
                if byte != 0 {
                    acc += self.windows[base_w + b_idx][byte as usize];
                }
            }
        }
        acc
    }
}

static G1_FIXED_TABLE: OnceLock<G1FixedTable> = OnceLock::new();
static G2_FIXED_TABLE: OnceLock<G2FixedTable> = OnceLock::new();
static GT_GEN: OnceLock<PairingOutput<Bn254>> = OnceLock::new();

#[inline]
fn g1_table() -> &'static G1FixedTable {
    G1_FIXED_TABLE.get_or_init(G1FixedTable::build)
}

#[inline]
fn g2_table() -> &'static G2FixedTable {
    G2_FIXED_TABLE.get_or_init(G2FixedTable::build)
}

/// Real BN254 elliptic-curve bilinear pairing group via `ark-bn254`, accelerated with
/// cached 8-bit fixed-base comb tables for `G1` and `G2` encodings.
///
/// Uses additive notation for `GT = PairingOutput<Bn254>` (which wraps `Fq12` multiplicatively).
#[derive(Clone, Copy, Debug)]
pub struct Bn254Groups;

impl Bn254Groups {
    /// Parallel fixed-base `G1` batch encoding returning normalized affine points.
    pub fn batch_enc1_affine(exps: &[Fr]) -> Vec<G1Affine> {
        let tbl = g1_table();
        let proj: Vec<G1Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G1Projective::normalize_batch(&proj)
    }

    /// Parallel fixed-base `G2` batch encoding returning normalized affine points.
    pub fn batch_enc2_affine(exps: &[Fr]) -> Vec<G2Affine> {
        let tbl = g2_table();
        let proj: Vec<G2Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G2Projective::normalize_batch(&proj)
    }
}

impl BilinearGroups for Bn254Groups {
    type G1 = G1Projective;
    type G2 = G2Projective;
    type GT = PairingOutput<Bn254>;

    fn enc1(s: Fr) -> Self::G1 {
        g1_table().mul(s)
    }

    fn enc2(s: Fr) -> Self::G2 {
        g2_table().mul(s)
    }

    fn enc_t(s: Fr) -> Self::GT {
        let gt_g =
            *GT_GEN.get_or_init(|| Bn254::pairing(G1Affine::generator(), G2Affine::generator()));
        gt_g * s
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

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn fixed_base_comb_tables_match_bn254_scalar_mul_exactly() {
        let mut rng = StdRng::seed_from_u64(0xC04B_2540);
        let mut scalars = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(255u64),
            Fr::from(256u64),
        ];
        for _ in 0..64 {
            scalars.push(Fr::rand(&mut rng));
        }
        let g1_batch = Bn254Groups::batch_enc1_affine(&scalars);
        let g2_batch = Bn254Groups::batch_enc2_affine(&scalars);
        for (idx, &s) in scalars.iter().enumerate() {
            let exp1 = (G1Projective::generator() * s).into_affine();
            let exp2 = (G2Projective::generator() * s).into_affine();
            assert_eq!(Bn254Groups::enc1(s).into_affine(), exp1);
            assert_eq!(Bn254Groups::enc2(s).into_affine(), exp2);
            assert_eq!(g1_batch[idx], exp1);
            assert_eq!(g2_batch[idx], exp2);
        }
    }
}
