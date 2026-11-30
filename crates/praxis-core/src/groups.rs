use std::hash::Hash;
use std::sync::OnceLock;

use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup,
    pairing::{Pairing, PairingOutput},
};
use ark_ff::{AdditiveGroup, Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalSerialize, SerializationError};
use rayon::prelude::*;

/// Abstract Type-3 bilinear group over BN254's scalar field `Fr`,
/// mirroring `Praxis.BilinearGroups` (`Praxis/Setting.lean`).
pub trait BilinearGroups: Sized {
    type G1: Clone + PartialEq + Eq;
    type G2: Clone + PartialEq + Eq;
    type GT: Clone + PartialEq + Eq + Hash + Send + Sync;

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

    /// Returns `true` if `a` has an invalid non-group representation (e.g., `Fq12::zero()` in BN254).
    fn gt_is_invalid(_a: &Self::GT) -> bool {
        false
    }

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

    /// Zero-allocation canonical `u64` tag for Kangaroo jump selection and DP checks.
    fn gt_u64_tag(elem: &Self::GT) -> u64;

    /// Optional hardware-accelerated parallel Kangaroo hook.
    #[doc(hidden)]
    fn try_gpu_kangaroo_parallel(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        step_factor: f64,
    ) -> Option<Option<i128>> {
        let _ = (target, base, max_abs, step_factor);
        None
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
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

    #[inline(always)]
    fn gt_u64_tag(elem: &Fr) -> u64 {
        splitmix64(elem.0.0[0])
    }
}

const BOOTH_W: usize = 10;
const BOOTH_NUM_WINDOWS: usize = 255_usize.div_ceil(BOOTH_W); // 26
const BOOTH_HALF: usize = 1 << (BOOTH_W - 1); // 512
const BOOTH_RADIX: usize = 1 << BOOTH_W; // 1024
const BOOTH_MASK: u64 = (BOOTH_RADIX as u64) - 1; // 1023
const BOOTH_TOP_BITS: usize = 254 - (BOOTH_NUM_WINDOWS - 1) * BOOTH_W; // 4
const BOOTH_TOP_MAX: usize = 1 << BOOTH_TOP_BITS; // 16
pub(crate) const PAR_THRESHOLD: usize = 512;
#[cfg(feature = "gpu")]
const GPU_ENC_THRESHOLD: usize = 512;

pub(crate) fn batch_inversion_serial<F: Field>(v: &mut [F]) {
    if v.is_empty() {
        return;
    }
    let mut prod = F::one();
    let mut tmp = Vec::with_capacity(v.len());
    for x in v.iter() {
        tmp.push(prod);
        if !x.is_zero() {
            prod *= x;
        }
    }
    let mut inv = prod.inverse().expect("non-zero product");
    for (x, p) in v.iter_mut().zip(tmp.iter()).rev() {
        if !x.is_zero() {
            let next_inv = inv * *x;
            *x = inv * *p;
            inv = next_inv;
        }
    }
}

/// Precomputed 10-bit signed Booth fixed-base comb table (`26` windows, `12,816` affine points,
/// ~901 KiB, L2-cache resident) for BN254 `G1Projective`.
///
/// Replaces 254 doublings + ~127 projective adds (~381 ops) with at most **26 mixed
/// projective-affine additions/subtractions** and zero heap allocations per scalar.
struct G1FixedTable {
    table: Vec<G1Affine>,
}

impl G1FixedTable {
    fn build() -> Self {
        Self::from_base(G1Projective::generator())
    }

    fn from_base(base: G1Projective) -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<G1Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BOOTH_NUM_WINDOWS {
                    BOOTH_TOP_MAX
                } else {
                    BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                G1Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table = Vec::with_capacity((BOOTH_NUM_WINDOWS - 1) * BOOTH_HALF + BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G1Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G1Projective::zero();
        let mut carry = 0u32;
        for i in 0..BOOTH_NUM_WINDOWS {
            let bit = i * BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BOOTH_W > 64 && limb_idx < 3 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BOOTH_HALF as u32 {
                let mag = (BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
        acc
    }
}

/// Precomputed 10-bit signed Booth fixed-base comb table (`26` windows, `12,816` affine points,
/// ~1.66 MiB, L2-cache resident) for BN254 `G2Projective`.
struct G2FixedTable {
    table: Vec<G2Affine>,
}

impl G2FixedTable {
    fn build() -> Self {
        Self::from_base(G2Projective::generator())
    }

    fn from_base(base: G2Projective) -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<G2Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BOOTH_NUM_WINDOWS {
                    BOOTH_TOP_MAX
                } else {
                    BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                G2Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table = Vec::with_capacity((BOOTH_NUM_WINDOWS - 1) * BOOTH_HALF + BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G2Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G2Projective::zero();
        let mut carry = 0u32;
        for i in 0..BOOTH_NUM_WINDOWS {
            let bit = i * BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BOOTH_W > 64 && limb_idx < 3 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BOOTH_HALF as u32 {
                let mag = (BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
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

#[cfg(all(feature = "gpu", target_os = "macos"))]
pub(crate) fn g1_fixed_table_points() -> &'static [G1Affine] {
    &g1_table().table
}

#[cfg(all(feature = "gpu", target_os = "macos"))]
pub(crate) fn g2_fixed_table_points() -> &'static [G2Affine] {
    &g2_table().table
}

/// Real BN254 elliptic-curve bilinear pairing group via `ark-bn254`, accelerated with
/// cached 10-bit signed Booth fixed-base comb tables for `G1` and `G2` encodings.
///
/// Uses additive notation for `GT = PairingOutput<Bn254>` (which wraps `Fq12` multiplicatively).
#[derive(Clone, Copy, Debug)]
pub struct Bn254Groups;

impl Bn254Groups {
    /// Parallel fixed-base `G1` batch encoding returning normalized affine points.
    pub fn batch_enc1_affine(exps: &[Fr]) -> Vec<G1Affine> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc1_affine(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
            );
        }
        Self::batch_enc1_affine_cpu(exps)
    }

    pub(crate) fn batch_enc1_affine_cpu(exps: &[Fr]) -> Vec<G1Affine> {
        let tbl = g1_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<G1Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<ark_bn254::Fq> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G1Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<G1Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G1Projective::normalize_batch(&proj)
    }

    /// Parallel fixed-base `G2` batch encoding returning normalized affine points.
    pub fn batch_enc2_affine(exps: &[Fr]) -> Vec<G2Affine> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc2_affine(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
            );
        }
        Self::batch_enc2_affine_cpu(exps)
    }

    pub(crate) fn batch_enc2_affine_cpu(exps: &[Fr]) -> Vec<G2Affine> {
        let tbl = g2_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<G2Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<ark_bn254::Fq2> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<G2Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G2Projective::normalize_batch(&proj)
    }

    /// Fused fixed-base `G1` batch encode + normalize + compressed serialize into reusable scratch.
    pub fn batch_enc1_compressed_into(
        exps: &[Fr],
        proj_scratch: &mut Vec<G1Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc1_compressed_into(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
                proj_scratch,
                z_scratch,
                out,
            );
        }
        Self::batch_enc1_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
    }

    pub(crate) fn batch_enc1_compressed_into_cpu(
        exps: &[Fr],
        proj_scratch: &mut Vec<G1Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = g1_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 32, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(32))
            {
                let aff = if g.is_zero() {
                    G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        proj_scratch.resize(exps.len(), G1Projective::zero());
        proj_scratch
            .par_iter_mut()
            .zip(exps.par_iter())
            .for_each(|(dst, &e)| *dst = tbl.mul(e));
        z_scratch.resize(exps.len(), ark_bn254::Fq::zero());
        z_scratch
            .par_iter_mut()
            .zip(proj_scratch.par_iter())
            .for_each(|(dst, p)| *dst = p.z);
        ark_ff::batch_inversion(z_scratch);
        out.resize(exps.len() * 32, 0);
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out.par_chunks_exact_mut(32))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            })
    }

    /// Fused fixed-base `G2` batch encode + normalize + compressed serialize into reusable scratch.
    pub fn batch_enc2_compressed_into(
        exps: &[Fr],
        proj_scratch: &mut Vec<G2Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq2>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc2_compressed_into(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
                proj_scratch,
                z_scratch,
                out,
            );
        }
        Self::batch_enc2_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
    }

    pub(crate) fn batch_enc2_compressed_into_cpu(
        exps: &[Fr],
        proj_scratch: &mut Vec<G2Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq2>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = g2_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 64, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(64))
            {
                let aff = if g.is_zero() {
                    G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        proj_scratch.resize(exps.len(), G2Projective::zero());
        proj_scratch
            .par_iter_mut()
            .zip(exps.par_iter())
            .for_each(|(dst, &e)| *dst = tbl.mul(e));
        z_scratch.resize(exps.len(), ark_bn254::Fq2::zero());
        z_scratch
            .par_iter_mut()
            .zip(proj_scratch.par_iter())
            .for_each(|(dst, p)| *dst = p.z);
        ark_ff::batch_inversion(z_scratch);
        out.resize(exps.len() * 64, 0);
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out.par_chunks_exact_mut(64))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            })
    }

    /// Batched multi-pairing reusing pre-normalized `G1Affine` inputs.
    pub fn multi_pairing_g1_affine(a: &[G1Affine], b: &[G2Projective]) -> PairingOutput<Bn254> {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let b_aff: Vec<G2Affine> = if b.len() < PAR_THRESHOLD {
            let mut z_s: Vec<ark_bn254::Fq2> = b.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            b.iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect()
        } else {
            G2Projective::normalize_batch(b)
        };
        Bn254::multi_pairing(a.iter().copied(), b_aff)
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

    fn gt_is_invalid(a: &Self::GT) -> bool {
        a.0.is_zero()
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

    #[inline(always)]
    fn gt_u64_tag(elem: &Self::GT) -> u64 {
        splitmix64(elem.0.c0.c0.c0.0.0[0])
    }

    #[cfg(feature = "gpu")]
    fn try_gpu_kangaroo_parallel(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        step_factor: f64,
    ) -> Option<Option<i128>> {
        let ctx = crate::gpu::GpuContext::global()?;
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        Some(crate::gpu::find_t_kangaroo_parallel(
            &backend,
            target,
            base,
            max_abs,
            step_factor,
        ))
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
            -Fr::one(), // r - 1
            Fr::from(255u64),
            Fr::from(256u64),
            Fr::from(512u64),  // 2^9
            Fr::from(513u64),  // 2^9 + 1
            Fr::from(1023u64), // 2^10 - 1
            Fr::from(1024u64), // 2^10
        ];
        // Powers of two and adjacent values across all 254 bits
        let two = Fr::from(2u64);
        let mut pow2 = Fr::from(2u64);
        for _ in 1..254 {
            scalars.push(pow2);
            scalars.push(pow2 - Fr::one());
            scalars.push(pow2 + Fr::one());
            pow2 *= two;
        }
        // Multi-window carry chains: 513 + sum_{i=1}^{24} 1023 * 1024^i, and 513 + 1023 * 1024^i
        let radix = Fr::from(1024u64);
        let mut chain = Fr::from(513u64);
        let mut r_pow = radix;
        for _ in 1..BOOTH_NUM_WINDOWS - 1 {
            chain += Fr::from(1023u64) * r_pow;
            scalars.push(chain);
            r_pow *= radix;
        }
        // Top window boundary carry chain
        let mut top_chain = Fr::from(513u64);
        let mut r_pow2 = radix;
        for _ in 1..BOOTH_NUM_WINDOWS - 1 {
            top_chain += Fr::from(1023u64) * r_pow2;
            r_pow2 *= radix;
        }
        top_chain += Fr::from(15u64) * r_pow2;
        scalars.push(top_chain);

        for _ in 0..64 {
            scalars.push(Fr::rand(&mut rng));
        }
        let g1_batch = Bn254Groups::batch_enc1_affine(&scalars);
        let g2_batch = Bn254Groups::batch_enc2_affine(&scalars);
        for (idx, &s) in scalars.iter().enumerate() {
            let exp1 = (G1Projective::generator() * s).into_affine();
            let exp2 = (G2Projective::generator() * s).into_affine();
            assert_eq!(
                Bn254Groups::enc1(s).into_affine(),
                exp1,
                "enc1 mismatch at idx {idx}"
            );
            assert_eq!(
                Bn254Groups::enc2(s).into_affine(),
                exp2,
                "enc2 mismatch at idx {idx}"
            );
            assert_eq!(g1_batch[idx], exp1, "batch_enc1 mismatch at idx {idx}");
            assert_eq!(g2_batch[idx], exp2, "batch_enc2 mismatch at idx {idx}");
        }
    }

    #[test]
    fn fixed_base_comb_tables_zero_base_returns_identity() {
        let g1_zero = G1FixedTable::from_base(G1Projective::zero());
        let g2_zero = G2FixedTable::from_base(G2Projective::zero());
        let mut rng = StdRng::seed_from_u64(0x0000_2E20);
        let tests = [
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(513u64),
            Fr::rand(&mut rng),
        ];
        for s in tests {
            assert!(g1_zero.mul(s).is_zero());
            assert!(g2_zero.mul(s).is_zero());
        }
    }

    #[test]
    fn batch_enc_compressed_into_matches_serialize_compressed() {
        let mut rng = StdRng::seed_from_u64(0xBA7C_1234);
        let mut p1_scratch = Vec::new();
        let mut z1_scratch = Vec::new();
        let mut out1 = Vec::new();
        let mut p2_scratch = Vec::new();
        let mut z2_scratch = Vec::new();
        let mut out2 = Vec::new();

        for len in [0usize, 1, 7, 511, 512, 600] {
            let mut exps: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut rng)).collect();
            if len > 0 {
                exps[0] = Fr::zero();
            }
            if len > 2 {
                exps[len - 1] = -Fr::one();
            }

            Bn254Groups::batch_enc1_compressed_into(
                &exps,
                &mut p1_scratch,
                &mut z1_scratch,
                &mut out1,
            )
            .unwrap();
            let aff1 = Bn254Groups::batch_enc1_affine(&exps);
            let mut expected1 = Vec::with_capacity(len * 32);
            for pt in &aff1 {
                pt.serialize_compressed(&mut expected1).unwrap();
            }
            assert_eq!(out1, expected1, "G1 compressed mismatch for len={len}");

            Bn254Groups::batch_enc2_compressed_into(
                &exps,
                &mut p2_scratch,
                &mut z2_scratch,
                &mut out2,
            )
            .unwrap();
            let aff2 = Bn254Groups::batch_enc2_affine(&exps);
            let mut expected2 = Vec::with_capacity(len * 64);
            for pt in &aff2 {
                pt.serialize_compressed(&mut expected2).unwrap();
            }
            assert_eq!(out2, expected2, "G2 compressed mismatch for len={len}");
        }
    }

    #[test]
    fn gt_u64_tag_consistent_and_non_degenerate_for_exp_groups() {
        use std::collections::HashSet;

        let a = ExpGroups::enc_t(Fr::from(123_456u64));
        let b = ExpGroups::enc_t(Fr::from(789_012u64));
        let sum_ab = ExpGroups::gt_add(&a, &b);
        let sum_ba = ExpGroups::gt_add(&b, &a);
        assert_eq!(
            ExpGroups::gt_u64_tag(&sum_ab),
            ExpGroups::gt_u64_tag(&sum_ba)
        );
        assert_eq!(
            ExpGroups::gt_u64_tag(&ExpGroups::gt_sub(&sum_ab, &b)),
            ExpGroups::gt_u64_tag(&a)
        );

        let mut repeated = ExpGroups::gt_zero();
        for _ in 0..7 {
            repeated = ExpGroups::gt_add(&repeated, &a);
        }
        let scaled = ExpGroups::gt_scalar_mul(&a, Fr::from(7u64));
        assert_eq!(
            ExpGroups::gt_u64_tag(&repeated),
            ExpGroups::gt_u64_tag(&scaled)
        );

        let mut tags = HashSet::new();
        for k in 0..64u64 {
            let elem = ExpGroups::enc_t(Fr::from(k));
            tags.insert(ExpGroups::gt_u64_tag(&elem));
        }
        assert_eq!(tags.len(), 64);
    }

    #[test]
    fn gt_u64_tag_consistent_and_non_degenerate_for_bn254_groups() {
        use std::collections::HashSet;

        let a = Bn254Groups::enc_t(Fr::from(123_456u64));
        let b = Bn254Groups::enc_t(Fr::from(789_012u64));
        let sum_ab = Bn254Groups::gt_add(&a, &b);
        let sum_ba = Bn254Groups::gt_add(&b, &a);
        assert_eq!(
            Bn254Groups::gt_u64_tag(&sum_ab),
            Bn254Groups::gt_u64_tag(&sum_ba)
        );
        assert_eq!(
            Bn254Groups::gt_u64_tag(&Bn254Groups::gt_sub(&sum_ab, &b)),
            Bn254Groups::gt_u64_tag(&a)
        );

        let mut repeated = Bn254Groups::gt_zero();
        for _ in 0..7 {
            repeated = Bn254Groups::gt_add(&repeated, &a);
        }
        let scaled = Bn254Groups::gt_scalar_mul(&a, Fr::from(7u64));
        assert_eq!(
            Bn254Groups::gt_u64_tag(&repeated),
            Bn254Groups::gt_u64_tag(&scaled)
        );

        let mut tags = HashSet::new();
        for k in 0..64u64 {
            let elem = Bn254Groups::enc_t(Fr::from(k));
            tags.insert(Bn254Groups::gt_u64_tag(&elem));
        }
        assert_eq!(tags.len(), 64);
    }
}
