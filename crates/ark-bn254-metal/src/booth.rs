//! Precomputed 10-bit signed Booth fixed-base comb tables for BN254 `G1` and `G2`,
//! shared between the Metal GPU shaders and the CPU fallback backend.

use std::sync::OnceLock;

use ark_bn254::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::{AdditiveGroup, Field, PrimeField, Zero};
use ark_serialize::{CanonicalSerialize, SerializationError};
use rayon::prelude::*;

pub const BOOTH_W: usize = 10;
pub const BOOTH_NUM_WINDOWS: usize = 255_usize.div_ceil(BOOTH_W); // 26
pub const BOOTH_HALF: usize = 1 << (BOOTH_W - 1); // 512
pub const BOOTH_RADIX: usize = 1 << BOOTH_W; // 1024
pub const BOOTH_MASK: u64 = (BOOTH_RADIX as u64) - 1; // 1023
pub const BOOTH_TOP_BITS: usize = 254 - (BOOTH_NUM_WINDOWS - 1) * BOOTH_W; // 4
pub const BOOTH_TOP_MAX: usize = 1 << BOOTH_TOP_BITS; // 16
pub(crate) const PAR_THRESHOLD: usize = 512;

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

struct G1FixedTable {
    table: Vec<G1Affine>,
}

impl G1FixedTable {
    fn build() -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = G1Projective::generator();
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

struct G2FixedTable {
    table: Vec<G2Affine>,
}

impl G2FixedTable {
    fn build() -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = G2Projective::generator();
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

#[inline]
fn g1_table() -> &'static G1FixedTable {
    G1_FIXED_TABLE.get_or_init(G1FixedTable::build)
}

#[inline]
fn g2_table() -> &'static G2FixedTable {
    G2_FIXED_TABLE.get_or_init(G2FixedTable::build)
}

/// Precomputed 10-bit signed Booth `G1` affine comb table (`12,816` points).
pub fn g1_fixed_table_points() -> &'static [G1Affine] {
    &g1_table().table
}

/// Precomputed 10-bit signed Booth `G2` affine comb table (`12,816` points).
pub fn g2_fixed_table_points() -> &'static [G2Affine] {
    &g2_table().table
}

/// CPU fallback: fixed-base `G1` batch encode returning normalized affine points.
pub fn batch_enc1_affine_cpu(exps: &[Fr]) -> Vec<G1Affine> {
    if exps.is_empty() {
        return Vec::new();
    }
    let tbl = g1_table();
    let proj: Vec<G1Projective> = if exps.len() < PAR_THRESHOLD {
        exps.iter().map(|&e| tbl.mul(e)).collect()
    } else {
        exps.par_iter().map(|&e| tbl.mul(e)).collect()
    };
    G1Projective::normalize_batch(&proj)
}

/// CPU fallback: fixed-base `G2` batch encode returning normalized affine points.
pub fn batch_enc2_affine_cpu(exps: &[Fr]) -> Vec<G2Affine> {
    if exps.is_empty() {
        return Vec::new();
    }
    let tbl = g2_table();
    let proj: Vec<G2Projective> = if exps.len() < PAR_THRESHOLD {
        exps.iter().map(|&e| tbl.mul(e)).collect()
    } else {
        exps.par_iter().map(|&e| tbl.mul(e)).collect()
    };
    G2Projective::normalize_batch(&proj)
}

/// CPU fallback: fused fixed-base `G1` batch encode + normalize + compressed serialize.
pub fn batch_enc1_compressed_into_cpu(
    exps: &[Fr],
    proj_scratch: &mut Vec<G1Projective>,
    z_scratch: &mut Vec<Fq>,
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
    z_scratch.resize(exps.len(), Fq::zero());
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

/// CPU fallback: fused fixed-base `G2` batch encode + normalize + compressed serialize.
pub fn batch_enc2_compressed_into_cpu(
    exps: &[Fr],
    proj_scratch: &mut Vec<G2Projective>,
    z_scratch: &mut Vec<Fq2>,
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
    z_scratch.resize(exps.len(), Fq2::zero());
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
