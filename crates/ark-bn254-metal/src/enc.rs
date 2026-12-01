use ark_bn254::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
#[cfg(target_os = "macos")]
use ark_ff::{Field, Zero};
#[cfg(target_os = "macos")]
use ark_serialize::CanonicalSerialize;
use ark_serialize::SerializationError;
#[cfg(target_os = "macos")]
use rayon::prelude::*;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::GpuU256;
#[cfg(target_os = "macos")]
use crate::booth::{PAR_THRESHOLD, batch_inversion_serial};
use crate::booth::{
    batch_enc1_affine_cpu, batch_enc1_compressed_into_cpu, batch_enc2_affine_cpu,
    batch_enc2_compressed_into_cpu,
};

/// Fixed-base `G1` batch encoding returning normalized affine points via GPU when enabled,
/// falling back transparently to CPU.
pub fn batch_enc1_affine(backend: &GpuBackend, exps: &[Fr]) -> Vec<G1Affine> {
    if exps.is_empty() {
        return Vec::new();
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
            exps.iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        } else {
            exps.par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        };
        if let Some(gpu_proj) = ctx.metal.batch_enc1_proj(&scalars) {
            if gpu_proj.len() < PAR_THRESHOLD {
                let proj: Vec<G1Projective> = gpu_proj
                    .iter()
                    .copied()
                    .map(|p| p.to_projective())
                    .collect();
                let mut z_s: Vec<Fq> = proj.iter().map(|p| p.z).collect();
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
            } else {
                let proj: Vec<G1Projective> = gpu_proj
                    .par_iter()
                    .copied()
                    .map(|p| p.to_projective())
                    .collect();
                let mut z_s: Vec<Fq> = proj.par_iter().map(|p| p.z).collect();
                ark_ff::batch_inversion(&mut z_s);
                return proj
                    .par_iter()
                    .zip(z_s.par_iter())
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
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc1_affine_cpu(exps)
}

/// Fixed-base `G2` batch encoding returning normalized affine points via GPU when enabled,
/// falling back transparently to CPU.
pub fn batch_enc2_affine(backend: &GpuBackend, exps: &[Fr]) -> Vec<G2Affine> {
    if exps.is_empty() {
        return Vec::new();
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
            exps.iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        } else {
            exps.par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        };
        if let Some(gpu_proj) = ctx.metal.batch_enc2_proj(&scalars) {
            if gpu_proj.len() < PAR_THRESHOLD {
                let proj: Vec<G2Projective> = gpu_proj
                    .iter()
                    .copied()
                    .map(|p| p.to_projective())
                    .collect();
                let mut z_s: Vec<Fq2> = proj.iter().map(|p| p.z).collect();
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
            } else {
                let proj: Vec<G2Projective> = gpu_proj
                    .par_iter()
                    .copied()
                    .map(|p| p.to_projective())
                    .collect();
                let mut z_s: Vec<Fq2> = proj.par_iter().map(|p| p.z).collect();
                ark_ff::batch_inversion(&mut z_s);
                return proj
                    .par_iter()
                    .zip(z_s.par_iter())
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
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc2_affine_cpu(exps)
}

/// Fused fixed-base `G1` batch encode + normalize + compressed serialize into `out`.
pub fn batch_enc1_compressed_into(
    backend: &GpuBackend,
    exps: &[Fr],
    proj_scratch: &mut Vec<G1Projective>,
    z_scratch: &mut Vec<Fq>,
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if exps.is_empty() {
        out.clear();
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
            exps.iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        } else {
            exps.par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        };
        if let Some(gpu_proj) = ctx.metal.batch_enc1_proj(&scalars) {
            if exps.len() < PAR_THRESHOLD {
                proj_scratch.clear();
                proj_scratch.extend(gpu_proj.iter().copied().map(|p| p.to_projective()));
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
                .zip(gpu_proj.par_iter())
                .for_each(|(dst, gp)| *dst = gp.to_projective());
            z_scratch.resize(exps.len(), Fq::zero());
            z_scratch
                .par_iter_mut()
                .zip(proj_scratch.par_iter())
                .for_each(|(dst, p)| *dst = p.z);
            ark_ff::batch_inversion(z_scratch);
            out.resize(exps.len() * 32, 0);
            return proj_scratch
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
                });
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc1_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
}

/// Fused fixed-base `G2` batch encode + normalize + compressed serialize into `out`.
pub fn batch_enc2_compressed_into(
    backend: &GpuBackend,
    exps: &[Fr],
    proj_scratch: &mut Vec<G2Projective>,
    z_scratch: &mut Vec<Fq2>,
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if exps.is_empty() {
        out.clear();
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
            exps.iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        } else {
            exps.par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect()
        };
        if let Some(gpu_proj) = ctx.metal.batch_enc2_proj(&scalars) {
            if exps.len() < PAR_THRESHOLD {
                proj_scratch.clear();
                proj_scratch.extend(gpu_proj.iter().copied().map(|p| p.to_projective()));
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
                .zip(gpu_proj.par_iter())
                .for_each(|(dst, gp)| *dst = gp.to_projective());
            z_scratch.resize(exps.len(), Fq2::zero());
            z_scratch
                .par_iter_mut()
                .zip(proj_scratch.par_iter())
                .for_each(|(dst, p)| *dst = p.z);
            ark_ff::batch_inversion(z_scratch);
            out.resize(exps.len() * 64, 0);
            return proj_scratch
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
                });
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc2_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
}
