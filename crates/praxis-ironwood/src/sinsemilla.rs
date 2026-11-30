//! Authentic Zcash Orchard / Ironwood Sinsemilla hash, commitments, and depth-32 MerkleCRH
//! over `pasta_curves::pallas`, matching the formally verified Lean specifications in
//! `zcash/ironwood`:
//! - `Zcash/Circuits/Specs/Sinsemilla.lean`
//! - `Zcash/Circuits/Specs/SinsemillaGenerators.lean`
//! - `Zcash/Circuits/NoteCommit/MainTheorems.lean`
//! - `Zcash/Circuits/Sinsemilla/Merkle.lean`
//! - `Zcash/Circuits/Action/Spec.lean`

use std::sync::OnceLock;

use ff::{Field, PrimeField};
use group::Group;
use pasta_curves::{
    arithmetic::{CurveAffine, CurveExt},
    pallas,
};

use crate::ironwood_crypto::{
    commit_ivk_r, extract_p, fp_from_raw, ivk_q, merkle_q, note_commit_r, note_q,
};
use crate::sinsemilla_generators::SINSEMILLA_S_RAW;
use crate::types::MERKLE_DEPTH;

/// Bit width of each Sinsemilla chunk (`K = 10`, `2^K = 1024`).
pub const SINSEMILLA_K: usize = 10;

fn sinsemilla_s_table() -> &'static [pallas::Affine; 1024] {
    static TABLE: OnceLock<[pallas::Affine; 1024]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|m| {
            let [x_limbs, y_limbs] = SINSEMILLA_S_RAW[m];
            let x = fp_from_raw(x_limbs);
            let y = fp_from_raw(y_limbs);
            let aff = pallas::Affine::from_xy(x, y);
            assert!(
                bool::from(aff.is_some()),
                "Sinsemilla generator must lie on Pallas"
            );
            aff.unwrap()
        })
    })
}

/// Return a cached affine reference to the `m`-th deployed Sinsemilla generator `S(m)` (`m < 1024`).
pub fn sinsemilla_s_affine(m: u16) -> &'static pallas::Affine {
    assert!((m as usize) < 1024, "Sinsemilla chunk must be < 1024");
    &sinsemilla_s_table()[m as usize]
}

/// Return the `m`-th deployed Sinsemilla generator `S(m)` for `m < 1024`.
pub fn sinsemilla_s(m: u16) -> pallas::Point {
    pallas::Point::from(*sinsemilla_s_affine(m))
}

/// Extract affine coordinates `(x, y)` of a non-identity `pallas::Point`, or `None` for identity.
pub fn affine_coords(pt: &pallas::Point) -> Option<(pallas::Base, pallas::Base)> {
    let aff = pallas::Affine::from(*pt);
    let coords = aff.coordinates();
    if bool::from(coords.is_some()) {
        let c = coords.unwrap();
        Some((*c.x(), *c.y()))
    } else {
        None
    }
}

/// Exact Sinsemilla incomplete addition `a ⸭ b` (`Zcash/Circuits/Specs/Sinsemilla.lean`):
/// returns `None` (`⊥`) whenever either operand is the group identity or `a.x == b.x`
/// (equal or opposite points); otherwise returns `Some(a + b)`.
pub fn incomplete_add(a: &pallas::Point, b: &pallas::Point) -> Option<pallas::Point> {
    let (ax, _, az) = a.jacobian_coordinates();
    let (bx, _, bz) = b.jacobian_coordinates();
    if bool::from(az.is_zero()) || bool::from(bz.is_zero()) {
        return None;
    }
    let az_sq = az.square();
    let bz_sq = bz.square();
    if ax * bz_sq == bx * az_sq {
        return None;
    }
    Some(*a + *b)
}

fn incomplete_add_affine_rhs(a: &pallas::Point, b: &pallas::Affine) -> Option<pallas::Point> {
    let (ax, _, az) = a.jacobian_coordinates();
    if bool::from(az.is_zero()) {
        return None;
    }
    let b_coords = b.coordinates();
    if !bool::from(b_coords.is_some()) {
        return None;
    }
    let bx = *b_coords.unwrap().x();
    if ax == bx * az.square() {
        return None;
    }
    Some(*a + *b)
}

/// One Sinsemilla chunk step: `(acc ⸭ S(m)) ⸭ acc` (`Point.doubleAndAdd` in `Sinsemilla.lean`).
pub fn sinsemilla_step(acc: &pallas::Point, m: u16) -> Option<pallas::Point> {
    let sm = sinsemilla_s_affine(m);
    let t = incomplete_add_affine_rhs(acc, sm)?;
    incomplete_add(&t, acc)
}

/// Exact `SinsemillaHashToPoint(Q, chunks)` (`Sinsemilla.lean`).
pub fn sinsemilla_hash_to_point(q: &pallas::Point, chunks: &[u16]) -> Option<pallas::Point> {
    let mut acc = *q;
    for &m in chunks {
        acc = sinsemilla_step(&acc, m)?;
    }
    Some(acc)
}

/// Exact `SinsemillaHash(Q, chunks) = Extract_P(SinsemillaHashToPoint(Q, chunks))`.
pub fn sinsemilla_hash(q: &pallas::Point, chunks: &[u16]) -> Option<pallas::Base> {
    sinsemilla_hash_to_point(q, chunks).map(|p| extract_p(&p))
}

/// Little-endian bit stream packer for constructing Sinsemilla `K = 10`-bit chunk messages.
struct BitPacker {
    bits: Vec<bool>,
}

impl BitPacker {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }

    fn push_bit(&mut self, b: bool) {
        self.bits.push(b);
    }

    fn push_u64_le(&mut self, mut v: u64, count: usize) {
        for _ in 0..count {
            self.bits.push((v & 1) == 1);
            v >>= 1;
        }
    }

    fn push_fp_le(&mut self, x: pallas::Base, count: usize) {
        assert!(count <= 256);
        let repr = x.to_repr();
        let bytes: &[u8] = repr.as_ref();
        for i in 0..count {
            let byte = bytes[i / 8];
            self.bits.push(((byte >> (i % 8)) & 1) == 1);
        }
    }

    /// Pack into `n` little-endian `K = 10`-bit chunks (zero-padding trailing bits to `10 * n`).
    fn into_chunks(self, n: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(n);
        for c in 0..n {
            let mut val: u16 = 0;
            for b in 0..SINSEMILLA_K {
                let idx = c * SINSEMILLA_K + b;
                if idx < self.bits.len() && self.bits[idx] {
                    val |= 1u16 << b;
                }
            }
            out.push(val);
        }
        out
    }
}

/// Extract the `ỹ` sign bit (`y.val % 2`) of a `pallas::Base` element.
pub fn fp_lsb(y: pallas::Base) -> bool {
    let repr = y.to_repr();
    (repr.as_ref()[0] & 1) == 1
}

/// Exact 51 `K`-bit chunks for `CommitIvk`: `I2LEBSP_255(ak_x) || I2LEBSP_255(nk)` (510 bits),
/// matching `commitIvkChunks` in `Zcash/Circuits/Specs/Sinsemilla.lean`.
pub fn commit_ivk_chunks(ak_x: pallas::Base, nk: pallas::Base) -> Vec<u16> {
    let mut packer = BitPacker::new();
    packer.push_fp_le(ak_x, 255);
    packer.push_fp_le(nk, 255);
    packer.into_chunks(51)
}

/// Exact Orchard / Ironwood `CommitIvk(ak_x, nk, rivk)`:
/// `Extract_P(SinsemillaHashToPoint(ivkQ, commitIvkChunks(ak_x, nk)) + rivk • CommitIvkR)`.
pub fn commit_ivk(
    ak_x: pallas::Base,
    nk: pallas::Base,
    rivk: pallas::Scalar,
) -> Option<pallas::Base> {
    let chunks = commit_ivk_chunks(ak_x, nk);
    let bp = sinsemilla_hash_to_point(&ivk_q(), &chunks)?;
    Some(extract_p(&(bp + commit_ivk_r() * rivk)))
}

/// Exact 109 `K`-bit chunks for `NoteCommit^Orchard`:
/// `x(g_d)[255] || ỹ(g_d)[1] || x(pk_d)[255] || ỹ(pk_d)[1] || v[64] || rho[255] || psi[255] || 0000[4]`
/// = 1090 bits, matching `noteCommitChunks` and `noteScalars` in `zcash/ironwood`.
pub fn note_commit_chunks(
    gd: &pallas::Point,
    pkd: &pallas::Point,
    value: u64,
    rho: pallas::Base,
    psi: pallas::Base,
) -> Option<Vec<u16>> {
    let (gd_x, gd_y) = affine_coords(gd)?;
    let (pkd_x, pkd_y) = affine_coords(pkd)?;

    let mut packer = BitPacker::new();
    packer.push_fp_le(gd_x, 255);
    packer.push_bit(fp_lsb(gd_y));
    packer.push_fp_le(pkd_x, 255);
    packer.push_bit(fp_lsb(pkd_y));
    packer.push_u64_le(value, 64);
    packer.push_fp_le(rho, 255);
    packer.push_fp_le(psi, 255);
    // Final 4 zero bits are padded by `into_chunks(109)` (1086 + 4 = 1090 bits).
    Some(packer.into_chunks(109))
}

/// Exact Orchard / Ironwood `NoteCommit(g_d, pk_d, v, rho, psi, rcm)`:
/// `SinsemillaHashToPoint(noteQ, noteCommitChunks(...)) + rcm • NoteCommitR`.
pub fn note_commit(
    gd: &pallas::Point,
    pkd: &pallas::Point,
    value: u64,
    rho: pallas::Base,
    psi: pallas::Base,
    rcm: pallas::Scalar,
) -> Option<pallas::Point> {
    if bool::from(gd.is_identity()) || bool::from(pkd.is_identity()) {
        return None;
    }
    let chunks = note_commit_chunks(gd, pkd, value, rho, psi)?;
    let bp = sinsemilla_hash_to_point(&note_q(), &chunks)?;
    Some(bp + note_commit_r() * rcm)
}

/// Exact 52 `K`-bit chunks for `MerkleCRH^Orchard(l, left, right)`:
/// `l[10] || left[255] || right[255]` = 520 bits (`merkleChunks` in `Sinsemilla.lean`).
pub fn merkle_chunks(level: u16, left: pallas::Base, right: pallas::Base) -> Vec<u16> {
    assert!(level < 1024, "Merkle level must fit in 10 bits");
    let mut packer = BitPacker::new();
    packer.push_u64_le(level as u64, 10);
    packer.push_fp_le(left, 255);
    packer.push_fp_le(right, 255);
    packer.into_chunks(52)
}

/// Exact `MerkleCRH^Orchard(level, left, right) = SinsemillaHash(merkleQ, merkleChunks(...))`.
pub fn merkle_crh(level: u16, left: pallas::Base, right: pallas::Base) -> Option<pallas::Base> {
    let chunks = merkle_chunks(level, left, right);
    sinsemilla_hash(&merkle_q(), &chunks)
}

/// Compute the depth-32 Orchard / Ironwood Sinsemilla Merkle root from leaf `cm_x`,
/// 32 sibling hashes `siblings`, and 32 position bits `position_bits` (`false` = current node
/// is left child, `true` = current node is right child), matching `ExactMerklePathData`
/// in `Zcash/Circuits/Sinsemilla/Merkle.lean`.
pub fn compute_merkle_root(
    cm_x: pallas::Base,
    siblings: &[pallas::Base; MERKLE_DEPTH],
    position_bits: &[bool; MERKLE_DEPTH],
) -> Option<pallas::Base> {
    let mut cur = cm_x;
    for level in 0..MERKLE_DEPTH {
        let (left, right) = if position_bits[level] {
            (siblings[level], cur)
        } else {
            (cur, siblings[level])
        };
        cur = merkle_crh(level as u16, left, right)?;
    }
    Some(cur)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ff::Field;
    use group::prime::PrimeCurveAffine;

    #[test]
    fn all_1024_sinsemilla_generators_decode_on_pallas() {
        for m in 0..1024u16 {
            let pt = sinsemilla_s(m);
            assert!(!bool::from(pt.is_identity()));
        }
    }

    #[test]
    fn incomplete_add_rejects_identity_and_colliding_x() {
        let p = sinsemilla_s(0);
        let q = sinsemilla_s(1);
        assert!(incomplete_add(&pallas::Point::identity(), &p).is_none());
        assert!(incomplete_add(&p, &pallas::Point::identity()).is_none());
        assert!(incomplete_add(&p, &p).is_none());
        assert!(incomplete_add(&p, &(-p)).is_none());
        let sum = incomplete_add(&p, &q).expect("distinct x must succeed");
        assert_eq!(sum, p + q);
    }

    #[test]
    fn jacobian_incomplete_add_and_sinsemilla_step_match_affine_reference() {
        fn affine_incomplete_add_ref(
            a: &pallas::Point,
            b: &pallas::Point,
        ) -> Option<pallas::Point> {
            let (ax, _) = affine_coords(a)?;
            let (bx, _) = affine_coords(b)?;
            if ax == bx {
                return None;
            }
            Some(*a + *b)
        }

        fn affine_sinsemilla_step_ref(acc: &pallas::Point, m: u16) -> Option<pallas::Point> {
            let sm = sinsemilla_s(m);
            let t = affine_incomplete_add_ref(acc, &sm)?;
            affine_incomplete_add_ref(&t, acc)
        }

        let p = sinsemilla_s(0);
        let q = sinsemilla_s(1);
        // Non-Z=1 projective points (Z != 0, Z != 1)
        let p3 = p * pallas::Scalar::from(3u64);
        let q5 = q * pallas::Scalar::from(5u64);
        let (_, _, p3_z) = p3.jacobian_coordinates();
        let (_, _, q5_z) = q5.jacobian_coordinates();
        assert_ne!(p3_z, pallas::Base::ZERO);
        assert_ne!(p3_z, pallas::Base::ONE);
        assert_ne!(q5_z, pallas::Base::ZERO);
        assert_ne!(q5_z, pallas::Base::ONE);

        // Identity, doubling (p * 3), negation (-(p * 3)), and non-Z=1 additions
        let id = pallas::Point::identity();
        let cases = [
            (id, p3),
            (p3, id),
            (id, id),
            (p3, p3),
            (p3, -p3),
            (p3, q5),
            (q5, p3),
            (p3 + q5, p3 - q5),
        ];
        for (a, b) in cases {
            assert_eq!(incomplete_add(&a, &b), affine_incomplete_add_ref(&a, &b));
        }

        // Mixed Jacobian + Affine LHS/RHS edge cases
        let sm = sinsemilla_s_affine(7);
        let sm_pt = sinsemilla_s(7);
        let neg_sm_aff = -(*sm);
        // Construct a projective (Z != 1) point with exact same affine x as S(7):
        // Note: sm_pt + q5 - q5 has non-trivial projective Z coordinates.
        let sm_proj = (sm_pt + q5) - q5;
        let (_, _, sm_proj_z) = sm_proj.jacobian_coordinates();
        assert_ne!(sm_proj_z, pallas::Base::ONE);

        assert_eq!(
            incomplete_add_affine_rhs(&id, sm),
            affine_incomplete_add_ref(&id, &sm_pt)
        );
        assert_eq!(
            incomplete_add_affine_rhs(&p3, &pallas::Affine::identity()),
            None
        );
        assert_eq!(
            incomplete_add_affine_rhs(&sm_proj, sm),
            affine_incomplete_add_ref(&sm_proj, &sm_pt)
        );
        assert_eq!(
            incomplete_add_affine_rhs(&sm_proj, &neg_sm_aff),
            affine_incomplete_add_ref(&sm_proj, &(-sm_pt))
        );
        assert_eq!(
            incomplete_add_affine_rhs(&p3, sm),
            affine_incomplete_add_ref(&p3, &sm_pt)
        );

        // sinsemilla_step parity on identity, collision, and non-Z=1 accumulators
        for m in [0u16, 7, 512, 1023] {
            assert_eq!(sinsemilla_step(&id, m), affine_sinsemilla_step_ref(&id, m));
            assert_eq!(sinsemilla_step(&p3, m), affine_sinsemilla_step_ref(&p3, m));
            assert_eq!(sinsemilla_step(&q5, m), affine_sinsemilla_step_ref(&q5, m));
            let s_m = sinsemilla_s(m);
            assert_eq!(
                sinsemilla_step(&s_m, m),
                affine_sinsemilla_step_ref(&s_m, m)
            );
            assert_eq!(
                sinsemilla_step(&(-s_m), m),
                affine_sinsemilla_step_ref(&(-s_m), m)
            );
        }
    }

    #[test]
    fn commit_ivk_note_commit_and_merkle_crh_execute_cleanly() {
        let g = pallas::Point::generator();
        let ak = g * pallas::Scalar::from(17u64);
        let nk = pallas::Base::from(12345u64);
        let rivk = pallas::Scalar::from(6789u64);

        let ivk = commit_ivk(extract_p(&ak), nk, rivk).expect("commit_ivk defined");
        assert_ne!(ivk, pallas::Base::ZERO);

        let gd = g * pallas::Scalar::from(5u64);
        let pkd = gd * crate::ironwood_crypto::base_to_scalar_mod_q(ivk);
        let cm = note_commit(
            &gd,
            &pkd,
            50_000_000,
            pallas::Base::from(99u64),
            pallas::Base::from(101u64),
            pallas::Scalar::from(202u64),
        )
        .expect("note_commit defined");
        assert!(!bool::from(cm.is_identity()));

        let mut siblings = [pallas::Base::ZERO; MERKLE_DEPTH];
        let mut pos = [false; MERKLE_DEPTH];
        for i in 0..MERKLE_DEPTH {
            siblings[i] = pallas::Base::from((i as u64) + 1000);
            pos[i] = (i & 1) == 1;
        }
        let root = compute_merkle_root(extract_p(&cm), &siblings, &pos)
            .expect("depth-32 merkle root defined");
        assert_ne!(root, pallas::Base::ZERO);

        // Changing a single bit in position changes the root
        pos[7] = !pos[7];
        let root2 = compute_merkle_root(extract_p(&cm), &siblings, &pos).unwrap();
        assert_ne!(root, root2);
    }
}
