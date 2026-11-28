//! Authentic Zcash Ironwood (NU6.3) / Orchard cryptographic primitives over `pasta_curves::pallas`,
//! matching the formally verified specifications in `zcash/ironwood`:
//! - `Zcash/Circuits/Poseidon/{Constants,Pow5,Permute,Hash}.lean` (`P128Pow5T3`)
//! - `Zcash/Circuits/Action/{Spec,DeriveNullifier,RealBases}.lean`
//! - `Zcash/Circuits/Ecc/MulFixed/Certs/{NullifierK,ValueCommitV,ValueCommitR,SpendAuthG}.lean`

use ff::{Field, PrimeField};
use group::Group;
use pasta_curves::{arithmetic::CurveAffine, pallas};

use crate::poseidon_constants::{MDS_RAW, ROUND_CONSTANTS_RAW};
use crate::sinsemilla::{commit_ivk, compute_merkle_root, note_commit};
use crate::types::{IronwoodActionPublic, MERKLE_DEPTH};

/// Construct a `pallas::Base` element from 4 little-endian 64-bit limbs (`fromRaw` in `zcash/ironwood`).
pub fn fp_from_raw(limbs: [u64; 4]) -> pallas::Base {
    pallas::Base::from_raw(limbs)
}

/// Parse a decimal string into `pallas::Base`.
pub fn fp_from_dec(s: &str) -> pallas::Base {
    pallas::Base::from_str_vartime(s).expect("valid decimal pallas::Base constant")
}

/// Construct a verified on-curve `pallas::Point` from decimal affine coordinates `(x, y)`.
pub fn pallas_point_from_dec(x_dec: &str, y_dec: &str) -> pallas::Point {
    let x = fp_from_dec(x_dec);
    let y = fp_from_dec(y_dec);
    let aff = pallas::Affine::from_xy(x, y);
    assert!(bool::from(aff.is_some()), "point must lie on Pallas curve");
    pallas::Point::from(aff.unwrap())
}

/// Extract the affine x-coordinate of a non-identity `pallas::Point` (returns `0` for identity),
/// matching Orchard's `Extract_P`.
pub fn extract_p(pt: &pallas::Point) -> pallas::Base {
    let aff = pallas::Affine::from(*pt);
    let coords = aff.coordinates();
    if bool::from(coords.is_some()) {
        *coords.unwrap().x()
    } else {
        pallas::Base::ZERO
    }
}

/// Convert a `pallas::Base` element into `pallas::Scalar` by interpreting its canonical integer
/// representative modulo `pallas::Scalar::MODULUS` (`(x.val : Fq)` in `zcash/ironwood`).
pub fn base_to_scalar_mod_q(x: pallas::Base) -> pallas::Scalar {
    let repr = x.to_repr();
    // Pallas base field p = 0x40000000000000000000000000000000224698fc094cf91b992d30ed00000001
    // Pallas scalar field q = 0x40000000000000000000000000000000224698fc0994a8dd8c46eb2100000001
    // Notice p < q! So EVERY canonical element of pallas::Base fits strictly inside pallas::Scalar!
    pallas::Scalar::from_repr(repr).expect("every canonical pallas::Base < pallas::Scalar modulus")
}

/// Deployed Ironwood / Orchard `NullifierK` fixed base (`Certs/NullifierK.lean`).
pub fn nullifier_k() -> pallas::Point {
    pallas_point_from_dec(
        "17144890976040313974462754624161095328261290075490099718273142830262355741301",
        "9661337292872073193100428608853316471968232023361741282759000480983323509196",
    )
}

/// Deployed Ironwood / Orchard `ValueCommitV` fixed base (`Certs/ValueCommitV.lean`).
pub fn value_commit_v() -> pallas::Point {
    pallas_point_from_dec(
        "21457208314186520936880902219424053485005045883401337627148481900742711001959",
        "20379375922573002911833717643813254676246486412159279022689151936901102105230",
    )
}

/// Deployed Ironwood / Orchard `ValueCommitR` fixed base (`Certs/ValueCommitR.lean`).
pub fn value_commit_r() -> pallas::Point {
    pallas_point_from_dec(
        "3597772235883004661259329170144280297379687592370687591147658848249887611537",
        "16317546749781193797530044795837656238506071957562073482938086095508632426954",
    )
}

/// Deployed Ironwood / Orchard `SpendAuthG` fixed base (`Certs/SpendAuthG.lean`).
pub fn spend_auth_g() -> pallas::Point {
    pallas_point_from_dec(
        "25027635063850382358429654596649554085117301901282348152423547104939793041763",
        "12128007492603938773365931378340937928001494939630793217712875072231079427017",
    )
}

/// Deployed Sinsemilla `Q_MERKLE_CRH` (`Action/RealBases.lean`).
pub fn merkle_q() -> pallas::Point {
    pallas_point_from_dec(
        "9991206725476878888751475603038274618448000607209514551456795194094072219296",
        "24209798415301550423396126020228723009317736024280831393239261884225294625378",
    )
}

/// Deployed Sinsemilla `Q_COMMIT_IVK_M_GENERATOR` (`Action/RealBases.lean`).
pub fn ivk_q() -> pallas::Point {
    pallas_point_from_dec(
        "2593820817260930114322133467408868473290945477826616247349533151445648376562",
        "12214744946019415453501880094709511126888074367290315326445800415816181472958",
    )
}

/// Deployed Sinsemilla `Q_NOTE_COMMITMENT_M_GENERATOR` (`Action/RealBases.lean`).
pub fn note_q() -> pallas::Point {
    pallas_point_from_dec(
        "10629404576683096409262958701336170057000067777256141967953463442979689100381",
        "22898949290933268079297281211505753011910178734473470279111609228438645877859",
    )
}

/// Deployed Ironwood / Orchard `CommitIvkR` fixed base (`Certs/CommitIvkR.lean`).
pub fn commit_ivk_r() -> pallas::Point {
    pallas_point_from_dec(
        "17022113834174368664964072539940476916905682548990455171271428285673934201112",
        "18912017636736613471143674001158885358143653198146604093009134371854861983145",
    )
}

/// Deployed Ironwood / Orchard `NoteCommitR` fixed base (`Certs/NoteCommitR.lean`).
pub fn note_commit_r() -> pallas::Point {
    pallas_point_from_dec(
        "17502433695644481444785977856966854265310331039772160001849803703443502427667",
        "27531606546556235994383748883097777001194017792923801570415255878186539366371",
    )
}

#[inline]
fn pow5(x: pallas::Base) -> pallas::Base {
    let x2 = x.square();
    let x4 = x2.square();
    x4 * x
}

#[inline]
fn apply_mds(s: [pallas::Base; 3]) -> [pallas::Base; 3] {
    let mut out = [pallas::Base::ZERO; 3];
    for i in 0..3 {
        let mut acc = pallas::Base::ZERO;
        for j in 0..3 {
            acc += fp_from_raw(MDS_RAW[i][j]) * s[j];
        }
        out[i] = acc;
    }
    out
}

/// Exact Zcash Orchard/Ironwood `P128Pow5T3` Poseidon permutation over `pallas::Base`:
/// 4 full rounds -> 56 partial rounds (S-box on lane 0) -> 4 full rounds.
pub fn poseidon_permute(mut state: [pallas::Base; 3]) -> [pallas::Base; 3] {
    // Rounds 0..4: full rounds
    for rc in ROUND_CONSTANTS_RAW.iter().take(4) {
        for i in 0..3 {
            state[i] = pow5(state[i] + fp_from_raw(rc[i]));
        }
        state = apply_mds(state);
    }
    // Rounds 4..60: partial rounds (S-box on lane 0 only)
    for rc in ROUND_CONSTANTS_RAW.iter().take(60).skip(4) {
        state[0] = pow5(state[0] + fp_from_raw(rc[0]));
        state[1] += fp_from_raw(rc[1]);
        state[2] += fp_from_raw(rc[2]);
        state = apply_mds(state);
    }
    // Rounds 60..64: full rounds
    for rc in ROUND_CONSTANTS_RAW.iter().skip(60) {
        for i in 0..3 {
            state[i] = pow5(state[i] + fp_from_raw(rc[i]));
        }
        state = apply_mds(state);
    }
    state
}

/// Exact Orchard/Ironwood `Poseidon::Hash<ConstantLength<2>>` over `pallas::Base`
/// with domain-separated capacity `2 * 2^64` (`Zcash/Circuits/Poseidon/Hash.lean`).
pub fn poseidon_hash_2(a: pallas::Base, b: pallas::Base) -> pallas::Base {
    // Capacity = 2 * 2^64 = [0, 2, 0, 0] in little-endian u64 limbs
    let cap = fp_from_raw([0, 2, 0, 0]);
    let out = poseidon_permute([a, b, cap]);
    out[0]
}

/// Exact Ironwood / Orchard nullifier derivation (`Zcash/Circuits/Action/DeriveNullifier.lean`):
/// `nf = Extract_P(cm + (Poseidon_2(nk, rho) + psi) • NullifierK)`.
pub fn derive_nullifier(
    nk: pallas::Base,
    rho: pallas::Base,
    psi: pallas::Base,
    cm: pallas::Point,
) -> pallas::Base {
    let prf = poseidon_hash_2(nk, rho);
    let scalar = base_to_scalar_mod_q(prf + psi);
    extract_p(&(cm + nullifier_k() * scalar))
}

/// Exact Ironwood / Orchard value commitment (`Zcash/Circuits/Action/Spec.lean`):
/// `cv_net = (v_old - v_new) • ValueCommitV + rcv • ValueCommitR`.
pub fn value_commit(v_old: u64, v_new: u64, rcv: pallas::Scalar) -> pallas::Point {
    let mag_term = if v_old >= v_new {
        value_commit_v() * pallas::Scalar::from(v_old - v_new)
    } else {
        -(value_commit_v() * pallas::Scalar::from(v_new - v_old))
    };
    mag_term + value_commit_r() * rcv
}

/// Exact Ironwood / Orchard randomized spend validating key (`Zcash/Circuits/Action/Spec.lean`):
/// `rk = alpha • SpendAuthG + ak`.
pub fn spend_auth_rk(ak: pallas::Point, alpha: pallas::Scalar) -> pallas::Point {
    spend_auth_g() * alpha + ak
}

/// Core Ironwood Action witness checked against `ActionSpec` (`Zcash/Circuits/Action/Spec.lean`).
#[derive(Clone, Debug)]
pub struct IronwoodActionCoreWitness {
    pub v_old: u64,
    pub v_new: u64,
    pub rcv: pallas::Scalar,
    pub nk: pallas::Base,
    pub rho_old: pallas::Base,
    pub psi_old: pallas::Base,
    pub cm_old: pallas::Point,
    pub ak: pallas::Point,
    pub alpha: pallas::Scalar,
    pub gd_old: pallas::Point,
    pub pkd_old: pallas::Point,
    pub gd_new: pallas::Point,
    pub pkd_new: pallas::Point,
}

impl IronwoodActionCoreWitness {
    /// Check the core algebraic equations of `Zcash.Circuits.Action.ActionSpec`,
    /// including NU6.3 cross-address binding (`disable_cross_address`).
    pub fn satisfies_core_spec(
        &self,
        public: &IronwoodActionPublic,
        disable_cross_address: bool,
    ) -> bool {
        if value_commit(self.v_old, self.v_new, self.rcv) != public.cv_net {
            return false;
        }
        if derive_nullifier(self.nk, self.rho_old, self.psi_old, self.cm_old) != public.nf_old {
            return false;
        }
        if spend_auth_rk(self.ak, self.alpha) != public.rk {
            return false;
        }
        if !public.enable_spends && self.v_old != 0 {
            return false;
        }
        if !public.enable_outputs && self.v_new != 0 {
            return false;
        }
        if disable_cross_address && (self.gd_old != self.gd_new || self.pkd_old != self.pkd_new) {
            return false;
        }
        true
    }
}

/// Complete Zcash Ironwood (NU6.3) Action witness satisfying every equation of
/// `Zcash.Circuits.Action.ActionSpec` in `zcash/ironwood`:
/// - `ValueCommit` (`cv_net`)
/// - `CommitIvk` & diversified address derivation (`pkd_old = ivk • gd_old`)
/// - `NoteCommit` for both spent note (`cm_old`) and created note (`cm_x` with `rho_new = nf_old`)
/// - `Poseidon` (`P128Pow5T3`) nullifier derivation (`nf_old`)
/// - `SpendAuth` (`rk = alpha • SpendAuthG + ak`)
/// - Depth-32 Sinsemilla `MerkleCRH` path and dummy-spend anchor check (`v_old * (root - anchor) == 0`)
/// - Spend/output enable flags and post-NU6.3 cross-address binding.
#[derive(Clone, Debug)]
pub struct FullIronwoodActionWitness {
    pub v_old: u64,
    pub v_new: u64,
    pub rcv: pallas::Scalar,
    pub ak: pallas::Point,
    pub alpha: pallas::Scalar,
    pub nk: pallas::Base,
    pub rivk: pallas::Scalar,
    pub gd_old: pallas::Point,
    pub pkd_old: pallas::Point,
    pub rho_old: pallas::Base,
    pub psi_old: pallas::Base,
    pub rcm_old: pallas::Scalar,
    pub gd_new: pallas::Point,
    pub pkd_new: pallas::Point,
    pub psi_new: pallas::Base,
    pub rcm_new: pallas::Scalar,
    pub merkle_siblings: [pallas::Base; MERKLE_DEPTH],
    pub merkle_position_bits: [bool; MERKLE_DEPTH],
}

impl FullIronwoodActionWitness {
    /// Construct a deterministic, fully valid sample Ironwood (NU6.3) Action witness
    /// (with matching diversified address when `same_address = true`, or distinct output
    /// address when `same_address = false`).
    pub fn sample(seed: u64, v_old: u64, v_new: u64, same_address: bool) -> Self {
        let g = pallas::Point::generator();
        let ak = g * pallas::Scalar::from(seed.wrapping_add(17));
        let alpha = pallas::Scalar::from(seed.wrapping_add(43));
        let nk = pallas::Base::from(seed.wrapping_add(111_222));
        let rivk = pallas::Scalar::from(seed.wrapping_add(222_333));
        let rcv = pallas::Scalar::from(seed.wrapping_add(987_654));

        let ivk = commit_ivk(extract_p(&ak), nk, rivk).expect("sample CommitIvk defined");
        let gd_old = g * pallas::Scalar::from(seed.wrapping_add(5));
        let pkd_old = gd_old * base_to_scalar_mod_q(ivk);

        let (gd_new, pkd_new) = if same_address {
            (gd_old, pkd_old)
        } else {
            let gd2 = g * pallas::Scalar::from(seed.wrapping_add(19));
            let pkd2 = gd2 * pallas::Scalar::from(seed.wrapping_add(23));
            (gd2, pkd2)
        };

        let mut merkle_siblings = [pallas::Base::ZERO; MERKLE_DEPTH];
        let mut merkle_position_bits = [false; MERKLE_DEPTH];
        for i in 0..MERKLE_DEPTH {
            merkle_siblings[i] = pallas::Base::from(seed.wrapping_add((i as u64 + 1) * 7919));
            merkle_position_bits[i] = ((seed >> (i % 64)) ^ (i as u64)) & 1 == 1;
        }

        Self {
            v_old,
            v_new,
            rcv,
            ak,
            alpha,
            nk,
            rivk,
            gd_old,
            pkd_old,
            rho_old: pallas::Base::from(seed.wrapping_add(333_444)),
            psi_old: pallas::Base::from(seed.wrapping_add(555_666)),
            rcm_old: pallas::Scalar::from(seed.wrapping_add(777_888)),
            gd_new,
            pkd_new,
            psi_new: pallas::Base::from(seed.wrapping_add(888_999)),
            rcm_new: pallas::Scalar::from(seed.wrapping_add(999_111)),
            merkle_siblings,
            merkle_position_bits,
        }
    }

    /// Derive the unique authentic `IronwoodActionPublic` implied by this witness.
    pub fn derive_public(
        &self,
        enable_spends: bool,
        enable_outputs: bool,
    ) -> Option<IronwoodActionPublic> {
        let cm_old = note_commit(
            &self.gd_old,
            &self.pkd_old,
            self.v_old,
            self.rho_old,
            self.psi_old,
            self.rcm_old,
        )?;
        let nf_old = derive_nullifier(self.nk, self.rho_old, self.psi_old, cm_old);
        let cm_new = note_commit(
            &self.gd_new,
            &self.pkd_new,
            self.v_new,
            nf_old,
            self.psi_new,
            self.rcm_new,
        )?;
        let rt = compute_merkle_root(
            extract_p(&cm_old),
            &self.merkle_siblings,
            &self.merkle_position_bits,
        )?;
        Some(IronwoodActionPublic {
            rt,
            cv_net: value_commit(self.v_old, self.v_new, self.rcv),
            nf_old,
            rk: spend_auth_rk(self.ak, self.alpha),
            cm_x: extract_p(&cm_new),
            enable_spends,
            enable_outputs,
        })
    }

    /// Verify every single conjunct of `Zcash.Circuits.Action.ActionSpec` (`Spec.lean`).
    pub fn satisfies_full_action_spec(
        &self,
        public: &IronwoodActionPublic,
        disable_cross_address: bool,
    ) -> bool {
        // 1. All witnessed points must be proper non-identity curve points.
        for pt in [
            &self.gd_old,
            &self.ak,
            &self.pkd_old,
            &self.gd_new,
            &self.pkd_new,
        ] {
            if bool::from(pt.is_identity()) {
                return false;
            }
        }

        // 2. Value-commitment integrity: cv_net = (v_old - v_new) • V + rcv • R
        if value_commit(self.v_old, self.v_new, self.rcv) != public.cv_net {
            return false;
        }

        // 3. Diversified-address integrity via Sinsemilla CommitIvk
        let Some(ivk) = commit_ivk(extract_p(&self.ak), self.nk, self.rivk) else {
            return false;
        };
        if self.pkd_old != self.gd_old * base_to_scalar_mod_q(ivk) {
            return false;
        }

        // 4. Old note-commitment integrity via Sinsemilla NoteCommit
        let Some(cm_old) = note_commit(
            &self.gd_old,
            &self.pkd_old,
            self.v_old,
            self.rho_old,
            self.psi_old,
            self.rcm_old,
        ) else {
            return false;
        };

        // 5. Nullifier integrity via P128Pow5T3 Poseidon
        if derive_nullifier(self.nk, self.rho_old, self.psi_old, cm_old) != public.nf_old {
            return false;
        }

        // 6. Spend authority: rk = alpha • SpendAuthG + ak
        if spend_auth_rk(self.ak, self.alpha) != public.rk {
            return false;
        }

        // 7. New note-commitment integrity with rho_new = nf_old
        let Some(cm_new) = note_commit(
            &self.gd_new,
            &self.pkd_new,
            self.v_new,
            public.nf_old,
            self.psi_new,
            self.rcm_new,
        ) else {
            return false;
        };
        if extract_p(&cm_new) != public.cm_x {
            return false;
        }

        // 8. Depth-32 Sinsemilla Merkle path & dummy-spend anchor check:
        //    v_old * (root - anchor) == 0
        let Some(root) = compute_merkle_root(
            extract_p(&cm_old),
            &self.merkle_siblings,
            &self.merkle_position_bits,
        ) else {
            return false;
        };
        if self.v_old != 0 && root != public.rt {
            return false;
        }

        // 9. Spend / output enable flags
        if !public.enable_spends && self.v_old != 0 {
            return false;
        }
        if !public.enable_outputs && self.v_new != 0 {
            return false;
        }

        // 10. Post-NU6.3 cross-address binding
        if disable_cross_address && (self.gd_old != self.gd_new || self.pkd_old != self.pkd_new) {
            return false;
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployed_ironwood_bases_are_on_pallas_and_non_identity() {
        for pt in [
            nullifier_k(),
            value_commit_v(),
            value_commit_r(),
            spend_auth_g(),
            merkle_q(),
            ivk_q(),
            note_q(),
            commit_ivk_r(),
            note_commit_r(),
        ] {
            assert!(!bool::from(pt.is_identity()));
        }
    }

    #[test]
    fn full_ironwood_action_spec_verifies_and_catches_every_tamper() {
        let wit = FullIronwoodActionWitness::sample(42, 120_000_000, 45_000_000, true);
        let public = wit
            .derive_public(true, true)
            .expect("authentic Ironwood public inputs");

        assert!(wit.satisfies_full_action_spec(&public, true));

        // Tampering anchor fails when v_old > 0
        let mut bad_anchor = public.clone();
        bad_anchor.rt += pallas::Base::ONE;
        assert!(!wit.satisfies_full_action_spec(&bad_anchor, true));

        // Dummy spend (v_old == 0) bypasses anchor check per Spec.lean
        let dummy_wit = FullIronwoodActionWitness::sample(7, 0, 0, true);
        let mut dummy_pub = dummy_wit.derive_public(false, false).unwrap();
        dummy_pub.rt += pallas::Base::ONE;
        assert!(dummy_wit.satisfies_full_action_spec(&dummy_pub, true));

        // Tampering cm_x fails new note commitment check
        let mut bad_cmx = public.clone();
        bad_cmx.cm_x += pallas::Base::ONE;
        assert!(!wit.satisfies_full_action_spec(&bad_cmx, true));

        // Tampering Merkle sibling fails root check
        let mut bad_merkle = wit.clone();
        bad_merkle.merkle_siblings[15] += pallas::Base::ONE;
        assert!(!bad_merkle.satisfies_full_action_spec(&public, true));

        // Cross-address action allowed when disable_cross_address=false, rejected when true
        let cross_wit = FullIronwoodActionWitness::sample(99, 50_000, 20_000, false);
        let cross_pub = cross_wit.derive_public(true, true).unwrap();
        assert!(cross_wit.satisfies_full_action_spec(&cross_pub, false));
        assert!(!cross_wit.satisfies_full_action_spec(&cross_pub, true));

        // Disabling spends rejects v_old > 0
        let mut no_spends = public.clone();
        no_spends.enable_spends = false;
        assert!(!wit.satisfies_full_action_spec(&no_spends, true));
    }

    #[test]
    fn ironwood_poseidon_nullifier_and_action_core_spec_work() {
        let g = pallas::Point::generator();
        let wit = IronwoodActionCoreWitness {
            v_old: 120_000_000,
            v_new: 45_000_000,
            rcv: pallas::Scalar::from(987_654u64),
            nk: pallas::Base::from(111_222u64),
            rho_old: pallas::Base::from(333_444u64),
            psi_old: pallas::Base::from(555_666u64),
            cm_old: g * pallas::Scalar::from(17u64),
            ak: g * pallas::Scalar::from(29u64),
            alpha: pallas::Scalar::from(43u64),
            gd_old: g * pallas::Scalar::from(5u64),
            pkd_old: g * pallas::Scalar::from(9u64),
            gd_new: g * pallas::Scalar::from(5u64),
            pkd_new: g * pallas::Scalar::from(9u64),
        };

        let public = IronwoodActionPublic {
            rt: pallas::Base::from(1u64),
            cv_net: value_commit(wit.v_old, wit.v_new, wit.rcv),
            nf_old: derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, wit.cm_old),
            rk: spend_auth_rk(wit.ak, wit.alpha),
            cm_x: extract_p(&(g * pallas::Scalar::from(99u64))),
            enable_spends: true,
            enable_outputs: true,
        };

        assert!(wit.satisfies_core_spec(&public, true));

        // NU6.3 cross-address check catches mismatched gd_new
        let mut cross_wit = wit.clone();
        cross_wit.gd_new = g * pallas::Scalar::from(6u64);
        assert!(cross_wit.satisfies_core_spec(&public, false));
        assert!(!cross_wit.satisfies_core_spec(&public, true));

        // Wrong nullifier breaks spec
        let mut bad_pub = public;
        bad_pub.nf_old += pallas::Base::ONE;
        assert!(!wit.satisfies_core_spec(&bad_pub, true));
    }
}
