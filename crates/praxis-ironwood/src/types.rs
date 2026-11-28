use ark_bn254::Fr as Bn254Fr;
use ark_ff::PrimeField;
use ff::PrimeField as FfPrimeField;
use group::GroupEncoding;
use pasta_curves::pallas;

/// Ironwood / Orchard Merkle tree depth (`Zcash.Circuits.Specs.merkleDepth`).
pub const MERKLE_DEPTH: usize = 32;

/// Ironwood Action public inputs, mirroring `Zcash.Circuits.Specs.ActionPublic`
/// in `zcash/ironwood` (`Zcash/Circuits/Specs/Types.lean`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodActionPublic {
    /// Merkle tree anchor `rt` in Pallas base field `F_p`.
    pub rt: pallas::Base,
    /// Net value commitment `cv_net` on Pallas.
    pub cv_net: pallas::Point,
    /// Revealed nullifier `nf_old` in `F_p`.
    pub nf_old: pallas::Base,
    /// Randomized spend validating key `rk` on Pallas.
    pub rk: pallas::Point,
    /// Extracted note commitment x-coordinate `cm_x` in `F_p`.
    pub cm_x: pallas::Base,
    /// Whether spends are enabled for this bundle.
    pub enable_spends: bool,
    /// Whether outputs are enabled for this bundle.
    pub enable_outputs: bool,
}

/// Ironwood note fields, mirroring `Zcash.Circuits.Specs.Note`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodNote {
    pub d: pallas::Base,
    pub pk_d: pallas::Point,
    pub value: u64,
    pub rho: pallas::Base,
    pub rseed: pallas::Base,
}

/// Depth-32 Ironwood Merkle path, mirroring `Zcash.Circuits.Specs.MerklePath`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodMerklePath {
    pub siblings: [pallas::Base; MERKLE_DEPTH],
    pub pos: [bool; MERKLE_DEPTH],
}

impl IronwoodActionPublic {
    /// Canonical 256-bit BLAKE3 commitment to all public fields of an Ironwood Action.
    pub fn canonical_bytes(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/ironwood/action-public/v1");
        h.update(self.rt.to_repr().as_ref());
        h.update(self.cv_net.to_bytes().as_ref());
        h.update(self.nf_old.to_repr().as_ref());
        h.update(self.rk.to_bytes().as_ref());
        h.update(self.cm_x.to_repr().as_ref());
        h.update(&[self.enable_spends as u8, self.enable_outputs as u8]);
        *h.finalize().as_bytes()
    }

    /// Map the Ironwood Action public inputs into a BN254 `Fr` public-input digest
    /// for outer BN254 Groth16 / Praxis statements.
    pub fn digest_bn254(&self) -> Bn254Fr {
        Bn254Fr::from_le_bytes_mod_order(&self.canonical_bytes())
    }
}

/// Convert a Pallas base field element into a BN254 scalar via canonical little-endian reduction
/// (for domain-separated outer-circuit commitments; non-native arithmetic gadgets should instead
/// represent Pallas limbs directly).
pub fn pallas_base_to_bn254_digest(x: &pallas::Base) -> Bn254Fr {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/ironwood/pallas-fp/v1");
    h.update(x.to_repr().as_ref());
    Bn254Fr::from_le_bytes_mod_order(h.finalize().as_bytes())
}
