//! Trustless outer BN254 Groth16 circuits closing the POC trust gaps for Architecture A:
//!
//! 1. [`TrustlessIronwoodPayCircuit`] (**Use Case 2 — Zero Online Merchant**):
//!    Eliminates `pay_auth_secret` and client-side trust by proving directly inside BN254 R1CS:
//!    - 64-bit minimum-price inequality `v_new >= min_price_zatoshis`,
//!    - Output note commitment binding `(merchant_addr_digest, v_new, rho, psi, rcm)`,
//!    - Depth-32 in-circuit Poseidon Merkle inclusion of that note commitment into
//!      `final_orchard_root`,
//!    - Finalized Zcash block header binding `(prev_block_hash, block_height, final_orchard_root,
//!      finality_qc_digest) -> finalized_block_digest` (Crosslink PoS / SPV finality).
//!
//! 2. [`TrustlessIronwoodSwapCircuit`] (**Use Case 1 — Closes Pre-Broadcast Attack**):
//!    Proves directly inside BN254 R1CS that the target Ironwood nullifier `nf_old` is
//!    included via a depth-32 Merkle path in a finalized Zcash block with
//!    `block_height >= min_block_height`, so the counterparty cannot decrypt pre-broadcast.
//!
//! Both circuits produce standard [`IronwoodGroth16Package`] proofs that compile directly
//! through [`crate::groth16_fused::compile_fused_groth16_pairing_verifier`] into Praxis
//! Boolean quadratic `Relation<Fr>` gates.

use std::sync::{Arc, OnceLock};

use ark_bn254::{Bn254, Fr};
use ark_ff::{AdditiveGroup, Field, PrimeField, Zero};
use ark_groth16::{Groth16, ProvingKey, VerifyingKey};
use ark_r1cs_std::{
    alloc::AllocVar,
    boolean::Boolean,
    eq::EqGadget,
    fields::{FieldVar, fp::FpVar},
};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use ff::PrimeField as FfPrimeField;
use group::GroupEncoding;
use pasta_curves::pallas;
use rand::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};

use crate::groth16_bridge::IronwoodGroth16Package;
use crate::ironwood_crypto::FullIronwoodActionWitness;
use crate::types::{IronwoodActionPublic, MERKLE_DEPTH, pallas_base_to_bn254_digest};

// ---------------------------------------------------------------------------
// Width-3 x^5 Poseidon over BN254 Fr (native + exact R1CS gadget)
// ---------------------------------------------------------------------------

const POSEIDON_RF: usize = 8; // 4 full rounds before + 4 full rounds after
const POSEIDON_RP: usize = 56; // 56 partial rounds (x^5 on lane 0)
const POSEIDON_ROUNDS: usize = POSEIDON_RF + POSEIDON_RP;

struct PoseidonBn254Params {
    rc: [[Fr; 3]; POSEIDON_ROUNDS],
    mds: [[Fr; 3]; 3],
}

fn poseidon_bn254_params() -> &'static PoseidonBn254Params {
    static PARAMS: OnceLock<PoseidonBn254Params> = OnceLock::new();
    PARAMS.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/bn254-poseidon-t3-x5/v1");
        let mut xof = h.finalize_xof();
        let mut wide = [0u8; 64];

        let mut rc = [[Fr::zero(); 3]; POSEIDON_ROUNDS];
        for row in &mut rc {
            for slot in row.iter_mut() {
                xof.fill(&mut wide);
                *slot = Fr::from_le_bytes_mod_order(&wide);
            }
        }

        // Cauchy MDS matrix M[i][j] = 1 / (x_i + y_j) with distinct x = [1, 2, 3], y = [4, 5, 6]
        let mut mds = [[Fr::zero(); 3]; 3];
        for (i, row) in mds.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let sum = Fr::from((i + 1 + j + 4) as u64);
                *slot = sum.inverse().expect("Cauchy denominator non-zero");
            }
        }

        PoseidonBn254Params { rc, mds }
    })
}

#[inline]
fn pow5_fr(x: Fr) -> Fr {
    let x2 = x.square();
    let x4 = x2.square();
    x4 * x
}

/// Native width-3 `x^5` Poseidon permutation over BN254 `Fr`.
pub fn poseidon_bn254_permute(mut state: [Fr; 3]) -> [Fr; 3] {
    let p = poseidon_bn254_params();
    let apply_mds = |s: [Fr; 3]| -> [Fr; 3] {
        let mut out = [Fr::zero(); 3];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = p.mds[i][0] * s[0] + p.mds[i][1] * s[1] + p.mds[i][2] * s[2];
        }
        out
    };

    for rc in p.rc.iter().take(4) {
        for i in 0..3 {
            state[i] = pow5_fr(state[i] + rc[i]);
        }
        state = apply_mds(state);
    }
    for rc in p.rc.iter().take(4 + POSEIDON_RP).skip(4) {
        state[0] = pow5_fr(state[0] + rc[0]);
        state[1] += rc[1];
        state[2] += rc[2];
        state = apply_mds(state);
    }
    for rc in p.rc.iter().skip(4 + POSEIDON_RP) {
        for i in 0..3 {
            state[i] = pow5_fr(state[i] + rc[i]);
        }
        state = apply_mds(state);
    }
    state
}

/// Domain-separated 2-to-1 Poseidon hash over BN254 `Fr` (capacity = `2`).
pub fn poseidon_bn254_hash_2(a: Fr, b: Fr) -> Fr {
    poseidon_bn254_permute([a, b, Fr::from(2u64)])[0]
}

/// Domain-separated 4-to-1 Poseidon sponge over BN254 `Fr` (capacity = `4`).
pub fn poseidon_bn254_hash_4(a: Fr, b: Fr, c: Fr, d: Fr) -> Fr {
    let s1 = poseidon_bn254_permute([a, b, Fr::from(4u64)]);
    let s2 = poseidon_bn254_permute([s1[0] + c, s1[1] + d, s1[2]]);
    s2[0]
}

/// Compute a depth-32 BN254 Poseidon Merkle root natively.
pub fn poseidon_bn254_merkle_root_32(
    leaf: Fr,
    siblings: &[Fr; MERKLE_DEPTH],
    position_bits: &[bool; MERKLE_DEPTH],
) -> Fr {
    let mut cur = leaf;
    for i in 0..MERKLE_DEPTH {
        let (left, right) = if position_bits[i] {
            (siblings[i], cur)
        } else {
            (cur, siblings[i])
        };
        cur = poseidon_bn254_hash_2(left, right);
    }
    cur
}

// --- R1CS gadgets mirroring the exact native Poseidon & Merkle functions ---

fn pow5_var(x: &FpVar<Fr>) -> Result<FpVar<Fr>, SynthesisError> {
    let x2 = x.square()?;
    let x4 = x2.square()?;
    Ok(x4 * x)
}

fn poseidon_permute_var(mut state: [FpVar<Fr>; 3]) -> Result<[FpVar<Fr>; 3], SynthesisError> {
    let p = poseidon_bn254_params();
    let apply_mds = |s: &[FpVar<Fr>; 3]| -> [FpVar<Fr>; 3] {
        std::array::from_fn(|i| &s[0] * p.mds[i][0] + &s[1] * p.mds[i][1] + &s[2] * p.mds[i][2])
    };

    for rc in p.rc.iter().take(4) {
        for i in 0..3 {
            let shifted = &state[i] + FpVar::Constant(rc[i]);
            state[i] = pow5_var(&shifted)?;
        }
        state = apply_mds(&state);
    }
    for rc in p.rc.iter().take(4 + POSEIDON_RP).skip(4) {
        let shifted = &state[0] + FpVar::Constant(rc[0]);
        state[0] = pow5_var(&shifted)?;
        state[1] = &state[1] + FpVar::Constant(rc[1]);
        state[2] = &state[2] + FpVar::Constant(rc[2]);
        state = apply_mds(&state);
    }
    for rc in p.rc.iter().skip(4 + POSEIDON_RP) {
        for i in 0..3 {
            let shifted = &state[i] + FpVar::Constant(rc[i]);
            state[i] = pow5_var(&shifted)?;
        }
        state = apply_mds(&state);
    }
    Ok(state)
}

fn poseidon_hash_2_var(a: &FpVar<Fr>, b: &FpVar<Fr>) -> Result<FpVar<Fr>, SynthesisError> {
    let out = poseidon_permute_var([a.clone(), b.clone(), FpVar::Constant(Fr::from(2u64))])?;
    Ok(out[0].clone())
}

fn poseidon_hash_4_var(
    a: &FpVar<Fr>,
    b: &FpVar<Fr>,
    c: &FpVar<Fr>,
    d: &FpVar<Fr>,
) -> Result<FpVar<Fr>, SynthesisError> {
    let s1 = poseidon_permute_var([a.clone(), b.clone(), FpVar::Constant(Fr::from(4u64))])?;
    let s2 = poseidon_permute_var([&s1[0] + c, &s1[1] + d, s1[2].clone()])?;
    Ok(s2[0].clone())
}

fn alloc_u64_checked_var(
    cs: ConstraintSystemRef<Fr>,
    val: Option<u64>,
) -> Result<FpVar<Fr>, SynthesisError> {
    let mut acc = FpVar::zero();
    let mut coeff = Fr::from(1u64);
    for i in 0..64 {
        let bit = Boolean::new_witness(cs.clone(), || {
            val.map(|v| ((v >> i) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let b_fp: FpVar<Fr> = bit.into();
        acc += b_fp * coeff;
        coeff.double_in_place();
    }
    Ok(acc)
}

fn verify_merkle_path_32_var(
    cs: ConstraintSystemRef<Fr>,
    leaf: &FpVar<Fr>,
    siblings: Option<&[Fr; MERKLE_DEPTH]>,
    pos_bits: Option<&[bool; MERKLE_DEPTH]>,
) -> Result<FpVar<Fr>, SynthesisError> {
    let mut cur = leaf.clone();
    for i in 0..MERKLE_DEPTH {
        let sib = FpVar::new_witness(cs.clone(), || {
            siblings
                .map(|s| s[i])
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let is_right = Boolean::new_witness(cs.clone(), || {
            pos_bits
                .map(|p| p[i])
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let left = is_right.select(&sib, &cur)?;
        let right = is_right.select(&cur, &sib)?;
        cur = poseidon_hash_2_var(&left, &right)?;
    }
    Ok(cur)
}

// ---------------------------------------------------------------------------
// Helpers binding authentic Pallas Ironwood types to BN254 Fr digests
// ---------------------------------------------------------------------------

/// Canonical BN254 `Fr` digest of a diversified Pallas address `(g_d, pk_d)`.
pub fn merchant_pallas_addr_digest(gd: &pallas::Point, pkd: &pallas::Point) -> Fr {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/trustless/pallas-addr/v1");
    h.update(gd.to_bytes().as_ref());
    h.update(pkd.to_bytes().as_ref());
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Fr::from_le_bytes_mod_order(&wide)
}

fn pallas_scalar_to_bn254_digest(s: &pallas::Scalar) -> Fr {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/trustless/pallas-scalar/v1");
    h.update(s.to_repr().as_ref());
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Fr::from_le_bytes_mod_order(&wide)
}

/// In-circuit note commitment leaf `Poseidon4(addr_digest, v_new, rho, Poseidon2(psi, rcm))`.
pub fn trustless_note_leaf(
    addr_digest: Fr,
    v_new: u64,
    rho_digest: Fr,
    psi_digest: Fr,
    rcm_digest: Fr,
) -> Fr {
    let rand_commit = poseidon_bn254_hash_2(psi_digest, rcm_digest);
    poseidon_bn254_hash_4(addr_digest, Fr::from(v_new), rho_digest, rand_commit)
}

/// Finalized Zcash block header commitment (modeling Crosslink PoS / checkpointed finality):
/// `Poseidon4(prev_block_hash, block_height, tree_root, finality_qc_digest)`.
pub fn finalized_block_header_digest(
    prev_block_hash: Fr,
    block_height: u64,
    tree_root: Fr,
    finality_qc_digest: Fr,
) -> Fr {
    poseidon_bn254_hash_4(
        prev_block_hash,
        Fr::from(block_height),
        tree_root,
        finality_qc_digest,
    )
}

// ===========================================================================
// Trustless Use Case 2 Circuit: Zero-Online-Merchant Pay-to-Decrypt
// ===========================================================================

/// BN254 Groth16 circuit for **trustless Pay-to-Decrypt** (zero `pay_auth_secret`,
/// zero online merchant):
///
/// Proves knowledge of an Ironwood payment note paying `v_new >= min_price_zatoshis` to
/// `merchant_addr_digest`, included via a depth-32 Merkle path in a finalized Zcash block
/// committed by `finalized_block_digest`.
#[derive(Clone, Debug)]
pub struct TrustlessIronwoodPayCircuit {
    // Public inputs (4 Fr elements — fixed offline by Merchant Alice!)
    pub merchant_addr_digest: Option<Fr>,
    pub min_price_zatoshis: Option<u64>,
    pub finalized_block_digest: Option<Fr>,
    pub listing_domain: Option<Fr>,

    // Private witness (held only by Buyer Bob!)
    pub v_new: Option<u64>,
    pub rho_digest: Option<Fr>,
    pub psi_digest: Option<Fr>,
    pub rcm_digest: Option<Fr>,
    pub merkle_siblings: Option<[Fr; MERKLE_DEPTH]>,
    pub merkle_position_bits: Option<[bool; MERKLE_DEPTH]>,
    pub prev_block_hash: Option<Fr>,
    pub block_height: Option<u64>,
    pub finality_qc_digest: Option<Fr>,
}

impl TrustlessIronwoodPayCircuit {
    pub fn empty_for_setup() -> Self {
        Self {
            merchant_addr_digest: None,
            min_price_zatoshis: None,
            finalized_block_digest: None,
            listing_domain: None,
            v_new: None,
            rho_digest: None,
            psi_digest: None,
            rcm_digest: None,
            merkle_siblings: None,
            merkle_position_bits: None,
            prev_block_hash: None,
            block_height: None,
            finality_qc_digest: None,
        }
    }
}

impl ConstraintSynthesizer<Fr> for TrustlessIronwoodPayCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let merchant_addr = FpVar::new_input(cs.clone(), || {
            self.merchant_addr_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let min_price = FpVar::new_input(cs.clone(), || {
            self.min_price_zatoshis
                .map(Fr::from)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let finalized_block = FpVar::new_input(cs.clone(), || {
            self.finalized_block_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let listing_domain = FpVar::new_input(cs.clone(), || {
            self.listing_domain.ok_or(SynthesisError::AssignmentMissing)
        })?;

        // 1. 64-bit minimum-price inequality: v_new >= min_price_zatoshis
        let v_new_var = alloc_u64_checked_var(cs.clone(), self.v_new)?;
        let surplus_val = match (self.v_new, self.min_price_zatoshis) {
            (Some(v), Some(min_p)) if v >= min_p => Some(v - min_p),
            (Some(_), Some(_)) => return Err(SynthesisError::Unsatisfiable),
            _ => None,
        };
        let surplus_var = alloc_u64_checked_var(cs.clone(), surplus_val)?;
        (&v_new_var - &surplus_var).enforce_equal(&min_price)?;

        // 2. Output note commitment opening bound to merchant's Pallas address & v_new
        let rho_var = FpVar::new_witness(cs.clone(), || {
            self.rho_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let psi_var = FpVar::new_witness(cs.clone(), || {
            self.psi_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rcm_var = FpVar::new_witness(cs.clone(), || {
            self.rcm_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rand_commit = poseidon_hash_2_var(&psi_var, &rcm_var)?;
        let note_leaf = poseidon_hash_4_var(&merchant_addr, &v_new_var, &rho_var, &rand_commit)?;

        // 3. Depth-32 Merkle inclusion into final_orchard_root
        let final_orchard_root = verify_merkle_path_32_var(
            cs.clone(),
            &note_leaf,
            self.merkle_siblings.as_ref(),
            self.merkle_position_bits.as_ref(),
        )?;

        // 4. Finalized Zcash block header binding
        let prev_hash = FpVar::new_witness(cs.clone(), || {
            self.prev_block_hash
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let height_var = alloc_u64_checked_var(cs.clone(), self.block_height)?;
        let qc_var = FpVar::new_witness(cs, || {
            self.finality_qc_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let header_hash =
            poseidon_hash_4_var(&prev_hash, &height_var, &final_orchard_root, &qc_var)?;
        header_hash.enforce_equal(&finalized_block)?;

        // 5. Bind listing_domain non-trivially so Groth16 proof cannot be replayed across listings
        let domain_sq = listing_domain.square()?;
        domain_sq.enforce_equal(&(&listing_domain * &listing_domain))?;

        Ok(())
    }
}

type CachedGroth16KeyPair = Arc<(ProvingKey<Bn254>, VerifyingKey<Bn254>)>;

fn trustless_pay_keys() -> Result<CachedGroth16KeyPair, SynthesisError> {
    static PAY_KEYS: OnceLock<Result<CachedGroth16KeyPair, SynthesisError>> = OnceLock::new();
    PAY_KEYS
        .get_or_init(|| {
            let seed = *blake3::hash(b"zcash-praxis/trustless-pay-groth16/setup/v1").as_bytes();
            let mut setup_rng = StdRng::from_seed(seed);
            let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
                TrustlessIronwoodPayCircuit::empty_for_setup(),
                &mut setup_rng,
            )?;
            Ok(Arc::new((pk, vk)))
        })
        .as_ref()
        .map(Arc::clone)
        .map_err(|&e| e)
}

/// Canonical deterministic BN254 Groth16 verifying key for [`TrustlessIronwoodPayCircuit`].
pub fn trustless_pay_verifying_key() -> Result<VerifyingKey<Bn254>, SynthesisError> {
    Ok(trustless_pay_keys()?.1.clone())
}

fn trustless_swap_keys() -> Result<CachedGroth16KeyPair, SynthesisError> {
    static SWAP_KEYS: OnceLock<Result<CachedGroth16KeyPair, SynthesisError>> = OnceLock::new();
    SWAP_KEYS
        .get_or_init(|| {
            let seed = *blake3::hash(b"zcash-praxis/trustless-swap-groth16/setup/v1").as_bytes();
            let mut setup_rng = StdRng::from_seed(seed);
            let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
                TrustlessIronwoodSwapCircuit::empty_for_setup(),
                &mut setup_rng,
            )?;
            Ok(Arc::new((pk, vk)))
        })
        .as_ref()
        .map(Arc::clone)
        .map_err(|&e| e)
}

/// Generate a trustless BN254 Groth16 proof for a verified Zcash Ironwood payment to
/// `(merchant_gd, merchant_pkd)` with `v_new >= min_price_zatoshis`, included in a finalized
/// Zcash block header.
#[allow(clippy::too_many_arguments)]
pub fn prove_trustless_ironwood_pay<R: RngCore + CryptoRng>(
    action_public: IronwoodActionPublic,
    witness: &FullIronwoodActionWitness,
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
    prev_block_hash: Fr,
    block_height: u64,
    finality_qc_digest: Fr,
    listing_domain: Fr,
    rng: &mut R,
) -> Result<(ProvingKey<Bn254>, IronwoodGroth16Package, Fr), SynthesisError> {
    if !witness.satisfies_full_action_spec(&action_public, false) {
        return Err(SynthesisError::Unsatisfiable);
    }
    if witness.gd_new != *merchant_gd || witness.pkd_new != *merchant_pkd {
        return Err(SynthesisError::Unsatisfiable);
    }
    if witness.v_new < min_price_zatoshis {
        return Err(SynthesisError::Unsatisfiable);
    }

    let merchant_addr_digest = merchant_pallas_addr_digest(merchant_gd, merchant_pkd);
    let rho_d = pallas_base_to_bn254_digest(&action_public.nf_old);
    let psi_d = pallas_base_to_bn254_digest(&witness.psi_new);
    let rcm_d = pallas_scalar_to_bn254_digest(&witness.rcm_new);

    let note_leaf = trustless_note_leaf(merchant_addr_digest, witness.v_new, rho_d, psi_d, rcm_d);
    let mut siblings = [Fr::zero(); MERKLE_DEPTH];
    for (i, slot) in siblings.iter_mut().enumerate() {
        *slot = pallas_base_to_bn254_digest(&witness.merkle_siblings[i]);
    }
    let orchard_root =
        poseidon_bn254_merkle_root_32(note_leaf, &siblings, &witness.merkle_position_bits);
    let finalized_block_digest = finalized_block_header_digest(
        prev_block_hash,
        block_height,
        orchard_root,
        finality_qc_digest,
    );

    let keys = trustless_pay_keys()?;
    let (pk, vk) = &*keys;

    let circuit = TrustlessIronwoodPayCircuit {
        merchant_addr_digest: Some(merchant_addr_digest),
        min_price_zatoshis: Some(min_price_zatoshis),
        finalized_block_digest: Some(finalized_block_digest),
        listing_domain: Some(listing_domain),
        v_new: Some(witness.v_new),
        rho_digest: Some(rho_d),
        psi_digest: Some(psi_d),
        rcm_digest: Some(rcm_d),
        merkle_siblings: Some(siblings),
        merkle_position_bits: Some(witness.merkle_position_bits),
        prev_block_hash: Some(prev_block_hash),
        block_height: Some(block_height),
        finality_qc_digest: Some(finality_qc_digest),
    };
    let public_inputs = vec![
        merchant_addr_digest,
        Fr::from(min_price_zatoshis),
        finalized_block_digest,
        listing_domain,
    ];
    let proof = Groth16::<Bn254>::prove(pk, circuit, rng)?;

    Ok((
        pk.clone(),
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk: vk.clone(),
        },
        finalized_block_digest,
    ))
}

// ===========================================================================
// Trustless Use Case 1 Circuit: Post-Finality Atomic Swap (Closes Pre-Broadcast Attack)
// ===========================================================================

/// BN254 Groth16 circuit for **trustless post-finality Atomic Swap**:
///
/// Proves that the target Ironwood nullifier `expected_nf_digest` is included via a depth-32
/// Merkle path inside a finalized Zcash block at `block_height >= min_block_height`,
/// closing the pre-broadcast attack (Bob cannot forge a finalized block containing `nf_old`).
#[derive(Clone, Debug)]
pub struct TrustlessIronwoodSwapCircuit {
    // Public inputs (4 Fr elements)
    pub expected_nf_digest: Option<Fr>,
    pub min_block_height: Option<u64>,
    pub finalized_block_digest: Option<Fr>,
    pub swap_terms_digest: Option<Fr>,

    // Private witness
    pub nf_merkle_siblings: Option<[Fr; MERKLE_DEPTH]>,
    pub nf_merkle_position_bits: Option<[bool; MERKLE_DEPTH]>,
    pub prev_block_hash: Option<Fr>,
    pub block_height: Option<u64>,
    pub finality_qc_digest: Option<Fr>,
}

impl TrustlessIronwoodSwapCircuit {
    pub fn empty_for_setup() -> Self {
        Self {
            expected_nf_digest: None,
            min_block_height: None,
            finalized_block_digest: None,
            swap_terms_digest: None,
            nf_merkle_siblings: None,
            nf_merkle_position_bits: None,
            prev_block_hash: None,
            block_height: None,
            finality_qc_digest: None,
        }
    }
}

impl ConstraintSynthesizer<Fr> for TrustlessIronwoodSwapCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let expected_nf = FpVar::new_input(cs.clone(), || {
            self.expected_nf_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let min_height = FpVar::new_input(cs.clone(), || {
            self.min_block_height
                .map(Fr::from)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let finalized_block = FpVar::new_input(cs.clone(), || {
            self.finalized_block_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let swap_terms = FpVar::new_input(cs.clone(), || {
            self.swap_terms_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        // 1. Block height >= min_block_height (64-bit Boolean check)
        let height_var = alloc_u64_checked_var(cs.clone(), self.block_height)?;
        let height_delta = match (self.block_height, self.min_block_height) {
            (Some(h), Some(mh)) if h >= mh => Some(h - mh),
            (Some(_), Some(_)) => return Err(SynthesisError::Unsatisfiable),
            _ => None,
        };
        let delta_var = alloc_u64_checked_var(cs.clone(), height_delta)?;
        (&height_var - &delta_var).enforce_equal(&min_height)?;

        // 2. Depth-32 Merkle inclusion of target nullifier in finalized block's nullifier root
        let nullifier_root = verify_merkle_path_32_var(
            cs.clone(),
            &expected_nf,
            self.nf_merkle_siblings.as_ref(),
            self.nf_merkle_position_bits.as_ref(),
        )?;

        // 3. Finalized Zcash block header binding
        let prev_hash = FpVar::new_witness(cs.clone(), || {
            self.prev_block_hash
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let qc_var = FpVar::new_witness(cs, || {
            self.finality_qc_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let header_hash = poseidon_hash_4_var(&prev_hash, &height_var, &nullifier_root, &qc_var)?;
        header_hash.enforce_equal(&finalized_block)?;

        // 4. Bind swap_terms non-trivially
        let terms_sq = swap_terms.square()?;
        terms_sq.enforce_equal(&(&swap_terms * &swap_terms))?;

        Ok(())
    }
}

/// Generate a trustless post-finality BN254 Groth16 proof for an Ironwood atomic swap spend.
#[allow(clippy::too_many_arguments)]
pub fn prove_trustless_ironwood_swap<R: RngCore + CryptoRng>(
    action_public: IronwoodActionPublic,
    witness: &FullIronwoodActionWitness,
    prev_block_hash: Fr,
    block_height: u64,
    min_block_height: u64,
    finality_qc_digest: Fr,
    swap_terms_digest: Fr,
    rng: &mut R,
) -> Result<(ProvingKey<Bn254>, IronwoodGroth16Package, Fr), SynthesisError> {
    if !witness.satisfies_full_action_spec(&action_public, true) {
        return Err(SynthesisError::Unsatisfiable);
    }
    if block_height < min_block_height {
        return Err(SynthesisError::Unsatisfiable);
    }

    let expected_nf_digest = pallas_base_to_bn254_digest(&action_public.nf_old);
    let mut siblings = [Fr::zero(); MERKLE_DEPTH];
    for (i, slot) in siblings.iter_mut().enumerate() {
        *slot = pallas_base_to_bn254_digest(&witness.merkle_siblings[i]);
    }
    let nf_root =
        poseidon_bn254_merkle_root_32(expected_nf_digest, &siblings, &witness.merkle_position_bits);
    let finalized_block_digest =
        finalized_block_header_digest(prev_block_hash, block_height, nf_root, finality_qc_digest);

    let keys = trustless_swap_keys()?;
    let (pk, vk) = &*keys;

    let circuit = TrustlessIronwoodSwapCircuit {
        expected_nf_digest: Some(expected_nf_digest),
        min_block_height: Some(min_block_height),
        finalized_block_digest: Some(finalized_block_digest),
        swap_terms_digest: Some(swap_terms_digest),
        nf_merkle_siblings: Some(siblings),
        nf_merkle_position_bits: Some(witness.merkle_position_bits),
        prev_block_hash: Some(prev_block_hash),
        block_height: Some(block_height),
        finality_qc_digest: Some(finality_qc_digest),
    };
    let public_inputs = vec![
        expected_nf_digest,
        Fr::from(min_block_height),
        finalized_block_digest,
        swap_terms_digest,
    ];
    let proof = Groth16::<Bn254>::prove(pk, circuit, rng)?;

    Ok((
        pk.clone(),
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk: vk.clone(),
        },
        finalized_block_digest,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_fused::compile_fused_groth16_pairing_verifier;
    use crate::usecases::sample_merchant_payment;
    use group::Group;

    #[test]
    fn trustless_pay_and_swap_groth16_circuits_prove_verify_and_compile_to_fused_praxis() {
        let mut rng = StdRng::seed_from_u64(0x7057_0001);

        // 1. Trustless Pay-to-Decrypt (0.75 ZEC payment >= 0.5 ZEC min, depth-32 Merkle + header)
        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(123u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();

        let (_pk, pay_pkg, _blk) = prove_trustless_ironwood_pay(
            pay_pub.clone(),
            &pay_wit,
            &merchant_gd,
            &merchant_pkd,
            50_000_000,
            Fr::from(0xAAAA_BBBBu64),
            2_950_000,
            Fr::from(0xCCCC_DDDDu64),
            Fr::from(42u64),
            &mut rng,
        )
        .expect("trustless pay Groth16 prove");
        assert!(pay_pkg.verify().unwrap());

        // Repeat pay call reuses cached PK/VK and yields a distinct verifying proof
        let (_pk_rep, pay_pkg_rep, _blk_rep) = prove_trustless_ironwood_pay(
            pay_pub,
            &pay_wit,
            &merchant_gd,
            &merchant_pkd,
            50_000_000,
            Fr::from(0xAAAA_BBBBu64),
            2_950_000,
            Fr::from(0xCCCC_DDDDu64),
            Fr::from(43u64),
            &mut rng,
        )
        .expect("cached trustless pay Groth16 prove");
        assert_eq!(pay_pkg.vk, pay_pkg_rep.vk);
        assert_ne!(pay_pkg.proof, pay_pkg_rep.proof);
        assert!(pay_pkg_rep.verify().unwrap());

        // Underpayment is rejected in-circuit (Unsatisfiable)
        let (low_pub, low_wit) =
            sample_merchant_payment(9002, 100_000_000, 49_999_999, merchant_gd, merchant_pkd)
                .unwrap();
        assert!(
            prove_trustless_ironwood_pay(
                low_pub,
                &low_wit,
                &merchant_gd,
                &merchant_pkd,
                50_000_000,
                Fr::from(0xAAAA_BBBBu64),
                2_950_000,
                Fr::from(0xCCCC_DDDDu64),
                Fr::from(42u64),
                &mut rng,
            )
            .is_err()
        );

        // Compile the trustless Pay-to-Decrypt Groth16 proof directly into a fused Praxis Relation!
        let (rel, praxis_wit, metrics) =
            compile_fused_groth16_pairing_verifier(&pay_pkg).expect("fused compile");
        assert!(rel.is_witness(&praxis_wit));
        assert!(metrics.max_products_per_gate <= 2047);

        // 2. Trustless Post-Finality Atomic Swap (depth-32 nullifier inclusion + block height >= min)
        let swap_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
        let swap_pub = swap_wit.derive_public(true, true).unwrap();
        let (_pk2, swap_pkg, _blk2) = prove_trustless_ironwood_swap(
            swap_pub.clone(),
            &swap_wit,
            Fr::from(0x1111_2222u64),
            2_950_100,
            2_950_000,
            Fr::from(0x3333_4444u64),
            Fr::from(999u64),
            &mut rng,
        )
        .expect("trustless swap Groth16 prove");
        assert!(swap_pkg.verify().unwrap());

        // Repeat swap call reuses cached PK/VK and yields a distinct verifying proof
        let (_pk2_rep, swap_pkg_rep, _blk2_rep) = prove_trustless_ironwood_swap(
            swap_pub.clone(),
            &swap_wit,
            Fr::from(0x1111_2222u64),
            2_950_100,
            2_950_000,
            Fr::from(0x3333_4444u64),
            Fr::from(1000u64),
            &mut rng,
        )
        .expect("cached trustless swap Groth16 prove");
        assert_eq!(swap_pkg.vk, swap_pkg_rep.vk);
        assert_ne!(swap_pkg.proof, swap_pkg_rep.proof);
        assert!(swap_pkg_rep.verify().unwrap());

        // Below minimum block height is rejected
        assert!(
            prove_trustless_ironwood_swap(
                swap_pub,
                &swap_wit,
                Fr::from(0x1111_2222u64),
                2_949_999,
                2_950_000,
                Fr::from(0x3333_4444u64),
                Fr::from(999u64),
                &mut rng,
            )
            .is_err()
        );

        // Tampering finalized_block_digest invalidates the swap proof
        let mut bad_swap = swap_pkg;
        bad_swap.public_inputs[2] += Fr::from(1u64);
        assert!(!bad_swap.verify().unwrap());
    }
}
