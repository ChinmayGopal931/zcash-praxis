use ark_bn254::{Bn254, Fr};
use ark_groth16::{Groth16, PreparedVerifyingKey, Proof, ProvingKey, VerifyingKey, prepare_verifying_key};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_r1cs_std::{
    alloc::AllocVar,
    eq::EqGadget,
    fields::fp::FpVar,
};
use ark_snark::SNARK;
use rand::{CryptoRng, RngCore};

use crate::types::{IronwoodActionPublic, pallas_base_to_bn254_digest};

/// Public instance & Groth16 proof package for Architecture A (BN254 Groth16 wrapper
/// around an Ironwood statement, targeting Praxis `Params.main`).
#[derive(Clone, Debug)]
pub struct IronwoodGroth16Package {
    pub action_public: IronwoodActionPublic,
    pub public_inputs: Vec<Fr>,
    pub proof: Proof<Bn254>,
    pub vk: VerifyingKey<Bn254>,
}

impl IronwoodGroth16Package {
    /// Verify the outer BN254 Groth16 proof directly.
    pub fn verify(&self) -> Result<bool, SynthesisError> {
        let pvk: PreparedVerifyingKey<Bn254> = prepare_verifying_key(&self.vk);
        Groth16::<Bn254>::verify_with_processed_vk(&pvk, &self.public_inputs, &self.proof)
    }
}

/// Toy-but-real BN254 Groth16 circuit demonstrating Architecture A:
/// proves knowledge of an Ironwood note opening `(value, rho_digest, rseed_digest, nk_digest)`
/// consistent with the public `IronwoodActionPublic` commitment digest.
///
/// In a full deployment this circuit wraps either:
/// 1. an Ironwood Halo 2 IPA verifier over Pallas/Vesta, or
/// 2. full non-native Pallas Sinsemilla + Poseidon note-commitment & nullifier constraints
///    corresponding to `zcash/ironwood/Zcash/Circuits/Action/Spec.lean`.
#[derive(Clone, Debug)]
pub struct IronwoodActionBindingCircuit {
    /// Public digest of `IronwoodActionPublic`.
    pub action_digest: Option<Fr>,
    /// Public algebraic binding tag `tag = (value + nk) * (rho + rseed) + action_digest`.
    pub binding_tag: Option<Fr>,

    // Private witness fields derived from Ironwood note / spend keys:
    pub note_value: Option<Fr>,
    pub nk_digest: Option<Fr>,
    pub rho_digest: Option<Fr>,
    pub rseed_digest: Option<Fr>,
}

impl IronwoodActionBindingCircuit {
    /// Compute the deterministic algebraic binding tag for a witness.
    pub fn compute_binding_tag(
        action_public: &IronwoodActionPublic,
        note_value: u64,
        nk_digest: Fr,
        rho_digest: Fr,
        rseed_digest: Fr,
    ) -> Fr {
        let action_digest = action_public.digest_bn254();
        let v = Fr::from(note_value);
        (v + nk_digest) * (rho_digest + rseed_digest) + action_digest
    }

    pub fn new_witness(
        action_public: &IronwoodActionPublic,
        note_value: u64,
        nk: &pasta_curves::pallas::Base,
        rho: &pasta_curves::pallas::Base,
        rseed: &pasta_curves::pallas::Base,
    ) -> Self {
        let action_digest = action_public.digest_bn254();
        let nk_d = pallas_base_to_bn254_digest(nk);
        let rho_d = pallas_base_to_bn254_digest(rho);
        let rseed_d = pallas_base_to_bn254_digest(rseed);
        let binding_tag =
            Self::compute_binding_tag(action_public, note_value, nk_d, rho_d, rseed_d);
        Self {
            action_digest: Some(action_digest),
            binding_tag: Some(binding_tag),
            note_value: Some(Fr::from(note_value)),
            nk_digest: Some(nk_d),
            rho_digest: Some(rho_d),
            rseed_digest: Some(rseed_d),
        }
    }

    pub fn empty_for_setup() -> Self {
        Self {
            action_digest: None,
            binding_tag: None,
            note_value: None,
            nk_digest: None,
            rho_digest: None,
            rseed_digest: None,
        }
    }
}

impl ConstraintSynthesizer<Fr> for IronwoodActionBindingCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let action_digest = FpVar::new_input(cs.clone(), || {
            self.action_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let binding_tag = FpVar::new_input(cs.clone(), || {
            self.binding_tag.ok_or(SynthesisError::AssignmentMissing)
        })?;

        let note_value = FpVar::new_witness(cs.clone(), || {
            self.note_value.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let nk_digest = FpVar::new_witness(cs.clone(), || {
            self.nk_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rho_digest = FpVar::new_witness(cs.clone(), || {
            self.rho_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rseed_digest = FpVar::new_witness(cs, || {
            self.rseed_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;

        let lhs = (&note_value + &nk_digest) * (&rho_digest + &rseed_digest) + &action_digest;
        lhs.enforce_equal(&binding_tag)?;
        Ok(())
    }
}

/// Run Groth16 setup + proving for an Ironwood action binding statement over BN254.
pub fn prove_ironwood_action_groth16<R: RngCore + CryptoRng>(
    action_public: IronwoodActionPublic,
    note_value: u64,
    nk: &pasta_curves::pallas::Base,
    rho: &pasta_curves::pallas::Base,
    rseed: &pasta_curves::pallas::Base,
    rng: &mut R,
) -> Result<(ProvingKey<Bn254>, IronwoodGroth16Package), SynthesisError> {
    let (pk, vk) =
        Groth16::<Bn254>::circuit_specific_setup(IronwoodActionBindingCircuit::empty_for_setup(), rng)?;

    let circuit =
        IronwoodActionBindingCircuit::new_witness(&action_public, note_value, nk, rho, rseed);
    let public_inputs = vec![
        circuit.action_digest.unwrap(),
        circuit.binding_tag.unwrap(),
    ];
    let proof = Groth16::<Bn254>::prove(&pk, circuit, rng)?;

    Ok((
        pk,
        IronwoodGroth16Package {
            action_public,
            public_inputs,
            proof,
            vk,
        },
    ))
}
