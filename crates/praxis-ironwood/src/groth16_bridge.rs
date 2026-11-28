use ark_bn254::{Bn254, Fr};
use ark_groth16::{
    Groth16, PreparedVerifyingKey, Proof, ProvingKey, VerifyingKey, prepare_verifying_key,
};
use ark_r1cs_std::{
    alloc::AllocVar,
    boolean::Boolean,
    eq::EqGadget,
    fields::{FieldVar, fp::FpVar},
};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use rand::{CryptoRng, RngCore};

use crate::ironwood_crypto::{FullIronwoodActionWitness, extract_p};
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
    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
        IronwoodActionBindingCircuit::empty_for_setup(),
        rng,
    )?;

    let circuit =
        IronwoodActionBindingCircuit::new_witness(&action_public, note_value, nk, rho, rseed);
    let public_inputs = vec![circuit.action_digest.unwrap(), circuit.binding_tag.unwrap()];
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

/// Richer BN254 Groth16 circuit for a verified `FullIronwoodActionWitness`, enforcing inside R1CS:
/// 1. 64-bit binary range checks on `v_old`, `v_new`, and `magnitude = |v_old - v_new|`,
/// 2. Signed value balance `v_old - v_new == sign * magnitude` with `sign ∈ {-1, +1}`,
/// 3. Spend / output enable flag constraints `v_old * (1 - enable_spends) == 0`,
///    `v_new * (1 - enable_outputs) == 0`,
/// 4. Post-NU6.3 cross-address binding `disable_cross_address * (addr_old - addr_new) == 0`,
/// 5. Binding tag tying `(nk, rho_old, psi_old, addr_old, addr_new, v_old, v_new)` to
///    `action_public.digest_bn254()`.
#[derive(Clone, Debug)]
pub struct IronwoodActionStatementCircuit {
    // Public inputs
    pub action_digest: Option<Fr>,
    pub enable_spends: Option<Fr>,
    pub enable_outputs: Option<Fr>,
    pub disable_cross_address: Option<Fr>,
    pub witness_commitment: Option<Fr>,

    // Private witness values
    pub v_old: Option<u64>,
    pub v_new: Option<u64>,
    pub nk_digest: Option<Fr>,
    pub rho_digest: Option<Fr>,
    pub psi_digest: Option<Fr>,
    pub addr_old_digest: Option<Fr>,
    pub addr_new_digest: Option<Fr>,
}

fn addr_digest(gd: &pasta_curves::pallas::Point, pkd: &pasta_curves::pallas::Point) -> Fr {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/ironwood/addr/v1");
    h.update(ff::PrimeField::to_repr(&extract_p(gd)).as_ref());
    h.update(ff::PrimeField::to_repr(&extract_p(pkd)).as_ref());
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    use ark_ff::PrimeField as _;
    Fr::from_le_bytes_mod_order(&wide)
}

impl IronwoodActionStatementCircuit {
    pub fn empty_for_setup() -> Self {
        Self {
            action_digest: None,
            enable_spends: None,
            enable_outputs: None,
            disable_cross_address: None,
            witness_commitment: None,
            v_old: None,
            v_new: None,
            nk_digest: None,
            rho_digest: None,
            psi_digest: None,
            addr_old_digest: None,
            addr_new_digest: None,
        }
    }

    pub fn from_full_witness(
        public: &IronwoodActionPublic,
        wit: &FullIronwoodActionWitness,
        disable_cross_address: bool,
    ) -> Self {
        let action_digest = public.digest_bn254();
        let enable_spends = Fr::from(u64::from(public.enable_spends));
        let enable_outputs = Fr::from(u64::from(public.enable_outputs));
        let dca = Fr::from(u64::from(disable_cross_address));

        let nk_d = pallas_base_to_bn254_digest(&wit.nk);
        let rho_d = pallas_base_to_bn254_digest(&wit.rho_old);
        let psi_d = pallas_base_to_bn254_digest(&wit.psi_old);
        let addr_old_d = addr_digest(&wit.gd_old, &wit.pkd_old);
        let addr_new_d = addr_digest(&wit.gd_new, &wit.pkd_new);

        let v_old_fr = Fr::from(wit.v_old);
        let v_new_fr = Fr::from(wit.v_new);
        let witness_commitment = (v_old_fr + nk_d) * (rho_d + psi_d)
            + (v_new_fr + addr_old_d) * (addr_new_d + action_digest);

        Self {
            action_digest: Some(action_digest),
            enable_spends: Some(enable_spends),
            enable_outputs: Some(enable_outputs),
            disable_cross_address: Some(dca),
            witness_commitment: Some(witness_commitment),
            v_old: Some(wit.v_old),
            v_new: Some(wit.v_new),
            nk_digest: Some(nk_d),
            rho_digest: Some(rho_d),
            psi_digest: Some(psi_d),
            addr_old_digest: Some(addr_old_d),
            addr_new_digest: Some(addr_new_d),
        }
    }

    fn alloc_u64_checked(
        cs: ConstraintSystemRef<Fr>,
        val: Option<u64>,
    ) -> Result<FpVar<Fr>, SynthesisError> {
        let mut bits = Vec::with_capacity(64);
        for i in 0..64 {
            let bit = val.map(|v| ((v >> i) & 1) == 1);
            bits.push(Boolean::new_witness(cs.clone(), || {
                bit.ok_or(SynthesisError::AssignmentMissing)
            })?);
        }
        let mut acc = FpVar::zero();
        let mut coeff = Fr::from(1u64);
        for b in &bits {
            let b_fp: FpVar<Fr> = b.clone().into();
            acc += b_fp * coeff;
            coeff.double_in_place();
        }
        Ok(acc)
    }
}

use ark_ff::AdditiveGroup;

impl ConstraintSynthesizer<Fr> for IronwoodActionStatementCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let action_digest = FpVar::new_input(cs.clone(), || {
            self.action_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let enable_spends = FpVar::new_input(cs.clone(), || {
            self.enable_spends.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let enable_outputs = FpVar::new_input(cs.clone(), || {
            self.enable_outputs.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let disable_cross_address = FpVar::new_input(cs.clone(), || {
            self.disable_cross_address
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let witness_commitment = FpVar::new_input(cs.clone(), || {
            self.witness_commitment
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        // 64-bit range-checked note values and magnitude
        let v_old = Self::alloc_u64_checked(cs.clone(), self.v_old)?;
        let v_new = Self::alloc_u64_checked(cs.clone(), self.v_new)?;
        let (mag_val, sign_is_neg) = match (self.v_old, self.v_new) {
            (Some(vo), Some(vn)) if vo >= vn => (Some(vo - vn), Some(false)),
            (Some(vo), Some(vn)) => (Some(vn - vo), Some(true)),
            _ => (None, None),
        };
        let magnitude = Self::alloc_u64_checked(cs.clone(), mag_val)?;
        let is_neg = Boolean::new_witness(cs.clone(), || {
            sign_is_neg.ok_or(SynthesisError::AssignmentMissing)
        })?;
        // sign = 1 - 2 * is_neg ∈ {+1, -1}
        let is_neg_fp: FpVar<Fr> = is_neg.into();
        let sign = FpVar::one() - &is_neg_fp - &is_neg_fp;

        // v_old - v_new == sign * magnitude
        (&v_old - &v_new).enforce_equal(&(&sign * &magnitude))?;

        // Spend/output enable flags
        let one = FpVar::one();
        (&v_old * (&one - &enable_spends)).enforce_equal(&FpVar::zero())?;
        (&v_new * (&one - &enable_outputs)).enforce_equal(&FpVar::zero())?;

        // Private digests
        let nk_digest = FpVar::new_witness(cs.clone(), || {
            self.nk_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rho_digest = FpVar::new_witness(cs.clone(), || {
            self.rho_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let psi_digest = FpVar::new_witness(cs.clone(), || {
            self.psi_digest.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let addr_old_digest = FpVar::new_witness(cs.clone(), || {
            self.addr_old_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let addr_new_digest = FpVar::new_witness(cs, || {
            self.addr_new_digest
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        // Post-NU6.3 cross-address binding
        (&disable_cross_address * (&addr_old_digest - &addr_new_digest))
            .enforce_equal(&FpVar::zero())?;

        // Witness commitment
        let computed = (&v_old + &nk_digest) * (&rho_digest + &psi_digest)
            + (&v_new + &addr_old_digest) * (&addr_new_digest + &action_digest);
        computed.enforce_equal(&witness_commitment)?;
        Ok(())
    }
}

/// Verify a `FullIronwoodActionWitness` against every equation of `ActionSpec`,
/// then generate a BN254 Groth16 proof of `IronwoodActionStatementCircuit`.
pub fn prove_full_ironwood_action_groth16<R: RngCore + CryptoRng>(
    action_public: IronwoodActionPublic,
    witness: &FullIronwoodActionWitness,
    disable_cross_address: bool,
    rng: &mut R,
) -> Result<(ProvingKey<Bn254>, IronwoodGroth16Package), SynthesisError> {
    if !witness.satisfies_full_action_spec(&action_public, disable_cross_address) {
        return Err(SynthesisError::Unsatisfiable);
    }

    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(
        IronwoodActionStatementCircuit::empty_for_setup(),
        rng,
    )?;

    let circuit = IronwoodActionStatementCircuit::from_full_witness(
        &action_public,
        witness,
        disable_cross_address,
    );
    let public_inputs = vec![
        circuit.action_digest.unwrap(),
        circuit.enable_spends.unwrap(),
        circuit.enable_outputs.unwrap(),
        circuit.disable_cross_address.unwrap(),
        circuit.witness_commitment.unwrap(),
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
