//! Genuine Nova-style Blinded-Chain Multi-Step NIFS + LegoGroth16 Committed-Witness Slots
//! for Zcash Ironwood depth-32 Sinsemilla `MerkleCRH` over BN254.
//!
//! Architecture:
//! - [`MerkleStepCircuit`] folds `levels_per_step ∈ {1, 2, 4}` levels of Ironwood's
//!   non-native Sinsemilla `MerkleCRH` per step (`N = 32 / levels_per_step` steps),
//!   replacing constant `level` bits with variable `level_bits` so every step shares
//!   identical `(A, B, C)` R1CS matrices.
//! - Intermediate Merkle nodes and `cm_old.x` remain hidden in zero-knowledge behind
//!   salted `Bn254Fr` Poseidon commitments (`poseidon_bn254_hash_4_var`).
//! - All `N` step witnesses and `comm_W_i` MSMs are synthesized in parallel via `rayon`.
//! - Blinded-chain NIFS starts from a random blinding instance `U_blind` (`u_0 = 0`),
//!   folds all `N` steps using domain-separated BLAKE3 Fiat-Shamir challenges `r_i`,
//!   normalizes by `u_acc^{-1}`, and commits `(W_norm, E_norm)` directly in LegoGroth16
//!   committed-witness slot bases `(g_w_slot, h_w_g1)` and `(g_e_slot, h_e_g1)` with
//!   blinding points `(r_w_pt, r_e_pt)` verified in the final Groth16 multi-pairing.

use std::io::{Read, Write};
use std::sync::{Arc, OnceLock};

use ark_bn254::{Fr as Bn254Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM, scalar_mul::BatchMulPreprocessing};
use ark_ff::{AdditiveGroup, Field, One, PrimeField, UniformRand, Zero};
use ark_r1cs_std::{
    R1CSVar,
    alloc::AllocVar,
    boolean::Boolean,
    convert::ToBitsGadget,
    eq::EqGadget,
    fields::{FieldVar, fp::FpVar},
    select::CondSelectGadget,
};
use ark_relations::r1cs::{
    ConstraintMatrices, ConstraintSynthesizer, ConstraintSystem, ConstraintSystemRef,
    OptimizationGoal, SynthesisError, SynthesisMode,
};
use ark_serialize::{
    CanonicalDeserialize, CanonicalSerialize, Compress, SerializationError, Valid, Validate,
};
use pasta_curves::pallas;
use rand::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

use crate::ironwood_in_groth16::ironwood_merkle_crh_var_with_level_bits;
use crate::pallas_in_groth16::{
    PallasFpArk, PallasFpVar, normalize_pallas_var, pallas_ark_to_bn254_halves, pasta_to_pallas_ark,
};
use crate::sinsemilla::merkle_crh;
use crate::trustless_circuit::poseidon_bn254_hash_4;
use crate::types::MERKLE_DEPTH;

// ---------------------------------------------------------------------------
// BN254 Poseidon-4 R1CS Gadget (matching trustless_circuit::poseidon_bn254_hash_4)
// ---------------------------------------------------------------------------

const POSEIDON_RF: usize = 8;
const POSEIDON_RP: usize = 56;
const POSEIDON_ROUNDS: usize = POSEIDON_RF + POSEIDON_RP;

struct PoseidonBn254Params {
    rc: [[Bn254Fr; 3]; POSEIDON_ROUNDS],
    mds: [[Bn254Fr; 3]; 3],
}

fn poseidon_bn254_params() -> &'static PoseidonBn254Params {
    static PARAMS: OnceLock<PoseidonBn254Params> = OnceLock::new();
    PARAMS.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/bn254-poseidon-t3-x5/v1");
        let mut xof = h.finalize_xof();
        let mut wide = [0u8; 64];

        let mut rc = [[Bn254Fr::zero(); 3]; POSEIDON_ROUNDS];
        for row in &mut rc {
            for slot in row.iter_mut() {
                xof.fill(&mut wide);
                *slot = Bn254Fr::from_le_bytes_mod_order(&wide);
            }
        }

        let mut mds = [[Bn254Fr::zero(); 3]; 3];
        for (i, row) in mds.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let sum = Bn254Fr::from((i + 1 + j + 4) as u64);
                *slot = sum.inverse().expect("Cauchy denominator non-zero");
            }
        }

        PoseidonBn254Params { rc, mds }
    })
}

fn pow5_var(x: &FpVar<Bn254Fr>) -> Result<FpVar<Bn254Fr>, SynthesisError> {
    let x2 = x.square()?;
    let x4 = x2.square()?;
    Ok(x4 * x)
}

fn poseidon_permute_var(
    mut state: [FpVar<Bn254Fr>; 3],
) -> Result<[FpVar<Bn254Fr>; 3], SynthesisError> {
    let p = poseidon_bn254_params();
    let apply_mds = |s: &[FpVar<Bn254Fr>; 3]| -> [FpVar<Bn254Fr>; 3] {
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

/// Exact R1CS gadget for `crate::trustless_circuit::poseidon_bn254_hash_4`.
pub fn poseidon_bn254_hash_4_var(
    a: &FpVar<Bn254Fr>,
    b: &FpVar<Bn254Fr>,
    c: &FpVar<Bn254Fr>,
    d: &FpVar<Bn254Fr>,
) -> Result<FpVar<Bn254Fr>, SynthesisError> {
    let s1 = poseidon_permute_var([a.clone(), b.clone(), FpVar::Constant(Bn254Fr::from(4u64))])?;
    let s2 = poseidon_permute_var([&s1[0] + c, &s1[1] + d, s1[2].clone()])?;
    Ok(s2[0].clone())
}

/// Losslessly pack a Pallas `Fp` variable into two 128-bit BN254 `Fr` variables `(lo, hi)`,
/// always calling [`normalize_pallas_var`] before `.to_bits_le()`.
pub fn pallas_var_to_bn254_halves(
    var: &PallasFpVar,
) -> Result<(FpVar<Bn254Fr>, FpVar<Bn254Fr>), SynthesisError> {
    let norm = normalize_pallas_var(var)?;
    let bits = norm.to_bits_le()?;
    let mut lo_acc = FpVar::zero();
    let mut hi_acc = FpVar::zero();
    let mut pow = Bn254Fr::one();
    for (i, bit) in bits.iter().enumerate() {
        let b_fp: FpVar<Bn254Fr> = bit.clone().into();
        if i < 128 {
            lo_acc += b_fp * pow;
            if i == 127 {
                pow = Bn254Fr::one();
            } else {
                pow += pow;
            }
        } else {
            hi_acc += b_fp * pow;
            pow += pow;
        }
    }
    Ok((lo_acc, hi_acc))
}

/// Native helper computing the salted BN254 Poseidon commitment to a Pallas `Fp` Merkle node.
pub fn commit_pallas_node_bn254(node: pallas::Base, blind: Bn254Fr) -> Bn254Fr {
    let (lo, hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(node));
    poseidon_bn254_hash_4(lo, hi, blind, Bn254Fr::zero())
}

// ---------------------------------------------------------------------------
// Uniform Merkle Step Circuit (`levels_per_step ∈ {1, 2, 4}`)
// ---------------------------------------------------------------------------

/// Validate `levels_per_step ∈ {1, 2, 4}` and return `num_steps = 32 / levels_per_step`.
pub fn validate_levels_per_step(levels_per_step: usize) -> Result<usize, String> {
    match levels_per_step {
        1 | 2 | 4 => Ok(MERKLE_DEPTH / levels_per_step),
        _ => Err(format!(
            "unsupported levels_per_step={levels_per_step}; expected 1, 2, or 4"
        )),
    }
}

/// Public inputs of a single [`MerkleStepCircuit`] execution (`4` `Bn254Fr` elements).
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct MerkleStepPublicInputs {
    pub level_in: Bn254Fr,
    pub comm_in: Bn254Fr,
    pub level_out: Bn254Fr,
    pub comm_out: Bn254Fr,
}

impl MerkleStepPublicInputs {
    pub fn as_array(&self) -> [Bn254Fr; 4] {
        [self.level_in, self.comm_in, self.level_out, self.comm_out]
    }
}

/// Uniform R1CS step circuit proving `levels_per_step ∈ {1, 2, 4}` consecutive levels of
/// Ironwood Sinsemilla `MerkleCRH` over private Pallas nodes bound to salted BN254 Poseidon
/// commitments `[level_in, comm_in, level_out, comm_out]`.
#[derive(Clone, Debug)]
pub struct MerkleStepCircuit {
    pub levels_per_step: usize,
    pub level_in: Option<Bn254Fr>,
    pub comm_in: Option<Bn254Fr>,
    pub level_out: Option<Bn254Fr>,
    pub comm_out: Option<Bn254Fr>,
    pub node_in: Option<PallasFpArk>,
    pub blind_in: Option<Bn254Fr>,
    pub blind_out: Option<Bn254Fr>,
    pub siblings: Vec<Option<PallasFpArk>>,
    pub position_bits: Vec<Option<bool>>,
}

impl MerkleStepCircuit {
    /// Empty circuit instance for deterministic R1CS matrix extraction (`SynthesisMode::Setup`).
    pub fn empty_for_setup(levels_per_step: usize) -> Self {
        assert!(
            matches!(levels_per_step, 1 | 2 | 4),
            "levels_per_step must be 1, 2, or 4"
        );
        Self {
            levels_per_step,
            level_in: None,
            comm_in: None,
            level_out: None,
            comm_out: None,
            node_in: None,
            blind_in: None,
            blind_out: None,
            siblings: vec![None; levels_per_step],
            position_bits: vec![None; levels_per_step],
        }
    }
}

impl ConstraintSynthesizer<Bn254Fr> for MerkleStepCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Bn254Fr>) -> Result<(), SynthesisError> {
        if !matches!(self.levels_per_step, 1 | 2 | 4)
            || self.siblings.len() != self.levels_per_step
            || self.position_bits.len() != self.levels_per_step
        {
            return Err(SynthesisError::Unsatisfiable);
        }

        // Public inputs (column indices 1..=4)
        let level_in = FpVar::new_input(cs.clone(), || {
            self.level_in.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let comm_in = FpVar::new_input(cs.clone(), || {
            self.comm_in.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let level_out = FpVar::new_input(cs.clone(), || {
            self.level_out.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let comm_out = FpVar::new_input(cs.clone(), || {
            self.comm_out.ok_or(SynthesisError::AssignmentMissing)
        })?;

        // Enforce level_out == level_in + levels_per_step
        (&level_in + FpVar::Constant(Bn254Fr::from(self.levels_per_step as u64)))
            .enforce_equal(&level_out)?;

        // Private input node & blinding salts
        let node_in_var = PallasFpVar::new_witness(cs.clone(), || {
            self.node_in.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let blind_in_var = FpVar::new_witness(cs.clone(), || {
            self.blind_in.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let blind_out_var = FpVar::new_witness(cs.clone(), || {
            self.blind_out.ok_or(SynthesisError::AssignmentMissing)
        })?;

        let (node_in_lo, node_in_hi) = pallas_var_to_bn254_halves(&node_in_var)?;
        let computed_comm_in =
            poseidon_bn254_hash_4_var(&node_in_lo, &node_in_hi, &blind_in_var, &FpVar::zero())?;
        computed_comm_in.enforce_equal(&comm_in)?;

        // Apply `levels_per_step` levels of variable-level Sinsemilla MerkleCRH
        let mut cur = node_in_var;
        for j in 0..self.levels_per_step {
            let level_j = &level_in + FpVar::Constant(Bn254Fr::from(j as u64));

            // Decompose level_j into 5 active witness bits (0 <= level_j < 32), padded to 10 bits.
            let mut bits5 = Vec::with_capacity(5);
            let mut bit_sum = FpVar::zero();
            let mut pow2 = Bn254Fr::one();
            for b in 0..5 {
                let bit = Boolean::new_witness(cs.clone(), || {
                    let val = level_j.value()?;
                    let limbs = val.into_bigint().0;
                    Ok(((limbs[0] >> b) & 1) == 1)
                })?;
                let b_fp: FpVar<Bn254Fr> = bit.clone().into();
                bit_sum += b_fp * pow2;
                pow2.double_in_place();
                bits5.push(bit);
            }
            bit_sum.enforce_equal(&level_j)?;

            let level_bits: [Boolean<Bn254Fr>; 10] = [
                bits5[0].clone(),
                bits5[1].clone(),
                bits5[2].clone(),
                bits5[3].clone(),
                bits5[4].clone(),
                Boolean::FALSE,
                Boolean::FALSE,
                Boolean::FALSE,
                Boolean::FALSE,
                Boolean::FALSE,
            ];

            let sib = PallasFpVar::new_witness(cs.clone(), || {
                self.siblings[j].ok_or(SynthesisError::AssignmentMissing)
            })?;
            let is_right = Boolean::new_witness(cs.clone(), || {
                self.position_bits[j].ok_or(SynthesisError::AssignmentMissing)
            })?;

            let left = PallasFpVar::conditionally_select(&is_right, &sib, &cur)?;
            let right = PallasFpVar::conditionally_select(&is_right, &cur, &sib)?;
            cur = ironwood_merkle_crh_var_with_level_bits(cs.clone(), &level_bits, &left, &right)?;
        }

        let (node_out_lo, node_out_hi) = pallas_var_to_bn254_halves(&cur)?;
        let computed_comm_out =
            poseidon_bn254_hash_4_var(&node_out_lo, &node_out_hi, &blind_out_var, &FpVar::zero())?;
        computed_comm_out.enforce_equal(&comm_out)?;

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// LegoGroth16 Committed-Slot Pedersen Bases & Cached Step R1CS Matrices
// ---------------------------------------------------------------------------

/// BN254 Pedersen commitment bases for LegoGroth16 committed-witness slots (`W_slot` and `E_slot`).
///
/// In full Groth16 proving (`ironwood_in_groth16`), these bases are derived from the circuit's
/// `vk.gamma_abc_g1` slot entries scaled by random toxic ratios `(gamma_w_ratio, gamma_e_ratio)`
/// together with independent blinding bases `h_w_g1 = [eta_w]_1` and `h_e_g1 = [eta_e]_1`.
#[derive(Clone, Debug)]
pub struct MerkleFoldingBases {
    pub levels_per_step: usize,
    pub num_witness_vars: usize,
    pub num_constraints: usize,
    pub g_w_slot: Vec<G1Affine>,
    pub h_w_g1: G1Affine,
    pub g_e_slot: Vec<G1Affine>,
    pub h_e_g1: G1Affine,
}

/// Backwards-compatible alias for [`MerkleFoldingBases`].
pub type MerkleFoldingSrs = MerkleFoldingBases;

impl MerkleFoldingBases {
    /// Deterministic test-only Pedersen bases for standalone NIFS folding verification
    /// (`standalone_merkle_folding_verifies_for_1_2_4_levels_per_step`).
    pub fn deterministic_for_test(levels_per_step: usize) -> Result<Self, SynthesisError> {
        let shape = merkle_step_matrices(levels_per_step)?;
        let k = shape.matrices.num_witness_variables;
        let m = shape.matrices.num_constraints;

        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/merkle-folding-test-bases/v2");
        h.update(&(levels_per_step as u64).to_le_bytes());
        let mut xof = h.finalize_xof();
        let mut wide = [0u8; 64];

        let mut sample_nonzero = || -> Bn254Fr {
            let mut val = Bn254Fr::zero();
            while val.is_zero() {
                xof.fill(&mut wide);
                val = Bn254Fr::from_le_bytes_mod_order(&wide);
            }
            val
        };

        let tau_w = sample_nonzero();
        let eta_w = sample_nonzero();
        let tau_e = sample_nonzero();
        let eta_e = sample_nonzero();

        let mut w_scalars = Vec::with_capacity(k);
        let mut cur_w = Bn254Fr::one();
        for _ in 0..k {
            w_scalars.push(cur_w);
            cur_w *= tau_w;
        }
        let mut e_scalars = Vec::with_capacity(m);
        let mut cur_e = Bn254Fr::one();
        for _ in 0..m {
            e_scalars.push(cur_e);
            cur_e *= tau_e;
        }

        let g1_gen = G1Projective::from(G1Affine::generator());
        let prep = BatchMulPreprocessing::new(g1_gen, k.max(m).max(2));
        let g_w_slot = prep.batch_mul(&w_scalars);
        let g_e_slot = prep.batch_mul(&e_scalars);
        let h_w_g1 = (g1_gen * eta_w).into_affine();
        let h_e_g1 = (g1_gen * eta_e).into_affine();

        Ok(Self {
            levels_per_step,
            num_witness_vars: k,
            num_constraints: m,
            g_w_slot,
            h_w_g1,
            g_e_slot,
            h_e_g1,
        })
    }
}

/// Cached uniform R1CS matrices for a fixed `levels_per_step ∈ {1, 2, 4}`.
#[derive(Clone, Debug)]
pub struct MerkleStepShape {
    pub levels_per_step: usize,
    pub num_steps: usize,
    pub matrices: ConstraintMatrices<Bn254Fr>,
}

fn build_merkle_step_shape(levels_per_step: usize) -> Result<Arc<MerkleStepShape>, SynthesisError> {
    let num_steps =
        validate_levels_per_step(levels_per_step).map_err(|_| SynthesisError::Unsatisfiable)?;

    let cs = ConstraintSystem::<Bn254Fr>::new_ref();
    cs.set_optimization_goal(OptimizationGoal::Constraints);
    cs.set_mode(SynthesisMode::Setup);
    MerkleStepCircuit::empty_for_setup(levels_per_step).generate_constraints(cs.clone())?;
    cs.finalize();
    let matrices = cs.to_matrices().ok_or(SynthesisError::Unsatisfiable)?;
    assert_eq!(
        matrices.num_instance_variables, 5,
        "MerkleStepCircuit must have 1 + 4 instance variables"
    );

    Ok(Arc::new(MerkleStepShape {
        levels_per_step,
        num_steps,
        matrices,
    }))
}

/// Obtain the cached uniform R1CS matrices for `levels_per_step ∈ {1, 2, 4}`.
pub fn merkle_step_matrices(
    levels_per_step: usize,
) -> Result<Arc<MerkleStepShape>, SynthesisError> {
    static SHAPE_1: OnceLock<Arc<MerkleStepShape>> = OnceLock::new();
    static SHAPE_2: OnceLock<Arc<MerkleStepShape>> = OnceLock::new();
    static SHAPE_4: OnceLock<Arc<MerkleStepShape>> = OnceLock::new();

    match levels_per_step {
        1 => Ok(Arc::clone(SHAPE_1.get_or_init(|| {
            build_merkle_step_shape(1).expect("L=1 Merkle step shape")
        }))),
        2 => Ok(Arc::clone(SHAPE_2.get_or_init(|| {
            build_merkle_step_shape(2).expect("L=2 Merkle step shape")
        }))),
        4 => Ok(Arc::clone(SHAPE_4.get_or_init(|| {
            build_merkle_step_shape(4).expect("L=4 Merkle step shape")
        }))),
        _ => Err(SynthesisError::Unsatisfiable),
    }
}

fn cached_test_bases(levels_per_step: usize) -> Result<Arc<MerkleFoldingBases>, SynthesisError> {
    static BASES_1: OnceLock<Arc<MerkleFoldingBases>> = OnceLock::new();
    static BASES_2: OnceLock<Arc<MerkleFoldingBases>> = OnceLock::new();
    static BASES_4: OnceLock<Arc<MerkleFoldingBases>> = OnceLock::new();

    match levels_per_step {
        1 => Ok(Arc::clone(BASES_1.get_or_init(|| {
            Arc::new(MerkleFoldingBases::deterministic_for_test(1).expect("L=1 test bases"))
        }))),
        2 => Ok(Arc::clone(BASES_2.get_or_init(|| {
            Arc::new(MerkleFoldingBases::deterministic_for_test(2).expect("L=2 test bases"))
        }))),
        4 => Ok(Arc::clone(BASES_4.get_or_init(|| {
            Arc::new(MerkleFoldingBases::deterministic_for_test(4).expect("L=4 test bases"))
        }))),
        _ => Err(SynthesisError::Unsatisfiable),
    }
}

// ---------------------------------------------------------------------------
// Accumulator & Step Records (with Subgroup-Checked CanonicalSerialize/Deserialize)
// ---------------------------------------------------------------------------

/// Per-step NIFS fold record `(step_pub_i, comm_W_i, comm_T_i)`.
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct MerkleStepFoldRecord {
    pub step_pub: MerkleStepPublicInputs,
    pub comm_w: G1Affine,
    pub comm_t: G1Affine,
}

/// Complete Blinded-Chain Multi-Step NIFS Accumulator for LegoGroth16 Committed Slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldedMerkleAccumulator {
    pub levels_per_step: u8,
    pub comm_w_0: G1Affine,
    pub comm_e_0: G1Affine,
    pub step_records: Vec<MerkleStepFoldRecord>,
    pub r_w_pt: G1Affine,
    pub r_e_pt: G1Affine,
}

fn check_g1_subgroup(pt: &G1Affine) -> Result<(), SerializationError> {
    if !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
        return Err(SerializationError::InvalidData);
    }
    Ok(())
}

impl Valid for FoldedMerkleAccumulator {
    fn check(&self) -> Result<(), SerializationError> {
        let num_steps = validate_levels_per_step(self.levels_per_step as usize)
            .map_err(|_| SerializationError::InvalidData)?;
        if self.step_records.len() != num_steps {
            return Err(SerializationError::InvalidData);
        }
        check_g1_subgroup(&self.comm_w_0)?;
        check_g1_subgroup(&self.comm_e_0)?;
        for rec in &self.step_records {
            check_g1_subgroup(&rec.comm_w)?;
            check_g1_subgroup(&rec.comm_t)?;
        }
        check_g1_subgroup(&self.r_w_pt)?;
        check_g1_subgroup(&self.r_e_pt)?;
        Ok(())
    }
}

impl CanonicalSerialize for FoldedMerkleAccumulator {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.levels_per_step
            .serialize_with_mode(&mut writer, compress)?;
        self.comm_w_0.serialize_with_mode(&mut writer, compress)?;
        self.comm_e_0.serialize_with_mode(&mut writer, compress)?;
        self.step_records
            .serialize_with_mode(&mut writer, compress)?;
        self.r_w_pt.serialize_with_mode(&mut writer, compress)?;
        self.r_e_pt.serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.levels_per_step.serialized_size(compress)
            + self.comm_w_0.serialized_size(compress)
            + self.comm_e_0.serialized_size(compress)
            + self.step_records.serialized_size(compress)
            + self.r_w_pt.serialized_size(compress)
            + self.r_e_pt.serialized_size(compress)
    }
}

pub(crate) fn deserialize_vec_bounded<T: CanonicalDeserialize, R: Read>(
    mut reader: R,
    compress: Compress,
    validate: Validate,
    max_len: usize,
) -> Result<Vec<T>, SerializationError> {
    let len_u64 = u64::deserialize_with_mode(&mut reader, compress, validate)?;
    let len = usize::try_from(len_u64).map_err(|_| SerializationError::InvalidData)?;
    if len > max_len {
        return Err(SerializationError::InvalidData);
    }
    let mut values = Vec::with_capacity(len.min(64));
    for _ in 0..len {
        values.push(T::deserialize_with_mode(
            &mut reader,
            compress,
            Validate::No,
        )?);
    }
    if let Validate::Yes = validate {
        T::batch_check(values.iter())?;
    }
    Ok(values)
}

impl CanonicalDeserialize for FoldedMerkleAccumulator {
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let levels_per_step = u8::deserialize_with_mode(&mut reader, compress, validate)?;
        let comm_w_0 = G1Affine::deserialize_with_mode(&mut reader, compress, validate)?;
        let comm_e_0 = G1Affine::deserialize_with_mode(&mut reader, compress, validate)?;
        let step_records = deserialize_vec_bounded::<MerkleStepFoldRecord, _>(
            &mut reader,
            compress,
            validate,
            64,
        )?;
        let r_w_pt = G1Affine::deserialize_with_mode(&mut reader, compress, validate)?;
        let r_e_pt = G1Affine::deserialize_with_mode(&mut reader, compress, validate)?;

        let out = Self {
            levels_per_step,
            comm_w_0,
            comm_e_0,
            step_records,
            r_w_pt,
            r_e_pt,
        };
        if validate == Validate::Yes {
            out.check()?;
        }
        Ok(out)
    }
}

/// Private Decider witness passed from NIFS folding into `FoldedDepth32ActionGroth16Circuit`.
#[derive(Clone, Debug)]
pub struct FoldedMerkleDeciderWitness {
    pub x_norm: [Bn254Fr; 4],
    pub w_norm: Vec<Bn254Fr>,
    pub e_norm: Vec<Bn254Fr>,
    pub comm_w_norm: G1Affine,
    pub comm_e_norm: G1Affine,
}

/// Full output of `prove_depth32_merkle_folding_with_bases` / `prove_depth32_merkle_folding`.
#[derive(Clone, Debug)]
pub struct MerkleFoldedOutput {
    pub accumulator: FoldedMerkleAccumulator,
    pub decider_witness: FoldedMerkleDeciderWitness,
    pub r_w_norm: Bn254Fr,
    pub r_e_norm: Bn254Fr,
    pub comm_cm_old: Bn254Fr,
    pub comm_root: Bn254Fr,
    pub blind_0: Bn254Fr,
    pub blind_n: Bn254Fr,
    pub root_pallas: pallas::Base,
    pub per_step_constraints: usize,
    pub per_step_witness_vars: usize,
    pub folded_constraints: usize,
}

/// Verified Fiat-Shamir values and re-derived slot commitments returned by [`verify_depth32_merkle_folding`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedMerkleFolding {
    pub x_norm: [Bn254Fr; 4],
    pub comm_w_norm: G1Affine,
    pub comm_e_norm: G1Affine,
}

// ---------------------------------------------------------------------------
// Linear Algebra, Pedersen Slot Commitment & Fiat-Shamir Helpers
// ---------------------------------------------------------------------------

/// Compute a blinded Pedersen vector commitment `MSM(bases, vec) + blind * h_g1`.
pub fn commit_pedersen_slot(
    bases: &[G1Affine],
    h_g1: G1Affine,
    vec: &[Bn254Fr],
    blind: Bn254Fr,
) -> G1Affine {
    assert_eq!(
        bases.len(),
        vec.len(),
        "Pedersen slot commitment length mismatch: {} bases vs {} scalars",
        bases.len(),
        vec.len()
    );
    let bigints: Vec<<Bn254Fr as PrimeField>::BigInt> =
        vec.par_iter().map(|x| x.into_bigint()).collect();
    let msm = G1Projective::msm_bigint(bases, &bigints);
    let blinded = msm + G1Projective::from(h_g1) * blind;
    blinded.into_affine()
}

fn mat_vec_mul(rows: &[Vec<(Bn254Fr, usize)>], z: &[Bn254Fr]) -> Vec<Bn254Fr> {
    rows.par_iter()
        .map(|row| {
            let mut acc = Bn254Fr::zero();
            for &(coeff, col) in row {
                let v = z[col];
                if !v.is_zero() {
                    acc += coeff * v;
                }
            }
            acc
        })
        .collect()
}

fn hash_canonical<T: CanonicalSerialize>(h: &mut blake3::Hasher, val: &T) {
    let mut buf = Vec::new();
    val.serialize_compressed(&mut buf)
        .expect("canonical serialization to Vec cannot fail");
    h.update(&(buf.len() as u64).to_le_bytes());
    h.update(&buf);
}

fn init_fs_transcript(
    levels_per_step: usize,
    num_steps: usize,
    comm_w_0: &G1Affine,
    comm_e_0: &G1Affine,
) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/merkle-folding-nifs/v2");
    h.update(&(levels_per_step as u64).to_le_bytes());
    h.update(&(num_steps as u64).to_le_bytes());
    hash_canonical(&mut h, comm_w_0);
    hash_canonical(&mut h, comm_e_0);
    h
}

fn step_fs_challenge(
    h: &mut blake3::Hasher,
    step_idx: usize,
    rec: &MerkleStepFoldRecord,
) -> Bn254Fr {
    h.update(&(step_idx as u64).to_le_bytes());
    hash_canonical(h, &rec.step_pub);
    hash_canonical(h, &rec.comm_w);
    hash_canonical(h, &rec.comm_t);

    let mut step_h = h.clone();
    step_h.update(b"step-r");
    let mut wide = [0u8; 64];
    step_h.finalize_xof().fill(&mut wide);
    Bn254Fr::from_le_bytes_mod_order(&wide)
}

// ---------------------------------------------------------------------------
// Prover & Verifier for Depth-32 Blinded-Chain Merkle Folding
// ---------------------------------------------------------------------------

/// Prove a depth-32 Ironwood Sinsemilla Merkle path using Blinded-Chain Multi-Step NIFS
/// (`levels_per_step ∈ {1, 2, 4}`) and explicit Pedersen slot bases (`MerkleFoldingBases`).
pub fn prove_depth32_merkle_folding_with_bases<R: RngCore + CryptoRng>(
    cm_old_x: pallas::Base,
    siblings: &[pallas::Base; MERKLE_DEPTH],
    position_bits: &[bool; MERKLE_DEPTH],
    levels_per_step: usize,
    bases: &MerkleFoldingBases,
    rng: &mut R,
) -> Result<MerkleFoldedOutput, SynthesisError> {
    let shape = merkle_step_matrices(levels_per_step)?;
    let num_steps = shape.num_steps;
    let m = shape.matrices.num_constraints;
    let k = shape.matrices.num_witness_variables;
    if bases.levels_per_step != levels_per_step
        || bases.num_witness_vars != k
        || bases.num_constraints != m
        || bases.g_w_slot.len() != k
        || bases.g_e_slot.len() != m
    {
        return Err(SynthesisError::Unsatisfiable);
    }

    // 1. Compute native nodes[0..=num_steps] and salted BN254 Poseidon commitments
    let mut nodes = Vec::with_capacity(num_steps + 1);
    nodes.push(cm_old_x);
    let mut cur = cm_old_x;
    for step in 0..num_steps {
        for j in 0..levels_per_step {
            let level = step * levels_per_step + j;
            let (left, right) = if position_bits[level] {
                (siblings[level], cur)
            } else {
                (cur, siblings[level])
            };
            cur = merkle_crh(level as u16, left, right).ok_or(SynthesisError::Unsatisfiable)?;
        }
        nodes.push(cur);
    }
    let root_pallas = cur;

    let blinds: Vec<Bn254Fr> = (0..=num_steps).map(|_| Bn254Fr::rand(rng)).collect();
    let comms: Vec<Bn254Fr> = nodes
        .iter()
        .zip(blinds.iter())
        .map(|(&n, &b)| commit_pallas_node_bn254(n, b))
        .collect();

    // Pre-sample per-step commitment blinders sequentially from rng
    let r_w_steps: Vec<Bn254Fr> = (0..num_steps).map(|_| Bn254Fr::rand(rng)).collect();
    let r_t_steps: Vec<Bn254Fr> = (0..num_steps).map(|_| Bn254Fr::rand(rng)).collect();

    // 2. Parallel step synthesis + comm_W_i + sparse A*Z_i, B*Z_i, C*Z_i
    struct StepSynthData {
        step_pub: MerkleStepPublicInputs,
        w: Vec<Bn254Fr>,
        az: Vec<Bn254Fr>,
        bz: Vec<Bn254Fr>,
        cz: Vec<Bn254Fr>,
        comm_w: G1Affine,
    }

    let step_data: Vec<StepSynthData> = (0..num_steps)
        .into_par_iter()
        .map(|i| -> Result<StepSynthData, SynthesisError> {
            let l_in = Bn254Fr::from((i * levels_per_step) as u64);
            let l_out = Bn254Fr::from(((i + 1) * levels_per_step) as u64);
            let step_pub = MerkleStepPublicInputs {
                level_in: l_in,
                comm_in: comms[i],
                level_out: l_out,
                comm_out: comms[i + 1],
            };
            let mut step_sibs = Vec::with_capacity(levels_per_step);
            let mut step_pos = Vec::with_capacity(levels_per_step);
            for j in 0..levels_per_step {
                let idx = i * levels_per_step + j;
                step_sibs.push(Some(pasta_to_pallas_ark(siblings[idx])));
                step_pos.push(Some(position_bits[idx]));
            }
            let circ = MerkleStepCircuit {
                levels_per_step,
                level_in: Some(step_pub.level_in),
                comm_in: Some(step_pub.comm_in),
                level_out: Some(step_pub.level_out),
                comm_out: Some(step_pub.comm_out),
                node_in: Some(pasta_to_pallas_ark(nodes[i])),
                blind_in: Some(blinds[i]),
                blind_out: Some(blinds[i + 1]),
                siblings: step_sibs,
                position_bits: step_pos,
            };

            let cs = ConstraintSystem::<Bn254Fr>::new_ref();
            cs.set_optimization_goal(OptimizationGoal::Constraints);
            cs.set_mode(SynthesisMode::Prove {
                construct_matrices: false,
            });
            circ.generate_constraints(cs.clone())?;
            cs.finalize();
            let w = cs.borrow().unwrap().witness_assignment.clone();
            if w.len() != k {
                return Err(SynthesisError::Unsatisfiable);
            }

            let mut z = Vec::with_capacity(5 + k);
            z.push(Bn254Fr::one());
            z.extend_from_slice(&step_pub.as_array());
            z.extend_from_slice(&w);

            let az = mat_vec_mul(&shape.matrices.a, &z);
            let bz = mat_vec_mul(&shape.matrices.b, &z);
            let cz = mat_vec_mul(&shape.matrices.c, &z);
            let comm_w = commit_pedersen_slot(&bases.g_w_slot, bases.h_w_g1, &w, r_w_steps[i]);

            Ok(StepSynthData {
                step_pub,
                w,
                az,
                bz,
                cz,
                comm_w,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // 3. Blinding initial relaxed R1CS instance U_blind (u_0 = 0, x_0 = 0, W_0 = rand, E_0 = A Z_0 ∘ B Z_0)
    // Derive deterministic-from-rng seed so W_0 generation can run in parallel cleanly.
    let mut w0_seed = [0u8; 32];
    rng.fill_bytes(&mut w0_seed);
    let w_0: Vec<Bn254Fr> = (0..k)
        .into_par_iter()
        .map_init(
            || StdRng::from_seed(w0_seed),
            |local_rng, idx| {
                let _ = local_rng;
                let mut h = blake3::Hasher::new();
                h.update(b"zcash-praxis/u-blind-w0/v1");
                h.update(&w0_seed);
                h.update(&(idx as u64).to_le_bytes());
                let mut wide = [0u8; 64];
                h.finalize_xof().fill(&mut wide);
                Bn254Fr::from_le_bytes_mod_order(&wide)
            },
        )
        .collect();
    let r_w0 = Bn254Fr::rand(rng);
    let r_e0 = Bn254Fr::rand(rng);

    let mut z_0 = Vec::with_capacity(5 + k);
    z_0.extend_from_slice(&[Bn254Fr::zero(); 5]);
    z_0.extend_from_slice(&w_0);
    let mut az_acc = mat_vec_mul(&shape.matrices.a, &z_0);
    let mut bz_acc = mat_vec_mul(&shape.matrices.b, &z_0);
    let mut cz_acc = mat_vec_mul(&shape.matrices.c, &z_0);
    let mut e_acc: Vec<Bn254Fr> = az_acc
        .par_iter()
        .zip(bz_acc.par_iter())
        .map(|(&a, &b)| a * b)
        .collect();

    let comm_w_0 = commit_pedersen_slot(&bases.g_w_slot, bases.h_w_g1, &w_0, r_w0);
    let comm_e_0 = commit_pedersen_slot(&bases.g_e_slot, bases.h_e_g1, &e_acc, r_e0);

    let mut u_acc = Bn254Fr::zero();
    let mut x_acc = [Bn254Fr::zero(); 4];
    let mut w_acc = w_0;
    let mut r_w_acc = r_w0;
    let mut r_e_acc = r_e0;
    let mut comm_w_acc = G1Projective::from(comm_w_0);
    let mut comm_e_acc = G1Projective::from(comm_e_0);

    let mut fs_hasher = init_fs_transcript(levels_per_step, num_steps, &comm_w_0, &comm_e_0);
    let mut step_records = Vec::with_capacity(num_steps);

    // 4. Sequential Blinded-Chain NIFS folding
    for (i, s) in step_data.iter().enumerate() {
        let t_i: Vec<Bn254Fr> = (0..m)
            .into_par_iter()
            .map(|row| {
                az_acc[row] * s.bz[row] + s.az[row] * bz_acc[row] - u_acc * s.cz[row] - cz_acc[row]
            })
            .collect();

        let comm_t = commit_pedersen_slot(&bases.g_e_slot, bases.h_e_g1, &t_i, r_t_steps[i]);
        let rec = MerkleStepFoldRecord {
            step_pub: s.step_pub.clone(),
            comm_w: s.comm_w,
            comm_t,
        };
        let r_i = step_fs_challenge(&mut fs_hasher, i, &rec);
        if r_i.is_zero() {
            return Err(SynthesisError::Unsatisfiable);
        }

        u_acc += r_i;
        let x_arr = s.step_pub.as_array();
        for (acc_slot, &xi) in x_acc.iter_mut().zip(x_arr.iter()) {
            *acc_slot += r_i * xi;
        }
        w_acc
            .par_iter_mut()
            .zip(s.w.par_iter())
            .for_each(|(wa, &wi)| *wa += r_i * wi);
        e_acc
            .par_iter_mut()
            .zip(t_i.par_iter())
            .for_each(|(ea, &ti)| *ea += r_i * ti);
        az_acc
            .par_iter_mut()
            .zip(s.az.par_iter())
            .for_each(|(aa, &ai)| *aa += r_i * ai);
        bz_acc
            .par_iter_mut()
            .zip(s.bz.par_iter())
            .for_each(|(ba, &bi)| *ba += r_i * bi);
        cz_acc
            .par_iter_mut()
            .zip(s.cz.par_iter())
            .for_each(|(ca, &ci)| *ca += r_i * ci);

        r_w_acc += r_i * r_w_steps[i];
        r_e_acc += r_i * r_t_steps[i];
        comm_w_acc += G1Projective::from(rec.comm_w) * r_i;
        comm_e_acc += G1Projective::from(rec.comm_t) * r_i;

        step_records.push(rec);
    }

    // 5. Normalize by u_acc^{-1} and compute Pedersen blinding points (r_w_pt, r_e_pt)
    let u_inv = u_acc.inverse().ok_or(SynthesisError::Unsatisfiable)?;
    let u_inv_sq = u_inv.square();

    let x_norm = [
        x_acc[0] * u_inv,
        x_acc[1] * u_inv,
        x_acc[2] * u_inv,
        x_acc[3] * u_inv,
    ];
    let w_norm: Vec<Bn254Fr> = w_acc.par_iter().map(|&w| w * u_inv).collect();
    let e_norm: Vec<Bn254Fr> = e_acc.par_iter().map(|&e| e * u_inv_sq).collect();
    let r_w_norm = r_w_acc * u_inv;
    let r_e_norm = r_e_acc * u_inv_sq;
    let comm_w_norm = (comm_w_acc * u_inv).into_affine();
    let comm_e_norm = (comm_e_acc * u_inv_sq).into_affine();

    let g1_gen = G1Projective::from(G1Affine::generator());
    let r_w_pt = (g1_gen * r_w_norm).into_affine();
    let r_e_pt = (g1_gen * r_e_norm).into_affine();

    Ok(MerkleFoldedOutput {
        accumulator: FoldedMerkleAccumulator {
            levels_per_step: levels_per_step as u8,
            comm_w_0,
            comm_e_0,
            step_records,
            r_w_pt,
            r_e_pt,
        },
        decider_witness: FoldedMerkleDeciderWitness {
            x_norm,
            w_norm,
            e_norm,
            comm_w_norm,
            comm_e_norm,
        },
        r_w_norm,
        r_e_norm,
        comm_cm_old: comms[0],
        comm_root: comms[num_steps],
        blind_0: blinds[0],
        blind_n: blinds[num_steps],
        root_pallas,
        per_step_constraints: m,
        per_step_witness_vars: k,
        folded_constraints: num_steps * m,
    })
}

/// Prove a depth-32 Ironwood Sinsemilla Merkle path using Blinded-Chain Multi-Step NIFS
/// (`levels_per_step ∈ {1, 2, 4}`) with deterministic standalone Pedersen bases.
pub fn prove_depth32_merkle_folding<R: RngCore + CryptoRng>(
    cm_old_x: pallas::Base,
    siblings: &[pallas::Base; MERKLE_DEPTH],
    position_bits: &[bool; MERKLE_DEPTH],
    levels_per_step: usize,
    rng: &mut R,
) -> Result<MerkleFoldedOutput, SynthesisError> {
    let bases = cached_test_bases(levels_per_step)?;
    prove_depth32_merkle_folding_with_bases(
        cm_old_x,
        siblings,
        position_bits,
        levels_per_step,
        &bases,
        rng,
    )
}

/// Out-of-circuit verification of a [`FoldedMerkleAccumulator`] bound to `(comm_cm_old, comm_root)`:
/// 1. Validates `levels_per_step ∈ {1, 2, 4}`, step count `32 / levels_per_step`, and G1 subgroups,
/// 2. Checks contiguous IVC step chaining from `(0, comm_cm_old)` to `(32, comm_root)`,
/// 3. Replays the exact BLAKE3 Fiat-Shamir transcript (`r_i != 0`, `u_acc != 0`),
/// 4. Re-derives `(x_norm, comm_w_norm, comm_e_norm)` and checks G1 subgroup membership.
pub fn verify_depth32_merkle_folding(
    acc: &FoldedMerkleAccumulator,
    comm_cm_old: Bn254Fr,
    comm_root: Bn254Fr,
) -> Result<VerifiedMerkleFolding, String> {
    acc.check()
        .map_err(|_| "invalid FoldedMerkleAccumulator structure or G1 subgroup".to_string())?;
    let levels_per_step = acc.levels_per_step as usize;
    let num_steps = validate_levels_per_step(levels_per_step)?;
    if acc.step_records.len() != num_steps {
        return Err(format!(
            "expected {num_steps} step records, got {}",
            acc.step_records.len()
        ));
    }

    // IVC step chaining checks
    let first = &acc.step_records[0].step_pub;
    if first.level_in != Bn254Fr::zero() || first.comm_in != comm_cm_old {
        return Err("IVC initial step does not match (level=0, comm_cm_old)".to_string());
    }
    let step_delta = Bn254Fr::from(levels_per_step as u64);
    for (i, rec) in acc.step_records.iter().enumerate() {
        if rec.step_pub.level_out != rec.step_pub.level_in + step_delta {
            return Err(format!(
                "step {i} level_out != level_in + {levels_per_step}"
            ));
        }
        if i + 1 < num_steps {
            let next = &acc.step_records[i + 1].step_pub;
            if next.level_in != rec.step_pub.level_out || next.comm_in != rec.step_pub.comm_out {
                return Err(format!("IVC chain break between step {i} and {}", i + 1));
            }
        }
    }
    let last = &acc.step_records[num_steps - 1].step_pub;
    if last.level_out != Bn254Fr::from(MERKLE_DEPTH as u64) || last.comm_out != comm_root {
        return Err("IVC final step does not match (level=32, comm_root)".to_string());
    }

    // Replay Fiat-Shamir transcript
    let mut fs_hasher =
        init_fs_transcript(levels_per_step, num_steps, &acc.comm_w_0, &acc.comm_e_0);
    let mut u_acc = Bn254Fr::zero();
    let mut x_acc = [Bn254Fr::zero(); 4];
    let mut comm_w_acc = G1Projective::from(acc.comm_w_0);
    let mut comm_e_acc = G1Projective::from(acc.comm_e_0);

    for (i, rec) in acc.step_records.iter().enumerate() {
        let r_i = step_fs_challenge(&mut fs_hasher, i, rec);
        if r_i.is_zero() {
            return Err(format!("Fiat-Shamir challenge r_{i} is zero"));
        }
        u_acc += r_i;
        let x_arr = rec.step_pub.as_array();
        for (acc_slot, &xi) in x_acc.iter_mut().zip(x_arr.iter()) {
            *acc_slot += r_i * xi;
        }
        comm_w_acc += G1Projective::from(rec.comm_w) * r_i;
        comm_e_acc += G1Projective::from(rec.comm_t) * r_i;
    }

    let u_inv = u_acc
        .inverse()
        .ok_or_else(|| "accumulated folding scalar u_acc is zero".to_string())?;
    let u_inv_sq = u_inv.square();

    let x_norm = [
        x_acc[0] * u_inv,
        x_acc[1] * u_inv,
        x_acc[2] * u_inv,
        x_acc[3] * u_inv,
    ];
    let comm_w_norm = (comm_w_acc * u_inv).into_affine();
    let comm_e_norm = (comm_e_acc * u_inv_sq).into_affine();
    check_g1_subgroup(&comm_w_norm)
        .map_err(|_| "comm_w_norm failed G1 subgroup check".to_string())?;
    check_g1_subgroup(&comm_e_norm)
        .map_err(|_| "comm_e_norm failed G1 subgroup check".to_string())?;

    Ok(VerifiedMerkleFolding {
        x_norm,
        comm_w_norm,
        comm_e_norm,
    })
}
