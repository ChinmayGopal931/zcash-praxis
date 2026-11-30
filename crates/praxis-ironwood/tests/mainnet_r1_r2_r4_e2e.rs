//! Opaque-box E2E Integration Test Suite for `praxis-ironwood` (Phases 1, 2, 4):
//! - Feature 1: `k6_curve` (`Cp6`: `ark-ec::Pairing` + `ark-groth16`)
//! - Feature 2: `groth16_2chain` (`Cp6` 2-chain + `Params::main_bn254()` legacy)
//! - Feature 3: `groth16_fused` Compression (`T_2(Fq6)` / cyclotomic / multi-line)
//! - Feature 5: `praxis-ironwood::rpc` Client & Mock Server (`zcashd`/`zebra`/Crosslink)
//! - Feature 7: `praxis-lean` Differential KATs
//! - Feature 8: `zcash/ironwood` Differential KATs
//! - Feature 9: `.github/workflows/lean-kats.yml` & Lean Generators
//! - Feature 13: Folded Depth-32 `MerkleCRH` + Final Groth16 Wrap
//! - Feature 14: Apple Silicon Depth-32 Benchmark & Action Semantics / Negative Tests
//!
//! 100 tests total: 45 Tier 1 + 45 Tier 2 + 7 Tier 3 + 3 Tier 4.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use ark_bn254::{
    Bn254, Fq, Fq2, Fr, G1Affine as BnG1Affine, G1Projective as BnG1Proj, G2Affine as BnG2Affine,
    G2Projective as BnG2Proj,
};
use ark_ec::pairing::Pairing;
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{
    AdditiveGroup, BigInteger, CyclotomicMultSubgroup, Field, One, PrimeField, UniformRand, Zero,
};
use ark_groth16::{Groth16, Proof, VerifyingKey};
use ark_r1cs_std::alloc::AllocVar;
use ark_r1cs_std::eq::EqGadget;
use ark_r1cs_std::fields::fp::FpVar;
use ark_relations::r1cs::{
    ConstraintSynthesizer, ConstraintSystem, ConstraintSystemRef, SynthesisError,
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress, Validate};
use ark_snark::SNARK;
use ff::{Field as FfField, PrimeField as FfPrimeField};
use group::Group;
use pasta_curves::pallas;
use rand::{SeedableRng, rngs::StdRng};

use praxis_core::{
    ExpGroups, Msg, Params, PraxisError, QapData, Relation, RowPoints, decrypt, encrypt,
    forms::{FormMatrix, expand_form_vecs, rq_mul},
    kummer::{HonestWeights, kmul, lam, sigma, z_of},
};
use praxis_ironwood::groth16_fused::compile_fused_groth16_pairing_verifier_in_params;
use praxis_ironwood::k6_curve::{
    Fp as Cp6Fp, Fp6 as Cp6Fp6, G1Affine as Cp6G1Affine, G1Projective as Cp6G1Proj,
    G2Affine as Cp6G2Affine, G2Projective as Cp6G2Proj, cp6_g2_frobenius_q,
};
use praxis_ironwood::sinsemilla::affine_coords;
use praxis_ironwood::{
    CP6_ATE_C0, CP6_ATE_C1, Cp6, Cp6Groth16PairingWitness, FinalityMode,
    FoldedDepth32ActionGroth16Circuit, FoldedDepth32ActionMetrics, FoldedDepth32ActionProof,
    FoldedDepth32VerifyingKey, FullGroth16VerifierMetrics, FullIronwoodActionWitness,
    IronwoodActionPublic, IronwoodGroth16Package, IronwoodLeanKatBundle, KatError, KatFormOracle,
    MerkleFoldedOutput, MockRpcState, MockZcashRpcServer, PallasPointKat, PraxisLeanKatBundle,
    RpcError, SecurityProfile, TflBlockFinality, TflProbe, TwoChainGroth16Metrics, ZcashRpcClient,
    ZcashRpcConfig, ZeroKdf, bytes32_to_hex, canonical_le_hex_to_bytes, canonical_network_name,
    claim_secure_swap, commit_ivk, compile_cp6_2chain_groth16_verifier,
    compile_fused_groth16_pairing_verifier, compile_native_2chain_groth16_in_params_main,
    compute_merkle_root, cp6_2chain_params, create_buyer_payment_proof, create_marketplace_listing,
    create_secure_swap_offer, derive_nullifier, display_hash_hex_to_internal_bytes,
    encrypt_secure_swap, extract_p, fp_from_le_hex, fp_to_le_hex, fq_from_le_hex, fq_to_le_hex,
    fr_from_hex, fr_from_le_hex, fr_to_le_hex, generate_ironwood_lean_kat_bundle,
    generate_praxis_lean_kat_bundle, hex_to_bytes32, incomplete_add,
    internal_bytes_to_display_hash_hex, merkle_crh, merkle_step_matrices, note_commit,
    point_to_kat, poseidon_hash_2, poseidon_permute, prove_depth32_merkle_folding,
    prove_folded_depth32_action_groth16, prove_full_ironwood_action_groth16,
    prove_ironwood_action_groth16, prove_trustless_ironwood_pay, rpc_block_hash_to_fr,
    sample_merchant_payment, sinsemilla_hash, sinsemilla_hash_to_point, sinsemilla_s,
    sinsemilla_step, verify_depth32_merkle_folding, verify_finalized_snapshot_header_digest,
    verify_folded_depth32_action_groth16, verify_folded_depth32_action_groth16_timed,
    verify_ironwood_lean_kat_bundle, verify_payment_and_issue_unlock,
    verify_praxis_lean_kat_bundle,
};

const FUSED_BASELINE_VARS: usize = 3_398_946;
const FUSED_BASELINE_GATES: usize = 16_517;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root must resolve")
}

fn heavy_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Shared Test Circuits
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Cp6MulCircuit {
    a: Option<Fr>,
    b: Option<Fr>,
    c: Option<Fr>,
    out1: Option<Fr>,
    out2: Option<Fr>,
}

impl Cp6MulCircuit {
    fn empty() -> Self {
        Self {
            a: None,
            b: None,
            c: None,
            out1: None,
            out2: None,
        }
    }

    fn with_values(a: Fr, b: Fr, c: Fr) -> (Self, Vec<Fr>) {
        let out1 = a * b + c;
        let out2 = (a + b) * c + Fr::from(7u64);
        (
            Self {
                a: Some(a),
                b: Some(b),
                c: Some(c),
                out1: Some(out1),
                out2: Some(out2),
            },
            vec![out1, out2],
        )
    }
}

impl ConstraintSynthesizer<Fr> for Cp6MulCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let a = FpVar::new_witness(cs.clone(), || {
            self.a.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let b = FpVar::new_witness(cs.clone(), || {
            self.b.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let c = FpVar::new_witness(cs.clone(), || {
            self.c.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out1 = FpVar::new_input(cs.clone(), || {
            self.out1.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out2 = FpVar::new_input(cs, || self.out2.ok_or(SynthesisError::AssignmentMissing))?;
        (&a * &b + &c).enforce_equal(&out1)?;
        ((&a + &b) * &c + FpVar::Constant(Fr::from(7u64))).enforce_equal(&out2)?;
        Ok(())
    }
}

#[derive(Clone)]
struct Cp6AltCircuit {
    x: Option<Fr>,
    y: Option<Fr>,
    out: Option<Fr>,
}

impl Cp6AltCircuit {
    fn empty() -> Self {
        Self {
            x: None,
            y: None,
            out: None,
        }
    }

    fn with_values(x: Fr, y: Fr) -> (Self, Vec<Fr>) {
        let out = x * x * y + Fr::from(19u64);
        (
            Self {
                x: Some(x),
                y: Some(y),
                out: Some(out),
            },
            vec![out],
        )
    }
}

impl ConstraintSynthesizer<Fr> for Cp6AltCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x = FpVar::new_witness(cs.clone(), || {
            self.x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let y = FpVar::new_witness(cs.clone(), || {
            self.y.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out = FpVar::new_input(cs, || self.out.ok_or(SynthesisError::AssignmentMissing))?;
        (&x * &x * &y + FpVar::Constant(Fr::from(19u64))).enforce_equal(&out)?;
        Ok(())
    }
}

#[derive(Clone)]
struct Bn254MultiPubCircuit {
    n_pub: usize,
    x: Option<Fr>,
    pubs: Vec<Option<Fr>>,
}

impl Bn254MultiPubCircuit {
    fn empty(n_pub: usize) -> Self {
        Self {
            n_pub,
            x: None,
            pubs: vec![None; n_pub],
        }
    }

    fn with_witness(n_pub: usize, x: Fr) -> (Self, Vec<Fr>) {
        let mut pubs_val = Vec::with_capacity(n_pub);
        let mut cur = x * x + Fr::from(11u64);
        for i in 0..n_pub {
            pubs_val.push(cur);
            cur = cur * x + Fr::from((i as u64) + 5);
        }
        let pubs = pubs_val.iter().map(|&v| Some(v)).collect();
        (
            Self {
                n_pub,
                x: Some(x),
                pubs,
            },
            pubs_val,
        )
    }
}

impl ConstraintSynthesizer<Fr> for Bn254MultiPubCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x_var = FpVar::new_witness(cs.clone(), || {
            self.x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let mut expected = &x_var * &x_var + FpVar::Constant(Fr::from(11u64));
        for i in 0..self.n_pub {
            let p_var = FpVar::new_input(cs.clone(), || {
                self.pubs[i].ok_or(SynthesisError::AssignmentMissing)
            })?;
            expected.enforce_equal(&p_var)?;
            expected = &expected * &x_var + FpVar::Constant(Fr::from((i as u64) + 5));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared OnceLock Caches (Runtime Budgeting)
// ---------------------------------------------------------------------------

struct CachedCp6TwoChain {
    vk: VerifyingKey<Cp6>,
    wrong_vk: VerifyingKey<Cp6>,
    pub_inputs: Vec<Fr>,
    proof: Proof<Cp6>,
    rel: Relation<Fr>,
    wit: Vec<Fr>,
    metrics: TwoChainGroth16Metrics,
    params: Params,
    native_rel: Relation<Fr>,
    native_wit: Vec<Fr>,
    native_metrics: TwoChainGroth16Metrics,
}

fn cached_cp6_twochain() -> &'static CachedCp6TwoChain {
    static CACHE: OnceLock<CachedCp6TwoChain> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _guard = heavy_lock();
        let mut rng = StdRng::seed_from_u64(0x1001_0001);
        let (_pk_alt, wrong_vk) =
            Groth16::<Cp6>::circuit_specific_setup(Cp6AltCircuit::empty(), &mut rng).unwrap();
        let (circ, pub_inputs) =
            Cp6MulCircuit::with_values(Fr::from(13u64), Fr::from(29u64), Fr::from(41u64));
        // Prove using matched pk/vk from the same setup
        let (pk_use, vk_use) =
            Groth16::<Cp6>::circuit_specific_setup(Cp6MulCircuit::empty(), &mut rng).unwrap();
        let proof = Groth16::<Cp6>::prove(&pk_use, circ, &mut rng).unwrap();
        assert!(Groth16::<Cp6>::verify(&vk_use, &pub_inputs, &proof).unwrap());

        let (rel, wit, metrics) = compile_cp6_2chain_groth16_verifier(&vk_use, &pub_inputs, &proof)
            .expect("primary Cp6 2-chain verifier must compile");
        let params = cp6_2chain_params(
            metrics.num_vars,
            metrics.num_gates,
            metrics.max_products_per_gate,
        )
        .expect("cp6_2chain_params must succeed");
        let (native_rel, native_wit, native_metrics) =
            compile_native_2chain_groth16_in_params_main()
                .expect("native 2-chain benchmark must compile");

        CachedCp6TwoChain {
            vk: vk_use,
            wrong_vk,
            pub_inputs,
            proof,
            rel,
            wit,
            metrics,
            params,
            native_rel,
            native_wit,
            native_metrics,
        }
    })
}

struct CachedFusedPackage {
    pkg: IronwoodGroth16Package,
    other_vk: VerifyingKey<Bn254>,
    rel: Relation<Fr>,
    wit: Vec<Fr>,
    metrics: FullGroth16VerifierMetrics,
    rel_in_params: Relation<Fr>,
    wit_in_params: Vec<Fr>,
    metrics_in_params: FullGroth16VerifierMetrics,
}

fn cached_fused_package() -> &'static CachedFusedPackage {
    static CACHE: OnceLock<CachedFusedPackage> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _guard = heavy_lock();
        let mut rng = StdRng::seed_from_u64(0x1003_0001);
        let iw = FullIronwoodActionWitness::sample(3101, 200_000_000, 90_000_000, true);
        let action_pub = iw.derive_public(true, true).unwrap();
        let (_pk, pkg) = prove_ironwood_action_groth16(
            action_pub.clone(),
            200_000_000,
            &iw.nk,
            &iw.rho_old,
            &iw.psi_old,
            &mut rng,
        )
        .unwrap();
        assert!(pkg.verify().unwrap());

        let (_pk_other, other_pkg) = prove_ironwood_action_groth16(
            action_pub,
            200_000_000,
            &iw.nk,
            &iw.rho_old,
            &iw.psi_old,
            &mut rng,
        )
        .unwrap();

        let (rel, wit, metrics) =
            compile_fused_groth16_pairing_verifier(&pkg).expect("fused verifier compile");
        let params = Params::for_bn254_in_bn254();
        let (rel_in_params, wit_in_params, metrics_in_params) =
            compile_fused_groth16_pairing_verifier_in_params(&pkg, &params)
                .expect("fused verifier in params compile");

        CachedFusedPackage {
            pkg,
            other_vk: other_pkg.vk,
            rel,
            wit,
            metrics,
            rel_in_params,
            wit_in_params,
            metrics_in_params,
        }
    })
}

struct CachedFoldedAction {
    wit: FullIronwoodActionWitness,
    action_pub: IronwoodActionPublic,
    proof: FoldedDepth32ActionProof,
    metrics: FoldedDepth32ActionMetrics,
}

fn cached_folded_l1_action() -> &'static CachedFoldedAction {
    static CACHE: OnceLock<CachedFoldedAction> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _guard = heavy_lock();
        let mut rng = StdRng::seed_from_u64(0x1013_0001);
        let wit = FullIronwoodActionWitness::sample(7001, 250_000_000, 100_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();
        assert!(wit.satisfies_full_action_spec(&action_pub, false));
        let (proof, metrics) =
            prove_folded_depth32_action_groth16(&action_pub, &wit, 1, false, &mut rng)
                .expect("depth-32 L=1 folded action Groth16 prove must succeed");
        CachedFoldedAction {
            wit,
            action_pub,
            proof,
            metrics,
        }
    })
}

fn cached_l1_valid_folding() -> &'static (
    FullIronwoodActionWitness,
    IronwoodActionPublic,
    MerkleFoldedOutput,
) {
    static CACHE: OnceLock<(
        FullIronwoodActionWitness,
        IronwoodActionPublic,
        MerkleFoldedOutput,
    )> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _guard = heavy_lock();
        let mut rng = StdRng::seed_from_u64(0x1014_0002);
        let wit = FullIronwoodActionWitness::sample(7101, 180_000_000, 70_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();
        let cm_old = note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .unwrap();
        let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
        let folded = prove_depth32_merkle_folding(
            cm_old_x,
            &wit.merkle_siblings,
            &wit.merkle_position_bits,
            1,
            &mut rng,
        )
        .unwrap();
        (wit, action_pub, folded)
    })
}

fn cached_l1_dummy_folding() -> &'static (FullIronwoodActionWitness, MerkleFoldedOutput) {
    static CACHE: OnceLock<(FullIronwoodActionWitness, MerkleFoldedOutput)> = OnceLock::new();
    CACHE.get_or_init(|| {
        let _guard = heavy_lock();
        let mut rng = StdRng::seed_from_u64(0x1013_0005);
        let wit = FullIronwoodActionWitness::sample(7102, 0, 25_000_000, true);
        let cm_old = note_commit(
            &wit.gd_old,
            &wit.pkd_old,
            wit.v_old,
            wit.rho_old,
            wit.psi_old,
            wit.rcm_old,
        )
        .unwrap();
        let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
        let folded = prove_depth32_merkle_folding(
            cm_old_x,
            &wit.merkle_siblings,
            &wit.merkle_position_bits,
            1,
            &mut rng,
        )
        .unwrap();
        (wit, folded)
    })
}

fn load_praxis_kat_bundle() -> &'static PraxisLeanKatBundle {
    static CACHE: OnceLock<PraxisLeanKatBundle> = OnceLock::new();
    CACHE.get_or_init(|| {
        let path = workspace_root().join("kats/praxis_lean_kats.json");
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        serde_json::from_str(&raw).expect("praxis_lean_kats.json must parse")
    })
}

fn load_ironwood_kat_bundle() -> &'static IronwoodLeanKatBundle {
    static CACHE: OnceLock<IronwoodLeanKatBundle> = OnceLock::new();
    CACHE.get_or_init(|| {
        let path = workspace_root().join("kats/ironwood_lean_kats.json");
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        serde_json::from_str(&raw).expect("ironwood_lean_kats.json must parse")
    })
}

fn load_workflow_yaml() -> String {
    let path = workspace_root().join(".github/workflows/lean-kats.yml");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Local Helper Utilities
// ---------------------------------------------------------------------------

fn find_cp6_g1_torsion_point() -> Cp6G1Affine {
    for xu in 2u64..200 {
        let x = Cp6Fp::from(xu);
        let rhs = x * x * x + Cp6Fp::ONE;
        if let Some(y) = rhs.sqrt() {
            let pt = Cp6G1Affine::new_unchecked(x, y);
            if pt.is_on_curve() && !pt.is_in_correct_subgroup_assuming_on_curve() {
                return pt;
            }
        }
    }
    panic!("failed to locate Cp6 G1 torsion point");
}

fn find_cp6_g2_torsion_point() -> Cp6G2Affine {
    for xu in 2u64..200 {
        let x = Cp6Fp::from(xu);
        let rhs = x * x * x + Cp6Fp::from(3u64);
        if let Some(y) = rhs.sqrt() {
            let pt = Cp6G2Affine::new_unchecked(x, y);
            if pt.is_on_curve() && !pt.is_in_correct_subgroup_assuming_on_curve() {
                return pt;
            }
        }
    }
    panic!("failed to locate Cp6 G2 torsion point");
}

fn find_bn254_g2_cofactor_point() -> BnG2Affine {
    for k in 1u64..200 {
        let x = Fq2::new(Fq::from(k), Fq::one());
        if let Some(pt) = BnG2Affine::get_point_from_x_unchecked(x, false)
            && pt.is_on_curve()
            && !pt.is_in_correct_subgroup_assuming_on_curve()
        {
            return pt;
        }
    }
    panic!("failed to find BN254 G2 cofactor point");
}

fn flip_fr_hex(hex: &str) -> String {
    let v = fr_from_le_hex(hex, "flip_fr_hex").expect("valid Fr hex");
    fr_to_le_hex(&(v + Fr::one()))
}

fn flip_fp_hex(hex: &str) -> String {
    let v = fp_from_le_hex(hex, "flip_fp_hex").expect("valid Fp hex");
    fp_to_le_hex(&(v + pallas::Base::ONE))
}

fn flip_fq_hex(hex: &str) -> String {
    let v = fq_from_le_hex(hex, "flip_fq_hex").expect("valid Fq hex");
    fq_to_le_hex(&(v + pallas::Scalar::ONE))
}

fn flip_bytes32_hex(hex: &str) -> String {
    let mut b = hex_to_bytes32(hex, "flip_bytes32_hex").expect("valid 32-byte hex");
    b[0] ^= 0x01;
    bytes32_to_hex(&b)
}

fn perturb_bn_g1(pt: BnG1Affine) -> BnG1Affine {
    (BnG1Proj::from(pt) + BnG1Proj::from(BnG1Affine::generator())).into_affine()
}

fn perturb_bn_g2(pt: BnG2Affine) -> BnG2Affine {
    (BnG2Proj::from(pt) + BnG2Proj::from(BnG2Affine::generator())).into_affine()
}

fn check_folded_circuit_satisfaction(
    action_pub: &IronwoodActionPublic,
    wit: &FullIronwoodActionWitness,
    levels_per_step: usize,
    disable_cross_address: bool,
    folded: &MerkleFoldedOutput,
) -> Result<bool, SynthesisError> {
    let _guard = heavy_lock();
    let (circuit, _pub_inputs, _ivk) = FoldedDepth32ActionGroth16Circuit::from_action_and_folding(
        action_pub,
        wit,
        levels_per_step,
        disable_cross_address,
        folded.comm_cm_old,
        folded.comm_root,
        folded.blind_0,
        folded.blind_n,
        folded.root_pallas,
        folded.decider_witness.clone(),
    )?;
    let cs = ConstraintSystem::<Fr>::new_ref();
    circuit.generate_constraints(cs.clone())?;
    cs.is_satisfied()
}

struct YamlMappingScope {
    indent: usize,
    keys: BTreeSet<String>,
}

fn strip_yaml_comment_and_check_balance(content: &str, lineno: usize) -> Result<&str, String> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escape_next = false;
    let mut brackets: Vec<char> = Vec::new();
    let mut comment_start: Option<usize> = None;
    let mut prev_char: Option<char> = None;

    let mut iter = content.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if in_single {
            if ch == '\'' {
                if matches!(iter.peek(), Some(&(_, '\''))) {
                    iter.next();
                    prev_char = Some('\'');
                    continue;
                }
                in_single = false;
            }
            prev_char = Some(ch);
            continue;
        }
        if in_double {
            if escape_next {
                escape_next = false;
            } else if ch == '\\' {
                escape_next = true;
            } else if ch == '"' {
                in_double = false;
            }
            prev_char = Some(ch);
            continue;
        }

        if ch == '#' && prev_char.is_none_or(char::is_whitespace) {
            comment_start = Some(idx);
            break;
        }
        let can_open_quote =
            prev_char.is_none_or(|p| matches!(p, ' ' | '\t' | '(' | '[' | '{' | ',' | ':'));
        if ch == '\'' && can_open_quote {
            in_single = true;
        } else if ch == '"' && can_open_quote {
            in_double = true;
        } else if ch == '[' || ch == '{' {
            brackets.push(ch);
        } else if ch == ']' {
            if brackets.pop() != Some('[') {
                return Err(format!("line {lineno}: unmatched ']'"));
            }
        } else if ch == '}' && brackets.pop() != Some('{') {
            return Err(format!("line {lineno}: unmatched '}}'"));
        }
        prev_char = Some(ch);
    }

    if in_single {
        return Err(format!("line {lineno}: unclosed single quote"));
    }
    if in_double {
        return Err(format!("line {lineno}: unclosed double quote"));
    }
    if let Some(open) = brackets.last() {
        return Err(format!("line {lineno}: unclosed '{open}'"));
    }

    Ok(comment_start
        .map_or(content, |idx| &content[..idx])
        .trim_end())
}

fn split_yaml_mapping(expr: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escape_next = false;
    let mut depth = 0usize;
    let mut prev_char: Option<char> = None;

    let mut iter = expr.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if in_single {
            if ch == '\'' {
                if matches!(iter.peek(), Some(&(_, '\''))) {
                    iter.next();
                    prev_char = Some('\'');
                    continue;
                }
                in_single = false;
            }
            prev_char = Some(ch);
            continue;
        }
        if in_double {
            if escape_next {
                escape_next = false;
            } else if ch == '\\' {
                escape_next = true;
            } else if ch == '"' {
                in_double = false;
            }
            prev_char = Some(ch);
            continue;
        }

        let can_open_quote =
            prev_char.is_none_or(|p| matches!(p, ' ' | '\t' | '(' | '[' | '{' | ',' | ':'));
        if ch == '\'' && can_open_quote {
            in_single = true;
        } else if ch == '"' && can_open_quote {
            in_double = true;
        } else if ch == '[' || ch == '{' {
            depth += 1;
        } else if (ch == ']' || ch == '}') && depth > 0 {
            depth -= 1;
        } else if ch == ':' && depth == 0 {
            let followed_by_ws_or_end = iter.peek().is_none_or(|&(_, next)| next == ' ');
            if followed_by_ws_or_end {
                let key = expr[..idx].trim();
                if key.is_empty() {
                    return None;
                }
                let val = expr[idx + 1..].trim();
                return Some((key, val));
            }
        }
        prev_char = Some(ch);
    }
    None
}

fn is_block_scalar_indicator(val: &str) -> bool {
    let v = val.trim();
    let Some(first) = v.chars().next() else {
        return false;
    };
    if first != '|' && first != '>' {
        return false;
    }
    let rest = &v[1..];
    if rest.is_empty() {
        return true;
    }
    if rest.len() > 2 {
        return false;
    }
    let mut seen_chomp = false;
    let mut seen_digit = false;
    for b in rest.bytes() {
        match b {
            b'+' | b'-' if !seen_chomp => seen_chomp = true,
            b'1'..=b'9' if !seen_digit => seen_digit = true,
            _ => return false,
        }
    }
    true
}

/// Structural YAML validator checking indentation consistency, zero tabs,
/// balanced quotes/brackets, duplicate keys per scope, mapping syntax,
/// and GitHub Actions top-level mapping keys.
fn validate_github_actions_yaml(yaml: &str) -> Result<BTreeSet<String>, String> {
    if yaml.trim().is_empty() {
        return Err("workflow YAML is empty".to_string());
    }
    if yaml.contains('\t') {
        return Err("workflow YAML contains tab indentation".to_string());
    }

    let mut mapping_stack: Vec<YamlMappingScope> = Vec::new();
    let mut seq_indents: Vec<usize> = Vec::new();
    let mut pending_child_for: Option<usize> = None;
    let mut in_block_scalar_indent: Option<usize> = None;

    for (line_idx, raw_line) in yaml.lines().enumerate() {
        let lineno = line_idx + 1;
        let trimmed_end = raw_line.trim_end();
        if trimmed_end.trim().is_empty() {
            continue;
        }

        let indent = raw_line.len() - raw_line.trim_start_matches(' ').len();
        if let Some(block_indent) = in_block_scalar_indent {
            if indent > block_indent {
                continue;
            }
            in_block_scalar_indent = None;
        }

        let content = trimmed_end.trim_start();
        if content.starts_with('#') {
            continue;
        }
        if !indent.is_multiple_of(2) {
            return Err(format!("line {lineno}: odd indentation {indent}"));
        }

        let clean = strip_yaml_comment_and_check_balance(content, lineno)?;
        if clean.is_empty() {
            continue;
        }

        let is_seq_item = clean == "-" || clean.starts_with("- ");
        if is_seq_item {
            if indent == 0 && mapping_stack.is_empty() {
                return Err(format!(
                    "line {lineno}: top-level sequence is not valid GitHub Actions mapping"
                ));
            }
            while mapping_stack.last().is_some_and(|s| s.indent > indent) {
                mapping_stack.pop();
            }
            while seq_indents.last().is_some_and(|&s| s > indent) {
                seq_indents.pop();
            }

            let continuing_seq = seq_indents.last() == Some(&indent);
            if !continuing_seq {
                if let Some(parent_indent) = pending_child_for {
                    if indent != parent_indent && indent != parent_indent + 2 {
                        return Err(format!(
                            "line {lineno}: invalid sequence indentation jump from {parent_indent} to {indent}"
                        ));
                    }
                    seq_indents.push(indent);
                } else {
                    return Err(format!(
                        "line {lineno}: unexpected sequence item at indent {indent}"
                    ));
                }
            }
            pending_child_for = None;

            if clean == "-" {
                pending_child_for = Some(indent);
                continue;
            }

            let item_content = clean[2..].trim_start();
            if item_content.is_empty() {
                pending_child_for = Some(indent);
                continue;
            }

            if let Some((key, val)) = split_yaml_mapping(item_content) {
                let item_map_indent = indent + 2;
                let mut keys = BTreeSet::new();
                keys.insert(key.to_string());
                mapping_stack.push(YamlMappingScope {
                    indent: item_map_indent,
                    keys,
                });
                if is_block_scalar_indicator(val) {
                    in_block_scalar_indent = Some(indent);
                } else if val.is_empty() {
                    pending_child_for = Some(item_map_indent);
                }
            } else if is_block_scalar_indicator(item_content) {
                in_block_scalar_indent = Some(indent);
            }
            continue;
        }

        let Some((key, val)) = split_yaml_mapping(clean) else {
            return Err(format!("line {lineno}: mapping line missing ':'"));
        };

        if mapping_stack.is_empty() {
            if indent != 0 {
                return Err(format!(
                    "line {lineno}: unexpected indentation {indent} at root"
                ));
            }
            let mut keys = BTreeSet::new();
            keys.insert(key.to_string());
            mapping_stack.push(YamlMappingScope { indent: 0, keys });
        } else {
            let current_indent = mapping_stack.last().unwrap().indent;
            if indent > current_indent {
                let Some(parent_indent) = pending_child_for else {
                    return Err(format!(
                        "line {lineno}: unexpected indentation increase from {current_indent} to {indent}"
                    ));
                };
                if indent != parent_indent + 2 {
                    return Err(format!(
                        "line {lineno}: invalid indentation jump from {parent_indent} to {indent}"
                    ));
                }
                let mut keys = BTreeSet::new();
                keys.insert(key.to_string());
                mapping_stack.push(YamlMappingScope { indent, keys });
            } else {
                while mapping_stack.last().is_some_and(|s| s.indent > indent) {
                    mapping_stack.pop();
                }
                while seq_indents.last().is_some_and(|&s| s >= indent) {
                    seq_indents.pop();
                }
                let Some(scope) = mapping_stack.last_mut() else {
                    return Err(format!("line {lineno}: inconsistent indentation {indent}"));
                };
                if scope.indent != indent {
                    return Err(format!(
                        "line {lineno}: inconsistent indentation {indent} (expected {})",
                        scope.indent
                    ));
                }
                if !scope.keys.insert(key.to_string()) {
                    return Err(format!(
                        "line {lineno}: duplicate key '{key}' at indent {indent}"
                    ));
                }
            }
        }

        pending_child_for = None;
        if is_block_scalar_indicator(val) {
            in_block_scalar_indent = Some(indent);
        } else if val.is_empty() {
            pending_child_for = Some(indent);
        }
    }

    let top_keys = mapping_stack
        .first()
        .filter(|s| s.indent == 0)
        .map(|s| s.keys.clone())
        .unwrap_or_default();
    Ok(top_keys)
}

// ===========================================================================
// TIER 1: FEATURE COVERAGE (45 tests: 5 per feature)
// ===========================================================================

// --- Feature 1: k6_curve (Cp6: ark-ec::Pairing + ark-groth16) ---

#[test]
fn t1_f01_1_k6_pairing_bilinearity() {
    let mut rng = StdRng::seed_from_u64(0x1001_0001);
    let q_fr = Fr::from_le_bytes_mod_order(&<Cp6Fp as PrimeField>::MODULUS.to_bytes_le());
    assert_eq!(Fr::from(CP6_ATE_C0) + Fr::from(CP6_ATE_C1) * q_fr, Fr::ZERO);

    let g1 = Cp6G1Affine::generator();
    let g2 = Cp6G2Affine::generator();
    let e_base = Cp6::pairing(g1, g2);

    for _ in 0..4 {
        let a = Fr::rand(&mut rng);
        let b = Fr::rand(&mut rng);
        let p = (Cp6G1Proj::from(g1) * a).into_affine();
        let q = (Cp6G2Proj::from(g2) * b).into_affine();
        let lhs = Cp6::pairing(p, q).0;
        let rhs = e_base.0.cyclotomic_exp((a * b).into_bigint().0);
        assert_eq!(
            lhs, rhs,
            "Cp6 pairing must satisfy e(aP, bQ) == e(P, Q)^(ab)"
        );
    }
}

#[test]
fn t1_f01_2_k6_pairing_non_degeneracy_and_identity() {
    let g1 = Cp6G1Affine::generator();
    let g2 = Cp6G2Affine::generator();
    let e_gen = Cp6::pairing(g1, g2);
    assert!(!e_gen.0.is_one(), "e(G1, G2) must be non-trivial");

    let zero_g1 = Cp6G1Affine::zero();
    let zero_g2 = Cp6G2Affine::zero();
    assert!(
        Cp6::pairing(zero_g1, g2).0.is_one(),
        "e(0, G2) must equal 1"
    );
    assert!(
        Cp6::pairing(g1, zero_g2).0.is_one(),
        "e(G1, 0) must equal 1"
    );
    assert!(
        Cp6::pairing(zero_g1, zero_g2).0.is_one(),
        "e(0, 0) must equal 1"
    );
}

#[test]
fn t1_f01_3_k6_subgroup_membership_checks() {
    let mut rng = StdRng::seed_from_u64(0x1001_0003);
    let g1 = Cp6G1Affine::generator();
    let g2 = Cp6G2Affine::generator();
    assert!(g1.is_on_curve());
    assert!(g1.is_in_correct_subgroup_assuming_on_curve());
    assert!(g2.is_on_curve());
    assert!(g2.is_in_correct_subgroup_assuming_on_curve());
    assert_eq!(
        cp6_g2_frobenius_q(g2),
        (Cp6G2Proj::from(g2)
            * Fr::from_le_bytes_mod_order(&<Cp6Fp as PrimeField>::MODULUS.to_bytes_le()))
        .into_affine()
    );

    for _ in 0..5 {
        let s = Fr::rand(&mut rng);
        let p1 = (Cp6G1Proj::from(g1) * s).into_affine();
        let p2 = (Cp6G2Proj::from(g2) * s).into_affine();
        assert!(p1.is_on_curve() && p1.is_in_correct_subgroup_assuming_on_curve());
        assert!(p2.is_on_curve() && p2.is_in_correct_subgroup_assuming_on_curve());
    }
}

#[test]
fn t1_f01_4_k6_ark_groth16_setup_prove_verify() {
    let mut rng = StdRng::seed_from_u64(0x1001_0004);
    let (pk, vk) =
        Groth16::<Cp6>::circuit_specific_setup(Cp6MulCircuit::empty(), &mut rng).unwrap();
    let pvk = Groth16::<Cp6>::process_vk(&vk).unwrap();

    let (circ, pubs) =
        Cp6MulCircuit::with_values(Fr::from(17u64), Fr::from(23u64), Fr::from(31u64));
    let proof = Groth16::<Cp6>::prove(&pk, circ, &mut rng).unwrap();
    assert!(Groth16::<Cp6>::verify_with_processed_vk(&pvk, &pubs, &proof).unwrap());
}

#[test]
fn t1_f01_5_k6_ark_groth16_canonical_serialization_roundtrip() {
    let cached = cached_cp6_twochain();
    let mut vk_bytes = Vec::new();
    cached.vk.serialize_compressed(&mut vk_bytes).unwrap();
    let vk_de = VerifyingKey::<Cp6>::deserialize_compressed_unchecked(&vk_bytes[..]).unwrap();
    let vk_de_checked =
        VerifyingKey::<Cp6>::deserialize_with_mode(&vk_bytes[..], Compress::Yes, Validate::Yes)
            .unwrap();
    assert_eq!(vk_de, cached.vk);
    assert_eq!(vk_de_checked, cached.vk);

    let mut proof_bytes = Vec::new();
    cached.proof.serialize_compressed(&mut proof_bytes).unwrap();
    let proof_de =
        Proof::<Cp6>::deserialize_with_mode(&proof_bytes[..], Compress::Yes, Validate::Yes)
            .unwrap();
    assert_eq!(proof_de, cached.proof);
    assert!(Groth16::<Cp6>::verify(&vk_de_checked, &cached.pub_inputs, &proof_de).unwrap());
}

// --- Feature 2: groth16_2chain (Option A Cp6 + Legacy Params::main_bn254) ---

#[test]
fn t1_f02_1_compile_cp6_2chain_and_legacy_params_main() {
    let cached = cached_cp6_twochain();
    assert!(!cached.metrics.fits_params_main);
    assert!(cached.metrics.num_vars > 5_440_000);
    assert!(cached.metrics.num_gates > 23_500);
    assert!(cached.metrics.max_products_per_gate <= 2_047);
    assert!(cached.metrics.miller_steps >= 126 && cached.metrics.miller_steps <= 130);

    let p_main = Params::main_bn254();
    assert!(cached.native_metrics.fits_params_main);
    assert!(cached.native_metrics.num_vars <= p_main.n_vars);
    assert!(cached.native_metrics.num_gates <= p_main.gates_max);
    assert!(cached.native_metrics.max_products_per_gate <= p_main.products_max);
}

#[test]
fn t1_f02_2_2chain_relation_shape_and_witness_sat() {
    let cached = cached_cp6_twochain();
    assert!(cached.params.validate_bn254().is_ok());
    assert!(cached.rel.check_in_shape(&cached.params).is_ok());
    assert!(cached.rel.is_witness(&cached.wit));

    assert!(
        cached
            .native_rel
            .check_in_shape(&Params::main_bn254())
            .is_ok()
    );
    assert!(cached.native_rel.is_witness(&cached.native_wit));
}

#[test]
fn t1_f02_3_2chain_verifies_distinct_real_k6_proofs() {
    let cached = cached_cp6_twochain();
    assert!(cached.rel.is_witness(&cached.wit));

    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x1002_0003);
    let (pk2, vk2) =
        Groth16::<Cp6>::circuit_specific_setup(Cp6AltCircuit::empty(), &mut rng).unwrap();
    let (circ2, pubs2) = Cp6AltCircuit::with_values(Fr::from(91u64), Fr::from(7u64));
    let proof2 = Groth16::<Cp6>::prove(&pk2, circ2, &mut rng).unwrap();
    assert!(Groth16::<Cp6>::verify(&vk2, &pubs2, &proof2).unwrap());

    let (rel2, wit2, m2) = compile_cp6_2chain_groth16_verifier(&vk2, &pubs2, &proof2).unwrap();
    assert!(!m2.fits_params_main);
    assert!(rel2.is_witness(&wit2));
    let params2 = cp6_2chain_params(m2.num_vars, m2.num_gates, m2.max_products_per_gate).unwrap();
    assert!(rel2.check_in_shape(&params2).is_ok());
}

#[test]
fn t1_f02_4_2chain_public_input_binding() {
    let cached = cached_cp6_twochain();
    let pw = Cp6Groth16PairingWitness::compute(&cached.vk, &cached.pub_inputs, &cached.proof)
        .expect("valid Cp6 pairing witness");
    assert_eq!(pw.c * pw.c_inv, Cp6Fp6::ONE);
    assert!(!pw.m_const.is_zero());

    let mut wrong_len = cached.pub_inputs.clone();
    wrong_len.pop();
    assert!(matches!(
        Cp6Groth16PairingWitness::compute(&cached.vk, &wrong_len, &cached.proof),
        Err(PraxisError::InvalidWitness(_))
    ));

    let mut wrong_val = cached.pub_inputs.clone();
    wrong_val[0] += Fr::one();
    assert!(matches!(
        Cp6Groth16PairingWitness::compute(&cached.vk, &wrong_val, &cached.proof),
        Err(PraxisError::InvalidWitness(_))
    ));
}

#[test]
fn t1_f02_5_2chain_deterministic_compilation() {
    let cached = cached_cp6_twochain();
    let _guard = heavy_lock();
    let (rel_b, wit_b, metrics_b) =
        compile_cp6_2chain_groth16_verifier(&cached.vk, &cached.pub_inputs, &cached.proof)
            .expect("second compilation must succeed");
    assert_eq!(metrics_b.num_vars, cached.metrics.num_vars);
    assert_eq!(metrics_b.num_gates, cached.metrics.num_gates);
    assert_eq!(
        metrics_b.max_products_per_gate,
        cached.metrics.max_products_per_gate
    );
    assert_eq!(metrics_b.miller_steps, cached.metrics.miller_steps);
    assert_eq!(rel_b.n_vars, cached.rel.n_vars);
    assert_eq!(rel_b.gates.len(), cached.rel.gates.len());
    assert_eq!(wit_b, cached.wit);
    assert!(rel_b.is_witness(&wit_b));
}

// --- Feature 3: groth16_fused Compression ---

#[test]
fn t1_f03_1_compressed_fused_strictly_below_baseline() {
    let cached = cached_fused_package();
    assert!(cached.metrics.num_vars < FUSED_BASELINE_VARS);
    assert!(cached.metrics.num_gates < FUSED_BASELINE_GATES);
    assert!(cached.metrics.max_products_per_gate <= 2_047);
    assert_eq!(cached.metrics.miller_loop_steps, 65);
    assert!(cached.metrics.k_residue < 27);
}

#[test]
fn t1_f03_2_compressed_fused_witness_satisfies_relation() {
    let cached = cached_fused_package();
    assert!(cached.rel.is_witness(&cached.wit));
    assert_eq!(cached.rel.n_vars, cached.metrics.num_vars);
    assert_eq!(cached.rel.gates.len(), cached.metrics.num_gates);
}

#[test]
fn t1_f03_3_compressed_fused_multiple_public_inputs() {
    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x1003_0003);
    let params = Params::for_bn254_in_bn254();

    // 1-public-input generic package
    let (pk1, vk1) =
        Groth16::<Bn254>::circuit_specific_setup(Bn254MultiPubCircuit::empty(1), &mut rng).unwrap();
    let (c1, pub1) = Bn254MultiPubCircuit::with_witness(1, Fr::from(29u64));
    let proof1 = Groth16::<Bn254>::prove(&pk1, c1, &mut rng).unwrap();
    let iw = FullIronwoodActionWitness::sample(3301, 100_000_000, 75_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let pkg_single = IronwoodGroth16Package {
        action_public: action_pub.clone(),
        public_inputs: pub1,
        proof: proof1,
        vk: vk1,
    };
    let (rel_s, wit_s, m_s) = compile_fused_groth16_pairing_verifier(&pkg_single).unwrap();
    assert!(m_s.num_vars < FUSED_BASELINE_VARS && m_s.num_gates < FUSED_BASELINE_GATES);
    assert!(rel_s.check_in_shape(&params).is_ok() && rel_s.is_witness(&wit_s));

    // Multi-input TrustlessIronwoodPayCircuit + FullActionGroth16Circuit
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(101u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(202u64);
    let (pay_pub, pay_wit) =
        sample_merchant_payment(3302, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let (_pk_pay, pkg_pay, _) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        Fr::from(0x1111u64),
        2_950_000,
        Fr::from(0x2222u64),
        Fr::from(33u64),
        &mut rng,
    )
    .unwrap();
    assert!(pkg_pay.verify().unwrap());
    let (rel_pay, wit_pay, m_pay) = compile_fused_groth16_pairing_verifier(&pkg_pay).unwrap();
    assert!(m_pay.num_vars < FUSED_BASELINE_VARS && m_pay.num_gates < FUSED_BASELINE_GATES);
    assert!(rel_pay.check_in_shape(&params).is_ok() && rel_pay.is_witness(&wit_pay));

    let (_pk_full, pkg_full) =
        prove_full_ironwood_action_groth16(action_pub, &iw, true, &mut rng).unwrap();
    assert!(pkg_full.verify().unwrap());
    let (rel_full, wit_full, m_full) = compile_fused_groth16_pairing_verifier(&pkg_full).unwrap();
    assert!(m_full.num_vars < FUSED_BASELINE_VARS && m_full.num_gates < FUSED_BASELINE_GATES);
    assert!(rel_full.check_in_shape(&params).is_ok() && rel_full.is_witness(&wit_full));
}

#[test]
fn t1_f03_4_compressed_fused_cyclotomic_torus_equivalence() {
    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x1003_0004);
    let (pk, vk) =
        Groth16::<Bn254>::circuit_specific_setup(Bn254MultiPubCircuit::empty(3), &mut rng).unwrap();
    let base_action = FullIronwoodActionWitness::sample(3401, 50_000_000, 20_000_000, true)
        .derive_public(true, true)
        .unwrap();

    for x_val in [19u64, 73u64] {
        let (circ, pubs) = Bn254MultiPubCircuit::with_witness(3, Fr::from(x_val));
        let proof = Groth16::<Bn254>::prove(&pk, circ, &mut rng).unwrap();
        let pkg = IronwoodGroth16Package {
            action_public: base_action.clone(),
            public_inputs: pubs,
            proof,
            vk: vk.clone(),
        };
        assert!(pkg.verify().unwrap());
        let (rel, wit, _) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();
        assert!(rel.is_witness(&wit));

        let mut bad_pkg = pkg;
        bad_pkg.public_inputs[0] += Fr::one();
        assert!(!bad_pkg.verify().unwrap());
        assert!(compile_fused_groth16_pairing_verifier(&bad_pkg).is_err());
    }
}

#[test]
fn t1_f03_5_compressed_fused_fits_for_bn254_in_bn254() {
    let cached = cached_fused_package();
    let params = Params::for_bn254_in_bn254();
    assert!(params.validate_bn254().is_ok());
    assert!(cached.rel.check_in_shape(&params).is_ok());
    assert!(cached.rel_in_params.check_in_shape(&params).is_ok());
    assert!(cached.rel_in_params.is_witness(&cached.wit_in_params));
    assert_eq!(cached.metrics_in_params.num_vars, params.n_vars);
    assert_eq!(cached.metrics_in_params.num_gates, params.gates_max);
}

// --- Feature 5: praxis-ironwood::rpc Client & Mock Server ---

#[test]
fn t1_f05_1_mock_rpc_getblockchaininfo_and_getblock() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x1005_0001, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let info = client.get_blockchain_info().unwrap();
    assert_eq!(info.chain, "main");
    assert_eq!(canonical_network_name(&info.chain), "zcash-mainnet");
    assert_eq!(info.blocks, fixture.finalized_height);
    assert_eq!(info.bestblockhash, fixture.finalized_block_hash);

    let blk = client.get_block(&fixture.finalized_block_hash, 1).unwrap();
    assert_eq!(blk.height, Some(fixture.finalized_height));
    let root_hex = blk.finalorchardroot.as_deref().unwrap();
    let root_bytes = canonical_le_hex_to_bytes(root_hex).unwrap();
    let expected_root = pallas::Base::from_repr(root_bytes).unwrap();
    assert_eq!(expected_root, fixture.final_orchard_root_pallas);

    // Display-order big-endian hash <-> internal little-endian roundtrip
    let internal = display_hash_hex_to_internal_bytes(&blk.hash).unwrap();
    assert_eq!(
        internal_bytes_to_display_hash_hex(&internal),
        blk.hash.to_ascii_lowercase()
    );
    assert_eq!(
        rpc_block_hash_to_fr(&blk.hash).unwrap(),
        rpc_block_hash_to_fr(&info.bestblockhash).unwrap()
    );
}

#[test]
fn t1_f05_2_mock_rpc_v5_orchard_bundle_parse() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x1005_0002, true, false).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let raw_tx = client.get_raw_transaction(&fixture.txid).unwrap();
    assert_eq!(raw_tx.version, 5);
    assert!(raw_tx.orchard.is_some());
    assert!(raw_tx.ironwood.is_none());

    let (snapshot, bundle) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    assert_eq!(bundle, fixture.bundle);
    assert_eq!(snapshot.block_height, fixture.finalized_height);
    assert_eq!(snapshot.tx_block_height, fixture.tx_height);
    let parsed_action = IronwoodActionPublic::from_zcash_rpc_bundle(&bundle, 0).unwrap();
    assert_eq!(parsed_action, fixture.action_public);
}

#[test]
fn t1_f05_3_mock_rpc_v6_nu63_ironwood_bundle_parse() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x1005_0003, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let raw_tx = client.get_raw_transaction(&fixture.txid).unwrap();
    assert_eq!(raw_tx.version, 6);
    assert!(raw_tx.ironwood.is_some());
    assert!(raw_tx.orchard.is_none());

    let res = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink)
        .unwrap();
    assert_eq!(res.bundle, fixture.bundle);
    assert_eq!(res.action_publics, vec![fixture.action_public]);
    assert!(canonical_le_hex_to_bytes(&res.bundle.anchor).is_ok());
    assert!(canonical_le_hex_to_bytes(&res.bundle.actions[0].cmx).is_ok());
}

#[test]
fn t1_f05_4_mock_rpc_crosslink_tfl_finality() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x1005_0004, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let tip_probe = client.get_tfl_final_block_height_and_hash().unwrap();
    assert!(matches!(
        tip_probe,
        TflProbe::Available(ref t) if t.height == fixture.finalized_height && t.hash == fixture.finalized_block_hash
    ));

    let fin_probe = client
        .get_tfl_block_finality_from_hash(&fixture.tx_block_hash)
        .unwrap();
    assert_eq!(fin_probe, TflProbe::Available(TflBlockFinality::Finalized));

    let fp_probe = client.get_tfl_fat_pointer_to_bft_chain_tip().unwrap();
    assert!(matches!(fp_probe, TflProbe::Available(_)));

    let res = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink)
        .unwrap();
    assert!(res.is_crosslink_finalized);
    assert!(verify_finalized_snapshot_header_digest(&res.snapshot, res.tree_root).unwrap());
}

#[test]
fn t1_f05_5_mock_rpc_basic_auth_and_snapshot_determinism() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x1005_0005, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("e2e_rpc_user".to_string(), "e2e_rpc_pass".to_string()));
    }
    let client = ZcashRpcClient::new(server.config()).unwrap();
    let (snap1, bundle1) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    let (snap2, bundle2) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    assert_eq!(snap1, snap2);
    assert_eq!(bundle1, bundle2);

    let st_arc = server.state();
    let st = st_arc.lock().unwrap();
    assert!(!st.request_log.is_empty());
}

// --- Feature 7: praxis-lean Differential KATs ---

#[test]
fn t1_f07_1_kat_schema_metadata_and_params_main() {
    let bundle = load_praxis_kat_bundle();
    assert_eq!(bundle.kat_version, 1);
    assert!(bundle.upstream_commit.starts_with("60d3def"));
    assert_eq!(bundle.params.len(), 2);

    let main_kat = &bundle.params[0];
    let main_p = Params::main_bn254();
    assert_eq!(main_kat.name, "main_bn254");
    assert_eq!(main_kat.n_vars, main_p.n_vars);
    assert_eq!(main_kat.gates_max, main_p.gates_max);
    assert_eq!(main_kat.products_max, main_p.products_max);
    assert_eq!(main_kat.beta_dec, main_p.beta_dec);
    assert_eq!(
        fr_from_le_hex(&main_kat.beta_hex, "beta_hex").unwrap(),
        main_p.beta_fr().unwrap()
    );
    assert!(main_p.validate_bn254().is_ok());

    let toy_kat = &bundle.params[1];
    let toy_p = Params::toy_bn254();
    assert_eq!(toy_kat.name, "toy_bn254");
    assert_eq!(toy_kat.n_vars, toy_p.n_vars);
    assert_eq!(toy_kat.gates_max, toy_p.gates_max);
    assert!(toy_p.validate_bn254().is_ok());
}

#[test]
fn t1_f07_2_kat_kummer_kmul_sigma_uw_vw() {
    let bundle = load_praxis_kat_bundle();
    let toy = Params::toy_bn254();
    let beta = toy.beta_fr().unwrap();
    let k = &bundle.kummer;

    let a: Vec<Fr> =
        k.a.iter()
            .enumerate()
            .map(|(i, s)| fr_from_le_hex(s, &format!("a[{i}]")).unwrap())
            .collect();
    let b: Vec<Fr> =
        k.b.iter()
            .enumerate()
            .map(|(i, s)| fr_from_le_hex(s, &format!("b[{i}]")).unwrap())
            .collect();
    let expected_sigma: Vec<Fr> = k
        .sigma_a
        .iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("sigma[{i}]")).unwrap())
        .collect();
    let expected_kmul: Vec<Fr> = k
        .kmul_ab
        .iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("kmul[{i}]")).unwrap())
        .collect();

    assert_eq!(sigma(beta, k.sigma_s, &a), expected_sigma);
    assert_eq!(kmul(&toy, &a, &b), expected_kmul);

    let rq_a: Vec<Fr> = k
        .rq_a
        .iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("rq_a[{i}]")).unwrap())
        .collect();
    let rq_b: Vec<Fr> = k
        .rq_b
        .iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("rq_b[{i}]")).unwrap())
        .collect();
    let rq_ab: Vec<Fr> = k
        .rq_mul_ab
        .iter()
        .enumerate()
        .map(|(i, s)| fr_from_le_hex(s, &format!("rq_ab[{i}]")).unwrap())
        .collect();
    assert_eq!(rq_mul(&rq_a, &rq_b, toy.ring_d), rq_ab);

    let const_col: Vec<Vec<Fr>> = k
        .form_matrix
        .const_col
        .iter()
        .map(|row| {
            row.iter()
                .map(|s| fr_from_le_hex(s, "const_col").unwrap())
                .collect()
        })
        .collect();
    let mat: Vec<Vec<Vec<Fr>>> = k
        .form_matrix
        .mat
        .iter()
        .map(|row| {
            row.iter()
                .map(|col| {
                    col.iter()
                        .map(|s| fr_from_le_hex(s, "mat").unwrap())
                        .collect()
                })
                .collect()
        })
        .collect();
    let form_mat = FormMatrix { const_col, mat };
    let v_exp = expand_form_vecs(&toy, &form_mat);
    let x: Vec<Fr> =
        k.x.iter()
            .map(|s| fr_from_le_hex(s, "x").unwrap())
            .collect();
    let expected_z: Vec<Fr> =
        k.z.iter()
            .map(|s| fr_from_le_hex(s, "z").unwrap())
            .collect();
    let expected_u: Vec<Fr> = k
        .u_poly
        .iter()
        .map(|s| fr_from_le_hex(s, "u_poly").unwrap())
        .collect();
    let expected_v: Vec<Fr> = k
        .v_poly
        .iter()
        .map(|s| fr_from_le_hex(s, "v_poly").unwrap())
        .collect();

    let z_vec = z_of(&v_exp, &x);
    assert_eq!(z_vec, expected_z);
    let weights = HonestWeights::compute_from_z(&toy, beta, z_vec);
    assert_eq!(weights.u_poly, expected_u);
    assert_eq!(weights.v_poly, expected_v);

    let lam_s = fr_from_le_hex(&k.lam_s, "lam_s").unwrap();
    let expected_lam: Vec<Fr> = k
        .lam_at_s
        .iter()
        .map(|s| fr_from_le_hex(s, "lam_at_s").unwrap())
        .collect();
    assert_eq!(lam(&v_exp, lam_s), expected_lam);
}

#[test]
fn t1_f07_3_kat_row_points_and_qap_quotient() {
    let bundle = load_praxis_kat_bundle();
    let toy = Params::toy_bn254();
    let pts = RowPoints::construct_bn254(&toy).unwrap();
    assert_eq!(
        pts.rho,
        fr_from_le_hex(&bundle.row_points.rho, "rho").unwrap()
    );
    assert_eq!(pts.mu, fr_from_le_hex(&bundle.row_points.mu, "mu").unwrap());
    for (i, &p) in pts.all_points().iter().enumerate() {
        assert_eq!(
            p,
            fr_from_le_hex(&bundle.row_points.all_points[i], "all_points").unwrap()
        );
    }

    let mut rel = Relation::new(bundle.qap.relation.n_vars, bundle.qap.relation.gates.len());
    for (g_idx, gk) in bundle.qap.relation.gates.iter().enumerate() {
        for (l, r) in gk.left.iter().zip(gk.right.iter()) {
            let l_terms: Vec<(usize, Fr)> = l
                .iter()
                .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "l").unwrap()))
                .collect();
            let r_terms: Vec<(usize, Fr)> = r
                .iter()
                .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "r").unwrap()))
                .collect();
            rel.gates[g_idx].add_product(l_terms, r_terms);
        }
        rel.gates[g_idx].linear = gk
            .linear
            .iter()
            .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "lin").unwrap()))
            .collect();
    }
    let wit: Vec<Fr> = bundle
        .qap
        .witness
        .iter()
        .map(|s| fr_from_le_hex(s, "wit").unwrap())
        .collect();
    let bad_wit: Vec<Fr> = bundle
        .qap
        .bad_witness
        .iter()
        .map(|s| fr_from_le_hex(s, "bad_wit").unwrap())
        .collect();
    assert!(rel.is_witness(&wit));
    assert!(!rel.is_witness(&bad_wit));

    let qap = QapData::from_relation(&toy, pts, &rel).unwrap();
    let hq = qap.honest_quot(&toy, &rel, &wit).unwrap();
    let expected_hk: Vec<Fr> = bundle
        .qap
        .honest_quotient
        .hk
        .iter()
        .map(|s| fr_from_le_hex(s, "hk").unwrap())
        .collect();
    let expected_ho: Vec<Fr> = bundle
        .qap
        .honest_quotient
        .ho
        .iter()
        .map(|s| fr_from_le_hex(s, "ho").unwrap())
        .collect();
    assert_eq!(hq.hk.coeffs, expected_hk);
    assert_eq!(hq.ho.coeffs, expected_ho);
}

#[test]
fn t1_f07_4_kat_exp_groups_enc_dec_roundtrip() {
    let bundle = load_praxis_kat_bundle();
    let toy = Params::toy_bn254();
    let ed = &bundle.enc_dec;

    let const_col: Vec<Vec<Fr>> = ed
        .form_matrix
        .const_col
        .iter()
        .map(|row| {
            row.iter()
                .map(|s| fr_from_le_hex(s, "ed_const").unwrap())
                .collect()
        })
        .collect();
    let mat: Vec<Vec<Vec<Fr>>> = ed
        .form_matrix
        .mat
        .iter()
        .map(|row| {
            row.iter()
                .map(|col| {
                    col.iter()
                        .map(|s| fr_from_le_hex(s, "ed_mat").unwrap())
                        .collect()
                })
                .collect()
        })
        .collect();
    let oracle = KatFormOracle {
        matrix: FormMatrix { const_col, mat },
    };
    let msg_bytes = hex_to_bytes32(&ed.msg_hex, "msg_hex").unwrap();
    let msg: Msg = msg_bytes;

    let mut rel = Relation::new(bundle.qap.relation.n_vars, bundle.qap.relation.gates.len());
    for (g_idx, gk) in bundle.qap.relation.gates.iter().enumerate() {
        for (l, r) in gk.left.iter().zip(gk.right.iter()) {
            let lt = l
                .iter()
                .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "l").unwrap()))
                .collect();
            let rt = r
                .iter()
                .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "r").unwrap()))
                .collect();
            rel.gates[g_idx].add_product(lt, rt);
        }
        rel.gates[g_idx].linear = gk
            .linear
            .iter()
            .map(|t| (t.var_idx, fr_from_le_hex(&t.coeff, "lin").unwrap()))
            .collect();
    }
    let wit: Vec<Fr> = bundle
        .qap
        .witness
        .iter()
        .map(|s| fr_from_le_hex(s, "wit").unwrap())
        .collect();
    let pts = RowPoints::construct_bn254(&toy).unwrap();
    let qap = QapData::from_relation(&toy, pts, &rel).unwrap();
    let pp = praxis_core::PublicParams::setup(toy, rel, qap).unwrap();
    let mut rng = StdRng::seed_from_u64(0x1007_0004);
    let ct = encrypt::<ExpGroups, _, _, _>(&pp, &oracle, &ZeroKdf, &msg, &mut rng).unwrap();
    let dec = decrypt::<ExpGroups, _, _>(&pp, &oracle, &ZeroKdf, &ct, &wit)
        .unwrap()
        .expect("ExpGroups KAT decrypt must recover message");
    assert_eq!(dec, msg);
}

#[test]
fn t1_f07_5_kat_public_api_verify_all_praxis() {
    let bundle = load_praxis_kat_bundle();
    verify_praxis_lean_kat_bundle(bundle).expect("checked-in praxis_lean_kats.json must verify");
    let regen = generate_praxis_lean_kat_bundle().expect("generate_praxis_lean_kat_bundle");
    assert_eq!(&regen, bundle);
}

// --- Feature 8: zcash/ironwood Differential KATs ---

#[test]
fn t1_f08_1_kat_poseidon_p128pow5t3() {
    let bundle = load_ironwood_kat_bundle();
    for v in &bundle.poseidon_permute {
        let inp = [
            fp_from_le_hex(&v.input[0], "in0").unwrap(),
            fp_from_le_hex(&v.input[1], "in1").unwrap(),
            fp_from_le_hex(&v.input[2], "in2").unwrap(),
        ];
        let exp = [
            fp_from_le_hex(&v.output[0], "out0").unwrap(),
            fp_from_le_hex(&v.output[1], "out1").unwrap(),
            fp_from_le_hex(&v.output[2], "out2").unwrap(),
        ];
        assert_eq!(poseidon_permute(inp), exp, "poseidon_permute {}", v.name);
    }
    for v in &bundle.poseidon_hash_2 {
        let a = fp_from_le_hex(&v.a, "a").unwrap();
        let b = fp_from_le_hex(&v.b, "b").unwrap();
        let exp = fp_from_le_hex(&v.output, "out").unwrap();
        assert_eq!(poseidon_hash_2(a, b), exp, "poseidon_hash_2 {}", v.name);
    }
}

#[test]
fn t1_f08_2_kat_sinsemilla_hash_and_to_point() {
    let bundle = load_ironwood_kat_bundle();
    for s in &bundle.fixed_bases.sinsemilla_s_samples {
        let pt = sinsemilla_s(s.index);
        assert_eq!(point_to_kat(&pt), s.point, "S({}) mismatch", s.index);
    }

    for v in &bundle.incomplete_add {
        let a =
            v.a.as_ref()
                .map(|p| praxis_ironwood::point_from_kat(p, "a").unwrap());
        let b =
            v.b.as_ref()
                .map(|p| praxis_ironwood::point_from_kat(p, "b").unwrap());
        let got = match (a, b) {
            (Some(pa), Some(pb)) => incomplete_add(&pa, &pb),
            _ => None,
        };
        assert_eq!(
            got.as_ref().map(point_to_kat),
            v.output,
            "incomplete_add {}",
            v.name
        );
    }

    for v in &bundle.sinsemilla_step {
        let acc = v
            .acc
            .as_ref()
            .map(|p| praxis_ironwood::point_from_kat(p, "acc").unwrap());
        let got = acc.and_then(|pt| sinsemilla_step(&pt, v.m));
        assert_eq!(
            got.as_ref().map(point_to_kat),
            v.output,
            "sinsemilla_step {}",
            v.name
        );
    }

    for v in &bundle.sinsemilla_hash {
        let q =
            v.q.as_ref()
                .map(|p| praxis_ironwood::point_from_kat(p, "q").unwrap());
        let got_pt = q.and_then(|qp| sinsemilla_hash_to_point(&qp, &v.chunks));
        let got_fp = q.and_then(|qp| sinsemilla_hash(&qp, &v.chunks));
        assert_eq!(
            got_pt.as_ref().map(point_to_kat),
            v.output_point,
            "sinsemilla_hash_to_point {}",
            v.name
        );
        assert_eq!(
            got_fp.as_ref().map(fp_to_le_hex),
            v.output_fp,
            "sinsemilla_hash {}",
            v.name
        );
    }
}

#[test]
fn t1_f08_3_kat_commit_ivk_and_note_commit() {
    let bundle = load_ironwood_kat_bundle();
    for v in &bundle.commit_ivk {
        let ak_x = fp_from_le_hex(&v.ak_x, "ak_x").unwrap();
        let nk = fp_from_le_hex(&v.nk, "nk").unwrap();
        let rivk = fq_from_le_hex(&v.rivk, "rivk").unwrap();
        let got = commit_ivk(ak_x, nk, rivk);
        assert_eq!(
            got.as_ref().map(fp_to_le_hex),
            v.output_ivk,
            "commit_ivk {}",
            v.name
        );
    }

    for v in &bundle.note_commit {
        let gd =
            v.gd.as_ref()
                .map(|p| praxis_ironwood::point_from_kat(p, "gd").unwrap());
        let pkd = v
            .pkd
            .as_ref()
            .map(|p| praxis_ironwood::point_from_kat(p, "pkd").unwrap());
        let rho = fp_from_le_hex(&v.rho, "rho").unwrap();
        let psi = fp_from_le_hex(&v.psi, "psi").unwrap();
        let rcm = fq_from_le_hex(&v.rcm, "rcm").unwrap();
        let got_pt = match (gd, pkd) {
            (Some(g), Some(p)) => note_commit(&g, &p, v.value, rho, psi, rcm),
            _ => None,
        };
        assert_eq!(
            got_pt.as_ref().map(point_to_kat),
            v.output_point,
            "note_commit point {}",
            v.name
        );
        assert_eq!(
            got_pt.as_ref().map(|pt| fp_to_le_hex(&extract_p(pt))),
            v.output_cmx,
            "note_commit cmx {}",
            v.name
        );
    }
}

#[test]
fn t1_f08_4_kat_derive_nullifier_and_merkle_crh() {
    let bundle = load_ironwood_kat_bundle();
    for v in &bundle.derive_nullifier {
        let nk = fp_from_le_hex(&v.nk, "nk").unwrap();
        let rho = fp_from_le_hex(&v.rho, "rho").unwrap();
        let psi = fp_from_le_hex(&v.psi, "psi").unwrap();
        let cm =
            v.cm.as_ref()
                .map(|p| praxis_ironwood::point_from_kat(p, "cm").unwrap())
                .unwrap_or_else(pallas::Point::identity);
        let got = derive_nullifier(nk, rho, psi, cm);
        assert_eq!(fp_to_le_hex(&got), v.output, "derive_nullifier {}", v.name);
    }

    for v in &bundle.merkle_crh {
        let left = fp_from_le_hex(&v.left, "left").unwrap();
        let right = fp_from_le_hex(&v.right, "right").unwrap();
        let got = merkle_crh(v.level, left, right);
        assert_eq!(
            got.as_ref().map(fp_to_le_hex),
            v.output,
            "merkle_crh {}",
            v.name
        );
    }

    for v in &bundle.merkle_root {
        let leaf = fp_from_le_hex(&v.leaf_cmx, "leaf_cmx").unwrap();
        let mut sibs = [pallas::Base::ZERO; 32];
        let mut bits = [false; 32];
        for i in 0..32 {
            sibs[i] = fp_from_le_hex(&v.siblings[i], "sib").unwrap();
            bits[i] = v.position_bits[i];
        }
        let got = compute_merkle_root(leaf, &sibs, &bits);
        assert_eq!(
            got.as_ref().map(fp_to_le_hex),
            v.output,
            "merkle_root {}",
            v.name
        );
    }
}

#[test]
fn t1_f08_5_kat_public_api_verify_all_ironwood() {
    let bundle = load_ironwood_kat_bundle();
    assert!(bundle.upstream_commit.starts_with("ab5d90f"));
    verify_ironwood_lean_kat_bundle(bundle)
        .expect("checked-in ironwood_lean_kats.json must verify");
    let regen = generate_ironwood_lean_kat_bundle().expect("generate_ironwood_lean_kat_bundle");
    assert_eq!(&regen, bundle);
}

// --- Feature 9: .github/workflows/lean-kats.yml & Lean Generators ---

#[test]
fn t1_f09_1_workflow_file_exists_and_valid_yaml_structure() {
    let yaml = load_workflow_yaml();
    let top_keys = validate_github_actions_yaml(&yaml).expect("workflow YAML must be valid");
    assert!(top_keys.contains("name"));
    assert!(top_keys.contains("on"));
    assert!(top_keys.contains("jobs"));
}

#[test]
fn t1_f09_2_workflow_installs_elan_and_builds_repos() {
    let yaml = load_workflow_yaml();
    let praxis = load_praxis_kat_bundle();
    let ironwood = load_ironwood_kat_bundle();

    assert!(yaml.contains("leanprover/lean-action"));
    assert!(yaml.contains("psivesely/praxis-lean"));
    assert!(yaml.contains(&praxis.upstream_commit));
    assert!(yaml.contains("zcash/ironwood"));
    assert!(yaml.contains(&ironwood.upstream_commit));
}

#[test]
fn t1_f09_3_workflow_regenerates_and_diffs_kats() {
    let yaml = load_workflow_yaml();
    assert!(yaml.contains("lake env lean --run gen_praxis_kats.lean"));
    assert!(yaml.contains("lake env lean --run gen_ironwood_kats.lean"));
    assert!(yaml.contains("diff -u kats/praxis_lean_kats.json"));
    assert!(yaml.contains("diff -u kats/ironwood_lean_kats.json"));
}

#[test]
fn t1_f09_4_workflow_runs_rust_kat_suite() {
    let yaml = load_workflow_yaml();
    assert!(yaml.contains("rust-kat-verify"));
    assert!(yaml.contains("cargo test"));
    assert!(yaml.contains("praxis-ironwood"));
    assert!(yaml.contains("cargo clippy"));
}

#[test]
fn t1_f09_5_lean_generator_scripts_present_and_nonempty() {
    let root = workspace_root();
    let praxis_gen = std::fs::read_to_string(root.join("scripts/lean-kats/gen_praxis_kats.lean"))
        .expect("gen_praxis_kats.lean must exist");
    let ironwood_gen =
        std::fs::read_to_string(root.join("scripts/lean-kats/gen_ironwood_kats.lean"))
            .expect("gen_ironwood_kats.lean must exist");

    assert!(!praxis_gen.trim().is_empty());
    assert!(praxis_gen.contains("import Praxis.Params"));
    assert!(praxis_gen.contains("Praxis.Kummer"));
    assert!(praxis_gen.contains("Praxis.Enc"));
    assert!(praxis_gen.contains("Praxis.Dec"));

    assert!(!ironwood_gen.trim().is_empty());
    assert!(ironwood_gen.contains("import Zcash.Circuits.Specs.Sinsemilla"));
    assert!(ironwood_gen.contains("Zcash.Circuits.Action.DeriveNullifier"));
    assert!(ironwood_gen.contains("Zcash.Circuits.Sinsemilla.Merkle"));
    assert!(ironwood_gen.contains("Zcash.Circuits.NoteCommit.MainTheorems"));
}

// --- Feature 13: Folded Depth-32 MerkleCRH + Final Groth16 Wrap ---

#[test]
fn t1_f13_1_folded_merkle_1_level_per_step() {
    let (_wit, _action_pub, out) = cached_l1_valid_folding();
    let expected_root = compute_merkle_root(
        affine_coords(
            &note_commit(
                &_wit.gd_old,
                &_wit.pkd_old,
                _wit.v_old,
                _wit.rho_old,
                _wit.psi_old,
                _wit.rcm_old,
            )
            .unwrap(),
        )
        .unwrap()
        .0,
        &_wit.merkle_siblings,
        &_wit.merkle_position_bits,
    )
    .unwrap();

    assert_eq!(out.accumulator.levels_per_step, 1);
    assert_eq!(out.accumulator.step_records.len(), 32);
    assert_eq!(out.root_pallas, expected_root);
    let verified =
        verify_depth32_merkle_folding(&out.accumulator, out.comm_cm_old, out.comm_root).unwrap();
    assert_eq!(verified.x_norm, out.decider_witness.x_norm);
}

#[test]
fn t1_f13_2_folded_merkle_2_levels_per_step() {
    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x1013_0002);
    let wit = FullIronwoodActionWitness::sample(7302, 150_000_000, 50_000_000, true);
    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let expected_root =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();

    let out = prove_depth32_merkle_folding(
        cm_old_x,
        &wit.merkle_siblings,
        &wit.merkle_position_bits,
        2,
        &mut rng,
    )
    .unwrap();
    assert_eq!(out.accumulator.levels_per_step, 2);
    assert_eq!(out.accumulator.step_records.len(), 16);
    assert_eq!(out.root_pallas, expected_root);
    let verified =
        verify_depth32_merkle_folding(&out.accumulator, out.comm_cm_old, out.comm_root).unwrap();
    assert_eq!(verified.comm_w_norm, out.decider_witness.comm_w_norm);
    assert_eq!(verified.comm_e_norm, out.decider_witness.comm_e_norm);
}

#[test]
fn t1_f13_3_folded_merkle_4_levels_per_step() {
    let mut rng = StdRng::seed_from_u64(0x1013_0003);
    let wit = FullIronwoodActionWitness::sample(7304, 150_000_000, 50_000_000, true);
    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let expected_root =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();

    let out = {
        let _guard = heavy_lock();
        prove_depth32_merkle_folding(
            cm_old_x,
            &wit.merkle_siblings,
            &wit.merkle_position_bits,
            4,
            &mut rng,
        )
        .unwrap()
    };
    assert_eq!(out.accumulator.levels_per_step, 4);
    assert_eq!(out.accumulator.step_records.len(), 8);
    assert_eq!(out.root_pallas, expected_root);
    let verified =
        verify_depth32_merkle_folding(&out.accumulator, out.comm_cm_old, out.comm_root).unwrap();
    assert_eq!(verified.x_norm, out.decider_witness.x_norm);
}

#[test]
fn t1_f13_4_full_depth32_action_groth16_prove_and_verify() {
    let cached = cached_folded_l1_action();
    let expected_pub = cached.wit.derive_public(true, true).unwrap();
    assert_eq!(cached.proof.action_public, expected_pub);
    assert!(verify_folded_depth32_action_groth16(&cached.proof).unwrap());
}

#[test]
fn t1_f13_5_zero_value_old_note_merkle_bypass_semantics() {
    let (dummy_wit, dummy_folded) = cached_l1_dummy_folding();
    let mut dummy_pub = dummy_wit.derive_public(false, true).unwrap();
    // Arbitrary anchor != computed merkle root MUST still satisfy v_old * (root - anchor) == 0
    dummy_pub.rt += pallas::Base::from(0xDEAD_BEEFu64);
    assert!(dummy_wit.satisfies_full_action_spec(&dummy_pub, true));
    assert!(
        check_folded_circuit_satisfaction(&dummy_pub, dummy_wit, 1, true, dummy_folded)
            .expect("dummy spend circuit check must run"),
        "v_old == 0 dummy spend with arbitrary anchor must satisfy folded Action circuit"
    );
}

// --- Feature 14: Apple Silicon Depth-32 Benchmark & Action Semantics ---

#[test]
fn t1_f14_1_depth32_proving_and_verification_metrics_reported() {
    let cached = cached_folded_l1_action();
    let (ok, verify_dt) = verify_folded_depth32_action_groth16_timed(&cached.proof).unwrap();
    assert!(ok);

    let m = &cached.metrics;
    assert_eq!(m.levels_per_step, 1);
    assert_eq!(m.num_steps, 32);
    assert!(m.per_step_r1cs_constraints > 0);
    assert!(m.per_step_witness_vars > 0);
    assert_eq!(m.folded_constraints, 32 * m.per_step_r1cs_constraints);
    assert!(m.final_groth16_wrap_constraints > 0);
    assert!(m.folding_time > Duration::ZERO);
    assert!(m.groth16_prove_time > Duration::ZERO);
    assert!(m.total_prove_time > Duration::ZERO);
    assert!(m.verify_time > Duration::ZERO);
    assert!(verify_dt > Duration::ZERO);

    let mut proof_bytes = Vec::new();
    cached.proof.serialize_compressed(&mut proof_bytes).unwrap();
    println!(
        "Apple Silicon Depth-32 Folded Action (L={}): steps={}, per_step_r1cs={}, \
         folded_r1cs={}, final_wrap_r1cs={}, fold_ms={:.2}, g16_prove_ms={:.2}, \
         total_prove_ms={:.2}, verify_ms={:.3}, proof_bytes={}",
        m.levels_per_step,
        m.num_steps,
        m.per_step_r1cs_constraints,
        m.folded_constraints,
        m.final_groth16_wrap_constraints,
        m.folding_time.as_secs_f64() * 1e3,
        m.groth16_prove_time.as_secs_f64() * 1e3,
        m.total_prove_time.as_secs_f64() * 1e3,
        verify_dt.as_secs_f64() * 1e3,
        proof_bytes.len()
    );
}

#[test]
fn t1_f14_2_cross_address_vs_same_address_action_prove_verify() {
    let mut rng = StdRng::seed_from_u64(0x1014_0002);
    let cross_wit = FullIronwoodActionWitness::sample(7402, 140_000_000, 60_000_000, false);
    let cross_pub = cross_wit.derive_public(true, true).unwrap();
    assert!(cross_wit.satisfies_full_action_spec(&cross_pub, false));
    assert!(!cross_wit.satisfies_full_action_spec(&cross_pub, true));

    let cm_old = note_commit(
        &cross_wit.gd_old,
        &cross_wit.pkd_old,
        cross_wit.v_old,
        cross_wit.rho_old,
        cross_wit.psi_old,
        cross_wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let folded = {
        let _guard = heavy_lock();
        prove_depth32_merkle_folding(
            cm_old_x,
            &cross_wit.merkle_siblings,
            &cross_wit.merkle_position_bits,
            1,
            &mut rng,
        )
        .unwrap()
    };

    // disable_cross_address = false -> satisfied
    assert!(
        check_folded_circuit_satisfaction(&cross_pub, &cross_wit, 1, false, &folded).unwrap(),
        "cross-address action with disable_cross_address=false must satisfy"
    );
    // disable_cross_address = true -> unsatisfied
    assert!(
        !check_folded_circuit_satisfaction(&cross_pub, &cross_wit, 1, true, &folded).unwrap(),
        "cross-address action with disable_cross_address=true must fail"
    );
}

#[test]
fn t1_f14_3_spend_and_output_flags_combinations() {
    // 1. v_old > 0, v_new > 0: (true, true) valid; (false, true) & (true, false) invalid
    let (wit_pos, pub_tt, folded_pos) = cached_l1_valid_folding();
    assert!(check_folded_circuit_satisfaction(pub_tt, wit_pos, 1, true, folded_pos).unwrap());

    let mut pub_ft = pub_tt.clone();
    pub_ft.enable_spends = false;
    assert!(
        !check_folded_circuit_satisfaction(&pub_ft, wit_pos, 1, true, folded_pos).unwrap(),
        "enable_spends=false with v_old > 0 must be unsatisfied"
    );

    let mut pub_tf = pub_tt.clone();
    pub_tf.enable_outputs = false;
    assert!(
        !check_folded_circuit_satisfaction(&pub_tf, wit_pos, 1, true, folded_pos).unwrap(),
        "enable_outputs=false with v_new > 0 must be unsatisfied"
    );

    // 2. v_old == 0, v_new > 0: (false, true) and (true, true) both valid
    let (wit_dummy, folded_dummy) = cached_l1_dummy_folding();
    let pub_dummy_ft = wit_dummy.derive_public(false, true).unwrap();
    let pub_dummy_tt = wit_dummy.derive_public(true, true).unwrap();
    assert!(
        check_folded_circuit_satisfaction(&pub_dummy_ft, wit_dummy, 1, true, folded_dummy).unwrap()
    );
    assert!(
        check_folded_circuit_satisfaction(&pub_dummy_tt, wit_dummy, 1, true, folded_dummy).unwrap()
    );

    // 3. v_old == 0, v_new == 0: (false, false) valid (same cm_old & merkle path as dummy_wit)
    let mut wit_zero = wit_dummy.clone();
    wit_zero.v_new = 0;
    let pub_ff = wit_zero.derive_public(false, false).unwrap();
    assert!(check_folded_circuit_satisfaction(&pub_ff, &wit_zero, 1, true, folded_dummy).unwrap());
}

#[test]
fn t1_f14_4_serialized_proof_and_vk_roundtrip() {
    let cached = cached_folded_l1_action();

    let mut comp = Vec::new();
    cached.proof.serialize_compressed(&mut comp).unwrap();
    let de_comp =
        FoldedDepth32ActionProof::deserialize_with_mode(&comp[..], Compress::Yes, Validate::Yes)
            .unwrap();
    assert_eq!(de_comp, cached.proof);
    assert!(verify_folded_depth32_action_groth16(&de_comp).unwrap());

    let mut uncomp = Vec::new();
    cached.proof.serialize_uncompressed(&mut uncomp).unwrap();
    let de_uncomp =
        FoldedDepth32ActionProof::deserialize_with_mode(&uncomp[..], Compress::No, Validate::Yes)
            .unwrap();
    assert_eq!(de_uncomp, cached.proof);
    assert!(verify_folded_depth32_action_groth16(&de_uncomp).unwrap());

    let mut vk_bytes = Vec::new();
    cached
        .proof
        .groth16_vk
        .serialize_compressed(&mut vk_bytes)
        .unwrap();
    let vk_de = FoldedDepth32VerifyingKey::deserialize_compressed(&vk_bytes[..]).unwrap();
    assert_eq!(vk_de, cached.proof.groth16_vk);
}

#[test]
fn t1_f14_5_deterministic_witness_reproducibility() {
    let cached = cached_folded_l1_action();
    let wit_rebuilt = FullIronwoodActionWitness::sample(7001, 250_000_000, 100_000_000, true);
    let pub_rebuilt = wit_rebuilt.derive_public(true, true).unwrap();
    assert_eq!(pub_rebuilt, cached.action_pub);
    assert_eq!(pub_rebuilt, cached.proof.action_public);

    let (ak_x, _) = affine_coords(&wit_rebuilt.ak).unwrap();
    let expected_ivk = commit_ivk(ak_x, wit_rebuilt.nk, wit_rebuilt.rivk).unwrap();
    assert_eq!(expected_ivk, cached.proof.ivk);
    assert!(verify_folded_depth32_action_groth16(&cached.proof).unwrap());
}

// ===========================================================================
// TIER 2: BOUNDARY, CORNER & NEGATIVE CASES (45 tests: 5 per feature)
// ===========================================================================

// --- Feature 1 Boundaries ---

#[test]
fn t2_f01_1_k6_tampered_proof_rejected() {
    let cached = cached_cp6_twochain();
    let g1_gen = Cp6G1Affine::generator();
    let g2_gen = Cp6G2Affine::generator();

    let mut bad_a = cached.proof.clone();
    bad_a.a = (Cp6G1Proj::from(bad_a.a) + Cp6G1Proj::from(g1_gen)).into_affine();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &cached.pub_inputs, &bad_a).unwrap());

    let mut bad_b = cached.proof.clone();
    bad_b.b = (Cp6G2Proj::from(bad_b.b) + Cp6G2Proj::from(g2_gen)).into_affine();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &cached.pub_inputs, &bad_b).unwrap());

    let mut bad_c = cached.proof.clone();
    bad_c.c = (Cp6G1Proj::from(bad_c.c) + Cp6G1Proj::from(g1_gen)).into_affine();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &cached.pub_inputs, &bad_c).unwrap());
}

#[test]
fn t2_f01_2_k6_tampered_public_input_rejected() {
    let cached = cached_cp6_twochain();
    let mut bad_pubs = cached.pub_inputs.clone();
    bad_pubs[0] += Fr::one();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &bad_pubs, &cached.proof).unwrap());

    let mut bad_pubs2 = cached.pub_inputs.clone();
    bad_pubs2[1] -= Fr::one();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &bad_pubs2, &cached.proof).unwrap());
}

#[test]
fn t2_f01_3_k6_wrong_vk_rejected() {
    let cached = cached_cp6_twochain();
    // Same-shape fresh setup VK with distinct toxic waste
    let mut rng = StdRng::seed_from_u64(0x2001_0003);
    let (_pk_same_shape, vk_same_shape) =
        Groth16::<Cp6>::circuit_specific_setup(Cp6MulCircuit::empty(), &mut rng).unwrap();
    assert!(!Groth16::<Cp6>::verify(&vk_same_shape, &cached.pub_inputs, &cached.proof).unwrap());

    // Different-circuit VK (with wrong gamma_abc_g1 length)
    assert!(Groth16::<Cp6>::verify(&cached.wrong_vk, &cached.pub_inputs, &cached.proof).is_err());
}

#[test]
fn t2_f01_4_k6_off_curve_and_wrong_subgroup_rejected() {
    let g1_torsion = find_cp6_g1_torsion_point();
    assert!(g1_torsion.is_on_curve());
    assert!(!g1_torsion.is_in_correct_subgroup_assuming_on_curve());

    let g2_torsion = find_cp6_g2_torsion_point();
    assert!(g2_torsion.is_on_curve());
    assert!(!g2_torsion.is_in_correct_subgroup_assuming_on_curve());

    let mut bad_g1_bytes = Vec::new();
    g1_torsion.serialize_compressed(&mut bad_g1_bytes).unwrap();
    assert!(
        Cp6G1Affine::deserialize_with_mode(&bad_g1_bytes[..], Compress::Yes, Validate::Yes)
            .is_err()
    );

    let mut bad_g2_bytes = Vec::new();
    g2_torsion.serialize_compressed(&mut bad_g2_bytes).unwrap();
    assert!(
        Cp6G2Affine::deserialize_with_mode(&bad_g2_bytes[..], Compress::Yes, Validate::Yes)
            .is_err()
    );

    let g1 = Cp6G1Affine::generator();
    let off_curve = Cp6G1Affine::new_unchecked(g1.x, g1.y + Cp6Fp::ONE);
    assert!(!off_curve.is_on_curve());
}

#[test]
fn t2_f01_5_k6_identity_point_pairing_edge() {
    let cached = cached_cp6_twochain();
    let g1 = Cp6G1Affine::generator();
    let g2 = Cp6G2Affine::generator();
    assert!(Cp6::pairing(Cp6G1Affine::zero(), g2).0.is_one());
    assert!(Cp6::pairing(g1, Cp6G2Affine::zero()).0.is_one());

    let mut zero_proof = cached.proof.clone();
    zero_proof.a = Cp6G1Affine::zero();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &cached.pub_inputs, &zero_proof).unwrap());

    let mut zero_proof_b = cached.proof.clone();
    zero_proof_b.b = Cp6G2Affine::zero();
    assert!(!Groth16::<Cp6>::verify(&cached.vk, &cached.pub_inputs, &zero_proof_b).unwrap());
}

// --- Feature 2 Boundaries ---

#[test]
fn t2_f02_1_2chain_tampered_k6_proof_rejected() {
    let cached = cached_cp6_twochain();
    let mut bad_a = cached.proof.clone();
    bad_a.a = (Cp6G1Proj::from(bad_a.a) + Cp6G1Proj::from(Cp6G1Affine::generator())).into_affine();
    assert!(compile_cp6_2chain_groth16_verifier(&cached.vk, &cached.pub_inputs, &bad_a).is_err());

    let mut bad_b_torsion = cached.proof.clone();
    bad_b_torsion.b = (Cp6G2Proj::from(bad_b_torsion.b)
        + Cp6G2Proj::from(find_cp6_g2_torsion_point()))
    .into_affine();
    assert!(
        compile_cp6_2chain_groth16_verifier(&cached.vk, &cached.pub_inputs, &bad_b_torsion)
            .is_err()
    );
}

#[test]
fn t2_f02_2_2chain_tampered_k6_public_input_rejected() {
    let cached = cached_cp6_twochain();
    let mut bad_pubs = cached.pub_inputs.clone();
    bad_pubs[0] += Fr::one();
    assert!(compile_cp6_2chain_groth16_verifier(&cached.vk, &bad_pubs, &cached.proof).is_err());
}

#[test]
fn t2_f02_3_2chain_single_bit_witness_flip_rejected() {
    let cached = cached_cp6_twochain();
    let n = cached.wit.len();
    for idx in [0usize, 1, n / 2, n - 1] {
        let mut flipped = cached.wit.clone();
        flipped[idx] = Fr::one() - flipped[idx];
        assert!(
            !cached.rel.is_witness(&flipped),
            "bit flip at {idx} must invalidate 2-chain witness"
        );
    }
}

#[test]
fn t2_f02_4_2chain_non_boolean_witness_rejected() {
    let cached = cached_cp6_twochain();
    let mut non_bool = cached.wit.clone();
    non_bool[1] = Fr::from(2u64);
    assert!(!cached.rel.is_witness(&non_bool));
}

#[test]
fn t2_f02_5_2chain_truncated_witness_rejected() {
    let cached = cached_cp6_twochain();
    assert!(!cached.rel.is_witness(&cached.wit[..cached.wit.len() - 1]));
    let mut extended = cached.wit.clone();
    extended.push(Fr::zero());
    assert!(!cached.rel.is_witness(&extended));
    assert!(!cached.rel.is_witness(&[]));
}

// --- Feature 3 Boundaries ---

#[test]
fn t2_f03_1_fused_tampered_proof_a_rejected() {
    let cached = cached_fused_package();
    let mut bad_on = cached.pkg.clone();
    bad_on.proof.a = perturb_bn_g1(bad_on.proof.a);
    assert!(compile_fused_groth16_pairing_verifier(&bad_on).is_err());

    let mut bad_off = cached.pkg.clone();
    bad_off.proof.a = BnG1Affine::new_unchecked(bad_off.proof.a.x, bad_off.proof.a.y + Fq::one());
    assert!(compile_fused_groth16_pairing_verifier(&bad_off).is_err());
}

#[test]
fn t2_f03_2_fused_tampered_proof_b_c_rejected() {
    let cached = cached_fused_package();
    let mut bad_b = cached.pkg.clone();
    bad_b.proof.b = perturb_bn_g2(bad_b.proof.b);
    assert!(compile_fused_groth16_pairing_verifier(&bad_b).is_err());

    let mut bad_b_cof = cached.pkg.clone();
    bad_b_cof.proof.b = find_bn254_g2_cofactor_point();
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_cof).is_err());

    let mut bad_c = cached.pkg.clone();
    bad_c.proof.c = perturb_bn_g1(bad_c.proof.c);
    assert!(compile_fused_groth16_pairing_verifier(&bad_c).is_err());
}

#[test]
fn t2_f03_3_fused_tampered_public_inputs_rejected() {
    let cached = cached_fused_package();
    let mut mod_pub = cached.pkg.clone();
    mod_pub.public_inputs[0] += Fr::one();
    assert!(compile_fused_groth16_pairing_verifier(&mod_pub).is_err());

    let mut trunc_pub = cached.pkg.clone();
    trunc_pub.public_inputs.pop();
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&trunc_pub),
        Err(PraxisError::InvalidWitness(_))
    ));
}

#[test]
fn t2_f03_4_fused_swapped_vk_rejected() {
    let cached = cached_fused_package();
    let swapped = IronwoodGroth16Package {
        vk: cached.other_vk.clone(),
        ..cached.pkg.clone()
    };
    assert!(compile_fused_groth16_pairing_verifier(&swapped).is_err());
}

#[test]
fn t2_f03_5_fused_1bit_witness_flip_and_non_bool_rejected() {
    let cached = cached_fused_package();
    let n = cached.wit.len();
    for idx in [0usize, 1, n / 2, n - 1] {
        let mut flipped = cached.wit.clone();
        flipped[idx] = Fr::one() - flipped[idx];
        assert!(
            !cached.rel.is_witness(&flipped),
            "bit flip at {idx} must be rejected"
        );
    }

    let mut non_bool = cached.wit.clone();
    non_bool[1] = Fr::from(3u64);
    assert!(!cached.rel.is_witness(&non_bool));
    assert!(!cached.rel.is_witness(&cached.wit[..n - 1]));
}

// --- Feature 5 Boundaries ---

#[test]
fn t2_f05_1_rpc_malformed_json_and_http_500_rejected() {
    let (server, _fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x2005_0001, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.force_http_status = Some((500, "simulated 500".into()));
    }
    assert!(matches!(
        client.get_blockchain_info(),
        Err(RpcError::HttpStatus { status: 500, .. })
    ));

    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.force_http_status = None;
        st.force_malformed_json = true;
    }
    assert!(matches!(
        client.get_blockchain_info(),
        Err(RpcError::Json(_))
    ));
}

#[test]
fn t2_f05_2_rpc_http_401_unauthorized_rejected() {
    let (server, _fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x2005_0002, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("alice".into(), "secret".into()));
    }
    let bad_client =
        ZcashRpcClient::new(ZcashRpcConfig::new(server.url()).with_auth("alice", "wrong")).unwrap();
    assert!(matches!(
        bad_client.get_blockchain_info(),
        Err(RpcError::AuthFailed(401))
    ));
}

#[test]
fn t2_f05_3_rpc_unfinalized_block_rejected() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x2005_0003, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // Crosslink NotYetFinalized and CantBeFinalized
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::NotYetFinalized);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::CantBeFinalized);
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));

    // Insufficient PoW confirmations when Crosslink is disabled
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = None;
        st.crosslink_enabled = false;
        st.blocks_by_hash
            .get_mut(&fixture.tx_block_hash.to_ascii_lowercase())
            .unwrap()
            .confirmations = 2;
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::NotFinalized(_))
    ));
}

#[test]
fn t2_f05_4_rpc_json_rpc_error_code_minus5_rejected() {
    let (server, _fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x2005_0004, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    let missing_txid = "ab".repeat(32);
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&missing_txid, FinalityMode::Auto),
        Err(RpcError::JsonRpc { code: -5, .. })
    ));

    let empty_srv = MockZcashRpcServer::start(MockRpcState::default()).unwrap();
    let empty_client = ZcashRpcClient::new(empty_srv.config()).unwrap();
    assert!(matches!(
        empty_client.get_block(&"cd".repeat(32), 1),
        Err(RpcError::JsonRpc { code: -5, .. })
    ));
}

#[test]
fn t2_f05_5_rpc_invalid_hex_and_noncanonical_pallas_rejected() {
    assert!(canonical_le_hex_to_bytes("abcd").is_err());
    assert!(canonical_le_hex_to_bytes(&"zz".repeat(32)).is_err());

    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x2005_0005, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();

    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        let mut bad_bundle = fixture.bundle.clone();
        bad_bundle.anchor = "ff".repeat(32); // >= p_Pallas
        bad_bundle.actions[0].cmx = "ff".repeat(32);
        let tx_mut = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx_mut.ironwood = Some(praxis_ironwood::RpcOrchardBundle {
            anchor: Some(bad_bundle.anchor),
            flags: Some(bad_bundle.flags),
            actions: bad_bundle.actions,
            value_balance_zat: Some(0),
        });
    }
    assert!(matches!(
        client.fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::Auto),
        Err(RpcError::Validation(_))
    ));
}

// --- Feature 7 Boundaries ---

#[test]
fn t2_f07_1_kat_perturbed_params_rejected() {
    let base = load_praxis_kat_bundle();
    let mut b1 = base.clone();
    b1.params[0].n_vars += 1;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b1),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b2 = base.clone();
    b2.params[0].beta_dec = "42".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b2),
        Err(KatError::ParamsMismatch { .. })
    ));
}

#[test]
fn t2_f07_2_kat_perturbed_kummer_rejected() {
    let base = load_praxis_kat_bundle();
    let mut b = base.clone();
    b.kummer.kmul_ab[0] = flip_fr_hex(&b.kummer.kmul_ab[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b2 = base.clone();
    b2.kummer.tie_quot_scalars[0][0] = flip_fr_hex(&b2.kummer.tie_quot_scalars[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b2),
        Err(KatError::KummerMismatch { .. })
    ));
}

#[test]
fn t2_f07_3_kat_perturbed_qap_rejected() {
    let base = load_praxis_kat_bundle();
    let mut b = base.clone();
    b.qap.a_tau[0] = flip_fr_hex(&b.qap.a_tau[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b2 = base.clone();
    b2.qap.honest_quotient.ho[0] = flip_fr_hex(&b2.qap.honest_quotient.ho[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b2),
        Err(KatError::QapMismatch { .. })
    ));
}

#[test]
fn t2_f07_4_kat_perturbed_enc_dec_rejected() {
    let base = load_praxis_kat_bundle();
    let mut b1 = base.clone();
    b1.enc_dec.kappa = flip_fr_hex(&b1.enc_dec.kappa);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b1),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b2 = base.clone();
    b2.enc_dec.dec_trace.c_x_dec = "99".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b2),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b3 = base.clone();
    b3.enc_dec.cm_zero_kdf_hex = flip_bytes32_hex(&b3.enc_dec.cm_zero_kdf_hex);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b3),
        Err(KatError::EncDecMismatch { .. })
    ));
}

#[test]
fn t2_f07_5_kat_malformed_json_or_wrong_version_rejected() {
    assert!(serde_json::from_str::<PraxisLeanKatBundle>("{ not valid json").is_err());

    let base = load_praxis_kat_bundle();
    let mut b1 = base.clone();
    b1.kat_version = 999;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b1),
        Err(KatError::SchemaVersionMismatch { .. })
    ));

    let mut b2 = base.clone();
    b2.upstream_commit = "0".repeat(40);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b2),
        Err(KatError::MetadataMismatch { .. })
    ));
}

// --- Feature 8 Boundaries ---

#[test]
fn t2_f08_1_kat_perturbed_poseidon_rejected() {
    let base = load_ironwood_kat_bundle();
    let mut b1 = base.clone();
    b1.poseidon_hash_2[0].output = flip_fp_hex(&b1.poseidon_hash_2[0].output);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b1),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_hash_2",
            ..
        })
    ));

    let mut b2 = base.clone();
    b2.poseidon_permute[0].output[0] = flip_fp_hex(&b2.poseidon_permute[0].output[0]);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b2),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_permute",
            ..
        })
    ));
}

#[test]
fn t2_f08_2_kat_perturbed_sinsemilla_and_bottom_rejected() {
    let base = load_ironwood_kat_bundle();
    let s0_kat = point_to_kat(&sinsemilla_s(0));

    let mut b1 = base.clone();
    b1.sinsemilla_hash[0].output_fp = Some(flip_fp_hex(
        b1.sinsemilla_hash[0].output_fp.as_ref().unwrap(),
    ));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b1),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));

    // Bottom (None) perturbed to Some
    let mut b2 = base.clone();
    b2.sinsemilla_hash[4].output_point = Some(s0_kat);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b2),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));
}

#[test]
fn t2_f08_3_kat_perturbed_commit_ivk_rejected() {
    let base = load_ironwood_kat_bundle();
    let mut b1 = base.clone();
    b1.commit_ivk[0].output_ivk = Some(flip_fp_hex(b1.commit_ivk[0].output_ivk.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b1),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));

    let mut b2 = base.clone();
    b2.commit_ivk[0].rivk = flip_fq_hex(&b2.commit_ivk[0].rivk);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b2),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));
}

#[test]
fn t2_f08_4_kat_perturbed_note_commit_rejected() {
    let base = load_ironwood_kat_bundle();
    let mut b = base.clone();
    b.note_commit[0].output_cmx = Some(flip_fp_hex(b.note_commit[0].output_cmx.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "note_commit",
            ..
        })
    ));

    let mut b_zero = base.clone();
    b_zero.note_commit[2].output_point = Some(PallasPointKat {
        x: fp_to_le_hex(&pallas::Base::ZERO),
        y: fp_to_le_hex(&pallas::Base::ZERO),
    });
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b_zero),
        Err(KatError::InvalidPoint { .. })
    ));
}

#[test]
fn t2_f08_5_kat_perturbed_nullifier_and_merkle_rejected() {
    let base = load_ironwood_kat_bundle();
    let mut b1 = base.clone();
    b1.derive_nullifier[0].output = flip_fp_hex(&b1.derive_nullifier[0].output);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b1),
        Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            ..
        })
    ));

    let mut b2 = base.clone();
    b2.merkle_root[1].output = Some(flip_fp_hex(b2.merkle_root[1].output.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b2),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));
}

// --- Feature 9 Boundaries ---

#[test]
fn t2_f09_1_workflow_fails_on_missing_elan_check() {
    let yaml = load_workflow_yaml();
    assert!(
        !yaml.contains("|| true"),
        "CI must not swallow diff/test failures"
    );
    assert!(!yaml.contains("continue-on-error: true"));
    assert!(yaml.contains("--wfail"));

    // Negative YAML validator assertions covering all 9 malformed YAML classes:
    let bad_cases = [
        (
            "tab_indent",
            "name: test\non: push\njobs:\n\ta:\n\t\truns-on: ubuntu-latest\n",
        ),
        (
            "odd_indent",
            "name: test\non: push\njobs:\n   a:\n     runs-on: ubuntu-latest\n",
        ),
        (
            "missing_colon_top",
            "not_a_mapping\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "dup_top_keys",
            "name: test\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\njobs:\n  b:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "dup_nested_keys",
            "name: test\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    runs-on: macos-latest\n",
        ),
        (
            "missing_colon_nested",
            "name: test\non: push\njobs:\n  this_is_not_valid_yaml_mapping\n    runs-on: ubuntu-latest\n",
        ),
        (
            "unclosed_bracket_quote (bracket)",
            "name: [unclosed\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "unclosed_bracket_quote (single quote)",
            "name: test\non: 'unclosed\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "unclosed_bracket_quote (double quote)",
            "name: \"unclosed\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "unclosed_bracket_quote (brace)",
            "name: ${{ unclosed\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        ),
        (
            "bad_indent_jump",
            "name: test\non: push\njobs:\n        deep_jump: true\n  back: false\n",
        ),
        (
            "odd_indent_list_item",
            "name: test\non: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n       - name: odd\n",
        ),
    ];

    for (label, bad_yaml) in bad_cases {
        let res = validate_github_actions_yaml(bad_yaml);
        assert!(
            res.is_err(),
            "validate_github_actions_yaml must reject {label}, got {res:?}"
        );
    }
}

#[test]
fn t2_f09_2_workflow_pins_exact_lean_commits() {
    let yaml = load_workflow_yaml();
    let praxis = load_praxis_kat_bundle();
    let ironwood = load_ironwood_kat_bundle();

    assert_eq!(praxis.upstream_commit.len(), 40);
    assert!(
        praxis
            .upstream_commit
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
    );
    assert_eq!(ironwood.upstream_commit.len(), 40);
    assert!(
        ironwood
            .upstream_commit
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
    );
    assert!(yaml.contains(&format!("ref: {}", praxis.upstream_commit)));
    assert!(yaml.contains(&format!("ref: {}", ironwood.upstream_commit)));
}

#[test]
fn t2_f09_3_workflow_caches_and_targets_valid() {
    let yaml = load_workflow_yaml();
    assert!(yaml.contains("actions/cache@v4"));
    assert!(yaml.contains("build-args: \"Praxis\""));
    assert!(yaml.contains("build-args: \"--wfail Zcash\""));
}

#[test]
fn t2_f09_4_lean_scripts_reference_valid_kat_filenames() {
    let yaml = load_workflow_yaml();
    let root = workspace_root();
    assert!(root.join("kats/praxis_lean_kats.json").exists());
    assert!(root.join("kats/ironwood_lean_kats.json").exists());
    assert!(yaml.contains("scripts/lean-kats/gen_praxis_kats.lean"));
    assert!(yaml.contains("scripts/lean-kats/gen_ironwood_kats.lean"));
    assert!(yaml.contains("kats/praxis_lean_kats.json"));
    assert!(yaml.contains("kats/ironwood_lean_kats.json"));
}

#[test]
fn t2_f09_5_workflow_covers_both_repos() {
    let yaml = load_workflow_yaml();
    assert!(yaml.contains("praxis-lean-kat:"));
    assert!(yaml.contains("ironwood-kat:"));
    assert!(yaml.contains("diff -u kats/praxis_lean_kats.json"));
    assert!(yaml.contains("diff -u kats/ironwood_lean_kats.json"));
}

// --- Feature 13 Boundaries ---

#[test]
fn t2_f13_1_invalid_levels_per_step_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2013_0001);
    let wit = FullIronwoodActionWitness::sample(7501, 100_000_000, 40_000_000, true);
    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();

    for bad_l in [0usize, 3, 5, 8, 64] {
        assert!(merkle_step_matrices(bad_l).is_err());
        assert!(
            prove_depth32_merkle_folding(
                cm_old_x,
                &wit.merkle_siblings,
                &wit.merkle_position_bits,
                bad_l,
                &mut rng
            )
            .is_err()
        );
    }
}

#[test]
fn t2_f13_2_wrong_merkle_sibling_at_leaf_level0_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2013_0002);
    let (wit, action_pub, _) = cached_l1_valid_folding();
    let mut bad_wit = wit.clone();
    bad_wit.merkle_siblings[0] += pallas::Base::ONE;

    let cm_old = note_commit(
        &bad_wit.gd_old,
        &bad_wit.pkd_old,
        bad_wit.v_old,
        bad_wit.rho_old,
        bad_wit.psi_old,
        bad_wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let bad_folded = {
        let _guard = heavy_lock();
        prove_depth32_merkle_folding(
            cm_old_x,
            &bad_wit.merkle_siblings,
            &bad_wit.merkle_position_bits,
            1,
            &mut rng,
        )
        .unwrap()
    };
    assert_ne!(bad_folded.root_pallas, action_pub.rt);
    assert!(
        !check_folded_circuit_satisfaction(action_pub, &bad_wit, 1, true, &bad_folded).unwrap(),
        "perturbed leaf sibling at level 0 must fail folded Action satisfaction"
    );
}

#[test]
fn t2_f13_3_wrong_merkle_sibling_at_root_level31_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2013_0003);
    let (wit, action_pub, _) = cached_l1_valid_folding();
    let mut bad_wit = wit.clone();
    bad_wit.merkle_siblings[31] += pallas::Base::ONE;

    let cm_old = note_commit(
        &bad_wit.gd_old,
        &bad_wit.pkd_old,
        bad_wit.v_old,
        bad_wit.rho_old,
        bad_wit.psi_old,
        bad_wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let bad_folded = {
        let _guard = heavy_lock();
        prove_depth32_merkle_folding(
            cm_old_x,
            &bad_wit.merkle_siblings,
            &bad_wit.merkle_position_bits,
            1,
            &mut rng,
        )
        .unwrap()
    };
    assert_ne!(bad_folded.root_pallas, action_pub.rt);
    assert!(
        !check_folded_circuit_satisfaction(action_pub, &bad_wit, 1, true, &bad_folded).unwrap(),
        "perturbed root sibling at level 31 must fail folded Action satisfaction"
    );
}

#[test]
fn t2_f13_4_flipped_position_bit_boundary_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2013_0004);
    let (wit, action_pub, _) = cached_l1_valid_folding();

    for pos_idx in [0usize, 31] {
        let mut bad_wit = wit.clone();
        bad_wit.merkle_position_bits[pos_idx] = !bad_wit.merkle_position_bits[pos_idx];
        let cm_old = note_commit(
            &bad_wit.gd_old,
            &bad_wit.pkd_old,
            bad_wit.v_old,
            bad_wit.rho_old,
            bad_wit.psi_old,
            bad_wit.rcm_old,
        )
        .unwrap();
        let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
        let bad_folded = {
            let _guard = heavy_lock();
            prove_depth32_merkle_folding(
                cm_old_x,
                &bad_wit.merkle_siblings,
                &bad_wit.merkle_position_bits,
                1,
                &mut rng,
            )
            .unwrap()
        };
        assert_ne!(bad_folded.root_pallas, action_pub.rt);
        assert!(
            !check_folded_circuit_satisfaction(action_pub, &bad_wit, 1, true, &bad_folded).unwrap(),
            "flipped position bit at level {pos_idx} must fail folded Action satisfaction"
        );
    }
}

#[test]
fn t2_f13_5_tampered_ivc_accumulator_or_step_mismatch_rejected() {
    let (_, _, out_l1) = cached_l1_valid_folding();

    // 1. Standalone accumulator tampers
    let mut bad_comm = out_l1.accumulator.clone();
    bad_comm.step_records[0].step_pub.comm_out += Fr::one();
    assert!(
        verify_depth32_merkle_folding(&bad_comm, out_l1.comm_cm_old, out_l1.comm_root).is_err()
    );

    let mut bad_lvl = out_l1.accumulator.clone();
    bad_lvl.step_records[1].step_pub.level_out += Fr::one();
    assert!(verify_depth32_merkle_folding(&bad_lvl, out_l1.comm_cm_old, out_l1.comm_root).is_err());

    let mut bad_steps = out_l1.accumulator.clone();
    bad_steps.step_records.pop();
    assert!(
        verify_depth32_merkle_folding(&bad_steps, out_l1.comm_cm_old, out_l1.comm_root).is_err()
    );

    // 2. Full Groth16 proof accumulator tampers
    let cached = cached_folded_l1_action();
    let mut t1 = cached.proof.clone();
    t1.accumulator.comm_w_0 = perturb_bn_g1(t1.accumulator.comm_w_0);
    assert!(!verify_folded_depth32_action_groth16(&t1).unwrap());

    let mut t2 = cached.proof.clone();
    t2.accumulator.step_records[0].comm_t = perturb_bn_g1(t2.accumulator.step_records[0].comm_t);
    assert!(!verify_folded_depth32_action_groth16(&t2).unwrap());

    let mut t3 = cached.proof.clone();
    t3.accumulator.r_w_pt = perturb_bn_g1(t3.accumulator.r_w_pt);
    assert!(!verify_folded_depth32_action_groth16(&t3).unwrap());
}

// --- Feature 14 Boundaries ---

#[test]
fn t2_f14_1_wrong_nullifier_rejected() {
    let cached = cached_folded_l1_action();
    let mut bad = cached.proof.clone();
    bad.action_public.nf_old += pallas::Base::ONE;
    assert!(!verify_folded_depth32_action_groth16(&bad).unwrap());

    let mut bad_pub_in = cached.proof.clone();
    bad_pub_in.groth16_public_inputs[2] += Fr::one();
    assert!(!verify_folded_depth32_action_groth16(&bad_pub_in).unwrap());
}

#[test]
fn t2_f14_2_wrong_note_commitment_new_rejected() {
    let cached = cached_folded_l1_action();
    let mut bad = cached.proof.clone();
    bad.action_public.cm_x += pallas::Base::ONE;
    assert!(!verify_folded_depth32_action_groth16(&bad).unwrap());
}

#[test]
fn t2_f14_3_wrong_anchor_root_rejected() {
    let cached = cached_folded_l1_action();
    let mut bad = cached.proof.clone();
    bad.action_public.rt += pallas::Base::ONE;
    assert!(!verify_folded_depth32_action_groth16(&bad).unwrap());

    let (wit, action_pub, folded) = cached_l1_valid_folding();
    let mut bad_pub = action_pub.clone();
    bad_pub.rt += pallas::Base::ONE;
    assert!(
        !check_folded_circuit_satisfaction(&bad_pub, wit, 1, true, folded).unwrap(),
        "wrong anchor with v_old > 0 must fail folded Action satisfaction"
    );
}

#[test]
fn t2_f14_4_mismatched_rho_new_vs_nf_old_rejected() {
    let (wit, action_pub, folded) = cached_l1_valid_folding();
    // Construct a NoteCommit_new using rho_new = nf_old + 1 != nf_old
    let bogus_cm_new = note_commit(
        &wit.gd_new,
        &wit.pkd_new,
        wit.v_new,
        action_pub.nf_old + pallas::Base::ONE,
        wit.psi_new,
        wit.rcm_new,
    )
    .unwrap();
    let mut bad_pub = action_pub.clone();
    bad_pub.cm_x = extract_p(&bogus_cm_new);
    assert!(
        !check_folded_circuit_satisfaction(&bad_pub, wit, 1, true, folded).unwrap(),
        "mismatched rho_new != nf_old must fail folded Action satisfaction"
    );
}

#[test]
fn t2_f14_5_tampered_final_groth16_proof_rejected() {
    let cached = cached_folded_l1_action();
    let mut bad_a = cached.proof.clone();
    bad_a.groth16_proof.a = (-BnG1Proj::from(bad_a.groth16_proof.a)).into_affine();
    assert!(!verify_folded_depth32_action_groth16(&bad_a).unwrap());

    let mut bad_c = cached.proof.clone();
    bad_c.groth16_proof.c = perturb_bn_g1(bad_c.groth16_proof.c);
    assert!(!verify_folded_depth32_action_groth16(&bad_c).unwrap());
}

// ===========================================================================
// TIER 3: CROSS-FEATURE PAIRWISE INTERACTIONS (7 tests: t3_05..t3_11)
// ===========================================================================

#[test]
fn t3_05_k6_groth16_in_2chain_and_tamper() {
    let cached = cached_cp6_twochain();
    assert!(!cached.metrics.fits_params_main);
    assert!(cached.rel.check_in_shape(&cached.params).is_ok());
    assert!(cached.rel.is_witness(&cached.wit));

    // Tamper witness bit -> rejected
    let mut bad_wit = cached.wit.clone();
    bad_wit[0] = Fr::one() - bad_wit[0];
    assert!(!cached.rel.is_witness(&bad_wit));

    // Tamper proof -> rejected
    let mut bad_proof = cached.proof.clone();
    bad_proof.c =
        (Cp6G1Proj::from(bad_proof.c) + Cp6G1Proj::from(Cp6G1Affine::generator())).into_affine();
    assert!(
        compile_cp6_2chain_groth16_verifier(&cached.vk, &cached.pub_inputs, &bad_proof).is_err()
    );

    // Legacy native 2-chain fits Params::main_bn254()
    assert!(cached.native_metrics.fits_params_main);
    assert!(
        cached
            .native_rel
            .check_in_shape(&Params::main_bn254())
            .is_ok()
    );
    assert!(cached.native_rel.is_witness(&cached.native_wit));
}

#[test]
fn t3_06_compressed_groth16_fused_in_params_for_bn254_in_bn254() {
    let cached = cached_fused_package();
    let params = Params::for_bn254_in_bn254();
    assert!(params.validate_bn254().is_ok());
    assert!(cached.metrics.num_vars < FUSED_BASELINE_VARS);
    assert!(cached.metrics.num_gates < FUSED_BASELINE_GATES);
    assert!(cached.rel_in_params.check_in_shape(&params).is_ok());
    assert!(cached.rel_in_params.is_witness(&cached.wit_in_params));
}

#[test]
fn t3_07_rpc_mock_snapshot_to_ironwood_action_public() {
    let mut rng = StdRng::seed_from_u64(0x3007_0001);
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x3007_0001, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    let (rpc_snapshot, rpc_bundle) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    let parsed_action = IronwoodActionPublic::from_zcash_rpc_bundle(&rpc_bundle, 0).unwrap();
    assert_eq!(parsed_action, fixture.action_public);

    let offer = create_secure_swap_offer(
        &rpc_snapshot.network,
        fixture.tx_height + 100,
        6,
        true,
        &fixture.witness,
        &mut rng,
    )
    .unwrap();
    let secret_payload = b"t3_07_rpc_to_secure_swap_payload";
    let mut wire = Vec::new();
    encrypt_secure_swap(
        &mut wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "T3-07 RPC Swap",
        secret_payload,
        &mut rng,
    )
    .unwrap();

    let claim = claim_secure_swap(
        &mut Cursor::new(&wire),
        &fixture.witness,
        &rpc_bundle,
        &rpc_snapshot,
        &mut rng,
    )
    .unwrap();
    assert_eq!(claim.plaintext, secret_payload);
    assert!(claim.finality_groth16.verify().is_ok());
}

#[test]
fn t3_08_lean_kats_match_folded_action_primitives() {
    let iw_kat = load_ironwood_kat_bundle();
    verify_ironwood_lean_kat_bundle(iw_kat).unwrap();

    let cached = cached_folded_l1_action();
    let wit = &cached.wit;
    let (ak_x, _) = affine_coords(&wit.ak).unwrap();
    let ivk = commit_ivk(ak_x, wit.nk, wit.rivk).unwrap();
    assert_eq!(ivk, cached.proof.ivk);

    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let nf_old = derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, cm_old);
    assert_eq!(nf_old, cached.proof.action_public.nf_old);

    let cm_new = note_commit(
        &wit.gd_new,
        &wit.pkd_new,
        wit.v_new,
        nf_old,
        wit.psi_new,
        wit.rcm_new,
    )
    .unwrap();
    assert_eq!(extract_p(&cm_new), cached.proof.action_public.cm_x);

    let rt =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();
    assert_eq!(rt, cached.proof.action_public.rt);
    assert!(verify_folded_depth32_action_groth16(&cached.proof).unwrap());
}

#[test]
fn t3_09_folded_depth32_action_to_compressed_groth16_fused() {
    let cached_folded = cached_folded_l1_action();
    assert!(verify_folded_depth32_action_groth16(&cached_folded.proof).unwrap());

    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x3009_0001);
    let (_pk, pkg) = prove_ironwood_action_groth16(
        cached_folded.action_pub.clone(),
        cached_folded.wit.v_old,
        &cached_folded.wit.nk,
        &cached_folded.wit.rho_old,
        &cached_folded.wit.psi_old,
        &mut rng,
    )
    .unwrap();
    assert!(pkg.verify().unwrap());

    let params = Params::for_bn254_in_bn254();
    let (rel, wit, metrics) =
        compile_fused_groth16_pairing_verifier_in_params(&pkg, &params).unwrap();
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&wit));
    assert_eq!(metrics.num_vars, params.n_vars);
}

#[test]
fn t3_10_rpc_bundle_to_k6_2chain_verification() {
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x3010_0001, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config()).unwrap();
    let (snapshot, bundle) = client.fetch_finalized_bundle(&fixture.txid).unwrap();
    let action_pub = IronwoodActionPublic::from_zcash_rpc_bundle(&bundle, 0).unwrap();

    let header_fr = fr_from_hex(&snapshot.header_digest_hex).unwrap();
    let action_fr = action_pub.digest_bn254();
    let expected_binding = header_fr * action_fr + Fr::from(snapshot.block_height);

    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x3010_0001);
    let (pk, vk) =
        Groth16::<Cp6>::circuit_specific_setup(Cp6MulCircuit::empty(), &mut rng).unwrap();
    let (circ, pubs) =
        Cp6MulCircuit::with_values(header_fr, action_fr, Fr::from(snapshot.block_height));
    assert_eq!(pubs[0], expected_binding);
    let proof = Groth16::<Cp6>::prove(&pk, circ, &mut rng).unwrap();
    assert!(Groth16::<Cp6>::verify(&vk, &pubs, &proof).unwrap());

    let (rel, wit, metrics) = compile_cp6_2chain_groth16_verifier(&vk, &pubs, &proof).unwrap();
    let params = cp6_2chain_params(
        metrics.num_vars,
        metrics.num_gates,
        metrics.max_products_per_gate,
    )
    .unwrap();
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&wit));
}

#[test]
fn t3_11_cross_step_folding_equivalence_1_2_4() {
    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x3011_0001);
    let wit = FullIronwoodActionWitness::sample(7801, 200_000_000, 80_000_000, true);
    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .unwrap();
    let (cm_old_x, _) = affine_coords(&cm_old).unwrap();
    let expected_root =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();

    let mut roots = Vec::new();
    let mut step_counts = Vec::new();
    for &l in &[1usize, 2, 4] {
        let out = prove_depth32_merkle_folding(
            cm_old_x,
            &wit.merkle_siblings,
            &wit.merkle_position_bits,
            l,
            &mut rng,
        )
        .unwrap();
        assert_eq!(out.root_pallas, expected_root);
        let verified =
            verify_depth32_merkle_folding(&out.accumulator, out.comm_cm_old, out.comm_root)
                .unwrap();
        assert_eq!(verified.x_norm, out.decider_witness.x_norm);
        roots.push(out.root_pallas);
        step_counts.push(out.accumulator.step_records.len());
    }
    assert_eq!(roots, vec![expected_root, expected_root, expected_root]);
    assert_eq!(step_counts, vec![32, 16, 8]);
}

// ===========================================================================
// TIER 4: REAL-WORLD APPLICATION SCENARIOS (3 tests: t4_03..t4_05)
// ===========================================================================

#[test]
fn t4_03_mainnet_light_client_to_folded_action_to_bn254_in_bn254() {
    let mut rng = StdRng::seed_from_u64(0x4003_0001);
    let (server, fixture) =
        MockZcashRpcServer::with_sample_ironwood_tx(0x4003_0001, true, true).unwrap();
    let client = ZcashRpcClient::new(server.config().with_min_confirmations(6)).unwrap();

    // 1. Light-client fetches Crosslink-finalized snapshot & NU6.3 Ironwood bundle
    let tx_res = client
        .fetch_finalized_tx_snapshot(&fixture.txid, FinalityMode::RequireCrosslink)
        .unwrap();
    assert!(tx_res.is_crosslink_finalized);
    assert!(verify_finalized_snapshot_header_digest(&tx_res.snapshot, tx_res.tree_root).unwrap());
    assert_eq!(tx_res.action_publics[0], fixture.action_public);

    // 2. Depth-32 folded Orchard Action verification + marketplace settlement anchored to tip
    let folded_cached = cached_folded_l1_action();
    assert!(verify_folded_depth32_action_groth16(&folded_cached.proof).unwrap());

    let tip = client
        .fetch_finalized_tip_snapshot(FinalityMode::RequireCrosslink)
        .unwrap();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(401u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(802u64);
    let mut listing_wire = Vec::new();
    let (manifest, secret) = create_marketplace_listing(
        &mut listing_wire,
        &tip.network,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        6,
        false,
        SecurityProfile::LaptopDemo,
        "T4-03 Mainnet Light Client Listing",
        b"t4-03-secret-asset",
        &mut rng,
    )
    .unwrap();

    let (pay_pub, pay_wit) =
        sample_merchant_payment(4003, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let prev_fr = fr_from_hex(&tip.snapshot.prev_block_hash_hex).unwrap();
    let qc_fr = fr_from_hex(&tip.snapshot.finality_qc_digest_hex).unwrap();
    let (pay_proof, pay_snapshot) = create_buyer_payment_proof(
        &manifest,
        &pay_pub,
        &pay_wit,
        tip.snapshot.block_height - 6,
        tip.snapshot.block_height,
        prev_fr,
        qc_fr,
        &mut rng,
    )
    .unwrap();
    let unlock = verify_payment_and_issue_unlock(&secret, &pay_proof, &pay_snapshot).unwrap();
    assert_eq!(unlock.listing_id_hex, manifest.listing_id_hex);

    // 3. Compressed groth16_fused BN254-in-BN254 verifier shape check
    let fused_cached = cached_fused_package();
    let params = Params::for_bn254_in_bn254();
    assert!(params.validate_bn254().is_ok());
    assert!(fused_cached.rel_in_params.check_in_shape(&params).is_ok());
    assert!(
        fused_cached
            .rel_in_params
            .is_witness(&fused_cached.wit_in_params)
    );
}

#[test]
fn t4_04_cp6_2chain_private_action_verification() {
    let wit = FullIronwoodActionWitness::sample(8404, 300_000_000, 120_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let digest = action_pub.digest_bn254();

    let _guard = heavy_lock();
    let mut rng = StdRng::seed_from_u64(0x4004_0001);
    let (pk, vk) =
        Groth16::<Cp6>::circuit_specific_setup(Cp6AltCircuit::empty(), &mut rng).unwrap();
    let (circ, pubs) = Cp6AltCircuit::with_values(digest, Fr::from(53u64));
    let proof = Groth16::<Cp6>::prove(&pk, circ, &mut rng).unwrap();
    assert!(Groth16::<Cp6>::verify(&vk, &pubs, &proof).unwrap());

    let (rel, praxis_wit, metrics) =
        compile_cp6_2chain_groth16_verifier(&vk, &pubs, &proof).unwrap();
    let params = cp6_2chain_params(
        metrics.num_vars,
        metrics.num_gates,
        metrics.max_products_per_gate,
    )
    .unwrap();
    assert!(params.validate_bn254().is_ok());
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&praxis_wit));

    let mut bad_wit = praxis_wit;
    bad_wit[0] = Fr::one() - bad_wit[0];
    assert!(!rel.is_witness(&bad_wit));
}

#[test]
fn t4_05_lean_kat_and_ci_integrity_audit_scenario() {
    // 1. Differential KAT verification for both praxis-lean and zcash/ironwood
    let praxis = load_praxis_kat_bundle();
    let ironwood = load_ironwood_kat_bundle();
    verify_praxis_lean_kat_bundle(praxis).unwrap();
    verify_ironwood_lean_kat_bundle(ironwood).unwrap();

    // 2. Roundtrip generation matches checked-in JSON byte-for-byte
    let root = workspace_root();
    let praxis_disk = std::fs::read_to_string(root.join("kats/praxis_lean_kats.json")).unwrap();
    let ironwood_disk = std::fs::read_to_string(root.join("kats/ironwood_lean_kats.json")).unwrap();
    let praxis_regen = format!(
        "{}\n",
        serde_json::to_string_pretty(&generate_praxis_lean_kat_bundle().unwrap()).unwrap()
    );
    let ironwood_regen = format!(
        "{}\n",
        serde_json::to_string_pretty(&generate_ironwood_lean_kat_bundle().unwrap()).unwrap()
    );
    assert_eq!(praxis_regen, praxis_disk);
    assert_eq!(ironwood_regen, ironwood_disk);

    // 3. Perturbation rejection check across both bundles
    let mut bad_p = praxis.clone();
    bad_p.kummer.w_key = flip_fr_hex(&bad_p.kummer.w_key);
    assert!(verify_praxis_lean_kat_bundle(&bad_p).is_err());

    let mut bad_i = ironwood.clone();
    bad_i.merkle_crh[0].output = Some(flip_fp_hex(bad_i.merkle_crh[0].output.as_ref().unwrap()));
    assert!(verify_ironwood_lean_kat_bundle(&bad_i).is_err());

    // 4. CI workflow + Lean generator script consistency check
    let yaml = load_workflow_yaml();
    let top_keys = validate_github_actions_yaml(&yaml).unwrap();
    assert!(
        BTreeMap::<&str, bool>::from([("name", true), ("on", true), ("jobs", true)])
            .keys()
            .all(|k| top_keys.contains(*k))
    );
    assert!(yaml.contains(&praxis.upstream_commit));
    assert!(yaml.contains(&ironwood.upstream_commit));
    assert!(root.join("scripts/lean-kats/gen_praxis_kats.lean").exists());
    assert!(
        root.join("scripts/lean-kats/gen_ironwood_kats.lean")
            .exists()
    );
}
