use std::collections::BTreeSet;
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use ark_bn254::{Bn254, Fq, Fq2, Fr, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{One, PrimeField, Zero};
use ark_groth16::Groth16;
use ark_r1cs_std::{alloc::AllocVar, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystem, SynthesisError};
use ark_serialize::CanonicalSerialize;
use ark_snark::SNARK;
use ff::{Field as FfField, PrimeField as FfPrimeField};
use group::Group;
use pasta_curves::{arithmetic::CurveExt, pallas};
use rand::{RngCore, SeedableRng, rngs::StdRng};

use praxis_core::published::{G2Idx, Sector, count_g1, g2_order};
use praxis_core::wire::{
    BN254_G1_COMPRESSED_BYTES, BN254_G2_COMPRESSED_BYTES, WIRE_HEADER_BYTES, WIRE_MAGIC,
    WIRE_VERSION,
};
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Coins, Msg, Params, PraxisError, Relation, RowPoints, Seed,
    SparsePublicParams, SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254,
    encrypt_streaming_bn254_with_coins, params_fingerprint, wire_byte_len,
};

use praxis_ironwood::arch_a_we::{
    ArchAPairingManifest, ArchAPairingWitness, build_arch_a_pairing_relation,
    decrypt_arch_a_pairing_we, encrypt_arch_a_pairing_we, sample_arch_a_pairing_statement,
};
use praxis_ironwood::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, read_envelope_prefix};
use praxis_ironwood::groth16_2chain::Fr2;
use praxis_ironwood::groth16_bridge::{
    IronwoodGroth16Package, prove_full_ironwood_action_groth16, prove_ironwood_action_groth16,
};
use praxis_ironwood::groth16_fused::{SymFq, compile_fused_groth16_pairing_verifier};
use praxis_ironwood::groth16_pairing::{
    Groth16PairingWitness, bn254_ate_naf, compile_full_groth16_pairing_verifier,
};
use praxis_ironwood::ironwood_crypto::{
    FullIronwoodActionWitness, base_to_scalar_mod_q, derive_nullifier, extract_p, merkle_q, note_q,
    poseidon_hash_2, spend_auth_g,
};
use praxis_ironwood::ironwood_in_groth16::{
    alloc_pallas_scalar_bits, ironwood_commit_ivk_var, ironwood_derive_nullifier_fast_var,
    ironwood_merkle_crh_var,
};
use praxis_ironwood::mq_commit::fr_to_hex;
use praxis_ironwood::pallas_in_groth16::{
    IronwoodPallasInGroth16Circuit, PallasFpArk, PallasFpVar, PallasPointVar,
    enforce_pallas_eq_bn254_halves, ironwood_derive_nullifier_var, ironwood_poseidon_hash_2_var,
    normalize_pallas_var, pallas_ark_from_raw, pallas_ark_to_bn254_halves, pallas_ark_to_pasta,
    pasta_to_pallas_ark, prove_ironwood_pallas_in_groth16,
};
use praxis_ironwood::secure_apps::{
    FinalizedBlockSnapshot, SecurityProfile, SerializedGroth16Proof, claim_secure_swap,
    create_buyer_payment_proof, create_marketplace_listing, create_secure_swap_offer,
    decrypt_marketplace_listing, encrypt_secure_swap, inspect_marketplace_listing,
    verify_payment_and_issue_unlock,
};
use praxis_ironwood::sinsemilla::{
    affine_coords, commit_ivk, commit_ivk_chunks, compute_merkle_root, fp_lsb, incomplete_add,
    merkle_chunks, merkle_crh, note_commit, note_commit_chunks, sinsemilla_hash,
    sinsemilla_hash_to_point, sinsemilla_s, sinsemilla_s_affine, sinsemilla_step,
};
use praxis_ironwood::trustless_circuit::{
    TrustlessIronwoodPayCircuit, TrustlessIronwoodSwapCircuit, finalized_block_header_digest,
    merchant_pallas_addr_digest, poseidon_bn254_merkle_root_32, prove_trustless_ironwood_pay,
    prove_trustless_ironwood_swap, trustless_note_leaf, trustless_pay_verifying_key,
};
use praxis_ironwood::types::{IronwoodActionPublic, MERKLE_DEPTH, ZcashRpcOrchardBundle};
use praxis_ironwood::usecases::{
    PayToDecryptReceipt, claim_atomic_swap, compute_pay_auth_digest, compute_swap_lock_digest,
    decrypt_pay_to_decrypt, derive_swap_secret, encrypt_atomic_swap, encrypt_pay_to_decrypt,
    pallas_point_to_hex, pallas_scalar_from_hex, pallas_scalar_to_hex, sample_merchant_payment,
};
use praxis_ironwood::vwe_swap::{
    ZVWE_MAGIC, ZVWE_VERSION, binomial_f64, create_vwe_adaptor_bundle, decrypt_vwe_adaptor_secret,
    derive_fiat_shamir_open_set, read_vwe_bundle, sample_vwe_arch_a_statement,
    verify_vwe_bundle_before_paying, write_vwe_bundle,
};

// ---------------------------------------------------------------------------
// Test-local opaque-box helpers (zero private crate imports)
// ---------------------------------------------------------------------------

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode_vec(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "hex string must have even len");
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in 0..s.len() / 2 {
        out.push(u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("valid hex"));
    }
    out
}

fn hex_decode_32(s: &str) -> [u8; 32] {
    let v = hex_decode_vec(s);
    assert_eq!(v.len(), 32, "expected 32 bytes");
    let mut out = [0u8; 32];
    out.copy_from_slice(&v);
    out
}

fn build_arch_a_pp(manifest: &ArchAPairingManifest) -> SparsePublicParams {
    let params = manifest.praxis_params.clone();
    let (rel, _) = build_arch_a_pairing_relation(manifest, None).expect("build arch A relation");
    let pts = RowPoints::construct_bn254(&params).expect("row points");
    let qap = SparseQap::new(&params, pts).expect("sparse qap");
    SparsePublicParams::setup(params, rel, qap).expect("pp setup")
}

fn sample_action_and_vwe_statement(
    seed: u64,
    desc: &str,
) -> (
    IronwoodActionPublic,
    ArchAPairingManifest,
    ArchAPairingWitness,
) {
    let iw = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).expect("derive action public");
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(&action_pub, desc);
    (action_pub, manifest, pairing_wit)
}

fn g2_byte_offset(params: &Params, target: G2Idx) -> usize {
    let order = g2_order(params);
    let idx = order
        .iter()
        .position(|&item| item == target)
        .expect("G2Idx must exist in g2_order");
    WIRE_HEADER_BYTES
        + count_g1(params) * BN254_G1_COMPRESSED_BYTES
        + idx * BN254_G2_COMPRESSED_BYTES
}

fn wrong_subgroup_g2_point() -> G2Affine {
    for k in 1u64..10_000 {
        let x = Fq2::new(Fq::from(k), Fq::from(k + 7));
        if let Some(p) = G2Affine::get_point_from_x_unchecked(x, false) {
            let q = p.mul_bigint(Fr::MODULUS).into_affine();
            if !q.is_zero() && q.is_on_curve() && !q.is_in_correct_subgroup_assuming_on_curve() {
                return q;
            }
        }
    }
    panic!("failed to find wrong-subgroup G2 point");
}

fn overwrite_g2_slot(wire: &mut [u8], params: &Params, target: G2Idx, pt: &G2Affine) {
    let off = g2_byte_offset(params, target);
    let mut bytes = [0u8; 64];
    pt.serialize_compressed(&mut bytes[..]).unwrap();
    wire[off..off + 64].copy_from_slice(&bytes);
}

fn pallas_point_to_ark(pt: &pallas::Point) -> (PallasFpArk, PallasFpArk) {
    let (x, y) = affine_coords(pt).expect("non-identity Pallas point");
    (pasta_to_pallas_ark(x), pasta_to_pallas_ark(y))
}

fn deterministic_merkle_arrays(seed: u64) -> ([pallas::Base; MERKLE_DEPTH], [bool; MERKLE_DEPTH]) {
    let mut siblings = [pallas::Base::ZERO; MERKLE_DEPTH];
    let mut pos = [false; MERKLE_DEPTH];
    for i in 0..MERKLE_DEPTH {
        siblings[i] = pallas::Base::from(seed.wrapping_add((i as u64 + 1) * 7919));
        pos[i] = ((seed >> (i % 64)) ^ (i as u64)) & 1 == 1;
    }
    (siblings, pos)
}

// ===========================================================================
// TIER 1: FEATURE COVERAGE (25 TESTS: 5 PER FEATURE #15–#19)
// ===========================================================================

// --- Feature #15: Zero-Alloc Streaming VWE Hash & Cut-and-Choose (`vwe_swap`) ---

#[test]
fn t1_15_1_vwe_create_wire_roundtrip_and_prepay_verify() {
    let mut rng = StdRng::seed_from_u64(0x1501_0001);
    let (_, manifest, _) = sample_action_and_vwe_statement(1501, "T1-15.1 VWE roundtrip");
    let adaptor_secret = pallas::Scalar::from(0xCAFE_BABE_1234_5678u64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, 6, 3, &mut rng).expect("create VWE");
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle).expect("write ZVWE");

    assert_eq!(&wire[0..4], ZVWE_MAGIC);
    assert_eq!(
        u32::from_le_bytes(wire[4..8].try_into().unwrap()),
        ZVWE_VERSION
    );

    let parsed = read_vwe_bundle(&mut Cursor::new(&wire)).expect("read ZVWE");
    let report = verify_vwe_bundle_before_paying(&parsed, Some(&expected_y))
        .expect("prepay verify must succeed");

    assert_eq!(report.k_total, 6);
    assert_eq!(report.k_open, 3);
    assert_eq!(report.k_closed, 3);
    assert!((report.soundness_bits - binomial_f64(6, 3).log2()).abs() < 1e-12);
    assert!(report.soundness_bits > 4.3);
    assert!(report.cheating_prob_upper_bound <= 0.05 + 1e-12);
    assert_eq!(
        report.total_closed_bytes,
        3 * wire_byte_len(&manifest.praxis_params)
    );
}

#[test]
fn t1_15_2_vwe_postpay_claim_recovers_exact_adaptor_secret() {
    let mut rng = StdRng::seed_from_u64(0x1501_0002);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(1502, "T1-15.2 VWE claim");
    let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_9988_7766u64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).expect("create VWE");
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle).expect("write ZVWE");
    let parsed = read_vwe_bundle(&mut Cursor::new(&wire)).expect("read ZVWE");

    let (recovered_s, used_round) =
        decrypt_vwe_adaptor_secret(&parsed, &pairing_wit).expect("decrypt adaptor secret");
    assert_eq!(recovered_s, adaptor_secret);
    assert_eq!(spend_auth_g() * recovered_s, expected_y);
    assert_eq!(used_round, parsed.header.closed[0].index);
}

#[test]
fn t1_15_3_vwe_verify_without_expected_y_and_fiat_shamir_determinism() {
    let mut rng = StdRng::seed_from_u64(0x1501_0003);
    let (_, manifest, _) = sample_action_and_vwe_statement(1503, "T1-15.3 FS determinism");
    let adaptor_secret = pallas::Scalar::from(0x0102_0304_0506_0708u64);
    let y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).expect("create VWE");
    let report =
        verify_vwe_bundle_before_paying(&bundle, None).expect("verify with None expected_y");
    assert_eq!(report.k_total, 4);
    assert_eq!(report.k_open, 2);

    let fs_open = derive_fiat_shamir_open_set(
        &bundle.header.manifest,
        &y,
        bundle.header.k_total,
        bundle.header.k_open,
        &bundle.header.commitments,
    )
    .expect("derive FS open set");
    let opened_set: BTreeSet<usize> = bundle.header.opened.iter().map(|o| o.index).collect();
    let closed_set: BTreeSet<usize> = bundle.header.closed.iter().map(|c| c.index).collect();

    assert_eq!(fs_open, opened_set);
    assert!(opened_set.is_disjoint(&closed_set));
    assert_eq!(opened_set.len() + closed_set.len(), bundle.header.k_total);
}

#[test]
fn t1_15_4_vwe_minimal_2_round_1_open_lifecycle() {
    let mut rng = StdRng::seed_from_u64(0x1501_0004);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(1504, "T1-15.4 k=2 k_open=1");
    let adaptor_secret = pallas::Scalar::from(42_424_242u64);

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, 2, 1, &mut rng).expect("create k=2");
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle).expect("write");
    let parsed = read_vwe_bundle(&mut Cursor::new(&wire)).expect("read");

    let report = verify_vwe_bundle_before_paying(&parsed, None).expect("verify k=2");
    assert_eq!(report.k_total, 2);
    assert_eq!(report.k_open, 1);
    assert_eq!(report.k_closed, 1);
    assert!((report.cheating_prob_upper_bound - 0.5).abs() < 1e-12);
    assert!((report.soundness_bits - 1.0).abs() < 1e-12);

    let (recovered_s, used_round) =
        decrypt_vwe_adaptor_secret(&parsed, &pairing_wit).expect("decrypt k=2");
    assert_eq!(recovered_s, adaptor_secret);
    assert_eq!(used_round, parsed.header.closed[0].index);
}

#[test]
fn t1_15_5_vwe_asymmetric_k_open_split() {
    let mut rng = StdRng::seed_from_u64(0x1501_0005);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(1505, "T1-15.5 k=4 k_open=3");
    let adaptor_secret = pallas::Scalar::from(99_887_766_554_433u64);

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 3, &mut rng).expect("create 4/3");
    let report = verify_vwe_bundle_before_paying(&bundle, None).expect("verify 4/3");
    assert_eq!(report.k_total, 4);
    assert_eq!(report.k_open, 3);
    assert_eq!(report.k_closed, 1);
    assert!((report.soundness_bits - 2.0).abs() < 1e-12);

    let (recovered_s, used_round) =
        decrypt_vwe_adaptor_secret(&bundle, &pairing_wit).expect("decrypt 4/3");
    assert_eq!(recovered_s, adaptor_secret);
    assert_eq!(used_round, bundle.header.closed[0].index);
}

// --- Feature #16: Native Sinsemilla Cache & Jacobian `incomplete_add` ---

#[test]
fn t1_16_1_sinsemilla_all_1024_generators_cached_and_consistent() {
    for m in 0..1024u16 {
        let s1 = sinsemilla_s(m);
        let s2 = sinsemilla_s(m);
        let s_aff = sinsemilla_s_affine(m);
        assert!(!bool::from(s1.is_identity()));
        assert_eq!(s1, s2);
        assert_eq!(pallas::Point::from(*s_aff), s1);
    }
    let (x0, _) = affine_coords(&sinsemilla_s(0)).unwrap();
    let (x1, _) = affine_coords(&sinsemilla_s(1)).unwrap();
    assert_ne!(x0, x1);
}

#[test]
fn t1_16_2_sinsemilla_step_and_hash_to_point_match_manual_incomplete_add() {
    let q = note_q();
    let chunks = [0u16, 42, 421, 1023];

    let mut acc = q;
    for &m in &chunks {
        let sm = sinsemilla_s(m);
        let t = incomplete_add(&acc, &sm).expect("acc + S(m) defined");
        let next = incomplete_add(&t, &acc).expect("t + acc defined");
        assert_eq!(sinsemilla_step(&acc, m), Some(next));
        acc = next;
    }

    let h_pt = sinsemilla_hash_to_point(&q, &chunks).expect("hash_to_point");
    assert_eq!(h_pt, acc);
    assert_eq!(sinsemilla_hash(&q, &chunks), Some(extract_p(&acc)));
}

#[test]
fn t1_16_3_sinsemilla_commit_ivk_51_chunks_and_note_commit_109_chunks() {
    let wit = FullIronwoodActionWitness::sample(1603, 200_000_000, 125_000_000, false);
    let action_pub = wit.derive_public(true, true).expect("derive_public");
    let ak_x = extract_p(&wit.ak);

    let ivk_chunks = commit_ivk_chunks(ak_x, wit.nk);
    assert_eq!(ivk_chunks.len(), 51);
    let ivk = commit_ivk(ak_x, wit.nk, wit.rivk).expect("commit_ivk");
    assert_ne!(ivk, pallas::Base::ZERO);
    assert_eq!(wit.gd_old * base_to_scalar_mod_q(ivk), wit.pkd_old);

    let nc_chunks = note_commit_chunks(
        &wit.gd_new,
        &wit.pkd_new,
        wit.v_new,
        action_pub.nf_old,
        wit.psi_new,
    )
    .expect("note_commit_chunks");
    assert_eq!(nc_chunks.len(), 109);

    let cm_new = note_commit(
        &wit.gd_new,
        &wit.pkd_new,
        wit.v_new,
        action_pub.nf_old,
        wit.psi_new,
        wit.rcm_new,
    )
    .expect("note_commit");
    assert!(!bool::from(cm_new.is_identity()));
    assert_eq!(extract_p(&cm_new), action_pub.cm_x);
}

#[test]
fn t1_16_4_sinsemilla_merkle_crh_52_chunks_and_depth32_root() {
    let wit = FullIronwoodActionWitness::sample(1604, 150_000_000, 75_000_000, true);
    let action_pub = wit.derive_public(true, true).expect("derive_public");

    let a = pallas::Base::from(111u64);
    let b = pallas::Base::from(222u64);
    let chunks = merkle_chunks(7, a, b);
    assert_eq!(chunks.len(), 52);
    assert_ne!(merkle_crh(0, a, b), merkle_crh(0, b, a));

    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .expect("cm_old");
    let root = compute_merkle_root(
        extract_p(&cm_old),
        &wit.merkle_siblings,
        &wit.merkle_position_bits,
    )
    .expect("merkle root");
    assert_eq!(root, action_pub.rt);
}

#[test]
fn t1_16_5_sinsemilla_full_action_spec_parity_across_multiple_seeds() {
    for (seed, same_addr) in [(16051, true), (16052, false), (16053, true)] {
        let wit = FullIronwoodActionWitness::sample(seed, 300_000_000, 290_000_000, same_addr);
        let pub_io = wit
            .derive_public(true, true)
            .expect("derive_public succeeds");
        assert!(wit.satisfies_full_action_spec(&pub_io, same_addr));
        if !same_addr {
            assert!(!wit.satisfies_full_action_spec(&pub_io, true));
        }
    }
}

// --- Feature #17: `groth16_fused` `Fq90Var` Copy Refactor ---

#[test]
fn t1_17_1_fused_groth16_verifier_satisfies_and_metrics_bounded() {
    let mut rng = StdRng::seed_from_u64(0x1701_0001);
    let iw = FullIronwoodActionWitness::sample(1701, 200_000_000, 100_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        200_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .expect("prove action groth16");
    assert!(pkg.verify().unwrap());

    let (rel, wit, metrics) =
        compile_fused_groth16_pairing_verifier(&pkg).expect("compile fused verifier");
    assert!(rel.is_witness(&wit));
    assert!(metrics.num_vars < 3_500_000);
    assert!(metrics.num_gates < 18_000);
    assert!(metrics.max_products_per_gate <= 2047);
    assert_eq!(metrics.miller_loop_steps, bn254_ate_naf().len() - 1);
    assert_eq!(metrics.miller_loop_steps, 65);
    assert!(metrics.k_residue < 3);
}

#[test]
fn t1_17_2_fused_groth16_verifier_deterministic_gate_var_counts() {
    let mut rng1 = StdRng::seed_from_u64(0x1701_0002);
    let mut rng2 = StdRng::seed_from_u64(0x1701_0003);
    let iw = FullIronwoodActionWitness::sample(1702, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    let (_pk1, pkg1) = prove_ironwood_action_groth16(
        action_pub.clone(),
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng1,
    )
    .unwrap();
    let (_pk2, pkg2) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng2,
    )
    .unwrap();

    let (r1, w1, m1) = compile_fused_groth16_pairing_verifier(&pkg1).unwrap();
    let (r2, w2, m2) = compile_fused_groth16_pairing_verifier(&pkg2).unwrap();
    assert!(r1.is_witness(&w1));
    assert!(r2.is_witness(&w2));
    assert_eq!(m1.num_vars, m2.num_vars);
    assert_eq!(m1.num_gates, m2.num_gates);
    assert_eq!(m1.max_products_per_gate, m2.max_products_per_gate);
    assert_eq!(m1.miller_loop_steps, m2.miller_loop_steps);
}

#[test]
fn t1_17_3_fused_groth16_verifier_accepts_full_action_statement_pkg() {
    let mut rng = StdRng::seed_from_u64(0x1701_0004);
    let iw = FullIronwoodActionWitness::sample(1703, 250_000_000, 100_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &iw, true, &mut rng)
        .expect("prove full action statement");
    assert_eq!(pkg.public_inputs.len(), 5);
    assert!(pkg.verify().unwrap());

    let (rel, wit, metrics) =
        compile_fused_groth16_pairing_verifier(&pkg).expect("compile fused verifier");
    assert!(rel.is_witness(&wit));
    assert!(metrics.num_gates < 18_000);
    assert!(metrics.max_products_per_gate <= 2047);
}

#[test]
fn t1_17_4_fused_groth16_verifier_variable_count_consistency_with_relation() {
    let mut rng = StdRng::seed_from_u64(0x1701_0005);
    let iw = FullIronwoodActionWitness::sample(1704, 100_000_000, 40_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();

    let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();
    assert_eq!(rel.n_vars, metrics.num_vars);
    assert_eq!(rel.gates.len(), metrics.num_gates);
    assert_eq!(wit.len(), metrics.num_vars + 1);
    assert_eq!(wit[0], Fr::one());
    let zero = Fr::zero();
    let one = Fr::one();
    assert!(wit[1..].iter().all(|v| *v == zero || *v == one));
}

#[test]
fn t1_17_5_fused_groth16_vs_unfused_compression_check() {
    let mut rng = StdRng::seed_from_u64(0x1701_0006);
    let iw = FullIronwoodActionWitness::sample(1705, 100_000_000, 80_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();

    let (rel_fused, wit_fused, m_fused) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();
    let (rel_unfused, wit_unfused, m_unfused) =
        compile_full_groth16_pairing_verifier(&pkg).unwrap();

    assert!(rel_fused.is_witness(&wit_fused));
    assert!(rel_unfused.is_witness(&wit_unfused));
    assert!(m_unfused.num_vars > m_fused.num_vars * 10);
    assert!(m_unfused.num_gates > m_fused.num_gates * 2);
}

// --- Feature #18: Groth16 PK/VK Caching & Single Synthesis ---

#[test]
fn t1_18_1_pallas_groth16_sequential_same_chunk_reuses_vk_and_preserves_constraints() {
    let mut rng = StdRng::seed_from_u64(0x1801_0001);
    let iw1 = FullIronwoodActionWitness::sample(18011, 100_000_000, 50_000_000, true);
    let pub1 = iw1.derive_public(true, true).unwrap();
    let iw2 = FullIronwoodActionWitness::sample(18012, 200_000_000, 75_000_000, true);
    let pub2 = iw2.derive_public(true, true).unwrap();

    let acc1 = note_q();
    let acc2 = note_q() + sinsemilla_s(5);

    let (_pk1, pkg1, m1) = prove_ironwood_pallas_in_groth16(
        pub1,
        iw1.nk,
        iw1.rho_old,
        iw1.psi_old,
        acc1,
        421,
        &mut rng,
    )
    .expect("first pallas groth16 prove");
    let (_pk2, pkg2, m2) = prove_ironwood_pallas_in_groth16(
        pub2,
        iw2.nk,
        iw2.rho_old,
        iw2.psi_old,
        acc2,
        421,
        &mut rng,
    )
    .expect("second pallas groth16 prove");

    assert!(pkg1.verify().unwrap());
    assert!(pkg2.verify().unwrap());
    assert_eq!(m1.num_r1cs_constraints, m2.num_r1cs_constraints);
    assert_eq!(pkg1.vk, pkg2.vk);
    assert_ne!(pkg1.public_inputs, pkg2.public_inputs);
}

#[test]
fn t1_18_2_pallas_groth16_different_chunks_do_not_collide_in_cache() {
    let mut rng = StdRng::seed_from_u64(0x1801_0002);
    let iw = FullIronwoodActionWitness::sample(1802, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let acc = note_q();

    let (_pk0, pkg0, m0) = prove_ironwood_pallas_in_groth16(
        action_pub.clone(),
        iw.nk,
        iw.rho_old,
        iw.psi_old,
        acc,
        0,
        &mut rng,
    )
    .unwrap();
    let (_pk421, pkg421, m421) = prove_ironwood_pallas_in_groth16(
        action_pub.clone(),
        iw.nk,
        iw.rho_old,
        iw.psi_old,
        acc,
        421,
        &mut rng,
    )
    .unwrap();
    let (_pk1023, pkg1023, m1023) = prove_ironwood_pallas_in_groth16(
        action_pub, iw.nk, iw.rho_old, iw.psi_old, acc, 1023, &mut rng,
    )
    .unwrap();

    assert!(pkg0.verify().unwrap());
    assert!(pkg421.verify().unwrap());
    assert!(pkg1023.verify().unwrap());

    assert_eq!(
        m0.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc, 0).unwrap())
    );
    assert_eq!(
        m421.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc, 421).unwrap())
    );
    assert_eq!(
        m1023.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc, 1023).unwrap())
    );
    assert_ne!(pkg0.vk, pkg421.vk);
    assert_ne!(pkg421.vk, pkg1023.vk);

    let mismatched = IronwoodGroth16Package {
        vk: pkg421.vk.clone(),
        ..pkg0
    };
    assert!(!mismatched.verify().unwrap());
}

#[test]
fn t1_18_3_trustless_pay_sequential_prove_different_witnesses() {
    let mut rng = StdRng::seed_from_u64(0x1801_0003);
    let g = pallas::Point::generator();
    let gd1 = g * pallas::Scalar::from(11u64);
    let pkd1 = gd1 * pallas::Scalar::from(22u64);
    let gd2 = g * pallas::Scalar::from(33u64);
    let pkd2 = gd2 * pallas::Scalar::from(44u64);

    let (pub1, wit1) = sample_merchant_payment(18031, 100_000_000, 50_000_000, gd1, pkd1).unwrap();
    let (pub2, wit2) = sample_merchant_payment(18032, 150_000_000, 99_000_000, gd2, pkd2).unwrap();

    let (_pk1, pkg1, hdr1) = prove_trustless_ironwood_pay(
        pub1,
        &wit1,
        &gd1,
        &pkd1,
        50_000_000,
        Fr::from(1001u64),
        3_000_001,
        Fr::from(2001u64),
        Fr::from(3001u64),
        &mut rng,
    )
    .expect("first trustless pay prove");

    let (_pk2, pkg2, hdr2) = prove_trustless_ironwood_pay(
        pub2,
        &wit2,
        &gd2,
        &pkd2,
        50_000_000,
        Fr::from(1002u64),
        3_000_099,
        Fr::from(2002u64),
        Fr::from(3002u64),
        &mut rng,
    )
    .expect("second trustless pay prove");

    assert!(pkg1.verify().unwrap());
    assert!(pkg2.verify().unwrap());
    assert_eq!(pkg1.vk, pkg2.vk);
    assert_ne!(hdr1, hdr2);
}

#[test]
fn t1_18_4_trustless_swap_sequential_prove_different_witnesses() {
    let mut rng = StdRng::seed_from_u64(0x1801_0004);
    let wit1 = FullIronwoodActionWitness::sample(18041, 120_000_000, 90_000_000, true);
    let pub1 = wit1.derive_public(true, true).unwrap();
    let wit2 = FullIronwoodActionWitness::sample(18042, 220_000_000, 180_000_000, true);
    let pub2 = wit2.derive_public(true, true).unwrap();

    let (_pk1, pkg1, hdr1) = prove_trustless_ironwood_swap(
        pub1,
        &wit1,
        Fr::from(5001u64),
        2_950_000,
        2_950_000,
        Fr::from(6001u64),
        Fr::from(7001u64),
        &mut rng,
    )
    .expect("first trustless swap prove");

    let (_pk2, pkg2, hdr2) = prove_trustless_ironwood_swap(
        pub2,
        &wit2,
        Fr::from(5002u64),
        2_950_050,
        2_950_000,
        Fr::from(6002u64),
        Fr::from(7002u64),
        &mut rng,
    )
    .expect("second trustless swap prove");

    assert!(pkg1.verify().unwrap());
    assert!(pkg2.verify().unwrap());
    assert_eq!(pkg1.vk, pkg2.vk);
    assert_ne!(hdr1, hdr2);
}

#[test]
fn t1_18_5_pallas_groth16_proves_and_verifies_cross_witness_public_inputs_rejected() {
    let mut rng = StdRng::seed_from_u64(0x1801_0005);
    let iw1 = FullIronwoodActionWitness::sample(18051, 100_000_000, 50_000_000, true);
    let pub1 = iw1.derive_public(true, true).unwrap();
    let iw2 = FullIronwoodActionWitness::sample(18052, 110_000_000, 60_000_000, true);
    let pub2 = iw2.derive_public(true, true).unwrap();

    let (_pk1, pkg1, _) = prove_ironwood_pallas_in_groth16(
        pub1,
        iw1.nk,
        iw1.rho_old,
        iw1.psi_old,
        note_q(),
        421,
        &mut rng,
    )
    .unwrap();
    let (_pk2, pkg2, _) = prove_ironwood_pallas_in_groth16(
        pub2,
        iw2.nk,
        iw2.rho_old,
        iw2.psi_old,
        note_q() + sinsemilla_s(9),
        421,
        &mut rng,
    )
    .unwrap();

    let swapped = IronwoodGroth16Package {
        public_inputs: pkg1.public_inputs,
        ..pkg2
    };
    assert!(!swapped.verify().unwrap());
}

// --- Feature #19: Non-Native Pallas Poseidon Sparse-MDS + Fused Row Reduction ---

#[test]
fn t1_19_1_poseidon_pallas_r1cs_bit_for_bit_parity_vectors() {
    let vectors = [
        (
            pallas::Base::from(111_222u64),
            pallas::Base::from(333_444u64),
        ),
        (pallas::Base::ZERO, pallas::Base::ZERO),
        (pallas::Base::ONE, pallas::Base::from(2u64)),
        (-pallas::Base::ONE, -pallas::Base::from(2u64)),
    ];

    for (a, b) in vectors {
        let expected = poseidon_hash_2(a, b);
        let cs = ConstraintSystem::<Fr>::new_ref();
        let a_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(a))).unwrap();
        let b_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(b))).unwrap();
        let out_var = ironwood_poseidon_hash_2_var(&a_var, &b_var).unwrap();

        let (lo, hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected));
        let lo_in = FpVar::new_input(cs.clone(), || Ok(lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out_var, &lo_in, &hi_in).unwrap();

        assert!(cs.is_satisfied().unwrap(), "Poseidon R1CS parity failed");
    }
}

#[test]
fn t1_19_2_pallas_in_groth16_constraint_count_strictly_below_baseline() {
    let iw = FullIronwoodActionWitness::sample(1902, 100_000_000, 50_000_000, true);
    let acc = note_q();
    let native_prf = poseidon_hash_2(iw.nk, iw.rho_old) + iw.psi_old;
    let next_pt = sinsemilla_step(&acc, 421).unwrap();
    let (next_x, _) = affine_coords(&next_pt).unwrap();
    let (acc_x, acc_y) = affine_coords(&acc).unwrap();

    let (prf_lo, prf_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(native_prf));
    let (nx_lo, nx_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(next_x));

    let circuit = IronwoodPallasInGroth16Circuit {
        chunk: 421,
        prf_plus_psi_lo: Some(prf_lo),
        prf_plus_psi_hi: Some(prf_hi),
        next_acc_x_lo: Some(nx_lo),
        next_acc_x_hi: Some(nx_hi),
        nk: Some(pasta_to_pallas_ark(iw.nk)),
        rho: Some(pasta_to_pallas_ark(iw.rho_old)),
        psi: Some(pasta_to_pallas_ark(iw.psi_old)),
        acc: Some((pasta_to_pallas_ark(acc_x), pasta_to_pallas_ark(acc_y))),
    };

    let cs = ConstraintSystem::<Fr>::new_ref();
    circuit.generate_constraints(cs.clone()).unwrap();
    assert!(cs.is_satisfied().unwrap());
    let num_constraints = cs.num_constraints();
    assert!(
        num_constraints < 551_329,
        "expected < 551,329 constraints, got {num_constraints}"
    );
    assert!(
        num_constraints > 100_000,
        "expected non-trivial constraint count > 100,000, got {num_constraints}"
    );
}

#[test]
fn t1_19_3_derive_nullifier_in_bn254_r1cs_matches_pasta_bit_for_bit() {
    let iw = FullIronwoodActionWitness::sample(1903, 180_000_000, 90_000_000, true);
    let cm = note_commit(
        &iw.gd_old,
        &iw.pkd_old,
        iw.v_old,
        iw.rho_old,
        iw.psi_old,
        iw.rcm_old,
    )
    .unwrap();
    let expected_nf = derive_nullifier(iw.nk, iw.rho_old, iw.psi_old, cm);

    let cs = ConstraintSystem::<Fr>::new_ref();
    let nk_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(iw.nk))).unwrap();
    let rho_var =
        PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(iw.rho_old))).unwrap();
    let psi_var =
        PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(iw.psi_old))).unwrap();
    let (cmx, cmy) = pallas_point_to_ark(&cm);
    let cm_var = PallasPointVar {
        x: PallasFpVar::new_witness(cs.clone(), || Ok(cmx)).unwrap(),
        y: PallasFpVar::new_witness(cs.clone(), || Ok(cmy)).unwrap(),
    };

    let nf_var = ironwood_derive_nullifier_var(
        cs.clone(),
        &nk_var,
        &rho_var,
        &psi_var,
        &cm_var,
        Some(iw.nk),
        Some(iw.rho_old),
        Some(iw.psi_old),
        Some(cm),
    )
    .unwrap();

    let (nf_lo, nf_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_nf));
    let nf_lo_in = FpVar::new_input(cs.clone(), || Ok(nf_lo)).unwrap();
    let nf_hi_in = FpVar::new_input(cs.clone(), || Ok(nf_hi)).unwrap();
    enforce_pallas_eq_bn254_halves(&nf_var, &nf_lo_in, &nf_hi_in).unwrap();

    assert!(cs.is_satisfied().unwrap());
}

#[test]
fn t1_19_4_trustless_pay_bn254_poseidon_and_note_leaf_native_vs_r1cs() {
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(17u64);
    let pkd = gd * pallas::Scalar::from(29u64);
    let addr_digest = merchant_pallas_addr_digest(&gd, &pkd);
    let min_price = 50_000_000u64;

    for v_new in [min_price, min_price + 25_000_000] {
        let rho_d = Fr::from(101u64);
        let psi_d = Fr::from(202u64);
        let rcm_d = Fr::from(303u64);
        let leaf = trustless_note_leaf(addr_digest, v_new, rho_d, psi_d, rcm_d);
        let siblings = [Fr::from(404u64); MERKLE_DEPTH];
        let mut pos_bits = [false; MERKLE_DEPTH];
        pos_bits[0] = true;
        pos_bits[31] = true;

        let root = poseidon_bn254_merkle_root_32(leaf, &siblings, &pos_bits);
        let prev = Fr::from(505u64);
        let height = 3_100_000u64;
        let qc = Fr::from(606u64);
        let header = finalized_block_header_digest(prev, height, root, qc);

        let circuit = TrustlessIronwoodPayCircuit {
            merchant_addr_digest: Some(addr_digest),
            min_price_zatoshis: Some(min_price),
            finalized_block_digest: Some(header),
            listing_domain: Some(Fr::from(707u64)),
            v_new: Some(v_new),
            rho_digest: Some(rho_d),
            psi_digest: Some(psi_d),
            rcm_digest: Some(rcm_d),
            merkle_siblings: Some(siblings),
            merkle_position_bits: Some(pos_bits),
            prev_block_hash: Some(prev),
            block_height: Some(height),
            finality_qc_digest: Some(qc),
        };
        let cs = ConstraintSystem::<Fr>::new_ref();
        circuit.generate_constraints(cs.clone()).unwrap();
        assert!(cs.is_satisfied().unwrap());
    }
}

#[test]
fn t1_19_5_trustless_swap_bn254_poseidon_merkle_and_height_r1cs() {
    let min_height = 2_950_000u64;
    for (height, first_bit) in [(min_height, false), (min_height + 42, true)] {
        let expected_nf = Fr::from(8888u64);
        let siblings = [Fr::from(9999u64); MERKLE_DEPTH];
        let mut pos_bits = [false; MERKLE_DEPTH];
        pos_bits[0] = first_bit;
        pos_bits[15] = !first_bit;

        let nf_root = poseidon_bn254_merkle_root_32(expected_nf, &siblings, &pos_bits);
        let prev = Fr::from(1111u64);
        let qc = Fr::from(2222u64);
        let header = finalized_block_header_digest(prev, height, nf_root, qc);

        let circuit = TrustlessIronwoodSwapCircuit {
            expected_nf_digest: Some(expected_nf),
            min_block_height: Some(min_height),
            finalized_block_digest: Some(header),
            swap_terms_digest: Some(Fr::from(3333u64)),
            nf_merkle_siblings: Some(siblings),
            nf_merkle_position_bits: Some(pos_bits),
            prev_block_hash: Some(prev),
            block_height: Some(height),
            finality_qc_digest: Some(qc),
        };
        let cs = ConstraintSystem::<Fr>::new_ref();
        circuit.generate_constraints(cs.clone()).unwrap();
        assert!(cs.is_satisfied().unwrap());
    }
}

// ===========================================================================
// TIER 2: BOUNDARY, CORNER & ADVERSARIAL CASES (25 TESTS: 5 PER FEATURE)
// ===========================================================================

// --- Feature #15 Boundaries & Cheats ---

#[test]
fn t2_15_1_vwe_rejects_all_seller_cheat_modes() {
    let mut rng = StdRng::seed_from_u64(0x2501_0001);
    let (_, manifest, _) = sample_action_and_vwe_statement(2501, "T2-15.1 7 seller cheats");
    let adaptor_secret = pallas::Scalar::from(0x1122_3344_5566_7788u64);
    let y = spend_auth_g() * adaptor_secret;

    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).unwrap();
    verify_vwe_bundle_before_paying(&bundle, Some(&y)).unwrap();

    // (a) Wrong expected_y
    let wrong_y = spend_auth_g() * pallas::Scalar::from(12345u64);
    assert!(verify_vwe_bundle_before_paying(&bundle, Some(&wrong_y)).is_err());

    // (b) Corrupted closed_ciphertexts[0] byte
    let mut b_ct = bundle.clone();
    b_ct.closed_ciphertexts[0][0] ^= 0xff;
    assert!(verify_vwe_bundle_before_paying(&b_ct, Some(&y)).is_err());

    // (c) Corrupted opened[0].round_seed_hex (caught by streaming PraxisEnc replay)
    let mut b_seed = bundle.clone();
    let mut seed_bytes = hex_decode_32(&b_seed.header.opened[0].round_seed_hex);
    seed_bytes[0] ^= 0x01;
    b_seed.header.opened[0].round_seed_hex = hex_encode(&seed_bytes);
    assert!(verify_vwe_bundle_before_paying(&b_seed, Some(&y)).is_err());

    // (d) Corrupted opened[0].r_scalar_hex (r_i * G != R_i)
    let mut b_r = bundle.clone();
    let r_old = pallas_scalar_from_hex(&b_r.header.opened[0].r_scalar_hex).unwrap();
    b_r.header.opened[0].r_scalar_hex = pallas_scalar_to_hex(&(r_old + pallas::Scalar::ONE));
    assert!(verify_vwe_bundle_before_paying(&b_r, Some(&y)).is_err());

    // (e) Corrupted closed[0].d_scalar_hex (d_j * G != D_j)
    let mut b_d = bundle.clone();
    let d_old = pallas_scalar_from_hex(&b_d.header.closed[0].d_scalar_hex).unwrap();
    b_d.header.closed[0].d_scalar_hex = pallas_scalar_to_hex(&(d_old + pallas::Scalar::ONE));
    assert!(verify_vwe_bundle_before_paying(&b_d, Some(&y)).is_err());

    // (f) R_i + D_i != Y
    let mut b_sum = bundle.clone();
    b_sum.header.commitments[0].d_point_hex =
        pallas_point_to_hex(&(spend_auth_g() * pallas::Scalar::from(777u64)));
    assert!(verify_vwe_bundle_before_paying(&b_sum, Some(&y)).is_err());

    // (g) Identity R_0, identity D_0, and identity Y
    let id_hex = pallas_point_to_hex(&pallas::Point::identity());
    let mut b_id_r = bundle.clone();
    b_id_r.header.commitments[0].r_point_hex = id_hex.clone();
    assert!(verify_vwe_bundle_before_paying(&b_id_r, None).is_err());

    let mut b_id_d = bundle.clone();
    b_id_d.header.commitments[0].d_point_hex = id_hex.clone();
    assert!(verify_vwe_bundle_before_paying(&b_id_d, None).is_err());

    let mut b_id_y = bundle;
    b_id_y.header.adaptor_pub_y_hex = id_hex;
    assert!(verify_vwe_bundle_before_paying(&b_id_y, None).is_err());
}

#[test]
fn t2_15_2_vwe_rejects_fiat_shamir_partition_and_manifest_tampering() {
    let mut rng = StdRng::seed_from_u64(0x2501_0002);
    let (_, manifest, _) = sample_action_and_vwe_statement(2502, "T2-15.2 FS tampering");
    let adaptor_secret = pallas::Scalar::from(0x2233_4455_6677_8899u64);
    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).unwrap();

    // (a) opened[0].index moved to a closed index
    let mut b_a = bundle.clone();
    b_a.header.opened[0].index = b_a.header.closed[0].index;
    assert!(verify_vwe_bundle_before_paying(&b_a, None).is_err());

    // (b) duplicate index in opened
    let mut b_b = bundle.clone();
    b_b.header.opened[1].index = b_b.header.opened[0].index;
    assert!(verify_vwe_bundle_before_paying(&b_b, None).is_err());

    // (c) closed[0].index moved to an opened index or >= k_total
    let mut b_c1 = bundle.clone();
    b_c1.header.closed[0].index = b_c1.header.opened[0].index;
    assert!(verify_vwe_bundle_before_paying(&b_c1, None).is_err());
    let mut b_c2 = bundle.clone();
    b_c2.header.closed[0].index = b_c2.header.k_total;
    assert!(verify_vwe_bundle_before_paying(&b_c2, None).is_err());

    // (d) header.manifest.description tampered (breaks Fiat-Shamir OPEN challenge)
    let mut b_d = bundle.clone();
    b_d.header.manifest.description.push_str("-tampered");
    assert!(verify_vwe_bundle_before_paying(&b_d, None).is_err());

    // (e) header.kind != "ironwood_vwe_adaptor_swap_v1"
    let mut b_e = bundle.clone();
    b_e.header.kind = "wrong_kind".into();
    assert!(verify_vwe_bundle_before_paying(&b_e, None).is_err());

    // (f) mismatched closed_ciphertexts.len()
    let mut b_f = bundle;
    b_f.closed_ciphertexts.pop();
    assert!(verify_vwe_bundle_before_paying(&b_f, None).is_err());
}

#[test]
fn t2_15_3_vwe_rejects_invalid_creation_and_wire_corruption() {
    let mut rng = StdRng::seed_from_u64(0x2501_0003);
    let (_, manifest, _) = sample_action_and_vwe_statement(2503, "T2-15.3 invalid creation/wire");

    // Zero adaptor secret rejected
    assert!(create_vwe_adaptor_bundle(&manifest, pallas::Scalar::ZERO, 2, 1, &mut rng).is_err());

    // Invalid (k_total, k_open) pairs rejected
    let s = pallas::Scalar::from(77u64);
    for (kt, ko) in [(1, 0), (2, 0), (2, 2), (4, 5)] {
        assert!(create_vwe_adaptor_bundle(&manifest, s, kt, ko, &mut rng).is_err());
    }

    // Valid bundle for wire corruption checks
    let bundle = create_vwe_adaptor_bundle(&manifest, s, 2, 1, &mut rng).unwrap();
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle).unwrap();

    // Bad magic
    let mut bad_magic = wire.clone();
    bad_magic[0] ^= 0xff;
    assert!(read_vwe_bundle(&mut Cursor::new(&bad_magic)).is_err());

    // Wrong version = 2
    let mut bad_ver = wire.clone();
    bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(read_vwe_bundle(&mut Cursor::new(&bad_ver)).is_err());

    // Truncated stream
    assert!(read_vwe_bundle(&mut Cursor::new(&wire[..wire.len() - 10])).is_err());

    // meta.ct_len mismatch inside wire stream
    let hlen = u32::from_le_bytes(wire[8..12].try_into().unwrap()) as usize;
    let clen_off = 12 + hlen;
    let mut bad_clen = wire;
    let orig_clen = u64::from_le_bytes(bad_clen[clen_off..clen_off + 8].try_into().unwrap());
    bad_clen[clen_off..clen_off + 8].copy_from_slice(&(orig_clen + 1).to_le_bytes());
    assert!(read_vwe_bundle(&mut Cursor::new(&bad_clen)).is_err());
}

#[test]
fn t2_15_4_vwe_claim_falls_through_corrupted_closed_rounds_and_rejects_bad_witness() {
    let mut rng = StdRng::seed_from_u64(0x2501_0004);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(2504, "T2-15.4 fallback");
    let adaptor_secret = pallas::Scalar::from(0xFACE_B00C_1234u64);
    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).unwrap();

    // Corrupt closed_ciphertexts[0] -> falls through to closed[1]
    let mut fallthrough = bundle.clone();
    fallthrough.closed_ciphertexts[0][0] ^= 0xff;
    let (rec, idx) =
        decrypt_vwe_adaptor_secret(&fallthrough, &pairing_wit).expect("fallthrough succeeds");
    assert_eq!(rec, adaptor_secret);
    assert_eq!(idx, bundle.header.closed[1].index);

    // Corrupt ALL closed_ciphertexts -> Err
    let mut all_bad = bundle.clone();
    for ct in &mut all_bad.closed_ciphertexts {
        ct[0] ^= 0xff;
    }
    assert!(decrypt_vwe_adaptor_secret(&all_bad, &pairing_wit).is_err());

    // Tamper ArchAPairingWitness.ax -> Err
    let mut bad_ax = pairing_wit.clone();
    bad_ax.ax += Fr::one();
    assert!(decrypt_vwe_adaptor_secret(&bundle, &bad_ax).is_err());

    // Tamper ArchAPairingWitness.c.c0 -> Err
    let mut bad_c = pairing_wit;
    bad_c.c = Fr2::new(bad_c.c.c0 + Fr::one(), bad_c.c.c1);
    assert!(decrypt_vwe_adaptor_secret(&bundle, &bad_c).is_err());
}

#[test]
fn t2_15_5_vwe_deterministic_rng_stream_and_zcpx_replay_parity() {
    let mut rng = StdRng::seed_from_u64(0x2501_0005);
    let (_, manifest, _) = sample_action_and_vwe_statement(2505, "T2-15.5 ZCPX replay parity");
    let adaptor_secret = pallas::Scalar::from(0xABCD_EF01_2345_6789u64);
    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 2, 1, &mut rng).unwrap();

    let opened = &bundle.header.opened[0];
    let r_s = pallas_scalar_from_hex(&opened.r_scalar_hex).unwrap();
    let round_seed = hex_decode_32(&opened.round_seed_hex);
    let pp = build_arch_a_pp(&bundle.header.manifest);

    let mut round_rng = StdRng::from_seed(round_seed);
    let mut form_seed: Seed = [0u8; 32];
    round_rng.fill_bytes(&mut form_seed);
    let coins = Coins::sample_valid_sparse(&pp, &mut round_rng);
    let msg: Msg = ff::PrimeField::to_repr(&r_s);

    let mut replayed_ct = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut replayed_ct,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        form_seed,
        &coins,
    )
    .expect("replay encrypt");

    assert_eq!(replayed_ct.len(), wire_byte_len(&pp.params));
    assert_eq!(&replayed_ct[0..4], &WIRE_MAGIC);
    assert_eq!(
        u16::from_le_bytes(replayed_ct[4..6].try_into().unwrap()),
        WIRE_VERSION
    );
    assert_eq!(&replayed_ct[6..38], &params_fingerprint(&pp.params));

    let replayed_hash = hex_encode(blake3::hash(&replayed_ct).as_bytes());
    assert_eq!(
        replayed_hash,
        bundle.header.commitments[opened.index].ct_blake3_hex
    );
}

// --- Feature #16 Boundaries ---

#[test]
fn t2_16_1_sinsemilla_incomplete_add_identity_and_colliding_x_edges() {
    let id = pallas::Point::identity();
    let p = sinsemilla_s(0);
    let q = sinsemilla_s(1);

    assert_eq!(incomplete_add(&id, &id), None);
    assert_eq!(incomplete_add(&id, &p), None);
    assert_eq!(incomplete_add(&p, &id), None);
    assert_eq!(incomplete_add(&p, &p), None);
    assert_eq!(incomplete_add(&p, &(-p)), None);
    assert_eq!(incomplete_add(&(-p), &p), None);

    // Non-trivial projective Z != 1 points
    let p3 = p * pallas::Scalar::from(3u64);
    let q5 = q * pallas::Scalar::from(5u64);
    let (_, _, z3) = p3.jacobian_coordinates();
    assert_ne!(z3, pallas::Base::ZERO);
    assert_ne!(z3, pallas::Base::ONE);

    assert_eq!(incomplete_add(&p3, &p3), None);
    assert_eq!(incomplete_add(&p3, &(-p3)), None);
    assert_eq!(incomplete_add(&p3, &id), None);
    assert_eq!(incomplete_add(&id, &p3), None);
    assert_eq!(incomplete_add(&p3, &q5), Some(p3 + q5));

    // Projective colliding-x with Z_a != Z_b
    let p_a = sinsemilla_hash_to_point(&merkle_q(), &[1, 2, 3]).unwrap();
    let q_b = sinsemilla_hash_to_point(&merkle_q(), &[4, 5, 6]).unwrap();
    let p_proj = (p_a + q_b) - q_b;
    let neg_p = -p_a;
    let (_, _, za) = p_proj.jacobian_coordinates();
    let (_, _, zb) = neg_p.jacobian_coordinates();
    assert_ne!(za, zb);
    assert_eq!(incomplete_add(&p_proj, &neg_p), None);
    assert_eq!(incomplete_add(&p_proj, &p_a), None);
}

#[test]
fn t2_16_2_sinsemilla_note_commit_rejects_identity_and_zero_value_edge() {
    let id = pallas::Point::identity();
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(7u64);
    let pkd = g * pallas::Scalar::from(11u64);
    let rho = pallas::Base::from(13u64);
    let psi = pallas::Base::from(17u64);
    let rcm = pallas::Scalar::from(19u64);

    assert_eq!(note_commit(&id, &pkd, 100, rho, psi, rcm), None);
    assert_eq!(note_commit(&gd, &id, 100, rho, psi, rcm), None);
    assert_eq!(note_commit_chunks(&id, &pkd, 100, rho, psi), None);
    assert_eq!(note_commit_chunks(&gd, &id, 100, rho, psi), None);

    let cm_zero = note_commit(&gd, &pkd, 0, rho, psi, rcm).expect("value=0 valid");
    let cm_max = note_commit(&gd, &pkd, u64::MAX, rho, psi, rcm).expect("value=u64::MAX valid");
    assert_ne!(cm_zero, cm_max);
}

#[test]
fn t2_16_3_sinsemilla_merkle_level_boundary_and_empty_chunks() {
    let left = pallas::Base::from(123u64);
    let right = pallas::Base::from(456u64);
    let h_max = merkle_crh(1023, left, right).expect("level=1023 fits 10 bits");
    assert_ne!(h_max, pallas::Base::ZERO);

    assert_eq!(
        sinsemilla_hash(&merkle_q(), &[]),
        Some(extract_p(&merkle_q()))
    );
    assert_eq!(sinsemilla_step(&pallas::Point::identity(), 0), None);

    assert!(catch_unwind(|| sinsemilla_s(1024)).is_err());
    assert!(catch_unwind(|| merkle_chunks(1024, left, right)).is_err());
}

#[test]
fn t2_16_4_sinsemilla_fp_lsb_and_extract_p_boundary_values() {
    assert_eq!(affine_coords(&pallas::Point::identity()), None);
    assert_eq!(extract_p(&pallas::Point::identity()), pallas::Base::ZERO);
    assert!(!fp_lsb(pallas::Base::ZERO));
    assert!(fp_lsb(pallas::Base::ONE));
    // Pallas prime p is odd, so p - 1 is even (lsb = false)
    assert!(!fp_lsb(-pallas::Base::ONE));
}

#[test]
fn t2_16_5_sinsemilla_merkle_root_single_bit_and_sibling_sensitivity() {
    let cm_x = pallas::Base::from(4242u64);
    let (siblings, pos) = deterministic_merkle_arrays(0x2605);
    let root = compute_merkle_root(cm_x, &siblings, &pos).expect("base root");

    for idx in [0usize, MERKLE_DEPTH - 1] {
        let mut flipped_pos = pos;
        flipped_pos[idx] = !flipped_pos[idx];
        assert_ne!(
            compute_merkle_root(cm_x, &siblings, &flipped_pos).unwrap(),
            root
        );

        let mut flipped_sib = siblings;
        flipped_sib[idx] += pallas::Base::ONE;
        assert_ne!(compute_merkle_root(cm_x, &flipped_sib, &pos).unwrap(), root);
    }
}

// --- Feature #17 Boundaries ---

#[test]
fn t2_17_1_fused_groth16_rejects_tampered_proof_points_and_public_inputs() {
    let mut rng = StdRng::seed_from_u64(0x2701_0001);
    let iw = FullIronwoodActionWitness::sample(2701, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();

    let mut bad_pub = pkg.clone();
    bad_pub.public_inputs[0] += Fr::one();
    assert!(compile_fused_groth16_pairing_verifier(&bad_pub).is_err());

    let mut bad_a = pkg.clone();
    bad_a.proof.a = -bad_a.proof.a;
    assert!(compile_fused_groth16_pairing_verifier(&bad_a).is_err());

    let mut bad_b = pkg.clone();
    bad_b.proof.b = -bad_b.proof.b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_b).is_err());

    let mut bad_c = pkg;
    bad_c.proof.c = -bad_c.proof.c;
    assert!(compile_fused_groth16_pairing_verifier(&bad_c).is_err());
}

#[test]
fn t2_17_2_fused_groth16_rejects_wrong_vk_swap() {
    let mut rng = StdRng::seed_from_u64(0x2701_0002);
    let iw = FullIronwoodActionWitness::sample(2702, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk1, pkg1) = prove_ironwood_action_groth16(
        action_pub.clone(),
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let (_pk2, pkg2) = prove_full_ironwood_action_groth16(action_pub, &iw, true, &mut rng).unwrap();

    let swapped = IronwoodGroth16Package {
        vk: pkg2.vk,
        ..pkg1
    };
    assert!(compile_fused_groth16_pairing_verifier(&swapped).is_err());
}

#[test]
fn t2_17_3_fused_groth16_rejects_witness_bit_flips_at_boundaries() {
    let mut rng = StdRng::seed_from_u64(0x2701_0003);
    let iw = FullIronwoodActionWitness::sample(2703, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let (rel, wit, _) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();

    for idx in [0usize, 1, wit.len() / 2, wit.len() - 1] {
        let mut bad = wit.clone();
        bad[idx] = Fr::one() - bad[idx];
        assert!(
            !rel.is_witness(&bad),
            "bit flip at witness index {idx} must fail"
        );
    }

    let mut non_bool = wit;
    non_bool[1] = Fr::from(2u64);
    assert!(!rel.is_witness(&non_bool));
}

#[test]
fn t2_17_4_fused_groth16_symfq_public_algebra_identities() {
    let z = SymFq::zero();
    assert!(z.is_zero_symbolic());
    assert!(z.is_const_symbolic());
    assert_eq!(z.fq_val, Fq::zero());

    let a_val = Fq::from(123_456_789u64);
    let b_val = Fq::from(987_654_321u64);
    let a = SymFq::from_const(a_val);
    let b = SymFq::from_const(b_val);

    assert!(a.is_const_symbolic());
    assert!(!a.is_zero_symbolic());
    assert!(a.sub(&a).is_zero_symbolic());
    assert!(a.scale(0).is_zero_symbolic());
    assert_eq!(a.scale(-1).fq_val, a.neg().fq_val);
    assert_eq!(a.add(&b).fq_val, a_val + b_val);
    assert_eq!(a.sub(&b).fq_val, a_val - b_val);
}

#[test]
fn t2_17_5_fused_groth16_empty_public_inputs_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2701_0005);
    let iw = FullIronwoodActionWitness::sample(2705, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        100_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();

    let mut empty_pub = pkg.clone();
    empty_pub.public_inputs.clear();
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&empty_pub),
        Err(PraxisError::InvalidWitness(_))
    ));

    let mut truncated_pub = pkg;
    truncated_pub.public_inputs.pop();
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&truncated_pub),
        Err(PraxisError::InvalidWitness(_))
    ));
}

// --- Feature #18 Boundaries ---

#[test]
fn t2_18_1_pallas_groth16_chunk_boundaries_0_and_1023() {
    let mut rng = StdRng::seed_from_u64(0x2801_0001);
    let iw = FullIronwoodActionWitness::sample(2801, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let acc = note_q();

    let (_pk0, pkg0, m0) = prove_ironwood_pallas_in_groth16(
        action_pub.clone(),
        iw.nk,
        iw.rho_old,
        iw.psi_old,
        acc,
        0,
        &mut rng,
    )
    .unwrap();
    assert!(pkg0.verify().unwrap());
    assert_eq!(
        m0.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc, 0).unwrap())
    );

    let (_pk_max, pkg_max, m_max) = prove_ironwood_pallas_in_groth16(
        action_pub.clone(),
        iw.nk,
        iw.rho_old,
        iw.psi_old,
        acc,
        1023,
        &mut rng,
    )
    .unwrap();
    assert!(pkg_max.verify().unwrap());
    assert_eq!(
        m_max.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc, 1023).unwrap())
    );

    // Out-of-range 10-bit chunk = 1024 panics cleanly
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut r = StdRng::seed_from_u64(0x2801_FFFF);
            let _ = prove_ironwood_pallas_in_groth16(
                action_pub, iw.nk, iw.rho_old, iw.psi_old, acc, 1024, &mut r,
            );
        }))
        .is_err()
    );
}

#[test]
fn t2_18_2_pallas_groth16_rejects_identity_acc_and_colliding_acc() {
    let mut rng = StdRng::seed_from_u64(0x2801_0002);
    let iw = FullIronwoodActionWitness::sample(2802, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    for bad_acc in [
        pallas::Point::identity(),
        sinsemilla_s(421),
        -sinsemilla_s(421),
    ] {
        let res = prove_ironwood_pallas_in_groth16(
            action_pub.clone(),
            iw.nk,
            iw.rho_old,
            iw.psi_old,
            bad_acc,
            421,
            &mut rng,
        );
        assert!(matches!(res, Err(SynthesisError::Unsatisfiable)));
    }
}

#[test]
fn t2_18_3_pallas_groth16_tampered_proof_and_public_inputs_rejected() {
    let mut rng = StdRng::seed_from_u64(0x2801_0003);
    let iw = FullIronwoodActionWitness::sample(2803, 100_000_000, 50_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg, _) = prove_ironwood_pallas_in_groth16(
        action_pub,
        iw.nk,
        iw.rho_old,
        iw.psi_old,
        note_q(),
        421,
        &mut rng,
    )
    .unwrap();
    assert_eq!(pkg.public_inputs.len(), 4);

    for i in 0..4 {
        let mut bad = pkg.clone();
        bad.public_inputs[i] += Fr::one();
        assert!(!bad.verify().unwrap(), "tampered public_inputs[{i}] failed");
    }

    let mut bad_proof = pkg;
    bad_proof.proof.a = -bad_proof.proof.a;
    assert!(!bad_proof.verify().unwrap());
}

#[test]
fn t2_18_4_trustless_pay_boundary_underpay_wrong_addr_bad_spec() {
    let mut rng = StdRng::seed_from_u64(0x2801_0004);
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(31u64);
    let pkd = gd * pallas::Scalar::from(41u64);
    let min_price = 50_000_000u64;

    // (a) Underpayment: min_price - 1 -> Err
    let (low_pub, low_wit) =
        sample_merchant_payment(28041, 100_000_000, min_price - 1, gd, pkd).unwrap();
    assert!(
        prove_trustless_ironwood_pay(
            low_pub,
            &low_wit,
            &gd,
            &pkd,
            min_price,
            Fr::from(1u64),
            3_000_000,
            Fr::from(2u64),
            Fr::from(3u64),
            &mut rng,
        )
        .is_err()
    );

    // (b) Wrong merchant_gd -> Err
    let (exact_pub, exact_wit) =
        sample_merchant_payment(28042, 100_000_000, min_price, gd, pkd).unwrap();
    let wrong_gd = g * pallas::Scalar::from(999u64);
    assert!(
        prove_trustless_ironwood_pay(
            exact_pub.clone(),
            &exact_wit,
            &wrong_gd,
            &pkd,
            min_price,
            Fr::from(1u64),
            3_000_000,
            Fr::from(2u64),
            Fr::from(3u64),
            &mut rng,
        )
        .is_err()
    );

    // (c) Exact equality v_new == min_price -> Ok + verifies
    let (_pk, pkg, _) = prove_trustless_ironwood_pay(
        exact_pub.clone(),
        &exact_wit,
        &gd,
        &pkd,
        min_price,
        Fr::from(1u64),
        3_000_000,
        Fr::from(2u64),
        Fr::from(3u64),
        &mut rng,
    )
    .expect("exact floor payment must succeed");
    assert!(pkg.verify().unwrap());

    // (d) Invalid action_public.nf_old violating ActionSpec -> Err
    let mut bad_pub = exact_pub;
    bad_pub.nf_old += pallas::Base::ONE;
    assert!(
        prove_trustless_ironwood_pay(
            bad_pub,
            &exact_wit,
            &gd,
            &pkd,
            min_price,
            Fr::from(1u64),
            3_000_000,
            Fr::from(2u64),
            Fr::from(3u64),
            &mut rng,
        )
        .is_err()
    );
}

#[test]
fn t2_18_5_trustless_swap_boundary_height_and_invalid_spec() {
    let mut rng = StdRng::seed_from_u64(0x2801_0005);
    let wit = FullIronwoodActionWitness::sample(2805, 120_000_000, 90_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let min_height = 2_950_000u64;

    // (a) block_height = min_block_height - 1 -> Err
    assert!(
        prove_trustless_ironwood_swap(
            action_pub.clone(),
            &wit,
            Fr::from(1u64),
            min_height - 1,
            min_height,
            Fr::from(2u64),
            Fr::from(3u64),
            &mut rng,
        )
        .is_err()
    );

    // (b) block_height == min_block_height -> Ok + verifies
    let (_pk, pkg, _) = prove_trustless_ironwood_swap(
        action_pub.clone(),
        &wit,
        Fr::from(1u64),
        min_height,
        min_height,
        Fr::from(2u64),
        Fr::from(3u64),
        &mut rng,
    )
    .expect("exact height equality must succeed");
    assert!(pkg.verify().unwrap());

    // (c) tampered action_public violating ActionSpec -> Err
    let mut bad_pub = action_pub;
    bad_pub.cm_x += pallas::Base::ONE;
    assert!(
        prove_trustless_ironwood_swap(
            bad_pub,
            &wit,
            Fr::from(1u64),
            min_height,
            min_height,
            Fr::from(2u64),
            Fr::from(3u64),
            &mut rng,
        )
        .is_err()
    );

    // (d) tampered pkg.public_inputs[0..4] -> verify() == Ok(false)
    for i in 0..4 {
        let mut bad_pkg = pkg.clone();
        bad_pkg.public_inputs[i] += Fr::one();
        assert!(!bad_pkg.verify().unwrap());
    }
}

// --- Feature #19 Boundaries ---

#[test]
fn t2_19_1_poseidon_pallas_r1cs_rejects_wrong_output_and_normalizes() {
    let a = pallas::Base::from(12_345u64);
    let b = pallas::Base::from(67_890u64);
    let c = -pallas::Base::from(42u64);

    // Wrong Poseidon output rejected by R1CS
    {
        let wrong = poseidon_hash_2(a, b) + pallas::Base::ONE;
        let cs = ConstraintSystem::<Fr>::new_ref();
        let av = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(a))).unwrap();
        let bv = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(b))).unwrap();
        let out = ironwood_poseidon_hash_2_var(&av, &bv).unwrap();
        let (lo, hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(wrong));
        let lo_in = FpVar::new_input(cs.clone(), || Ok(lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&out, &lo_in, &hi_in).unwrap();
        assert!(!cs.is_satisfied().unwrap());
    }

    // normalize_pallas_var on unreduced sum &a + &b + &c matches native sum
    {
        let sum = a + b + c;
        let cs = ConstraintSystem::<Fr>::new_ref();
        let av = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(a))).unwrap();
        let bv = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(b))).unwrap();
        let cv = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(c))).unwrap();
        let unreduced = &(&av + &bv) + &cv;
        let norm = normalize_pallas_var(&unreduced).unwrap();
        let (lo, hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(sum));
        let lo_in = FpVar::new_input(cs.clone(), || Ok(lo)).unwrap();
        let hi_in = FpVar::new_input(cs.clone(), || Ok(hi)).unwrap();
        enforce_pallas_eq_bn254_halves(&norm, &lo_in, &hi_in).unwrap();
        assert!(cs.is_satisfied().unwrap());
    }
}

#[test]
fn t2_19_2_pallas_ark_conversion_roundtrip_extremes() {
    let two_128_m1 = pallas_ark_from_raw([u64::MAX, u64::MAX, 0, 0]);
    let two_128 = pallas_ark_from_raw([0, 0, 1, 0]);
    let cases = [
        pallas::Base::ZERO,
        pallas::Base::ONE,
        pallas_ark_to_pasta(two_128_m1),
        pallas_ark_to_pasta(two_128),
        -pallas::Base::ONE,
        poseidon_hash_2(pallas::Base::from(999u64), pallas::Base::from(888u64)),
    ];

    let two_pow_128 = Fr::from(1u128 << 64) * Fr::from(1u128 << 64);
    let two_pow_127 = Fr::from(1u128 << 127);

    for val in cases {
        let ark_v = pasta_to_pallas_ark(val);
        assert_eq!(pallas_ark_to_pasta(ark_v), val);
        let (lo, hi) = pallas_ark_to_bn254_halves(ark_v);
        assert!(lo < two_pow_128);
        assert!(hi < two_pow_127);
    }
}

#[test]
fn t2_19_3_pallas_point_var_enforce_on_pallas_rejects_off_curve() {
    let (x, y) = pallas_point_to_ark(&note_q());
    let cs = ConstraintSystem::<Fr>::new_ref();
    let off_curve = PallasPointVar {
        x: PallasFpVar::new_witness(cs.clone(), || Ok(x)).unwrap(),
        y: PallasFpVar::new_witness(cs.clone(), || Ok(y + PallasFpArk::one())).unwrap(),
    };
    off_curve.enforce_on_pallas().unwrap();
    assert!(!cs.is_satisfied().unwrap());
}

#[test]
fn t2_19_4_pallas_point_var_incomplete_add_rejects_colliding_x_in_r1cs() {
    let pt = sinsemilla_s(42);
    let (px, py) = pallas_point_to_ark(&pt);
    let (_, neg_py) = pallas_point_to_ark(&(-pt));

    for (bx, by) in [(px, py), (px, neg_py)] {
        let cs = ConstraintSystem::<Fr>::new_ref();
        let a_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || Ok(px)).unwrap(),
            y: PallasFpVar::new_witness(cs.clone(), || Ok(py)).unwrap(),
        };
        let b_var = PallasPointVar {
            x: PallasFpVar::new_witness(cs.clone(), || Ok(bx)).unwrap(),
            y: PallasFpVar::new_witness(cs.clone(), || Ok(by)).unwrap(),
        };
        let res =
            PallasPointVar::incomplete_add(cs, &a_var, &b_var, Some((px, py)), Some((bx, by)));
        assert!(matches!(res, Err(SynthesisError::Unsatisfiable)));
    }
}

#[test]
fn t2_19_5_trustless_circuits_r1cs_reject_wrong_finalized_header_and_merkle_root() {
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(11u64);
    let pkd = gd * pallas::Scalar::from(22u64);
    let addr_digest = merchant_pallas_addr_digest(&gd, &pkd);
    let siblings = [Fr::from(42u64); MERKLE_DEPTH];
    let pos_bits = [false; MERKLE_DEPTH];
    let prev = Fr::from(7u64);
    let qc = Fr::from(9u64);

    // Pay circuit with flipped position_bits[0] (wrong Merkle root) -> unsatisfied
    {
        let leaf = trustless_note_leaf(
            addr_digest,
            50_000_000,
            Fr::from(1u64),
            Fr::from(2u64),
            Fr::from(3u64),
        );
        let root = poseidon_bn254_merkle_root_32(leaf, &siblings, &pos_bits);
        let header = finalized_block_header_digest(prev, 3_000_000, root, qc);

        let mut bad_pos = pos_bits;
        bad_pos[0] = true;
        let circuit = TrustlessIronwoodPayCircuit {
            merchant_addr_digest: Some(addr_digest),
            min_price_zatoshis: Some(50_000_000),
            finalized_block_digest: Some(header),
            listing_domain: Some(Fr::from(5u64)),
            v_new: Some(50_000_000),
            rho_digest: Some(Fr::from(1u64)),
            psi_digest: Some(Fr::from(2u64)),
            rcm_digest: Some(Fr::from(3u64)),
            merkle_siblings: Some(siblings),
            merkle_position_bits: Some(bad_pos),
            prev_block_hash: Some(prev),
            block_height: Some(3_000_000),
            finality_qc_digest: Some(qc),
        };
        let cs = ConstraintSystem::<Fr>::new_ref();
        circuit.generate_constraints(cs.clone()).unwrap();
        assert!(!cs.is_satisfied().unwrap());
    }

    // Swap circuit with wrong finalized_block_digest -> unsatisfied
    {
        let nf = Fr::from(888u64);
        let root = poseidon_bn254_merkle_root_32(nf, &siblings, &pos_bits);
        let header = finalized_block_header_digest(prev, 2_950_000, root, qc);
        let circuit = TrustlessIronwoodSwapCircuit {
            expected_nf_digest: Some(nf),
            min_block_height: Some(2_950_000),
            finalized_block_digest: Some(header + Fr::one()),
            swap_terms_digest: Some(Fr::from(4u64)),
            nf_merkle_siblings: Some(siblings),
            nf_merkle_position_bits: Some(pos_bits),
            prev_block_hash: Some(prev),
            block_height: Some(2_950_000),
            finality_qc_digest: Some(qc),
        };
        let cs = ConstraintSystem::<Fr>::new_ref();
        circuit.generate_constraints(cs.clone()).unwrap();
        assert!(!cs.is_satisfied().unwrap());
    }
}

// ===========================================================================
// TIER 3: CROSS-FEATURE PAIRWISE INTERACTIONS (9 TESTS: T3-1..T3-9)
// ===========================================================================

#[test]
fn t3_1_sinsemilla_pallas_groth16_to_fused_praxis() {
    let mut rng = StdRng::seed_from_u64(0x3001_0001);
    let wit = FullIronwoodActionWitness::sample(3001, 150_000_000, 100_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();

    let cm_old = note_commit(
        &wit.gd_old,
        &wit.pkd_old,
        wit.v_old,
        wit.rho_old,
        wit.psi_old,
        wit.rcm_old,
    )
    .expect("native note_commit");
    let nf_old = derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, cm_old);
    assert_eq!(nf_old, action_pub.nf_old);

    let (_pk, pkg, metrics) = prove_ironwood_pallas_in_groth16(
        action_pub,
        wit.nk,
        wit.rho_old,
        wit.psi_old,
        cm_old,
        777,
        &mut rng,
    )
    .expect("prove pallas in groth16");
    assert!(pkg.verify().unwrap());
    assert_eq!(
        metrics.prf_plus_psi_pallas,
        poseidon_hash_2(wit.nk, wit.rho_old) + wit.psi_old
    );
    assert_eq!(
        metrics.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&cm_old, 777).unwrap())
    );

    let (rel, praxis_wit, f_metrics) =
        compile_fused_groth16_pairing_verifier(&pkg).expect("compile fused pairing verifier");
    assert!(rel.is_witness(&praxis_wit));
    assert!(f_metrics.max_products_per_gate <= 2047);

    let mut bad_wit = praxis_wit;
    bad_wit[1] = Fr::one() - bad_wit[1];
    assert!(!rel.is_witness(&bad_wit));
}

#[test]
fn t3_2_vwe_swap_zcpx_wire_replay_and_claim() {
    let mut rng = StdRng::seed_from_u64(0x3001_0002);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(3002, "T3-2 VWE+ZCPX+ArchA");
    let adaptor_secret = pallas::Scalar::from(0x5566_7788_99AA_BBCCu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).unwrap();
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle).unwrap();
    let parsed = read_vwe_bundle(&mut Cursor::new(&wire)).unwrap();

    verify_vwe_bundle_before_paying(&parsed, Some(&expected_y)).unwrap();

    // Replay opened[0] using praxis-core directly
    let pp = build_arch_a_pp(&parsed.header.manifest);
    let opened0 = &parsed.header.opened[0];
    let r_open = pallas_scalar_from_hex(&opened0.r_scalar_hex).unwrap();
    let mut round_rng = StdRng::from_seed(hex_decode_32(&opened0.round_seed_hex));
    let mut form_seed: Seed = [0u8; 32];
    round_rng.fill_bytes(&mut form_seed);
    let coins = Coins::sample_valid_sparse(&pp, &mut round_rng);
    let msg_open: Msg = ff::PrimeField::to_repr(&r_open);

    let mut replayed_ct = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut replayed_ct,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg_open,
        form_seed,
        &coins,
    )
    .unwrap();
    assert_eq!(replayed_ct.len(), wire_byte_len(&pp.params));
    assert_eq!(&replayed_ct[0..4], &WIRE_MAGIC);
    assert_eq!(
        u16::from_le_bytes(replayed_ct[4..6].try_into().unwrap()),
        WIRE_VERSION
    );
    assert_eq!(&replayed_ct[6..38], &params_fingerprint(&pp.params));
    assert_eq!(
        hex_encode(blake3::hash(&replayed_ct).as_bytes()),
        parsed.header.commitments[opened0.index].ct_blake3_hex
    );

    // Manually decrypt closed[0] via praxis_core::decrypt_streaming_bn254
    let (rel, praxis_wit) =
        build_arch_a_pairing_relation(&parsed.header.manifest, Some(&pairing_wit)).unwrap();
    assert!(rel.is_witness(&praxis_wit));
    let msg_closed0 = decrypt_streaming_bn254(
        &mut Cursor::new(&parsed.closed_ciphertexts[0]),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &praxis_wit,
    )
    .unwrap()
    .expect("manual closed[0] decrypt");
    let r_0 = Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(msg_closed0)).unwrap();
    let d_0 = pallas_scalar_from_hex(&parsed.header.closed[0].d_scalar_hex).unwrap();

    let (claimed_s, used_round) = decrypt_vwe_adaptor_secret(&parsed, &pairing_wit).unwrap();
    assert_eq!(used_round, parsed.header.closed[0].index);
    assert_eq!(r_0 + d_0, claimed_s);
    assert_eq!(spend_auth_g() * claimed_s, expected_y);
}

#[test]
fn t3_3_trustless_pay_and_swap_to_fused_praxis() {
    let mut rng = StdRng::seed_from_u64(0x3001_0003);
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(55u64);
    let pkd = gd * pallas::Scalar::from(66u64);

    let (pay_pub, pay_wit) =
        sample_merchant_payment(30031, 100_000_000, 75_000_000, gd, pkd).unwrap();
    let (_pk_p, pay_pkg, _) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &gd,
        &pkd,
        50_000_000,
        Fr::from(11u64),
        3_000_010,
        Fr::from(22u64),
        Fr::from(33u64),
        &mut rng,
    )
    .unwrap();
    assert!(pay_pkg.verify().unwrap());

    let swap_wit = FullIronwoodActionWitness::sample(30032, 120_000_000, 100_000_000, true);
    let swap_pub = swap_wit.derive_public(true, true).unwrap();
    let (_pk_s, swap_pkg, _) = prove_trustless_ironwood_swap(
        swap_pub,
        &swap_wit,
        Fr::from(44u64),
        2_950_010,
        2_950_000,
        Fr::from(55u64),
        Fr::from(66u64),
        &mut rng,
    )
    .unwrap();
    assert!(swap_pkg.verify().unwrap());

    for pkg in [&pay_pkg, &swap_pkg] {
        let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(pkg).unwrap();
        assert!(rel.is_witness(&wit));
        assert!(metrics.max_products_per_gate <= 2047);
        let mut bad = wit;
        bad[1] = Fr::one() - bad[1];
        assert!(!rel.is_witness(&bad));
    }
}

#[test]
fn t3_4_arch_a_we_and_envelope_aead_aad_binding() {
    let mut rng = StdRng::seed_from_u64(0x3001_0004);
    let (_, manifest, pairing_wit) =
        sample_action_and_vwe_statement(3004, "T3-4 Arch A AAD binding test");
    let mut arch_a_manifest = manifest;
    arch_a_manifest.praxis_params = praxis_ironwood::arch_a_we::arch_a_pairing_we_params();

    let payload = b"T3-4 envelope payload locked to Arch A pairing witness & AAD";
    let mut wire = Vec::new();
    encrypt_arch_a_pairing_we(&mut wire, &arch_a_manifest, payload, &mut rng).unwrap();

    assert_eq!(&wire[0..4], ENVELOPE_MAGIC);
    assert_eq!(
        u32::from_le_bytes(wire[4..8].try_into().unwrap()),
        ENVELOPE_VERSION
    );

    let mut cur = Cursor::new(&wire);
    let prefix =
        read_envelope_prefix::<_, ArchAPairingManifest>(&mut cur).expect("read envelope prefix");
    let zcpx_pos = cur.position() as usize;
    assert_eq!(
        wire.len() - zcpx_pos,
        wire_byte_len(&prefix.manifest.praxis_params)
    );

    let (dec_manifest, dec_payload) =
        decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &pairing_wit).unwrap();
    assert_eq!(dec_manifest.description, arch_a_manifest.description);
    assert_eq!(dec_payload, payload);

    // Flip 1 byte in JSON manifest description -> AEAD AAD check rejects even with honest witness
    let mut tampered = wire.clone();
    let desc_pos = tampered
        .windows(4)
        .position(|w| w == b"T3-4")
        .expect("description present");
    tampered[desc_pos] ^= 0x01;
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&tampered), &pairing_wit).is_err());

    // Tampered pairing witness rejected
    let mut bad_wit = pairing_wit;
    bad_wit.c_inv = Fr2::new(bad_wit.c_inv.c0 + Fr::one(), bad_wit.c_inv.c1);
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &bad_wit).is_err());
}

#[test]
fn t3_5_pallas_rpc_bundle_to_trustless_circuit_and_secure_apps() {
    let mut rng = StdRng::seed_from_u64(0x3001_0005);
    let bob_wit = FullIronwoodActionWitness::sample(3005, 160_000_000, 159_990_000, true);
    let action_pub = bob_wit.derive_public(true, true).unwrap();

    let rpc_json = serde_json::to_string(&action_pub.to_zcash_rpc_bundle()).unwrap();
    let parsed_rpc: ZcashRpcOrchardBundle = serde_json::from_str(&rpc_json).unwrap();
    let roundtripped_pub = IronwoodActionPublic::from_zcash_rpc_bundle(&parsed_rpc, 0).unwrap();
    assert_eq!(roundtripped_pub, action_pub);

    let offer =
        create_secure_swap_offer("zcash-mainnet", 3_000_100, 10, true, &bob_wit, &mut rng).unwrap();
    assert_eq!(
        IronwoodActionPublic::from_zcash_rpc_bundle(&offer.rpc_orchard_bundle, 0).unwrap(),
        roundtripped_pub
    );

    let secret_payload = b"T3-5 RPC->TrustlessSwap->SecureApps secret";
    let mut wire = Vec::new();
    encrypt_secure_swap(
        &mut wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "T3-5 RPC Swap",
        secret_payload,
        &mut rng,
    )
    .unwrap();

    let finalized = FinalizedBlockSnapshot::new(
        "zcash-mainnet",
        3_000_050,
        3_000_060,
        Fr::from(0xA1A1u64),
        Fr::from(0xB2B2u64),
        Fr::from(0xC3C3u64),
    );
    let claim_res = claim_secure_swap(
        &mut Cursor::new(&wire),
        &bob_wit,
        &parsed_rpc,
        &finalized,
        &mut rng,
    )
    .expect("claim secure swap");
    assert_eq!(claim_res.plaintext, secret_payload);
    assert!(claim_res.finality_groth16.verify().is_ok());

    // Also prove with trustless_circuit directly and compile through groth16_fused
    let (_pk, swap_pkg, _) = prove_trustless_ironwood_swap(
        roundtripped_pub,
        &bob_wit,
        Fr::from(0xA1A1u64),
        3_000_060,
        3_000_050,
        Fr::from(0xC3C3u64),
        Fr::from(1234u64),
        &mut rng,
    )
    .unwrap();
    let (rel, praxis_wit, _) = compile_fused_groth16_pairing_verifier(&swap_pkg).unwrap();
    assert!(rel.is_witness(&praxis_wit));
}

#[test]
fn t3_6_ironwood_in_groth16_gadgets_to_native_sinsemilla_parity() {
    let wit = FullIronwoodActionWitness::sample(3006, 200_000_000, 120_000_000, true);
    let (ak_x, _) = affine_coords(&wit.ak).unwrap();
    let expected_ivk = commit_ivk(ak_x, wit.nk, wit.rivk).unwrap();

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
    let expected_nf = derive_nullifier(wit.nk, wit.rho_old, wit.psi_old, cm_old);

    let sibling = wit.merkle_siblings[0];
    let (left, right) = if wit.merkle_position_bits[0] {
        (sibling, cm_old_x)
    } else {
        (cm_old_x, sibling)
    };
    let expected_merkle_l0 = merkle_crh(0, left, right).unwrap();

    let cs = ConstraintSystem::<Fr>::new_ref();
    let ak_x_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(ak_x))).unwrap();
    let nk_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.nk))).unwrap();
    let rivk_bits = alloc_pallas_scalar_bits(cs.clone(), Some(wit.rivk)).unwrap();
    let ivk_var = ironwood_commit_ivk_var(cs.clone(), &ak_x_var, &nk_var, &rivk_bits).unwrap();

    let (ivk_lo, ivk_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_ivk));
    let ivk_lo_in = FpVar::new_input(cs.clone(), || Ok(ivk_lo)).unwrap();
    let ivk_hi_in = FpVar::new_input(cs.clone(), || Ok(ivk_hi)).unwrap();
    enforce_pallas_eq_bn254_halves(&ivk_var, &ivk_lo_in, &ivk_hi_in).unwrap();

    let rho_var =
        PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.rho_old))).unwrap();
    let psi_var =
        PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(wit.psi_old))).unwrap();
    let (cm_x_ark, cm_y_ark) = pallas_point_to_ark(&cm_old);
    let cm_var = PallasPointVar {
        x: PallasFpVar::new_witness(cs.clone(), || Ok(cm_x_ark)).unwrap(),
        y: PallasFpVar::new_witness(cs.clone(), || Ok(cm_y_ark)).unwrap(),
    };
    let nf_var =
        ironwood_derive_nullifier_fast_var(cs.clone(), &nk_var, &rho_var, &psi_var, &cm_var)
            .unwrap();

    let (nf_lo, nf_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_nf));
    let nf_lo_in = FpVar::new_input(cs.clone(), || Ok(nf_lo)).unwrap();
    let nf_hi_in = FpVar::new_input(cs.clone(), || Ok(nf_hi)).unwrap();
    enforce_pallas_eq_bn254_halves(&nf_var, &nf_lo_in, &nf_hi_in).unwrap();

    let left_var = PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(left))).unwrap();
    let right_var =
        PallasFpVar::new_witness(cs.clone(), || Ok(pasta_to_pallas_ark(right))).unwrap();
    let merkle_var = ironwood_merkle_crh_var(cs.clone(), 0, &left_var, &right_var).unwrap();

    let (m_lo, m_hi) = pallas_ark_to_bn254_halves(pasta_to_pallas_ark(expected_merkle_l0));
    let m_lo_in = FpVar::new_input(cs.clone(), || Ok(m_lo)).unwrap();
    let m_hi_in = FpVar::new_input(cs.clone(), || Ok(m_hi)).unwrap();
    enforce_pallas_eq_bn254_halves(&merkle_var, &m_lo_in, &m_hi_in).unwrap();

    assert!(cs.is_satisfied().unwrap());
}

#[test]
fn t3_7_vwe_streaming_hash_coins_determinism_and_g2_subgroup_rejection() {
    let mut rng = StdRng::seed_from_u64(0x3001_0007);
    let (_, manifest, pairing_wit) = sample_action_and_vwe_statement(3007, "T3-7 VWE+Coins+G2");
    let adaptor_secret = pallas::Scalar::from(0xCAFE_F00D_9876_5432u64);
    let y = spend_auth_g() * adaptor_secret;

    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 4, 2, &mut rng).unwrap();
    verify_vwe_bundle_before_paying(&bundle, Some(&y)).unwrap();

    // Verify Coins::sample_valid_sparse determinism on the opened round
    let pp = build_arch_a_pp(&bundle.header.manifest);
    let opened0 = &bundle.header.opened[0];
    let r_open = pallas_scalar_from_hex(&opened0.r_scalar_hex).unwrap();
    let seed0 = hex_decode_32(&opened0.round_seed_hex);
    let mut r_a = StdRng::from_seed(seed0);
    let mut form_seed_a: Seed = [0u8; 32];
    r_a.fill_bytes(&mut form_seed_a);
    let coins_a = Coins::sample_valid_sparse(&pp, &mut r_a);

    let mut r_b = StdRng::from_seed(seed0);
    let mut form_seed_b: Seed = [0u8; 32];
    r_b.fill_bytes(&mut form_seed_b);
    let coins_b = Coins::sample_valid_sparse(&pp, &mut r_b);
    assert_eq!(form_seed_a, form_seed_b);
    assert_eq!(coins_a.y, coins_b.y);
    assert_eq!(coins_a.search, coins_b.search);
    assert_eq!(coins_a.s.eps, coins_b.s.eps);
    assert_eq!(coins_a.s.zeta, coins_b.s.zeta);
    assert_eq!(coins_a.s.alpha, coins_b.s.alpha);

    let mut h_stream = blake3::Hasher::new();
    let msg_open: Msg = ff::PrimeField::to_repr(&r_open);
    encrypt_streaming_bn254_with_coins(
        &mut h_stream,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg_open,
        form_seed_a,
        &coins_a,
    )
    .unwrap();
    let mut h_stream_b = blake3::Hasher::new();
    encrypt_streaming_bn254_with_coins(
        &mut h_stream_b,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg_open,
        form_seed_b,
        &coins_b,
    )
    .unwrap();
    let hash_a = h_stream.finalize();
    assert_eq!(hash_a, h_stream_b.finalize());
    assert_eq!(
        hex_encode(hash_a.as_bytes()),
        bundle.header.commitments[opened0.index].ct_blake3_hex
    );

    // Inject wrong-subgroup G2 point into active R1[0] slot (j=0 where x[0] == 1)
    let bad_g2 = wrong_subgroup_g2_point();
    let leg_list_params = bundle.header.manifest.praxis_params.clone();
    leg_list_params.validate_bn254().unwrap();
    let target_g2 = g2_order(&leg_list_params)
        .into_iter()
        .find(|item| {
            matches!(
                item,
                G2Idx::R1 {
                    sector: Sector::Plain,
                    j: 0,
                    ..
                }
            )
        })
        .expect("R1 j=0 must exist");

    // 1. Corrupt closed_ciphertexts[0] with wrong-subgroup G2 -> direct streaming decrypt rejects
    //    AND decrypt_vwe_adaptor_secret skips closed[0] and falls through to closed[1]
    let mut one_bad = bundle.clone();
    overwrite_g2_slot(
        &mut one_bad.closed_ciphertexts[0],
        &leg_list_params,
        target_g2,
        &bad_g2,
    );
    let (_rel, praxis_wit) =
        build_arch_a_pairing_relation(&bundle.header.manifest, Some(&pairing_wit)).unwrap();
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&one_bad.closed_ciphertexts[0]),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &praxis_wit,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));

    let (rec, used_round) = decrypt_vwe_adaptor_secret(&one_bad, &pairing_wit).unwrap();
    assert_eq!(rec, adaptor_secret);
    assert_eq!(used_round, bundle.header.closed[1].index);

    // 2. Corrupt ALL closed ciphertexts with wrong-subgroup G2 -> decrypt_vwe_adaptor_secret fails
    let mut all_bad = bundle;
    for ct in &mut all_bad.closed_ciphertexts {
        overwrite_g2_slot(ct, &leg_list_params, target_g2, &bad_g2);
    }
    assert!(decrypt_vwe_adaptor_secret(&all_bad, &pairing_wit).is_err());
}

#[test]
fn t3_8_pallas_groth16_cache_sparse_mds_poseidon_and_cached_sinsemilla_sequential() {
    let mut rng = StdRng::seed_from_u64(0x3001_0008);
    let iw1 = FullIronwoodActionWitness::sample(30081, 100_000_000, 40_000_000, true);
    let pub1 = iw1.derive_public(true, true).unwrap();
    let iw2 = FullIronwoodActionWitness::sample(30082, 120_000_000, 60_000_000, true);
    let pub2 = iw2.derive_public(true, true).unwrap();

    // Sequential calls using cached Sinsemilla generators, sparse-MDS Poseidon, and PK/VK cache
    let acc1 = sinsemilla_s(10) + sinsemilla_s(20);
    let acc2 = sinsemilla_s(30) + sinsemilla_s(40);

    let (_pk1, pkg1, m1) = prove_ironwood_pallas_in_groth16(
        pub1,
        iw1.nk,
        iw1.rho_old,
        iw1.psi_old,
        acc1,
        421,
        &mut rng,
    )
    .unwrap();
    let (_pk2, pkg2, m2) = prove_ironwood_pallas_in_groth16(
        pub2,
        iw2.nk,
        iw2.rho_old,
        iw2.psi_old,
        acc2,
        421,
        &mut rng,
    )
    .unwrap();

    assert!(pkg1.verify().unwrap());
    assert!(pkg2.verify().unwrap());
    assert_eq!(pkg1.vk, pkg2.vk);
    assert_eq!(m1.num_r1cs_constraints, m2.num_r1cs_constraints);
    assert!(m1.num_r1cs_constraints < 551_329);
    assert_eq!(
        m1.prf_plus_psi_pallas,
        poseidon_hash_2(iw1.nk, iw1.rho_old) + iw1.psi_old
    );
    assert_eq!(
        m2.sinsemilla_next_x_pallas,
        extract_p(&sinsemilla_step(&acc2, 421).unwrap())
    );
    // Double-check cached sinsemilla_s_affine consistency
    assert_eq!(
        pallas::Point::from(*sinsemilla_s_affine(421)),
        sinsemilla_s(421)
    );
}

#[test]
fn t3_9_trustless_cache_fused_pairing_sparse_qap_and_streaming_we_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0x3001_0009);
    let g = pallas::Point::generator();
    let gd = g * pallas::Scalar::from(77u64);
    let pkd = gd * pallas::Scalar::from(88u64);

    let (pay_pub, pay_wit) =
        sample_merchant_payment(30091, 100_000_000, 60_000_000, gd, pkd).unwrap();
    let (_pk_p, pay_pkg, _) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &gd,
        &pkd,
        50_000_000,
        Fr::from(101u64),
        3_000_005,
        Fr::from(202u64),
        Fr::from(303u64),
        &mut rng,
    )
    .unwrap();
    assert!(pay_pkg.verify().unwrap());

    let swap_wit = FullIronwoodActionWitness::sample(30092, 130_000_000, 95_000_000, true);
    let swap_pub = swap_wit.derive_public(true, true).unwrap();
    let (_pk_s, swap_pkg, _) = prove_trustless_ironwood_swap(
        swap_pub,
        &swap_wit,
        Fr::from(404u64),
        2_950_005,
        2_950_000,
        Fr::from(505u64),
        Fr::from(606u64),
        &mut rng,
    )
    .unwrap();
    assert!(swap_pkg.verify().unwrap());

    // Compile fused pairing verifier for swap_pkg and verify its witness
    let (fused_rel, fused_wit, fused_metrics) =
        compile_fused_groth16_pairing_verifier(&swap_pkg).unwrap();
    assert!(fused_rel.is_witness(&fused_wit));
    assert!(fused_metrics.num_vars < 3_500_000);
    assert!(fused_metrics.num_gates < 18_000);

    // Run praxis-core SparseQap + encrypt_streaming_bn254 / decrypt_streaming_bn254 roundtrip
    let params = Params::toy_bn254();
    let mut toy_rel = Relation::new(params.n_vars, params.gates_max);
    toy_rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    toy_rel.gates[0].linear = vec![(3, Fr::one())];
    let toy_wit = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);
    assert!(toy_rel.is_witness(&toy_wit));

    let pts = RowPoints::construct_bn254(&params).unwrap();
    let qap = SparseQap::new(&params, pts).unwrap();
    let pp = SparsePublicParams::setup(params, toy_rel, qap).unwrap();

    let dek: Msg = *b"t3_9-trustless-fused-sparse-we!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &dek,
        &mut rng,
    )
    .unwrap();
    let recovered = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &toy_wit,
    )
    .unwrap()
    .expect("streaming decrypt succeeds");
    assert_eq!(recovered, dek);
}

// ===========================================================================
// TIER 4: REAL-WORLD APPLICATION WORKFLOWS (4 TESTS: T4-1..T4-4)
// ===========================================================================

#[test]
fn t4_1_arch_a_we_full_lifecycle() {
    let mut rng = StdRng::seed_from_u64(0x4001_0001);
    let iw = FullIronwoodActionWitness::sample(4001, 200_000_000, 140_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) =
        sample_arch_a_pairing_statement(&action_pub, "T4-1 Architecture A 4 KiB Lifecycle");

    let mut payload = vec![0u8; 4096];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xff) as u8;
    }

    let mut wire = Vec::new();
    encrypt_arch_a_pairing_we(&mut wire, &manifest, &payload, &mut rng).expect("Arch A encrypt");

    let (dec_manifest, recovered) =
        decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &pairing_wit).expect("Arch A decrypt");
    assert_eq!(dec_manifest.description, manifest.description);
    assert_eq!(recovered, payload);

    // Tamper each pairing witness component -> rejected
    let mut w_ax = pairing_wit.clone();
    w_ax.ax += Fr::one();
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &w_ax).is_err());

    let mut w_ay = pairing_wit.clone();
    w_ay.ay += Fr::one();
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &w_ay).is_err());

    let mut w_c = pairing_wit.clone();
    w_c.c = Fr2::new(w_c.c.c0 + Fr::one(), w_c.c.c1);
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &w_c).is_err());

    let mut w_ci = pairing_wit.clone();
    w_ci.c_inv = Fr2::new(w_ci.c_inv.c0 + Fr::one(), w_ci.c_inv.c1);
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &w_ci).is_err());

    // Tamper ZPXE header magic and trailing ZCPX bytes
    let mut bad_zpxe = wire.clone();
    bad_zpxe[0] ^= 0xff;
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&bad_zpxe), &pairing_wit).is_err());

    let mut bad_zcpx = wire;
    let last = bad_zcpx.len() - 1;
    bad_zcpx[last] ^= 0xff;
    assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&bad_zcpx), &pairing_wit).is_err());
}

#[test]
fn t4_2_secure_marketplace_both_profiles_and_attack_matrix() {
    let mut rng = StdRng::seed_from_u64(0x4001_0002);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(314u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
    let min_price: u64 = 50_000_000;

    for (profile, pay_val, seed_off) in [
        (SecurityProfile::LaptopDemo, min_price, 0u64),
        (SecurityProfile::Hardened, min_price + 25_000_000, 100u64),
    ] {
        let dataset = format!("T4-2 SecureMarketplace dataset ({:?})", profile).into_bytes();
        let mut listing_wire = Vec::new();
        let (manifest, merchant_secret) = create_marketplace_listing(
            &mut listing_wire,
            "zcash-mainnet",
            &merchant_gd,
            &merchant_pkd,
            min_price,
            6,
            false,
            profile,
            "T4-2 Marketplace Listing",
            &dataset,
            &mut rng,
        )
        .expect("create marketplace listing");

        let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire)).unwrap();
        assert_eq!(inspected.listing_id_hex, manifest.listing_id_hex);
        assert_eq!(inspected.min_price_zatoshis, min_price);

        let (pay_pub, pay_wit) = sample_merchant_payment(
            4200 + seed_off,
            120_000_000,
            pay_val,
            merchant_gd,
            merchant_pkd,
        )
        .unwrap();
        let (buyer_proof, trusted_block) = create_buyer_payment_proof(
            &inspected,
            &pay_pub,
            &pay_wit,
            3_100_000,
            3_100_006,
            Fr::from(0xCAFEu64 + seed_off),
            Fr::from(0xDEADu64 + seed_off),
            &mut rng,
        )
        .expect("buyer payment proof");

        let unlock =
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &trusted_block)
                .expect("verify payment & issue unlock");
        let (dec_manifest, recovered) =
            decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), pay_wit.v_new, &unlock)
                .expect("decrypt marketplace listing");
        assert_eq!(dec_manifest.listing_id_hex, manifest.listing_id_hex);
        assert_eq!(recovered, dataset);

        // Attack matrix on this listing
        let mut other_secret = merchant_secret.clone();
        other_secret.listing_id_hex = "ff".repeat(32);
        assert!(
            verify_payment_and_issue_unlock(&other_secret, &buyer_proof, &trusted_block).is_err()
        );

        let mut unfinal_block = trusted_block.clone();
        unfinal_block.block_height = 3_100_005;
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &unfinal_block)
                .is_err()
        );

        let mut forged_block = trusted_block.clone();
        forged_block.header_digest_hex = fr_to_hex(&Fr::from(999_999u64));
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &forged_block).is_err()
        );

        let mut tampered_proof = buyer_proof.clone();
        let mut pbytes = hex_decode_vec(&tampered_proof.groth16.proof_hex);
        pbytes[0] ^= 0x01;
        tampered_proof.groth16.proof_hex = hex_encode(&pbytes);
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &tampered_proof, &trusted_block)
                .is_err()
        );

        assert!(
            decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), min_price - 1, &unlock)
                .is_err()
        );
    }
}

#[test]
fn t4_3_secure_atomic_swap_full_lifecycle_and_attack_matrix() {
    let mut rng = StdRng::seed_from_u64(0x4001_0003);
    let bob_wit = FullIronwoodActionWitness::sample(4300, 150_000_000, 149_990_000, true);
    let offer = create_secure_swap_offer("zcash-mainnet", 3_000_100, 10, true, &bob_wit, &mut rng)
        .expect("create swap offer");

    let secret_payload = b"T4-3 BTC-HTLC-SECRET::0xfeedface::hardened-atomic-swap";
    let mut wire = Vec::new();
    encrypt_secure_swap(
        &mut wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "T4-3 Atomic Swap",
        secret_payload,
        &mut rng,
    )
    .expect("encrypt secure swap");

    let finalized = FinalizedBlockSnapshot::new(
        "zcash-mainnet",
        3_000_050,
        3_000_060,
        Fr::from(0x1111u64),
        Fr::from(0x2222u64),
        Fr::from(0x3333u64),
    );
    let res = claim_secure_swap(
        &mut Cursor::new(&wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &finalized,
        &mut rng,
    )
    .expect("honest swap claim");
    assert_eq!(res.plaintext, secret_payload);
    assert!(res.finality_groth16.verify().is_ok());

    // 1. Unfinalized height (9 confs < 10)
    let mut unfinal = finalized.clone();
    unfinal.block_height = 3_000_059;
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&wire),
            &bob_wit,
            &offer.rpc_orchard_bundle,
            &unfinal,
            &mut rng,
        )
        .is_err()
    );

    // 2. Expired tx_block_height (> 3_000_100)
    let mut expired = finalized.clone();
    expired.tx_block_height = 3_000_101;
    expired.block_height = 3_000_120;
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&wire),
            &bob_wit,
            &offer.rpc_orchard_bundle,
            &expired,
            &mut rng,
        )
        .is_err()
    );

    // 3. Cross-network replay
    let mut wrong_net = finalized.clone();
    wrong_net.network = "zcash-testnet".into();
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&wire),
            &bob_wit,
            &offer.rpc_orchard_bundle,
            &wrong_net,
            &mut rng,
        )
        .is_err()
    );

    // 4. Mismatched ZcashRpcOrchardBundle
    let impostor_wit = FullIronwoodActionWitness::sample(4301, 150_000_000, 149_990_000, true);
    let wrong_rpc = impostor_wit
        .derive_public(true, true)
        .unwrap()
        .to_zcash_rpc_bundle();
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&wire),
            &bob_wit,
            &wrong_rpc,
            &finalized,
            &mut rng,
        )
        .is_err()
    );

    // 5. Wrong FullIronwoodActionWitness
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&wire),
            &impostor_wit,
            &offer.rpc_orchard_bundle,
            &finalized,
            &mut rng,
        )
        .is_err()
    );

    // 6. Manifest AAD bit-flip
    let mut tampered = wire;
    let pos = tampered
        .windows(4)
        .position(|w| w == b"T4-3")
        .expect("description present");
    tampered[pos] ^= 0x01;
    assert!(
        claim_secure_swap(
            &mut Cursor::new(&tampered),
            &bob_wit,
            &offer.rpc_orchard_bundle,
            &finalized,
            &mut rng,
        )
        .is_err()
    );
}

#[test]
fn t4_4_legacy_usecases_atomic_swap_and_pay_to_decrypt() {
    let mut rng = StdRng::seed_from_u64(0x4001_0004);

    // Part A: AtomicSwap
    let bob_wit = FullIronwoodActionWitness::sample(4401, 100_000_000, 99_990_000, true);
    let action_pub = bob_wit.derive_public(true, true).unwrap();
    let swap_secret = derive_swap_secret(&bob_wit);
    let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);

    let swap_payload = b"T4-4 legacy usecases atomic swap secret";
    let mut swap_wire = Vec::new();
    let swap_manifest = encrypt_atomic_swap(
        &mut swap_wire,
        &action_pub,
        true,
        &mq_digest,
        "T4-4 Legacy Atomic Swap",
        swap_payload,
        &mut rng,
    )
    .unwrap();
    let (dec_swap_m, dec_swap_p) =
        claim_atomic_swap(&mut Cursor::new(&swap_wire), &bob_wit).unwrap();
    assert_eq!(dec_swap_m.description, swap_manifest.description);
    assert_eq!(dec_swap_p, swap_payload);

    let impostor = FullIronwoodActionWitness::sample(4402, 100_000_000, 99_990_000, true);
    assert!(claim_atomic_swap(&mut Cursor::new(&swap_wire), &impostor).is_err());

    // Part B: PayToDecrypt with verify_groth16 = true and false
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(123u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
    let min_price = 50_000_000u64;
    let pay_auth_secret: [u8; 16] = *b"t4-4-auth-secret";
    let auth_digest =
        compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);

    let dataset = b"T4-4 legacy pay-to-decrypt dataset";
    let mut pay_wire = Vec::new();
    encrypt_pay_to_decrypt(
        &mut pay_wire,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        false,
        &auth_digest,
        "T4-4 PayToDecrypt",
        dataset,
        &mut rng,
    )
    .unwrap();

    let (pay_pub, pay_wit) =
        sample_merchant_payment(4403, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret,
    };

    let res_g16_true =
        decrypt_pay_to_decrypt(&mut Cursor::new(&pay_wire), &receipt, true, &mut rng).unwrap();
    assert_eq!(res_g16_true.plaintext, dataset);
    assert_eq!(res_g16_true.paid_zatoshis, 75_000_000);
    assert!(res_g16_true.groth16_verified);

    let res_g16_false =
        decrypt_pay_to_decrypt(&mut Cursor::new(&pay_wire), &receipt, false, &mut rng).unwrap();
    assert_eq!(res_g16_false.plaintext, dataset);
    assert!(!res_g16_false.groth16_verified);

    // Underpayment rejected
    let (low_pub, low_wit) =
        sample_merchant_payment(4404, 100_000_000, min_price - 1, merchant_gd, merchant_pkd)
            .unwrap();
    let low_receipt = PayToDecryptReceipt {
        action_public: low_pub,
        witness: low_wit,
        pay_auth_secret,
    };
    assert!(
        decrypt_pay_to_decrypt(&mut Cursor::new(&pay_wire), &low_receipt, false, &mut rng).is_err()
    );

    // Wrong merchant address rejected
    let wrong_pkd = merchant_gd * pallas::Scalar::from(999u64);
    let (wa_pub, wa_wit) =
        sample_merchant_payment(4405, 100_000_000, 75_000_000, merchant_gd, wrong_pkd).unwrap();
    let wa_receipt = PayToDecryptReceipt {
        action_public: wa_pub,
        witness: wa_wit,
        pay_auth_secret,
    };
    assert!(
        decrypt_pay_to_decrypt(&mut Cursor::new(&pay_wire), &wa_receipt, false, &mut rng).is_err()
    );

    // Wrong pay_auth_secret rejected
    let mut bad_auth = pay_auth_secret;
    bad_auth[0] ^= 0xff;
    let bad_auth_receipt = PayToDecryptReceipt {
        pay_auth_secret: bad_auth,
        ..receipt
    };
    assert!(
        decrypt_pay_to_decrypt(
            &mut Cursor::new(&pay_wire),
            &bad_auth_receipt,
            false,
            &mut rng
        )
        .is_err()
    );
}

// ===========================================================================
// TIER 5: ADVERSARIAL HARDENING & BOUNDARY REGRESSION TESTS
// ===========================================================================

#[derive(Clone)]
struct TrailingZeroCircuit {
    a: Option<Fr>,
    b: Option<Fr>,
}

impl ConstraintSynthesizer<Fr> for TrailingZeroCircuit {
    fn generate_constraints(
        self,
        cs: ark_relations::r1cs::ConstraintSystemRef<Fr>,
    ) -> Result<(), SynthesisError> {
        let a = FpVar::new_input(cs.clone(), || {
            self.a.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let b = FpVar::new_input(cs, || self.b.ok_or(SynthesisError::AssignmentMissing))?;
        let _ = &a * &a;
        let _ = &b * &b;
        Ok(())
    }
}

#[derive(Clone)]
struct FakePayCircuit {
    inputs: [Option<Fr>; 4],
}

impl ConstraintSynthesizer<Fr> for FakePayCircuit {
    fn generate_constraints(
        self,
        cs: ark_relations::r1cs::ConstraintSystemRef<Fr>,
    ) -> Result<(), SynthesisError> {
        for v in self.inputs {
            let _ = FpVar::new_input(cs.clone(), || v.ok_or(SynthesisError::AssignmentMissing))?;
        }
        Ok(())
    }
}

#[test]
fn t3_10_probe1_groth16_pairing_input_length_and_empty_ic_rejected() {
    let mut rng = StdRng::seed_from_u64(0x3010_BEEF);
    let wit = FullIronwoodActionWitness::sample(3010, 120_000_000, 90_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let (_pk, valid_pkg) =
        prove_full_ironwood_action_groth16(action_pub.clone(), &wit, true, &mut rng).unwrap();
    assert!(valid_pkg.verify().unwrap());

    // (a) Extra public input pushed
    let mut extra_pkg = valid_pkg.clone();
    extra_pkg.public_inputs.push(Fr::from(999_999u64));
    assert!(extra_pkg.verify().is_err());
    assert!(matches!(
        Groth16PairingWitness::compute(&extra_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&extra_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));
    assert!(matches!(
        compile_full_groth16_pairing_verifier(&extra_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));

    // (b) Popped trailing Fr::zero() public input
    let (tz_pk, tz_vk) = Groth16::<Bn254>::circuit_specific_setup(
        TrailingZeroCircuit { a: None, b: None },
        &mut rng,
    )
    .unwrap();
    let tz_proof = Groth16::<Bn254>::prove(
        &tz_pk,
        TrailingZeroCircuit {
            a: Some(Fr::from(7u64)),
            b: Some(Fr::zero()),
        },
        &mut rng,
    )
    .unwrap();
    let mut tz_pkg = IronwoodGroth16Package {
        action_public: action_pub,
        public_inputs: vec![Fr::from(7u64), Fr::zero()],
        proof: tz_proof,
        vk: tz_vk,
    };
    assert!(tz_pkg.verify().unwrap());
    tz_pkg.public_inputs.pop();
    assert!(tz_pkg.verify().is_err());
    assert!(matches!(
        Groth16PairingWitness::compute(&tz_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&tz_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));
    assert!(matches!(
        compile_full_groth16_pairing_verifier(&tz_pkg),
        Err(PraxisError::InvalidWitness(_))
    ));

    // (c) Empty vk.gamma_abc_g1 (must return Err, no OOB panic)
    let mut empty_ic_pkg = valid_pkg;
    empty_ic_pkg.vk.gamma_abc_g1.clear();
    empty_ic_pkg.public_inputs.clear();
    let r_gw = catch_unwind(AssertUnwindSafe(|| {
        Groth16PairingWitness::compute(&empty_ic_pkg)
    }));
    assert!(
        r_gw.is_ok(),
        "Groth16PairingWitness::compute panicked on empty IC"
    );
    assert!(matches!(r_gw.unwrap(), Err(PraxisError::InvalidWitness(_))));

    let r_fused = catch_unwind(AssertUnwindSafe(|| {
        compile_fused_groth16_pairing_verifier(&empty_ic_pkg)
    }));
    assert!(
        r_fused.is_ok(),
        "compile_fused_groth16_pairing_verifier panicked on empty IC"
    );
    assert!(matches!(
        r_fused.unwrap(),
        Err(PraxisError::InvalidWitness(_))
    ));

    let r_full = catch_unwind(AssertUnwindSafe(|| {
        compile_full_groth16_pairing_verifier(&empty_ic_pkg)
    }));
    assert!(
        r_full.is_ok(),
        "compile_full_groth16_pairing_verifier panicked on empty IC"
    );
    assert!(matches!(
        r_full.unwrap(),
        Err(PraxisError::InvalidWitness(_))
    ));
}

#[test]
fn t3_11_trustless_circuits_min_minus_1_boundaries() {
    let mut rng = StdRng::seed_from_u64(0x3011_0001);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(21u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(34u64);
    let min_price: u64 = 50_000_000;

    let (exact_pub, exact_wit) =
        sample_merchant_payment(31101, 100_000_000, min_price, merchant_gd, merchant_pkd).unwrap();
    let (_pk_p, exact_pkg, _) = prove_trustless_ironwood_pay(
        exact_pub,
        &exact_wit,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        Fr::from(11u64),
        1_000,
        Fr::from(22u64),
        Fr::from(33u64),
        &mut rng,
    )
    .expect("exact min_price must prove");
    assert!(exact_pkg.verify().unwrap());
    assert_eq!(trustless_pay_verifying_key().unwrap(), exact_pkg.vk);

    let (low_pub, low_wit) =
        sample_merchant_payment(31102, 100_000_000, min_price - 1, merchant_gd, merchant_pkd)
            .unwrap();
    assert!(
        prove_trustless_ironwood_pay(
            low_pub,
            &low_wit,
            &merchant_gd,
            &merchant_pkd,
            min_price,
            Fr::from(11u64),
            1_000,
            Fr::from(22u64),
            Fr::from(33u64),
            &mut rng,
        )
        .is_err()
    );

    // Direct R1CS boundary check on TrustlessIronwoodPayCircuit
    let addr_digest = merchant_pallas_addr_digest(&merchant_gd, &merchant_pkd);
    let rho_d = praxis_ironwood::pallas_base_to_bn254_digest(&exact_wit.rho_old);
    let psi_d = Fr::from(7u64);
    let rcm_d = Fr::from(8u64);
    let sibs = [Fr::zero(); MERKLE_DEPTH];
    let pos = [false; MERKLE_DEPTH];
    let leaf_ok = trustless_note_leaf(addr_digest, min_price, rho_d, psi_d, rcm_d);
    let root_ok = poseidon_bn254_merkle_root_32(leaf_ok, &sibs, &pos);
    let blk_ok = finalized_block_header_digest(Fr::from(11u64), 1_000, root_ok, Fr::from(22u64));

    let cs_pay_ok = ConstraintSystem::<Fr>::new_ref();
    TrustlessIronwoodPayCircuit {
        merchant_addr_digest: Some(addr_digest),
        min_price_zatoshis: Some(min_price),
        finalized_block_digest: Some(blk_ok),
        listing_domain: Some(Fr::from(33u64)),
        v_new: Some(min_price),
        rho_digest: Some(rho_d),
        psi_digest: Some(psi_d),
        rcm_digest: Some(rcm_d),
        merkle_siblings: Some(sibs),
        merkle_position_bits: Some(pos),
        prev_block_hash: Some(Fr::from(11u64)),
        block_height: Some(1_000),
        finality_qc_digest: Some(Fr::from(22u64)),
    }
    .generate_constraints(cs_pay_ok.clone())
    .unwrap();
    assert!(cs_pay_ok.is_satisfied().unwrap());

    let leaf_low = trustless_note_leaf(addr_digest, min_price - 1, rho_d, psi_d, rcm_d);
    let root_low = poseidon_bn254_merkle_root_32(leaf_low, &sibs, &pos);
    let blk_low = finalized_block_header_digest(Fr::from(11u64), 1_000, root_low, Fr::from(22u64));
    let cs_pay_low = ConstraintSystem::<Fr>::new_ref();
    let res_pay_low = TrustlessIronwoodPayCircuit {
        merchant_addr_digest: Some(addr_digest),
        min_price_zatoshis: Some(min_price),
        finalized_block_digest: Some(blk_low),
        listing_domain: Some(Fr::from(33u64)),
        v_new: Some(min_price - 1),
        rho_digest: Some(rho_d),
        psi_digest: Some(psi_d),
        rcm_digest: Some(rcm_d),
        merkle_siblings: Some(sibs),
        merkle_position_bits: Some(pos),
        prev_block_hash: Some(Fr::from(11u64)),
        block_height: Some(1_000),
        finality_qc_digest: Some(Fr::from(22u64)),
    }
    .generate_constraints(cs_pay_low.clone());
    assert!(res_pay_low.is_err() || !cs_pay_low.is_satisfied().unwrap());

    // Direct R1CS + prover boundary checks on TrustlessIronwoodSwapCircuit
    let swap_wit = FullIronwoodActionWitness::sample(31103, 100_000_000, 99_990_000, true);
    let swap_pub = swap_wit.derive_public(true, true).unwrap();
    let min_height = 2_950_000u64;
    let (_pk_s, swap_pkg, _) = prove_trustless_ironwood_swap(
        swap_pub.clone(),
        &swap_wit,
        Fr::from(44u64),
        min_height,
        min_height,
        Fr::from(55u64),
        Fr::from(66u64),
        &mut rng,
    )
    .expect("exact min_block_height must prove");
    assert!(swap_pkg.verify().unwrap());

    assert!(
        prove_trustless_ironwood_swap(
            swap_pub,
            &swap_wit,
            Fr::from(44u64),
            min_height - 1,
            min_height,
            Fr::from(55u64),
            Fr::from(66u64),
            &mut rng,
        )
        .is_err()
    );

    let nf_d = Fr::from(123u64);
    let nf_root_ok = poseidon_bn254_merkle_root_32(nf_d, &sibs, &pos);
    let swap_blk_ok =
        finalized_block_header_digest(Fr::from(44u64), min_height, nf_root_ok, Fr::from(55u64));
    let cs_swap_ok = ConstraintSystem::<Fr>::new_ref();
    TrustlessIronwoodSwapCircuit {
        expected_nf_digest: Some(nf_d),
        min_block_height: Some(min_height),
        finalized_block_digest: Some(swap_blk_ok),
        swap_terms_digest: Some(Fr::from(66u64)),
        nf_merkle_siblings: Some(sibs),
        nf_merkle_position_bits: Some(pos),
        prev_block_hash: Some(Fr::from(44u64)),
        block_height: Some(min_height),
        finality_qc_digest: Some(Fr::from(55u64)),
    }
    .generate_constraints(cs_swap_ok.clone())
    .unwrap();
    assert!(cs_swap_ok.is_satisfied().unwrap());

    let swap_blk_low =
        finalized_block_header_digest(Fr::from(44u64), min_height - 1, nf_root_ok, Fr::from(55u64));
    let cs_swap_low = ConstraintSystem::<Fr>::new_ref();
    let res_swap_low = TrustlessIronwoodSwapCircuit {
        expected_nf_digest: Some(nf_d),
        min_block_height: Some(min_height),
        finalized_block_digest: Some(swap_blk_low),
        swap_terms_digest: Some(Fr::from(66u64)),
        nf_merkle_siblings: Some(sibs),
        nf_merkle_position_bits: Some(pos),
        prev_block_hash: Some(Fr::from(44u64)),
        block_height: Some(min_height - 1),
        finality_qc_digest: Some(Fr::from(55u64)),
    }
    .generate_constraints(cs_swap_low.clone());
    assert!(res_swap_low.is_err() || !cs_swap_low.is_satisfied().unwrap());
}

#[test]
fn t4_2_forged_vk_rejected() {
    let mut rng = StdRng::seed_from_u64(0x4002_F046);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(314u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
    let min_price: u64 = 500_000;

    let mut listing_wire = Vec::new();
    let (_manifest, merchant_secret) = create_marketplace_listing(
        &mut listing_wire,
        "zcash-mainnet",
        &merchant_gd,
        &merchant_pkd,
        min_price,
        6,
        false,
        SecurityProfile::LaptopDemo,
        "PROBE3 Forged VK Test",
        b"secret-payload-must-not-unlock",
        &mut rng,
    )
    .unwrap();
    let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire)).unwrap();

    let (pay_pub, pay_wit) =
        sample_merchant_payment(4201, 1_000_000, min_price, merchant_gd, merchant_pkd).unwrap();
    let (mut forged_proof, trusted_block) = create_buyer_payment_proof(
        &inspected,
        &pay_pub,
        &pay_wit,
        3_100_000,
        3_100_006,
        Fr::from(0xCAFEu64),
        Fr::from(0xDEADu64),
        &mut rng,
    )
    .unwrap();

    let honest_inputs = forged_proof.groth16.verify().unwrap();
    assert_eq!(honest_inputs.len(), 4);

    // Forge a trivial 4-input FakePayCircuit with its own (pk, vk)
    let (fake_pk, fake_vk) =
        Groth16::<Bn254>::circuit_specific_setup(FakePayCircuit { inputs: [None; 4] }, &mut rng)
            .unwrap();
    let fake_g16 = Groth16::<Bn254>::prove(
        &fake_pk,
        FakePayCircuit {
            inputs: [
                Some(honest_inputs[0]),
                Some(honest_inputs[1]),
                Some(honest_inputs[2]),
                Some(honest_inputs[3]),
            ],
        },
        &mut rng,
    )
    .unwrap();

    forged_proof.groth16 =
        SerializedGroth16Proof::from_ark(&fake_g16, &fake_vk, &honest_inputs).unwrap();
    assert!(forged_proof.groth16.verify().is_ok());

    let err = verify_payment_and_issue_unlock(&merchant_secret, &forged_proof, &trusted_block)
        .unwrap_err();
    assert!(
        err.contains("verifying key"),
        "unexpected error message: {err}"
    );
}

#[test]
fn t4_2_finality_height_spoof_rejected() {
    let mut rng = StdRng::seed_from_u64(0x4002_F1A1);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(314u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
    let min_price: u64 = 500_000;

    let mut listing_wire = Vec::new();
    let (_manifest, merchant_secret) = create_marketplace_listing(
        &mut listing_wire,
        "zcash-mainnet",
        &merchant_gd,
        &merchant_pkd,
        min_price,
        6,
        false,
        SecurityProfile::LaptopDemo,
        "Finality Height Spoof Test",
        b"secret-payload-finality",
        &mut rng,
    )
    .unwrap();
    let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire)).unwrap();

    let (pay_pub, pay_wit) =
        sample_merchant_payment(4202, 1_000_000, min_price, merchant_gd, merchant_pkd).unwrap();

    // Only 1 confirmation (999 -> 1000 < 6 confirmations required)
    let (mut unfinal_proof, trusted_1conf) = create_buyer_payment_proof(
        &inspected,
        &pay_pub,
        &pay_wit,
        999,
        1_000,
        Fr::from(0x1111u64),
        Fr::from(0x2222u64),
        &mut rng,
    )
    .unwrap();
    assert!(
        verify_payment_and_issue_unlock(&merchant_secret, &unfinal_proof, &trusted_1conf).is_err()
    );

    // Spoof tx_block_height in buyer_proof to pretend 6 confirmations
    unfinal_proof.tx_block_height = 994;
    assert!(
        verify_payment_and_issue_unlock(&merchant_secret, &unfinal_proof, &trusted_1conf).is_err()
    );

    // Also test mismatched finalized_block_height on an otherwise 6-confirmation proof
    let (mut valid_proof, trusted_6conf) = create_buyer_payment_proof(
        &inspected,
        &pay_pub,
        &pay_wit,
        1_000,
        1_006,
        Fr::from(0x3333u64),
        Fr::from(0x4444u64),
        &mut rng,
    )
    .unwrap();
    assert!(
        verify_payment_and_issue_unlock(&merchant_secret, &valid_proof, &trusted_6conf).is_ok()
    );
    valid_proof.finalized_block_height = 1_005;
    assert!(
        verify_payment_and_issue_unlock(&merchant_secret, &valid_proof, &trusted_6conf).is_err()
    );
}
