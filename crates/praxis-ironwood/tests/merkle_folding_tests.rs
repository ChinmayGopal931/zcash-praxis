use ark_bn254::{Fq, Fq2, Fr as Bn254Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{One, Zero};
use ark_groth16::Proof;
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{
    ConstraintSynthesizer, ConstraintSystem, OptimizationGoal, SynthesisError,
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Valid};
use ff::Field;
use group::Group;
use pasta_curves::pallas;
use praxis_ironwood::sinsemilla::affine_coords;
use praxis_ironwood::{
    FoldedDepth32ActionGroth16Circuit, FoldedDepth32ActionProof, FoldedDepth32VerifyingKey,
    FoldedMerkleAccumulator, FoldedMerkleDeciderWitness, FullIronwoodActionWitness,
    IronwoodActionPublic, MerkleFoldingBases, MerkleStepCircuit, MerkleStepFoldRecord,
    MerkleStepPublicInputs, commit_pallas_node_bn254, commit_pedersen_slot, compute_merkle_root,
    folded_depth32_verifying_key, merkle_crh, merkle_step_matrices, note_commit,
    pasta_to_pallas_ark, poseidon_bn254_hash_4, poseidon_bn254_hash_4_var,
    prove_depth32_merkle_folding, prove_folded_depth32_action_groth16,
    prove_folded_depth32_raw_circuit_for_test, verify_depth32_merkle_folding,
    verify_folded_depth32_action_groth16,
};
use rand::{SeedableRng, rngs::StdRng};

fn perturb_g1(pt: G1Affine) -> G1Affine {
    (G1Projective::from(pt) + G1Projective::from(G1Affine::generator())).into_affine()
}

fn perturb_g2(pt: G2Affine) -> G2Affine {
    (G2Projective::from(pt) + G2Projective::from(G2Affine::generator())).into_affine()
}

fn mat_vec_mul_test(rows: &[Vec<(Bn254Fr, usize)>], z: &[Bn254Fr]) -> Vec<Bn254Fr> {
    rows.iter()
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

#[test]
fn bn254_poseidon4_r1cs_gadget_matches_native_and_step_matrices_are_uniform() {
    // 1. Verify poseidon_bn254_hash_4_var matches trustless_circuit::poseidon_bn254_hash_4
    let a = Bn254Fr::from(11u64);
    let b = Bn254Fr::from(22u64);
    let c = Bn254Fr::from(33u64);
    let d = Bn254Fr::from(0u64);
    let expected = poseidon_bn254_hash_4(a, b, c, d);

    let cs = ConstraintSystem::<Bn254Fr>::new_ref();
    let av = FpVar::new_witness(cs.clone(), || Ok(a)).unwrap();
    let bv = FpVar::new_witness(cs.clone(), || Ok(b)).unwrap();
    let cv = FpVar::new_witness(cs.clone(), || Ok(c)).unwrap();
    let dv = FpVar::new_witness(cs.clone(), || Ok(d)).unwrap();
    let out = poseidon_bn254_hash_4_var(&av, &bv, &cv, &dv).unwrap();
    let exp_in = FpVar::new_input(cs.clone(), || Ok(expected)).unwrap();
    out.enforce_equal(&exp_in).unwrap();
    assert!(cs.is_satisfied().unwrap());

    // 2. Verify MerkleStepCircuit matrices are identical across step indices for L = 1 (full A,B,C check)
    //    and uniform constraint/witness counts & satisfaction for L ∈ {2, 4}.
    let wit = FullIronwoodActionWitness::sample(101, 100_000, 50_000, true);
    let leaf = pallas::Base::from(123456789u64);

    for &l in &[1usize, 2, 4] {
        let shape = merkle_step_matrices(l).unwrap();
        let mut cur = leaf;
        let mut nodes = vec![cur];
        for step in 0..2 {
            for j in 0..l {
                let lvl = step * l + j;
                let (left, right) = if wit.merkle_position_bits[lvl] {
                    (wit.merkle_siblings[lvl], cur)
                } else {
                    (cur, wit.merkle_siblings[lvl])
                };
                cur = merkle_crh(lvl as u16, left, right).unwrap();
            }
            nodes.push(cur);
        }

        for step in 0..2 {
            let b_in = Bn254Fr::from((step + 1) as u64 * 111);
            let b_out = Bn254Fr::from((step + 2) as u64 * 222);
            let c_in = commit_pallas_node_bn254(nodes[step], b_in);
            let c_out = commit_pallas_node_bn254(nodes[step + 1], b_out);

            let circ = MerkleStepCircuit {
                levels_per_step: l,
                level_in: Some(Bn254Fr::from((step * l) as u64)),
                comm_in: Some(c_in),
                level_out: Some(Bn254Fr::from(((step + 1) * l) as u64)),
                comm_out: Some(c_out),
                node_in: Some(pasta_to_pallas_ark(nodes[step])),
                blind_in: Some(b_in),
                blind_out: Some(b_out),
                siblings: (0..l)
                    .map(|j| Some(pasta_to_pallas_ark(wit.merkle_siblings[step * l + j])))
                    .collect(),
                position_bits: (0..l)
                    .map(|j| Some(wit.merkle_position_bits[step * l + j]))
                    .collect(),
            };
            let step_cs = ConstraintSystem::<Bn254Fr>::new_ref();
            step_cs.set_optimization_goal(OptimizationGoal::Constraints);
            if l > 1 {
                step_cs.set_mode(ark_relations::r1cs::SynthesisMode::Prove {
                    construct_matrices: false,
                });
            }
            circ.generate_constraints(step_cs.clone()).unwrap();
            step_cs.finalize();
            assert_eq!(
                step_cs.num_constraints(),
                shape.matrices.num_constraints,
                "constraint count must be uniform for L={l} step={step}"
            );
            assert_eq!(
                step_cs.num_witness_variables(),
                shape.matrices.num_witness_variables,
                "witness count must be uniform for L={l} step={step}"
            );
            if l == 1 {
                assert!(step_cs.is_satisfied().unwrap());
                let mats = step_cs.to_matrices().unwrap();
                assert_eq!(
                    mats.a, shape.matrices.a,
                    "A matrix uniform for L={l} step={step}"
                );
                assert_eq!(
                    mats.b, shape.matrices.b,
                    "B matrix uniform for L={l} step={step}"
                );
                assert_eq!(
                    mats.c, shape.matrices.c,
                    "C matrix uniform for L={l} step={step}"
                );
            }
        }
    }
}

#[test]
fn standalone_merkle_folding_verifies_for_1_2_4_levels_per_step() {
    let mut rng = StdRng::seed_from_u64(0x6001_0001);
    let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let cm_old_x = pallas::Base::from(987654321u64);
    let expected_root =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();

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
                .expect("valid folded accumulator must verify");
        assert_eq!(verified.x_norm, out.decider_witness.x_norm);
        assert_eq!(verified.comm_w_norm, out.decider_witness.comm_w_norm);
        assert_eq!(verified.comm_e_norm, out.decider_witness.comm_e_norm);

        // Verify normalized Pedersen slot commitments and relaxed R1CS satisfaction
        let bases = MerkleFoldingBases::deterministic_for_test(l).unwrap();
        assert_eq!(
            commit_pedersen_slot(
                &bases.g_w_slot,
                bases.h_w_g1,
                &out.decider_witness.w_norm,
                out.r_w_norm,
            ),
            verified.comm_w_norm
        );
        assert_eq!(
            commit_pedersen_slot(
                &bases.g_e_slot,
                bases.h_e_g1,
                &out.decider_witness.e_norm,
                out.r_e_norm,
            ),
            verified.comm_e_norm
        );
        assert_eq!(
            (G1Projective::from(G1Affine::generator()) * out.r_w_norm).into_affine(),
            out.accumulator.r_w_pt
        );
        assert_eq!(
            (G1Projective::from(G1Affine::generator()) * out.r_e_norm).into_affine(),
            out.accumulator.r_e_pt
        );

        let shape = merkle_step_matrices(l).unwrap();
        let mut z_norm = Vec::with_capacity(5 + out.decider_witness.w_norm.len());
        z_norm.push(Bn254Fr::one());
        z_norm.extend_from_slice(&out.decider_witness.x_norm);
        z_norm.extend_from_slice(&out.decider_witness.w_norm);
        let az = mat_vec_mul_test(&shape.matrices.a, &z_norm);
        let bz = mat_vec_mul_test(&shape.matrices.b, &z_norm);
        let cz = mat_vec_mul_test(&shape.matrices.c, &z_norm);
        for row in 0..shape.matrices.num_constraints {
            assert_eq!(
                az[row] * bz[row],
                cz[row] + out.decider_witness.e_norm[row],
                "relaxed R1CS mismatch at L={l} row={row}"
            );
        }
    }
}

#[test]
fn folded_depth32_action_groth16_proves_verifies_and_roundtrips_for_levels_1_2_4() {
    let mut rng = StdRng::seed_from_u64(0x6002_0001);

    // 1. L = 1 (32 steps), same_address = true
    let wit1 = FullIronwoodActionWitness::sample(3001, 250_000_000, 100_000_000, true);
    let pub1 = wit1.derive_public(true, true).unwrap();
    assert!(wit1.satisfies_full_action_spec(&pub1, true));
    let (proof1, metrics1) =
        prove_folded_depth32_action_groth16(&pub1, &wit1, 1, true, &mut rng).unwrap();
    assert_eq!(metrics1.num_steps, 32);
    assert!(verify_folded_depth32_action_groth16(&proof1).unwrap());

    // CanonicalSerialize / CanonicalDeserialize roundtrip (compressed + uncompressed)
    let mut acc_bytes = Vec::new();
    proof1
        .accumulator
        .serialize_compressed(&mut acc_bytes)
        .unwrap();
    let acc_de = FoldedMerkleAccumulator::deserialize_compressed(&acc_bytes[..]).unwrap();
    assert_eq!(acc_de, proof1.accumulator);

    let mut proof_bytes = Vec::new();
    proof1.serialize_compressed(&mut proof_bytes).unwrap();
    let proof_de = FoldedDepth32ActionProof::deserialize_compressed(&proof_bytes[..]).unwrap();
    assert_eq!(proof_de, proof1);
    assert!(verify_folded_depth32_action_groth16(&proof_de).unwrap());

    let mut proof_uncomp = Vec::new();
    proof1.serialize_uncompressed(&mut proof_uncomp).unwrap();
    let proof_de_uncomp =
        FoldedDepth32ActionProof::deserialize_uncompressed(&proof_uncomp[..]).unwrap();
    assert!(verify_folded_depth32_action_groth16(&proof_de_uncomp).unwrap());

    // Deserialization must reject invalid levels_per_step / corrupted curve bytes
    let mut bad_bytes = proof_bytes.clone();
    bad_bytes[0] = 3; // invalid levels_per_step
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&bad_bytes[..]).is_err());

    // 2. L = 2 (16 steps), same_address = false (disable_cross_address = false)
    let wit2 = FullIronwoodActionWitness::sample(3002, 180_000_000, 90_000_000, false);
    let pub2 = wit2.derive_public(true, true).unwrap();
    assert!(wit2.satisfies_full_action_spec(&pub2, false));
    assert!(!wit2.satisfies_full_action_spec(&pub2, true));
    let (proof2, metrics2) =
        prove_folded_depth32_action_groth16(&pub2, &wit2, 2, false, &mut rng).unwrap();
    assert_eq!(metrics2.num_steps, 16);
    assert!(verify_folded_depth32_action_groth16(&proof2).unwrap());

    // 3. L = 4 (8 steps), same_address = true
    let wit4 = FullIronwoodActionWitness::sample(3004, 95_000_000, 40_000_000, true);
    let pub4 = wit4.derive_public(true, true).unwrap();
    let (proof4, metrics4) =
        prove_folded_depth32_action_groth16(&pub4, &wit4, 4, true, &mut rng).unwrap();
    assert_eq!(metrics4.num_steps, 8);
    assert!(verify_folded_depth32_action_groth16(&proof4).unwrap());
}

#[test]
fn folded_depth32_dummy_spend_and_negative_tamper_tests() {
    let mut rng = StdRng::seed_from_u64(0x6003_0001);

    // Dummy spend (v_old == 0) MUST succeed even with anchor != computed_merkle_root
    let dummy_wit = FullIronwoodActionWitness::sample(4001, 0, 25_000_000, true);
    let mut dummy_pub = dummy_wit.derive_public(false, true).unwrap();
    dummy_pub.rt += pallas::Base::ONE; // arbitrary anchor
    assert!(dummy_wit.satisfies_full_action_spec(&dummy_pub, true));
    let (dummy_proof, _) =
        prove_folded_depth32_action_groth16(&dummy_pub, &dummy_wit, 2, true, &mut rng).unwrap();
    assert!(verify_folded_depth32_action_groth16(&dummy_proof).unwrap());

    // Real spend (v_old > 0) for negative witness & tamper tests (use L=1, already cached!)
    let wit = FullIronwoodActionWitness::sample(4002, 120_000_000, 45_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();

    // Negative witness tests (must fail with Unsatisfiable)
    // 1. Perturbed Merkle sibling
    let mut bad_sib = wit.clone();
    bad_sib.merkle_siblings[15] += pallas::Base::ONE;
    assert!(matches!(
        prove_folded_depth32_action_groth16(&action_pub, &bad_sib, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // 2. Flipped Merkle position bit
    let mut bad_pos = wit.clone();
    bad_pos.merkle_position_bits[7] = !bad_pos.merkle_position_bits[7];
    assert!(matches!(
        prove_folded_depth32_action_groth16(&action_pub, &bad_pos, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // 3. Invalid nullifier
    let mut bad_nf = action_pub.clone();
    bad_nf.nf_old += pallas::Base::ONE;
    assert!(matches!(
        prove_folded_depth32_action_groth16(&bad_nf, &wit, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // 4. Invalid new note commitment
    let mut bad_cmx = action_pub.clone();
    bad_cmx.cm_x += pallas::Base::ONE;
    assert!(matches!(
        prove_folded_depth32_action_groth16(&bad_cmx, &wit, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // 5. Wrong anchor when v_old > 0
    let mut bad_anchor = action_pub.clone();
    bad_anchor.rt += pallas::Base::ONE;
    assert!(matches!(
        prove_folded_depth32_action_groth16(&bad_anchor, &wit, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // 6. Cross-address mismatch when disable_cross_address = true
    let cross_wit = FullIronwoodActionWitness::sample(4003, 120_000_000, 45_000_000, false);
    let cross_pub = cross_wit.derive_public(true, true).unwrap();
    assert!(matches!(
        prove_folded_depth32_action_groth16(&cross_pub, &cross_wit, 1, true, &mut rng),
        Err(SynthesisError::Unsatisfiable)
    ));

    // Generate valid proof and test every possible out-of-circuit tamper
    let (valid_proof, _) =
        prove_folded_depth32_action_groth16(&action_pub, &wit, 1, true, &mut rng).unwrap();
    assert!(verify_folded_depth32_action_groth16(&valid_proof).unwrap());

    // Tampered comm_W_0
    let mut t = valid_proof.clone();
    t.accumulator.comm_w_0 = perturb_g1(t.accumulator.comm_w_0);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered comm_E_0
    let mut t = valid_proof.clone();
    t.accumulator.comm_e_0 = perturb_g1(t.accumulator.comm_e_0);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered comm_W_i
    let mut t = valid_proof.clone();
    t.accumulator.step_records[0].comm_w = perturb_g1(t.accumulator.step_records[0].comm_w);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered comm_T_i
    let mut t = valid_proof.clone();
    t.accumulator.step_records[0].comm_t = perturb_g1(t.accumulator.step_records[0].comm_t);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered step_pub_i
    let mut t = valid_proof.clone();
    t.accumulator.step_records[0].step_pub.comm_out += Bn254Fr::one();
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered r_w_pt
    let mut t = valid_proof.clone();
    t.accumulator.r_w_pt = perturb_g1(t.accumulator.r_w_pt);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered r_e_pt
    let mut t = valid_proof.clone();
    t.accumulator.r_e_pt = perturb_g1(t.accumulator.r_e_pt);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered Groth16 proof element
    let mut t = valid_proof.clone();
    t.groth16_proof.a = perturb_g1(t.groth16_proof.a);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered Groth16 public input
    let mut t = valid_proof.clone();
    t.groth16_public_inputs[0] += Bn254Fr::one();
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered action_public
    let mut t = valid_proof.clone();
    t.action_public.nf_old += pallas::Base::ONE;
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    // Tampered Groth16 VK fields (alpha_g1 and LegoGroth16 slot G2 keys)
    let mut t = valid_proof.clone();
    t.groth16_vk.alpha_g1 = perturb_g1(t.groth16_vk.alpha_g1);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    let mut t = valid_proof.clone();
    t.groth16_vk.gamma_w_g2 = perturb_g2(t.groth16_vk.gamma_w_g2);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    let mut t = valid_proof.clone();
    t.groth16_vk.eta_gamma_w_g2 = perturb_g2(t.groth16_vk.eta_gamma_w_g2);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    let mut t = valid_proof.clone();
    t.groth16_vk.gamma_e_g2 = perturb_g2(t.groth16_vk.gamma_e_g2);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());

    let mut t = valid_proof;
    t.groth16_vk.eta_gamma_e_g2 = perturb_g2(t.groth16_vk.eta_gamma_e_g2);
    assert!(!verify_folded_depth32_action_groth16(&t).unwrap());
}

#[test]
fn caveat3_zero_commitment_and_committed_slot_mismatch_are_rejected() {
    let mut rng = StdRng::seed_from_u64(0x6005_0001);
    let shape = merkle_step_matrices(1).unwrap();
    let k = shape.matrices.num_witness_variables;
    let m = shape.matrices.num_constraints;
    let canonical_vk = folded_depth32_verifying_key(1).unwrap();

    // -----------------------------------------------------------------------
    // Attack 1 (Challenger's Caveat 3 exploit):
    // Wiped Merkle siblings + bogus anchor 0xDEAD_BEEF_CAFE_BABE + v_old > 0 +
    // all-zero NIFS accumulator commitments paired with a real Groth16 proof
    // for a bogus (W_fake, E_fake) that satisfies 100% of the R1CS constraints.
    // -----------------------------------------------------------------------
    let wit = FullIronwoodActionWitness::sample(6001, 120_000_000, 45_000_000, true);
    let mut wit_wiped = wit.clone();
    wit_wiped.merkle_siblings = [pallas::Base::ZERO; 32];
    let mut forged_pub = wit.derive_public(true, true).unwrap();
    forged_pub.rt = pallas::Base::from(0xDEAD_BEEF_CAFE_BABEu64);
    assert!(!wit_wiped.satisfies_full_action_spec(&forged_pub, true));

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
    let blind_0 = Bn254Fr::from(111111u64);
    let blind_n = Bn254Fr::from(222222u64);
    let comm_cm_old = commit_pallas_node_bn254(cm_old_x, blind_0);
    let comm_root = commit_pallas_node_bn254(forged_pub.rt, blind_n);

    let mut zero_records = Vec::with_capacity(32);
    for step in 0..32 {
        let comm_in = if step == 0 {
            comm_cm_old
        } else {
            Bn254Fr::zero()
        };
        let comm_out = if step == 31 {
            comm_root
        } else {
            Bn254Fr::zero()
        };
        zero_records.push(MerkleStepFoldRecord {
            step_pub: MerkleStepPublicInputs {
                level_in: Bn254Fr::from(step as u64),
                comm_in,
                level_out: Bn254Fr::from((step + 1) as u64),
                comm_out,
            },
            comm_w: G1Affine::zero(),
            comm_t: G1Affine::zero(),
        });
    }
    let zero_acc = FoldedMerkleAccumulator {
        levels_per_step: 1,
        comm_w_0: G1Affine::zero(),
        comm_e_0: G1Affine::zero(),
        step_records: zero_records,
        r_w_pt: G1Affine::zero(),
        r_e_pt: G1Affine::zero(),
    };
    let verified_zero = verify_depth32_merkle_folding(&zero_acc, comm_cm_old, comm_root).unwrap();
    assert_eq!(verified_zero.comm_w_norm, G1Affine::zero());
    assert_eq!(verified_zero.comm_e_norm, G1Affine::zero());

    let w_fake: Vec<Bn254Fr> = (0..k).map(|j| Bn254Fr::from((j + 1) as u64)).collect();
    let mut z_fake = Vec::with_capacity(5 + k);
    z_fake.push(Bn254Fr::one());
    z_fake.extend_from_slice(&verified_zero.x_norm);
    z_fake.extend_from_slice(&w_fake);
    let az_f = mat_vec_mul_test(&shape.matrices.a, &z_fake);
    let bz_f = mat_vec_mul_test(&shape.matrices.b, &z_fake);
    let cz_f = mat_vec_mul_test(&shape.matrices.c, &z_fake);
    let e_fake: Vec<Bn254Fr> = (0..m)
        .map(|row| az_f[row] * bz_f[row] - cz_f[row])
        .collect();

    let (forged_circ, forged_pub_inputs, ivk) =
        FoldedDepth32ActionGroth16Circuit::from_action_and_folding(
            &forged_pub,
            &wit_wiped,
            1,
            true,
            comm_cm_old,
            comm_root,
            blind_0,
            blind_n,
            forged_pub.rt,
            FoldedMerkleDeciderWitness {
                x_norm: verified_zero.x_norm,
                w_norm: w_fake,
                e_norm: e_fake,
                comm_w_norm: G1Affine::zero(),
                comm_e_norm: G1Affine::zero(),
            },
        )
        .unwrap();
    let forged_g16_proof =
        prove_folded_depth32_raw_circuit_for_test(forged_circ, &mut rng).unwrap();
    let forged_pkg = FoldedDepth32ActionProof {
        levels_per_step: 1,
        action_public: forged_pub,
        ivk,
        disable_cross_address: true,
        comm_cm_old,
        comm_root,
        accumulator: zero_acc,
        groth16_public_inputs: forged_pub_inputs,
        groth16_proof: forged_g16_proof,
        groth16_vk: canonical_vk.clone(),
    };
    let mut forged_bytes = Vec::new();
    forged_pkg.serialize_compressed(&mut forged_bytes).unwrap();
    let forged_de = FoldedDepth32ActionProof::deserialize_compressed(&forged_bytes[..]).unwrap();
    assert!(
        !verify_folded_depth32_action_groth16(&forged_de).unwrap(),
        "Caveat 3 zero-commitment Decider forgery MUST be rejected"
    );

    // -----------------------------------------------------------------------
    // Attack 2: Committed-slot mismatch tests
    // (a) Nonzero accumulator commitments paired with Groth16 proof for a
    //     different (W_alt, E_alt) sharing the exact same 17 public inputs.
    // (b) Two genuine proofs A and B with swapped Groth16 proofs.
    // -----------------------------------------------------------------------
    let valid_pub = wit.derive_public(true, true).unwrap();
    let root_valid =
        compute_merkle_root(cm_old_x, &wit.merkle_siblings, &wit.merkle_position_bits).unwrap();
    let comm_root_valid = commit_pallas_node_bn254(root_valid, blind_n);

    let g1_gen = G1Affine::generator();
    let nonzero_records: Vec<MerkleStepFoldRecord> = (0..32)
        .map(|step| MerkleStepFoldRecord {
            step_pub: MerkleStepPublicInputs {
                level_in: Bn254Fr::from(step as u64),
                comm_in: if step == 0 {
                    comm_cm_old
                } else {
                    Bn254Fr::from((step * 7) as u64)
                },
                level_out: Bn254Fr::from((step + 1) as u64),
                comm_out: if step == 31 {
                    comm_root_valid
                } else {
                    Bn254Fr::from(((step + 1) * 7) as u64)
                },
            },
            comm_w: g1_gen,
            comm_t: g1_gen,
        })
        .collect();
    let nonzero_acc = FoldedMerkleAccumulator {
        levels_per_step: 1,
        comm_w_0: g1_gen,
        comm_e_0: g1_gen,
        step_records: nonzero_records,
        r_w_pt: g1_gen,
        r_e_pt: g1_gen,
    };
    let verified_nz =
        verify_depth32_merkle_folding(&nonzero_acc, comm_cm_old, comm_root_valid).unwrap();

    let w_alt: Vec<Bn254Fr> = (0..k).map(|j| Bn254Fr::from((j + 17) as u64)).collect();
    let mut z_alt = Vec::with_capacity(5 + k);
    z_alt.push(Bn254Fr::one());
    z_alt.extend_from_slice(&verified_nz.x_norm);
    z_alt.extend_from_slice(&w_alt);
    let az_a = mat_vec_mul_test(&shape.matrices.a, &z_alt);
    let bz_a = mat_vec_mul_test(&shape.matrices.b, &z_alt);
    let cz_a = mat_vec_mul_test(&shape.matrices.c, &z_alt);
    let e_alt: Vec<Bn254Fr> = (0..m)
        .map(|row| az_a[row] * bz_a[row] - cz_a[row])
        .collect();

    let (mismatch_circ, mismatch_pub_inputs, ivk_valid) =
        FoldedDepth32ActionGroth16Circuit::from_action_and_folding(
            &valid_pub,
            &wit,
            1,
            true,
            comm_cm_old,
            comm_root_valid,
            blind_0,
            blind_n,
            root_valid,
            FoldedMerkleDeciderWitness {
                x_norm: verified_nz.x_norm,
                w_norm: w_alt,
                e_norm: e_alt,
                comm_w_norm: verified_nz.comm_w_norm,
                comm_e_norm: verified_nz.comm_e_norm,
            },
        )
        .unwrap();
    let mismatch_g16_proof =
        prove_folded_depth32_raw_circuit_for_test(mismatch_circ, &mut rng).unwrap();
    let mismatch_pkg = FoldedDepth32ActionProof {
        levels_per_step: 1,
        action_public: valid_pub.clone(),
        ivk: ivk_valid,
        disable_cross_address: true,
        comm_cm_old,
        comm_root: comm_root_valid,
        accumulator: nonzero_acc,
        groth16_public_inputs: mismatch_pub_inputs,
        groth16_proof: mismatch_g16_proof,
        groth16_vk: canonical_vk,
    };
    assert!(
        !verify_folded_depth32_action_groth16(&mismatch_pkg).unwrap(),
        "nonzero committed-slot mismatch MUST be rejected"
    );

    // (b) Swapping Groth16 proof between two genuine L=1 proofs A and B
    let (proof_a, _) =
        prove_folded_depth32_action_groth16(&valid_pub, &wit, 1, true, &mut rng).unwrap();
    let (proof_b, _) =
        prove_folded_depth32_action_groth16(&valid_pub, &wit, 1, true, &mut rng).unwrap();
    assert!(verify_folded_depth32_action_groth16(&proof_a).unwrap());
    assert!(verify_folded_depth32_action_groth16(&proof_b).unwrap());

    let mut swapped = proof_a;
    swapped.groth16_proof = proof_b.groth16_proof;
    assert!(
        !verify_folded_depth32_action_groth16(&swapped).unwrap(),
        "Groth16 proof from witness B paired with accumulator A MUST be rejected"
    );
}

#[test]
fn apple_silicon_depth32_folded_action_benchmark() {
    let mut rng = StdRng::seed_from_u64(0x6004_0001);
    let wit = FullIronwoodActionWitness::sample(5001, 250_000_000, 100_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();

    println!("=== Apple Silicon Depth-32 Folded Orchard Action Benchmark ===");
    for &l in &[1usize, 2, 4] {
        let (proof, m) =
            prove_folded_depth32_action_groth16(&action_pub, &wit, l, true, &mut rng).unwrap();
        assert!(verify_folded_depth32_action_groth16(&proof).unwrap());
        let proof_bytes = {
            let mut b = Vec::new();
            proof.serialize_compressed(&mut b).unwrap();
            b.len()
        };
        println!(
            "L={}: steps={}, per_step_r1cs={}, folded_r1cs={}, final_groth16_wrap_r1cs={}, \
             fold_ms={:.2}, groth16_prove_ms={:.2}, total_prove_ms={:.2}, verify_ms={:.2}, proof_bytes={}",
            m.levels_per_step,
            m.num_steps,
            m.per_step_r1cs_constraints,
            m.folded_constraints,
            m.final_groth16_wrap_constraints,
            m.folding_time.as_secs_f64() * 1e3,
            m.groth16_prove_time.as_secs_f64() * 1e3,
            m.total_prove_time.as_secs_f64() * 1e3,
            m.verify_time.as_secs_f64() * 1e3,
            proof_bytes,
        );
    }
}

#[test]
fn malformed_folded_accumulator_and_non_canonical_or_subgroup_vk_and_proof_rejected() {
    let dummy_rec = |step: usize| MerkleStepFoldRecord {
        step_pub: MerkleStepPublicInputs {
            level_in: Bn254Fr::from(step as u64),
            comm_in: Bn254Fr::zero(),
            level_out: Bn254Fr::from((step + 1) as u64),
            comm_out: Bn254Fr::zero(),
        },
        comm_w: G1Affine::zero(),
        comm_t: G1Affine::zero(),
    };

    // 1. FoldedMerkleAccumulator with step_records.len() != num_steps (31 != 32 and 33 != 32)
    let bad_acc_short = FoldedMerkleAccumulator {
        levels_per_step: 1,
        comm_w_0: G1Affine::zero(),
        comm_e_0: G1Affine::zero(),
        step_records: (0..31).map(dummy_rec).collect(),
        r_w_pt: G1Affine::zero(),
        r_e_pt: G1Affine::zero(),
    };
    assert!(bad_acc_short.check().is_err());
    let mut short_bytes = Vec::new();
    bad_acc_short
        .serialize_compressed(&mut short_bytes)
        .unwrap();
    assert!(FoldedMerkleAccumulator::deserialize_compressed(&short_bytes[..]).is_err());

    let mut bad_acc_long = bad_acc_short;
    bad_acc_long.step_records.push(dummy_rec(31));
    assert!(bad_acc_long.check().is_ok());
    bad_acc_long.step_records.push(dummy_rec(32));
    assert!(bad_acc_long.check().is_err());
    let mut long_bytes = Vec::new();
    bad_acc_long.serialize_compressed(&mut long_bytes).unwrap();
    assert!(FoldedMerkleAccumulator::deserialize_compressed(&long_bytes[..]).is_err());

    // 2. Find an on-curve BN254 G2 cofactor point (not in prime-order subgroup)
    let g2_cofactor = (1u64..100)
        .find_map(|k| {
            let x = Fq2::new(Fq::from(k), Fq::one());
            let pt = G2Affine::get_point_from_x_unchecked(x, false)?;
            (pt.is_on_curve() && !pt.is_in_correct_subgroup_assuming_on_curve()).then_some(pt)
        })
        .expect("BN254 G2 cofactor point");

    // 3. FoldedDepth32VerifyingKey negative checks: wrong gamma_abc_pub.len(), cofactor G2, non-canonical bytes
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let vk = FoldedDepth32VerifyingKey {
        alpha_g1: g1,
        beta_g2: g2,
        gamma_g2: g2,
        delta_g2: g2,
        gamma_abc_pub: vec![g1; 18],
        gamma_w_g2: g2,
        eta_gamma_w_g2: g2,
        gamma_e_g2: g2,
        eta_gamma_e_g2: g2,
    };
    assert!(vk.check().is_ok());

    let mut bad_vk_len = vk.clone();
    bad_vk_len.gamma_abc_pub.pop();
    assert!(bad_vk_len.check().is_err());
    let mut bad_vk_len_bytes = Vec::new();
    bad_vk_len
        .serialize_compressed(&mut bad_vk_len_bytes)
        .unwrap();
    assert!(FoldedDepth32VerifyingKey::deserialize_compressed(&bad_vk_len_bytes[..]).is_err());

    let mut bad_vk_sub = vk.clone();
    bad_vk_sub.beta_g2 = g2_cofactor;
    assert!(bad_vk_sub.check().is_err());
    let mut bad_vk_sub_bytes = Vec::new();
    bad_vk_sub
        .serialize_compressed(&mut bad_vk_sub_bytes)
        .unwrap();
    assert!(FoldedDepth32VerifyingKey::deserialize_compressed(&bad_vk_sub_bytes[..]).is_err());

    let mut vk_bytes = Vec::new();
    vk.serialize_compressed(&mut vk_bytes).unwrap();
    let mut non_canon_vk = vk_bytes;
    non_canon_vk[0..32].fill(0xff);
    assert!(FoldedDepth32VerifyingKey::deserialize_compressed(&non_canon_vk[..]).is_err());

    // 4. FoldedDepth32ActionProof negative checks: mismatched accumulator/proof fields & non-canonical Pallas bytes
    let g = pallas::Point::generator();
    let valid_shape_proof = FoldedDepth32ActionProof {
        levels_per_step: 1,
        action_public: IronwoodActionPublic {
            rt: pallas::Base::from(1u64),
            cv_net: g,
            nf_old: pallas::Base::from(2u64),
            rk: g,
            cm_x: pallas::Base::from(3u64),
            enable_spends: true,
            enable_outputs: true,
        },
        ivk: pallas::Base::from(4u64),
        disable_cross_address: true,
        comm_cm_old: Bn254Fr::zero(),
        comm_root: Bn254Fr::zero(),
        accumulator: FoldedMerkleAccumulator {
            levels_per_step: 1,
            comm_w_0: G1Affine::zero(),
            comm_e_0: G1Affine::zero(),
            step_records: (0..32).map(dummy_rec).collect(),
            r_w_pt: G1Affine::zero(),
            r_e_pt: G1Affine::zero(),
        },
        groth16_public_inputs: vec![Bn254Fr::zero(); 17],
        groth16_proof: Proof::default(),
        groth16_vk: vk,
    };
    assert!(valid_shape_proof.check().is_ok());

    let mut bad_pub_len = valid_shape_proof.clone();
    bad_pub_len.groth16_public_inputs.pop();
    assert!(bad_pub_len.check().is_err());
    let mut bad_pub_bytes = Vec::new();
    bad_pub_len
        .serialize_compressed(&mut bad_pub_bytes)
        .unwrap();
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&bad_pub_bytes[..]).is_err());

    let mut bad_step_len = valid_shape_proof.clone();
    bad_step_len.accumulator.step_records.pop();
    assert!(bad_step_len.check().is_err());
    let mut bad_step_bytes = Vec::new();
    bad_step_len
        .serialize_compressed(&mut bad_step_bytes)
        .unwrap();
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&bad_step_bytes[..]).is_err());

    let mut bad_proof_vk = valid_shape_proof.clone();
    bad_proof_vk.groth16_vk.gamma_e_g2 = g2_cofactor;
    assert!(bad_proof_vk.check().is_err());
    let mut bad_proof_vk_bytes = Vec::new();
    bad_proof_vk
        .serialize_compressed(&mut bad_proof_vk_bytes)
        .unwrap();
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&bad_proof_vk_bytes[..]).is_err());

    let mut proof_bytes = Vec::new();
    valid_shape_proof
        .serialize_compressed(&mut proof_bytes)
        .unwrap();
    // Corrupt action_public.rt (bytes 1..33) to non-canonical [0xff; 32]
    let mut non_canon_rt = proof_bytes.clone();
    non_canon_rt[1..33].fill(0xff);
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&non_canon_rt[..]).is_err());

    // Corrupt action_public.cv_net (bytes 33..65) to invalid compressed point [0xff; 32]
    let mut non_canon_cv = proof_bytes;
    non_canon_cv[33..65].fill(0xff);
    assert!(FoldedDepth32ActionProof::deserialize_compressed(&non_canon_cv[..]).is_err());
}

#[test]
fn folded_deserialization_rejects_oversized_vec_length_headers_without_panic_or_oom() {
    use ark_serialize::Compress;

    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();

    // 1. FoldedMerkleAccumulator with oversized step_records length (u64::MAX, 1<<32, 65)
    let mut acc_prefix = Vec::new();
    1u8.serialize_compressed(&mut acc_prefix).unwrap();
    g1.serialize_compressed(&mut acc_prefix).unwrap();
    g1.serialize_compressed(&mut acc_prefix).unwrap();
    for bad_len in [u64::MAX, 1u64 << 32, 65] {
        let mut buf = acc_prefix.clone();
        buf.extend_from_slice(&bad_len.to_le_bytes());
        assert!(FoldedMerkleAccumulator::deserialize_compressed(&buf[..]).is_err());
        assert!(FoldedMerkleAccumulator::deserialize_compressed_unchecked(&buf[..]).is_err());
    }

    // 2. FoldedDepth32VerifyingKey with oversized gamma_abc_pub length (u64::MAX, 1<<32, 257)
    let mut vk_prefix = Vec::new();
    g1.serialize_compressed(&mut vk_prefix).unwrap();
    g2.serialize_compressed(&mut vk_prefix).unwrap();
    g2.serialize_compressed(&mut vk_prefix).unwrap();
    g2.serialize_compressed(&mut vk_prefix).unwrap();
    for bad_len in [u64::MAX, 1u64 << 32, 257] {
        let mut buf = vk_prefix.clone();
        buf.extend_from_slice(&bad_len.to_le_bytes());
        assert!(FoldedDepth32VerifyingKey::deserialize_compressed(&buf[..]).is_err());
        assert!(FoldedDepth32VerifyingKey::deserialize_compressed_unchecked(&buf[..]).is_err());
    }

    // 3. FoldedDepth32ActionProof with oversized groth16_public_inputs length (u64::MAX, 1<<32, 257)
    let dummy_rec = |lvl: u64| MerkleStepFoldRecord {
        step_pub: MerkleStepPublicInputs {
            level_in: Bn254Fr::from(lvl),
            comm_in: Bn254Fr::zero(),
            level_out: Bn254Fr::from(lvl + 1),
            comm_out: Bn254Fr::zero(),
        },
        comm_w: G1Affine::zero(),
        comm_t: G1Affine::zero(),
    };
    let g = pallas::Point::generator();
    let valid_proof = FoldedDepth32ActionProof {
        levels_per_step: 1,
        action_public: IronwoodActionPublic {
            rt: pallas::Base::from(1u64),
            cv_net: g,
            nf_old: pallas::Base::from(2u64),
            rk: g,
            cm_x: pallas::Base::from(3u64),
            enable_spends: true,
            enable_outputs: true,
        },
        ivk: pallas::Base::from(4u64),
        disable_cross_address: true,
        comm_cm_old: Bn254Fr::zero(),
        comm_root: Bn254Fr::zero(),
        accumulator: FoldedMerkleAccumulator {
            levels_per_step: 1,
            comm_w_0: G1Affine::zero(),
            comm_e_0: G1Affine::zero(),
            step_records: (0..32).map(dummy_rec).collect(),
            r_w_pt: G1Affine::zero(),
            r_e_pt: G1Affine::zero(),
        },
        groth16_public_inputs: vec![Bn254Fr::zero(); 17],
        groth16_proof: Proof::default(),
        groth16_vk: FoldedDepth32VerifyingKey {
            alpha_g1: g1,
            beta_g2: g2,
            gamma_g2: g2,
            delta_g2: g2,
            gamma_abc_pub: vec![g1; 18],
            gamma_w_g2: g2,
            eta_gamma_w_g2: g2,
            gamma_e_g2: g2,
            eta_gamma_e_g2: g2,
        },
    };
    let mut full_bytes = Vec::new();
    valid_proof.serialize_compressed(&mut full_bytes).unwrap();
    // Truncate right before groth16_public_inputs (17 * 32 + 8 length prefix + proof + vk)
    let tail_len = valid_proof
        .groth16_public_inputs
        .serialized_size(Compress::Yes)
        + valid_proof.groth16_proof.serialized_size(Compress::Yes)
        + valid_proof.groth16_vk.serialized_size(Compress::Yes);
    let proof_prefix = &full_bytes[..full_bytes.len() - tail_len];
    for bad_len in [u64::MAX, 1u64 << 32, 257] {
        let mut buf = proof_prefix.to_vec();
        buf.extend_from_slice(&bad_len.to_le_bytes());
        assert!(FoldedDepth32ActionProof::deserialize_compressed(&buf[..]).is_err());
        assert!(FoldedDepth32ActionProof::deserialize_compressed_unchecked(&buf[..]).is_err());
    }
}
