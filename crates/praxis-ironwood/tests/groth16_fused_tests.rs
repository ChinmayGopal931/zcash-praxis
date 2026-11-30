use ark_bn254::{Bn254, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, One, PrimeField, Zero};
use ark_groth16::Groth16;
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use group::Group;
use pasta_curves::pallas;
use rand::{SeedableRng, rngs::StdRng};

use praxis_core::{Params, PraxisError};
use praxis_ironwood::groth16_bridge::{
    IronwoodGroth16Package, prove_full_ironwood_action_groth16, prove_ironwood_action_groth16,
};
use praxis_ironwood::groth16_fused::{
    compile_fused_groth16_pairing_verifier, compile_fused_groth16_pairing_verifier_in_params,
};
use praxis_ironwood::ironwood_crypto::FullIronwoodActionWitness;
use praxis_ironwood::trustless_circuit::prove_trustless_ironwood_pay;
use praxis_ironwood::types::IronwoodActionPublic;
use praxis_ironwood::usecases::sample_merchant_payment;

const BASELINE_VARS: usize = 3_398_946;
const BASELINE_GATES: usize = 16_517;

#[derive(Clone)]
struct MultiPubTestCircuit {
    n_pub: usize,
    x: Option<Fr>,
    pubs: Vec<Option<Fr>>,
}

impl MultiPubTestCircuit {
    fn empty(n_pub: usize) -> Self {
        Self {
            n_pub,
            x: None,
            pubs: vec![None; n_pub],
        }
    }

    fn with_witness(n_pub: usize, x: Fr) -> (Self, Vec<Fr>) {
        let mut pubs_val = Vec::with_capacity(n_pub);
        let mut cur = x * x + Fr::from(7u64);
        for i in 0..n_pub {
            pubs_val.push(cur);
            cur = cur * x + Fr::from((i as u64) + 3);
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

impl ConstraintSynthesizer<Fr> for MultiPubTestCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x_var = FpVar::new_witness(cs.clone(), || {
            self.x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let mut expected = &x_var * &x_var + FpVar::Constant(Fr::from(7u64));
        for i in 0..self.n_pub {
            let p_var = FpVar::new_input(cs.clone(), || {
                self.pubs[i].ok_or(SynthesisError::AssignmentMissing)
            })?;
            expected.enforce_equal(&p_var)?;
            expected = &expected * &x_var + FpVar::Constant(Fr::from((i as u64) + 3));
        }
        Ok(())
    }
}

fn fq_to_254_fr_bits(val: Fq) -> [Fr; 254] {
    let bytes = val.into_bigint().to_bytes_le();
    let mut out = [Fr::zero(); 254];
    for (i, slot) in out.iter_mut().enumerate() {
        let bit = (bytes[i / 8] >> (i % 8)) & 1;
        *slot = if bit == 1 { Fr::one() } else { Fr::zero() };
    }
    out
}

fn overwrite_fq_254_bits(wit: &mut [Fr], start: usize, val: Fq) {
    let bits = fq_to_254_fr_bits(val);
    wit[start..start + 254].copy_from_slice(&bits);
}

fn find_unique_fq_offset(wit: &[Fr], val: Fq) -> usize {
    let bits = fq_to_254_fr_bits(val);
    let mut found = None;
    for idx in 1..=wit.len() - 254 {
        if wit[idx..idx + 254] == bits {
            assert!(
                found.is_none(),
                "expected unique 254-bit Fq match in witness"
            );
            found = Some(idx);
        }
    }
    found.expect("expected 254-bit Fq value in witness")
}

fn find_g2_cofactor_point() -> G2Affine {
    for k in 1u64..100 {
        let x = Fq2::new(Fq::from(k), Fq::one());
        if let Some(pt) = G2Affine::get_point_from_x_unchecked(x, false)
            && pt.is_on_curve()
            && !pt.is_in_correct_subgroup_assuming_on_curve()
        {
            return pt;
        }
    }
    panic!("failed to find BN254 G2 cofactor point");
}

fn dummy_action_public() -> IronwoodActionPublic {
    let g = pallas::Point::generator();
    IronwoodActionPublic {
        rt: pallas::Base::from(1u64),
        cv_net: g,
        nf_old: pallas::Base::from(2u64),
        rk: g,
        cm_x: pallas::Base::from(3u64),
        enable_spends: true,
        enable_outputs: true,
    }
}

#[test]
fn m2_compressed_fused_verifier_strictly_reduces_counts_and_fits_params_bn254_in_bn254() {
    let params = Params::for_bn254_in_bn254();
    params
        .validate_bn254()
        .expect("Params::for_bn254_in_bn254 must validate");

    let mut rng = StdRng::seed_from_u64(0x2026_0201);
    let iw = FullIronwoodActionWitness::sample(2001, 200_000_000, 100_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    // 1. prove_ironwood_action_groth16
    let (_pk1, pkg1) = prove_ironwood_action_groth16(
        action_pub.clone(),
        200_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    assert!(pkg1.verify().unwrap());

    // 2. prove_full_ironwood_action_groth16
    let (_pk2, pkg2) = prove_full_ironwood_action_groth16(action_pub, &iw, true, &mut rng).unwrap();
    assert!(pkg2.verify().unwrap());

    // 3. prove_trustless_ironwood_pay
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(111u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(222u64);
    let (pay_pub, pay_wit) =
        sample_merchant_payment(2002, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let (_pk3, pkg3, _) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        Fr::from(0x1111_2222u64),
        2_950_000,
        Fr::from(0x3333_4444u64),
        Fr::from(99u64),
        &mut rng,
    )
    .unwrap();
    assert!(pkg3.verify().unwrap());

    for (label, pkg) in [
        ("action_binding", &pkg1),
        ("full_action", &pkg2),
        ("trustless_pay", &pkg3),
    ] {
        let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(pkg)
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
        assert!(
            metrics.num_vars < BASELINE_VARS,
            "{label}: num_vars {} >= baseline {BASELINE_VARS}",
            metrics.num_vars
        );
        assert!(
            metrics.num_gates < BASELINE_GATES,
            "{label}: num_gates {} >= baseline {BASELINE_GATES}",
            metrics.num_gates
        );
        assert!(
            metrics.max_products_per_gate <= params.products_max,
            "{label}: max_products_per_gate {} > {}",
            metrics.max_products_per_gate,
            params.products_max
        );
        assert_eq!(metrics.miller_loop_steps, 65);
        assert_eq!(rel.n_vars, metrics.num_vars);
        assert_eq!(rel.gates.len(), metrics.num_gates);
        rel.check_in_shape(&params)
            .unwrap_or_else(|e| panic!("{label}: check_in_shape failed: {e}"));
        assert!(rel.is_witness(&wit), "{label}: valid witness rejected");

        let (rel_p, wit_p, m_p) = compile_fused_groth16_pairing_verifier_in_params(pkg, &params)
            .unwrap_or_else(|e| panic!("{label} compile_in_params failed: {e}"));
        assert!(rel_p.check_in_shape(&params).is_ok());
        assert!(rel_p.is_witness(&wit_p));
        assert_eq!(m_p.num_vars, params.n_vars);
        assert_eq!(m_p.num_gates, params.gates_max);
    }
}

#[test]
fn m2_single_and_multi_public_input_ark_groth16_proofs_match_native_and_fit_params() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0202);
    let action_public = dummy_action_public();

    for n_pub in [1usize, 2, 4, 5, 8] {
        let (pk, vk) =
            Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(n_pub), &mut rng)
                .unwrap();
        let (circuit, public_inputs) =
            MultiPubTestCircuit::with_witness(n_pub, Fr::from(17u64 + n_pub as u64));
        let proof = Groth16::<Bn254>::prove(&pk, circuit, &mut rng).unwrap();
        assert!(Groth16::<Bn254>::verify(&vk, &public_inputs, &proof).unwrap());

        let pkg = IronwoodGroth16Package {
            action_public: action_public.clone(),
            public_inputs,
            proof,
            vk,
        };
        let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();
        assert!(metrics.num_vars < BASELINE_VARS);
        assert!(metrics.num_gates < BASELINE_GATES);
        assert!(metrics.max_products_per_gate <= params.products_max);
        assert!(rel.check_in_shape(&params).is_ok());
        assert!(
            rel.is_witness(&wit),
            "n_pub={n_pub}: valid proof must satisfy compiled relation"
        );
    }
}

#[test]
fn m2_rejects_tampered_proofs_public_inputs_cofactor_g2_and_swapped_vks() {
    let mut rng = StdRng::seed_from_u64(0x2026_0203);
    let iw = FullIronwoodActionWitness::sample(2003, 150_000_000, 60_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub.clone(),
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    assert!(pkg.verify().unwrap());

    // 1. Tampered proof.a (wrong on-curve + off-curve)
    let wrong_a =
        (G1Projective::from(pkg.proof.a) + G1Projective::from(G1Affine::generator())).into_affine();
    let mut bad_a_on = pkg.clone();
    bad_a_on.proof.a = wrong_a;
    assert!(compile_fused_groth16_pairing_verifier(&bad_a_on).is_err());

    let mut bad_a_off = pkg.clone();
    bad_a_off.proof.a = G1Affine::new_unchecked(pkg.proof.a.x, pkg.proof.a.y + Fq::one());
    assert!(compile_fused_groth16_pairing_verifier(&bad_a_off).is_err());

    // 2. Tampered proof.b (wrong on-curve + off-curve + h2 cofactor non-G2 point)
    let wrong_b =
        (G2Projective::from(pkg.proof.b) + G2Projective::from(G2Affine::generator())).into_affine();
    let mut bad_b_on = pkg.clone();
    bad_b_on.proof.b = wrong_b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_on).is_err());

    let mut bad_b_off = pkg.clone();
    bad_b_off.proof.b = G2Affine::new_unchecked(
        pkg.proof.b.x,
        pkg.proof.b.y + Fq2::new(Fq::one(), Fq::zero()),
    );
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_off).is_err());

    let cof_b = find_g2_cofactor_point();
    let mut bad_b_cof = pkg.clone();
    bad_b_cof.proof.b = cof_b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_cof).is_err());

    // 3. Tampered proof.c (wrong on-curve + off-curve)
    let wrong_c =
        (G1Projective::from(pkg.proof.c) + G1Projective::from(G1Affine::generator())).into_affine();
    let mut bad_c_on = pkg.clone();
    bad_c_on.proof.c = wrong_c;
    assert!(compile_fused_groth16_pairing_verifier(&bad_c_on).is_err());

    let mut bad_c_off = pkg.clone();
    bad_c_off.proof.c = G1Affine::new_unchecked(pkg.proof.c.x, pkg.proof.c.y + Fq::one());
    assert!(compile_fused_groth16_pairing_verifier(&bad_c_off).is_err());

    // 4. Tampered public_inputs (modified, truncated, extra)
    let mut mod_pub = pkg.clone();
    mod_pub.public_inputs[0] += Fr::one();
    assert!(compile_fused_groth16_pairing_verifier(&mod_pub).is_err());

    let mut trunc_pub = pkg.clone();
    trunc_pub.public_inputs.pop();
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&trunc_pub),
        Err(PraxisError::InvalidWitness(_))
    ));

    let mut extra_pub = pkg.clone();
    extra_pub.public_inputs.push(Fr::from(123u64));
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&extra_pub),
        Err(PraxisError::InvalidWitness(_))
    ));

    // 5. Swapped VK (same circuit shape, different setup)
    let (_pk_other, pkg_other) = prove_ironwood_action_groth16(
        action_pub,
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let swapped_vk = IronwoodGroth16Package {
        vk: pkg_other.vk,
        ..pkg
    };
    assert!(compile_fused_groth16_pairing_verifier(&swapped_vk).is_err());
}

#[test]
fn m2_witness_tampering_bit_flips_non_boolean_wrong_len_and_cheating_prover_rejected() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0204);

    // Setup single circuit VK and prove two distinct statements (pub1 != pub2) under the SAME VK
    let (pk, vk) =
        Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(2), &mut rng).unwrap();
    let (c1, pub1) = MultiPubTestCircuit::with_witness(2, Fr::from(41u64));
    let (c2, pub2) = MultiPubTestCircuit::with_witness(2, Fr::from(97u64));
    let proof1 = Groth16::<Bn254>::prove(&pk, c1, &mut rng).unwrap();
    let proof2 = Groth16::<Bn254>::prove(&pk, c2, &mut rng).unwrap();
    assert_ne!(proof1.a, proof2.a);
    assert_ne!(pub1, pub2);

    let action_public = dummy_action_public();
    let pkg1 = IronwoodGroth16Package {
        action_public: action_public.clone(),
        public_inputs: pub1,
        proof: proof1,
        vk: vk.clone(),
    };
    let pkg2 = IronwoodGroth16Package {
        action_public,
        public_inputs: pub2,
        proof: proof2,
        vk,
    };

    let (rel, wit, _) = compile_fused_groth16_pairing_verifier_in_params(&pkg1, &params).unwrap();
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&wit));

    // 1. Witness bit flips at 0, 1, mid, last
    for idx in [0usize, 1, wit.len() / 2, wit.len() - 1] {
        let mut flipped = wit.clone();
        flipped[idx] = Fr::one() - flipped[idx];
        assert!(
            !rel.is_witness(&flipped),
            "bit flip at index {idx} must be rejected"
        );
    }

    // 2. Non-Boolean witness value (Fr::from(2u64))
    let mut non_bool = wit.clone();
    non_bool[1] = Fr::from(2u64);
    assert!(!rel.is_witness(&non_bool));

    // 3. Wrong witness lengths
    assert!(!rel.is_witness(&wit[..wit.len() - 1]));
    let mut too_long = wit.clone();
    too_long.push(Fr::zero());
    assert!(!rel.is_witness(&too_long));
    assert!(!rel.is_witness(&[]));

    // 4. Direct witness overwrite of A, B (including h2 cofactor B), and C
    let wrong_a = (G1Projective::from(pkg1.proof.a) + G1Projective::from(G1Affine::generator()))
        .into_affine();
    let mut bad_wit_a_on = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_a_on, 1, wrong_a.x);
    overwrite_fq_254_bits(&mut bad_wit_a_on, 1 + 254, wrong_a.y);
    assert!(!rel.is_witness(&bad_wit_a_on));

    let mut bad_wit_a_off = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_a_off, 1 + 254, pkg1.proof.a.y + Fq::one());
    assert!(!rel.is_witness(&bad_wit_a_off));

    let b_off = find_unique_fq_offset(&wit, pkg1.proof.b.x.c0);
    let wrong_b = (G2Projective::from(pkg1.proof.b) + G2Projective::from(G2Affine::generator()))
        .into_affine();
    let mut bad_wit_b_on = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off, wrong_b.x.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 254, wrong_b.x.c1);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 2 * 254, wrong_b.y.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 3 * 254, wrong_b.y.c1);
    assert!(!rel.is_witness(&bad_wit_b_on));

    let cof_b = find_g2_cofactor_point();
    let mut bad_wit_b_cof = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off, cof_b.x.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 254, cof_b.x.c1);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 2 * 254, cof_b.y.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 3 * 254, cof_b.y.c1);
    assert!(!rel.is_witness(&bad_wit_b_cof));

    let c_off = find_unique_fq_offset(&wit, pkg1.proof.c.x);
    let wrong_c = (G1Projective::from(pkg1.proof.c) + G1Projective::from(G1Affine::generator()))
        .into_affine();
    let mut bad_wit_c_on = wit;
    overwrite_fq_254_bits(&mut bad_wit_c_on, c_off, wrong_c.x);
    overwrite_fq_254_bits(&mut bad_wit_c_on, c_off + 254, wrong_c.y);
    assert!(!rel.is_witness(&bad_wit_c_on));

    // 5. Cheating prover: honest intermediate curve/Miller/Frobenius/CRT witness for a wrong
    //    on-curve proof (pkg2 under the SAME vk with A' = pkg2.proof.a != pkg1.proof.a)
    //    must still be rejected by rel1 (bound to pub1's M_const)!
    let (_rel2, cheated_wit, _) =
        compile_fused_groth16_pairing_verifier_in_params(&pkg2, &params).unwrap();
    assert!(!rel.is_witness(&cheated_wit));
}

#[test]
fn m2_fused_verifier_boundary_n_pub_zero_l_zero_and_rejects_identity_vk_or_proof() {
    let mut rng = StdRng::seed_from_u64(0x2026_0299);
    let (pk0, vk0) =
        Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(0), &mut rng).unwrap();
    let (c0, pub0) = MultiPubTestCircuit::with_witness(0, Fr::from(13u64));
    let proof0 = Groth16::<Bn254>::prove(&pk0, c0, &mut rng).unwrap();
    assert!(Groth16::<Bn254>::verify(&vk0, &pub0, &proof0).unwrap());

    // 1. n_pub == 0 must compile & verify
    let pkg0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: pub0,
        proof: proof0.clone(),
        vk: vk0.clone(),
    };
    let (rel0, wit0, _) = compile_fused_groth16_pairing_verifier(&pkg0).unwrap();
    assert!(rel0.is_witness(&wit0));

    // 2. L == O (with non-zero proof.{a,b,c}) must compile & verify
    let mut vk_lz = vk0.clone();
    vk_lz.gamma_abc_g1 = vec![G1Affine::zero()];
    vk_lz.delta_g2 = vk_lz.beta_g2;
    let mut proof_lz = proof0.clone();
    proof_lz.a = (G1Projective::from(vk_lz.alpha_g1) * Fr::from(2u64)).into_affine();
    proof_lz.b = vk_lz.beta_g2;
    proof_lz.c = vk_lz.alpha_g1;
    assert!(Groth16::<Bn254>::verify(&vk_lz, &[], &proof_lz).unwrap());
    let pkg_lz = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_lz,
        vk: vk_lz,
    };
    let (rel_lz, wit_lz, _) = compile_fused_groth16_pairing_verifier(&pkg_lz).unwrap();
    assert!(rel_lz.is_witness(&wit_lz));

    // 3. Valid ark-groth16 proof with proof.a == O (e(O,B)*e(-alpha,-beta)*e(-alpha,beta) = 1) -> Err (not silent false!)
    let mut vk_a0 = vk0.clone();
    vk_a0.gamma_abc_g1 = vec![G1Affine::zero()];
    vk_a0.delta_g2 = -vk_a0.beta_g2;
    let mut proof_a0 = proof0.clone();
    proof_a0.a = G1Affine::zero();
    proof_a0.b = G2Affine::generator();
    proof_a0.c = vk_a0.alpha_g1;
    assert!(Groth16::<Bn254>::verify(&vk_a0, &[], &proof_a0).unwrap());
    let pkg_a0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_a0,
        vk: vk_a0,
    };
    assert!(compile_fused_groth16_pairing_verifier(&pkg_a0).is_err());

    // 4. Valid ark-groth16 proof with proof.c == O (e(alpha,beta)*e(-O,delta)*e(-alpha,beta) = 1) -> Err (not silent false!)
    let mut vk_c0 = vk0.clone();
    vk_c0.gamma_abc_g1 = vec![G1Affine::zero()];
    let mut proof_c0 = proof0.clone();
    proof_c0.a = vk_c0.alpha_g1;
    proof_c0.b = vk_c0.beta_g2;
    proof_c0.c = G1Affine::zero();
    assert!(Groth16::<Bn254>::verify(&vk_c0, &[], &proof_c0).unwrap());
    let pkg_c0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_c0,
        vk: vk_c0,
    };
    assert!(compile_fused_groth16_pairing_verifier(&pkg_c0).is_err());

    // 5. proof.b == O and vk.{alpha_g1, beta_g2, gamma_g2, delta_g2} == O -> Err (no unwrap panic!)
    let mut pkg_b0 = pkg0.clone();
    pkg_b0.proof.b = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_b0).is_err());

    let mut pkg_vka0 = pkg0.clone();
    pkg_vka0.vk.alpha_g1 = G1Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vka0).is_err());

    let mut pkg_vkb0 = pkg0.clone();
    pkg_vkb0.vk.beta_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkb0).is_err());

    let mut pkg_vkg0 = pkg0.clone();
    pkg_vkg0.vk.gamma_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkg0).is_err());

    let mut pkg_vkd0 = pkg0;
    pkg_vkd0.vk.delta_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkd0).is_err());
}
