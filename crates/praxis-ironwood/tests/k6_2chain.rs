use ark_bn254::Fr;
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, BigInteger, CyclotomicMultSubgroup, Field, One, PrimeField};
use ark_groth16::Groth16;
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use praxis_core::Params;
use praxis_ironwood::k6_curve::{Fp, G1Affine, G1Projective, G2Affine, G2Projective};
use praxis_ironwood::{
    CP6_ATE_C0, CP6_ATE_C1, Cp6, compile_cp6_2chain_groth16_verifier,
    compile_native_2chain_groth16_in_params_main, cp6_2chain_params,
};
use rand::{SeedableRng, rngs::StdRng};

#[derive(Clone)]
struct MultiInputCircuit {
    x: Option<Fr>,
    y: Option<Fr>,
    z: Option<Fr>,
    out1: Option<Fr>,
    out2: Option<Fr>,
    out3: Option<Fr>,
}

impl ConstraintSynthesizer<Fr> for MultiInputCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x = FpVar::new_witness(cs.clone(), || {
            self.x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let y = FpVar::new_witness(cs.clone(), || {
            self.y.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let z = FpVar::new_witness(cs.clone(), || {
            self.z.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out1 = FpVar::new_input(cs.clone(), || {
            self.out1.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out2 = FpVar::new_input(cs.clone(), || {
            self.out2.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let out3 = FpVar::new_input(cs, || self.out3.ok_or(SynthesisError::AssignmentMissing))?;

        let xy = &x * &y;
        let yz = &y * &z;
        let xz = &x * &z;
        (&xy + &z).enforce_equal(&out1)?;
        (&yz + &x * &x).enforce_equal(&out2)?;
        (&xz * &y + FpVar::Constant(Fr::from(42u64))).enforce_equal(&out3)?;
        Ok(())
    }
}

#[test]
fn cp6_e2e_pairing_groth16_and_2chain_praxis_relation() {
    // 1. Check optimal Ate relation c0 + c1 * q_CP ≡ 0 (mod r)
    let q_fr = Fr::from_le_bytes_mod_order(&<Fp as PrimeField>::MODULUS.to_bytes_le());
    assert_eq!(Fr::from(CP6_ATE_C0) + Fr::from(CP6_ATE_C1) * q_fr, Fr::ZERO);

    // 2. Check Cp6 pairing bilinearity & non-degeneracy
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();
    let base_e = Cp6::pairing(g1, g2);
    assert!(!base_e.0.is_one());
    let s1 = Fr::from(17u64);
    let s2 = Fr::from(23u64);
    let p = (G1Projective::from(g1) * s1).into_affine();
    let q = (G2Projective::from(g2) * s2).into_affine();
    assert_eq!(
        Cp6::pairing(p, q).0,
        base_e.0.cyclotomic_exp((s1 * s2).into_bigint().0)
    );

    // 3. Setup, prove, and verify real Cp6 Groth16 proof with 3 public inputs
    let mut rng = StdRng::seed_from_u64(0xE2E0_C960);
    let (pk, vk) = Groth16::<Cp6>::circuit_specific_setup(
        MultiInputCircuit {
            x: None,
            y: None,
            z: None,
            out1: None,
            out2: None,
            out3: None,
        },
        &mut rng,
    )
    .expect("setup");

    let x = Fr::from(5u64);
    let y = Fr::from(9u64);
    let z = Fr::from(14u64);
    let out1 = x * y + z;
    let out2 = y * z + x * x;
    let out3 = x * z * y + Fr::from(42u64);
    let pub_inputs = vec![out1, out2, out3];

    let proof = Groth16::<Cp6>::prove(
        &pk,
        MultiInputCircuit {
            x: Some(x),
            y: Some(y),
            z: Some(z),
            out1: Some(out1),
            out2: Some(out2),
            out3: Some(out3),
        },
        &mut rng,
    )
    .expect("prove");
    assert!(Groth16::<Cp6>::verify(&vk, &pub_inputs, &proof).unwrap());

    // 4. Compile into Praxis Relation<Fr_BN254> and verify shape & witness satisfaction
    let (rel, wit, metrics) =
        compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &proof).expect("compile verifier");
    assert!(rel.is_witness(&wit));
    assert!(!metrics.fits_params_main);

    let params = cp6_2chain_params(
        metrics.num_vars,
        metrics.num_gates,
        metrics.max_products_per_gate,
    )
    .expect("params");
    assert!(params.validate_bn254().is_ok());
    assert!(rel.check_in_shape(&params).is_ok());

    // 5. Reject tampered witness bits and tampered proofs/inputs
    let mut bad_wit = wit;
    bad_wit[1] = Fr::one() - bad_wit[1];
    assert!(!rel.is_witness(&bad_wit));

    let mut bad_pub = pub_inputs.clone();
    bad_pub[2] += Fr::one();
    assert!(compile_cp6_2chain_groth16_verifier(&vk, &bad_pub, &proof).is_err());

    // Add G2 cofactor torsion point to proof.b -> rejected
    let mut torsion_g2 = None;
    for xu in 2u64..100 {
        let xf = Fp::from(xu);
        if let Some(yf) = (xf * xf * xf + Fp::from(3u64)).sqrt() {
            let pt = G2Affine::new_unchecked(xf, yf);
            if !pt.is_in_correct_subgroup_assuming_on_curve() {
                torsion_g2 = Some(pt);
                break;
            }
        }
    }
    let mut bad_torsion = proof.clone();
    bad_torsion.b =
        (G2Projective::from(proof.b) + G2Projective::from(torsion_g2.unwrap())).into_affine();
    assert!(compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &bad_torsion).is_err());
}

#[test]
fn backwards_compatible_native_2chain_still_fits_params_main() {
    let (rel, wit, metrics) =
        compile_native_2chain_groth16_in_params_main().expect("native benchmark");
    assert!(metrics.fits_params_main);
    assert!(rel.check_in_shape(&Params::main_bn254()).is_ok());
    assert!(rel.is_witness(&wit));
}

#[derive(Clone)]
struct ZeroPubCircuit {
    x: Option<Fr>,
}

impl ConstraintSynthesizer<Fr> for ZeroPubCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x = FpVar::new_witness(cs, || self.x.ok_or(SynthesisError::AssignmentMissing))?;
        let x2 = &x * &x;
        x2.enforce_equal(&(&x * &x))?;
        Ok(())
    }
}

#[test]
fn cp6_2chain_boundary_and_degenerate_identity_cases() {
    let mut rng = StdRng::seed_from_u64(0xE2E0_C961);

    // 1. n_pub == 0 must compile, satisfy rel.is_witness(&wit), and pass check_in_shape
    let (pk0, vk0) =
        Groth16::<Cp6>::circuit_specific_setup(ZeroPubCircuit { x: None }, &mut rng).unwrap();
    let proof0 = Groth16::<Cp6>::prove(
        &pk0,
        ZeroPubCircuit {
            x: Some(Fr::from(7u64)),
        },
        &mut rng,
    )
    .unwrap();
    assert!(Groth16::<Cp6>::verify(&vk0, &[], &proof0).unwrap());
    let (rel0, wit0, m0) = compile_cp6_2chain_groth16_verifier(&vk0, &[], &proof0).unwrap();
    assert!(rel0.is_witness(&wit0));
    let p0 = cp6_2chain_params(m0.num_vars, m0.num_gates, m0.max_products_per_gate).unwrap();
    assert!(rel0.check_in_shape(&p0).is_ok());

    // 2. L == O (with non-zero proof.{a,b,c} and non-zero vk.{alpha,beta,gamma,delta}) must work!
    let mut vk_l_zero = vk0.clone();
    vk_l_zero.gamma_abc_g1 = vec![G1Affine::zero()];
    // Construct valid pairing-holding proof with L == O: e(A, B) == e(alpha, beta)
    let mut proof_l_zero = proof0.clone();
    proof_l_zero.a = vk_l_zero.alpha_g1;
    proof_l_zero.b = vk_l_zero.beta_g2;
    proof_l_zero.c = G1Affine::generator();
    // Adjust delta_g2? Wait: e(alpha, beta) * e(-C, delta) * e(-O, gamma) * e(-alpha, beta) == 1
    // iff C == O (rejected) or let's pick valid proof using actual circuit with IC_0 == O?
    // Even simpler: set A = 2*alpha, B = beta, C = alpha, delta = beta! Then:
    // e(2*alpha, beta) * e(-alpha, beta) * e(-O, gamma) * e(-alpha, beta) == 1!
    proof_l_zero.a = (G1Projective::from(vk_l_zero.alpha_g1) * Fr::from(2u64)).into_affine();
    proof_l_zero.b = vk_l_zero.beta_g2;
    proof_l_zero.c = vk_l_zero.alpha_g1;
    vk_l_zero.delta_g2 = vk_l_zero.beta_g2;
    assert!(Groth16::<Cp6>::verify(&vk_l_zero, &[], &proof_l_zero).unwrap());
    let (rel_lz, wit_lz, _) =
        compile_cp6_2chain_groth16_verifier(&vk_l_zero, &[], &proof_l_zero).unwrap();
    assert!(rel_lz.is_witness(&wit_lz));

    // 3. Degenerate identity proof.{a,b,c} == O and vk.{alpha,beta,gamma,delta} == O must return Err (no panic!)
    for mut bad_proof in [proof0.clone(), proof0.clone(), proof0.clone()] {
        let _ = &mut bad_proof;
    }
    let mut p_a0 = proof0.clone();
    p_a0.a = G1Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk0, &[], &p_a0).is_err());

    let mut p_b0 = proof0.clone();
    p_b0.b = G2Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk0, &[], &p_b0).is_err());

    let mut p_c0 = proof0.clone();
    p_c0.c = G1Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk0, &[], &p_c0).is_err());

    let mut vk_a0 = vk0.clone();
    vk_a0.alpha_g1 = G1Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk_a0, &[], &proof0).is_err());

    let mut vk_b0 = vk0.clone();
    vk_b0.beta_g2 = G2Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk_b0, &[], &proof0).is_err());

    let mut vk_g0 = vk0.clone();
    vk_g0.gamma_g2 = G2Affine::zero();
    assert!(compile_cp6_2chain_groth16_verifier(&vk_g0, &[], &proof0).is_err());

    // Exact Challenger reproduction: pairing-holding (vk, proof) with vk.delta_g2 == O
    let mut vk_d0 = vk0.clone();
    vk_d0.delta_g2 = G2Affine::zero();
    vk_d0.gamma_abc_g1 = vec![G1Affine::zero(), G1Affine::zero()];
    let mut p_d0 = proof0;
    p_d0.a = vk_d0.alpha_g1;
    p_d0.b = vk_d0.beta_g2;
    p_d0.c = G1Affine::generator();
    assert!(compile_cp6_2chain_groth16_verifier(&vk_d0, &[Fr::from(1u64)], &p_d0).is_err());
}
