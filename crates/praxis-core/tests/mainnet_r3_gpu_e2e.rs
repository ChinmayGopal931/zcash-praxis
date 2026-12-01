use std::io::Cursor;

use ark_bn254::{Bn254, Fq12, Fr, G1Projective, G2Projective};
#[cfg(feature = "gpu")]
use ark_bn254::{Fq, Fq2};
#[cfg(feature = "gpu")]
use ark_ec::short_weierstrass::SWCurveConfig;
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup, pairing::PairingOutput};
use ark_ff::{Field, One, UniformRand, Zero};
use ark_serialize::CanonicalSerialize;
use rand::{SeedableRng, rngs::StdRng};

#[cfg(feature = "gpu")]
use praxis_core::gpu::fq_mont::{FQ_R, FQ_R2, GpuFq2, GpuU256};
#[cfg(feature = "gpu")]
use praxis_core::gpu::{
    GpuBackend, batch_enc1_affine, batch_enc1_compressed_into, batch_enc2_affine,
    batch_enc2_compressed_into, find_t_kangaroo_parallel as gpu_find_t_kangaroo_parallel,
    fq_mont_add_batch, fq_mont_mul_batch, fq_mont_square_batch, fq_mont_sub_batch,
    fq2_mont_add_batch, fq2_mont_mul_batch, fq2_mont_square_batch, fq2_mont_sub_batch,
};
use praxis_core::params::i128_to_fr;
use praxis_core::published::{count_g1, count_g2};
use praxis_core::search::find_t_auto_windowed;
use praxis_core::wire::{
    BN254_G1_COMPRESSED_BYTES, BN254_G2_COMPRESSED_BYTES, BN254_GT_COMPRESSED_BYTES,
    WIRE_HEADER_BYTES,
};
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, Msg, Params, PraxisError, Relation,
    RowPoints, SparsePublicParams, SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254,
    find_t_auto, find_t_kangaroo_parallel, params_fingerprint, read_ciphertext_bn254,
    wire_byte_len, write_ciphertext_bn254,
};

#[cfg(feature = "gpu")]
fn test_backends() -> Vec<GpuBackend> {
    let auto = GpuBackend::auto();
    if std::env::var("PRAXIS_REQUIRE_GPU").as_deref() == Ok("1") {
        assert!(
            auto.is_gpu(),
            "PRAXIS_REQUIRE_GPU=1 requires a live GPU device, got Disabled"
        );
    }
    vec![auto, GpuBackend::disabled()]
}

fn boundary_booth_scalars(len: usize, rng: &mut StdRng) -> Vec<Fr> {
    let fixed = [
        Fr::zero(),
        Fr::one(),
        -Fr::one(),
        Fr::from(512u64),
        Fr::from(513u64),
        Fr::from(1023u64),
        Fr::from(1024u64),
        Fr::from(77u64),
        Fr::from(77u64),
        -Fr::from(77u64),
    ];
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i < fixed.len() {
            out.push(fixed[i]);
        } else {
            out.push(Fr::rand(rng));
        }
    }
    out
}

fn build_streaming_circuit() -> (SparsePublicParams, Vec<Fr>) {
    let params = Params::for_bn254_circuit(8, 4, 4, 8, 2, 2, 2, 2, 2, 5)
        .expect("bounded streaming params must be valid");
    let mut rel = Relation::new(params.n_vars, params.gates_max);
    // Gate 0: x1 * x2 = x3
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];
    // Gate 1: x4 * x5 = x6
    rel.gates[1].add_product(vec![(4, Fr::one())], vec![(5, Fr::one())]);
    rel.gates[1].linear = vec![(6, Fr::one())];
    // Gate 2: x7 + x8 - 1 = 0
    rel.gates[2].linear = vec![(7, Fr::one()), (8, Fr::one()), (0, -Fr::one())];

    let witness =
        Relation::<Fr>::witness_from_bits(&[true, true, true, true, false, false, true, false]);
    assert!(rel.is_witness(&witness));

    let pts = RowPoints::construct_bn254(&params).expect("RowPoints");
    let qap = SparseQap::new(&params, pts).expect("SparseQap");
    let pp = SparsePublicParams::setup(params, rel, qap).expect("SparsePublicParams");
    (pp, witness)
}

// ===========================================================================
// Tier 1: Feature Coverage (Features 4, 10, 11, 12 — 20 tests)
// ===========================================================================

// --- Feature 4: Params::for_bn254_in_bn254() ---

#[test]
fn t1_f04_1_params_for_bn254_in_bn254_validates() {
    let p = Params::for_bn254_in_bn254();
    assert!(
        p.validate_bn254().is_ok(),
        "for_bn254_in_bn254 must validate"
    );
    let beta = p.beta_fr().expect("beta_fr must parse");
    assert_eq!(beta.pow([p.m as u64]), -Fr::one());
    assert_eq!(beta.pow([p.n as u64]), Fr::one());
    assert_eq!(p.c0_fr(), Fr::from(p.c0));
}

#[test]
fn t1_f04_2_structural_invariants_and_bounds() {
    let p = Params::for_bn254_in_bn254();
    assert_eq!(p.n, 2 * p.m);
    assert_eq!(p.products_max + 1, p.u);
    assert_eq!(p.k1 * p.k2, p.m);
    assert_eq!(p.d_deg, p.n_vars + 2 + p.u * p.gates_max);
    assert_eq!(p.e1p * p.wr, p.gates_max);
    assert!(p.d_deg <= p.e1 * p.mq);
    assert!(p.n_vars >= 1_000_000);
    // Compressed BN254-in-BN254 profile (3x88-bit CRT + w=4 NAF) must be strictly below the legacy 3x90-bit baseline.
    assert!(p.n_vars < 3_398_946);
    assert!(p.gates_max > 0);
    assert!(p.gates_max < 16_517);
    assert!(p.products_max <= 2047);
    assert_eq!(p.t_bound, (p.n_vars as u128 + 1) * (p.g as u128 + 1));
}

#[test]
fn t1_f04_3_qap_row_points_construct() {
    let p = Params::for_bn254_in_bn254();
    let pts1 = RowPoints::construct_bn254(&p).expect("RowPoints::construct_bn254 must succeed");
    let pts2 = RowPoints::construct_bn254(&p).expect("RowPoints::construct_bn254 deterministic");
    assert_eq!(pts1.col_pt.len(), p.n_vars + 1);
    assert_eq!(pts1.delta.len(), p.gates_max);
    assert_eq!(pts1.u, p.u);
    assert_eq!(pts1.mu, pts2.mu);
    assert_eq!(pts1.rho, pts2.rho);
    assert_eq!(pts1.col_pt[0], pts2.col_pt[0]);
    assert_eq!(pts1.delta, pts2.delta);
}

#[test]
fn t1_f04_4_wire_byte_len_and_fingerprint_determinism() {
    let p = Params::for_bn254_in_bn254();
    let expected_len = WIRE_HEADER_BYTES
        + count_g1(&p) * BN254_G1_COMPRESSED_BYTES
        + count_g2(&p) * BN254_G2_COMPRESSED_BYTES
        + BN254_GT_COMPRESSED_BYTES;
    assert_eq!(wire_byte_len(&p), expected_len);

    let fp1 = params_fingerprint(&p);
    let fp2 = params_fingerprint(&p);
    assert_eq!(fp1, fp2);
    assert_ne!(fp1, params_fingerprint(&Params::main_bn254()));
    assert_ne!(fp1, params_fingerprint(&Params::toy_bn254()));
}

#[test]
fn t1_f04_5_relation_shape_and_padding_check() {
    let p = Params::for_bn254_in_bn254();
    let mut rel = Relation::new(p.n_vars, 2);
    // Gate 0: x1 * x2 = x3
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];
    // Gate 1: x1 - x0 = 0
    rel.gates[1].linear = vec![(1, Fr::one()), (0, -Fr::one())];

    rel.pad_to_params(&p).expect("pad_to_params must succeed");
    rel.check_in_shape(&p).expect("check_in_shape must succeed");

    let mut wit = vec![Fr::zero(); p.n_vars + 1];
    wit[0] = Fr::one();
    wit[1] = Fr::one();
    wit[2] = Fr::one();
    wit[3] = Fr::one();
    assert!(rel.is_witness(&wit));
}

// --- Feature 10: GPU Fq / Fq2 Montgomery Arithmetic ---

#[cfg(feature = "gpu")]
#[test]
fn t1_f10_1_gpu_fq_add_sub_mul_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(0x1010_0001);
    let a: Vec<Fq> = (0..128).map(|_| Fq::rand(&mut rng)).collect();
    let b: Vec<Fq> = (0..128).map(|_| Fq::rand(&mut rng)).collect();
    let exp_add: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
    let exp_sub: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x - y).collect();
    let exp_mul: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();

    for backend in test_backends() {
        assert_eq!(fq_mont_add_batch(&backend, &a, &b), exp_add);
        assert_eq!(fq_mont_sub_batch(&backend, &a, &b), exp_sub);
        assert_eq!(fq_mont_mul_batch(&backend, &a, &b), exp_mul);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t1_f10_2_gpu_fq_squaring_and_negation_parity() {
    let mut rng = StdRng::seed_from_u64(0x1010_0002);
    let a: Vec<Fq> = (0..128).map(|_| Fq::rand(&mut rng)).collect();
    let zeros = vec![Fq::zero(); a.len()];
    let exp_sqr: Vec<Fq> = a.iter().map(|&x| x.square()).collect();
    let exp_neg: Vec<Fq> = a.iter().map(|&x| -x).collect();

    for backend in test_backends() {
        assert_eq!(fq_mont_square_batch(&backend, &a), exp_sqr);
        assert_eq!(fq_mont_sub_batch(&backend, &zeros, &a), exp_neg);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t1_f10_3_gpu_fq2_add_sub_mul_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(0x1010_0003);
    let a: Vec<Fq2> = (0..128).map(|_| Fq2::rand(&mut rng)).collect();
    let b: Vec<Fq2> = (0..128).map(|_| Fq2::rand(&mut rng)).collect();
    let exp_add: Vec<Fq2> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
    let exp_sub: Vec<Fq2> = a.iter().zip(&b).map(|(&x, &y)| x - y).collect();
    let exp_mul: Vec<Fq2> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();

    for backend in test_backends() {
        assert_eq!(fq2_mont_add_batch(&backend, &a, &b), exp_add);
        assert_eq!(fq2_mont_sub_batch(&backend, &a, &b), exp_sub);
        assert_eq!(fq2_mont_mul_batch(&backend, &a, &b), exp_mul);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t1_f10_4_gpu_fq2_squaring_and_frobenius_parity() {
    let mut rng = StdRng::seed_from_u64(0x1010_0004);
    let a: Vec<Fq2> = (0..128).map(|_| Fq2::rand(&mut rng)).collect();
    let zeros: Vec<Fq> = vec![Fq::zero(); a.len()];
    let c0s: Vec<Fq> = a.iter().map(|x| x.c0).collect();
    let c1s: Vec<Fq> = a.iter().map(|x| x.c1).collect();
    let exp_sqr: Vec<Fq2> = a.iter().map(|&x| x.square()).collect();
    let exp_frob: Vec<Fq2> = a
        .iter()
        .map(|&x| {
            let mut f = x;
            f.frobenius_map_in_place(1);
            f
        })
        .collect();

    for backend in test_backends() {
        assert_eq!(fq2_mont_square_batch(&backend, &a), exp_sqr);
        let neg_c1 = fq_mont_sub_batch(&backend, &zeros, &c1s);
        let got_frob: Vec<Fq2> = c0s
            .iter()
            .zip(neg_c1.iter())
            .map(|(&r, &i)| Fq2::new(r, i))
            .collect();
        assert_eq!(got_frob, exp_frob);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t1_f10_5_gpu_fq_fq2_montgomery_roundtrip() {
    use ark_ff::PrimeField;

    let mut rng = StdRng::seed_from_u64(0x1010_0005);
    let a: Vec<Fq> = (0..64).map(|_| Fq::rand(&mut rng)).collect();
    let ones = vec![Fq::one(); a.len()];
    let a2: Vec<Fq2> = (0..64).map(|_| Fq2::rand(&mut rng)).collect();
    let ones2 = vec![Fq2::one(); a2.len()];

    for &x in &a {
        let gpu = GpuU256::from_fq(x);
        assert_eq!(gpu.to_fq(), x);
        let canonical_limbs = x.into_bigint();
        assert_eq!(Fq::from_bigint(canonical_limbs), Some(x));
    }
    for &y in &a2 {
        assert_eq!(GpuFq2::from_fq2(y).to_fq2(), y);
    }

    for backend in test_backends() {
        let mul_one = fq_mont_mul_batch(&backend, &a, &ones);
        assert_eq!(mul_one, a);
        for (got, orig) in mul_one.iter().zip(a.iter()) {
            assert_eq!(got.into_bigint().0, orig.into_bigint().0);
        }
        assert_eq!(fq2_mont_mul_batch(&backend, &a2, &ones2), a2);
    }
}

// --- Feature 11: GPU batch_enc1_affine / batch_enc2_affine (Booth Encoding) ---

#[test]
fn t1_f11_1_batch_enc1_affine_small_batch_parity() {
    let mut rng = StdRng::seed_from_u64(0x1011_0001);
    let exps = boundary_booth_scalars(37, &mut rng);
    let expected: Vec<_> = exps
        .iter()
        .map(|&s| (G1Projective::generator() * s).into_affine())
        .collect();
    assert_eq!(Bn254Groups::batch_enc1_affine(&exps), expected);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(batch_enc1_affine(&backend, &exps), expected);
    }
}

#[test]
fn t1_f11_2_batch_enc1_affine_large_batch_parity() {
    let mut rng = StdRng::seed_from_u64(0x1011_0002);
    let exps = boundary_booth_scalars(1536, &mut rng);
    let expected: Vec<_> = exps
        .iter()
        .map(|&s| (G1Projective::generator() * s).into_affine())
        .collect();
    let got = Bn254Groups::batch_enc1_affine(&exps);
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected.iter()) {
        assert_eq!(g, e);
    }

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(batch_enc1_affine(&backend, &exps), expected);
    }
}

#[test]
fn t1_f11_3_batch_enc2_affine_small_and_large_parity() {
    let mut rng = StdRng::seed_from_u64(0x1011_0003);
    for len in [29usize, 1024usize] {
        let exps = boundary_booth_scalars(len, &mut rng);
        let expected: Vec<_> = exps
            .iter()
            .map(|&s| (G2Projective::generator() * s).into_affine())
            .collect();
        assert_eq!(Bn254Groups::batch_enc2_affine(&exps), expected);

        #[cfg(feature = "gpu")]
        for backend in test_backends() {
            assert_eq!(batch_enc2_affine(&backend, &exps), expected);
        }
    }
}

#[test]
fn t1_f11_4_batch_enc1_compressed_into_parity() {
    let mut rng = StdRng::seed_from_u64(0x1011_0004);
    let exps = boundary_booth_scalars(600, &mut rng);
    let mut expected_bytes = Vec::with_capacity(exps.len() * 32);
    for &s in &exps {
        (G1Projective::generator() * s)
            .into_affine()
            .serialize_compressed(&mut expected_bytes)
            .unwrap();
    }

    let mut proj = Vec::new();
    let mut z = Vec::new();
    let mut out = Vec::new();
    Bn254Groups::batch_enc1_compressed_into(&exps, &mut proj, &mut z, &mut out).unwrap();
    assert_eq!(out, expected_bytes);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        batch_enc1_compressed_into(&backend, &exps, &mut proj, &mut z, &mut out).unwrap();
        assert_eq!(out, expected_bytes);
    }
}

#[test]
fn t1_f11_5_batch_enc2_compressed_into_parity() {
    let mut rng = StdRng::seed_from_u64(0x1011_0005);
    let exps = boundary_booth_scalars(600, &mut rng);
    let mut expected_bytes = Vec::with_capacity(exps.len() * 64);
    for &s in &exps {
        (G2Projective::generator() * s)
            .into_affine()
            .serialize_compressed(&mut expected_bytes)
            .unwrap();
    }

    let mut proj = Vec::new();
    let mut z = Vec::new();
    let mut out = Vec::new();
    Bn254Groups::batch_enc2_compressed_into(&exps, &mut proj, &mut z, &mut out).unwrap();
    assert_eq!(out, expected_bytes);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        batch_enc2_compressed_into(&backend, &exps, &mut proj, &mut z, &mut out).unwrap();
        assert_eq!(out, expected_bytes);
    }
}

// --- Feature 12: GPU Parallel Fq12 Pollard's Kangaroo & CPU Fallback ---

#[test]
fn t1_f12_1_gt_u64_tag_matches_cpu() {
    let mut rng = StdRng::seed_from_u64(0x1012_0001);
    let base = Bn254Groups::enc_t(Fr::from(0x5A43_0001u64));
    let mut tags = std::collections::HashSet::new();
    for _ in 0..64 {
        let s = Fr::rand(&mut rng);
        let gt = Bn254Groups::gt_scalar_mul(&base, s);
        let t1 = Bn254Groups::gt_u64_tag(&gt);
        let t2 = Bn254Groups::gt_u64_tag(&gt);
        assert_eq!(t1, t2);
        tags.insert(t1);
    }
    assert!(tags.len() > 50, "gt_u64_tag must distribute across u64");

    #[cfg(feature = "gpu")]
    {
        // Confirm GPU Kangaroo (which evaluates splitmix64 tag in Metal shader) agrees on tagged DPs.
        let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(31_337));
        for backend in test_backends() {
            assert_eq!(
                gpu_find_t_kangaroo_parallel(&backend, &target, &base, 50_000, 32.0),
                Some(31_337)
            );
        }
    }
}

#[test]
fn t1_f12_2_kangaroo_positive_target_recovery() {
    let base = Bn254Groups::enc_t(Fr::from(0x1234_5678u64));
    let t = 321_098i128;
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, 500_000, 4),
        Some(t)
    );

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &target, &base, 500_000, 32.0),
            Some(t)
        );
    }
}

#[test]
fn t1_f12_3_kangaroo_negative_target_recovery() {
    let base = Bn254Groups::enc_t(Fr::from(0x8765_4321u64));
    for t in [-150_000i128, -432_109i128] {
        let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, 500_000, 4),
            Some(t)
        );

        #[cfg(feature = "gpu")]
        for backend in test_backends() {
            assert_eq!(
                gpu_find_t_kangaroo_parallel(&backend, &target, &base, 500_000, 32.0),
                Some(t)
            );
        }
    }
}

#[test]
fn t1_f12_4_auto_windowed_search_parity() {
    let base = Bn254Groups::enc_t(Fr::from(0xA5A5_5A5Au64));
    // Stage 1 hit (|t| <= 6 * sigma_t) and Stage 2 fallback (|t| > 6 * sigma_t)
    let n_vars = 4usize;
    let g = 5u64;
    let t_bound = 20_000u128;

    for t in [-3i128, 0, 5, -18_500, 19_250] {
        let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_auto_windowed::<Bn254Groups>(&target, &base, n_vars, g, t_bound),
            Some(t)
        );
        assert_eq!(find_t_auto::<Bn254Groups>(&target, &base, t_bound), Some(t));
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t1_f12_5_automatic_cpu_fallback_when_gpu_disabled() {
    let auto = GpuBackend::auto();
    if std::env::var("PRAXIS_REQUIRE_GPU").as_deref() == Ok("1") {
        assert!(auto.is_gpu(), "PRAXIS_REQUIRE_GPU=1 requires live GPU");
    }
    let disabled = GpuBackend::disabled();
    assert!(!disabled.is_gpu());
    assert!(disabled.device_name().is_none());

    let mut rng = StdRng::seed_from_u64(0x1012_0005);
    let exps = boundary_booth_scalars(600, &mut rng);
    assert_eq!(
        batch_enc1_affine(&disabled, &exps),
        batch_enc1_affine(&auto, &exps)
    );
    assert_eq!(
        batch_enc2_affine(&disabled, &exps),
        batch_enc2_affine(&auto, &exps)
    );

    let base = Bn254Groups::enc_t(Fr::from(42u64));
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(-87_654));
    assert_eq!(
        gpu_find_t_kangaroo_parallel(&disabled, &target, &base, 120_000, 32.0),
        Some(-87_654)
    );
}

// ===========================================================================
// Tier 2: Boundary, Corner & Negative Cases (Features 4, 10, 11, 12 — 20 tests)
// ===========================================================================

// --- Feature 4 Boundaries ---

#[test]
fn t2_f04_1_oversized_vars_rejected_by_check_in_shape() {
    let p = Params::for_bn254_in_bn254();
    let rel = Relation::<Fr>::new(p.n_vars + 1, p.gates_max);
    assert!(matches!(
        rel.check_in_shape(&p),
        Err(PraxisError::InvalidRelationShape(_))
    ));
}

#[test]
fn t2_f04_2_oversized_gates_rejected() {
    let p = Params::for_bn254_in_bn254();
    let mut rel = Relation::<Fr>::new(p.n_vars, p.gates_max + 1);
    assert!(matches!(
        rel.check_in_shape(&p),
        Err(PraxisError::InvalidRelationShape(_))
    ));
    assert!(matches!(
        rel.pad_to_params(&p),
        Err(PraxisError::InvalidRelationShape(_))
    ));
}

#[test]
fn t2_f04_3_oversized_products_rejected() {
    let p = Params::for_bn254_in_bn254();
    let mut rel = Relation::<Fr>::new(p.n_vars, p.gates_max);
    for _ in 0..=p.products_max {
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    }
    assert!(matches!(
        rel.check_in_shape(&p),
        Err(PraxisError::InvalidRelationShape(_))
    ));
}

#[test]
fn t2_f04_4_mutated_params_invalid_fails_validate() {
    let base = Params::for_bn254_in_bn254();

    let mut bad_d = base.clone();
    bad_d.d_deg += 1;
    assert!(matches!(
        bad_d.validate_bn254(),
        Err(PraxisError::InvalidParams(_))
    ));

    let mut bad_k1 = base.clone();
    bad_k1.k1 += 1;
    assert!(matches!(
        bad_k1.validate_bn254(),
        Err(PraxisError::InvalidParams(_))
    ));

    let mut bad_beta = base.clone();
    bad_beta.beta_dec = "1".to_string();
    assert!(matches!(
        bad_beta.validate_bn254(),
        Err(PraxisError::InvalidParams(_))
    ));

    let mut bad_g = base;
    bad_g.g += 1; // even g violates g_odd
    assert!(matches!(
        bad_g.validate_bn254(),
        Err(PraxisError::InvalidParams(_))
    ));
}

#[test]
fn t2_f04_5_wrong_witness_length_rejected() {
    let p = Params::for_bn254_in_bn254();
    let mut rel = Relation::<Fr>::new(p.n_vars, p.gates_max);
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];

    let mut wit = vec![Fr::zero(); p.n_vars + 1];
    wit[0] = Fr::one();
    assert!(rel.is_witness(&wit));

    // Truncated
    assert!(!rel.is_witness(&wit[..p.n_vars]));
    // Extended
    let mut extended = wit.clone();
    extended.push(Fr::zero());
    assert!(!rel.is_witness(&extended));
    // x[0] != 1
    let mut bad_x0 = wit.clone();
    bad_x0[0] = Fr::zero();
    assert!(!rel.is_witness(&bad_x0));
    // Non-boolean wire value
    let mut non_bool = wit;
    non_bool[1] = Fr::from(2u64);
    assert!(!rel.is_witness(&non_bool));
}

// --- Feature 10 Boundaries ---

#[cfg(feature = "gpu")]
#[test]
fn t2_f10_1_fq_zero_and_modulus_minus_one() {
    use ark_ff::PrimeField;

    let q_minus_1 = -Fq::one();
    let half_q = Fq::from_bigint(Fq::MODULUS_MINUS_ONE_DIV_TWO).unwrap();
    let a = vec![Fq::zero(), Fq::one(), q_minus_1, half_q, q_minus_1];
    let b = vec![
        Fq::from(123u64),
        q_minus_1,
        Fq::one(),
        Fq::from(2u64),
        q_minus_1,
    ];

    for backend in test_backends() {
        let add = fq_mont_add_batch(&backend, &a, &b);
        let sub = fq_mont_sub_batch(&backend, &a, &b);
        let mul = fq_mont_mul_batch(&backend, &a, &b);

        assert_eq!(mul[0], Fq::zero());
        assert_eq!(add[2], Fq::zero()); // (q - 1) + 1 == 0
        assert_eq!(mul[4], Fq::one()); // (q - 1) * (q - 1) == 1
        assert_eq!(mul[3] + Fq::one(), Fq::zero()); // ((q - 1)/2) * 2 + 1 == 0
        assert_eq!(
            sub,
            a.iter().zip(&b).map(|(&x, &y)| x - y).collect::<Vec<_>>()
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t2_f10_2_fq_montgomery_carry_limb_boundaries() {
    use ark_ff::{BigInt, PrimeField};

    let all_ones_low = Fq::from_bigint(BigInt([u64::MAX, u64::MAX, u64::MAX, 0])).unwrap();
    let r_mod_q = Fq::from_bigint(BigInt(FQ_R)).unwrap();
    let r2_mod_q = Fq::from_bigint(BigInt(FQ_R2)).unwrap();
    let q_minus_1 = -Fq::one();
    let a = vec![all_ones_low, r_mod_q, r2_mod_q, q_minus_1];
    let b = vec![q_minus_1, r2_mod_q, all_ones_low, all_ones_low];

    let exp_add: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
    let exp_sub: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x - y).collect();
    let exp_mul: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
    let exp_sqr: Vec<Fq> = a.iter().map(|&x| x.square()).collect();

    for backend in test_backends() {
        assert_eq!(fq_mont_add_batch(&backend, &a, &b), exp_add);
        assert_eq!(fq_mont_sub_batch(&backend, &a, &b), exp_sub);
        assert_eq!(fq_mont_mul_batch(&backend, &a, &b), exp_mul);
        assert_eq!(fq_mont_square_batch(&backend, &a), exp_sqr);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t2_f10_3_fq2_zero_and_nonresidue_boundary() {
    let u_unit = Fq2::new(Fq::zero(), Fq::one());
    let one_plus_u = Fq2::new(Fq::one(), Fq::one());
    let a = vec![Fq2::zero(), Fq2::one(), u_unit, one_plus_u];
    let b = vec![u_unit, Fq2::zero(), u_unit, -Fq2::one()];

    for backend in test_backends() {
        let sqr = fq2_mont_square_batch(&backend, &a);
        assert_eq!(sqr[0], Fq2::zero());
        assert_eq!(sqr[1], Fq2::one());
        // In BN254 Fq2 = Fq[u]/(u^2 + 1), u^2 == -1
        assert_eq!(sqr[2], -Fq2::one());
        assert_eq!(sqr[3], Fq2::new(Fq::zero(), Fq::from(2u64)));
        assert_eq!(
            fq2_mont_mul_batch(&backend, &a, &b),
            a.iter().zip(&b).map(|(&x, &y)| x * y).collect::<Vec<_>>()
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t2_f10_4_fq_empty_batch_no_panic() {
    for backend in test_backends() {
        assert!(fq_mont_add_batch(&backend, &[], &[]).is_empty());
        assert!(fq_mont_sub_batch(&backend, &[], &[]).is_empty());
        assert!(fq_mont_mul_batch(&backend, &[], &[]).is_empty());
        assert!(fq_mont_square_batch(&backend, &[]).is_empty());
        assert!(fq2_mont_add_batch(&backend, &[], &[]).is_empty());
        assert!(fq2_mont_sub_batch(&backend, &[], &[]).is_empty());
        assert!(fq2_mont_mul_batch(&backend, &[], &[]).is_empty());
        assert!(fq2_mont_square_batch(&backend, &[]).is_empty());
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t2_f10_5_fq_odd_batch_size_one_and_prime_lengths() {
    let mut rng = StdRng::seed_from_u64(0x2010_0005);
    for len in [1usize, 17, 257, 1025] {
        let a: Vec<Fq> = (0..len).map(|_| Fq::rand(&mut rng)).collect();
        let b: Vec<Fq> = (0..len).map(|_| Fq::rand(&mut rng)).collect();
        let a2: Vec<Fq2> = (0..len).map(|_| Fq2::rand(&mut rng)).collect();
        let b2: Vec<Fq2> = (0..len).map(|_| Fq2::rand(&mut rng)).collect();

        let e_mul: Vec<Fq> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
        let e2_mul: Vec<Fq2> = a2.iter().zip(&b2).map(|(&x, &y)| x * y).collect();

        for backend in test_backends() {
            assert_eq!(fq_mont_mul_batch(&backend, &a, &b), e_mul);
            assert_eq!(fq2_mont_mul_batch(&backend, &a2, &b2), e2_mul);
        }
    }
}

// --- Feature 11 Boundaries ---

#[test]
fn t2_f11_1_batch_enc_empty_slice() {
    assert!(Bn254Groups::batch_enc1_affine(&[]).is_empty());
    assert!(Bn254Groups::batch_enc2_affine(&[]).is_empty());

    let mut p1 = Vec::new();
    let mut z1 = Vec::new();
    let mut out1 = vec![1, 2, 3];
    Bn254Groups::batch_enc1_compressed_into(&[], &mut p1, &mut z1, &mut out1).unwrap();
    assert!(out1.is_empty());

    let mut p2 = Vec::new();
    let mut z2 = Vec::new();
    let mut out2 = vec![4, 5, 6];
    Bn254Groups::batch_enc2_compressed_into(&[], &mut p2, &mut z2, &mut out2).unwrap();
    assert!(out2.is_empty());

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert!(batch_enc1_affine(&backend, &[]).is_empty());
        assert!(batch_enc2_affine(&backend, &[]).is_empty());
    }
}

#[test]
fn t2_f11_2_batch_enc_zero_and_one_and_minus_one() {
    let exps = [Fr::zero(), Fr::one(), -Fr::one()];
    let exp_g1: Vec<_> = exps
        .iter()
        .map(|&s| (G1Projective::generator() * s).into_affine())
        .collect();
    let exp_g2: Vec<_> = exps
        .iter()
        .map(|&s| (G2Projective::generator() * s).into_affine())
        .collect();
    assert!(exp_g1[0].is_zero());
    assert!(exp_g2[0].is_zero());

    assert_eq!(Bn254Groups::batch_enc1_affine(&exps), exp_g1);
    assert_eq!(Bn254Groups::batch_enc2_affine(&exps), exp_g2);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(batch_enc1_affine(&backend, &exps), exp_g1);
        assert_eq!(batch_enc2_affine(&backend, &exps), exp_g2);
    }
}

#[test]
fn t2_f11_3_booth_10bit_window_carry_chains() {
    let mut scalars = vec![
        Fr::from(512u64),
        Fr::from(513u64),
        Fr::from(1023u64),
        Fr::from(1024u64),
    ];
    let radix = Fr::from(1024u64);
    let mut chain = Fr::from(513u64);
    let mut r_pow = radix;
    for _ in 1..25 {
        chain += Fr::from(1023u64) * r_pow;
        scalars.push(chain);
        r_pow *= radix;
    }

    let exp_g1: Vec<_> = scalars
        .iter()
        .map(|&s| (G1Projective::generator() * s).into_affine())
        .collect();
    let exp_g2: Vec<_> = scalars
        .iter()
        .map(|&s| (G2Projective::generator() * s).into_affine())
        .collect();

    assert_eq!(Bn254Groups::batch_enc1_affine(&scalars), exp_g1);
    assert_eq!(Bn254Groups::batch_enc2_affine(&scalars), exp_g2);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(batch_enc1_affine(&backend, &scalars), exp_g1);
        assert_eq!(batch_enc2_affine(&backend, &scalars), exp_g2);
    }
}

#[test]
fn t2_f11_4_par_threshold_boundary_511_512_513() {
    let mut rng = StdRng::seed_from_u64(0x2011_0004);
    for len in [511usize, 512, 513] {
        let exps = boundary_booth_scalars(len, &mut rng);
        let exp_g1: Vec<_> = exps
            .iter()
            .map(|&s| (G1Projective::generator() * s).into_affine())
            .collect();
        let exp_g2: Vec<_> = exps
            .iter()
            .map(|&s| (G2Projective::generator() * s).into_affine())
            .collect();

        assert_eq!(Bn254Groups::batch_enc1_affine(&exps), exp_g1);
        assert_eq!(Bn254Groups::batch_enc2_affine(&exps), exp_g2);

        #[cfg(feature = "gpu")]
        for backend in test_backends() {
            assert_eq!(batch_enc1_affine(&backend, &exps), exp_g1);
            assert_eq!(batch_enc2_affine(&backend, &exps), exp_g2);
        }
    }
}

#[test]
fn t2_f11_5_compressed_into_reused_non_empty_out_resizes_cleanly() {
    let mut rng = StdRng::seed_from_u64(0x2011_0005);
    let exps = boundary_booth_scalars(520, &mut rng);
    let mut exp_g1_bytes = Vec::with_capacity(exps.len() * 32);
    let mut exp_g2_bytes = Vec::with_capacity(exps.len() * 64);
    for &s in &exps {
        (G1Projective::generator() * s)
            .into_affine()
            .serialize_compressed(&mut exp_g1_bytes)
            .unwrap();
        (G2Projective::generator() * s)
            .into_affine()
            .serialize_compressed(&mut exp_g2_bytes)
            .unwrap();
    }

    let mut proj1 = vec![G1Projective::generator(); 700];
    let mut z1 = Vec::new();
    let mut out1 = vec![0xAAu8; exps.len() * 32 + 128];
    Bn254Groups::batch_enc1_compressed_into(&exps, &mut proj1, &mut z1, &mut out1).unwrap();
    assert_eq!(out1, exp_g1_bytes);

    let mut proj2 = vec![G2Projective::generator(); 700];
    let mut z2 = Vec::new();
    let mut out2 = vec![0x55u8; 17];
    Bn254Groups::batch_enc2_compressed_into(&exps, &mut proj2, &mut z2, &mut out2).unwrap();
    assert_eq!(out2, exp_g2_bytes);

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        out1 = vec![0xFFu8; 99];
        batch_enc1_compressed_into(&backend, &exps, &mut proj1, &mut z1, &mut out1).unwrap();
        assert_eq!(out1, exp_g1_bytes);

        out2 = vec![0xFFu8; exps.len() * 64 + 64];
        batch_enc2_compressed_into(&backend, &exps, &mut proj2, &mut z2, &mut out2).unwrap();
        assert_eq!(out2, exp_g2_bytes);
    }
}

// --- Feature 12 Boundaries ---

#[test]
fn t2_f12_1_kangaroo_zero_exponent() {
    let base = Bn254Groups::enc_t(Fr::from(999u64));
    let zero = Bn254Groups::gt_zero();
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&zero, &base, 50_000, 4),
        Some(0)
    );
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&zero, &zero, 50_000, 4),
        Some(0)
    );
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&base, &zero, 50_000, 4),
        None
    );

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &zero, &base, 50_000, 32.0),
            Some(0)
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &zero, &zero, 50_000, 32.0),
            Some(0)
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &base, &zero, 50_000, 32.0),
            None
        );
    }
}

#[test]
fn t2_f12_2_kangaroo_exact_max_abs_bounds() {
    let base = Bn254Groups::enc_t(Fr::from(0x5A5A_1111u64));
    let max_abs = 20_000u128;
    for t in [-(max_abs as i128), max_abs as i128] {
        let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, max_abs, 4),
            Some(t)
        );

        #[cfg(feature = "gpu")]
        for backend in test_backends() {
            assert_eq!(
                gpu_find_t_kangaroo_parallel(&backend, &target, &base, max_abs, 32.0),
                Some(t)
            );
        }
    }
}

#[test]
fn t2_f12_3_kangaroo_out_of_range_returns_none() {
    let base = Bn254Groups::enc_t(Fr::from(0x3333_4444u64));
    let max_abs = 500u128;
    let out_pos = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(5_500));
    let out_neg = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(-5_500));

    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&out_pos, &base, max_abs, 4),
        None
    );
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&out_neg, &base, max_abs, 4),
        None
    );

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &out_pos, &base, max_abs, 8.0),
            None
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &out_neg, &base, max_abs, 8.0),
            None
        );
    }
}

#[test]
fn t2_f12_4_kangaroo_invalid_off_subgroup_target_no_panic() {
    let base = Bn254Groups::enc_t(Fr::from(777u64));
    // Non-cyclotomic Fq12 element (not in the order-r target subgroup)
    let off_subgroup = PairingOutput::<Bn254>(Fq12::from(123_456_789u64));
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&off_subgroup, &base, 500, 4),
        None
    );

    #[cfg(feature = "gpu")]
    for backend in test_backends() {
        assert_eq!(
            gpu_find_t_kangaroo_parallel(&backend, &off_subgroup, &base, 500, 8.0),
            None
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn t2_f12_5_fallback_repeated_toggle_idempotent() {
    let auto = GpuBackend::auto();
    if std::env::var("PRAXIS_REQUIRE_GPU").as_deref() == Ok("1") {
        assert!(auto.is_gpu(), "PRAXIS_REQUIRE_GPU=1 requires live GPU");
    }
    let disabled = GpuBackend::disabled();
    let base = Bn254Groups::enc_t(Fr::from(54321u64));
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(-12_345));

    for round in 0..3 {
        let got_dis = gpu_find_t_kangaroo_parallel(&disabled, &target, &base, 30_000, 32.0);
        let got_auto = gpu_find_t_kangaroo_parallel(&auto, &target, &base, 30_000, 32.0);
        assert_eq!(got_dis, Some(-12_345), "disabled mismatch on round {round}");
        assert_eq!(got_auto, Some(-12_345), "auto mismatch on round {round}");
    }
}

// ===========================================================================
// Tier 3: Cross-Feature Pairwise Interactions (4 tests)
// ===========================================================================

#[cfg(feature = "gpu")]
#[test]
fn t3_01_gpu_fq2_and_booth_enc_consistency() {
    let mut rng = StdRng::seed_from_u64(0x3001_0001);
    let exps = boundary_booth_scalars(640, &mut rng);

    for backend in test_backends() {
        let g2_pts = batch_enc2_affine(&backend, &exps);
        let xs: Vec<Fq2> = g2_pts
            .iter()
            .filter(|p| !p.is_zero())
            .map(|p| p.x)
            .collect();
        let ys: Vec<Fq2> = g2_pts
            .iter()
            .filter(|p| !p.is_zero())
            .map(|p| p.y)
            .collect();

        // Verify twisted curve equation y^2 == x^3 + b/xi using GPU Fq2 Montgomery ops
        let y2 = fq2_mont_square_batch(&backend, &ys);
        let x2 = fq2_mont_square_batch(&backend, &xs);
        let x3 = fq2_mont_mul_batch(&backend, &x2, &xs);
        let b_coeff = ark_bn254::g2::Config::COEFF_B;
        let b_vec = vec![b_coeff; xs.len()];
        let rhs = fq2_mont_add_batch(&backend, &x3, &b_vec);
        assert_eq!(y2, rhs, "GPU Booth G2 points must satisfy curve equation");
    }
}

#[test]
fn t3_02_gpu_booth_enc_to_streaming_zcpx_roundtrip() {
    let (pp, witness) = build_streaming_circuit();
    let msg: Msg = *b"t3-02-booth-to-streaming-zcpx-ok";
    let mut rng = StdRng::seed_from_u64(0x3002_0001);

    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .expect("streaming encrypt");
    assert_eq!(wire.len(), wire_byte_len(&pp.params));

    let recovered = decrypt_streaming_bn254(
        &mut wire.as_slice(),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &witness,
    )
    .expect("streaming decrypt ok")
    .expect("honest witness must recover message");
    assert_eq!(recovered, msg);
}

#[cfg(feature = "gpu")]
#[test]
fn t3_03_gpu_kangaroo_with_cpu_fallback_equivalence() {
    let (pp, witness) = build_streaming_circuit();
    let msg: Msg = *b"t3-03-gpu-cpu-fallback-equiv-ok!";
    let mut rng = StdRng::seed_from_u64(0x3003_0001);

    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .expect("streaming encrypt");

    let rec1 = decrypt_streaming_bn254(
        &mut wire.as_slice(),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &witness,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec1, msg);

    // Also verify GPU vs disabled Kangaroo equivalence on a matching GT discrete-log instance
    let base = Bn254Groups::enc_t(Fr::from(0x3003_1111u64));
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(-91_234));
    let auto = GpuBackend::auto();
    let disabled = GpuBackend::disabled();
    assert_eq!(
        gpu_find_t_kangaroo_parallel(&auto, &target, &base, 120_000, 32.0),
        gpu_find_t_kangaroo_parallel(&disabled, &target, &base, 120_000, 32.0)
    );
}

#[test]
fn t3_04_for_bn254_in_bn254_params_with_wire_header_fingerprint() {
    let p_target = Params::for_bn254_in_bn254();
    let (pp, _) = build_streaming_circuit();
    let msg: Msg = *b"t3-04-wire-header-fp-mismatch-ok";
    let mut rng = StdRng::seed_from_u64(0x3004_0001);

    let mut ct_bytes = Vec::new();
    encrypt_streaming_bn254(
        &mut ct_bytes,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    // Header starts with ZCPX | ver(1) | params_fingerprint
    assert_eq!(&ct_bytes[0..4], b"ZCPX");
    assert_eq!(
        &ct_bytes[6..38],
        &params_fingerprint(&pp.params),
        "header must embed matching params_fingerprint"
    );
    assert_ne!(
        params_fingerprint(&p_target),
        params_fingerprint(&pp.params)
    );

    // Attempting to read a small-circuit ciphertext with `for_bn254_in_bn254()` must fail
    // immediately on header fingerprint check without attempting multi-GiB reads.
    let err = read_ciphertext_bn254(&mut Cursor::new(&ct_bytes), &p_target).unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));

    // And roundtripping with matching params succeeds via write_ciphertext_bn254/read_ciphertext_bn254.
    let ct = read_ciphertext_bn254(&mut Cursor::new(&ct_bytes), &pp.params).unwrap();
    let mut re_encoded = Vec::new();
    write_ciphertext_bn254(&mut re_encoded, &pp.params, &ct).unwrap();
    assert_eq!(re_encoded, ct_bytes);
}

// ===========================================================================
// Tier 4: Real-World Application Scenarios (2 tests)
// ===========================================================================

#[test]
fn t4_01_streaming_zcpx_end_to_end_under_gpu_and_fallback() {
    let (pp, witness) = build_streaming_circuit();
    let msg: Msg = *b"t4-01-real-zcpx-e2e-roundtrip-ok";
    let mut rng = StdRng::seed_from_u64(0x4001_0001);

    let mut wire = Vec::new();
    let hdr = encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .expect("streaming encrypt");
    assert_eq!(wire.len(), wire_byte_len(&pp.params));
    assert_eq!(&wire[38..70], &hdr.seed);
    assert_eq!(&wire[70..102], &hdr.cm);

    let recovered = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &witness,
    )
    .expect("decrypt ok")
    .expect("valid witness recovers message");
    assert_eq!(recovered, msg);

    // 1-bit flipped wrong witness must be rejected
    let mut bad_witness = witness;
    bad_witness[7] = Fr::zero();
    bad_witness[8] = Fr::zero();
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &bad_witness,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::InvalidWitness(_)));

    #[cfg(feature = "gpu")]
    {
        let disabled = GpuBackend::disabled();
        let auto = GpuBackend::auto();
        let exps = [Fr::from(1u64), Fr::from(2u64), Fr::from(3u64)];
        assert_eq!(
            batch_enc1_affine(&auto, &exps),
            batch_enc1_affine(&disabled, &exps)
        );
    }
}

#[test]
fn t4_02_for_bn254_in_bn254_full_profile_validation_and_bounds() {
    let p = Params::for_bn254_in_bn254();
    p.validate_bn254()
        .expect("for_bn254_in_bn254 must satisfy Params.Valid + BetaLaws + KummerIrreducible");

    let pts = RowPoints::construct_bn254(&p).expect("RowPoints::construct_bn254");
    assert_eq!(pts.col_pt.len(), p.n_vars + 1);
    assert_eq!(pts.delta.len(), p.gates_max);

    let bytes = wire_byte_len(&p);
    assert!(bytes > WIRE_HEADER_BYTES + BN254_GT_COMPRESSED_BYTES);

    let mut rel = Relation::<Fr>::new(p.n_vars, p.gates_max);
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];
    rel.check_in_shape(&p).expect("check_in_shape");

    let mut wit = vec![Fr::zero(); p.n_vars + 1];
    wit[0] = Fr::one();
    wit[1] = Fr::one();
    wit[2] = Fr::one();
    wit[3] = Fr::one();
    assert!(rel.is_witness(&wit));
}
