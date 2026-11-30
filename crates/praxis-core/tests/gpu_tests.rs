#![cfg(feature = "gpu")]

use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Projective, G2Projective};
use ark_ec::{CurveGroup, PrimeGroup, pairing::PairingOutput};
use ark_ff::{Field, One, UniformRand, Zero};
use ark_serialize::CanonicalSerialize;
use praxis_core::gpu::{
    GpuBackend, batch_enc1_affine, batch_enc1_compressed_into, batch_enc2_affine,
    batch_enc2_compressed_into, find_t_kangaroo_parallel as gpu_find_t_kangaroo_parallel,
    fq_mont_add_batch, fq_mont_mul_batch, fq_mont_square_batch, fq_mont_sub_batch,
    fq2_mont_add_batch, fq2_mont_mul_batch, fq2_mont_square_batch, fq2_mont_sub_batch,
};
use praxis_core::groups::{BilinearGroups, Bn254Groups};
use praxis_core::params::i128_to_fr;
use praxis_core::search::{find_t_auto, find_t_kangaroo_parallel};
use rand::{SeedableRng, rngs::StdRng};

fn test_backends() -> Vec<GpuBackend> {
    let auto = GpuBackend::auto();
    if std::env::var("PRAXIS_REQUIRE_GPU").as_deref() == Ok("1") {
        assert!(
            auto.is_gpu(),
            "PRAXIS_REQUIRE_GPU=1 requires a live Metal GPU device, got Disabled"
        );
    }
    if auto.is_gpu() {
        eprintln!(
            "gpu_tests: live GPU detected: {:?}",
            auto.device_name().unwrap_or("<unknown>")
        );
        vec![auto, GpuBackend::disabled()]
    } else {
        eprintln!("gpu_tests: no GPU device available (sandboxed/disabled); testing CPU fallback");
        vec![auto, GpuBackend::disabled()]
    }
}

#[test]
fn fq_and_fq2_montgomery_ops_match_cpu_bit_for_bit() {
    let mut rng = StdRng::seed_from_u64(0x6900_F9F2_0001);
    let mut a_fq = vec![
        Fq::zero(),
        Fq::one(),
        -Fq::one(),
        Fq::from(2u64),
        Fq::from(9u64),
        -Fq::from(2u64),
    ];
    let mut b_fq = vec![
        Fq::zero(),
        -Fq::one(),
        -Fq::one(),
        Fq::one(),
        Fq::zero(),
        Fq::from(3u64),
    ];
    for _ in 0..250 {
        a_fq.push(Fq::rand(&mut rng));
        b_fq.push(Fq::rand(&mut rng));
    }

    let expected_add: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x + y).collect();
    let expected_sub: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x - y).collect();
    let expected_mul: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x * y).collect();
    let expected_sqr: Vec<Fq> = a_fq.iter().map(|&x| x.square()).collect();

    let mut a_fq2 = vec![
        Fq2::zero(),
        Fq2::one(),
        -Fq2::one(),
        Fq2::new(Fq::from(9u64), Fq::one()),
        Fq2::new(-Fq::one(), -Fq::one()),
    ];
    let mut b_fq2 = vec![
        Fq2::zero(),
        -Fq2::one(),
        Fq2::new(Fq::zero(), Fq::one()),
        Fq2::new(Fq::from(3u64), -Fq::from(5u64)),
        Fq2::one(),
    ];
    for _ in 0..250 {
        a_fq2.push(Fq2::rand(&mut rng));
        b_fq2.push(Fq2::rand(&mut rng));
    }

    let expected2_add: Vec<Fq2> = a_fq2
        .iter()
        .zip(b_fq2.iter())
        .map(|(&x, &y)| x + y)
        .collect();
    let expected2_sub: Vec<Fq2> = a_fq2
        .iter()
        .zip(b_fq2.iter())
        .map(|(&x, &y)| x - y)
        .collect();
    let expected2_mul: Vec<Fq2> = a_fq2
        .iter()
        .zip(b_fq2.iter())
        .map(|(&x, &y)| x * y)
        .collect();
    let expected2_sqr: Vec<Fq2> = a_fq2.iter().map(|&x| x.square()).collect();

    for backend in test_backends() {
        assert_eq!(fq_mont_add_batch(&backend, &[], &[]), Vec::<Fq>::new());
        assert_eq!(fq_mont_sub_batch(&backend, &[], &[]), Vec::<Fq>::new());
        assert_eq!(fq_mont_mul_batch(&backend, &[], &[]), Vec::<Fq>::new());
        assert_eq!(fq_mont_square_batch(&backend, &[]), Vec::<Fq>::new());

        assert_eq!(fq_mont_add_batch(&backend, &a_fq, &b_fq), expected_add);
        assert_eq!(fq_mont_sub_batch(&backend, &a_fq, &b_fq), expected_sub);
        assert_eq!(fq_mont_mul_batch(&backend, &a_fq, &b_fq), expected_mul);
        assert_eq!(fq_mont_square_batch(&backend, &a_fq), expected_sqr);

        assert_eq!(fq2_mont_add_batch(&backend, &[], &[]), Vec::<Fq2>::new());
        assert_eq!(fq2_mont_sub_batch(&backend, &[], &[]), Vec::<Fq2>::new());
        assert_eq!(fq2_mont_mul_batch(&backend, &[], &[]), Vec::<Fq2>::new());
        assert_eq!(fq2_mont_square_batch(&backend, &[]), Vec::<Fq2>::new());

        assert_eq!(fq2_mont_add_batch(&backend, &a_fq2, &b_fq2), expected2_add);
        assert_eq!(fq2_mont_sub_batch(&backend, &a_fq2, &b_fq2), expected2_sub);
        assert_eq!(fq2_mont_mul_batch(&backend, &a_fq2, &b_fq2), expected2_mul);
        assert_eq!(fq2_mont_square_batch(&backend, &a_fq2), expected2_sqr);
    }
}

fn boundary_scalars(len: usize, rng: &mut StdRng) -> Vec<Fr> {
    let base_boundary = [
        Fr::zero(),
        Fr::one(),
        -Fr::one(),
        Fr::from(512u64),
        Fr::from(513u64),
        Fr::from(1023u64),
        Fr::from(1024u64),
        Fr::from(42u64),
        Fr::from(42u64), // deliberate duplicate -> exercises doubling in madd
        -Fr::from(42u64),
    ];
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i < base_boundary.len() {
            out.push(base_boundary[i]);
        } else {
            out.push(Fr::rand(rng));
        }
    }
    out
}

#[test]
fn batch_enc1_and_enc2_match_cpu_bit_for_bit() {
    let mut rng = StdRng::seed_from_u64(0xB007_E4C1_0002);
    let backends = test_backends();

    for len in [0usize, 1, 7, 256, 512, 1024, 2048] {
        let exps = boundary_scalars(len, &mut rng);
        let ref_g1: Vec<_> = exps
            .iter()
            .map(|&s| (G1Projective::generator() * s).into_affine())
            .collect();
        let ref_g2: Vec<_> = exps
            .iter()
            .map(|&s| (G2Projective::generator() * s).into_affine())
            .collect();

        let mut ref_g1_bytes = Vec::with_capacity(len * 32);
        for pt in &ref_g1 {
            pt.serialize_compressed(&mut ref_g1_bytes).unwrap();
        }
        let mut ref_g2_bytes = Vec::with_capacity(len * 64);
        for pt in &ref_g2 {
            pt.serialize_compressed(&mut ref_g2_bytes).unwrap();
        }

        // Also check wired `Bn254Groups::batch_enc*` public APIs
        assert_eq!(Bn254Groups::batch_enc1_affine(&exps), ref_g1);
        assert_eq!(Bn254Groups::batch_enc2_affine(&exps), ref_g2);

        let mut p1 = Vec::new();
        let mut z1 = Vec::new();
        let mut b1 = Vec::new();
        Bn254Groups::batch_enc1_compressed_into(&exps, &mut p1, &mut z1, &mut b1).unwrap();
        assert_eq!(b1, ref_g1_bytes);

        let mut p2 = Vec::new();
        let mut z2 = Vec::new();
        let mut b2 = Vec::new();
        Bn254Groups::batch_enc2_compressed_into(&exps, &mut p2, &mut z2, &mut b2).unwrap();
        assert_eq!(b2, ref_g2_bytes);

        for backend in &backends {
            let g1 = batch_enc1_affine(backend, &exps);
            let g2 = batch_enc2_affine(backend, &exps);
            assert_eq!(g1, ref_g1, "G1 affine mismatch at len={len}");
            assert_eq!(g2, ref_g2, "G2 affine mismatch at len={len}");

            batch_enc1_compressed_into(backend, &exps, &mut p1, &mut z1, &mut b1).unwrap();
            assert_eq!(b1, ref_g1_bytes, "G1 compressed mismatch at len={len}");

            batch_enc2_compressed_into(backend, &exps, &mut p2, &mut z2, &mut b2).unwrap();
            assert_eq!(b2, ref_g2_bytes, "G2 compressed mismatch at len={len}");
        }
    }
}

#[test]
fn fq12_kangaroo_parallel_matches_cpu_across_ranges_and_signs() {
    let base = Bn254Groups::enc_t(Fr::from(0x5A43_4153_4842_4E32u64));
    let zero_gt = Bn254Groups::gt_zero();
    let backends = test_backends();

    for backend in &backends {
        // Zero base and zero target edge cases
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &zero_gt, &zero_gt, 10_000, 32.0),
            Some(0)
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &base, &zero_gt, 10_000, 32.0),
            None
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &zero_gt, &base, 10_000, 32.0),
            Some(0)
        );

        // Small, medium, and 150k ranges across positive, negative, and boundary targets
        for (max_abs, offsets) in [
            (2_000u128, vec![-1_999i128, -42, 0, 1, 1_500]),
            (25_000u128, vec![-24_123i128, -513, 0, 12_345, 24_999]),
            (
                150_000u128,
                vec![-149_123i128, -77_777, -1, 0, 42_424, 148_888],
            ),
        ] {
            for t in offsets {
                let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
                let got = gpu_find_t_kangaroo_parallel(backend, &target, &base, max_abs, 32.0);
                assert_eq!(
                    got,
                    Some(t),
                    "GPU Kangaroo failed at max_abs={max_abs}, t={t}, backend={backend:?}"
                );
            }

            // Out-of-range target should return None cleanly
            let out_of_range =
                Bn254Groups::gt_scalar_mul(&base, i128_to_fr((max_abs as i128) + 50_000));
            assert_eq!(
                gpu_find_t_kangaroo_parallel(backend, &out_of_range, &base, max_abs, 8.0),
                None
            );
        }
    }

    // Verify wired search::find_t_kangaroo_parallel & search::find_t_auto on BN254 GT
    let t_wire = -112_233i128;
    let target_wire = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t_wire));
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&target_wire, &base, 150_000, 4),
        Some(t_wire)
    );
    let t_auto = 1_234_567i128;
    let target_auto = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t_auto));
    assert_eq!(
        find_t_auto::<Bn254Groups>(&target_auto, &base, 2_000_000),
        Some(t_auto)
    );
}

#[test]
fn explicit_disabled_backend_reports_cpu_fallback() {
    let disabled = GpuBackend::disabled();
    assert!(!disabled.is_gpu());
    assert!(disabled.device_name().is_none());

    let exps = [Fr::from(0u64), Fr::from(1u64), Fr::from(99u64)];
    assert_eq!(
        batch_enc1_affine(&disabled, &exps),
        Bn254Groups::batch_enc1_affine(&exps)
    );
    assert_eq!(
        batch_enc2_affine(&disabled, &exps),
        Bn254Groups::batch_enc2_affine(&exps)
    );
    // Ensure Bn254 pairing smoke works alongside disabled fallback
    let p = Bn254Groups::pair(
        &Bn254Groups::enc1(Fr::from(3u64)),
        &Bn254Groups::enc2(Fr::from(5u64)),
    );
    assert_eq!(p, Bn254Groups::enc_t(Fr::from(15u64)));
    let _ = std::any::type_name::<Bn254>();
}

#[test]
fn gpu_boundary_lengths_zero_fq12_num_threads_zero_and_multithreaded_metal_calls() {
    let mut rng = StdRng::seed_from_u64(0x6900_B00D_0003);
    let backends = test_backends();

    // 1. Workgroup-boundary batch lengths: 0, 1, 255, 256, 257, 511, 512, 513
    for len in [0usize, 1, 255, 256, 257, 511, 512, 513] {
        let a_fq: Vec<Fq> = (0..len).map(|_| Fq::rand(&mut rng)).collect();
        let b_fq: Vec<Fq> = (0..len).map(|_| Fq::rand(&mut rng)).collect();
        let exp_fq_mul: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x * y).collect();
        let exp_fq_add: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x + y).collect();

        let a_fq2: Vec<Fq2> = (0..len).map(|_| Fq2::rand(&mut rng)).collect();
        let b_fq2: Vec<Fq2> = (0..len).map(|_| Fq2::rand(&mut rng)).collect();
        let exp_fq2_mul: Vec<Fq2> = a_fq2
            .iter()
            .zip(b_fq2.iter())
            .map(|(&x, &y)| x * y)
            .collect();

        let exps = boundary_scalars(len, &mut rng);
        let ref_g1: Vec<_> = exps
            .iter()
            .map(|&s| (G1Projective::generator() * s).into_affine())
            .collect();
        let ref_g2: Vec<_> = exps
            .iter()
            .map(|&s| (G2Projective::generator() * s).into_affine())
            .collect();

        for backend in &backends {
            assert_eq!(fq_mont_mul_batch(backend, &a_fq, &b_fq), exp_fq_mul);
            assert_eq!(fq_mont_add_batch(backend, &a_fq, &b_fq), exp_fq_add);
            assert_eq!(fq2_mont_mul_batch(backend, &a_fq2, &b_fq2), exp_fq2_mul);
            assert_eq!(batch_enc1_affine(backend, &exps), ref_g1);
            assert_eq!(batch_enc2_affine(backend, &exps), ref_g2);

            let (mut p1, mut z1, mut b1) = (Vec::new(), Vec::new(), Vec::new());
            batch_enc1_compressed_into(backend, &exps, &mut p1, &mut z1, &mut b1).unwrap();
            assert_eq!(b1.len(), len * 32);

            let (mut p2, mut z2, mut b2) = (Vec::new(), Vec::new(), Vec::new());
            batch_enc2_compressed_into(backend, &exps, &mut p2, &mut z2, &mut b2).unwrap();
            assert_eq!(b2.len(), len * 64);
        }
    }

    // 2. Fq12::ZERO and num_threads == 0 Kangaroo edge cases
    let fq12_zero = PairingOutput::<Bn254>(Fq12::zero());
    let base = Bn254Groups::enc_t(Fr::from(77u64));
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(1234));
    for backend in &backends {
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &fq12_zero, &base, 1000, 32.0),
            None
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &base, &fq12_zero, 1000, 32.0),
            None
        );
        assert_eq!(
            gpu_find_t_kangaroo_parallel(backend, &fq12_zero, &fq12_zero, 1000, 32.0),
            None
        );
    }
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, 2000, 0),
        Some(1234)
    );
    assert_eq!(
        find_t_kangaroo_parallel::<Bn254Groups>(&fq12_zero, &base, 1000, 0),
        None
    );

    // 3. Multi-threaded concurrent GPU calls across std::thread::scope
    for backend in &backends {
        let exps_base = boundary_scalars(257, &mut rng);
        let ref_g1: Vec<_> = exps_base
            .iter()
            .map(|&s| (G1Projective::generator() * s).into_affine())
            .collect();
        let ref_g2: Vec<_> = exps_base
            .iter()
            .map(|&s| (G2Projective::generator() * s).into_affine())
            .collect();
        let a_fq: Vec<Fq> = (0..257).map(|_| Fq::rand(&mut rng)).collect();
        let b_fq: Vec<Fq> = (0..257).map(|_| Fq::rand(&mut rng)).collect();
        let ref_mul: Vec<Fq> = a_fq.iter().zip(b_fq.iter()).map(|(&x, &y)| x * y).collect();

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..4i128 {
                let b_ref = backend;
                let exps_ref = &exps_base;
                let ref_g1_ref = &ref_g1;
                let ref_g2_ref = &ref_g2;
                let a_ref = &a_fq;
                let b_fq_ref = &b_fq;
                let ref_mul_ref = &ref_mul;
                let k_base = base;
                handles.push(s.spawn(move || {
                    assert_eq!(fq_mont_mul_batch(b_ref, a_ref, b_fq_ref), *ref_mul_ref);
                    assert_eq!(batch_enc1_affine(b_ref, exps_ref), *ref_g1_ref);
                    assert_eq!(batch_enc2_affine(b_ref, exps_ref), *ref_g2_ref);
                    let t_val = (tid + 1) * 777;
                    let tgt = Bn254Groups::gt_scalar_mul(&k_base, i128_to_fr(t_val));
                    assert_eq!(
                        gpu_find_t_kangaroo_parallel(b_ref, &tgt, &k_base, 10_000, 32.0),
                        Some(t_val)
                    );
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });
    }
}
