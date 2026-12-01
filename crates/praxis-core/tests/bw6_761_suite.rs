use std::collections::HashSet;
use std::io::Write;
use std::rc::Rc;

use ark_bw6_761::{
    BW6_761, Fq as Bw6Fq, Fq6 as Bw6Fq6, Fr as Bw6Fr, G1Affine as Bw6G1Affine,
    G1Projective as Bw6G1Projective, G2Affine as Bw6G2Affine, G2Projective as Bw6G2Projective,
};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup, pairing::PairingOutput, scalar_mul::glv::GLVConfig,
    short_weierstrass::SWFlags,
};
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_poly::Polynomial;
use ark_serialize::{CanonicalSerialize, CanonicalSerializeWithFlags};
use praxis_core::forms::{FormMatrix, expand_form_vecs, phi};
use praxis_core::grid::{cell_list, leg_list};
use praxis_core::kummer::{lam, z_of};
use praxis_core::params::{divides_field_q_minus_1, i128_to_field};
use praxis_core::published::{count_g1, count_g2};
use praxis_core::relation::dot_sparse;
use praxis_core::search::{
    SearchSample, c_x, find_t_auto, find_t_auto_windowed, find_t_bsgs, find_t_kangaroo,
    find_t_kangaroo_parallel, honest_t_sigma,
};
use praxis_core::wire::WIRE_MAGIC;
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, Bw6761Groups, Coins, CurveId,
    ExpGroupsBw6761, FormOracle, Msg, Params, PraxisError, PublicParams, QapData, Relation,
    RowPoints, Seed, SparsePublicParams, SparseQap, WIRE_HEADER_BYTES, WIRE_HEADER_BYTES_V2,
    WIRE_VERSION, WIRE_VERSION_V2, decrypt, decrypt_streaming_bn254, decrypt_streaming_bw6_761,
    encrypt, encrypt_streaming_bn254_with_coins, encrypt_streaming_bw6_761,
    encrypt_streaming_bw6_761_with_coins, encrypt_with_coins, params_fingerprint_v2,
    read_ciphertext_bw6_761, wire_byte_len, wire_byte_len_v2, write_ciphertext_bn254,
    write_ciphertext_bn254_v2, write_ciphertext_bw6_761,
};
use rand::{SeedableRng, rngs::StdRng};

fn build_bw6_relation(params: &Params, bits: &[bool]) -> (Relation<Bw6Fr>, Vec<Bw6Fr>) {
    let x = Relation::<Bw6Fr>::witness_from_bits(bits);
    let mut rel = Relation::<Bw6Fr>::new(params.n_vars, params.gates_max);
    let n = params.n_vars;
    for t in 0..params.gates_max {
        let max_prods = if t % 5 == 0 {
            params.products_max.min(4)
        } else {
            params.products_max.min(1)
        };
        let mut sum_prods = Bw6Fr::zero();
        for f in 0..max_prods {
            let i1 = ((t * 17 + f * 5) % n) + 1;
            let i2 = ((t * 31 + f * 7 + 1) % n) + 1;
            let i3 = ((t * 13 + f * 3 + 2) % n) + 1;
            let c1 = Bw6Fr::from(((f % 5) + 1) as u64);
            let c2 = -Bw6Fr::from(((t % 3) + 1) as u64);
            let left = vec![(i1, c1), (0, Bw6Fr::from(2u64))];
            let right = vec![(i2, Bw6Fr::one()), (i3, c2)];
            let lv = dot_sparse(&left, &x);
            let rv = dot_sparse(&right, &x);
            sum_prods += lv * rv;
            rel.gates[t].add_product(left, right);
        }
        let lin_var = (t % n) + 1;
        let rem_const = sum_prods - x[lin_var];
        rel.gates[t].linear = vec![(lin_var, Bw6Fr::one()), (0, rem_const)];
    }
    assert!(rel.is_witness(&x));
    (rel, x)
}

#[test]
fn bw6_groups_comb_batch_pairing_and_tags() {
    let mut rng = StdRng::seed_from_u64(0xB761_0001);

    // Boundary & random scalars
    let mut scalars = vec![
        Bw6Fr::zero(),
        Bw6Fr::one(),
        -Bw6Fr::one(),
        Bw6Fr::from(512u64),
        Bw6Fr::from(513u64),
        Bw6Fr::from(1023u64),
        Bw6Fr::from(1024u64),
    ];
    let mut pow2 = Bw6Fr::from(2u64);
    for _ in 1..377 {
        scalars.push(pow2 - Bw6Fr::one());
        scalars.push(pow2);
        scalars.push(pow2 + Bw6Fr::one());
        pow2 *= Bw6Fr::from(2u64);
    }
    for _ in 0..32 {
        scalars.push(Bw6Fr::rand(&mut rng));
    }

    let g1_aff = Bw6761Groups::batch_enc1_affine(&scalars);
    let g2_aff = Bw6761Groups::batch_enc2_affine(&scalars);
    for (idx, &s) in scalars.iter().enumerate() {
        assert_eq!(
            Bw6761Groups::enc1(s).into_affine(),
            (Bw6G1Projective::generator() * s).into_affine(),
            "G1 comb mismatch at {idx}"
        );
        assert_eq!(
            Bw6761Groups::enc2(s).into_affine(),
            (Bw6G2Projective::generator() * s).into_affine(),
            "G2 comb mismatch at {idx}"
        );
        assert_eq!(g1_aff[idx], Bw6761Groups::enc1(s).into_affine());
        assert_eq!(g2_aff[idx], Bw6761Groups::enc2(s).into_affine());
    }

    // gt_is_zero vs gt_is_invalid
    assert!(Bw6761Groups::gt_is_zero(&Bw6761Groups::gt_zero()));
    assert!(!Bw6761Groups::gt_is_invalid(&Bw6761Groups::gt_zero()));
    let zero_fq6 = PairingOutput::<BW6_761>(Bw6Fq6::zero());
    assert!(Bw6761Groups::gt_is_invalid(&zero_fq6));
    assert!(!Bw6761Groups::gt_is_zero(&zero_fq6));

    // Bilinearity & multi_pairing & serialize_gt (576B)
    let a = Bw6Fr::rand(&mut rng);
    let b = Bw6Fr::rand(&mut rng);
    let c = Bw6Fr::rand(&mut rng);
    let d = Bw6Fr::rand(&mut rng);
    let p_ab = Bw6761Groups::pair(&Bw6761Groups::enc1(a), &Bw6761Groups::enc2(b));
    let e_ab = Bw6761Groups::enc_t(a * b);
    assert_eq!(p_ab, e_ab);
    assert_eq!(Bw6761Groups::serialize_gt(&e_ab).len(), 576);
    assert_eq!(
        Bw6761Groups::gt_u64_tag(&p_ab),
        Bw6761Groups::gt_u64_tag(&e_ab)
    );

    let g1s = [Bw6761Groups::enc1(a), Bw6761Groups::enc1(c)];
    let g1_affs: Vec<_> = g1s.iter().map(|g| g.into_affine()).collect();
    let g2s = [Bw6761Groups::enc2(b), Bw6761Groups::enc2(d)];
    let mp = Bw6761Groups::multi_pairing(&g1s, &g2s);
    assert_eq!(mp, Bw6761Groups::multi_pairing_g1_affine(&g1_affs, &g2s));
    assert_eq!(mp, Bw6761Groups::enc_t(a * b + c * d));

    let mut tags = HashSet::new();
    for k in 0..64u64 {
        tags.insert(Bw6761Groups::gt_u64_tag(&Bw6761Groups::enc_t(Bw6Fr::from(
            k,
        ))));
    }
    assert_eq!(tags.len(), 64);
}

#[test]
fn params_bw6_761_calibration_and_cross_curve_rejections() {
    let main = Params::main_bw6_761();
    main.validate_bw6_761().unwrap();
    main.validate_for_field::<Bw6Fr>().unwrap();
    assert_eq!(main.curve_id().unwrap(), CurveId::Bw6761);
    assert_eq!(main.label_bits, 377);
    assert_eq!(main.name_bits, 754);
    assert!(divides_field_q_minus_1::<Bw6Fr>(1u64 << 46));
    assert!(divides_field_q_minus_1::<Bw6Fr>(3));
    assert!(!divides_field_q_minus_1::<Bw6Fr>(9));

    // Valid custom profiles: U=4 (pow2), U=6 (2*3), U=12 (4*3), U=384 (128*3, MixedBluestein)
    for (u, n, k1, k2) in [
        (4usize, 8usize, 2usize, 2usize),
        (6, 12, 2, 3),
        (12, 24, 4, 3),
        (384, 16, 2, 4),
    ] {
        let p = Params::for_bw6_761_circuit(4, 4, u, n, 2, k1, k2, 2, 2, 5).unwrap();
        p.validate_bw6_761().unwrap();
    }

    // Cross-curve rejections
    assert!(Params::main_bn254().validate_bw6_761().is_err());
    assert!(Params::main_bn254().validate_for_field::<Bw6Fr>().is_err());
    assert!(Params::main_bw6_761().validate_bn254().is_err());
    assert!(
        Params::main_bw6_761()
            .validate_for_field::<ark_bn254::Fr>()
            .is_err()
    );

    // Malformed / unbounded rejections
    let mut bad = Params::toy_bw6_761();
    bad.label_bits = 254;
    bad.name_bits = 508;
    assert!(bad.validate_bw6_761().is_err());

    let mut even_g = Params::toy_bw6_761();
    even_g.g = 6;
    assert!(even_g.validate_bw6_761().is_err());

    let mut bad_beta = Params::toy_bw6_761();
    bad_beta.beta_dec = "12345".into();
    assert!(bad_beta.validate_bw6_761().is_err());

    let mut non_div_u = Params::toy_bw6_761();
    non_div_u.u = 9;
    non_div_u.products_max = 8;
    assert!(non_div_u.validate_bw6_761().is_err());

    assert!(matches!(
        Params::for_bw6_761_circuit(usize::MAX, 4, 4, 8, 2, 2, 2, 2, 2, 5),
        Err(PraxisError::InvalidParams(_))
    ));
}

#[test]
fn generic_algebra_forms_qap_and_search_on_bw6_fr() {
    // 1. Relation pad_to_params & pad_to_params_for_field
    let toy = Params::toy_bw6_761();
    let mut rel = Relation::<Bw6Fr>::new(toy.n_vars, 1);
    rel.pad_to_params_for_field(&toy).unwrap();
    assert_eq!(rel.gates.len(), toy.gates_max);
    // BN254 params rejected by Relation::<Bw6Fr>::pad_to_params
    assert!(rel.pad_to_params(&Params::toy_bn254()).is_err());

    // 2. Blake3FormOracle eval_z / eval_lam_batch with >= 16 rows and unaligned N
    let deep = Params::for_bw6_761_circuit(5, 4, 4, 64, 2, 4, 8, 2, 2, 5).unwrap();
    let seed: Seed = [0x61u8; 32];
    let fm: FormMatrix<Bw6Fr> = Blake3FormOracle.sample_forms_for::<Bw6Fr>(&deep, &seed);
    let v = expand_form_vecs(&deep, &fm);
    let x = Relation::<Bw6Fr>::witness_from_bits(&[true, false, true, false, true]);
    assert_eq!(Blake3FormOracle.eval_z(&deep, &seed, &x), z_of(&v, &x));
    for (e, v_e) in v.iter().enumerate().take(deep.n) {
        let dot: Bw6Fr = v_e.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        assert_eq!(phi(&deep, &fm, e, &x), dot);
    }
    let beta_deep = deep.beta_field::<Bw6Fr>().unwrap();
    let s_pts = [Bw6Fr::zero(), Bw6Fr::from(17u64), -beta_deep];
    let lams = Blake3FormOracle.eval_lam_batch(&deep, &seed, &s_pts);
    for (&s, got) in s_pts.iter().zip(&lams) {
        assert_eq!(got, &lam(&v, s));
    }

    // 3. QapData vs SparseQap parity on U=4, U=6, U=12, and MixedBluestein U=384
    for (u, n, k1, k2) in [
        (4usize, 8usize, 2usize, 2usize),
        (6, 12, 2, 3),
        (12, 24, 4, 3),
        (384, 8, 2, 2),
    ] {
        let params = Params::for_bw6_761_circuit(6, 4, u, n, 2, k1, k2, 2, 2, 5).unwrap();
        let (rel, x) = build_bw6_relation(&params, &[true, false, true, true, false, false]);
        let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
        let dense = QapData::<Bw6Fr>::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();

        let tau = Bw6Fr::from(1_234_567u64);
        let ev = sparse.eval_at_tau(&params, &rel, tau).unwrap();
        for i in 0..=params.n_vars {
            assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau));
            assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau));
        }
        let q_dense = dense.honest_quot(&params, &rel, &x).unwrap();
        let q_sparse = sparse.honest_quot(&params, &rel, &x).unwrap();
        assert_eq!(q_dense.hk, q_sparse.hk);
        assert_eq!(q_dense.ho, q_sparse.ho);
        assert_eq!(q_dense.r, q_sparse.r);
    }

    // 4. c_x, r_field, and search algorithms on ExpGroupsBw6761 & Bw6761Groups
    let p_search = Params::for_bw6_761_circuit(32, 4, 4, 8, 2, 2, 2, 2, 2, 1001).unwrap();
    let mut rng = StdRng::seed_from_u64(0x5EA7_0761);
    let sample = SearchSample::random(&p_search, &mut rng);
    let r_int = sample.r_int(&p_search);
    let r_f: Vec<Bw6Fr> = sample.r_field(&p_search);
    assert_eq!(r_f.len(), p_search.n_vars + 1);
    for (&ri, &rf) in r_int.iter().zip(&r_f) {
        assert_eq!(i128_to_field::<Bw6Fr>(ri), rf);
    }
    let bits: Vec<bool> = (0..p_search.n_vars).map(|i| i % 2 == 0).collect();
    let x_s = Relation::<Bw6Fr>::witness_from_bits(&bits);
    let cx = c_x(&p_search, &x_s);
    let inner: i128 = r_int
        .iter()
        .zip(&x_s)
        .map(|(&ri, &xi)| if xi.is_zero() { 0 } else { ri })
        .sum();
    assert!(((inner - cx).abs() as f64) <= 6.0 * honest_t_sigma(p_search.n_vars, p_search.g));

    // Search tests on ExpGroupsBw6761 (BSGS, Kangaroo, Parallel Kangaroo, Auto, Windowed Stage 2)
    let exp_base = ExpGroupsBw6761::enc_t(Bw6Fr::from(777_777u64));
    for t in [-500i128, -1, 0, 1, 432] {
        let target = ExpGroupsBw6761::gt_scalar_mul(&exp_base, i128_to_field::<Bw6Fr>(t));
        assert_eq!(
            find_t_bsgs::<ExpGroupsBw6761>(&target, &exp_base, 500),
            Some(t)
        );
        assert_eq!(
            find_t_kangaroo::<ExpGroupsBw6761>(&target, &exp_base, 1_000),
            Some(t)
        );
        assert_eq!(
            find_t_kangaroo_parallel::<ExpGroupsBw6761>(&target, &exp_base, 2_000, 4),
            Some(t)
        );
    }
    let out_of_range = ExpGroupsBw6761::gt_scalar_mul(&exp_base, Bw6Fr::from(501u64));
    assert_eq!(
        find_t_bsgs::<ExpGroupsBw6761>(&out_of_range, &exp_base, 500),
        None
    );

    // Stage 2 fallback (6*sigma < bound) on ExpGroupsBw6761
    let big_t = 1_500_000i128;
    let big_target = ExpGroupsBw6761::gt_scalar_mul(&exp_base, i128_to_field::<Bw6Fr>(big_t));
    assert_eq!(
        find_t_auto::<ExpGroupsBw6761>(&big_target, &exp_base, 2_000_000),
        Some(big_t)
    );
    assert_eq!(
        find_t_auto_windowed::<ExpGroupsBw6761>(&big_target, &exp_base, 4, 1_001, 2_000_000),
        Some(big_t)
    );

    // Real Bw6761Groups search
    let bw_base = Bw6761Groups::enc_t(Bw6Fr::from(42u64));
    for t in [-123i128, 0, 89] {
        let target = Bw6761Groups::gt_scalar_mul(&bw_base, i128_to_field::<Bw6Fr>(t));
        assert_eq!(find_t_bsgs::<Bw6761Groups>(&target, &bw_base, 200), Some(t));
        assert_eq!(
            find_t_kangaroo::<Bw6761Groups>(&target, &bw_base, 500),
            Some(t)
        );
    }
}

#[test]
fn buffered_encrypt_decrypt_roundtrip_exp_and_real_bw6_761() {
    let params = Params::toy_bw6_761();
    let (rel, witness) = build_bw6_relation(&params, &[true, false, true, false]);
    let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
    let qap = QapData::<Bw6Fr>::from_relation(&params, pts, &rel).unwrap();
    let pp = PublicParams::<Bw6Fr>::setup(params.clone(), rel, qap).unwrap();

    let msg: Msg = *b"buffered-bw6-761-roundtrip-msg!!";
    let mut rng = StdRng::seed_from_u64(0xBEEF_7610);

    // ExpGroupsBw6761
    let ct_exp =
        encrypt::<ExpGroupsBw6761, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();
    assert!(ct_exp.check_counts(&params));
    assert_eq!(
        decrypt::<ExpGroupsBw6761, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct_exp, &witness)
            .unwrap(),
        Some(msg)
    );

    // Real Bw6761Groups (also verify Coins / Sector consistency against ExpGroupsBw6761)
    let mut seed_d = [0u8; 32];
    seed_d.fill(0x55);
    let coins_d = Coins::<Bw6Fr>::sample_valid(&pp, &mut rng);
    let ct_exp_d = encrypt_with_coins::<ExpGroupsBw6761, _, _>(
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed_d,
        &coins_d,
    )
    .unwrap();
    let ct_real_d = encrypt_with_coins::<Bw6761Groups, _, _>(
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed_d,
        &coins_d,
    )
    .unwrap();
    assert_eq!(
        ct_real_d.gt,
        Bw6761Groups::enc_t(ct_exp_d.gt),
        "gt mismatch"
    );
    let dec_real_d =
        decrypt::<Bw6761Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct_real_d, &witness)
            .unwrap();
    assert_eq!(dec_real_d, Some(msg), "deterministic real decrypt failed");

    let ct_real =
        encrypt::<Bw6761Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();
    assert!(ct_real.check_counts(&params));
    assert_eq!(
        decrypt::<Bw6761Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct_real, &witness)
            .unwrap(),
        Some(msg)
    );

    // Wrong witness rejected
    let bad_witness = Relation::<Bw6Fr>::witness_from_bits(&[true, true, true, true]);
    assert!(
        decrypt::<Bw6761Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct_real, &bad_witness)
            .is_err()
    );
}

#[test]
fn zcpx_v1_bn254_parity_and_v2_bw6_761_streaming_roundtrips() {
    // 1. Verify ZCPX v1 BN254 remains bit-for-bit identical (102-byte header)
    {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(
            vec![(1, ark_bn254::Fr::one())],
            vec![(2, ark_bn254::Fr::one())],
        );
        rel.gates[0].linear = vec![(3, ark_bn254::Fr::one())];
        let witness = Relation::<ark_bn254::Fr>::witness_from_bits(&[true, true, true, false]);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense_qap = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp_dense = PublicParams::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x1111_2222);
        let seed = [0x33u8; 32];
        let coins = Coins::sample_valid(&pp_dense, &mut rng);
        let msg = *b"zcpx-v1-regression-check-bn254!!";

        let ct = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut v1_buf = Vec::new();
        write_ciphertext_bn254(&mut v1_buf, &params, &ct).unwrap();
        assert_eq!(WIRE_HEADER_BYTES, 102);
        assert_eq!(v1_buf.len(), wire_byte_len(&params));

        let mut v1_stream = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut v1_stream,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(v1_buf, v1_stream);
        assert_eq!(
            decrypt_streaming_bn254(
                &mut v1_stream.as_slice(),
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .unwrap(),
            Some(msg)
        );
    }

    // 2. ZCPX v2 BW6-761 streaming roundtrips:
    //    - OneByteWriter chunked IO
    //    - empty-R (all linear/empty gates) and non-zero-R
    //    - non-Send CustomOracle + unaligned N
    struct OneByteWriter<W>(W);
    impl<W: Write> Write for OneByteWriter<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            self.0.write(&buf[..1])
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    struct NonSendBw6Oracle {
        _marker: Rc<()>,
    }
    impl FormOracle<Bw6Fr> for NonSendBw6Oracle {
        fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix<Bw6Fr> {
            Blake3FormOracle.sample_forms_for::<Bw6Fr>(params, seed)
        }
    }

    // Unaligned N = 5, ring_d = 4
    let params = Params::for_bw6_761_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
    let (rel_nz, witness) = build_bw6_relation(&params, &[true, false, true, true, false]);
    let rel_empty = Relation::<Bw6Fr>::new(params.n_vars, params.gates_max);

    for (label, rel) in [("non-zero-R", rel_nz), ("zero-R", rel_empty)] {
        let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
        let sparse_qap = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();
        let pp = SparsePublicParams::<Bw6Fr>::setup(params.clone(), rel, sparse_qap).unwrap();
        let custom = NonSendBw6Oracle {
            _marker: Rc::new(()),
        };
        let msg: Msg = *b"zcpx-v2-bw6-761-onebyte-custom!!";
        let mut rng = StdRng::seed_from_u64(0x7612_0001);

        let mut sink = OneByteWriter(Vec::new());
        encrypt_streaming_bw6_761(&mut sink, &pp, &custom, &Blake3Kdf, &msg, &mut rng).unwrap();
        let wire_bytes = sink.0;
        assert_eq!(
            wire_bytes.len(),
            wire_byte_len_v2(&params, CurveId::Bw6761),
            "{label}: unexpected v2 wire byte len"
        );
        assert_eq!(&wire_bytes[0..4], &WIRE_MAGIC);
        assert_eq!(&wire_bytes[4..6], &WIRE_VERSION_V2.to_le_bytes());
        assert_eq!(wire_bytes[6], CurveId::Bw6761.as_u8());
        assert_eq!(
            &wire_bytes[7..39],
            &params_fingerprint_v2(&params, CurveId::Bw6761)
        );

        let dec = decrypt_streaming_bw6_761(
            &mut wire_bytes.as_slice(),
            &pp,
            &custom,
            &Blake3Kdf,
            &witness,
        )
        .unwrap();
        assert_eq!(dec, Some(msg), "{label}: streaming decrypt failed");
    }
}

#[test]
fn zcpx_v2_bw6_761_negative_suite() {
    let params = Params::toy_bw6_761();
    let (rel, witness) = build_bw6_relation(&params, &[true, true, false, false]);
    let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
    let dense_qap = QapData::<Bw6Fr>::from_relation(&params, pts.clone(), &rel).unwrap();
    let sparse_qap = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();
    let pp_dense = PublicParams::<Bw6Fr>::setup(params.clone(), rel.clone(), dense_qap).unwrap();
    let pp_sparse = SparsePublicParams::<Bw6Fr>::setup(params.clone(), rel, sparse_qap).unwrap();

    let mut rng = StdRng::seed_from_u64(0xBAD5_7610);
    let seed = [0x77u8; 32];
    let coins = Coins::<Bw6Fr>::sample_valid(&pp_dense, &mut rng);
    let msg: Msg = *b"negative-suite-bw6-761-zcpx-v2!!";

    let mut bytes = Vec::new();
    encrypt_streaming_bw6_761_with_coins(
        &mut bytes,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    // 1. Invalid magic
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(
        decrypt_streaming_bw6_761(
            &mut bad_magic.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );

    // 2. Unsupported version (v1 and v99)
    for ver in [WIRE_VERSION, 99u16] {
        let mut bad_ver = bytes.clone();
        bad_ver[4..6].copy_from_slice(&ver.to_le_bytes());
        assert!(
            decrypt_streaming_bw6_761(
                &mut bad_ver.as_slice(),
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );
    }

    // 3. Mismatched CurveId & unknown CurveId
    for cid in [CurveId::Bn254.as_u8(), 0u8, 255u8] {
        let mut bad_cid = bytes.clone();
        bad_cid[6] = cid;
        assert!(
            decrypt_streaming_bw6_761(
                &mut bad_cid.as_slice(),
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );
    }

    // 4. params_fingerprint_v2 mismatch (tampered bytes or different Params)
    let mut bad_fp = bytes.clone();
    bad_fp[10] ^= 0xFF;
    assert!(
        decrypt_streaming_bw6_761(
            &mut bad_fp.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );
    let mut diff_label_params = params.clone();
    diff_label_params.label_bits = 384;
    diff_label_params.name_bits = 768;
    assert_ne!(
        params_fingerprint_v2(&params, CurveId::Bw6761),
        params_fingerprint_v2(&diff_label_params, CurveId::Bw6761)
    );

    // 5. Wrong witness
    let bad_witness = Relation::<Bw6Fr>::witness_from_bits(&[true, true, true, true]);
    assert!(matches!(
        decrypt_streaming_bw6_761(
            &mut bytes.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &bad_witness
        ),
        Err(PraxisError::InvalidWitness(_))
    ));

    // 6. Tampered cm flips recovered message (authenticity/integrity of masked payload)
    let mut bad_cm = bytes.clone();
    bad_cm[71] ^= 0xAA;
    let dec_cm = decrypt_streaming_bw6_761(
        &mut bad_cm.as_slice(),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &witness,
    )
    .unwrap()
    .unwrap();
    assert_ne!(dec_cm, msg);

    // 7. Tampered GT (zeroed Fq6 rejected; random GT produces Ok(None) or wrong msg)
    let gt_offset = bytes.len() - 576;
    let mut zero_gt = bytes.clone();
    let mut zbytes = Vec::with_capacity(576);
    Bw6Fq6::zero().serialize_compressed(&mut zbytes).unwrap();
    zero_gt[gt_offset..].copy_from_slice(&zbytes);
    assert!(
        decrypt_streaming_bw6_761(
            &mut zero_gt.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );

    let mut wrong_gt = bytes.clone();
    let mut wbytes = Vec::with_capacity(576);
    Bw6761Groups::enc_t(Bw6Fr::from(999_999_999u64))
        .0
        .serialize_compressed(&mut wbytes)
        .unwrap();
    wrong_gt[gt_offset..].copy_from_slice(&wbytes);
    let res_wrong_gt = decrypt_streaming_bw6_761(
        &mut wrong_gt.as_slice(),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &witness,
    )
    .unwrap();
    assert_ne!(res_wrong_gt, Some(msg));

    // 8. Off-curve G1 & G2, and wrong-subgroup G1 & G2 (single & cancelling)
    let g1_off = WIRE_HEADER_BYTES_V2;
    let g2_off = WIRE_HEADER_BYTES_V2 + count_g1(&params) * 96;

    let bad_x_g1 = (1u64..10_000)
        .map(Bw6Fq::from)
        .find(|&x| Bw6G1Affine::get_ys_from_x_unchecked(x).is_none())
        .unwrap();
    let mut bad_g1 = Vec::new();
    bad_x_g1
        .serialize_with_flags(&mut bad_g1, SWFlags::YIsPositive)
        .unwrap();
    let mut off_g1 = bytes.clone();
    off_g1[g1_off..g1_off + 96].copy_from_slice(&bad_g1);
    assert!(
        decrypt_streaming_bw6_761(
            &mut off_g1.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );

    // Exact 2-torsion point `(1, 0)` on BW6-761 G1 (`y^2 = x^3 - 1`) must be rejected 100% of the time
    let t2_g1 = Bw6G1Affine::new_unchecked(Bw6Fq::from(1u64), Bw6Fq::from(0u64));
    assert!(t2_g1.is_on_curve() && !t2_g1.is_in_correct_subgroup_assuming_on_curve());
    let mut t2_bytes = Vec::new();
    t2_g1.serialize_compressed(&mut t2_bytes).unwrap();
    let mut bad_t2_g1 = bytes.clone();
    bad_t2_g1[g1_off..g1_off + 96].copy_from_slice(&t2_bytes);
    bad_t2_g1[g1_off + 96..g1_off + 2 * 96].copy_from_slice(&t2_bytes);
    assert!(
        decrypt_streaming_bw6_761(
            &mut bad_t2_g1.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );

    let q2 = (1u64..10_000)
        .filter_map(|k| Bw6G2Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false))
        .find(|q| {
            q.is_on_curve()
                && !q.y.is_zero()
                && !q.is_in_correct_subgroup_assuming_on_curve()
                && !(Bw6G2Projective::from(*q) * Bw6Fr::from(3u64 * 13u64))
                    .into_affine()
                    .is_in_correct_subgroup_assuming_on_curve()
        })
        .unwrap();
    let mut q2_bytes = Vec::new();
    q2.serialize_compressed(&mut q2_bytes).unwrap();
    let mut bad_sub_g2 = bytes.clone();
    bad_sub_g2[g2_off..g2_off + 96].copy_from_slice(&q2_bytes);
    assert!(
        decrypt_streaming_bw6_761(
            &mut bad_sub_g2.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );

    // 9. Truncated stream inside skipped QB/RB/GB using sparse zero-weight oracle
    struct SparseZeroWeightBw6Oracle;
    impl FormOracle<Bw6Fr> for SparseZeroWeightBw6Oracle {
        fn sample_forms(&self, p: &Params, _seed: &Seed) -> FormMatrix<Bw6Fr> {
            let mut const_col = vec![vec![Bw6Fr::zero(); p.ring_d]; p.rows];
            const_col[0][0] = Bw6Fr::one();
            let mat = vec![vec![vec![Bw6Fr::zero(); p.ring_d]; p.cols]; p.rows];
            FormMatrix { const_col, mat }
        }
    }
    let mut sparse_bytes = Vec::new();
    encrypt_streaming_bw6_761_with_coins(
        &mut sparse_bytes,
        &pp_sparse,
        &SparseZeroWeightBw6Oracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bw6_761(
            &mut sparse_bytes.as_slice(),
            &pp_sparse,
            &SparseZeroWeightBw6Oracle,
            &Blake3Kdf,
            &witness
        )
        .unwrap(),
        Some(msg)
    );
    let n_cols = params.n_vars + 1;
    let n_legs = 3 * params.k2;
    let n_cells = cell_list(&params).len();
    let qb_start = g2_off + (2 * n_legs * n_cols + 2 * n_legs) * 96;
    let rb_start = qb_start + n_cells * params.mq * 96;
    let gb_start = rb_start + (n_cells * params.wr + n_legs) * 96;
    for cut in [
        WIRE_HEADER_BYTES_V2 + 10,
        WIRE_HEADER_BYTES_V2 + (2 * params.k1 * n_cols) * 96 + 10, // inside skipped totL1
        qb_start + params.mq * 96 + 10,                            // inside skipped QB
        rb_start + params.wr * 96 + 10,                            // inside skipped RB
        gb_start + (5 * (2 * params.n - 1) - 1) * 96 + 10,         // inside skipped GB
    ] {
        assert!(
            decrypt_streaming_bw6_761(
                &mut &sparse_bytes[..cut],
                &pp_sparse,
                &SparseZeroWeightBw6Oracle,
                &Blake3Kdf,
                &witness
            )
            .is_err(),
            "truncated stream at byte {cut} must error"
        );
    }

    // 10. BN254 v2 stream rejected by BW6-761 streaming decryptor (and vice versa)
    let bn_params = Params::toy_bn254();
    let mut bn_rel = Relation::new(bn_params.n_vars, bn_params.gates_max);
    bn_rel.gates[0].add_product(
        vec![(1, ark_bn254::Fr::one())],
        vec![(2, ark_bn254::Fr::one())],
    );
    bn_rel.gates[0].linear = vec![(3, ark_bn254::Fr::one())];
    let bn_pts = RowPoints::construct_bn254(&bn_params).unwrap();
    let bn_qap = QapData::from_relation(&bn_params, bn_pts, &bn_rel).unwrap();
    let bn_pp = PublicParams::setup(bn_params.clone(), bn_rel, bn_qap).unwrap();
    let bn_ct =
        encrypt::<Bn254Groups, _, _, _>(&bn_pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();
    let mut bn_v2 = Vec::new();
    write_ciphertext_bn254_v2(&mut bn_v2, &bn_params, &bn_ct).unwrap();
    assert!(
        decrypt_streaming_bw6_761(
            &mut bn_v2.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .is_err()
    );
    let mut bw_buf = Vec::new();
    let ct_bw = read_ciphertext_bw6_761(&mut bytes.as_slice(), &params).unwrap();
    write_ciphertext_bw6_761(&mut bw_buf, &params, &ct_bw).unwrap();
    assert_eq!(bw_buf, bytes);
    assert!(count_g2(&params) > 0);
}

#[test]
fn zcpx_v2_bw6_761_small_cofactor_and_mixed_torsion_regression() {
    use ark_serialize::CanonicalDeserialize;

    let params = Params::toy_bw6_761();
    let (rel, witness) = build_bw6_relation(&params, &[true, true, false, false]);
    assert!(witness[0].is_one() && witness[1].is_one() && witness[3].is_zero());
    let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
    let sparse_qap = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();
    let pp = SparsePublicParams::<Bw6Fr>::setup(params.clone(), rel, sparse_qap).unwrap();

    let mut rng = StdRng::seed_from_u64(0xC0FA_C702);
    let seed = [0x88u8; 32];
    let coins = Coins::<Bw6Fr>::sample_valid_sparse(&pp, &mut rng);
    let msg: Msg = *b"small-cofactor-regression-bw6761";

    let mut bytes = Vec::new();
    encrypt_streaming_bw6_761_with_coins(
        &mut bytes,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    let n_cols = params.n_vars + 1;
    let n_legs = leg_list(&params).len();
    let n_cells = cell_list(&params).len();
    let g1_off = WIRE_HEADER_BYTES_V2;
    let g2_off = WIRE_HEADER_BYTES_V2 + count_g1(&params) * 96;
    let sc_off = g2_off
        + (2 * n_legs * n_cols + 2 * n_legs + n_cells * params.mq + n_cells * params.wr) * 96;

    let l1_0 = Bw6G1Affine::deserialize_compressed(&bytes[g1_off..g1_off + 96]).unwrap();
    let l1_1 = Bw6G1Affine::deserialize_compressed(&bytes[g1_off + 96..g1_off + 192]).unwrap();
    let r1_0 = Bw6G2Affine::deserialize_compressed(&bytes[g2_off..g2_off + 96]).unwrap();
    let r1_1 = Bw6G2Affine::deserialize_compressed(&bytes[g2_off + 96..g2_off + 192]).unwrap();
    let sc_0 = Bw6G2Affine::deserialize_compressed(&bytes[sc_off..sc_off + 96]).unwrap();

    let ser_g1 = |pt: Bw6G1Affine| -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        pt.serialize_compressed(&mut out).unwrap();
        out
    };
    let ser_g2 = |pt: Bw6G2Affine| -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        pt.serialize_compressed(&mut out).unwrap();
        out
    };

    let omega = ark_bw6_761::g1::Config::ENDO_COEFFS[0];
    let t2_all = [
        Bw6G1Affine::new_unchecked(Bw6Fq::from(1u64), Bw6Fq::zero()),
        Bw6G1Affine::new_unchecked(omega, Bw6Fq::zero()),
        Bw6G1Affine::new_unchecked(omega.square(), Bw6Fq::zero()),
    ];

    const H1_DIV_127: [u64; 6] = [
        0xf2608c183060c184,
        0x59b9caddc7af5ebd,
        0xd12e95d63b24f420,
        0xcd2b034799ac949b,
        0xa7a8402bafc92876,
        0x015cecbde2e6605d,
    ];
    const H2_DIV_3: [u64; 6] = [
        0xbf4c800000000027,
        0x2bb936acb0000013,
        0x420971c27271b404,
        0xed723581bedf3dc4,
        0x6427f1e41199064f,
        0x39b3261130189a27,
    ];
    const H2_DIV_13: [u64; 6] = [
        0x8e9b800000000009,
        0xf665d18a50000004,
        0xd4299067f3068c00,
        0x5e2e0c5904a9abca,
        0xefba72e5dcad28d7,
        0x0d50ba03f7682392,
    ];

    let q127 = (2u64..10_000)
        .filter_map(|k| Bw6G1Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false))
        .map(|p| {
            p.mul_bigint(Bw6Fr::MODULUS)
                .into_affine()
                .mul_bigint(H1_DIV_127)
                .into_affine()
        })
        .find(|q| !q.is_zero())
        .unwrap();
    let q3 = (1u64..10_000)
        .filter_map(|k| Bw6G2Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false))
        .map(|p| {
            p.mul_bigint(Bw6Fr::MODULUS)
                .into_affine()
                .mul_bigint(H2_DIV_3)
                .into_affine()
        })
        .find(|q| !q.is_zero())
        .unwrap();
    let q13 = (1u64..10_000)
        .filter_map(|k| Bw6G2Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false))
        .map(|p| {
            p.mul_bigint(Bw6Fr::MODULUS)
                .into_affine()
                .mul_bigint(H2_DIV_13)
                .into_affine()
        })
        .find(|q| !q.is_zero())
        .unwrap();

    let assert_rejected = |label: &str, buf: &[u8]| {
        assert!(
            read_ciphertext_bw6_761(&mut &*buf, &params).is_err(),
            "{label}: read_ciphertext_bw6_761 must reject"
        );
        for t in 0..64 {
            assert!(
                decrypt_streaming_bw6_761(&mut &*buf, &pp, &Blake3FormOracle, &Blake3Kdf, &witness)
                    .is_err(),
                "{label}: decrypt_streaming_bw6_761 passed at trial {t}"
            );
        }
    };

    for (i, t2) in t2_all.into_iter().enumerate() {
        let mut mixed = bytes.clone();
        mixed[g1_off..g1_off + 96].copy_from_slice(&ser_g1((l1_0.into_group() + t2).into_affine()));
        assert_rejected(&format!("mixed P+T2[{i}]"), &mixed);

        let mut cancel = mixed;
        cancel[g1_off + 96..g1_off + 192]
            .copy_from_slice(&ser_g1((l1_1.into_group() - t2).into_affine()));
        assert_rejected(&format!("cancelling (P0+T2[{i}], P1-T2[{i}])"), &cancel);
    }

    let mut g1_127 = bytes.clone();
    g1_127[g1_off..g1_off + 96].copy_from_slice(&ser_g1((l1_0.into_group() + q127).into_affine()));
    assert_rejected("mixed P+Q127", &g1_127);
    let mut g1_127_cancel = g1_127;
    g1_127_cancel[g1_off + 96..g1_off + 192]
        .copy_from_slice(&ser_g1((l1_1.into_group() - q127).into_affine()));
    assert_rejected("cancelling (P0+Q127, P1-Q127)", &g1_127_cancel);

    let mut sc_q3 = bytes.clone();
    sc_q3[sc_off..sc_off + 96].copy_from_slice(&ser_g2((sc_0.into_group() + q3).into_affine()));
    assert_rejected("Sc+Q3", &sc_q3);
    let mut r1_q3 = bytes.clone();
    r1_q3[g2_off..g2_off + 96].copy_from_slice(&ser_g2((r1_0.into_group() + q3).into_affine()));
    assert_rejected("R1+Q3", &r1_q3);
    let mut r1_q3_cancel = r1_q3;
    r1_q3_cancel[g2_off + 96..g2_off + 192]
        .copy_from_slice(&ser_g2((r1_1.into_group() - q3).into_affine()));
    assert_rejected("cancelling (Q0+Q3, Q1-Q3)", &r1_q3_cancel);

    let mut sc_q13 = bytes.clone();
    sc_q13[sc_off..sc_off + 96].copy_from_slice(&ser_g2((sc_0.into_group() + q13).into_affine()));
    assert_rejected("Sc+Q13", &sc_q13);
    let mut r1_q13 = bytes.clone();
    r1_q13[g2_off..g2_off + 96].copy_from_slice(&ser_g2((r1_0.into_group() + q13).into_affine()));
    assert_rejected("R1+Q13", &r1_q13);
    let mut r1_q13_cancel = r1_q13;
    r1_q13_cancel[g2_off + 96..g2_off + 192]
        .copy_from_slice(&ser_g2((r1_1.into_group() - q13).into_affine()));
    assert_rejected("cancelling (Q0+Q13, Q1-Q13)", &r1_q13_cancel);

    // Skipped unconsumed slot vs full-stream buffered validation
    let mut skipped = bytes;
    let skip_slot = g1_off + 3 * 96;
    skipped[skip_slot..skip_slot + 96].fill(0xFF);
    assert!(read_ciphertext_bw6_761(&mut skipped.as_slice(), &params).is_err());
    assert_eq!(
        decrypt_streaming_bw6_761(
            &mut skipped.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness
        )
        .unwrap(),
        Some(msg)
    );
}
