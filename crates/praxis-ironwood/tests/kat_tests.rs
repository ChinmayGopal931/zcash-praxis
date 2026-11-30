use ark_bn254::Fr;
use ark_ff::One;
use ff::Field as FfField;
use pasta_curves::pallas;
use praxis_ironwood::{
    IronwoodLeanKatBundle, KatError, PallasPointKat, PraxisLeanKatBundle, bytes32_to_hex,
    fp_from_le_hex, fp_to_le_hex, fq_from_le_hex, fq_to_le_hex, fr_from_le_hex, fr_to_le_hex,
    generate_ironwood_lean_kat_bundle, generate_praxis_lean_kat_bundle, hex_to_bytes32,
    point_to_kat, sinsemilla_s, verify_ironwood_lean_kat_bundle, verify_praxis_lean_kat_bundle,
};

const PRAXIS_KAT_JSON: &str = include_str!("../../../kats/praxis_lean_kats.json");
const IRONWOOD_KAT_JSON: &str = include_str!("../../../kats/ironwood_lean_kats.json");

fn load_praxis_bundle() -> PraxisLeanKatBundle {
    serde_json::from_str(PRAXIS_KAT_JSON).expect("checked-in praxis_lean_kats.json must parse")
}

fn load_ironwood_bundle() -> IronwoodLeanKatBundle {
    serde_json::from_str(IRONWOOD_KAT_JSON).expect("checked-in ironwood_lean_kats.json must parse")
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

#[test]
fn kat_checked_in_praxis_and_ironwood_bundles_verify_and_match_byte_for_byte() {
    let praxis = load_praxis_bundle();
    verify_praxis_lean_kat_bundle(&praxis).expect("checked-in praxis KAT bundle must verify");

    let regen_praxis = generate_praxis_lean_kat_bundle().expect("generate praxis KAT bundle");
    let regen_praxis_str = format!(
        "{}\n",
        serde_json::to_string_pretty(&regen_praxis).expect("serialize praxis KAT bundle")
    );
    assert_eq!(
        regen_praxis_str, PRAXIS_KAT_JSON,
        "generated praxis KAT JSON must match kats/praxis_lean_kats.json byte-for-byte"
    );

    let ironwood = load_ironwood_bundle();
    verify_ironwood_lean_kat_bundle(&ironwood).expect("checked-in ironwood KAT bundle must verify");

    let regen_ironwood = generate_ironwood_lean_kat_bundle().expect("generate ironwood KAT bundle");
    let regen_ironwood_str = format!(
        "{}\n",
        serde_json::to_string_pretty(&regen_ironwood).expect("serialize ironwood KAT bundle")
    );
    assert_eq!(
        regen_ironwood_str, IRONWOOD_KAT_JSON,
        "generated ironwood KAT JSON must match kats/ironwood_lean_kats.json byte-for-byte"
    );
}

#[test]
fn kat_perturbation_praxis_metadata_and_params() {
    let base = load_praxis_bundle();

    // Schema version / commit / q_dec
    let mut b = base.clone();
    b.kat_version = 99;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::SchemaVersionMismatch { .. })
    ));

    let mut b = base.clone();
    b.upstream_repo = "https://github.com/example/wrong-repo".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch {
            field: "upstream_repo",
            ..
        })
    ));

    let mut b = base.clone();
    b.upstream_commit = "0000000000000000000000000000000000000000".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch {
            field: "upstream_commit",
            ..
        })
    ));

    let mut b = base.clone();
    b.lean_toolchain = "leanprover/lean4:v4.0.0".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch {
            field: "lean_toolchain",
            ..
        })
    ));

    let mut b = base.clone();
    b.bn254_q_dec = "123".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch { .. })
    ));

    // Params perturbations (main_bn254 & toy_bn254)
    let mut b = base.clone();
    b.params[0].beta_dec = "1".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[0].beta_hex = flip_fr_hex(&b.params[0].beta_hex);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[0].t_bound_dec = "680127678908581798673".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[0].count_g1 += 1;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[0].count_g2 -= 1;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[0].g += 1; // even g
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base.clone();
    b.params[1].valid = false;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));

    let mut b = base;
    b.params.pop();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::ParamsMismatch { .. })
    ));
}

#[test]
fn kat_perturbation_praxis_row_points_and_qap() {
    let base = load_praxis_bundle();

    // RowPoints perturbations
    let mut b = base.clone();
    b.row_points.col_pt[0] = flip_fr_hex(&b.row_points.col_pt[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.rho = flip_fr_hex(&b.row_points.rho);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.delta[0] = flip_fr_hex(&b.row_points.delta[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.mu = flip_fr_hex(&b.row_points.mu);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.u += 1;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.all_points[5] = flip_fr_hex(&b.row_points.all_points[5]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    let mut b = base.clone();
    b.row_points.admissible = false;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::RowPointsMismatch { .. })
    ));

    // QAP perturbations: witness, bad_witness, relation, polys, quotient, tau evals
    let mut b = base.clone();
    b.qap.witness[3] = fr_to_le_hex(&Fr::from(0u64));
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.bad_witness = b.qap.witness.clone();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.relation.gates[0].linear[0].coeff = flip_fr_hex(&b.qap.relation.gates[0].linear[0].coeff);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.a_polys[0][0] = flip_fr_hex(&b.qap.a_polys[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.b_polys[1][0] = flip_fr_hex(&b.qap.b_polys[1][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.z0[0] = flip_fr_hex(&b.qap.z0[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.z[0] = flip_fr_hex(&b.qap.z[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.l_rho[0] = flip_fr_hex(&b.qap.l_rho[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.honest_quotient.hk[0] = flip_fr_hex(&b.qap.honest_quotient.hk[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.honest_quotient.ho[0] = flip_fr_hex(&b.qap.honest_quotient.ho[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.honest_quotient.r[1] = flip_fr_hex(&b.qap.honest_quotient.r[1]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.tau = flip_fr_hex(&b.qap.tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.a_tau[0] = flip_fr_hex(&b.qap.a_tau[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.b_tau[0] = flip_fr_hex(&b.qap.b_tau[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.z0_tau = flip_fr_hex(&b.qap.z0_tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.z_tau = flip_fr_hex(&b.qap.z_tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.l_rho_tau = flip_fr_hex(&b.qap.l_rho_tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base.clone();
    b.qap.ax_tau = flip_fr_hex(&b.qap.ax_tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));

    let mut b = base;
    b.qap.bx_tau = flip_fr_hex(&b.qap.bx_tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::QapMismatch { .. })
    ));
}

#[test]
fn kat_perturbation_praxis_kummer_and_enc_dec() {
    let base = load_praxis_bundle();

    // Kummer perturbations (inputs & outputs)
    let mut b = base.clone();
    b.kummer.beta = flip_fr_hex(&b.kummer.beta);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.a[0] = flip_fr_hex(&b.kummer.a[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.sigma_s += 1;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.sigma_a[1] = flip_fr_hex(&b.kummer.sigma_a[1]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.kmul_ab[0] = flip_fr_hex(&b.kummer.kmul_ab[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.rq_a[0] = flip_fr_hex(&b.kummer.rq_a[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.rq_mul_ab[0] = flip_fr_hex(&b.kummer.rq_mul_ab[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.form_matrix.const_col[0][0] = flip_fr_hex(&b.kummer.form_matrix.const_col[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.v_expanded[2][0] = flip_fr_hex(&b.kummer.v_expanded[2][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.x[1] = flip_fr_hex(&b.kummer.x[1]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.z[0] = flip_fr_hex(&b.kummer.z[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.u_poly[0] = flip_fr_hex(&b.kummer.u_poly[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.v_poly[0] = flip_fr_hex(&b.kummer.v_poly[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.w_key = flip_fr_hex(&b.kummer.w_key);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.lam_s = flip_fr_hex(&b.kummer.lam_s);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.lam_at_s[0] = flip_fr_hex(&b.kummer.lam_at_s[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.tie_poly_scalars[0][0] = flip_fr_hex(&b.kummer.tie_poly_scalars[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    let mut b = base.clone();
    b.kummer.tie_quot_scalars[0][0] = flip_fr_hex(&b.kummer.tie_quot_scalars[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::KummerMismatch { .. })
    ));

    // Enc/Dec perturbations (coins, outputs, ciphertext groups, dec_trace)
    let mut b = base.clone();
    b.enc_dec.coins.y[0] = flip_fr_hex(&b.enc_dec.coins.y[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.coins.search_w0 = (b.enc_dec.coins.search_w0 + 1) % 5;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.coins.tau = flip_fr_hex(&b.enc_dec.coins.tau);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.coins.om12 = flip_fr_hex(&b.enc_dec.coins.om12);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.coins.alpha = flip_fr_hex(&b.enc_dec.coins.alpha);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.coins.eps = fr_to_le_hex(&Fr::from(0u64));
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::Praxis(_))
    ));

    let mut b = base.clone();
    b.enc_dec.kappa = flip_fr_hex(&b.enc_dec.kappa);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ct_gt = flip_fr_hex(&b.enc_dec.ct_gt);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.cm_zero_kdf_hex = flip_bytes32_hex(&b.enc_dec.cm_zero_kdf_hex);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.msg_hex = flip_bytes32_hex(&b.enc_dec.msg_hex);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.form_matrix.const_col[0][0] = flip_fr_hex(&b.enc_dec.form_matrix.const_col[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.seed_hex = "00".repeat(31);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::HexDecode { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.l1[0][0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.l1[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.l2[0][0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.l2[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.tot_l1[0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.tot_l1[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.tot_l2[0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.tot_l2[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.qp[0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.qp[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.gy[0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.gy[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.rp[1] = None;
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.r1[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.r1[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.r2[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.r2[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.tot_r1[0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.tot_r1[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.tot_r2[0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.tot_r2[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.qb[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.qb[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.rb[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.rb[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.sc[0] = flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.sc[0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_plain.gb[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_plain.gb[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.ciphertext_exp.g2_alpha.gm[0][0] =
        flip_fr_hex(&b.enc_dec.ciphertext_exp.g2_alpha.gm[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.cross_scalars[0][0] = flip_fr_hex(&b.enc_dec.dec_trace.cross_scalars[0][0]);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.lam0 = flip_fr_hex(&b.enc_dec.dec_trace.lam0);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.lam1 = flip_fr_hex(&b.enc_dec.dec_trace.lam1);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.psi0 = flip_fr_hex(&b.enc_dec.dec_trace.psi0);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.psi1 = flip_fr_hex(&b.enc_dec.dec_trace.psi1);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.c_x_dec = "25".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base.clone();
    b.enc_dec.dec_trace.t_dec = "2".into();
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));

    let mut b = base;
    b.enc_dec.dec_trace.recovered_kappa = flip_fr_hex(&b.enc_dec.dec_trace.recovered_kappa);
    assert!(matches!(
        verify_praxis_lean_kat_bundle(&b),
        Err(KatError::EncDecMismatch { .. })
    ));
}

#[test]
fn kat_perturbation_ironwood_bases_poseidon_and_sinsemilla() {
    let base = load_ironwood_bundle();
    let s0_kat = point_to_kat(&sinsemilla_s(0));

    // Ironwood metadata perturbations
    let mut b = base.clone();
    b.upstream_repo = "https://github.com/example/wrong-ironwood".into();
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch {
            field: "upstream_repo",
            ..
        })
    ));

    let mut b = base.clone();
    b.lean_toolchain = "leanprover/lean4:v4.0.0".into();
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::MetadataMismatch {
            field: "lean_toolchain",
            ..
        })
    ));

    // Fixed bases & S samples
    let mut b = base.clone();
    b.fixed_bases.nullifier_k.x = flip_fp_hex(&b.fixed_bases.nullifier_k.x);
    assert!(verify_ironwood_lean_kat_bundle(&b).is_err());

    let mut b = base.clone();
    b.fixed_bases.ivk_q = b.fixed_bases.note_q.clone();
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "fixed_bases",
            ..
        })
    ));

    let mut b = base.clone();
    b.fixed_bases.sinsemilla_s_samples[0].point =
        b.fixed_bases.sinsemilla_s_samples[1].point.clone();
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "fixed_bases",
            ..
        })
    ));

    // Poseidon permute
    let mut b = base.clone();
    b.poseidon_permute[0].input[0] = flip_fp_hex(&b.poseidon_permute[0].input[0]);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_permute",
            ..
        })
    ));

    let mut b = base.clone();
    b.poseidon_permute[1].output[2] = flip_fp_hex(&b.poseidon_permute[1].output[2]);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_permute",
            ..
        })
    ));

    // Poseidon hash 2
    let mut b = base.clone();
    b.poseidon_hash_2[0].a = flip_fp_hex(&b.poseidon_hash_2[0].a);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_hash_2",
            ..
        })
    ));

    let mut b = base.clone();
    b.poseidon_hash_2[2].output = flip_fp_hex(&b.poseidon_hash_2[2].output);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "poseidon_hash_2",
            ..
        })
    ));

    // incomplete_add: output flip, null->Some, Some->null
    let mut b = base.clone();
    b.incomplete_add[0].output = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "incomplete_add",
            ..
        })
    ));

    let mut b = base.clone();
    b.incomplete_add[1].output = Some(s0_kat.clone());
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "incomplete_add",
            ..
        })
    ));

    let mut b = base.clone();
    b.incomplete_add[3].output = Some(s0_kat.clone());
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "incomplete_add",
            ..
        })
    ));

    // Explicit Some((0, 0)) rejected
    let mut b = base.clone();
    b.incomplete_add[1].output = Some(PallasPointKat {
        x: fp_to_le_hex(&pallas::Base::ZERO),
        y: fp_to_le_hex(&pallas::Base::ZERO),
    });
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::InvalidPoint { .. })
    ));

    // sinsemilla_step: valid Some->null, null->Some (including 2nd add collision), input m perturbed
    let mut b = base.clone();
    b.sinsemilla_step[0].output = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_step",
            ..
        })
    ));

    let mut b = base.clone();
    b.sinsemilla_step[4].output = Some(s0_kat.clone());
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_step",
            ..
        })
    ));

    let mut b = base.clone();
    b.sinsemilla_step[0].m += 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_step",
            ..
        })
    ));

    // sinsemilla_hash: valid Some->null, collision null->Some, chunks perturbed, output_fp perturbed
    let mut b = base.clone();
    b.sinsemilla_hash[0].output_fp = Some(flip_fp_hex(
        b.sinsemilla_hash[0].output_fp.as_ref().unwrap(),
    ));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));

    let mut b = base.clone();
    b.sinsemilla_hash[0].output_point = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));

    let mut b = base.clone();
    b.sinsemilla_hash[4].output_point = Some(s0_kat);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));

    let mut b = base;
    b.sinsemilla_hash[0].chunks[0] ^= 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "sinsemilla_hash",
            ..
        })
    ));
}

#[test]
fn kat_perturbation_ironwood_action_gadgets_and_merkle() {
    let base = load_ironwood_bundle();
    let s0_kat = point_to_kat(&sinsemilla_s(0));

    // commit_ivk
    let mut b = base.clone();
    b.commit_ivk[0].ak_x = flip_fp_hex(&b.commit_ivk[0].ak_x);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));

    let mut b = base.clone();
    b.commit_ivk[0].rivk = flip_fq_hex(&b.commit_ivk[0].rivk);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));

    let mut b = base.clone();
    b.commit_ivk[0].chunks[0] ^= 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));

    let mut b = base.clone();
    b.commit_ivk[0].output_ivk = Some(flip_fp_hex(b.commit_ivk[0].output_ivk.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "commit_ivk",
            ..
        })
    ));

    // note_commit (value, sign/coords, chunks, output, null<->Some)
    let mut b = base.clone();
    b.note_commit[0].value += 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "note_commit",
            ..
        })
    ));

    let mut b = base.clone();
    b.note_commit[0].output_cmx = Some(flip_fp_hex(b.note_commit[0].output_cmx.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "note_commit",
            ..
        })
    ));

    let mut b = base.clone();
    b.note_commit[0].gd = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "note_commit",
            ..
        })
    ));

    let mut b = base.clone();
    b.note_commit[2].output_point = Some(s0_kat);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "note_commit",
            ..
        })
    ));

    // derive_nullifier (normal + identity hit)
    let mut b = base.clone();
    b.derive_nullifier[0].psi = flip_fp_hex(&b.derive_nullifier[0].psi);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            ..
        })
    ));

    let mut b = base.clone();
    b.derive_nullifier[2].output = flip_fp_hex(&b.derive_nullifier[2].output);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            ..
        })
    ));

    let mut b = base.clone();
    b.derive_nullifier[2].cm = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            ..
        })
    ));

    let mut b = base.clone();
    b.derive_nullifier[0].cm = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "derive_nullifier",
            ..
        })
    ));

    let mut b = base.clone();
    b.derive_nullifier[0].cm = Some(PallasPointKat {
        x: fp_to_le_hex(&pallas::Base::ZERO),
        y: fp_to_le_hex(&pallas::Base::ZERO),
    });
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::InvalidPoint { .. })
    ));

    let mut b = base.clone();
    b.derive_nullifier[0].cm = Some(PallasPointKat {
        x: flip_fp_hex(&b.fixed_bases.nullifier_k.x),
        y: b.fixed_bases.nullifier_k.y.clone(),
    });
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::InvalidPoint { .. })
    ));

    // merkle_crh (including level >= 1024 non-panicking rejection)
    let mut b = base.clone();
    b.merkle_crh[0].level += 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_crh",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_crh[0].level = 1024;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_crh",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_crh[0].level = u16::MAX;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_crh",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_crh[0].output = Some(flip_fp_hex(b.merkle_crh[0].output.as_ref().unwrap()));
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_crh",
            ..
        })
    ));

    // merkle_root (leaf, pos_u32, position_bits, siblings, level_hashes, output)
    let mut b = base.clone();
    b.merkle_root[1].pos_u32 ^= 1;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_root[1].pos_u32 ^= 1;
    b.merkle_root[1].position_bits[0] = !b.merkle_root[1].position_bits[0];
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_root[1].position_bits[0] = !b.merkle_root[1].position_bits[0];
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_root[1].siblings[15] = flip_fp_hex(&b.merkle_root[1].siblings[15]);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_root[1].level_hashes[10] = flip_fp_hex(&b.merkle_root[1].level_hashes[10]);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base.clone();
    b.merkle_root[1].output = None;
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));

    let mut b = base;
    b.merkle_root[0].leaf_cmx = flip_fp_hex(&b.merkle_root[0].leaf_cmx);
    assert!(matches!(
        verify_ironwood_lean_kat_bundle(&b),
        Err(KatError::IronwoodMismatch {
            section: "merkle_root",
            ..
        })
    ));
}
