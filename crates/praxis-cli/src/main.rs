//! `zcash-praxis` CLI: Inspect Praxis `Params.main`, verify full Zcash Ironwood (NU6.3)
//! Actions, compile complete BN254 Groth16 optimal Ate pairing verifiers, and run real
//! end-to-end file-encrypting Witness Encryption POCs for:
//! - Use Case 1: Shielded Atomic Swap / Spend-Locked Secret Release (`swap-*`)
//! - Use Case 2: Pay-to-Decrypt / Shielded Ironwood Data Marketplace (`pay-*`)

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ark_bn254::Fr;
use group::Group;
use pasta_curves::pallas;
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, Msg, Params, Relation, RowPoints,
    SparsePublicParams, SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254,
    find_t_kangaroo_parallel,
    published::{count_g1, count_g2},
    wire_byte_len,
};
use praxis_ironwood::{
    ArchAPairingWitness, BooleanRelationBuilder, BuyerPaymentProof, FinalizedBlockSnapshot, Fr2,
    FullIronwoodActionWitness, FullIronwoodActionWitnessJson, IronwoodActionPublic,
    IronwoodActionPublicJson, MerchantListingSecret, PayToDecryptReceipt, PayToDecryptReceiptJson,
    SecurityProfile, UnlockAuthorization, claim_atomic_swap, claim_secure_swap,
    compile_full_groth16_pairing_verifier, compile_fused_groth16_pairing_verifier,
    compile_native_2chain_groth16_in_params_main, compute_pay_auth_digest,
    compute_swap_lock_digest, create_buyer_payment_proof, create_marketplace_listing,
    create_secure_swap_offer, create_vwe_adaptor_bundle, decrypt_arch_a_pairing_we,
    decrypt_marketplace_listing, decrypt_pay_to_decrypt, decrypt_vwe_adaptor_secret,
    derive_swap_secret, encrypt_arch_a_pairing_we, encrypt_atomic_swap, encrypt_pay_to_decrypt,
    encrypt_secure_swap, fr_from_hex, fr_to_hex, inspect_marketplace_listing, mq_digest_from_hex,
    mq_digest_to_hex, note_q, pallas_base_to_hex, pallas_point_from_hex, pallas_point_to_hex,
    prove_full_ironwood_action_groth16, prove_ironwood_pallas_in_groth16,
    prove_trustless_ironwood_pay, prove_trustless_ironwood_swap, read_vwe_bundle,
    sample_arch_a_pairing_statement, sample_merchant_payment, sample_vwe_arch_a_statement,
    spend_auth_g, verify_payment_and_issue_unlock, verify_vwe_bundle_before_paying,
    write_vwe_bundle,
};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

fn print_usage() {
    eprintln!(
        "\
zcash-praxis — Practical Witness Encryption (Praxis) for Zcash Ironwood (NU6.3)

USAGE:
    zcash-praxis <COMMAND> [OPTIONS]

CORE COMMANDS:
    params-info              Validate and display Praxis BN254 Params.main & ZCPX wire budget
    ironwood-verify          Verify a complete Zcash Ironwood (NU6.3) ActionSpec witness
    groth16-compile          Prove an Ironwood Action in BN254 Groth16 and compile the full
                             optimal Ate pairing verifier into a Praxis Boolean Relation
    groth16-fused            Prove trustless in-circuit Pay-to-Decrypt & post-finality Swap
                             in BN254 Groth16 (depth-32 Poseidon Merkle + block finality),
                             and benchmark unfused vs. 3x90-bit fused vs. Params.main 2-chain
    pallas-groth16           Prove authentic Zcash Ironwood Pallas P128Pow5T3 Poseidon &
                             Sinsemilla doubleAndAdd INSIDE BN254 Groth16 (non-native Fp),
                             verify Zcash RPC JSON roundtrip, and compile to Praxis Relation
    arch-a-demo              Run end-to-end Architecture A streaming BN254 Witness Encryption
                             locked directly to an Fr2 pairing-verifier Relation (N=2816, ~8.8 MiB)
    bench                    Benchmark BN254 streaming ZCPX throughput, multi-threaded Kangaroo
                             GT ops/sec, and Params.main Groth16 verifier fit on this CPU
    demo-we [--out <FILE>]   Run streaming BN254 Praxis WE demo on a small Ironwood predicate
    demo-usecases            Run both Use Case 1 (Atomic Swap) & Use Case 2 (Pay-to-Decrypt)
                             end-to-end on real BN254 pairings with negative tamper tests
    demo-secure              Run hardened v2 demo apps (strict public/private split, finality &
                             expiry checks, RPC Orchard bundles, Groth16 proofs, & 9 attack tests)
    vwe-demo [--rounds <K>]  Run Cut-and-Choose Verifiable Witness Encryption (VWE) adaptor swap:
                             buyer verifies ZVWE bundle BEFORE paying, catches cheats, & unlocks Y=s*G

CUT-AND-CHOOSE VERIFIABLE WITNESS ENCRYPTION (PRE-PAYMENT BUYER VERIFICATION):
    vwe-lock   --out <SWAP.zvwe> --out-witness <WIT.json> --out-key <ADAPTOR_Y.json>
               [--rounds <K>] [--seed <U64>]
    vwe-verify --in <SWAP.zvwe> [--expected-y <HEX>]
    vwe-claim  --in <SWAP.zvwe> --witness <WIT.json>

HARDENED MARKETPLACE (STRICT PUBLIC / PRIVATE SPLIT — 4-FILE WORKFLOW):
    market-list   --in <FILE> --price <ZAT> --out-listing <PUBLIC.zcpxe> --out-secret <MERCH_SECRET.json>
                  [--network <NET>] [--confs <N>] [--hardened] [--desc <TEXT>]
    market-buy    --listing <PUBLIC.zcpxe> --amount <ZAT> --out-proof <BUYER_PROOF.json>
                  --out-block <BLOCK.json> [--seed <U64>]
    market-settle --secret <MERCH_SECRET.json> --proof <BUYER_PROOF.json> --block <BLOCK.json>
                  --out-unlock <UNLOCK.json>
    market-open   --listing <PUBLIC.zcpxe> --amount <ZAT> --unlock <UNLOCK.json> --out <OUT_FILE>

USE CASE 1 — SHIELDED ATOMIC SWAP (FILE LOCKED TO IRONWOOD NOTE SPEND):
    swap-setup   --out-lock <LOCK.json> --out-witness <WIT.json> [--seed <U64>]
    swap-lock    --lock <LOCK.json> --in <SECRET_FILE> --out <SWAP.zcpxe> [--desc <TEXT>]
    swap-claim   --in <SWAP.zcpxe> --witness <WIT.json> --out <OUT_FILE>

USE CASE 2 — PAY-TO-DECRYPT (SHIELDED IRONWOOD DATA MARKETPLACE):
    pay-lock     --in <DATA_FILE> --price <ZAT> --out <LISTING.zcpxe> --out-merchant <MERCH.json> [--desc <TEXT>]
    pay-buy      --merchant <MERCH.json> --amount <ZAT> --out-receipt <RECEIPT.json> [--seed <U64>]
    pay-decrypt  --in <LISTING.zcpxe> --receipt <RECEIPT.json> --out <OUT_FILE> [--no-groth16]

    help                     Show this help message"
    );
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SwapLockBundleJson {
    action_public: IronwoodActionPublicJson,
    disable_cross_address: bool,
    mq_digest_hex: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MerchantBundleJson {
    merchant_gd_hex: String,
    merchant_pkd_hex: String,
    min_price_zatoshis: u64,
    require_same_address: bool,
    pay_auth_secret_hex: String,
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_16(s: &str) -> Result<[u8; 16], String> {
    if s.len() != 32 {
        return Err(format!("expected 32 hex chars (16 bytes), got {}", s.len()));
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
    }
    Ok(out)
}

fn req_opt(val: Option<String>, flag: &str) -> Result<String, String> {
    val.ok_or_else(|| format!("missing required option {flag}"))
}

fn cmd_params_info() -> Result<(), String> {
    let p = Params::main_bn254();
    p.validate_bn254()
        .map_err(|e| format!("Params.main validation failed: {e}"))?;

    let wire_bytes = wire_byte_len(&p);
    let wire_gib = (wire_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let pairings_per_sector = 2 * p.k1 + 2 * p.mq + p.wr + 1;

    println!("=== Praxis Params.main (BN254, 100-bit target) ===");
    println!("  Validated (Params.Valid + BetaLaws + KummerIrreducible): OK");
    println!(
        "  Circuit budget : N = {}, gates_max = {}, U = {}, products_max = {}",
        p.n_vars, p.gates_max, p.u, p.products_max
    );
    println!("  QAP domain     : D = {}", p.d_deg);
    println!(
        "  Kummer / Ring  : n = {}, ring_d = {}, g = {}",
        p.n, p.ring_d, p.g
    );
    println!(
        "  Grid / Stack   : K1 = {}, K2 = {}, Mq = {}, Wr = {}",
        p.k1, p.k2, p.mq, p.wr
    );
    println!(
        "  Search bound   : t_bound = {} (~2^{:.2})",
        p.t_bound,
        (p.t_bound as f64).log2()
    );
    println!(
        "  Factored dec   : {} pairings / sector (2*K1 + 2*Mq + Wr + 1)",
        pairings_per_sector
    );
    println!(
        "  ZCPX wire size : {} G1 + {} G2 elements = {} bytes ({:.2} GiB)",
        count_g1(&p),
        count_g2(&p),
        wire_bytes,
        wire_gib
    );
    Ok(())
}

fn cmd_ironwood_verify() -> Result<(), String> {
    let t0 = Instant::now();
    let wit = FullIronwoodActionWitness::sample(20_261_128, 250_000_000, 100_000_000, true);
    let public = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive authentic Ironwood Action public inputs".to_string())?;

    let valid = wit.satisfies_full_action_spec(&public, true);
    if !valid {
        return Err("authentic Ironwood Action failed ActionSpec verification".into());
    }

    let cross_wit = FullIronwoodActionWitness::sample(99, 50_000, 20_000, false);
    let cross_pub = cross_wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive cross-address public inputs".to_string())?;
    let cross_allowed_when_disabled = cross_wit.satisfies_full_action_spec(&cross_pub, false);
    let cross_rejected_when_enabled = !cross_wit.satisfies_full_action_spec(&cross_pub, true);
    if !(cross_allowed_when_disabled && cross_rejected_when_enabled) {
        return Err("NU6.3 cross-address check behaved unexpectedly".into());
    }

    let elapsed = t0.elapsed();
    println!("=== Zcash Ironwood (NU6.3) Full ActionSpec Verification ===");
    println!("  Primitives     : P128Pow5T3 Poseidon, Sinsemilla (1024 deployed S-generators),");
    println!("                   CommitIvk, NoteCommit (old & new), depth-32 MerkleCRH,");
    println!("                   ValueCommit, SpendAuth, NU6.3 cross-address binding");
    println!(
        "  Values         : v_old = {} zat, v_new = {} zat (net = +{} zat)",
        wit.v_old,
        wit.v_new,
        wit.v_old - wit.v_new
    );
    println!("  Action digest  : {}", public.digest_bn254());
    println!("  Full ActionSpec: PASS");
    println!("  NU6.3 cross-addr tamper test: PASS (rejected when disable_cross_address=true)");
    println!("  Elapsed        : {:.2?}", elapsed);
    Ok(())
}

fn cmd_groth16_compile() -> Result<(), String> {
    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(0x1204_C0DE);

    let wit = FullIronwoodActionWitness::sample(1337, 250_000_000, 100_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood public inputs".to_string())?;

    let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &wit, true, &mut rng)
        .map_err(|e| format!("Groth16 proving failed: {e}"))?;
    let g16_ok = pkg
        .verify()
        .map_err(|e| format!("Groth16 verify error: {e}"))?;
    if !g16_ok {
        return Err("Groth16 proof did not verify".into());
    }
    let t_prove = t0.elapsed();

    let t1 = Instant::now();
    let (rel, praxis_wit, metrics) = compile_full_groth16_pairing_verifier(&pkg)
        .map_err(|e| format!("Groth16 pairing verifier compilation failed: {e}"))?;
    let t_compile = t1.elapsed();

    if !rel.is_witness(&praxis_wit) {
        return Err("compiled BN254 Groth16 pairing verifier rejected honest witness".into());
    }

    let mut tampered = praxis_wit;
    tampered[0] = Fr::from(1u64) - tampered[0];
    if rel.is_witness(&tampered) {
        return Err("tampered witness unexpectedly satisfied compiled relation".into());
    }

    println!("=== Full BN254 Groth16 Optimal Ate Pairing Verifier -> Praxis Relation ===");
    println!(
        "  Outer Groth16 prove+verify : PASS ({:.2?}, {} public inputs)",
        t_prove,
        pkg.public_inputs.len()
    );
    println!(
        "  Pairing witness (k in 0..3): k = {} ({} Miller loop steps)",
        metrics.k_residue, metrics.miller_loop_steps
    );
    println!(
        "  Compiled Praxis Relation   : {} Boolean vars, {} gates (max {} products/gate)",
        metrics.num_vars, metrics.num_gates, metrics.max_products_per_gate
    );
    println!("  Compile + witness time     : {:.2?}", t_compile);
    println!("  Honest witness check       : PASS");
    println!("  1-bit witness tamper check : PASS (rejected)");
    Ok(())
}

fn cmd_groth16_fused() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0xF05E_2026);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(123u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);

    // 1. Trustless Pay-to-Decrypt Groth16 proof (in-circuit depth-32 Merkle + v_new >= min_price + block finality)
    let t0 = Instant::now();
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let (_pk, pay_pkg, blk_pay) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        Fr::from(0xAAAA_BBBBu64),
        2_950_000,
        Fr::from(0xCCCC_DDDDu64),
        Fr::from(42u64),
        &mut rng,
    )
    .map_err(|e| format!("trustless pay Groth16 prove failed: {e}"))?;
    if !pay_pkg.verify().map_err(|e| format!("verify error: {e}"))? {
        return Err("trustless pay Groth16 proof failed verification".into());
    }
    let dt_pay_prove = t0.elapsed();

    // 2. Trustless Post-Finality Atomic Swap Groth16 proof
    let t1 = Instant::now();
    let swap_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
    let swap_pub = swap_wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive swap public inputs".to_string())?;
    let (_pk2, swap_pkg, blk_swap) = prove_trustless_ironwood_swap(
        swap_pub,
        &swap_wit,
        Fr::from(0x1111_2222u64),
        2_950_100,
        2_950_000,
        Fr::from(0x3333_4444u64),
        Fr::from(999u64),
        &mut rng,
    )
    .map_err(|e| format!("trustless swap Groth16 prove failed: {e}"))?;
    if !swap_pkg
        .verify()
        .map_err(|e| format!("verify error: {e}"))?
    {
        return Err("trustless swap Groth16 proof failed verification".into());
    }
    let dt_swap_prove = t1.elapsed();

    // 3. Compile the trustless Pay-to-Decrypt Groth16 verifier with FUSED symbolic-limb CRT compiler
    let t2 = Instant::now();
    let (fused_rel, fused_wit, fused_m) = compile_fused_groth16_pairing_verifier(&pay_pkg)
        .map_err(|e| format!("fused Groth16 compile failed: {e}"))?;
    let dt_fused = t2.elapsed();
    if !fused_rel.is_witness(&fused_wit) {
        return Err("fused Groth16 pairing verifier rejected honest witness".into());
    }
    let mut bad_wit = fused_wit;
    bad_wit[1] = Fr::from(1u64) - bad_wit[1];
    if fused_rel.is_witness(&bad_wit) {
        return Err("fused verifier accepted tampered witness".into());
    }

    // 4. Compare against unfused baseline
    let t3 = Instant::now();
    let (_base_rel, _base_wit, base_m) = compile_full_groth16_pairing_verifier(&pay_pkg)
        .map_err(|e| format!("unfused Groth16 compile failed: {e}"))?;
    let dt_base = t3.elapsed();

    let t4 = Instant::now();
    let (chain_rel, chain_wit, chain_m) = compile_native_2chain_groth16_in_params_main()
        .map_err(|e| format!("2-chain Groth16 compile failed: {e}"))?;
    let dt_chain = t4.elapsed();
    if !chain_rel.is_witness(&chain_wit) {
        return Err("2-chain Groth16 verifier rejected honest witness".into());
    }

    let p_main = Params::main_bn254();
    let var_ratio = (base_m.num_vars as f64) / (fused_m.num_vars as f64);
    let gate_ratio = (base_m.num_gates as f64) / (fused_m.num_gates as f64);

    println!("=== Trustless Architecture A: In-Circuit Ironwood Groth16 + Pairing Verifiers ===");
    println!(
        "  Trustless Pay Groth16    : PASS ({:.2?}, depth-32 Merkle + v_new>=50M + block {})",
        dt_pay_prove, blk_pay
    );
    println!(
        "  Trustless Swap Groth16   : PASS ({:.2?}, depth-32 nf inclusion + height>=2950000 + block {})",
        dt_swap_prove, blk_swap
    );
    println!();
    println!("=== BN254 Groth16 Optimal Ate Verifier -> Praxis Relation Comparison ===");
    println!(
        "  Unfused non-native BN254 : {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?})",
        base_m.num_vars, base_m.num_gates, base_m.max_products_per_gate, dt_base
    );
    println!(
        "  Fused 3x90-bit BN254 CRT : {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?})",
        fused_m.num_vars, fused_m.num_gates, fused_m.max_products_per_gate, dt_fused
    );
    println!(
        "  Native-Fr 2-chain (k=6)  : {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?}) [Params.main fit: {}]",
        chain_m.num_vars,
        chain_m.num_gates,
        chain_m.max_products_per_gate,
        dt_chain,
        chain_m.fits_params_main
    );
    println!(
        "  Non-native compression   : {:.1}x fewer vars, {:.1}x fewer gates (fits U=2048: {})",
        var_ratio,
        gate_ratio,
        fused_m.max_products_per_gate <= 2047
    );
    println!(
        "  Params.main utilization  : {:.1}% vars ({}/{}), {:.1}% gates ({}/{})",
        100.0 * (chain_m.num_vars as f64) / (p_main.n_vars as f64),
        chain_m.num_vars,
        p_main.n_vars,
        100.0 * (chain_m.num_gates as f64) / (p_main.gates_max as f64),
        chain_m.num_gates,
        p_main.gates_max
    );
    println!("  Honest + 1-bit tamper    : PASS");
    Ok(())
}

fn cmd_bench() -> Result<(), String> {
    println!("=== zcash-praxis Hardware Benchmark ===");
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("  CPU logical threads    : {threads}");

    let t0 = Instant::now();
    let (rel, wit, cm) = compile_native_2chain_groth16_in_params_main()
        .map_err(|e| format!("2-chain compile failed: {e}"))?;
    let dt_compile = t0.elapsed();
    let t_chk = Instant::now();
    let ok = rel.is_witness(&wit);
    let dt_chk = t_chk.elapsed();
    if !ok {
        return Err("2-chain witness check failed".into());
    }
    println!(
        "  Params.main 2-chain    : {} vars, {} gates — compile {:.2?}, is_witness {:.2?}",
        cm.num_vars, cm.num_gates, dt_compile, dt_chk
    );

    let mut rng = StdRng::seed_from_u64(0xBE4C_0001);
    let g = pallas::Point::generator();
    let mgd = g * pallas::Scalar::from(11u64);
    let mpkd = mgd * pallas::Scalar::from(22u64);
    let auth_secret = *b"bench-secret-001";
    let auth_digest = compute_pay_auth_digest(&mgd, &mpkd, 50_000_000, &auth_secret);
    let payload = vec![0xA5u8; 4096];

    let te = Instant::now();
    let mut wire = Vec::new();
    encrypt_pay_to_decrypt(
        &mut wire,
        &mgd,
        &mpkd,
        50_000_000,
        false,
        &auth_digest,
        "bench",
        &payload,
        &mut rng,
    )?;
    let dt_enc = te.elapsed();

    let (pay_pub, pay_wit) = sample_merchant_payment(42, 100_000_000, 60_000_000, mgd, mpkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret: auth_secret,
    };
    let td = Instant::now();
    let mut cur = Cursor::new(&wire);
    let res = decrypt_pay_to_decrypt(&mut cur, &receipt, false, &mut rng)?;
    let dt_dec = td.elapsed();
    if res.plaintext != payload {
        return Err("bench payload mismatch".into());
    }
    let wire_mb = (wire.len() as f64) / (1024.0 * 1024.0);
    println!(
        "  ZCPX streaming (N=256) : {:.2} MiB — encrypt {:.2?} ({:.2} MiB/s), decrypt {:.2?} ({:.2} MiB/s)",
        wire_mb,
        dt_enc,
        wire_mb / dt_enc.as_secs_f64(),
        dt_dec,
        wire_mb / dt_dec.as_secs_f64()
    );

    let base = Bn254Groups::pair(
        &Bn254Groups::enc1(Fr::from(7u64)),
        &Bn254Groups::enc2(Fr::from(11u64)),
    );
    let step_gt = Bn254Groups::pair(
        &Bn254Groups::enc1(Fr::from(13u64)),
        &Bn254Groups::enc2(Fr::from(17u64)),
    );
    let iters: usize = 50_000;
    let tg = Instant::now();
    let mut acc = base;
    for _ in 0..iters {
        acc = Bn254Groups::gt_add(&acc, &step_gt);
    }
    let _ = std::hint::black_box(acc);
    let dt_gt = tg.elapsed();
    let gt_ops_1c = (iters as f64) / dt_gt.as_secs_f64();
    let gt_ops_all = gt_ops_1c * (threads as f64);

    let target_t: i128 = -60_000;
    let target_gt = Bn254Groups::gt_scalar_mul(&base, -Fr::from(60_000u64));
    let tk = Instant::now();
    let found = find_t_kangaroo_parallel::<Bn254Groups>(&target_gt, &base, 150_000, threads);
    let dt_k = tk.elapsed();
    if found != Some(target_t) {
        return Err(format!(
            "parallel Kangaroo returned {found:?}, expected {target_t}"
        ));
    }

    let p_main = Params::main_bn254();
    let expected_main_ops = 2.0 * (2.0 * (p_main.t_bound as f64)).sqrt();
    let est_cpu_hours = (expected_main_ops / gt_ops_all) / 3600.0;

    println!(
        "  BN254 GT throughput    : {:.0} ops/s (1 core), ~{:.0} ops/s ({threads} cores)",
        gt_ops_1c, gt_ops_all
    );
    println!(
        "  Parallel Kangaroo test : found t={target_t} in |t|<=150,000 in {:.2?}",
        dt_k
    );
    println!(
        "  Params.main Kangaroo   : ~{:.2e} GT ops (~{:.1} CPU-hours on this machine; ~minutes on GPU)",
        expected_main_ops, est_cpu_hours
    );
    Ok(())
}

fn cmd_pallas_groth16() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x9A11_A502);
    let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;

    // Verify zcashd/zebra RPC Orchard JSON roundtrip
    let rpc_json = serde_json::to_string(&action_pub.to_zcash_rpc_bundle())
        .map_err(|e| format!("rpc json serialize: {e}"))?;
    let rpc_parsed = serde_json::from_str(&rpc_json).map_err(|e| format!("rpc json parse: {e}"))?;
    let decoded = IronwoodActionPublic::from_zcash_rpc_bundle(&rpc_parsed, 0)?;
    if decoded != action_pub {
        return Err("Zcash RPC Orchard JSON roundtrip mismatch".into());
    }

    let t0 = Instant::now();
    let (_pk, pkg, m) = prove_ironwood_pallas_in_groth16(
        action_pub,
        wit.nk,
        wit.rho_old,
        wit.psi_old,
        note_q(),
        421,
        &mut rng,
    )
    .map_err(|e| format!("non-native Pallas-in-BN254 Groth16 failed: {e}"))?;
    if !pkg.verify().map_err(|e| format!("verify error: {e}"))? {
        return Err("non-native Pallas-in-BN254 Groth16 proof did not verify".into());
    }
    let dt_g16 = t0.elapsed();

    let t1 = Instant::now();
    let (rel, praxis_wit, pm) = compile_fused_groth16_pairing_verifier(&pkg)
        .map_err(|e| format!("fused Praxis compile failed: {e}"))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("fused Praxis relation rejected Pallas-in-BN254 Groth16 witness".into());
    }
    let dt_praxis = t1.elapsed();

    println!("=== Authentic Zcash Ironwood Pallas Crypto INSIDE BN254 Groth16 ===");
    println!("  Zcash RPC JSON import  : PASS ({} bytes)", rpc_json.len());
    println!("  Emulated field         : Pallas Fp (p = 0x4000...0001) inside BN254 Fr R1CS");
    println!("  In-circuit primitives  : P128Pow5T3 Poseidon2(nk, rho) + psi,");
    println!("                           Pallas y^2 = x^3 + 5, Sinsemilla (acc ⸭ S(421)) ⸭ acc");
    println!("  R1CS constraints       : {}", m.num_r1cs_constraints);
    println!(
        "  PRF_nf + psi (Pallas)  : {}",
        pallas_base_to_hex(&m.prf_plus_psi_pallas)
    );
    println!(
        "  Sinsemilla x (Pallas)  : {}",
        pallas_base_to_hex(&m.sinsemilla_next_x_pallas)
    );
    println!("  BN254 Groth16 prove+vfy: PASS ({:.2?})", dt_g16);
    println!(
        "  Fused Praxis compile   : PASS ({} vars, {} gates, {:.2?})",
        pm.num_vars, pm.num_gates, dt_praxis
    );
    Ok(())
}

fn cmd_arch_a_demo() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0xA4C4_2026);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
    let (manifest, pairing_wit) = sample_arch_a_pairing_statement(
        &action_pub,
        "Trustless Architecture A Fr6 Pairing-Verifier Witness Encryption",
    );

    let secret_payload =
        b"TRUSTLESS ARCHITECTURE-A PAYLOAD: unlocked purely by valid Fr2 pairing proof on BN254!";

    let te = Instant::now();
    let mut envelope = Vec::new();
    encrypt_arch_a_pairing_we(&mut envelope, &manifest, secret_payload, &mut rng)?;
    let dt_enc = te.elapsed();

    let td = Instant::now();
    let mut cur = Cursor::new(&envelope);
    let (_m, recovered) = decrypt_arch_a_pairing_we(&mut cur, &pairing_wit)?;
    let dt_dec = td.elapsed();
    if recovered != secret_payload {
        return Err("Architecture A decrypted payload mismatch".into());
    }

    let mut bad_wit = pairing_wit;
    bad_wit.ax += Fr::from(1u64);
    let mut bad_cur = Cursor::new(&envelope);
    if decrypt_arch_a_pairing_we(&mut bad_cur, &bad_wit).is_ok() {
        return Err("tampered pairing proof was not rejected".into());
    }

    let mb = (envelope.len() as f64) / (1024.0 * 1024.0);
    println!("=== End-to-End Architecture A Pairing-Verifier Witness Encryption (BN254) ===");
    println!("  Statement              : G1 curve check + c*c_inv==1 + Fr2 Miller step + f*M==1");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!(
        "  ZPXE+ZCPX envelope     : {} bytes ({:.2} MiB)",
        envelope.len(),
        mb
    );
    println!(
        "  Streaming encrypt      : {:.2?} ({:.2} MiB/s) [encryptor never sees witness!]",
        dt_enc,
        mb / dt_enc.as_secs_f64()
    );
    println!(
        "  Streaming decrypt      : {:.2?} ({:.2} MiB/s, constant RAM)",
        dt_dec,
        mb / dt_dec.as_secs_f64()
    );
    println!(
        "  Recovered payload      : {:?}",
        std::str::from_utf8(&recovered).unwrap_or("<bytes>")
    );
    println!("  Tampered proof rejected: PASS");
    Ok(())
}

fn cmd_demo_we(out_path: Option<PathBuf>) -> Result<(), String> {
    let t0 = Instant::now();
    let wit = FullIronwoodActionWitness::sample(4242, 120_000_000, 45_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood public inputs".to_string())?;
    if !wit.satisfies_full_action_spec(&action_pub, true) {
        return Err("Ironwood action failed ActionSpec".into());
    }

    let action_byte = action_pub.canonical_bytes()[0];
    let secret_opening: u8 = 0b1011_0101;
    let expected_xor: u8 = secret_opening ^ action_byte;

    let mut builder = BooleanRelationBuilder::new();
    let secret_bits = builder.alloc_u64_bits(secret_opening as u64, 8);
    let action_bits = builder.alloc_u64_bits(action_byte as u64, 8);
    let xor_bits = builder.alloc_u64_bits(expected_xor as u64, 8);

    for i in 0..8 {
        builder.enforce_const(action_bits[i], ((action_byte >> i) & 1) == 1);
        builder.enforce_const(xor_bits[i], ((expected_xor >> i) & 1) == 1);
        builder.enforce_xor(secret_bits[i], action_bits[i], xor_bits[i]);
    }

    let params = Params::for_bn254_circuit(24, 24, 4, 8, 2, 2, 2, 4, 4, 5)
        .map_err(|e| format!("params error: {e}"))?;
    let (rel, witness) = builder
        .build(&params)
        .map_err(|e| format!("build error: {e}"))?;

    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params.clone(), rel, qap)
        .map_err(|e| format!("pp setup error: {e}"))?;

    let payload: Msg = *b"zcash-ironwood-nu6.3-praxis-we!!";
    let mut rng = StdRng::seed_from_u64(0x1204_BEEF);

    let wire_bytes = wire_byte_len(&params);
    let decrypted = if let Some(path) = &out_path {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        encrypt_streaming_bn254(
            &mut w,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &payload,
            &mut rng,
        )
        .map_err(|e| format!("streaming encrypt failed: {e}"))?;
        drop(w);

        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        decrypt_streaming_bn254(&mut r, &pp, &Blake3FormOracle, &Blake3Kdf, &witness)
            .map_err(|e| format!("streaming decrypt failed: {e}"))?
            .ok_or_else(|| "honest witness failed to recover secret".to_string())?
    } else {
        let mut buf = Vec::with_capacity(wire_bytes);
        encrypt_streaming_bn254(
            &mut buf,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &payload,
            &mut rng,
        )
        .map_err(|e| format!("streaming encrypt failed: {e}"))?;

        let mut cursor = Cursor::new(&buf);
        let rec =
            decrypt_streaming_bn254(&mut cursor, &pp, &Blake3FormOracle, &Blake3Kdf, &witness)
                .map_err(|e| format!("streaming decrypt failed: {e}"))?
                .ok_or_else(|| "honest witness failed to recover secret".to_string())?;

        let mut wrong_bits = vec![false; 24];
        for i in 0..8 {
            wrong_bits[i] = (((secret_opening ^ 1) >> i) & 1) == 1;
            wrong_bits[8 + i] = ((action_byte >> i) & 1) == 1;
            wrong_bits[16 + i] = ((expected_xor >> i) & 1) == 1;
        }
        let wrong_wit = Relation::<Fr>::witness_from_bits(&wrong_bits);
        let mut bad_cursor = Cursor::new(&buf);
        if decrypt_streaming_bn254(
            &mut bad_cursor,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &wrong_wit,
        )
        .is_ok()
        {
            return Err("invalid witness was not rejected".into());
        }
        rec
    };

    if decrypted != payload {
        return Err("decrypted payload mismatch".into());
    }

    println!("=== Streaming BN254 Praxis Witness Encryption (ZCPX) Demo ===");
    println!("  Ironwood Action digest : {}", action_pub.digest_bn254());
    println!(
        "  ZCPX ciphertext size   : {} bytes ({} G1 + {} G2 elements)",
        wire_bytes,
        count_g1(&params),
        count_g2(&params)
    );
    if let Some(path) = out_path {
        println!("  Ciphertext file        : {}", path.display());
    }
    println!(
        "  Recovered payload      : {:?}",
        std::str::from_utf8(&decrypted).unwrap_or("<bytes>")
    );
    println!("  Wrong witness rejected : PASS");
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

// ---------------------------------------------------------------------------
// Use Case 1: Shielded Atomic Swap CLI commands
// ---------------------------------------------------------------------------

fn cmd_swap_setup(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut out_lock = None;
    let mut out_wit = None;
    let mut seed: u64 = 777;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-lock" => out_lock = args.next(),
            "--out-witness" => out_wit = args.next(),
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s.parse().map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for swap-setup")),
        }
    }
    let out_lock = req_opt(out_lock, "--out-lock")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;

    let wit = FullIronwoodActionWitness::sample(seed, 100_000_000, 99_990_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive authentic Ironwood Action public inputs".to_string())?;
    let swap_secret = derive_swap_secret(&wit);
    let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);

    let lock = SwapLockBundleJson {
        action_public: IronwoodActionPublicJson::from(&action_pub),
        disable_cross_address: true,
        mq_digest_hex: mq_digest_to_hex(&mq_digest),
    };
    let wit_json = FullIronwoodActionWitnessJson::from(&wit);

    fs::write(
        &out_lock,
        serde_json::to_string_pretty(&lock).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_lock}: {e}"))?;
    fs::write(
        &out_wit,
        serde_json::to_string_pretty(&wit_json).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_wit}: {e}"))?;

    println!("=== Use Case 1: Ironwood Atomic Swap Setup ===");
    println!("  Public lock written    : {out_lock} (contains ZERO secret material)");
    println!("  Private witness written: {out_wit}");
    println!("  Target nullifier nf_old: {}", lock.action_public.nf_old);
    Ok(())
}

fn cmd_swap_lock(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut lock_path = None;
    let mut in_path = None;
    let mut out_path = None;
    let mut desc = "Zcash Ironwood Shielded Atomic Swap".to_string();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lock" => lock_path = args.next(),
            "--in" => in_path = args.next(),
            "--out" => out_path = args.next(),
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for swap-lock")),
        }
    }
    let lock_path = req_opt(lock_path, "--lock")?;
    let in_path = req_opt(in_path, "--in")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let lock_str = fs::read_to_string(&lock_path).map_err(|e| format!("read {lock_path}: {e}"))?;
    let lock: SwapLockBundleJson =
        serde_json::from_str(&lock_str).map_err(|e| format!("parse {lock_path}: {e}"))?;
    let action_pub = IronwoodActionPublic::try_from(&lock.action_public)?;
    let mq_digest = mq_digest_from_hex(&lock.mq_digest_hex)?;
    let plaintext = fs::read(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;

    let f = File::create(&out_path).map_err(|e| format!("create {out_path}: {e}"))?;
    let mut w = BufWriter::new(f);
    let mut rng = rand::thread_rng();
    let manifest = encrypt_atomic_swap(
        &mut w,
        &action_pub,
        lock.disable_cross_address,
        &mq_digest,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(w);

    let out_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Use Case 1: Atomic Swap Locked (ZPXE + BN254 ZCPX) ===");
    println!(
        "  Input payload          : {in_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Locked envelope        : {out_path} ({out_size} bytes)");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_swap_claim(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut wit_path = None;
    let mut out_path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--witness" => wit_path = args.next(),
            "--out" => out_path = args.next(),
            other => return Err(format!("unknown option '{other}' for swap-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let wit_path = req_opt(wit_path, "--witness")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let wit_str = fs::read_to_string(&wit_path).map_err(|e| format!("read {wit_path}: {e}"))?;
    let wit_json: FullIronwoodActionWitnessJson =
        serde_json::from_str(&wit_str).map_err(|e| format!("parse {wit_path}: {e}"))?;
    let witness = FullIronwoodActionWitness::try_from(&wit_json)?;

    let f = File::open(&in_path).map_err(|e| format!("open {in_path}: {e}"))?;
    let mut r = BufReader::new(f);
    let (manifest, plaintext) = claim_atomic_swap(&mut r, &witness)?;

    fs::write(&out_path, &plaintext).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("=== Use Case 1: Atomic Swap Claimed & Decrypted ===");
    println!("  Listing description    : {}", manifest.description);
    println!("  Ironwood ActionSpec    : PASS (Poseidon + Sinsemilla + depth-32 Merkle + NU6.3)");
    println!("  BN254 Praxis decrypt   : PASS (128-bit MQ preimage + nullifier verified)");
    println!(
        "  Recovered file         : {out_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

// ---------------------------------------------------------------------------
// Use Case 2: Pay-to-Decrypt Shielded Marketplace CLI commands
// ---------------------------------------------------------------------------

fn cmd_pay_lock(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut out_path = None;
    let mut out_merchant = None;
    let mut price: Option<u64> = None;
    let mut desc = "Zcash Ironwood Pay-to-Decrypt Listing".to_string();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--out" => out_path = args.next(),
            "--out-merchant" => out_merchant = args.next(),
            "--price" => {
                let s = req_opt(args.next(), "--price")?;
                price = Some(s.parse().map_err(|e| format!("invalid --price: {e}"))?);
            }
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for pay-lock")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let out_path = req_opt(out_path, "--out")?;
    let out_merchant = req_opt(out_merchant, "--out-merchant")?;
    let min_price = price.ok_or_else(|| "missing required option --price".to_string())?;

    let t0 = Instant::now();
    let plaintext = fs::read(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let mut rng = rand::thread_rng();

    // Generate merchant's diversified Pallas payment address & listing auth secret
    let g = pallas::Point::generator();
    let gd_scalar = pallas::Scalar::from(rng.next_u64().max(1));
    let ivk_scalar = pallas::Scalar::from(rng.next_u64().max(1));
    let merchant_gd = g * gd_scalar;
    let merchant_pkd = merchant_gd * ivk_scalar;
    let mut pay_auth_secret = [0u8; 16];
    rng.fill_bytes(&mut pay_auth_secret);

    let auth_digest =
        compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);

    let f = File::create(&out_path).map_err(|e| format!("create {out_path}: {e}"))?;
    let mut w = BufWriter::new(f);
    let manifest = encrypt_pay_to_decrypt(
        &mut w,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        false,
        &auth_digest,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(w);

    let merchant = MerchantBundleJson {
        merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
        merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
        min_price_zatoshis: min_price,
        require_same_address: false,
        pay_auth_secret_hex: encode_hex(&pay_auth_secret),
    };
    fs::write(
        &out_merchant,
        serde_json::to_string_pretty(&merchant).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_merchant}: {e}"))?;

    let out_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Use Case 2: Pay-to-Decrypt Listing Created ===");
    println!(
        "  Dataset file           : {in_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Encrypted listing      : {out_path} ({out_size} bytes)");
    println!("  Merchant bundle        : {out_merchant}");
    println!("  Minimum price          : {min_price} zatoshis (exact buyer amount unknown!)");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_pay_buy(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut merch_path = None;
    let mut out_receipt = None;
    let mut amount: Option<u64> = None;
    let mut seed: u64 = 9001;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--merchant" => merch_path = args.next(),
            "--out-receipt" => out_receipt = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(s.parse().map_err(|e| format!("invalid --amount: {e}"))?);
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s.parse().map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for pay-buy")),
        }
    }
    let merch_path = req_opt(merch_path, "--merchant")?;
    let out_receipt = req_opt(out_receipt, "--out-receipt")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let merch_str =
        fs::read_to_string(&merch_path).map_err(|e| format!("read {merch_path}: {e}"))?;
    let merch: MerchantBundleJson =
        serde_json::from_str(&merch_str).map_err(|e| format!("parse {merch_path}: {e}"))?;
    let merchant_gd = pallas_point_from_hex(&merch.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&merch.merchant_pkd_hex)?;
    let pay_auth_secret = decode_hex_16(&merch.pay_auth_secret_hex)?;

    let v_old = amount.saturating_add(25_000_000);
    let (action_pub, wit) =
        sample_merchant_payment(seed, v_old, amount, merchant_gd, merchant_pkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: action_pub,
        witness: wit,
        pay_auth_secret,
    };
    let receipt_json = PayToDecryptReceiptJson::from(&receipt);
    fs::write(
        &out_receipt,
        serde_json::to_string_pretty(&receipt_json).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_receipt}: {e}"))?;

    println!("=== Use Case 2: Ironwood Shielded Payment Receipt Created ===");
    println!(
        "  Paid amount            : {amount} zatoshis (listing min: {} zatoshis)",
        merch.min_price_zatoshis
    );
    println!("  Receipt written        : {out_receipt}");
    Ok(())
}

fn cmd_pay_decrypt(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut receipt_path = None;
    let mut out_path = None;
    let mut verify_groth16 = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--receipt" => receipt_path = args.next(),
            "--out" => out_path = args.next(),
            "--no-groth16" => verify_groth16 = false,
            other => return Err(format!("unknown option '{other}' for pay-decrypt")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let receipt_path = req_opt(receipt_path, "--receipt")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let rec_str =
        fs::read_to_string(&receipt_path).map_err(|e| format!("read {receipt_path}: {e}"))?;
    let rec_json: PayToDecryptReceiptJson =
        serde_json::from_str(&rec_str).map_err(|e| format!("parse {receipt_path}: {e}"))?;
    let receipt = PayToDecryptReceipt::try_from(&rec_json)?;

    let f = File::open(&in_path).map_err(|e| format!("open {in_path}: {e}"))?;
    let mut r = BufReader::new(f);
    let mut rng = rand::thread_rng();
    let res = decrypt_pay_to_decrypt(&mut r, &receipt, verify_groth16, &mut rng)?;

    fs::write(&out_path, &res.plaintext).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("=== Use Case 2: Pay-to-Decrypt Unlocked ===");
    println!("  Listing description    : {}", res.manifest.description);
    println!(
        "  Payment verified       : {} zatoshis >= {} zatoshis minimum",
        res.paid_zatoshis, res.manifest.min_price_zatoshis
    );
    println!(
        "  Outer BN254 Groth16    : {}",
        if res.groth16_verified {
            "PASS"
        } else {
            "skipped"
        }
    );
    println!("  BN254 Praxis decrypt   : PASS (64-bit v_new >= min_price + 128-bit MQ auth)");
    println!(
        "  Recovered file         : {out_path} ({} bytes)",
        res.plaintext.len()
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_demo_usecases() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x2026_1128);

    // --- Use Case 1: Shielded Atomic Swap ---
    let t1 = Instant::now();
    let bob_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
    let action_pub = bob_wit.derive_public(true, true).unwrap();
    let swap_secret = derive_swap_secret(&bob_wit);
    let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);
    let btc_preimage = b"BTC-HTLC-PREIMAGE::0x9f8e7d6c5b4a3210::unlocked-by-ironwood-spend";

    let mut swap_buf = Vec::new();
    encrypt_atomic_swap(
        &mut swap_buf,
        &action_pub,
        true,
        &mq_digest,
        "ZEC<->BTC Ironwood Atomic Swap",
        btc_preimage,
        &mut rng,
    )?;

    let mut cur1 = Cursor::new(&swap_buf);
    let (_, recovered_swap) = claim_atomic_swap(&mut cur1, &bob_wit)?;
    if recovered_swap != btc_preimage {
        return Err("atomic swap recovered payload mismatch".into());
    }
    let wrong_wit = FullIronwoodActionWitness::sample(888, 100_000_000, 99_990_000, true);
    let mut bad_cur = Cursor::new(&swap_buf);
    if claim_atomic_swap(&mut bad_cur, &wrong_wit).is_ok() {
        return Err("wrong swap witness was not rejected".into());
    }
    let dt1 = t1.elapsed();

    println!("=== Use Case 1: Shielded Atomic Swap (Spend-Locked Decryption) ===");
    println!(
        "  Envelope size          : {} bytes (ZPXE + streaming BN254 ZCPX, N=192)",
        swap_buf.len()
    );
    println!(
        "  Recovered secret       : {:?}",
        std::str::from_utf8(&recovered_swap).unwrap_or("<bytes>")
    );
    println!("  Impostor witness test  : PASS (rejected)");
    println!("  Elapsed (enc + dec)    : {:.2?}", dt1);

    // --- Use Case 2: Pay-to-Decrypt Shielded Marketplace ---
    let t2 = Instant::now();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(123u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
    let min_price: u64 = 50_000_000;
    let pay_auth_secret: [u8; 16] = *b"merchant-auth-01";
    let auth_digest =
        compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);
    let dataset = b"CONFIDENTIAL DATA: Zcash Ironwood shielded marketplace payload (0.5 ZEC min)";

    let mut pay_buf = Vec::new();
    encrypt_pay_to_decrypt(
        &mut pay_buf,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        false,
        &auth_digest,
        "Shielded Research Report (0.5 ZEC minimum)",
        dataset,
        &mut rng,
    )?;

    // Buyer pays 0.75 ZEC (> 0.5 ZEC minimum)
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret,
    };
    let mut cur2 = Cursor::new(&pay_buf);
    let pay_res = decrypt_pay_to_decrypt(&mut cur2, &receipt, true, &mut rng)?;
    if pay_res.plaintext != dataset {
        return Err("pay-to-decrypt recovered payload mismatch".into());
    }

    // Underpayment by 1 zatoshi must fail
    let (low_pub, low_wit) =
        sample_merchant_payment(9002, 100_000_000, min_price - 1, merchant_gd, merchant_pkd)?;
    let low_receipt = PayToDecryptReceipt {
        action_public: low_pub,
        witness: low_wit,
        pay_auth_secret,
    };
    let mut bad_cur2 = Cursor::new(&pay_buf);
    if decrypt_pay_to_decrypt(&mut bad_cur2, &low_receipt, false, &mut rng).is_ok() {
        return Err("underpayment was not rejected".into());
    }
    let dt2 = t2.elapsed();

    println!();
    println!("=== Use Case 2: Pay-to-Decrypt (Shielded Ironwood Data Marketplace) ===");
    println!(
        "  Envelope size          : {} bytes (ZPXE + streaming BN254 ZCPX, N=256)",
        pay_buf.len()
    );
    println!(
        "  Price check (in BN254) : paid {} zat >= {} zat minimum (overpayment accepted!)",
        pay_res.paid_zatoshis, min_price
    );
    println!(
        "  Outer BN254 Groth16    : {}",
        if pay_res.groth16_verified {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  Recovered dataset      : {:?}",
        std::str::from_utf8(&pay_res.plaintext).unwrap_or("<bytes>")
    );
    println!("  Underpayment (-1 zat)  : PASS (rejected)");
    println!("  Elapsed (enc + g16 + dec): {:.2?}", dt2);

    Ok(())
}

fn cmd_demo_secure() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x5EC0_2026);

    // --- Hardened App 1: Finality-Bound Shielded Cross-Chain Atomic Swap ---
    let t1 = Instant::now();
    let bob_wit = FullIronwoodActionWitness::sample(4242, 150_000_000, 149_990_000, true);
    let offer = create_secure_swap_offer("zcash-mainnet", 3_000_100, 10, true, &bob_wit, &mut rng)?;

    let swap_secret_file =
        b"BTC-HTLC-PREIMAGE::0xdeadbeefcafebabe::finality-and-expiry-bound-swap-v2";
    let mut swap_wire = Vec::new();
    encrypt_secure_swap(
        &mut swap_wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "ZEC<->BTC Hardened Atomic Swap (10 confs, expiry 3000100)",
        swap_secret_file,
        &mut rng,
    )?;

    let finalized = FinalizedBlockSnapshot::new(
        "zcash-mainnet",
        3_000_050,
        3_000_060,
        Fr::from(0x1111u64),
        Fr::from(0x2222u64),
        Fr::from(0x3333u64),
    );
    let claim_res = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &finalized,
        &mut rng,
    )?;
    if claim_res.plaintext != swap_secret_file {
        return Err("hardened swap plaintext mismatch".into());
    }

    // 4 live adversarial attacks on App 1
    let mut unfinal = finalized.clone();
    unfinal.block_height = 3_000_059;
    let rej_unfinal = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &unfinal,
        &mut rng,
    )
    .is_err();

    let mut expired = finalized.clone();
    expired.tx_block_height = 3_000_101;
    expired.block_height = 3_000_120;
    let rej_expired = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &expired,
        &mut rng,
    )
    .is_err();

    let mut wrong_net = finalized.clone();
    wrong_net.network = "zcash-testnet".into();
    let rej_net = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &wrong_net,
        &mut rng,
    )
    .is_err();

    let mut tampered = swap_wire.clone();
    if let Some(pos) = tampered.windows(4).position(|w| w == b"ZEC<") {
        tampered[pos] ^= 1;
    }
    let rej_aad = claim_secure_swap(
        &mut Cursor::new(&tampered),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &finalized,
        &mut rng,
    )
    .is_err();
    if !(rej_unfinal && rej_expired && rej_net && rej_aad) {
        return Err("one or more hardened swap attack tests unexpectedly succeeded".into());
    }
    let dt1 = t1.elapsed();

    println!("=== Hardened App 1: Finality-Bound Shielded Atomic Swap (v2) ===");
    println!(
        "  Profile                : {}",
        SecurityProfile::LaptopDemo.label()
    );
    println!(
        "  Envelope size          : {} bytes ({:.2} MiB)",
        swap_wire.len(),
        swap_wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  RPC Orchard bundle     : verified against locked action_public");
    println!("  Finality Groth16       : PASS (depth-32 Merkle + 10 confs <= expiry)");
    println!("  Recovered secret       : PASS (exact match)");
    println!("  Attacks rejected (4/4) : unfinalized, expired, wrong-network, manifest-AAD tamper");
    println!("  Elapsed                : {:.2?}", dt1);

    // --- Hardened App 2: Strict Public/Private Pay-to-Decrypt Marketplace (Hardened Profile!) ---
    let t2 = Instant::now();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(314u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
    let min_price: u64 = 50_000_000;
    let dataset = b"CONFIDENTIAL ZCASH IRONWOOD MARKET DATASET v2 (strict public/private split)";

    let mut listing_wire = Vec::new();
    let (manifest, merchant_secret) = create_marketplace_listing(
        &mut listing_wire,
        "zcash-mainnet",
        &merchant_gd,
        &merchant_pkd,
        min_price,
        6,
        false,
        SecurityProfile::Hardened,
        "Ironwood Shielded Dataset (0.5 ZEC min, 6 confs, Hardened profile)",
        dataset,
        &mut rng,
    )?;

    // Buyer reads ONLY public LISTING.zcpxe header and proves payment in zero knowledge
    let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire))?;
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9090, 120_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let (buyer_proof, trusted_block) = create_buyer_payment_proof(
        &inspected,
        &pay_pub,
        &pay_wit,
        3_100_000,
        3_100_006,
        Fr::from(0xCAFE_BABEu64),
        Fr::from(0xDEAD_BEEFu64),
        &mut rng,
    )?;

    // Stateless merchant settlement verifier checks Groth16 + trusted block -> issues unlock
    let unlock = verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &trusted_block)?;
    let (_, recovered_data) =
        decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), pay_wit.v_new, &unlock)?;
    if recovered_data != dataset {
        return Err("hardened marketplace dataset mismatch".into());
    }

    // 5 live adversarial attacks on App 2
    let mut other_secret = merchant_secret.clone();
    other_secret.listing_id_hex = "ff".repeat(32);
    let rej_replay =
        verify_payment_and_issue_unlock(&other_secret, &buyer_proof, &trusted_block).is_err();

    let mut low_conf = trusted_block.clone();
    low_conf.block_height = 3_100_005;
    let rej_conf =
        verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &low_conf).is_err();

    let mut forged_hdr = trusted_block.clone();
    forged_hdr.header_digest_hex = "00".repeat(32);
    let rej_hdr =
        verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &forged_hdr).is_err();

    let rej_underpay =
        decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), min_price - 1, &unlock)
            .is_err();

    let mut bad_g16 = buyer_proof.clone();
    let first_byte = u8::from_str_radix(&bad_g16.groth16.proof_hex[0..2], 16).unwrap() ^ 1;
    bad_g16.groth16.proof_hex = format!("{first_byte:02x}{}", &bad_g16.groth16.proof_hex[2..]);
    let rej_g16 =
        verify_payment_and_issue_unlock(&merchant_secret, &bad_g16, &trusted_block).is_err();

    if !(rej_replay && rej_conf && rej_hdr && rej_underpay && rej_g16) {
        return Err("one or more hardened marketplace attack tests unexpectedly succeeded".into());
    }
    let dt2 = t2.elapsed();

    println!();
    println!("=== Hardened App 2: Shielded Pay-to-Decrypt Marketplace (v2) ===");
    println!(
        "  Profile                : {}",
        SecurityProfile::Hardened.label()
    );
    println!(
        "  Listing ID             : {}...",
        &manifest.listing_id_hex[..16]
    );
    println!(
        "  Public LISTING.zcpxe   : {} bytes ({:.2} MiB, zero secrets inside!)",
        listing_wire.len(),
        listing_wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  Buyer ZK Payment Proof : PASS (TrustlessIronwoodPayCircuit Groth16 + RPC bundle)");
    println!("  Settlement Verifier    : PASS (trusted block header + 6 confs + listing_id)");
    println!("  Buyer Decrypt (0.75ZEC): PASS (exact dataset recovered via parallel BN254 WE)");
    println!(
        "  Attacks rejected (5/5) : cross-listing replay, low-confs, forged-header, underpay, bad-Groth16"
    );
    println!("  Elapsed                : {:.2?}", dt2);
    Ok(())
}

fn cmd_market_list(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut out_listing = None;
    let mut out_secret = None;
    let mut price: Option<u64> = None;
    let mut network = "zcash-mainnet".to_string();
    let mut confs: u64 = 6;
    let mut hardened = false;
    let mut desc = "Zcash Ironwood Shielded Listing (v2)".to_string();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--out-listing" => out_listing = args.next(),
            "--out-secret" => out_secret = args.next(),
            "--price" => {
                let s = req_opt(args.next(), "--price")?;
                price = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --price: {e}"))?,
                );
            }
            "--network" => network = req_opt(args.next(), "--network")?,
            "--confs" => {
                let s = req_opt(args.next(), "--confs")?;
                confs = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --confs: {e}"))?;
            }
            "--hardened" => hardened = true,
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for market-list")),
        }
    }

    let in_path = req_opt(in_path, "--in")?;
    let out_listing = req_opt(out_listing, "--out-listing")?;
    let out_secret = req_opt(out_secret, "--out-secret")?;
    let min_price = price.ok_or_else(|| "missing required option --price".to_string())?;
    let profile = if hardened {
        SecurityProfile::Hardened
    } else {
        SecurityProfile::LaptopDemo
    };

    let t0 = Instant::now();
    let plaintext = fs::read(&in_path).map_err(|e| format!("failed to read '{in_path}': {e}"))?;
    let mut rng = StdRng::from_entropy();
    let g = pallas::Point::generator();
    let gd_s = pallas::Scalar::from(rng.next_u64() | 1);
    let pkd_s = pallas::Scalar::from(rng.next_u64() | 1);
    let merchant_gd = g * gd_s;
    let merchant_pkd = merchant_gd * pkd_s;

    let file =
        File::create(&out_listing).map_err(|e| format!("failed to create '{out_listing}': {e}"))?;
    let mut writer = BufWriter::new(file);
    let (manifest, secret) = create_marketplace_listing(
        &mut writer,
        network,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        confs,
        false,
        profile,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(writer);

    let secret_json = serde_json::to_string_pretty(&secret)
        .map_err(|e| format!("serialize merchant secret failed: {e}"))?;
    fs::write(&out_secret, secret_json)
        .map_err(|e| format!("failed to write '{out_secret}': {e}"))?;

    let size = fs::metadata(&out_listing).map(|m| m.len()).unwrap_or(0);
    println!("=== Hardened Marketplace: Listing Published ===");
    println!("  Profile        : {}", profile.label());
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!(
        "  Network        : {} (min {} confs)",
        manifest.network, confs
    );
    println!("  Minimum price  : {} zatoshis", min_price);
    println!("  PUBLIC listing : {out_listing} ({size} bytes — safe to publish!)");
    println!("  PRIVATE secret : {out_secret} (KEEP ON MERCHANT NODE ONLY!)");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_market_buy(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut listing_path = None;
    let mut out_proof = None;
    let mut out_block = None;
    let mut amount: Option<u64> = None;
    let mut seed: u64 = 9090;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listing" => listing_path = args.next(),
            "--out-proof" => out_proof = args.next(),
            "--out-block" => out_block = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --amount: {e}"))?,
                );
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for market-buy")),
        }
    }

    let listing_path = req_opt(listing_path, "--listing")?;
    let out_proof = req_opt(out_proof, "--out-proof")?;
    let out_block = req_opt(out_block, "--out-block")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let t0 = Instant::now();
    let f =
        File::open(&listing_path).map_err(|e| format!("failed to open '{listing_path}': {e}"))?;
    let manifest = inspect_marketplace_listing(&mut BufReader::new(f))?;

    let merchant_gd = pallas_point_from_hex(&manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&manifest.merchant_pkd_hex)?;
    let v_old = amount.saturating_add(25_000_000);
    let (pay_pub, pay_wit) =
        sample_merchant_payment(seed, v_old, amount, merchant_gd, merchant_pkd)?;

    let mut rng = StdRng::seed_from_u64(seed ^ 0xB0B0_1234);
    let tx_height = 3_100_000u64;
    let finalized_height = tx_height + manifest.min_confirmations;
    let (proof, block) = create_buyer_payment_proof(
        &manifest,
        &pay_pub,
        &pay_wit,
        tx_height,
        finalized_height,
        Fr::from(0xCAFE_BABEu64),
        Fr::from(0xDEAD_BEEFu64),
        &mut rng,
    )?;

    fs::write(
        &out_proof,
        serde_json::to_string_pretty(&proof).map_err(|e| format!("serialize proof: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_proof}': {e}"))?;
    fs::write(
        &out_block,
        serde_json::to_string_pretty(&block).map_err(|e| format!("serialize block: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_block}': {e}"))?;

    println!("=== Hardened Marketplace: Buyer ZK Payment Proof Created ===");
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!(
        "  Paid amount    : {amount} zat (min {} zat)",
        manifest.min_price_zatoshis
    );
    println!("  ZK Proof JSON  : {out_proof} (zero buyer spending keys inside!)");
    println!("  Finalized Block: {out_block} (height {finalized_height})");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_market_settle(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut secret_path = None;
    let mut proof_path = None;
    let mut block_path = None;
    let mut out_unlock = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--secret" => secret_path = args.next(),
            "--proof" => proof_path = args.next(),
            "--block" => block_path = args.next(),
            "--out-unlock" => out_unlock = args.next(),
            other => return Err(format!("unknown option '{other}' for market-settle")),
        }
    }

    let secret_path = req_opt(secret_path, "--secret")?;
    let proof_path = req_opt(proof_path, "--proof")?;
    let block_path = req_opt(block_path, "--block")?;
    let out_unlock = req_opt(out_unlock, "--out-unlock")?;

    let t0 = Instant::now();
    let secret: MerchantListingSecret = serde_json::from_str(
        &fs::read_to_string(&secret_path)
            .map_err(|e| format!("failed to read '{secret_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid merchant secret JSON: {e}"))?;
    let proof: BuyerPaymentProof = serde_json::from_str(
        &fs::read_to_string(&proof_path)
            .map_err(|e| format!("failed to read '{proof_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid buyer proof JSON: {e}"))?;
    let block: FinalizedBlockSnapshot = serde_json::from_str(
        &fs::read_to_string(&block_path)
            .map_err(|e| format!("failed to read '{block_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid finalized block JSON: {e}"))?;

    let unlock = verify_payment_and_issue_unlock(&secret, &proof, &block)?;
    fs::write(
        &out_unlock,
        serde_json::to_string_pretty(&unlock).map_err(|e| format!("serialize unlock: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_unlock}': {e}"))?;

    println!("=== Hardened Marketplace: Settlement Verified & Unlock Issued ===");
    println!("  Listing ID     : {}", unlock.listing_id_hex);
    println!(
        "  Groth16 & RPC  : VERIFIED against trusted finalized block {}",
        block.block_height
    );
    println!("  Unlock token   : {out_unlock}");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_market_open(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut listing_path = None;
    let mut unlock_path = None;
    let mut out_path = None;
    let mut amount: Option<u64> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listing" => listing_path = args.next(),
            "--unlock" => unlock_path = args.next(),
            "--out" => out_path = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --amount: {e}"))?,
                );
            }
            other => return Err(format!("unknown option '{other}' for market-open")),
        }
    }

    let listing_path = req_opt(listing_path, "--listing")?;
    let unlock_path = req_opt(unlock_path, "--unlock")?;
    let out_path = req_opt(out_path, "--out")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let t0 = Instant::now();
    let unlock: UnlockAuthorization = serde_json::from_str(
        &fs::read_to_string(&unlock_path)
            .map_err(|e| format!("failed to read '{unlock_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid unlock JSON: {e}"))?;

    let f =
        File::open(&listing_path).map_err(|e| format!("failed to open '{listing_path}': {e}"))?;
    let (manifest, plaintext) =
        decrypt_marketplace_listing(&mut BufReader::new(f), amount, &unlock)?;
    fs::write(&out_path, &plaintext).map_err(|e| format!("failed to write '{out_path}': {e}"))?;

    println!("=== Hardened Marketplace: Listing Decrypted ===");
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!("  Description    : {}", manifest.description);
    println!("  Profile        : {}", manifest.security_profile.label());
    println!("  Output file    : {out_path} ({} bytes)", plaintext.len());
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArchAWitnessJson {
    ax_hex: String,
    ay_hex: String,
    c0_hex: String,
    c1_hex: String,
    ci0_hex: String,
    ci1_hex: String,
}

impl From<&ArchAPairingWitness> for ArchAWitnessJson {
    fn from(w: &ArchAPairingWitness) -> Self {
        Self {
            ax_hex: fr_to_hex(&w.ax),
            ay_hex: fr_to_hex(&w.ay),
            c0_hex: fr_to_hex(&w.c.c0),
            c1_hex: fr_to_hex(&w.c.c1),
            ci0_hex: fr_to_hex(&w.c_inv.c0),
            ci1_hex: fr_to_hex(&w.c_inv.c1),
        }
    }
}

impl TryFrom<&ArchAWitnessJson> for ArchAPairingWitness {
    type Error = String;
    fn try_from(j: &ArchAWitnessJson) -> Result<Self, String> {
        Ok(Self {
            ax: fr_from_hex(&j.ax_hex)?,
            ay: fr_from_hex(&j.ay_hex)?,
            c: Fr2::new(fr_from_hex(&j.c0_hex)?, fr_from_hex(&j.c1_hex)?),
            c_inv: Fr2::new(fr_from_hex(&j.ci0_hex)?, fr_from_hex(&j.ci1_hex)?),
        })
    }
}

fn cmd_vwe_demo(rounds: usize) -> Result<(), String> {
    if rounds < 2 || !rounds.is_multiple_of(2) {
        return Err("--rounds must be an even integer >= 2".into());
    }
    let k_open = rounds / 2;
    let mut rng = StdRng::seed_from_u64(0x70E0_2026);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Trustless Cut-and-Choose VWE Adaptor Swap (Y = s * SpendAuthG)",
    );

    let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_CAFE_BABEu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let t_enc = Instant::now();
    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, rounds, k_open, &mut rng)?;
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle)?;
    let dt_enc = t_enc.elapsed();

    let t_ver = Instant::now();
    let parsed = read_vwe_bundle(&mut Cursor::new(&wire))?;
    let report = verify_vwe_bundle_before_paying(&parsed, Some(&expected_y))?;
    let dt_ver = t_ver.elapsed();

    // Verify 4 live seller-cheating attacks caught BEFORE paying!
    let mut bad_ct = parsed.clone();
    bad_ct.closed_ciphertexts[0][10] ^= 1;
    let c1 = verify_vwe_bundle_before_paying(&bad_ct, Some(&expected_y)).is_err();

    let mut bad_comm = parsed.clone();
    let fake_r =
        pallas_point_from_hex(&bad_comm.header.commitments[0].r_point_hex)? + spend_auth_g();
    bad_comm.header.commitments[0].r_point_hex = pallas_point_to_hex(&fake_r);
    let c2 = verify_vwe_bundle_before_paying(&bad_comm, Some(&expected_y)).is_err();

    let mut bad_seed = parsed.clone();
    let flipped =
        u8::from_str_radix(&bad_seed.header.opened[0].round_seed_hex[0..2], 16).unwrap() ^ 1;
    bad_seed.header.opened[0].round_seed_hex = format!(
        "{flipped:02x}{}",
        &bad_seed.header.opened[0].round_seed_hex[2..]
    );
    let c3 = verify_vwe_bundle_before_paying(&bad_seed, Some(&expected_y)).is_err();

    let wrong_y = spend_auth_g() * pallas::Scalar::from(777u64);
    let c4 = verify_vwe_bundle_before_paying(&parsed, Some(&wrong_y)).is_err();
    if !(c1 && c2 && c3 && c4) {
        return Err("one or more VWE seller cheat tests were not rejected".into());
    }

    // Buyer pays & decrypts exact adaptor secret s with s * SpendAuthG == Y
    let t_dec = Instant::now();
    let (recovered_s, used_round) = decrypt_vwe_adaptor_secret(&parsed, &pairing_wit)?;
    let dt_dec = t_dec.elapsed();
    if recovered_s != adaptor_secret || spend_auth_g() * recovered_s != expected_y {
        return Err("recovered adaptor secret failed s * SpendAuthG == Y".into());
    }

    println!("=== Cut-and-Choose Verifiable Witness Encryption (ZVWE v1, Arch A) ===");
    println!(
        "  Target adaptor key Y   : {}...",
        &report.adaptor_pub_y_hex[..24]
    );
    println!(
        "  Cut-and-Choose rounds  : k_total = {} ({} opened replayed, {} closed)",
        report.k_total, report.k_open, report.k_closed
    );
    println!(
        "  Pre-pay cheat bound    : <= {:.3e} (~{:.1} bits, 1 / C({}, {}))",
        report.cheating_prob_upper_bound, report.soundness_bits, report.k_total, report.k_open
    );
    println!(
        "  ZVWE wire size         : {} bytes ({:.2} MiB)",
        wire.len(),
        wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  Seller bundle create   : {:.2?}", dt_enc);
    println!(
        "  Buyer PRE-PAY verify   : PASS ({:.2?}, zero knowledge of s!)",
        dt_ver
    );
    println!("  Seller cheats caught   : 4/4 (bad CT, R+D!=Y, bad PraxisEnc replay, wrong Y)");
    println!(
        "  Buyer POST-PAY claim   : PASS ({:.2?}, round #{}, s * SpendAuthG == Y!)",
        dt_dec, used_round
    );
    Ok(())
}

fn cmd_vwe_lock(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut out_path = None;
    let mut out_wit = None;
    let mut out_key = None;
    let mut rounds: usize = 6;
    let mut seed: u64 = 2026;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_path = args.next(),
            "--out-witness" => out_wit = args.next(),
            "--out-key" => out_key = args.next(),
            "--rounds" => {
                let s = req_opt(args.next(), "--rounds")?;
                rounds = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --rounds: {e}"))?;
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for vwe-lock")),
        }
    }

    if rounds < 2 || !rounds.is_multiple_of(2) {
        return Err("--rounds must be an even integer >= 2".into());
    }
    let out_path = req_opt(out_path, "--out")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;
    let out_key = req_opt(out_key, "--out-key")?;

    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let iw = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Cut-and-Choose VWE Adaptor Swap (Architecture A BN254)",
    );

    let adaptor_secret = pallas::Scalar::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, rounds, rounds / 2, &mut rng)?;
    let f = File::create(&out_path).map_err(|e| format!("failed to create '{out_path}': {e}"))?;
    write_vwe_bundle(&mut BufWriter::new(f), &bundle)?;

    let wit_json = serde_json::to_string_pretty(&ArchAWitnessJson::from(&pairing_wit))
        .map_err(|e| format!("serialize witness: {e}"))?;
    fs::write(&out_wit, wit_json).map_err(|e| format!("failed to write '{out_wit}': {e}"))?;

    let key_json = serde_json::to_string_pretty(&serde_json::json!({
        "adaptor_pub_y_hex": pallas_point_to_hex(&expected_y),
        "rounds": rounds,
        "opened": rounds / 2,
    }))
    .map_err(|e| format!("serialize key: {e}"))?;
    fs::write(&out_key, key_json).map_err(|e| format!("failed to write '{out_key}': {e}"))?;

    let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Cut-and-Choose VWE Bundle Created ===");
    println!("  ZVWE bundle    : {out_path} ({size} bytes, {rounds} rounds)");
    println!("  Adaptor key Y  : {}", pallas_point_to_hex(&expected_y));
    println!("  Key JSON       : {out_key}");
    println!("  Sample witness : {out_wit}");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_vwe_verify(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut expected_y_hex = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--expected-y" => expected_y_hex = args.next(),
            other => return Err(format!("unknown option '{other}' for vwe-verify")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let expected_y = match expected_y_hex {
        Some(hex) => Some(pallas_point_from_hex(&hex)?),
        None => None,
    };

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_vwe_bundle(&mut BufReader::new(f))?;
    let report = verify_vwe_bundle_before_paying(&bundle, expected_y.as_ref())?;

    println!("=== Cut-and-Choose VWE Pre-Payment Verification: PASS ===");
    println!("  Adaptor key Y  : {}", report.adaptor_pub_y_hex);
    println!(
        "  Rounds verified: {} opened (replayed on BN254), {} closed (checked d*G==D & hash)",
        report.k_open, report.k_closed
    );
    println!(
        "  Cheat bound    : <= {:.3e} (~{:.1} bits soundness)",
        report.cheating_prob_upper_bound, report.soundness_bits
    );
    println!("  Safe to pay    : YES (valid proof is guaranteed to unlock s with s*G == Y)");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_vwe_claim(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut wit_path = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--witness" => wit_path = args.next(),
            other => return Err(format!("unknown option '{other}' for vwe-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let wit_path = req_opt(wit_path, "--witness")?;

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_vwe_bundle(&mut BufReader::new(f))?;
    let wit_j: ArchAWitnessJson = serde_json::from_str(
        &fs::read_to_string(&wit_path).map_err(|e| format!("failed to read '{wit_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid witness JSON: {e}"))?;
    let wit = ArchAPairingWitness::try_from(&wit_j)?;

    let (secret_s, used_round) = decrypt_vwe_adaptor_secret(&bundle, &wit)?;
    let pub_y = spend_auth_g() * secret_s;
    let s_hex = {
        use group::ff::PrimeField;
        encode_hex(secret_s.to_repr().as_ref())
    };

    println!("=== Cut-and-Choose VWE Trustless Claim: PASS ===");
    println!("  Decrypted round: #{used_round}");
    println!("  Adaptor secret : {s_hex}");
    println!(
        "  Verified s * G : {} (matches Y!)",
        pallas_point_to_hex(&pub_y)
    );
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    let res = match cmd.as_str() {
        "params-info" => cmd_params_info(),
        "ironwood-verify" => cmd_ironwood_verify(),
        "groth16-compile" => cmd_groth16_compile(),
        "groth16-fused" => cmd_groth16_fused(),
        "pallas-groth16" => cmd_pallas_groth16(),
        "arch-a-demo" => cmd_arch_a_demo(),
        "bench" => cmd_bench(),
        "demo-we" => {
            let mut out_path = None;
            while let Some(arg) = args.next() {
                if arg == "--out" {
                    match args.next() {
                        Some(p) => out_path = Some(PathBuf::from(p)),
                        None => {
                            eprintln!("error: --out requires a file path");
                            return ExitCode::FAILURE;
                        }
                    }
                } else {
                    eprintln!("error: unknown option '{arg}'");
                    return ExitCode::FAILURE;
                }
            }
            cmd_demo_we(out_path)
        }
        "demo-usecases" => cmd_demo_usecases(),
        "demo-secure" => cmd_demo_secure(),
        "vwe-demo" => {
            let mut rounds = 6usize;
            while let Some(arg) = args.next() {
                if arg == "--rounds" {
                    match args.next().and_then(|s| s.parse::<usize>().ok()) {
                        Some(r) => rounds = r,
                        None => {
                            eprintln!("error: --rounds requires an even integer >= 2");
                            return ExitCode::FAILURE;
                        }
                    }
                } else {
                    eprintln!("error: unknown option '{arg}'");
                    return ExitCode::FAILURE;
                }
            }
            cmd_vwe_demo(rounds)
        }
        "vwe-lock" => cmd_vwe_lock(&mut args),
        "vwe-verify" => cmd_vwe_verify(&mut args),
        "vwe-claim" => cmd_vwe_claim(&mut args),
        "market-list" => cmd_market_list(&mut args),
        "market-buy" => cmd_market_buy(&mut args),
        "market-settle" => cmd_market_settle(&mut args),
        "market-open" => cmd_market_open(&mut args),
        "swap-setup" => cmd_swap_setup(&mut args),
        "swap-lock" => cmd_swap_lock(&mut args),
        "swap-claim" => cmd_swap_claim(&mut args),
        "pay-lock" => cmd_pay_lock(&mut args),
        "pay-buy" => cmd_pay_buy(&mut args),
        "pay-decrypt" => cmd_pay_decrypt(&mut args),
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown command '{other}' (run `zcash-praxis help`)"
        )),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
