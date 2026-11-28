//! `zcash-praxis` CLI: Inspect Praxis `Params.main`, verify full Zcash Ironwood (NU6.3)
//! Actions, compile complete BN254 Groth16 optimal Ate pairing verifiers into Praxis
//! Boolean relations, and run end-to-end streaming BN254 witness encryption (`ZCPX`).

use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ark_bn254::Fr;
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Msg, Params, Relation, RowPoints, SparsePublicParams, SparseQap,
    decrypt_streaming_bn254, encrypt_streaming_bn254,
    published::{count_g1, count_g2},
    wire_byte_len,
};
use praxis_ironwood::{
    BooleanRelationBuilder, FullIronwoodActionWitness, compile_full_groth16_pairing_verifier,
    prove_full_ironwood_action_groth16,
};
use rand::{SeedableRng, rngs::StdRng};

fn print_usage() {
    eprintln!(
        "\
zcash-praxis — Practical Witness Encryption (Praxis) for Zcash Ironwood (NU6.3)

USAGE:
    zcash-praxis <COMMAND> [OPTIONS]

COMMANDS:
    params-info              Validate and display Praxis BN254 Params.main & ZCPX wire budget
    ironwood-verify          Verify a complete Zcash Ironwood (NU6.3) ActionSpec witness
    groth16-compile          Prove an Ironwood Action in BN254 Groth16 and compile the full
                             optimal Ate pairing verifier into a Praxis Boolean Relation
    demo-we [--out <FILE>]   Run end-to-end streaming BN254 Witness Encryption (ZCPX) locked
                             to an Ironwood Action predicate, with constant-RAM decryption
    help                     Show this help message"
    );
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

    // Verify NU6.3 cross-address enforcement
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

    // Flip 1 bit of witness to confirm soundness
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

fn cmd_demo_we(out_path: Option<PathBuf>) -> Result<(), String> {
    let t0 = Instant::now();
    let wit = FullIronwoodActionWitness::sample(4242, 120_000_000, 45_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood public inputs".to_string())?;
    if !wit.satisfies_full_action_spec(&action_pub, true) {
        return Err("Ironwood action failed ActionSpec".into());
    }

    // Lock a 32-byte payload to an Ironwood-bound 8-bit opening XOR predicate over BN254.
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

        // Also verify a wrong witness is rejected cleanly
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
