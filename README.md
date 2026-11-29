# zcash-praxis

Practical Witness Encryption (**Praxis**) targeting **Zcash Ironwood (NU6.3)** cryptography, implemented in Rust and aligned directly with the Lean 4 formalizations:

- [`psivesely/praxis-lean`](https://github.com/psivesely/praxis-lean) (Lean `v4.33.1`) — formal correctness & extraction proofs for *Praxis: Practical Witness Encryption for NP* (Tse, Vanjani, Vesely).
- [`zcash/ironwood`](https://github.com/zcash/ironwood) (Lean `v4.30.0`) — formal soundness & balance-integrity verification for Zcash's Ironwood shielded pool (Halo 2 over Pasta/Pallas–Vesta, Sinsemilla, `P128Pow5T3` Poseidon, RedPallas).

---

## Architecture & Trust Model

Because Ironwood's Pasta curve cycle (**Pallas / Vesta**) is non-pairing-friendly while Praxis requires a Type-3 bilinear pairing (`BilinearGroups q`), `zcash-praxis` keeps the Praxis witness encryption layer on **BN254** (inheriting `praxis-lean`'s `Params.main`, `Praxis.correctness`, and `Praxis.extraction`) and supports three complementary application architectures:

1. **Cut-and-Choose Verifiable Witness Encryption (`vwe_swap.rs`, `ZVWE` v1 — Pre-Payment Buyer Verification):**
   - Solves the buyer's fair-exchange dilemma (*"how do I know before paying that providing the proof will unlock the real adaptor key?"*).
   - Locks a 255-bit Pallas adaptor secret `s` (`Y = s · SpendAuthG`) directly to an Architecture A pairing-verifier `Relation<Fr>` (zero `MQCommit`, zero shared secret, zero online seller/oracle) using non-interactive **Fiat-Shamir cut-and-choose with additive blinding** (`R_i + D_i == Y`).
   - **Before paying a single zatoshi**, the buyer checks `R_i + D_i == Y` for all `k_total` rounds, verifies the unbiasable BLAKE3 Fiat-Shamir `OPEN`/`CLOSED` split, and deterministically replays BN254 `encrypt_streaming_bn254_with_coins` in parallel across all opened rounds (`Pr[seller cheat] <= 1 / C(k_total, k_open)`).
   - **After paying**, the buyer decrypts the first honest closed ciphertext `CT_j → r_j`, recovers `s = r_j + d_j`, and verifies `s · SpendAuthG == Y` (automatically falling through to subsequent closed rounds if any individual closed ciphertext is corrupted).
2. **Architecture A (Trustless Pairing-Verifier WE — `groth16_*`, `pallas_in_groth16`, `ironwood_in_groth16`, `arch_a_we`):**
   - Proves authentic Zcash Ironwood cryptography (`P128Pow5T3` Poseidon, 1,024-table private Sinsemilla lookup, `CommitIvk`, `NoteCommit`, `DeriveNullifier`, Orchard `MerkleCRH`, and depth-32 Merkle + block finality) inside BN254 Groth16 R1CS, and compiles optimal Ate Groth16 pairing verifiers into Praxis Boolean quadratic `Relation<Fr>` gates.
   - `arch_a_we.rs` executes end-to-end streaming BN254 WE (`N = 2,816`, `8.76 MiB`) locked directly to a native-`Fr` `Fr2` pairing-verifier `Relation<Fr>` where the encryptor never sees the proof witness.
3. **Architecture B & Hardened v2 Demo Apps (`usecases.rs`, `secure_apps.rs`, `ZPXE` v1):**
   - Compiles Ironwood-bound Boolean predicates (exact 64-bit `v_new >= min_price` inequalities + zero-aux-var Boolean `MQCommit`) directly into BN254 Praxis `Relation<Fr>` without a Groth16 pairing circuit in Praxis.
   - `secure_apps.rs` hardens both demo apps with strict **public/private file separation** (zero merchant secrets in `LISTING.zcpxe`, zero buyer spending keys in `BUYER_PROOF.json`), `zcashd`/`zebra` `ZcashRpcOrchardBundle` binding, serialized `TrustlessIronwoodPayCircuit` / `TrustlessIronwoodSwapCircuit` BN254 Groth16 proofs, `network`/`expiry_block_height`/`min_confirmations`/`listing_id` replay protection, full `ZPXE` manifest AAD authentication, and selectable `SecurityProfile` (`LaptopDemo` / `Hardened`).

### Security & Trust Comparison

| Property | Hardened Marketplace (`secure_apps.rs`, Arch B) | Architecture A WE (`arch_a_we.rs`) | Cut-and-Choose VWE (`vwe_swap.rs`, `ZVWE` v1) |
|---|---|---|---|
| Arbitrary file encryption (hybrid AEAD) | Yes (`ZPXE` + manifest AAD) | Yes (`ZPXE` + manifest AAD) | Adaptor key `Y = s · SpendAuthG` (255-bit) |
| Zero online merchant/oracle needed after paying | No (`market-settle` verifies Groth16 & issues unlock) | **Yes** (encryptor never sees witness) | **Yes** (zero interaction after `ZVWE` publish) |
| Buyer verifies ciphertext isn't junk **before** paying | No | No | **Yes** (`1 - 1 / C(k, k/2)` soundness via replay) |
| Buyer verifies secret unlocks exact key `Y = s·G` **before** paying | N/A | No | **Yes** (`R_i + D_i == Y` for all rounds) |
| Laptop profile vs. production `Params::main_bn254()` | Interactive profiles (`N=256`); explicitly labeled | Interactive (`N=2,816`) | Interactive (`N=2,816`, configurable `--rounds`) |

> **Honest security note:** Interactive CLI/demo profiles (`LaptopDemo`, `Hardened`, `arch-a-demo`, `vwe-demo`) use laptop-sized Praxis `Params` (`N = 256..2,816`) for multi-second execution and explicitly print their parameter set. Full ~100-bit security requires `Params::main_bn254()` (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`, `7.88 GiB` `ZCPX` wire size).

---

## Binary Wire Formats

- **`ZCPX` v1 (`praxis-core::wire`)**: Canonical BN254 Praxis ciphertext stream (`~7.88 GiB` at `Params::main_bn254()`), produced by `rayon` row-batched streaming encryption (`encrypt_streaming_bn254` / `encrypt_streaming_bn254_with_coins`) and opened in constant RAM by parallel streaming decryption (`decrypt_streaming_bn254`, skipping G1/G2 point deserialization & subgroup checks whenever witness bit `x[i] == 0`).
- **`ZPXE` v1 (`praxis-ironwood::envelope`)**: Hybrid authenticated envelope combining a UTF-8 JSON manifest (authenticated as AEAD AAD), BLAKE3 keyed XOF stream cipher + constant-time Encrypt-then-MAC for arbitrary-length files, and a trailing `ZCPX` stream encrypting the 256-bit DEK.
- **`ZVWE` v1 (`praxis-ironwood::vwe_swap`)**: Compact binary Cut-and-Choose VWE bundle storing the JSON header (manifest, `Y`, all `(R_i, D_i, ct_blake3_i)` commitments, 64-byte `(r_i, round_seed_i)` openings for `OPEN`, and `d_j` offsets for `CLOSED`) followed by raw `ZCPX` ciphertexts only for `CLOSED` rounds.

---

## Workspace Layout & Spec Alignment

| Crate / Module | Responsibility | Formal Spec / Role |
|---|---|---|
| `praxis-core::params` | `Params`, `Params::main_bn254()`, `Params::for_bn254_circuit()`, `Params::validate_bn254()` (`Params.Valid` + `BetaLaws` + `KummerIrreducible`) | `praxis-lean/Praxis/{Params,Constants}.lean` |
| `praxis-core::relation` | Generic Boolean quadratic-gate `Gate<F>`, `Relation<F>`, `InShape`, `Sat` | `praxis-lean/Praxis/Relation.lean` |
| `praxis-core::qap` | Constructive `RowPoints::construct_bn254`, dense `QapData`, and scalable barycentric `SparseQap` (`O(D + nnz(S))` with `rayon` + batch inversion) | `praxis-lean/Praxis/{Domain,QAP}.lean` |
| `praxis-core::forms` | Negacyclic ring `R_q = F_q[Y]/(Y^d + 1)`, `Blake3FormOracle`, `phi`, `expand_form_vecs` | `praxis-lean/Praxis/Forms.lean` |
| `praxis-core::kummer` | Kummer field `F_q[X]/(X^n - c0)`, `sigma`, `kmul`, `Uw`, `Vw`, `lam` | `praxis-lean/Praxis/Kummer.lean` |
| `praxis-core::grid`, `stack` | Grid `Leg`/`Cell` indexing, honest rank-1 `weight`, `w_key`, `tie_poly`/`tie_quot` | `praxis-lean/Praxis/{Grid,Stack}.lean` |
| `praxis-core::search` | Centered grid sampler, `c_x`, BSGS (`find_t_bsgs`), single-threaded & multi-threaded Pollard's Kangaroo (`find_t_kangaroo`, `find_t_kangaroo_parallel`) | `praxis-lean/Praxis/Search.lean` |
| `praxis-core::groups` | `BilinearGroups` trait + `ExpGroups` (`ZMod q` oracle) + `Bn254Groups` (`ark-bn254` pairings, `multi_pairing`, cached L2-resident 8-bit fixed-base `G1`/`G2` comb tables, `batch_enc1_affine`/`batch_enc2_affine`, and cached `GT` generator) | `praxis-lean/Praxis/Setting.lean` |
| `praxis-core::published`, `wire` | Canonical `ZCPX` wire format (`7.90 GiB` at `Params.main`), fixed-base + `rayon` parallel-serialized `encrypt_streaming_bn254[_with_coins]` & constant-RAM parallel `decrypt_streaming_bn254` | `praxis-lean/Praxis/Published.lean` |
| `praxis-core::keys`, `enc`, `dec` | `Blake3Kdf`, `encrypt`, `decrypt`, and factored `2*K1 + 2*Mq + Wr + 1` (`418` pairings/sector at `Params.main`) `eval_lambda_comb` cross-checked against literal Lean `evalComb` | `praxis-lean/Praxis/{Keys,Enc,Dec}.lean` |
| `praxis-ironwood::types`, `ironwood_crypto`, `poseidon_constants` | Deployed Ironwood Pallas bases (`NullifierK`, `ValueCommitV/R`, `SpendAuthG`, `CommitIvkR`, `NoteCommitR`, Sinsemilla `Q`s), exact `P128Pow5T3` Poseidon, `FullIronwoodActionWitness::satisfies_full_action_spec`, and `zcashd`/`zebra` `ZcashRpcOrchardBundle` JSON roundtrip | `zcash/ironwood/Zcash/Circuits/Action/{Spec,DeriveNullifier,RealBases}.lean`, `Poseidon/Constants.lean` |
| `praxis-ironwood::sinsemilla`, `sinsemilla_generators` | All 1,024 deployed Pallas Sinsemilla generators `S[0..1024]`, exact incomplete addition `⸭`, `CommitIvk`, `NoteCommit`, depth-32 `MerkleCRH` | `zcash/ironwood/Zcash/Circuits/Specs/{Sinsemilla,SinsemillaGenerators}.lean`, `Sinsemilla/Merkle.lean` |
| `praxis-ironwood::compiler`, `bn254_verifier` | `BooleanRelationBuilder` + CRT-sound 4×64-bit non-native BN254 `Fq`/`Fq2`/`G1`/`G2` gadgets | `praxis-lean/Praxis/Relation.lean` |
| `praxis-ironwood::groth16_pairing`, `groth16_fused`, `groth16_2chain` | Complete Groth16 optimal Ate pairing verifiers compiled into Praxis Boolean gates: baseline Karatsuba (`groth16_pairing`), 3×90-bit fused CRT (`groth16_fused`, `U = 2,048`), and native-`Fr` `k = 6` 2-chain (`groth16_2chain`) fitting strictly inside `Params::main_bn254()` | Architecture A verifier |
| `praxis-ironwood::groth16_bridge`, `trustless_circuit` | Outer BN254 Groth16 circuits: `IronwoodActionStatementCircuit`, `TrustlessIronwoodPayCircuit`, and `TrustlessIronwoodSwapCircuit` (in-circuit depth-32 BN254 Poseidon Merkle inclusion + `v_new >= min_price` + block finality) | Outer BN254 SNARK layer |
| `praxis-ironwood::pallas_in_groth16`, `ironwood_in_groth16` | Authentic non-native Zcash Ironwood Pallas `Fp` gadgets inside BN254 R1CS: `P128Pow5T3` Poseidon, 32×32 1,024-table private Sinsemilla lookup, optimized `doubleAndAdd`, 4-bit windowed fixed-base Pallas scalar mul, `CommitIvk` (51 chunks), `NoteCommit` (109 chunks), `DeriveNullifier`, `MerkleCRH` (52 chunks/level up to depth 32), `IronwoodFullActionGroth16Circuit`, and `normalize_pallas_var` | Non-native Pallas-in-BN254 |
| `praxis-ironwood::arch_a_we` | End-to-end Architecture A streaming BN254 WE (`N = 2,816`, `8.76 MiB`) locked directly to a native-`Fr` `Fr2` pairing-verifier `Relation<Fr>` (zero `MQCommit`, zero shared secret) | Architecture A WE |
| `praxis-ironwood::envelope`, `mq_commit` | Hybrid `ZPXE` BLAKE3 Encrypt-then-MAC AEAD envelope (with manifest AAD) + zero-auxiliary-variable Boolean `MQ` one-way commitment | Hybrid WE layer |
| `praxis-ironwood::usecases`, `secure_apps` | File-based Atomic Swap & Pay-to-Decrypt POCs (`usecases`) plus hardened v2 apps (`secure_apps`) with strict public/private file separation, `SecurityProfile`, RPC bundles, serialized Groth16 proofs, and replay/expiry/finality enforcement | Realistic Demo Apps |
| `praxis-ironwood::vwe_swap` | Non-interactive Fiat-Shamir Cut-and-Choose VWE (`ZVWE` v1) with additive Pallas blinding (`R_i + D_i == Y`), fast-fail pre-payment checks, parallel `PraxisEnc` replay, and closed-round fallback resilience | Verifiable WE (VWE) |
| `praxis-cli` (`zcash-praxis`) | Unified CLI for parameter inspection, benchmarks, Ironwood verification, Groth16 compilation, `vwe-*`, `market-*`, `swap-*`, `pay-*`, `demo-secure`, `vwe-demo`, and `arch-a-demo` | CLI binary |

---

## Verified Benchmarks & Circuit Metrics

All numbers below are measured on Apple Silicon (10 cores, `--release` with `lto = "thin"`, `codegen-units = 1`, and 8-bit fixed-base BN254 `G1`/`G2` comb tables; **50/50 tests passing** across `praxis-core` and `praxis-ironwood`):

| Component / Benchmark | Measured Metric |
|---|---|
| `Params::main_bn254()` (`params-info`) | `N = 391,693`, `gates_max = 1,694`, `U = 2,048`, `D = 3,861,007`, `418` pairings/sector, `7.90 GiB` `ZCPX` |
| Groth16 Pairing Verifier — Baseline (`groth16_pairing`) | `43,922,190` Boolean vars, `385,489` gates |
| Groth16 Pairing Verifier — 3×90-bit Fused CRT (`groth16_fused`) | `3,398,946` Boolean vars (**12.9× fewer**), `16,517` gates (**23.3× fewer**) |
| Native-`Fr` `k = 6` 2-Chain Verifier (`groth16_2chain`) | `279,654` Boolean vars, `1,098` gates — **fits strictly inside `Params::main_bn254()`** |
| Non-Native Pallas `P128Pow5T3` + Sinsemilla in BN254 Groth16 (`pallas-groth16`) | `547,474` BN254 R1CS constraints, bit-for-bit match with `pasta_curves::pallas` |
| Architecture A Streaming BN254 WE (`arch-a-demo`, `N = 2,816`) | `8.76 MiB` (`ZPXE`+`ZCPX`), fixed-base encrypt **`1.20s` (`7.29 MiB/s`, 5.5× speedup!)**, parallel decrypt `2.78s` (`3.15 MiB/s`) |
| Parallel Streaming `ZCPX` (`bench`, `N = 256`, `0.86 MiB`) | Encrypt `307ms` (`2.79 MiB/s` incl. one-time comb init), parallel decrypt `786ms` (`1.09 MiB/s`); BN254 `GT` **`524.1k ops/s`/core** (`~5.24M ops/s` on 10 cores) |
| Hardened v2 Demo Apps (`demo-secure`) | App 1 Swap (`0.85 MiB`): `4.35s` (**4/4 attacks rejected**); App 2 Marketplace (`Hardened`, `0.98 MiB`): `3.78s` (**5/5 attacks rejected**) |
| 4-File Hardened Marketplace CLI (`market-* --hardened`) | `market-list` `1.27s`, `market-buy` `628ms`, `market-settle` `3.44ms`, `market-open` `1.45s` (byte-exact `cmp`) |
| Cut-and-Choose VWE (`vwe-demo --rounds 6`, `13.82 MiB` `ZVWE`) | Create **`2.28s` (6.2× faster!)**, buyer **pre-pay verify** **`1.27s` (5.6× faster!, 4/4 seller cheats caught)**, post-pay claim `1.96s` (`s · SpendAuthG == Y`) |

### Production 100-Bit Security Timings (Extrapolated from Measured Rates)

Extrapolating directly from our measured 10-core Apple Silicon rates (`7.29 MiB/s` fixed-base streaming encrypt, `3.15 MiB/s` parallel decrypt fold, `5.24M BN254 GT ops/s` across 10 cores) and exact `Params::main_bn254()` counts (`n = 4608, K1 = 192, K2 = 12, g ≈ 1.74×10¹⁵`):

#### Single Ciphertext at 100-Bit Praxis Security

| Regime | Wire Size (`ZCPX`) | Current 10-Core Laptop CPU (Fixed-Base + LTO) | 64-Core Server | Single GPU (RTX 4090 / H100 est.) |
|---|---|---|---|---|
| **Small Circuit (`N = 256`, Arch B Swap/Pay)** | **19.4 MiB** | Enc: **2.7s** · Dec fold: **6.2s** · Kangaroo (`2⁵⁸.⁶`): **6.0 min** | Enc: **< 1s** · Dec fold: **~1s** · Kangaroo: **~56s** | Enc: **< 1s** · Dec + Kangaroo: **~2–5s** |
| **Medium Circuit (`N = 2,816`, Arch A `Fr2`)** | **72.0 MiB** | Enc: **9.9s** · Dec fold: **22.9s** · Kangaroo (`2⁶².¹`): **19.9 min** | Enc: **~1.5s** · Dec fold: **~3.5s** · Kangaroo: **~3.1 min** | Enc: **< 1s** · Dec + Kangaroo: **~5–15s** |
| **Full `Params::main_bn254()` (`N = 391,693`, Full Groth16 Verifier)** | **7.90 GiB** (`151.5M G1 + 56.8M G2`) | Enc: **~18.5 min** · Dec fold: **~42.8 min** · Kangaroo (`2⁶⁹.²`, `7.4×10¹⁰` ops): **~3.91 hr** (**~4.6 hr total dec**) | Enc: **~2.9 min** · Dec fold: **~6.7 min** · Kangaroo: **~37 min** (**~44 min total dec**) | Enc: **~20–60s** · Dec fold + 836 pairings: **~15–30s** · Kangaroo: **~1–2.5 min** (**~2–4 min total dec**) |

*(The 836 factored BN254 pairings themselves take `< 0.1s` on 10 cores; decrypt time is dominated by G1/G2 point folding and Pollard's Kangaroo.)*

#### Cut-and-Choose VWE Overhead at 100-Bit Praxis Security

Cut-and-Choose scales encryption by `k_total`, pre-payment verification by `k_open = k_total / 2`, and wire size by `k_closed = k_total / 2`, while post-payment decryption remains **1×** (decrypting only the first honest closed ciphertext):

| VWE Configuration | Soundness (`1 / C(k, k/2)`) | Small Circuit (`N = 256`, 100-bit Praxis) | Full `Params::main_bn254()` (`N = 391,693`) |
|---|---|---|---|
| **`k = 10`** (5 open / 5 closed, e.g. with slashing bond) | `1 / 252` (~8 bits) | Wire: **97 MiB** · 10-core: Enc **27s**, Verify **13s**, Dec **6.1 min** | Wire: **39.5 GiB** · 10-core: **3.1 hr** enc · 64-core: **~29 min** enc · GPU: **~4–10 min** enc |
| **`k = 40`** (20 open / 20 closed, standalone) | `< 2⁻³⁷` (`7.3×10⁻¹²`) | Wire: **388 MiB** · 10-core: Enc **1.8 min**, Verify **53s**, Dec **6.1 min** · 64-core: Enc **~17s**, Verify **~8s** | Wire: **158 GiB** · 10-core: **12.3 hr** enc · GPU: **~15–40 min** enc (bandwidth-bound) |
| **`k = 80`** (40 open / 40 closed, high security) | `< 2⁻⁷⁶` | Wire: **776 MiB** · 10-core: Enc **3.6 min**, Verify **1.8 min** · 64-core: Enc **~34s** | Wire: **316 GiB** (impractical without `zk-PoCE`) |

**Key takeaway:** With 8-bit fixed-base BN254 comb tables + LTO, **100-bit small-circuit Praxis (`N = 256`, `19.4 MiB`) encrypts in 2.7 seconds** on a laptop CPU (and `k = 40` Cut-and-Choose VWE creates in **1.8 min** and pre-pay verifies in **53s**). Full `Params::main_bn254()` (`7.90 GiB`) now encrypts in **~18.5 min** on a laptop CPU (~2.9 min on 64 cores, ~20–60s on a GPU), while full-size pre-payment verifiability favors either small `k` + an economic bond or replacing cut-and-choose with a **zk-PoCE** (`k = 1`, collapsing all 208M `G1`/`G2` elements into two Fiat-Shamir random linear combinations outside the SNARK and proving the scalar exponents + single `GT` KDF step in native `Fr_BN254` with `~2⁻²⁵⁴` Schwartz–Zippel soundness).

---

## Quickstart & CLI Reference

### Run the Full Test Suite (50 Tests)

```bash
cargo test --workspace --release
```

### 1. Cut-and-Choose Verifiable Witness Encryption (`vwe-*`)

Buyer verifies **before paying** that a valid proof will unlock the exact adaptor key `Y = s · SpendAuthG`:

```bash
# End-to-end interactive demo (pre-payment verification + 4 live seller-cheat tests + trustless claim)
cargo run --release --bin zcash-praxis -- vwe-demo --rounds 6

# Or run the 3-step file-based VWE workflow (increase --rounds e.g. 40 for < 2^-37 cheat bound):
zcash-praxis vwe-lock   --out swap.zvwe --out-witness wit.json --out-key key.json --rounds 10
zcash-praxis vwe-verify --in swap.zvwe                               # Buyer runs BEFORE paying!
zcash-praxis vwe-claim  --in swap.zvwe --witness wit.json            # Buyer runs AFTER paying!
```

### 2. Hardened v2 Demo Apps & 4-File Marketplace (`demo-secure`, `market-*`)

Strict public/private file separation, `zcashd`/`zebra` RPC Orchard bundle validation, serialized BN254 Groth16 proofs, and replay/expiry/finality protection:

```bash
# End-to-end hardened demo of both apps + 9 live adversarial attack tests
cargo run --release --bin zcash-praxis -- demo-secure

# 4-file hardened marketplace workflow:
# 1. Seller publishes PUBLIC listing.zcpxe (zero secrets inside!) & keeps merchant_secret.json private
zcash-praxis market-list --in dataset.bin --price 50000000 --out-listing listing.zcpxe \
  --out-secret merchant_secret.json --hardened

# 2. Buyer inspects ONLY public listing.zcpxe, pays 0.75 ZEC, and emits ZK proof (zero spending keys!)
zcash-praxis market-buy --listing listing.zcpxe --amount 75000000 \
  --out-proof buyer_proof.json --out-block block.json

# 3. Stateless settlement verifier validates Groth16 + RPC bundle + finalized block -> issues unlock.json
zcash-praxis market-settle --secret merchant_secret.json --proof buyer_proof.json \
  --block block.json --out-unlock unlock.json

# 4. Buyer decrypts listing.zcpxe via parallel BN254 Praxis WE (v_new >= min_price + AEAD manifest AAD)
zcash-praxis market-open --listing listing.zcpxe --amount 75000000 \
  --unlock unlock.json --out unlocked.bin
```

### 3. Direct File-Based Swap & Pay-to-Decrypt POCs (`swap-*`, `pay-*`, `demo-usecases`)

```bash
cargo run --release --bin zcash-praxis -- demo-usecases

# Atomic Swap (lock any file to a Zcash Ironwood note spend):
zcash-praxis swap-setup --out-lock lock.json --out-witness witness.json
zcash-praxis swap-lock  --lock lock.json --in secret.txt --out swap.zcpxe
zcash-praxis swap-claim --in swap.zcpxe --witness witness.json --out recovered.txt

# Pay-to-Decrypt (encrypt to minimum price without knowing exact buyer payment):
zcash-praxis pay-lock    --in dataset.bin --price 50000000 --out listing.zcpxe --out-merchant merchant.json
zcash-praxis pay-buy     --merchant merchant.json --amount 75000000 --out-receipt receipt.json
zcash-praxis pay-decrypt --in listing.zcpxe --receipt receipt.json --out unlocked.bin
```

### 4. Core Verification, Compilation & Benchmark Commands

```bash
cargo run --release --bin zcash-praxis -- params-info       # Validate Params::main_bn254() & 7.88 GiB budget
cargo run --release --bin zcash-praxis -- ironwood-verify   # Verify full NU6.3 Ironwood ActionSpec & cross-addr rule
cargo run --release --bin zcash-praxis -- groth16-compile   # Full unfused BN254 Groth16 pairing verifier -> Relation
cargo run --release --bin zcash-praxis -- groth16-fused     # Trustless Pay/Swap Groth16 + unfused vs. 3x90-bit vs. 2-chain
cargo run --release --bin zcash-praxis -- pallas-groth16    # Non-native Pallas Poseidon + Sinsemilla in BN254 Groth16 + RPC JSON
cargo run --release --bin zcash-praxis -- arch-a-demo       # End-to-end Architecture A Fr2 pairing-verifier WE (8.76 MiB)
cargo run --release --bin zcash-praxis -- bench             # Streaming ZCPX throughput, GT ops/s & Kangaroo benchmark
cargo run --release --bin zcash-praxis -- demo-we           # Small streaming BN254 Praxis WE roundtrip
```

---

## Remaining Work for Mainnet Production

1. **Closing the BN254-in-BN254 `Params.main` Gap:** Our 3×90-bit fused CRT BN254 Groth16 verifier (`3.40M` vars / `16,517` gates) is `8.7×` vars / `9.7×` gates above `Params::main_bn254()` (`391,693` vars / `1,694` gates), whereas our native-`Fr` `k = 6` verifier (`279,654` vars / `1,098` gates) already fits inside `Params.main`. Full trustless production WE requires either expanding `Params` for BN254-in-BN254 or instantiating a native-`Fr` pairing-friendly outer curve.
2. **Full Depth-32 Orchard Action Proving & Halo 2 IPA Recursion:** All 5 Ironwood Action stages (`CommitIvk`, `NoteCommit_old`, `DeriveNullifier`, `NoteCommit_new`, `MerkleCRH`) already synthesize and satisfy BN254 R1CS bit-for-bit (`ironwood_in_groth16.rs`); practical depth-32 proving on commodity hardware will benefit from Halo 2 IPA recursion or folding before the final BN254 Groth16 wrap.
3. **GPU / Batched-MSM Acceleration for `ZCPX`:** Accelerating the BN254 `G1`/`G2` row encodings in `praxis-core::wire` with GPU MSM (Metal/CUDA) to cut `Params::main_bn254()` (`7.88 GiB`) encryption and Cut-and-Choose VWE verification times by an order of magnitude.
4. **Live `zcashd`/`zebra` Light-Client Integration & Lean 4 Differential KATs:** Connect `FinalizedBlockSnapshot` directly to live `zcashd`/`zebra` RPC endpoints (Crosslink PoS finality checkpoints) and add CI-generated JSON KATs directly from `psivesely/praxis-lean` and `zcash/ironwood` via `elan`.
