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

- **`ZCPX` v1 (`praxis-core::wire`)**: Canonical BN254 Praxis ciphertext stream (`~7.88 GiB` at `Params::main_bn254()`), produced by coalesced `1–2 MiB` `rayon`-parallel streaming encryption (`encrypt_streaming_bn254` / `encrypt_streaming_bn254_with_coins`) with 10-bit signed Booth comb tables and opened in constant RAM (`56.3 MiB` RSS for streaming forms at `Params.main`) by parallel streaming decryption (`decrypt_streaming_bn254`, using Pippenger `VariableBaseMSM`, mixed projective+affine folding, batched 128-bit RLC `G2` subgroup checks, and byte-skipping for unused or `x[i] == 0` entries).
- **`ZPXE` v1 (`praxis-ironwood::envelope`)**: Hybrid authenticated envelope combining a UTF-8 JSON manifest (authenticated as AEAD AAD), BLAKE3 keyed XOF stream cipher + constant-time Encrypt-then-MAC for arbitrary-length files, and a trailing `ZCPX` stream encrypting the 256-bit DEK.
- **`ZVWE` v1 (`praxis-ironwood::vwe_swap`)**: Compact binary Cut-and-Choose VWE bundle storing the JSON header (manifest, `Y`, all `(R_i, D_i, ct_blake3_i)` commitments, 64-byte `(r_i, round_seed_i)` openings for `OPEN`, and `d_j` offsets for `CLOSED`) followed by raw `ZCPX` ciphertexts only for `CLOSED` rounds.

---

## Workspace Layout & Spec Alignment

| Crate / Module | Responsibility | Formal Spec / Role |
|---|---|---|
| `praxis-core::params` | `Params`, `Params::main_bn254()`, `Params::for_bn254_circuit()`, `Params::validate_bn254()` (`Params.Valid` + `BetaLaws` + `KummerIrreducible`) | `praxis-lean/Praxis/{Params,Constants}.lean` |
| `praxis-core::relation` | Generic Boolean quadratic-gate `Gate<F>`, `Relation<F>`, `InShape`, `Sat` | `praxis-lean/Praxis/Relation.lean` |
| `praxis-core::qap` | Constructive `RowPoints::construct_bn254`, dense `QapData`, and scalable `O(D log D)` `SparseQap` (coset-factorized `Z_gates(X) = P_delta(X^U)`, `O(N)` factorial `Z0'`, coset FFTs, 2-piece CRT, `O(D)` `hk` linear division) | `praxis-lean/Praxis/{Domain,QAP}.lean` |
| `praxis-core::forms` | Negacyclic ring `R_q = F_q[Y]/(Y^d + 1)`, parallel zero-expansion `Blake3FormOracle::{eval_z, eval_lam_batch, sample_forms}` (`56.3 MiB` peak RSS at `Params.main`), `phi` | `praxis-lean/Praxis/Forms.lean` |
| `praxis-core::kummer` | Kummer field `F_q[X]/(X^n - c0)`, `sigma`, `kmul`, `Uw`, `Vw`, `lam`, `HonestWeights::compute_streaming` | `praxis-lean/Praxis/Kummer.lean` |
| `praxis-core::grid`, `stack` | Grid `Leg`/`Cell` indexing, honest rank-1 `weight`, `w_key`, `tie_poly`/`tie_quot` | `praxis-lean/Praxis/{Grid,Stack}.lean` |
| `praxis-core::search` | Centered grid sampler, `c_x`, BSGS (`find_t_bsgs`), multi-threaded Pollard's Kangaroo with zero-alloc `gt_u64_tag` and 2-stage sub-Gaussian `[-6σ_t, +6σ_t]` windowing (`find_t_auto_windowed`) | `praxis-lean/Praxis/Search.lean` |
| `praxis-core::groups` | `BilinearGroups` trait + `ExpGroups` (`ZMod q` oracle) + `Bn254Groups` (`ark-bn254` pairings, `multi_pairing`, cached 10-bit signed Booth fixed-base `G1`/`G2` comb tables, `batch_enc1_affine`/`batch_enc2_affine`, zero-alloc `gt_u64_tag`, and cached `GT` generator) | `praxis-lean/Praxis/Setting.lean` |
| `praxis-core::published`, `wire` | Canonical `ZCPX` wire format (`7.90 GiB` at `Params.main`), coalesced `1–2 MiB` parallel-serialized `encrypt_streaming_bn254[_with_coins]` & constant-RAM Pippenger-MSM `decrypt_streaming_bn254` | `praxis-lean/Praxis/Published.lean` |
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

All numbers below are measured on Apple Silicon (10 cores, `--release` with `lto = "thin"`, `codegen-units = 1`, `ark-ff/{parallel,asm}`, `ark-ec/parallel`, `ark-poly/parallel`, `blake3/rayon`, 10-bit signed Booth `G1`/`G2` comb tables, Pippenger MSM streaming decrypt, zero-expansion streaming forms, and `O(D log D)` `SparseQap`; **312/312 tests passing** including full E2E suites across `praxis-core` and `praxis-ironwood`, 0 `clippy` warnings):

| Component / Benchmark | Measured Metric |
|---|---|
| `Params::main_bn254()` (`params-info`) | `N = 391,693`, `gates_max = 1,694`, `U = 2,048`, `D = 3,861,007`, `418` pairings/sector, `7.90 GiB` `ZCPX` |
| `Params::main_bn254()` Forms & `SparseQap` | Streaming `eval_z` **`5.87s`**, `eval_lam_batch(3)` **`5.48s`** (**`56.3 MiB` peak RSS**, down from `57.8 GiB`); `SparseQap::new` **`4.89s`**, `honest_quot` **`12.13s`** |
| Groth16 Pairing Verifier — Baseline (`groth16_pairing`) | `43,737,432` Boolean vars, `384,523` gates (`4.31s` compile) |
| Groth16 Pairing Verifier — 3×90-bit Fused CRT (`groth16_fused`) | `3,398,946` Boolean vars (**12.9× fewer**), `16,517` gates (**23.3× fewer**, `1.56s` compile with `Copy` `Fq90Var`) |
| Native-`Fr` `k = 6` 2-Chain Verifier (`groth16_2chain`) | `279,654` Boolean vars, `1,098` gates (`47.3ms` compile) — **fits strictly inside `Params::main_bn254()`** |
| Non-Native Pallas `P128Pow5T3` + Sinsemilla in BN254 Groth16 (`pallas-groth16`) | **`230,081`** BN254 R1CS constraints (**-58.3%** via Sparse-MDS + fused row reduction), prove+verify **`5.15s`** (**3.3× faster**), bit-for-bit match with `pasta_curves::pallas` |
| Architecture A Streaming BN254 WE (`arch-a-demo`, `N = 2,816`) | `8.76 MiB` (`ZPXE`+`ZCPX`), encrypt **`356.7ms` (`24.56 MiB/s`)**, parallel MSM decrypt **`364.4ms` (`24.04 MiB/s`, 6.2× faster!)** |
| Parallel Streaming `ZCPX` (`bench`, `N = 256`, `0.86 MiB`) | Encrypt **`94.0ms` (`9.15 MiB/s`)**, parallel decrypt **`266.0ms` (`3.23 MiB/s`)**; BN254 `GT` **`535k ops/s`/core** (`~5.35M ops/s` on 10 cores); Kangaroo `|t| <= 150k` in **`2.16ms`** |
| Hardened v2 Demo Apps (`demo-secure`) | App 1 Swap (`0.85 MiB`): **`1.36s`** (**4/4 attacks rejected**); App 2 Marketplace (`Hardened`, `0.98 MiB`): **`830ms`** (**5/5 attacks rejected**, pinned VK + finality enforcement) |
| Cut-and-Choose VWE (`vwe-demo --rounds 6`, `13.82 MiB` `ZVWE`) | Create **`1.67s`**, buyer **pre-pay verify** **`572ms`** (0-alloc streaming BLAKE3 replay, **4/4 seller cheats caught**), post-pay claim **`226ms` (8.0× faster!, `s · SpendAuthG == Y`)** |

### Production 100-Bit Security Timings (Extrapolated from Measured Rates)

Extrapolating directly from our measured 10-core Apple Silicon rates (`24.56 MiB/s` streaming encrypt, `24.04 MiB/s` parallel MSM decrypt fold, `5.35M BN254 GT ops/s` across 10 cores with zero-alloc `gt_u64_tag` and 2-stage sub-Gaussian `[-6σ_t, +6σ_t]` Kangaroo windowing) and exact `Params::main_bn254()` counts (`n = 4608, K1 = 192, K2 = 12, g ≈ 1.74×10¹⁵`):

#### Single Ciphertext at 100-Bit Praxis Security

| Regime | Wire Size (`ZCPX`) | Current 10-Core Laptop CPU (10-bit Booth + MSM + 2-Stage Kangaroo) | 64-Core Server | Single GPU (RTX 4090 / H100 est.) |
|---|---|---|---|---|
| **Small Circuit (`N = 256`, Arch B Swap/Pay)** | **19.4 MiB** | Enc: **~0.8s** · Dec fold: **~0.8s** · Stage-1 Kangaroo (`6σ_t`): **~1.4 min** | Enc: **< 0.2s** · Dec fold: **< 0.2s** · Kangaroo: **~13s** | Enc: **< 0.2s** · Dec + Kangaroo: **~1–2s** |
| **Medium Circuit (`N = 2,816`, Arch A `Fr2`)** | **72.0 MiB** | Enc: **~2.9s** · Dec fold: **~3.0s** · Stage-1 Kangaroo (`6σ_t`): **~2.5 min** | Enc: **~0.5s** · Dec fold: **~0.5s** · Kangaroo: **~23s** | Enc: **< 0.5s** · Dec + Kangaroo: **~2–5s** |
| **Full `Params::main_bn254()` (`N = 391,693`, Full Groth16 Verifier)** | **7.90 GiB** (`151.5M G1 + 56.8M G2`) | Enc: **~5.5 min** · Dec fold + QAP: **~5.8 min** · Stage-1 Kangaroo (`6σ_t`, `2.7×10⁹` ops): **~8.6 min** (**~14.5 min total dec**) | Enc: **~52s** · Dec fold + QAP: **~55s** · Kangaroo: **~1.3 min** (**~2.3 min total dec**) | Enc: **~15–40s** · Dec fold + 836 pairings: **~10–20s** · Kangaroo: **~5–15s** (**~30–60s total dec**) |

*(The 836 factored BN254 pairings themselves take `< 0.1s` on 10 cores, and `SparseQap::honest_quot` + streaming `HonestWeights` take `18s` total in `56.3 MiB` forms RSS; Stage-1 `[-6σ_t, +6σ_t]` Kangaroo succeeds with probability `> 1 - 10⁻⁵` and falls back to full `[-t_bound, +t_bound]` for 100% worst-case completeness.)*

#### Cut-and-Choose VWE Overhead at 100-Bit Praxis Security

Cut-and-Choose scales encryption by `k_total`, pre-payment verification by `k_open = k_total / 2`, and wire size by `k_closed = k_total / 2`, while post-payment decryption remains **1×** (decrypting only the first honest closed ciphertext):

| VWE Configuration | Soundness (`1 / C(k, k/2)`) | Small Circuit (`N = 256`, 100-bit Praxis) | Full `Params::main_bn254()` (`N = 391,693`) |
|---|---|---|---|
| **`k = 10`** (5 open / 5 closed, e.g. with slashing bond) | `1 / 252` (~8 bits) | Wire: **97 MiB** · 10-core: Enc **~8s**, Verify **~4s**, Dec **~1.4 min** | Wire: **39.5 GiB** · 10-core: **~55 min** enc · 64-core: **~8.7 min** enc · GPU: **~3–8 min** enc |
| **`k = 40`** (20 open / 20 closed, standalone) | `< 2⁻³⁷` (`7.3×10⁻¹²`) | Wire: **388 MiB** · 10-core: Enc **~32s**, Verify **~16s**, Dec **~1.4 min** · 64-core: Enc **~5s**, Verify **~2.5s** | Wire: **158 GiB** · 10-core: **~3.7 hr** enc · 64-core: **~35 min** enc · GPU: **~15–40 min** enc (bandwidth-bound) |
| **`k = 80`** (40 open / 40 closed, high security) | `< 2⁻⁷⁶` | Wire: **776 MiB** · 10-core: Enc **~64s**, Verify **~32s** · 64-core: Enc **~10s** | Wire: **316 GiB** (impractical without `zk-PoCE`) |

**Key takeaway:** With 10-bit signed Booth comb tables, coalesced streaming I/O, Pippenger MSM decrypt, zero-expansion streaming forms (`56.3 MiB` RSS), `O(D log D)` `SparseQap`, and 2-stage sub-Gaussian Kangaroo, **100-bit small-circuit Praxis (`N = 256`, `19.4 MiB`) encrypts in ~0.8 seconds** on a laptop CPU (and `k = 40` Cut-and-Choose VWE creates in **~32s** and pre-pay verifies in **~16s**). Full `Params::main_bn254()` (`7.90 GiB`) now encrypts in **~5.5 min** and decrypts in **~14.5 min** on a 10-core laptop CPU (**~52s** enc / **~2.3 min** dec on 64 cores), while full-size pre-payment verifiability favors either small `k` + an economic bond or replacing cut-and-choose with a **zk-PoCE** (`k = 1`, collapsing all 208M `G1`/`G2` elements into two Fiat-Shamir random linear combinations outside the SNARK and proving the scalar exponents + single `GT` KDF step in native `Fr_BN254` with `~2⁻²⁵⁴` Schwartz–Zippel soundness).

---

## Quickstart & CLI Reference

### Run the Full Test Suite (312 Tests)

```bash
cargo test --workspace --release -- --include-ignored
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
