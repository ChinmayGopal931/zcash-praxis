# zcash-praxis

Practical Witness Encryption (**Praxis**) targeting **Zcash Ironwood (NU6.3)** cryptography, implemented in Rust and aligned directly with the Lean 4 formalizations:

- [`psivesely/praxis-lean`](https://github.com/psivesely/praxis-lean) (Lean `v4.33.1`) — formal correctness & extraction proofs for *Praxis: Practical Witness Encryption for NP* (Tse, Vanjani, Vesely).
- [`zcash/ironwood`](https://github.com/zcash/ironwood) (Lean `v4.30.0`) — formal soundness & balance-integrity verification for Zcash's Ironwood shielded pool (Halo 2 over Pasta/Pallas-Vesta, Sinsemilla, Poseidon, RedPallas).

## Architecture

Because Ironwood's Pasta curve cycle (**Pallas / Vesta**) is non-pairing-friendly while Praxis fundamentally requires a Type-3 bilinear pairing (`BilinearGroups q`), `zcash-praxis` keeps the Praxis witness encryption layer on **BN254** (inheriting `praxis-lean`'s `Params.main`, `Praxis.correctness`, and `Praxis.extraction`) and targets Ironwood statements as the NP witness:

1. **Architecture A (General — BN254 Groth16 wrapper):** Wrap a verified Zcash Ironwood Action inside an outer BN254 Groth16 SNARK (`IronwoodActionStatementCircuit`), compute the witness-assisted optimal Ate pairing witness (`F * w0^k * c^(p^2) = c^(6x+2) * c^p * c^(p^3)`), and compile the complete BN254 Groth16 pairing verifier into a Praxis Boolean quadratic `Relation<Fr>`.
2. **Architecture B (Direct — No Groth16 setup):** Compile Ironwood-bound Boolean predicates directly into Praxis's `Relation` format via `BooleanRelationBuilder` and encrypt/decrypt over BN254 using constant-RAM streaming `ZCPX` ciphertexts.

## Workspace Layout & Spec Alignment

| Crate / Module | Responsibility | Formal Spec Reference |
|---|---|---|
| `praxis-core::params` | `Params`, `Params::main_bn254()`, `Params::validate_bn254()` (`Params.Valid` + `BetaLaws` + `KummerIrreducible`) | `praxis-lean/Praxis/Params.lean`, `Constants.lean` |
| `praxis-core::relation` | Boolean quadratic-gate `Gate`, `Relation`, `InShape`, `Sat` | `praxis-lean/Praxis/Relation.lean` |
| `praxis-core::qap` | Constructive `RowPoints::construct_bn254`, dense `QapData`, and scalable barycentric `SparseQap` (`O(D + nnz(S))` with `rayon` + batch inversion) | `praxis-lean/Praxis/Domain.lean`, `QAP.lean` |
| `praxis-core::forms` | Negacyclic ring `R_q = F_q[Y]/(Y^d + 1)`, `FormOracle` (`Blake3FormOracle`), `phi`, `expand_form_vecs` | `praxis-lean/Praxis/Forms.lean` |
| `praxis-core::kummer` | Kummer field `F_q[X]/(X^n - c0)`, `sigma`, `kmul`, `Uw`, `Vw`, `lam` | `praxis-lean/Praxis/Kummer.lean` |
| `praxis-core::grid`, `stack` | Grid `Leg`/`Cell` indexing, honest rank-1 `weight`, `w_key`, `tie_poly`/`tie_quot` | `praxis-lean/Praxis/Grid.lean`, `Stack.lean` |
| `praxis-core::search` | Centered grid sampler, `c_x`, BSGS (`find_t_bsgs`), single-threaded & multi-threaded Pollard's Kangaroo (`find_t_kangaroo`, `find_t_kangaroo_parallel`) | `praxis-lean/Praxis/Search.lean` |
| `praxis-core::groups` | `BilinearGroups` trait + `ExpGroups` (`ZMod q` oracle) + `Bn254Groups` (`ark-bn254` pairings & `multi_pairing`) | `praxis-lean/Praxis/Setting.lean` |
| `praxis-core::published`, `wire` | Canonical `ZCPX` wire format (~7.88 GiB at `Params.main`), true streaming `encrypt_streaming_bn254` (`rayon` row-batched) & constant-RAM `decrypt_streaming_bn254` | `praxis-lean/Praxis/Published.lean` |
| `praxis-core::keys`, `enc`, `dec` | `Blake3Kdf`, `encrypt`, `decrypt`, and `2*K1 + 2*Mq + Wr + 1` (418 pairings/sector at `Params.main`) factored `eval_lambda_comb` cross-checked against literal Lean `evalComb` | `praxis-lean/Praxis/{Keys,Enc,Dec}.lean` |
| `praxis-ironwood::types`, `ironwood_crypto` | Deployed Ironwood Pallas bases (`NullifierK`, `ValueCommitV/R`, `SpendAuthG`, `CommitIvkR`, `NoteCommitR`, Sinsemilla `Q`s), exact `P128Pow5T3` Poseidon, `FullIronwoodActionWitness::satisfies_full_action_spec` | `zcash/ironwood/Zcash/Circuits/Action/{Spec,DeriveNullifier,RealBases}.lean`, `Poseidon/Constants.lean` |
| `praxis-ironwood::sinsemilla`, `sinsemilla_generators` | All 1,024 deployed Pallas Sinsemilla generators `S[0..1024]`, exact incomplete addition `⸭`, `CommitIvk`, `NoteCommit`, depth-32 `MerkleCRH` | `zcash/ironwood/Zcash/Circuits/Specs/{Sinsemilla,SinsemillaGenerators}.lean`, `Sinsemilla/Merkle.lean` |
| `praxis-ironwood::compiler`, `bn254_verifier` | `BooleanRelationBuilder` + CRT-sound 4×64-bit non-native BN254 `Fq`/`Fq2`/`G1`/`G2` gadgets | `praxis-lean/Praxis/Relation.lean` |
| `praxis-ironwood::groth16_pairing`, `groth16_fused`, `groth16_2chain` | Complete BN254 Groth16 optimal Ate pairing verifiers compiled into Praxis Boolean gates: baseline Karatsuba, 3×90-bit fused CRT (`U = 2,048`), and native-`Fr` `k = 6` 2-chain compiling strictly inside `Params::main_bn254()` | Architecture A verifier |
| `praxis-ironwood::groth16_bridge`, `trustless_circuit`, `pallas_in_groth16`, `ironwood_in_groth16` | Outer BN254 Groth16 circuits: `TrustlessIronwoodPayCircuit` / `TrustlessIronwoodSwapCircuit` (in-circuit depth-32 Poseidon Merkle + block finality), `IronwoodPallasInGroth16Circuit`, and complete non-native Pallas Ironwood Action gadgets inside BN254 R1CS (`32×32` 1,024-table private Sinsemilla lookup, 4-bit windowed fixed-base scalar mul, `CommitIvk`, `NoteCommit`, `DeriveNullifier`, `MerkleCRH`, and 5-stage `IronwoodFullActionGroth16Circuit`) | Architecture A bridge |
| `praxis-ironwood::arch_a_we` | End-to-end Architecture A streaming BN254 Witness Encryption (`N = 2,816`, ~8.8 MiB `ZPXE`+`ZCPX`) locked directly to a native-`Fr` `Fr2` pairing-verifier `Relation<Fr>` (zero `MQCommit`, zero shared secret) | Architecture A WE |
| `praxis-ironwood::envelope`, `mq_commit` | Hybrid `ZPXE` BLAKE3 Encrypt-then-MAC AEAD envelope (with full manifest AAD) + zero-auxiliary-variable Boolean Multivariate Quadratic (`MQ`) one-way commitment native to Praxis gates | Hybrid WE layer |
| `praxis-ironwood::usecases`, `secure_apps`, `vwe_swap` | End-to-end demo apps for **Shielded Atomic Swap**, **Pay-to-Decrypt Shielded Marketplace** (hardened v2 with strict public/private file split, RPC Orchard bundles, Groth16 proofs), and **Cut-and-Choose Verifiable Witness Encryption (`ZVWE` v1)** proving ahead of time (`R_i + D_i == Y` + deterministic BN254 `PraxisEnc` replay) that a valid proof unlocks adaptor key `Y = s * SpendAuthG` | Realistic Demo Apps & VWE |
| `praxis-cli` (`zcash-praxis`) | End-to-end CLI for parameter inspection, Ironwood verification, Groth16 verifier compilation, streaming `ZCPX` WE, `demo-secure`, `vwe-demo`, and file-based `vwe-*` / `market-*` / `swap-*` / `pay-*` workflows | CLI binary |

## Quickstart

Run the full release test suite (49 unit & integration tests across `praxis-core` and `praxis-ironwood`):

```bash
cargo test --workspace --release
```

Run **Cut-and-Choose Verifiable Witness Encryption** (buyer verifies `ZVWE` bundle **before paying** via additive Pallas blinding `R_i + D_i == Y` and deterministic BN254 encryption replay, then unlocks `s` with `s * SpendAuthG == Y`):

```bash
cargo run --release --bin zcash-praxis -- vwe-demo --rounds 6

# Or run the 3-step file-based VWE workflow:
zcash-praxis vwe-lock   --out swap.zvwe --out-witness wit.json --out-key key.json --rounds 10
zcash-praxis vwe-verify --in swap.zvwe   # Buyer runs BEFORE paying!
zcash-praxis vwe-claim  --in swap.zvwe --witness wit.json
```

Run the hardened v2 realistic demo apps (finality-bound Atomic Swap + strict public/private Pay-to-Decrypt Marketplace + 9 live adversarial attack tests):

```bash
cargo run --release --bin zcash-praxis -- demo-secure
```

### Hardened 4-File Marketplace Workflow (Strict Public / Private Separation)

```bash
# 1. Seller Alice publishes PUBLIC listing.zcpxe (zero secrets inside!) & keeps secret.json private
zcash-praxis market-list --in dataset.bin --price 50000000 --out-listing listing.zcpxe \
  --out-secret merchant_secret.json --hardened

# 2. Buyer Bob inspects ONLY public listing.zcpxe, pays 0.75 ZEC, and emits ZK payment proof (zero spending keys!)
zcash-praxis market-buy --listing listing.zcpxe --amount 75000000 \
  --out-proof buyer_proof.json --out-block block.json

# 3. Stateless settlement verifier validates Groth16 + RPC bundle + finalized block -> issues unlock.json
zcash-praxis market-settle --secret merchant_secret.json --proof buyer_proof.json \
  --block block.json --out-unlock unlock.json

# 4. Buyer decrypts listing.zcpxe via parallel BN254 Praxis WE (v_new >= min_price + AEAD manifest AAD)
zcash-praxis market-open --listing listing.zcpxe --amount 75000000 \
  --unlock unlock.json --out unlocked.bin
```

### Interactive File-Based Use-Case Workflows

**Use Case 1 — Shielded Atomic Swap (lock any file to a Zcash Ironwood note spend):**

```bash
# 1. Bob generates an authentic Ironwood spend witness & shares only public lock.json
zcash-praxis swap-setup --out-lock lock.json --out-witness witness.json

# 2. Alice encrypts a secret file using ONLY public lock.json
zcash-praxis swap-lock --lock lock.json --in secret.txt --out swap.zcpxe

# 3. Bob verifies full Ironwood ActionSpec & decrypts via BN254 Praxis pairings
zcash-praxis swap-claim --in swap.zcpxe --witness witness.json --out recovered.txt
```

**Use Case 2 — Pay-to-Decrypt Shielded Data Marketplace (encrypt to a minimum price without knowing exact payment):**

```bash
# 1. Merchant Alice encrypts dataset.bin for >= 0.5 ZEC (50,000,000 zat)
zcash-praxis pay-lock --in dataset.bin --price 50000000 --out listing.zcpxe --out-merchant merchant.json

# 2. Buyer Bob pays 0.75 ZEC (75,000,000 zat) to Alice's diversified Pallas address
zcash-praxis pay-buy --merchant merchant.json --amount 75000000 --out-receipt receipt.json

# 3. Buyer verifies Ironwood ActionSpec + Groth16 + BN254 pairing inequality (v_new >= min_price)
zcash-praxis pay-decrypt --in listing.zcpxe --receipt receipt.json --out unlocked.bin
```

Other CLI commands:

```bash
cargo run --release --bin zcash-praxis -- params-info
cargo run --release --bin zcash-praxis -- ironwood-verify
cargo run --release --bin zcash-praxis -- groth16-compile
cargo run --release --bin zcash-praxis -- groth16-fused
cargo run --release --bin zcash-praxis -- pallas-groth16
cargo run --release --bin zcash-praxis -- arch-a-demo
cargo run --release --bin zcash-praxis -- bench
cargo run --release --bin zcash-praxis -- demo-we
```

## Remaining Future Work for Full Mainnet Integration

1. **Halo 2 IPA / Full Non-Native Pallas Verification Inside Groth16**: Replace `IronwoodActionStatementCircuit`'s binding digest with either an in-circuit Halo 2 IPA verifier over Pallas/Vesta or full non-native Pallas Sinsemilla + Poseidon verification inside the outer BN254 Groth16 circuit.
2. **Gate-Packing & Params.main Circuit Fit**: Pack the compiled BN254 Groth16 pairing verifier (`groth16_pairing.rs`) into Praxis's high-degree quadratic gates (`U = 2,048`, up to 2,047 products per gate) so the entire verifier fits within `Params.main`'s `N = 391,693, gates_max = 1,694` envelope.
3. **Lean 4 Differential KATs**: Generate JSON known-answer tests directly from `psivesely/praxis-lean` and `zcash/ironwood` in CI with `elan` to cross-verify every byte against the Lean evaluators.
