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
| `praxis-ironwood::groth16_pairing` | Complete BN254 Groth16 optimal Ate pairing verifier compiled into Praxis Boolean quadratic gates (D-type Miller loop, witness-assisted final exponentiation with 3-Sylow cube root, `Fq12` Karatsuba & Frobenius) | Architecture A verifier |
| `praxis-ironwood::groth16_bridge` | `IronwoodActionStatementCircuit` & `IronwoodActionBindingCircuit` over BN254 (`ark-groth16`) | Architecture A bridge |
| `praxis-cli` (`zcash-praxis`) | End-to-end CLI for parameter inspection, Ironwood verification, Groth16 verifier compilation, and streaming `ZCPX` witness encryption | CLI binary |

## Quickstart

Run the full release test suite (28 unit & integration tests across `praxis-core` and `praxis-ironwood`):

```bash
cargo test --workspace --release
```

Run the `zcash-praxis` CLI subcommands:

```bash
# Inspect validated Params.main (100-bit BN254) and ZCPX ~7.88 GiB wire budget
cargo run --release --bin zcash-praxis -- params-info

# Verify a complete Zcash Ironwood (NU6.3) ActionSpec witness (Poseidon + Sinsemilla + depth-32 Merkle)
cargo run --release --bin zcash-praxis -- ironwood-verify

# Prove an Ironwood Action in BN254 Groth16 and compile the complete optimal Ate pairing verifier
cargo run --release --bin zcash-praxis -- groth16-compile

# Run end-to-end streaming BN254 Witness Encryption (ZCPX) with constant-RAM decryption
cargo run --release --bin zcash-praxis -- demo-we
```

## Remaining Future Work for Full Mainnet Integration

1. **Halo 2 IPA / Full Non-Native Pallas Verification Inside Groth16**: Replace `IronwoodActionStatementCircuit`'s binding digest with either an in-circuit Halo 2 IPA verifier over Pallas/Vesta or full non-native Pallas Sinsemilla + Poseidon verification inside the outer BN254 Groth16 circuit.
2. **Gate-Packing & Params.main Circuit Fit**: Pack the compiled BN254 Groth16 pairing verifier (`groth16_pairing.rs`) into Praxis's high-degree quadratic gates (`U = 2,048`, up to 2,047 products per gate) so the entire verifier fits within `Params.main`'s `N = 391,693, gates_max = 1,694` envelope.
3. **Lean 4 Differential KATs**: Generate JSON known-answer tests directly from `psivesely/praxis-lean` and `zcash/ironwood` in CI with `elan` to cross-verify every byte against the Lean evaluators.
