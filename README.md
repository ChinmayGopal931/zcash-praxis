# zcash-praxis

Practical Witness Encryption (**Praxis**) targeting **Zcash Ironwood (NU6.3)** cryptography, built in Rust against the Lean 4 formalizations:

- [`psivesely/praxis-lean`](https://github.com/psivesely/praxis-lean) (Lean `v4.33.1`) — formal correctness & extraction proofs for *Praxis: Practical Witness Encryption for NP* (Tse, Vanjani, Vesely).
- [`zcash/ironwood`](https://github.com/zcash/ironwood) (Lean `v4.30.0`) — formal soundness & balance-integrity verification for Zcash's Ironwood shielded pool (Halo 2 over Pasta/Pallas-Vesta, Sinsemilla, Poseidon, RedPallas).

## Architecture

Because Ironwood's Pasta curve cycle (**Pallas / Vesta**) is non-pairing-friendly while Praxis fundamentally requires a Type-3 bilinear pairing (`BilinearGroups q`), `zcash-praxis` keeps the Praxis witness encryption layer on **BN254** (inheriting `praxis-lean`'s `Params.main`, `Praxis.correctness`, and `Praxis.extraction`) and targets Ironwood statements as the NP witness:

1. **Architecture A (General — BN254 Groth16 wrapper):** Wrap an Ironwood Halo 2 Action proof or Ironwood note/nullifier/Merkle statement inside an outer BN254 Groth16 SNARK, and instantiate Praxis at `Params.main` over the BN254 Groth16 verifier circuit (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`).
2. **Architecture B (Direct — No Groth16 setup):** Compile small Ironwood-bound Boolean predicates directly into Praxis's `Relation` format via `BooleanRelationBuilder` (either within `Params.main` or with smaller custom parameters certified by `praxis-lean`'s parametric `Praxis.Lift.liftHolds`).

## Workspace Layout & Alignment with `praxis-lean` / `zcash/ironwood`

| Crate / Module | Responsibility | Formal Spec Reference |
|---|---|---|
| `praxis-core::params` | `Params`, `Params::main_bn254()`, `Params::validate_bn254()` (`Params.Valid` + `BetaLaws` + `KummerIrreducible`) | `praxis-lean/Praxis/Params.lean`, `Constants.lean` |
| `praxis-core::relation` | Boolean quadratic-gate `Gate`, `Relation`, `InShape`, `Sat` | `praxis-lean/Praxis/Relation.lean`, `Algebra/Definitions/Relation.lean` |
| `praxis-core::qap` | Constructive `RowPoints::construct_bn254` (`Admissible`), `QapData`, constructive `honest_quot` (`HonestQuotient` + `AllowedRem`) | `praxis-lean/Praxis/Domain.lean`, `QAP.lean` |
| `praxis-core::forms` | Negacyclic ring `R_q = F_q[Y]/(Y^d + 1)`, `FormOracle` (`Blake3FormOracle`), `phi`, `expand_form_vecs` | `praxis-lean/Praxis/Forms.lean` |
| `praxis-core::kummer` | Kummer field `F_q[X]/(X^n - c0)`, `sigma`, `kmul`, `Uw`, `Vw`, `lam` | `praxis-lean/Praxis/Kummer.lean` |
| `praxis-core::grid`, `stack` | Grid `Leg`/`Cell` indexing, honest rank-1 `weight`, `w_key`, `tie_poly`/`tie_quot` | `praxis-lean/Praxis/Grid.lean`, `Stack.lean` |
| `praxis-core::search` | Centered grid sampler (`centeredZ`/`centeredF`), exact `c_x`, Baby-Step Giant-Step `find_t_bsgs`, and low-memory Pollard's Kangaroo `find_t_kangaroo` | `praxis-lean/Praxis/Search.lean`, `Algebra/Definitions/Sampler.lean` |
| `praxis-core::groups` | `BilinearGroups` trait + `ExpGroups` (`ZMod q` test oracle) + `Bn254Groups` (`ark-bn254` pairings + `multi_pairing`) | `praxis-lean/Praxis/Setting.lean` |
| `praxis-core::published`, `wire` | Exact ciphertext indices `G1Idx`/`G2Idx`, canonical `g1_order`/`g2_order`, streaming compressed BN254 wire serialization (~7.88 GiB at `Params.main`) | `praxis-lean/Praxis/Published.lean` |
| `praxis-core::keys` | `Blake3Kdf` over canonical $[\kappa]_T$ (matching final paper rather than `praxis-lean`'s `Sym2` workaround) | `praxis-lean/Praxis/Keys.lean`, `README.md` |
| `praxis-core::enc`, `dec` | `encrypt`, `encrypt_with_coins`, rank-1 factored `eval_lambda_comb` (cross-checked against literal Lean `evalComb`), `decrypt` | `praxis-lean/Praxis/Enc.lean`, `Dec.lean` |
| `praxis-ironwood::types` | `IronwoodActionPublic`, `IronwoodNote`, `IronwoodMerklePath` (depth 32) on `pasta_curves::pallas` | `zcash/ironwood/Zcash/Circuits/Specs/Types.lean` |
| `praxis-ironwood::ironwood_crypto` | Deployed Ironwood Pallas bases (`NullifierK`, `ValueCommitV/R`, `SpendAuthG`, Sinsemilla `Q`s), exact `P128Pow5T3` Poseidon, `derive_nullifier`, `value_commit`, `spend_auth_rk`, NU6.3 cross-address check | `zcash/ironwood/Zcash/Circuits/Action/{Spec,DeriveNullifier,RealBases}.lean`, `Poseidon/Constants.lean` |
| `praxis-ironwood::compiler`, `bn254_verifier` | `BooleanRelationBuilder` + CRT-sound 4×64-bit non-native BN254 `Fq`/`Fq2`/`G1`/`G2` gadgets compiling Groth16 proof checks into Praxis `Relation<Fr>` | `praxis-lean/Praxis/Relation.lean` |
| `praxis-ironwood::groth16_bridge` | BN254 Groth16 wrapper (`ark-groth16`) anchored to `IronwoodActionPublic` | Architecture A bridge |

## Running Tests

```bash
cargo test
```

## Roadmap to Full 100-bit Production Deployment (`Params.main`)

1. **BN254 Groth16 verifier circuit compiler**: Compile the BN254 Groth16 pairing verifier into `Relation<Fr>` fitting `Params.main` (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`) and verify its encoding in Lean 4.
2. **Large-domain QAP & streaming I/O**: Replace dense $O(D^2)$ Lagrange interpolation with NTT/FFT evaluation-domain QAP construction for $D = 3{,}861{,}007$, and stream the ~7.88 GiB ciphertext rather than buffering all group elements in RAM.
3. **Pollard's Kangaroo search**: Replace in-memory BSGS (`find_t_bsgs`) with parallel Pollard's Kangaroo centered at `c_x` for $t_{\text{bound}} \approx 6.8 \times 10^{20}$.
4. **Full Ironwood Action / Halo 2 circuit**: Replace the demo `IronwoodActionBindingCircuit` with either a Halo 2 IPA verifier or full non-native Pallas Sinsemilla + Poseidon Ironwood Action constraints inside the outer BN254 Groth16 circuit.
5. **Lean 4 KAT cross-verification**: Install `elan` and generate JSON KATs directly from `psivesely/praxis-lean` at toy parameters to differential-test `praxis-core`.
