# ark-bn254-metal

Pure-Rust Apple Silicon **Metal GPU** acceleration for [`ark-bn254`](https://crates.io/crates/ark-bn254), with zero C++/Xcode build scripts (runtime shader compilation via `objc2-metal`) and automatic CPU fallback on non-macOS or headless hosts.

## Features

- **Batch `Fq` & `Fq2` Montgomery arithmetic** (`fq_mont_{add,sub,mul,square}_batch`, `fq2_mont_{add,sub,mul,square}_batch`)
- **10-bit signed Booth fixed-base `G1` & `G2` batch scalar multiplication** (`batch_enc1_affine`, `batch_enc2_affine`, `batch_enc1_compressed_into`, `batch_enc2_compressed_into`) — achieves **`46.26 MiB/s`** sustained compressed `G1`/`G2` streaming throughput on Apple M1 Max
- **Parallel `Fq12` (`GT`) Pollard's Kangaroo discrete-log solver** (`find_t_kangaroo_parallel`) with 128-bit distance tracking and automatic CPU fallback (BSGS + multi-threaded GPR 3-Kangaroo)

## Quick Example

```rust
use ark_bn254::{Bn254, Fr, G1Affine, G2Affine};
use ark_ec::pairing::Pairing;
use ark_bn254_metal::{GpuBackend, batch_enc1_affine, find_t_kangaroo_parallel};

let backend = GpuBackend::auto(); // Metal GPU on Apple Silicon, CPU fallback elsewhere

// Fixed-base G1 batch encoding on Metal GPU
let scalars: Vec<Fr> = (1..=4096u64).map(Fr::from).collect();
let points = batch_enc1_affine(&backend, &scalars);
assert_eq!(points.len(), 4096);

// Parallel Fq12 Pollard's Kangaroo discrete-log search in [-150_000, +150_000]
let base = Bn254::pairing(G1Affine::generator(), G2Affine::generator());
let target = base * (-Fr::from(60_000u64));
let t = find_t_kangaroo_parallel(&backend, &target, &base, 150_000, 32.0);
assert_eq!(t, Some(-60_000));
```

Set `PRAXIS_DISABLE_GPU=1` (or pass `GpuBackend::disabled()`) to force deterministic CPU fallback.
