//! **Cut-and-Choose Verifiable Witness Encryption (VWE)** for trustless Zcash Ironwood
//! shielded atomic swaps over real BN254 pairings (`ZVWE` v1 wire format).
//!
//! ## Solving the Buyer's Pre-Payment Dilemma
//!
//! In raw Witness Encryption, a malicious seller could publish random BN254 group elements
//! (junk `ZCPX`) or encrypt a fake secret, causing a buyer who pays first to get nothing.
//!
//! This module implements **non-interactive Fiat-Shamir Cut-and-Choose VWE with additive
//! Pallas blinding** locked directly to an **Architecture A** pairing-verifier `Relation<Fr>`
//! ([`crate::arch_a_we`], zero `MQCommit`, zero shared secret, zero online seller/oracle!):
//!
//! - **Target secret:** A 255-bit adaptor scalar `s ∈ pallas::Scalar` unlocking public
//!   counterparty/RedPallas adaptor key **`Y = s · SpendAuthG`** (`s · G == Y`).
//! - **Commitment phase (`i = 0..k_total`):**
//!   - Seller samples random `r_i ∈ pallas::Scalar` and 32-byte `round_seed_i`, sets
//!     `d_i = s - r_i`, commits `(R_i = r_i · G, D_i = d_i · G)` with `R_i + D_i == Y`,
//!     deterministically encrypts `CT_i = PraxisEnc(pp, r_i, round_seed_i)` on BN254,
//!     and commits `ct_hash_i = BLAKE3(CT_i)`.
//! - **Fiat-Shamir challenge:**
//!   - Deterministically derives an unbiasable subset `OPEN ⊂ {0..k_total}` of size `k_open`
//!     from `BLAKE3(domain || manifest || Y || k_total || k_open || all (R_i, D_i, ct_hash_i))`.
//! - **Pre-payment verification ([`verify_vwe_bundle_before_paying`]):**
//!   - Runs **BEFORE** the buyer spends a single zatoshi on Zcash!
//!   - Checks `R_i + D_i == Y` for every `i`, recomputes Fiat-Shamir `OPEN`/`CLOSED`,
//!   - Replays deterministic BN254 encryption on every `i ∈ OPEN` (`r_i · G == R_i` and
//!     `BLAKE3(PraxisEnc(pp, r_i, round_seed_i)) == ct_hash_i`) sequentially per round while
//!     streaming directly into `blake3::Hasher` (with internal `rayon` parallelism inside BN254
//!     encryption, 0-byte replay buffer RAM, and zero knowledge of `d_i`!),
//!   - Checks `d_j · G == D_j` and `BLAKE3(CT_j) == ct_hash_j` for every `j ∈ CLOSED`.
//!   - **Cheating probability:** Seller can cheat only if *all* `k_total - k_open` closed
//!     ciphertexts are corrupted while *all* `k_open` opened ciphertexts are honest:
//!     `Pr[cheat] <= 1 / C(k_total, k_open)` (`< 2^{-37}` at `k = 40`, `< 2^{-76}` at `k = 80`).
//! - **Post-payment trustless claim ([`decrypt_vwe_adaptor_secret`]):**
//!   - Buyer supplies their valid Architecture A pairing witness, decrypts the first honest
//!     closed `CT_j → r_j`, verifies `r_j · G == R_j`, and recovers **`s = r_j + d_j`**
//!     satisfying **`s · G == Y`** with zero interaction with the seller!

use std::collections::BTreeSet;
use std::io::{Cursor, Read, Write};

use ff::PrimeField;
use group::{Group, GroupEncoding};
use pasta_curves::pallas;
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Coins, Msg, Params, RowPoints, Seed, SparsePublicParams,
    SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254_with_coins, wire_byte_len,
};
use rand::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

use crate::arch_a_we::{
    ArchAPairingManifest, ArchAPairingWitness, build_arch_a_pairing_relation,
    sample_arch_a_pairing_statement,
};
use crate::ironwood_crypto::spend_auth_g;
use crate::types::IronwoodActionPublic;
use crate::usecases::{
    pallas_point_from_hex, pallas_point_to_hex, pallas_scalar_from_hex, pallas_scalar_to_hex,
};

pub const ZVWE_MAGIC: &[u8; 4] = b"ZVWE";
pub const ZVWE_VERSION: u32 = 1;
const FS_DOMAIN: &[u8] = b"zcash-praxis/vwe-cut-and-choose/adaptor-swap/v1";

/// Compact, validated BN254 Praxis parameters for Cut-and-Choose VWE over the Architecture A
/// `Fr2` pairing-verifier `Relation<Fr>` (`N = 2,816`, `gates = 16`, `U = 8`, `n = 8`, `ring_d = 4`,
/// `K1 = 2`, `K2 = 2`, `m = 4 = K1 * K2`, `rows = 1`).
///
/// Reduces each round's `ZCPX` ciphertext to ~2.4 MiB (3.6× smaller & faster than `n = 16, K2 = 4`),
/// allowing multi-round cut-and-choose proofs to run in seconds on a laptop.
pub fn vwe_arch_a_praxis_params() -> Params {
    Params::for_bn254_circuit(2816, 16, 8, 8, 4, 2, 2, 4, 4, 5)
        .expect("VWE Architecture A BN254 params must be valid")
}

/// Construct a deterministic Architecture A pairing statement configured with
/// [`vwe_arch_a_praxis_params`].
pub fn sample_vwe_arch_a_statement(
    action_public: &IronwoodActionPublic,
    description: impl Into<String>,
) -> (ArchAPairingManifest, ArchAPairingWitness) {
    let (mut manifest, wit) = sample_arch_a_pairing_statement(action_public, description);
    manifest.praxis_params = vwe_arch_a_praxis_params();
    (manifest, wit)
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err(format!("expected 64 hex chars, got {}", s.len()));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
    }
    Ok(out)
}

/// Exact binomial coefficient `C(n, k)` as `f64` for reporting exact cheating-probability bounds.
pub fn binomial_f64(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut acc = 1.0f64;
    for i in 1..=k {
        acc *= (n - k + i) as f64 / (i as f64);
    }
    acc
}

/// Commitment published for every round `i ∈ 0..k_total` BEFORE the Fiat-Shamir challenge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VweRoundCommitment {
    pub r_point_hex: String,
    pub d_point_hex: String,
    pub ct_blake3_hex: String,
}

/// Opened round `i ∈ OPEN`: reveals `(r_i, round_seed_i)` so the buyer can deterministically
/// replay BN254 Praxis encryption and check `r_i · G == R_i` without learning `s`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VweOpenedRound {
    pub index: usize,
    pub r_scalar_hex: String,
    pub round_seed_hex: String,
}

/// Closed round metadata `j ∈ CLOSED`: reveals `d_j = s - r_j` (`d_j · G == D_j`); the raw
/// `ZCPX` ciphertext bytes follow in the binary `ZVWE` stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VweClosedRoundMeta {
    pub index: usize,
    pub d_scalar_hex: String,
    pub ct_len: u64,
}

/// JSON header of a `ZVWE` v1 Verifiable Witness Encryption bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VweBundleHeader {
    pub kind: String,
    pub manifest: ArchAPairingManifest,
    pub adaptor_pub_y_hex: String,
    pub k_total: usize,
    pub k_open: usize,
    pub commitments: Vec<VweRoundCommitment>,
    pub opened: Vec<VweOpenedRound>,
    pub closed: Vec<VweClosedRoundMeta>,
}

/// In-memory or parsed Cut-and-Choose VWE Adaptor Bundle (`ZVWE` v1).
#[derive(Clone, Debug)]
pub struct VweAdaptorBundle {
    pub header: VweBundleHeader,
    /// Raw BN254 `ZCPX` ciphertexts aligned 1-to-1 with `header.closed`.
    pub closed_ciphertexts: Vec<Vec<u8>>,
}

/// Verification summary returned to the buyer **before** paying on Zcash.
#[derive(Clone, Debug)]
pub struct VweVerificationReport {
    pub k_total: usize,
    pub k_open: usize,
    pub k_closed: usize,
    pub adaptor_pub_y_hex: String,
    pub soundness_bits: f64,
    pub cheating_prob_upper_bound: f64,
    pub total_closed_bytes: usize,
}

/// Deterministically sample `(form_seed, Coins)` from a 32-byte `round_seed` and stream-encrypt
/// `msg` into `w`.
fn deterministic_encrypt_round_into<W: Write>(
    w: &mut W,
    pp: &SparsePublicParams,
    msg: &Msg,
    round_seed: [u8; 32],
) -> Result<(), String> {
    let mut r = StdRng::from_seed(round_seed);
    let mut form_seed: Seed = [0u8; 32];
    r.fill_bytes(&mut form_seed);
    let coins = Coins::sample_valid_sparse(pp, &mut r);
    encrypt_streaming_bn254_with_coins(w, pp, &Blake3FormOracle, &Blake3Kdf, msg, form_seed, &coins)
        .map_err(|e| format!("deterministic Praxis encrypt failed: {e}"))?;
    Ok(())
}

/// Deterministically sample `(form_seed, Coins)` from a 32-byte `round_seed` and stream-encrypt
/// `msg` directly into `blake3::Hasher` without allocating a ciphertext buffer.
fn deterministic_encrypt_round_hash(
    pp: &SparsePublicParams,
    msg: &Msg,
    round_seed: [u8; 32],
) -> Result<[u8; 32], String> {
    let mut hasher = blake3::Hasher::new();
    deterministic_encrypt_round_into(&mut hasher, pp, msg, round_seed)?;
    Ok(*hasher.finalize().as_bytes())
}

/// Deterministically sample `(form_seed, Coins)` from a 32-byte `round_seed` and encrypt `msg`
/// into raw BN254 `ZCPX` bytes.
fn deterministic_encrypt_round(
    pp: &SparsePublicParams,
    msg: &Msg,
    round_seed: [u8; 32],
) -> Result<Vec<u8>, String> {
    let mut ct = Vec::with_capacity(wire_byte_len(&pp.params));
    deterministic_encrypt_round_into(&mut ct, pp, msg, round_seed)?;
    Ok(ct)
}

/// Deterministically derive the exact Fiat-Shamir `OPEN` subset of size `k_open` out of `0..k_total`.
pub fn derive_fiat_shamir_open_set(
    manifest: &ArchAPairingManifest,
    adaptor_pub_y: &pallas::Point,
    k_total: usize,
    k_open: usize,
    commitments: &[VweRoundCommitment],
) -> Result<BTreeSet<usize>, String> {
    if k_total < 2 || k_open == 0 || k_open >= k_total {
        return Err(format!(
            "invalid cut-and-choose counts: k_total={k_total}, k_open={k_open}"
        ));
    }
    if commitments.len() != k_total {
        return Err(format!(
            "commitments len {} != k_total {k_total}",
            commitments.len()
        ));
    }

    let manifest_bytes =
        serde_json::to_vec(manifest).map_err(|e| format!("manifest serialize error: {e}"))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(FS_DOMAIN);
    hasher.update(&(manifest_bytes.len() as u64).to_le_bytes());
    hasher.update(&manifest_bytes);
    hasher.update(adaptor_pub_y.to_bytes().as_ref());
    hasher.update(&(k_total as u32).to_le_bytes());
    hasher.update(&(k_open as u32).to_le_bytes());
    for c in commitments {
        hasher.update(c.r_point_hex.as_bytes());
        hasher.update(c.d_point_hex.as_bytes());
        hasher.update(c.ct_blake3_hex.as_bytes());
    }
    let challenge_seed: [u8; 32] = *hasher.finalize().as_bytes();

    // Unbiased deterministic Fisher-Yates shuffle over 0..k_total
    let mut perm: Vec<usize> = (0..k_total).collect();
    let mut rng = StdRng::from_seed(challenge_seed);
    for i in (1..k_total).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    Ok(perm.into_iter().take(k_open).collect())
}

fn build_pp_from_manifest(manifest: &ArchAPairingManifest) -> Result<SparsePublicParams, String> {
    let params = manifest.praxis_params.clone();
    let (rel, _) = build_arch_a_pairing_relation(manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup error: {e}"))
}

/// Seller Alice builds a non-interactive **Cut-and-Choose VWE Adaptor Bundle** proving ahead of
/// time that a valid Architecture A pairing witness will unlock the exact adaptor secret `s`
/// satisfying **`s · SpendAuthG == Y`**.
///
/// Notice Alice **never** sees the buyer's pairing witness!
pub fn create_vwe_adaptor_bundle<R: RngCore + CryptoRng>(
    manifest: &ArchAPairingManifest,
    adaptor_secret: pallas::Scalar,
    k_total: usize,
    k_open: usize,
    rng: &mut R,
) -> Result<VweAdaptorBundle, String> {
    if k_total < 2 || k_open == 0 || k_open >= k_total {
        return Err(format!(
            "invalid cut-and-choose counts: k_total={k_total}, k_open={k_open}"
        ));
    }
    let g = spend_auth_g();
    let adaptor_pub_y = g * adaptor_secret;
    if bool::from(adaptor_pub_y.is_identity()) {
        return Err("adaptor secret must be non-zero".into());
    }

    let pp = build_pp_from_manifest(manifest)?;

    // Sample all per-round randomness up front before Pass 1 commitment hashing.
    let mut round_inputs: Vec<(pallas::Scalar, pallas::Scalar, [u8; 32])> =
        Vec::with_capacity(k_total);
    for _ in 0..k_total {
        let mut r_bytes = [0u8; 32];
        let r_scalar = loop {
            rng.fill_bytes(&mut r_bytes);
            r_bytes[31] &= 0x3f; // fit < 2^254 < q_Pallas
            if let Some(s) = Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(r_bytes)) {
                let d = adaptor_secret - s;
                if !bool::from((g * s).is_identity()) && !bool::from((g * d).is_identity()) {
                    break s;
                }
            }
        };
        let d_scalar = adaptor_secret - r_scalar;
        let mut round_seed = [0u8; 32];
        rng.fill_bytes(&mut round_seed);
        round_inputs.push((r_scalar, d_scalar, round_seed));
    }

    // Pass 1 (sequential over rounds; internal Rayon inside BN254 encrypt):
    // stream each round directly into blake3::Hasher with 0-byte ciphertext RAM.
    let mut commitments = Vec::with_capacity(k_total);
    for &(r_s, d_s, round_seed) in &round_inputs {
        let r_pt = g * r_s;
        let d_pt = g * d_s;
        let msg: Msg = r_s.to_repr();
        let ct_hash = deterministic_encrypt_round_hash(&pp, &msg, round_seed)?;
        commitments.push(VweRoundCommitment {
            r_point_hex: pallas_point_to_hex(&r_pt),
            d_point_hex: pallas_point_to_hex(&d_pt),
            ct_blake3_hex: encode_hex(&ct_hash),
        });
    }

    // Non-interactive Fiat-Shamir challenge selecting OPEN subset
    let open_set =
        derive_fiat_shamir_open_set(manifest, &adaptor_pub_y, k_total, k_open, &commitments)?;

    let mut opened = Vec::with_capacity(k_open);
    let mut closed_meta = Vec::with_capacity(k_total - k_open);
    let mut closed_ciphertexts = Vec::with_capacity(k_total - k_open);

    // Pass 2 (sequential over rounds; internal Rayon inside BN254 encrypt):
    // materialize full ZCPX ciphertexts ONLY for closed rounds.
    for (idx, &(r_s, d_s, round_seed)) in round_inputs.iter().enumerate() {
        if open_set.contains(&idx) {
            opened.push(VweOpenedRound {
                index: idx,
                r_scalar_hex: pallas_scalar_to_hex(&r_s),
                round_seed_hex: encode_hex(&round_seed),
            });
        } else {
            let msg: Msg = r_s.to_repr();
            let ct = deterministic_encrypt_round(&pp, &msg, round_seed)?;
            closed_meta.push(VweClosedRoundMeta {
                index: idx,
                d_scalar_hex: pallas_scalar_to_hex(&d_s),
                ct_len: ct.len() as u64,
            });
            closed_ciphertexts.push(ct);
        }
    }

    Ok(VweAdaptorBundle {
        header: VweBundleHeader {
            kind: "ironwood_vwe_adaptor_swap_v1".into(),
            manifest: manifest.clone(),
            adaptor_pub_y_hex: pallas_point_to_hex(&adaptor_pub_y),
            k_total,
            k_open,
            commitments,
            opened,
            closed: closed_meta,
        },
        closed_ciphertexts,
    })
}

/// Serialize a [`VweAdaptorBundle`] into the compact binary `ZVWE` v1 wire format.
pub fn write_vwe_bundle<W: Write>(w: &mut W, bundle: &VweAdaptorBundle) -> Result<(), String> {
    if bundle.header.closed.len() != bundle.closed_ciphertexts.len() {
        return Err("closed metadata count != closed ciphertext count".into());
    }
    let header_bytes =
        serde_json::to_vec(&bundle.header).map_err(|e| format!("header serialize failed: {e}"))?;
    let io_err = |e: std::io::Error| format!("ZVWE write failed: {e}");
    w.write_all(ZVWE_MAGIC).map_err(io_err)?;
    w.write_all(&ZVWE_VERSION.to_le_bytes()).map_err(io_err)?;
    w.write_all(&(header_bytes.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&header_bytes).map_err(io_err)?;
    for ct in &bundle.closed_ciphertexts {
        w.write_all(&(ct.len() as u64).to_le_bytes())
            .map_err(io_err)?;
        w.write_all(ct).map_err(io_err)?;
    }
    Ok(())
}

/// Deserialize a [`VweAdaptorBundle`] from the binary `ZVWE` v1 wire format.
pub fn read_vwe_bundle<R: Read>(r: &mut R) -> Result<VweAdaptorBundle, String> {
    let io_err = |e: std::io::Error| format!("ZVWE read failed: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if &magic != ZVWE_MAGIC {
        return Err(format!("invalid ZVWE magic: {magic:?}"));
    }
    let mut v_bytes = [0u8; 4];
    r.read_exact(&mut v_bytes).map_err(io_err)?;
    let ver = u32::from_le_bytes(v_bytes);
    if ver != ZVWE_VERSION {
        return Err(format!("unsupported ZVWE version {ver}"));
    }
    let mut hlen_bytes = [0u8; 4];
    r.read_exact(&mut hlen_bytes).map_err(io_err)?;
    let hlen = u32::from_le_bytes(hlen_bytes) as usize;
    let mut header_bytes = vec![0u8; hlen];
    r.read_exact(&mut header_bytes).map_err(io_err)?;

    let header: VweBundleHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("ZVWE header deserialize failed: {e}"))?;
    let mut closed_ciphertexts = Vec::with_capacity(header.closed.len());
    for meta in &header.closed {
        let mut clen_bytes = [0u8; 8];
        r.read_exact(&mut clen_bytes).map_err(io_err)?;
        let clen = u64::from_le_bytes(clen_bytes);
        if clen != meta.ct_len {
            return Err(format!(
                "closed round {} ciphertext length mismatch: header {} vs stream {}",
                meta.index, meta.ct_len, clen
            ));
        }
        let mut ct = vec![0u8; clen as usize];
        r.read_exact(&mut ct).map_err(io_err)?;
        closed_ciphertexts.push(ct);
    }
    Ok(VweAdaptorBundle {
        header,
        closed_ciphertexts,
    })
}

/// **Buyer Pre-Payment Verification**: verifies a [`VweAdaptorBundle`] **BEFORE** paying a single
/// zatoshi on Zcash!
///
/// Enforces:
/// 1. `adaptor_pub_y` is non-identity (and matches `expected_y_opt` if provided),
/// 2. Every commitment `(R_i, D_i)` is non-identity and satisfies **`R_i + D_i == Y`**,
/// 3. Opened & closed index sets match the exact Fiat-Shamir challenge (`OPEN` / `CLOSED`),
/// 4. Every opened round replays deterministic BN254 Praxis encryption (`r_i · G == R_i` and
///    `BLAKE3(PraxisEnc(pp, r_i, seed_i)) == ct_hash_i`) sequentially per round by streaming
///    directly into `blake3::Hasher` (with internal `rayon` parallelism inside BN254 encryption),
/// 5. Every closed round satisfies `d_j · G == D_j` and `BLAKE3(CT_j) == ct_hash_j`.
pub fn verify_vwe_bundle_before_paying(
    bundle: &VweAdaptorBundle,
    expected_y_opt: Option<&pallas::Point>,
) -> Result<VweVerificationReport, String> {
    let h = &bundle.header;
    if h.kind != "ironwood_vwe_adaptor_swap_v1" {
        return Err(format!("unexpected ZVWE kind: {}", h.kind));
    }
    if h.k_total < 2 || h.k_open == 0 || h.k_open >= h.k_total {
        return Err(format!(
            "invalid cut-and-choose counts: k_total={}, k_open={}",
            h.k_total, h.k_open
        ));
    }
    if h.commitments.len() != h.k_total
        || h.opened.len() != h.k_open
        || h.closed.len() != h.k_total - h.k_open
        || bundle.closed_ciphertexts.len() != h.closed.len()
    {
        return Err("mismatched round counts in ZVWE bundle".into());
    }

    let g = spend_auth_g();
    let y = pallas_point_from_hex(&h.adaptor_pub_y_hex)?;
    if bool::from(y.is_identity()) {
        return Err("target adaptor key Y cannot be identity".into());
    }
    if let Some(exp_y) = expected_y_opt
        && &y != exp_y
    {
        return Err("bundle adaptor key Y does not match expected counterparty key".into());
    }

    // 1. Check R_i + D_i == Y for EVERY commitment i ∈ 0..k_total
    let mut parsed_r = Vec::with_capacity(h.k_total);
    let mut parsed_d = Vec::with_capacity(h.k_total);
    let mut parsed_hashes = Vec::with_capacity(h.k_total);
    for (i, c) in h.commitments.iter().enumerate() {
        let r_pt = pallas_point_from_hex(&c.r_point_hex)?;
        let d_pt = pallas_point_from_hex(&c.d_point_hex)?;
        if bool::from(r_pt.is_identity()) || bool::from(d_pt.is_identity()) {
            return Err(format!("commitment round {i} contains identity point"));
        }
        if r_pt + d_pt != y {
            return Err(format!(
                "commitment round {i} violates additive blinding R_i + D_i == Y"
            ));
        }
        parsed_r.push(r_pt);
        parsed_d.push(d_pt);
        parsed_hashes.push(decode_hex_32(&c.ct_blake3_hex)?);
    }

    // 2. Recompute Fiat-Shamir OPEN set and verify exact partition into OPEN ∪ CLOSED
    let expected_open =
        derive_fiat_shamir_open_set(&h.manifest, &y, h.k_total, h.k_open, &h.commitments)?;
    let mut seen_open = BTreeSet::new();
    for o in &h.opened {
        if !expected_open.contains(&o.index) || !seen_open.insert(o.index) {
            return Err(format!(
                "opened round {} violates Fiat-Shamir challenge set",
                o.index
            ));
        }
    }
    if seen_open.len() != h.k_open {
        return Err("incomplete opened round set".into());
    }

    let mut seen_closed = BTreeSet::new();
    for c in &h.closed {
        if c.index >= h.k_total || expected_open.contains(&c.index) || !seen_closed.insert(c.index)
        {
            return Err(format!(
                "closed round {} violates Fiat-Shamir challenge set",
                c.index
            ));
        }
    }
    if seen_closed.len() != h.k_total - h.k_open {
        return Err("incomplete closed round set".into());
    }

    // 3. Fast-fail algebraic & hash checks BEFORE expensive BN254 encryption replay!
    //    (Rejects any cheap seller forgery in < 1ms and prevents buyer DoS.)
    for o in &h.opened {
        let r_s = pallas_scalar_from_hex(&o.r_scalar_hex)?;
        if g * r_s != parsed_r[o.index] {
            return Err(format!(
                "opened round {} failed blinding check r_i * G == R_i",
                o.index
            ));
        }
        let _ = decode_hex_32(&o.round_seed_hex)?;
    }

    let mut total_closed_bytes = 0usize;
    for (meta, ct) in h.closed.iter().zip(bundle.closed_ciphertexts.iter()) {
        let d_s = pallas_scalar_from_hex(&meta.d_scalar_hex)?;
        if g * d_s != parsed_d[meta.index] {
            return Err(format!(
                "closed round {} failed offset check d_j * G == D_j",
                meta.index
            ));
        }
        let hash = *blake3::hash(ct).as_bytes();
        if hash != parsed_hashes[meta.index] {
            return Err(format!(
                "closed round {} ciphertext hash mismatch",
                meta.index
            ));
        }
        total_closed_bytes += ct.len();
    }

    // 4. Build public Praxis parameters from manifest (encryptor-only, zero witness!)
    let pp = build_pp_from_manifest(&h.manifest)?;

    // 5. Sequential deterministic BN254 PraxisEnc replay of EVERY opened round, streaming
    //    directly into blake3::Hasher (0-byte replay buffer RAM; internal Rayon inside encrypt).
    for o in &h.opened {
        let r_s = pallas_scalar_from_hex(&o.r_scalar_hex)?;
        let round_seed = decode_hex_32(&o.round_seed_hex)?;
        let msg: Msg = r_s.to_repr();
        let hash = deterministic_encrypt_round_hash(&pp, &msg, round_seed)?;
        if hash != parsed_hashes[o.index] {
            return Err(format!(
                "opened round {} failed deterministic PraxisEnc replay hash check",
                o.index
            ));
        }
    }

    let comb = binomial_f64(h.k_total, h.k_open);
    let cheating_prob_upper_bound = 1.0 / comb;
    let soundness_bits = comb.log2();

    Ok(VweVerificationReport {
        k_total: h.k_total,
        k_open: h.k_open,
        k_closed: h.k_total - h.k_open,
        adaptor_pub_y_hex: h.adaptor_pub_y_hex.clone(),
        soundness_bits,
        cheating_prob_upper_bound,
        total_closed_bytes,
    })
}

/// **Buyer Post-Payment Trustless Claim**: given a valid Architecture A pairing witness
/// satisfying `bundle.header.manifest`, decrypts the first honest closed `CT_j → r_j`,
/// recovers **`s = r_j + d_j`**, and mathematically verifies **`s · SpendAuthG == Y`**!
///
/// Automatically skips any individually corrupted closed ciphertext and falls through to the
/// next closed round until an honest one decrypts cleanly.
pub fn decrypt_vwe_adaptor_secret(
    bundle: &VweAdaptorBundle,
    witness: &ArchAPairingWitness,
) -> Result<(pallas::Scalar, usize), String> {
    let h = &bundle.header;
    let g = spend_auth_g();
    let y = pallas_point_from_hex(&h.adaptor_pub_y_hex)?;

    let (rel, praxis_wit) = build_arch_a_pairing_relation(&h.manifest, Some(witness))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("pairing witness rejected by Architecture A Praxis relation".into());
    }

    let params = h.manifest.praxis_params.clone();
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    for (meta, ct) in h.closed.iter().zip(bundle.closed_ciphertexts.iter()) {
        let mut cur = Cursor::new(ct);
        let Ok(Some(msg)) =
            decrypt_streaming_bn254(&mut cur, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        else {
            continue;
        };
        let Some(r_s) = Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(msg)) else {
            continue;
        };
        let d_s = pallas_scalar_from_hex(&meta.d_scalar_hex)?;
        let s = r_s + d_s;
        if g * s == y {
            return Ok((s, meta.index));
        }
    }

    Err("no closed VWE ciphertext decrypted to a valid adaptor secret s with s * G == Y".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ironwood_crypto::FullIronwoodActionWitness;

    #[test]
    fn cut_and_choose_vwe_verifies_before_paying_decrypts_adaptor_key_and_catches_all_cheats() {
        let mut rng = StdRng::seed_from_u64(0x70E0_2026);
        let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = iw.derive_public(true, true).unwrap();

        let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
            &action_pub,
            "Trustless Cut-and-Choose VWE Adaptor Swap (Y = s * SpendAuthG)",
        );

        let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_CAFE_BABEu64);
        let expected_y = spend_auth_g() * adaptor_secret;

        // 1. Seller builds a 6-round (3 opened, 3 closed) Cut-and-Choose VWE bundle on BN254
        let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, 6, 3, &mut rng)
            .expect("create VWE adaptor bundle");

        // Roundtrip through compact binary ZVWE wire format
        let mut wire = Vec::new();
        write_vwe_bundle(&mut wire, &bundle).expect("write ZVWE wire");
        let parsed = read_vwe_bundle(&mut Cursor::new(&wire)).expect("read ZVWE wire");

        // 2. Buyer verifies bundle BEFORE paying a single zatoshi!
        let report = verify_vwe_bundle_before_paying(&parsed, Some(&expected_y))
            .expect("honest VWE bundle must pass pre-payment verification");
        assert_eq!(report.k_total, 6);
        assert_eq!(report.k_open, 3);
        assert_eq!(report.k_closed, 3);
        assert!(report.cheating_prob_upper_bound <= 1.0 / 20.0 + 1e-12);

        // 3. Buyer pays & decrypts exact adaptor secret s with s * SpendAuthG == Y!
        let (recovered_s, used_round) = decrypt_vwe_adaptor_secret(&parsed, &pairing_wit)
            .expect("honest pairing witness must recover exact adaptor secret");
        assert_eq!(recovered_s, adaptor_secret);
        assert_eq!(spend_auth_g() * recovered_s, expected_y);
        assert_eq!(used_round, parsed.header.closed[0].index);

        // 4. Resilience test: even if closed[0] ciphertext is corrupted, buyer automatically
        //    falls through to closed[1] and STILL recovers the exact adaptor secret s!
        let mut resilient = parsed.clone();
        resilient.closed_ciphertexts[0][0] ^= 0xff;
        let (recovered_fallback, fallback_round) =
            decrypt_vwe_adaptor_secret(&resilient, &pairing_wit)
                .expect("buyer must fall back to closed[1] when closed[0] is junk");
        assert_eq!(recovered_fallback, adaptor_secret);
        assert_eq!(fallback_round, parsed.header.closed[1].index);

        // 5. Adversarial seller cheat #1: wrong target adaptor key Y -> CAUGHT before paying!
        let wrong_y = spend_auth_g() * pallas::Scalar::from(999u64);
        assert!(verify_vwe_bundle_before_paying(&parsed, Some(&wrong_y)).is_err());

        // 6. Adversarial seller cheat #2: corrupted closed ciphertext byte -> CAUGHT before paying!
        let mut bad_closed_ct = parsed.clone();
        bad_closed_ct.closed_ciphertexts[0][10] ^= 1;
        assert!(verify_vwe_bundle_before_paying(&bad_closed_ct, Some(&expected_y)).is_err());

        // 7. Adversarial seller cheat #3: bad round_seed in opened round -> CAUGHT by PraxisEnc replay!
        let mut bad_open_seed = parsed.clone();
        let mut seed_bytes = decode_hex_32(&bad_open_seed.header.opened[0].round_seed_hex).unwrap();
        seed_bytes[0] ^= 1;
        bad_open_seed.header.opened[0].round_seed_hex = encode_hex(&seed_bytes);
        assert!(verify_vwe_bundle_before_paying(&bad_open_seed, Some(&expected_y)).is_err());

        // 8. Adversarial seller cheat #4: bad r_i in opened round -> CAUGHT by r_i * G == R_i!
        let mut bad_open_r = parsed.clone();
        let bad_r = pallas_scalar_from_hex(&bad_open_r.header.opened[0].r_scalar_hex).unwrap()
            + pallas::Scalar::from(1u64);
        bad_open_r.header.opened[0].r_scalar_hex = pallas_scalar_to_hex(&bad_r);
        assert!(verify_vwe_bundle_before_paying(&bad_open_r, Some(&expected_y)).is_err());

        // 9. Adversarial seller cheat #5: bad d_j in closed round -> CAUGHT by d_j * G == D_j!
        let mut bad_closed_d = parsed.clone();
        let bad_d = pallas_scalar_from_hex(&bad_closed_d.header.closed[0].d_scalar_hex).unwrap()
            + pallas::Scalar::from(1u64);
        bad_closed_d.header.closed[0].d_scalar_hex = pallas_scalar_to_hex(&bad_d);
        assert!(verify_vwe_bundle_before_paying(&bad_closed_d, Some(&expected_y)).is_err());

        // 10. Adversarial seller cheat #6: R_i + D_i != Y -> CAUGHT by additive blinding check!
        let mut bad_comm = parsed.clone();
        let fake_r = pallas_point_from_hex(&bad_comm.header.commitments[0].r_point_hex).unwrap()
            + spend_auth_g();
        bad_comm.header.commitments[0].r_point_hex = pallas_point_to_hex(&fake_r);
        assert!(verify_vwe_bundle_before_paying(&bad_comm, Some(&expected_y)).is_err());

        // 11. Adversarial buyer test: tampered pairing witness cannot decrypt!
        let mut bad_wit = pairing_wit;
        bad_wit.ax += ark_bn254::Fr::from(1u64);
        assert!(decrypt_vwe_adaptor_secret(&parsed, &bad_wit).is_err());
    }

    #[test]
    fn deterministic_encrypt_round_hash_matches_buffered_blake3_hash() {
        let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = iw.derive_public(true, true).unwrap();
        let (manifest, _) = sample_vwe_arch_a_statement(&action_pub, "streaming hash parity");
        let pp = build_pp_from_manifest(&manifest).expect("build pp from manifest");

        let msg: Msg = pallas::Scalar::from(0x1234_5678_9ABC_DEF0u64).to_repr();
        let round_seed = [0xA5u8; 32];

        let streamed_hash = deterministic_encrypt_round_hash(&pp, &msg, round_seed)
            .expect("streaming hash encrypt");
        let buffered_ct =
            deterministic_encrypt_round(&pp, &msg, round_seed).expect("buffered encrypt");
        assert_eq!(buffered_ct.len(), wire_byte_len(&pp.params));
        assert_eq!(streamed_hash, *blake3::hash(&buffered_ct).as_bytes());
    }
}
