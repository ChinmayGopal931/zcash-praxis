//! Hybrid authenticated encryption envelope (`ZPXE`) combining Praxis 256-bit witness
//! encryption (`ZCPX`) with BLAKE3-based Encrypt-then-MAC AEAD for arbitrary-length files.
//!
//! Wire layout (`ZPXE` v1):
//! ```text
//!   [4B magic "ZPXE"]
//!   [4B version = 1 (u32 LE)]
//!   [4B manifest_len (u32 LE)]
//!   [manifest_len B UTF-8 JSON manifest]
//!   [24B nonce]
//!   [32B authentication tag]
//!   [8B payload_ct_len (u64 LE)]
//!   [payload_ct_len B AEAD ciphertext]
//!   [remaining bytes: streaming ZCPX Praxis BN254 ciphertext for the 256-bit DEK]
//! ```

use std::io::{Read, Write};

use praxis_core::Msg;
use rand::RngCore;
use serde::{Serialize, de::DeserializeOwned};

pub const ENVELOPE_MAGIC: &[u8; 4] = b"ZPXE";
pub const ENVELOPE_VERSION: u32 = 1;
pub const NONCE_LEN: usize = 24;
pub const TAG_LEN: usize = 32;

const ENC_KEY_CTX: &str = "zcash-praxis/envelope/aead-enc/v1";
const MAC_KEY_CTX: &str = "zcash-praxis/envelope/aead-mac/v1";

/// Derive domain-separated encryption and authentication subkeys from the 256-bit Praxis DEK.
fn derive_subkeys(dek: &Msg) -> ([u8; 32], [u8; 32]) {
    let enc_key = blake3::derive_key(ENC_KEY_CTX, dek);
    let mac_key = blake3::derive_key(MAC_KEY_CTX, dek);
    (enc_key, mac_key)
}

/// Apply BLAKE3 keyed XOF stream cipher (CTR-like keystream seeded with `enc_key || nonce`).
fn apply_keystream(enc_key: &[u8; 32], nonce: &[u8; NONCE_LEN], data: &[u8]) -> Vec<u8> {
    let mut hasher = blake3::Hasher::new_keyed(enc_key);
    hasher.update(b"keystream");
    hasher.update(nonce);
    let mut xof = hasher.finalize_xof();
    let mut out = vec![0u8; data.len()];
    xof.fill(&mut out);
    for (o, &d) in out.iter_mut().zip(data.iter()) {
        *o ^= d;
    }
    out
}

/// Compute Encrypt-then-MAC authentication tag over `aad || nonce || ct_len || ct`.
fn compute_mac(
    mac_key: &[u8; 32],
    aad: &[u8],
    nonce: &[u8; NONCE_LEN],
    ct: &[u8],
) -> [u8; TAG_LEN] {
    let mut hasher = blake3::Hasher::new_keyed(mac_key);
    hasher.update(&(aad.len() as u64).to_le_bytes());
    hasher.update(aad);
    hasher.update(nonce);
    hasher.update(&(ct.len() as u64).to_le_bytes());
    hasher.update(ct);
    *hasher.finalize().as_bytes()
}

/// Constant-time 32-byte equality check.
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Encrypt arbitrary `plaintext` under a 256-bit `dek` with associated data `aad`.
pub fn aead_encrypt<R: RngCore>(
    dek: &Msg,
    aad: &[u8],
    plaintext: &[u8],
    rng: &mut R,
) -> ([u8; NONCE_LEN], [u8; TAG_LEN], Vec<u8>) {
    let mut nonce = [0u8; NONCE_LEN];
    rng.fill_bytes(&mut nonce);
    let (enc_key, mac_key) = derive_subkeys(dek);
    let ct = apply_keystream(&enc_key, &nonce, plaintext);
    let tag = compute_mac(&mac_key, aad, &nonce, &ct);
    (nonce, tag, ct)
}

/// Verify authentication tag and decrypt `ciphertext` under `dek` and `aad`.
pub fn aead_decrypt(
    dek: &Msg,
    aad: &[u8],
    nonce: &[u8; NONCE_LEN],
    tag: &[u8; TAG_LEN],
    ciphertext: &[u8],
) -> Result<Vec<u8>, String> {
    let (enc_key, mac_key) = derive_subkeys(dek);
    let expected = compute_mac(&mac_key, aad, nonce, ciphertext);
    if !ct_eq_32(&expected, tag) {
        return Err("AEAD authentication tag mismatch (wrong key or tampered envelope)".into());
    }
    Ok(apply_keystream(&enc_key, nonce, ciphertext))
}

/// Parsed prefix of a `ZPXE` envelope, leaving the reader positioned right at the start of
/// the streaming `ZCPX` Praxis ciphertext.
#[derive(Clone, Debug)]
pub struct EnvelopePrefix<M> {
    pub manifest: M,
    pub manifest_bytes: Vec<u8>,
    pub nonce: [u8; NONCE_LEN],
    pub tag: [u8; TAG_LEN],
    pub payload_ct: Vec<u8>,
}

/// Write a `ZPXE` envelope header + manifest + AEAD payload; the caller immediately streams
/// the `ZCPX` Praxis ciphertext for `dek` into `w` afterwards.
pub fn write_envelope_prefix<W: Write, M: Serialize, R: RngCore>(
    w: &mut W,
    manifest: &M,
    dek: &Msg,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<(), String> {
    let manifest_bytes =
        serde_json::to_vec(manifest).map_err(|e| format!("manifest serialize failed: {e}"))?;
    let (nonce, tag, ct) = aead_encrypt(dek, &manifest_bytes, plaintext, rng);

    let io_err = |e: std::io::Error| format!("envelope write failed: {e}");
    w.write_all(ENVELOPE_MAGIC).map_err(io_err)?;
    w.write_all(&ENVELOPE_VERSION.to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&(manifest_bytes.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&manifest_bytes).map_err(io_err)?;
    w.write_all(&nonce).map_err(io_err)?;
    w.write_all(&tag).map_err(io_err)?;
    w.write_all(&(ct.len() as u64).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&ct).map_err(io_err)?;
    Ok(())
}

/// Read the `ZPXE` prefix (manifest + AEAD ciphertext), leaving `r` positioned at byte 0 of
/// the trailing `ZCPX` Praxis witness-encrypted DEK stream.
pub fn read_envelope_prefix<R: Read, M: DeserializeOwned>(
    r: &mut R,
) -> Result<EnvelopePrefix<M>, String> {
    let io_err = |e: std::io::Error| format!("envelope read failed: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if &magic != ENVELOPE_MAGIC {
        return Err(format!("invalid ZPXE magic: {magic:?}"));
    }

    let mut v_bytes = [0u8; 4];
    r.read_exact(&mut v_bytes).map_err(io_err)?;
    let version = u32::from_le_bytes(v_bytes);
    if version != ENVELOPE_VERSION {
        return Err(format!("unsupported ZPXE version {version}"));
    }

    let mut mlen_bytes = [0u8; 4];
    r.read_exact(&mut mlen_bytes).map_err(io_err)?;
    let mlen = u32::from_le_bytes(mlen_bytes) as usize;
    let mut manifest_bytes = vec![0u8; mlen];
    r.read_exact(&mut manifest_bytes).map_err(io_err)?;

    let manifest: M = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("manifest deserialize failed: {e}"))?;

    let mut nonce = [0u8; NONCE_LEN];
    r.read_exact(&mut nonce).map_err(io_err)?;
    let mut tag = [0u8; TAG_LEN];
    r.read_exact(&mut tag).map_err(io_err)?;

    let mut ct_len_bytes = [0u8; 8];
    r.read_exact(&mut ct_len_bytes).map_err(io_err)?;
    let ct_len = u64::from_le_bytes(ct_len_bytes) as usize;
    let mut payload_ct = vec![0u8; ct_len];
    r.read_exact(&mut payload_ct).map_err(io_err)?;

    Ok(EnvelopePrefix {
        manifest,
        manifest_bytes,
        nonce,
        tag,
        payload_ct,
    })
}

/// Decrypt the AEAD payload inside `prefix` using the DEK recovered by Praxis decryption.
pub fn open_envelope_payload<M>(prefix: &EnvelopePrefix<M>, dek: &Msg) -> Result<Vec<u8>, String> {
    aead_decrypt(
        dek,
        &prefix.manifest_bytes,
        &prefix.nonce,
        &prefix.tag,
        &prefix.payload_ct,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn aead_envelope_roundtrips_and_detects_tampering() {
        let mut rng = StdRng::seed_from_u64(0xAEAD_0001);
        let dek: Msg = *b"0123456789abcdef0123456789abcdef";
        let plaintext = b"confidential Zcash Ironwood atomic swap secret payload";
        let manifest = serde_json::json!({ "kind": "test", "price": 50_000_000u64 });

        let mut wire = Vec::new();
        write_envelope_prefix(&mut wire, &manifest, &dek, plaintext, &mut rng).unwrap();
        wire.extend_from_slice(b"ZCPX_PLACEHOLDER");

        let mut cursor = std::io::Cursor::new(&wire);
        let prefix: EnvelopePrefix<serde_json::Value> = read_envelope_prefix(&mut cursor).unwrap();
        let recovered = open_envelope_payload(&prefix, &dek).unwrap();
        assert_eq!(recovered, plaintext);

        // Trailing bytes are positioned right at the start of ZCPX
        let mut tail = Vec::new();
        cursor.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, b"ZCPX_PLACEHOLDER");

        // Wrong DEK rejected
        let mut bad_dek = dek;
        bad_dek[0] ^= 1;
        assert!(open_envelope_payload(&prefix, &bad_dek).is_err());

        // Tampered payload rejected
        let mut bad_prefix = prefix;
        bad_prefix.payload_ct[0] ^= 1;
        assert!(open_envelope_payload(&bad_prefix, &dek).is_err());
    }
}
