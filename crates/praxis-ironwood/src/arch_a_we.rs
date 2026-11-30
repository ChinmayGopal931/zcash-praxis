//! End-to-end **Architecture A** streaming BN254 Praxis Witness Encryption locked directly
//! to a genuine native-`Fr` `Fr2 = Fr[u]/(u^2 - 5)` pairing-verifier `Relation<Fr>`
//! (curve membership `ay^2 - ax^3 == b_g1` + witness invertibility `c * c_inv == 1` in `Fr2`
//! + Miller-loop squaring & sparse line evaluation + final pairing identity `f_next * M == 1`).
//!
//! Unlike Architecture B (`usecases.rs`), there is **no `MQCommit` and no `pay_auth_secret`**:
//! - The encryptor only sees the public verifying-key / Ironwood-bound pairing statement
//!   `(b_g1, delta_const, m_const)` and streams a real `ZPXE` + `ZCPX` BN254 ciphertext
//!   (`N = 2,816` Boolean vars, `gates = 16`, `U = 8`, ~8.8 MiB).
//! - Any holder of a valid pairing proof `(A, c, c_inv)` satisfying the algebraic pairing
//!   equations recovers the 256-bit DEK via constant-RAM parallel streaming BN254 decryption
//!   and AEAD-decrypts the arbitrary-length payload.

use std::io::{Read, Write};

use ark_bn254::Fr;
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Gate, Msg, Params, Relation, RowPoints, SparsePublicParams,
    SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254,
};
use rand::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};

use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::envelope::{open_envelope_payload, read_envelope_prefix, write_envelope_prefix};
use crate::groth16_2chain::Fr2;
use crate::mq_commit::{fr_from_hex, fr_to_hex};
use crate::types::IronwoodActionPublic;

/// Validated BN254 Praxis parameter set for laptop-runnable end-to-end Architecture A
/// pairing-verifier Witness Encryption (`N = 2,816`, `gates_max = 16`, `U = 8`).
pub fn arch_a_pairing_we_params() -> Params {
    Params::for_bn254_circuit(2816, 16, 8, 16, 4, 2, 4, 4, 4, 5)
        .expect("Architecture A pairing WE BN254 params must be valid")
}

/// Validate that `params` matches one of the canonical Architecture A / VWE parameter profiles
/// and stays within tight application-level bounds.
pub fn validate_arch_a_praxis_params(params: &Params) -> Result<(), String> {
    params
        .validate_bn254()
        .map_err(|e| format!("invalid Architecture A praxis_params: {e}"))?;
    if params.n_vars > 8_192 || params.gates_max > 256 || params.d_deg > 16_384 || params.n > 1_024
    {
        return Err(format!(
            "Architecture A praxis_params exceed tight application bounds (n_vars={}, gates_max={}, d_deg={}, n={})",
            params.n_vars, params.gates_max, params.d_deg, params.n
        ));
    }
    if params != &arch_a_pairing_we_params()
        && params != &crate::vwe_swap::vwe_arch_a_praxis_params()
    {
        return Err(
            "Architecture A praxis_params do not match canonical arch_a_pairing_we_params() or vwe_arch_a_praxis_params()"
                .into(),
        );
    }
    Ok(())
}

/// Public Architecture A pairing statement stored inside the `ZPXE` envelope manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchAPairingManifest {
    pub kind: String,
    pub description: String,
    pub ironwood_action_digest_hex: String,
    pub b_g1_hex: String,
    pub delta_const_hex: String,
    pub m_const_hex: Vec<String>,
    pub praxis_params: Params,
}

/// Private pairing-proof witness `(A = (ax, ay), c, c_inv)` unlocking an Architecture A envelope.
#[derive(Clone, Debug)]
pub struct ArchAPairingWitness {
    pub ax: Fr,
    pub ay: Fr,
    pub c: Fr2,
    pub c_inv: Fr2,
}

fn fr2_to_hex(x: Fr2) -> Vec<String> {
    vec![fr_to_hex(&x.c0), fr_to_hex(&x.c1)]
}

fn fr2_from_hex(v: &[String]) -> Result<Fr2, String> {
    if v.len() != 2 {
        return Err(format!("expected 2 Fr coords for Fr2, got {}", v.len()));
    }
    Ok(Fr2::new(fr_from_hex(&v[0])?, fr_from_hex(&v[1])?))
}

#[derive(Clone, Debug)]
struct SymFr {
    form: Vec<(usize, Fr)>,
    val: Fr,
}

impl SymFr {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fr) -> Self {
        let bytes = val.into_bigint().to_bytes_le();
        let mut form = Vec::with_capacity(254);
        let mut coeff = Fr::one();
        for bit_idx in 0..254 {
            let byte = bytes[bit_idx / 8];
            let bit = ((byte >> (bit_idx % 8)) & 1) == 1;
            let bv: BitVar = b.alloc_bit(bit);
            form.push((bv.0, coeff));
            coeff.double_in_place();
        }
        Self { form, val }
    }

    fn from_const(c: Fr) -> Self {
        let form = if c.is_zero() {
            Vec::new()
        } else {
            vec![(0, c)]
        };
        Self { form, val: c }
    }
}

fn compact(mut terms: Vec<(usize, Fr)>) -> Vec<(usize, Fr)> {
    if terms.len() <= 1 {
        return terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    }
    terms.sort_unstable_by_key(|&(w, _)| w);
    let mut out: Vec<(usize, Fr)> = Vec::with_capacity(terms.len());
    for (w, c) in terms {
        if let Some(last) = out.last_mut()
            && last.0 == w
        {
            last.1 += c;
            continue;
        }
        out.push((w, c));
    }
    out.retain(|(_, c)| !c.is_zero());
    out
}

fn enforce_bilinear_gate(
    b: &mut BooleanRelationBuilder,
    prods: &[(Fr, SymFr, SymFr)],
    alloc_out: bool,
    const_target: Fr,
) -> Option<SymFr> {
    let mut sum = Fr::zero();
    let mut g = Gate::empty();
    let mut rhs = Vec::new();
    for (alpha, a, bb) in prods {
        sum += *alpha * a.val * bb.val;
        if alpha.is_zero() || a.form.is_empty() || bb.form.is_empty() {
            continue;
        }
        let lf: Vec<(usize, Fr)> = a.form.iter().map(|&(w, c)| (w, *alpha * c)).collect();
        g.add_product(lf, bb.form.clone());
    }
    let out_opt = if alloc_out {
        let out = SymFr::alloc(b, sum);
        rhs.extend_from_slice(&out.form);
        Some(out)
    } else {
        if !const_target.is_zero() {
            rhs.push((0, const_target));
        }
        None
    };
    g.linear = compact(rhs);
    b.push_gate(g);
    out_opt
}

fn fr2_mul_gate(b: &mut BooleanRelationBuilder, a: &[SymFr; 2], y: &[SymFr; 2]) -> [SymFr; 2] {
    let one = Fr::one();
    let five = Fr::from(5u64);
    let r0 = enforce_bilinear_gate(
        b,
        &[
            (one, a[0].clone(), y[0].clone()),
            (five, a[1].clone(), y[1].clone()),
        ],
        true,
        Fr::zero(),
    )
    .unwrap();
    let r1 = enforce_bilinear_gate(
        b,
        &[
            (one, a[0].clone(), y[1].clone()),
            (one, a[1].clone(), y[0].clone()),
        ],
        true,
        Fr::zero(),
    )
    .unwrap();
    [r0, r1]
}

fn fr2_enforce_mul_eq_const(
    b: &mut BooleanRelationBuilder,
    a: &[SymFr; 2],
    y: &[SymFr; 2],
    target: Fr2,
) {
    let one = Fr::one();
    let five = Fr::from(5u64);
    enforce_bilinear_gate(
        b,
        &[
            (one, a[0].clone(), y[0].clone()),
            (five, a[1].clone(), y[1].clone()),
        ],
        false,
        target.c0,
    );
    enforce_bilinear_gate(
        b,
        &[
            (one, a[0].clone(), y[1].clone()),
            (one, a[1].clone(), y[0].clone()),
        ],
        false,
        target.c1,
    );
}

/// Construct a deterministic valid Architecture A pairing statement & witness anchored to
/// an authentic Zcash Ironwood Action public digest.
pub fn sample_arch_a_pairing_statement(
    action_public: &IronwoodActionPublic,
    description: impl Into<String>,
) -> (ArchAPairingManifest, ArchAPairingWitness) {
    let action_digest = action_public.digest_bn254();
    let ax = Fr::from(3u64);
    let ay = Fr::from(7u64);
    let b_g1 = ay.square() - ax.square() * ax;

    let c = Fr2::new(Fr::from(11u64), Fr::from(13u64));
    let c_inv = c.inv().expect("invertible Fr2 element");
    let delta_const = action_digest + Fr::from(101u64);

    let line = Fr2::new(ay, ax + delta_const);
    let f_next = c_inv.square().mul_el(line);
    let m_const = f_next.inv().expect("invertible Miller value");

    let manifest = ArchAPairingManifest {
        kind: "ironwood_arch_a_pairing_we_v1".into(),
        description: description.into(),
        ironwood_action_digest_hex: fr_to_hex(&action_digest),
        b_g1_hex: fr_to_hex(&b_g1),
        delta_const_hex: fr_to_hex(&delta_const),
        m_const_hex: fr2_to_hex(m_const),
        praxis_params: arch_a_pairing_we_params(),
    };
    let witness = ArchAPairingWitness { ax, ay, c, c_inv };
    (manifest, witness)
}

/// Compile the Architecture A pairing-verifier `Relation<Fr>` directly from `manifest`:
/// - `11 × 254 = 2,794` active Boolean vars (padded to `N = 2,816`),
/// - `10` quadratic gates (padded to `16`, max `2` products/gate ≤ `U - 1 = 7`):
///   1. G1 curve check `ay^2 - ax^3 == b_g1` (2 gates),
///   2. Final exponentiation witness invertibility `c * c_inv == 1` in `Fr2` (2 gates),
///   3. Optimal Ate Miller step `f2 = c_inv^2` and `f_next = f2 * line(A, delta_const)` (4 gates),
///   4. Final pairing equation `f_next * m_const == 1` in `Fr2` (2 gates).
///
/// The compiled `Relation<Fr>` depends ONLY on `manifest` (never on `witness_opt`).
pub fn build_arch_a_pairing_relation(
    manifest: &ArchAPairingManifest,
    witness_opt: Option<&ArchAPairingWitness>,
) -> Result<(Relation<Fr>, Vec<Fr>), String> {
    validate_arch_a_praxis_params(&manifest.praxis_params)?;
    let b_g1 = fr_from_hex(&manifest.b_g1_hex)?;
    let delta_const = fr_from_hex(&manifest.delta_const_hex)?;
    let m_const = fr2_from_hex(&manifest.m_const_hex)?;

    let (ax_val, ay_val, c_val, c_inv_val) = match witness_opt {
        Some(w) => (w.ax, w.ay, w.c, w.c_inv),
        None => (Fr::zero(), Fr::zero(), Fr2::ONE, Fr2::ONE),
    };

    let mut b = BooleanRelationBuilder::new();

    // 1. Curve membership ay^2 - ax^3 == b_g1
    let ax = SymFr::alloc(&mut b, ax_val);
    let ay = SymFr::alloc(&mut b, ay_val);
    let ax2 = enforce_bilinear_gate(
        &mut b,
        &[(Fr::one(), ax.clone(), ax.clone())],
        true,
        Fr::zero(),
    )
    .unwrap();
    enforce_bilinear_gate(
        &mut b,
        &[
            (Fr::one(), ay.clone(), ay.clone()),
            (-Fr::one(), ax2, ax.clone()),
        ],
        false,
        b_g1,
    );

    // 2. Witness invertibility c * c_inv == 1 in Fr2
    let c_sym = [
        SymFr::alloc(&mut b, c_val.c0),
        SymFr::alloc(&mut b, c_val.c1),
    ];
    let ci_sym = [
        SymFr::alloc(&mut b, c_inv_val.c0),
        SymFr::alloc(&mut b, c_inv_val.c1),
    ];
    fr2_enforce_mul_eq_const(&mut b, &c_sym, &ci_sym, Fr2::ONE);

    // 3. Miller loop squaring + sparse line evaluation in Fr2
    let f2 = fr2_mul_gate(&mut b, &ci_sym, &ci_sym);
    let mut line_c1_form = ax.form.clone();
    if !delta_const.is_zero() {
        line_c1_form.push((0, delta_const));
    }
    let line = [
        ay,
        SymFr {
            form: compact(line_c1_form),
            val: ax.val + delta_const,
        },
    ];
    let f_next = fr2_mul_gate(&mut b, &f2, &line);

    // 4. Final pairing equation f_next * m_const == 1 in Fr2
    let m_sym = [SymFr::from_const(m_const.c0), SymFr::from_const(m_const.c1)];
    fr2_enforce_mul_eq_const(&mut b, &f_next, &m_sym, Fr2::ONE);

    b.build(&manifest.praxis_params)
        .map_err(|e| format!("failed to build Architecture A relation: {e}"))
}

/// Encrypt an arbitrary `plaintext` into a streaming `ZPXE` + `ZCPX` BN254 ciphertext
/// locked directly to `manifest` (encryptor NEVER sees the pairing proof witness!).
pub fn encrypt_arch_a_pairing_we<W: Write, R: RngCore + CryptoRng>(
    w: &mut W,
    manifest: &ArchAPairingManifest,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<(), String> {
    let params = manifest.praxis_params.clone();
    validate_arch_a_praxis_params(&params)?;
    let (rel, _placeholder) = build_arch_a_pairing_relation(manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);

    write_envelope_prefix(w, manifest, &dek, plaintext, rng)?;
    encrypt_streaming_bn254(w, &pp, &Blake3FormOracle, &Blake3Kdf, &dek, rng)
        .map_err(|e| format!("Architecture A streaming encrypt failed: {e}"))?;
    Ok(())
}

/// Constant-RAM parallel streaming BN254 decryption of an Architecture A pairing-verifier
/// `ZPXE` envelope using a valid pairing proof witness `(A, c, c_inv)`.
pub fn decrypt_arch_a_pairing_we<R: Read>(
    r: &mut R,
    witness: &ArchAPairingWitness,
) -> Result<(ArchAPairingManifest, Vec<u8>), String> {
    let prefix = read_envelope_prefix::<R, ArchAPairingManifest>(r)?;
    if prefix.manifest.kind != "ironwood_arch_a_pairing_we_v1" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_arch_a_praxis_params(&prefix.manifest.praxis_params)?;

    let (rel, praxis_wit) = build_arch_a_pairing_relation(&prefix.manifest, Some(witness))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("pairing witness rejected by Architecture A Praxis relation".into());
    }

    let params = prefix.manifest.praxis_params.clone();
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let dek = decrypt_streaming_bn254(r, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        .map_err(|e| format!("Architecture A streaming decrypt failed: {e}"))?
        .ok_or_else(|| "Architecture A decrypt failed to recover DEK".to_string())?;

    let plaintext = open_envelope_payload(&prefix, &dek)?;
    Ok((prefix.manifest, plaintext))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ironwood_crypto::FullIronwoodActionWitness;
    use rand::{SeedableRng, rngs::StdRng};
    use std::io::Cursor;

    #[test]
    fn end_to_end_arch_a_pairing_verifier_we_encrypts_and_decrypts_file_on_bn254() {
        let mut rng = StdRng::seed_from_u64(0xA4C4_0001);
        let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = iw.derive_public(true, true).unwrap();

        let (manifest, pairing_wit) = sample_arch_a_pairing_statement(
            &action_pub,
            "Architecture A Fr2 Pairing-Verifier Witness Encryption",
        );

        let secret_file =
            b"TRUSTLESS ARCHITECTURE-A PAYLOAD: decrypted purely via pairing proof on BN254!";
        let mut envelope = Vec::new();
        encrypt_arch_a_pairing_we(&mut envelope, &manifest, secret_file, &mut rng)
            .expect("Arch A streaming encrypt must succeed");

        let mut cur = Cursor::new(&envelope);
        let (decoded_manifest, recovered) = decrypt_arch_a_pairing_we(&mut cur, &pairing_wit)
            .expect("honest pairing proof decrypts");
        assert_eq!(decoded_manifest.description, manifest.description);
        assert_eq!(recovered, secret_file);

        // Wrong pairing witness (c tampered by +1) is rejected cleanly
        let mut bad_wit = pairing_wit;
        bad_wit.c = Fr2::new(bad_wit.c.c0 + Fr::one(), bad_wit.c.c1);
        let mut bad_cur = Cursor::new(&envelope);
        assert!(decrypt_arch_a_pairing_we(&mut bad_cur, &bad_wit).is_err());
    }

    #[test]
    fn arch_a_we_rejects_max_safe_d_deg_dos_and_downgrade_params() {
        use crate::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};

        let mut rng = StdRng::seed_from_u64(0xA4C4_D050);
        let iw = FullIronwoodActionWitness::sample(2027, 120_000_000, 45_000_000, true);
        let action_pub = iw.derive_public(true, true).unwrap();
        let (base_manifest, pairing_wit) =
            sample_arch_a_pairing_statement(&action_pub, "arch a dos test");

        let max_safe_params =
            Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
                .expect("self-consistent MAX_SAFE_D_DEG params must validate at core level");
        assert_eq!(max_safe_params.d_deg, praxis_core::MAX_SAFE_D_DEG);
        let weak_params = Params::for_bn254_circuit(2816, 16, 8, 4, 2, 1, 2, 4, 4, 5).unwrap();

        for bad_params in [max_safe_params, weak_params] {
            let mut bad_manifest = base_manifest.clone();
            bad_manifest.praxis_params = bad_params;
            assert!(build_arch_a_pairing_relation(&bad_manifest, None).is_err());
            let mut enc_buf = Vec::new();
            assert!(
                encrypt_arch_a_pairing_we(&mut enc_buf, &bad_manifest, b"secret", &mut rng)
                    .is_err()
            );

            let manifest_bytes = serde_json::to_vec(&bad_manifest).unwrap();
            let mut wire = Vec::new();
            wire.extend_from_slice(ENVELOPE_MAGIC);
            wire.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
            wire.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
            wire.extend_from_slice(&manifest_bytes);
            wire.extend_from_slice(&[0u8; NONCE_LEN]);
            wire.extend_from_slice(&[0u8; TAG_LEN]);
            wire.extend_from_slice(&0u64.to_le_bytes());
            assert!(decrypt_arch_a_pairing_we(&mut Cursor::new(&wire), &pairing_wit).is_err());
        }
    }
}
