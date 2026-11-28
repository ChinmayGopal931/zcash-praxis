use crate::forms::Seed;
use crate::groups::BilinearGroups;

/// 256-bit plaintext / masked ciphertext message (`Msg P` in `Praxis/Keys.lean`).
pub type Msg = [u8; 32];

/// Ciphertext header containing `(seed, masked_message)`, mirroring `Praxis.Header`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub seed: Seed,
    pub cm: Msg,
}

/// Key derivation oracle `H_key`, deriving a 256-bit mask from `[kappa]_T`.
///
/// Note: follows the final Praxis paper (deriving directly from canonical `[kappa]_T`),
/// rather than the earlier `Sym2(label(kappa), label(-kappa))` workaround documented in
/// `psivesely/praxis-lean/README.md` ("Gaps: Key derivation").
pub trait Kdf {
    fn derive_mask<B: BilinearGroups>(&self, key_elem: &B::GT) -> Msg;

    fn mask_msg<B: BilinearGroups>(&self, key_elem: &B::GT, msg: &Msg) -> Msg {
        let pad = self.derive_mask::<B>(key_elem);
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = msg[i] ^ pad[i];
        }
        out
    }
}

/// Concrete domain-separated BLAKE3 KDF over canonical `[kappa]_T` serialization.
#[derive(Clone, Debug, Default)]
pub struct Blake3Kdf;

impl Kdf for Blake3Kdf {
    fn derive_mask<B: BilinearGroups>(&self, key_elem: &B::GT) -> Msg {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"zcash-praxis/H_key/v1");
        hasher.update(&B::serialize_gt(key_elem));
        *hasher.finalize().as_bytes()
    }
}
