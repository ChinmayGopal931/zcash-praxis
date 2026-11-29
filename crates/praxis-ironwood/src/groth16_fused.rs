//! Fused, symbolic-limb high-fan-in BN254 Groth16 optimal Ate pairing verifier compiler
//! targeting Praxis's `U = 2,048` (`products_max = 2,047`) quadratic gate model.
//!
//! Uses **3 × 90-bit limbs (`90 + 90 + 74 = 254` bits)** with exact 270-bit CRT checking
//! (`mod 2^270` + `mod q_BN254`, CRT modulus `2^270 * q ≈ 2^523.6 >> |E|`), giving:
//! 1. **4 gates per fused `Fq` reduction** (down from 6 gates with 4×64-bit limbs),
//! 2. **Zero-cost linear algebra (`SymFq`)**: additions, subtractions, negations, and
//!    constant scalings use **0 Boolean variables and 0 gates**,
//! 3. **Fused `034 × 034` sparse line pairing** (10 output `Fq` coords instead of 12+12),
//! 4. **Zero-residual checks**: curve equations, `G2` doubling/addition checks, `c * c_inv == 1`,
//!    and `f_mw * c^(p^2) - c^p * c^(p^3) == 0` allocate **0 output bits**.

use std::sync::OnceLock;

use ark_bn254::{Fq, Fq2, Fq6, Fq12, Fr, G2Affine};
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Relation, Result};

use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::groth16_bridge::IronwoodGroth16Package;
use crate::groth16_pairing::{
    AffineLine, FullGroth16VerifierMetrics, Groth16PairingWitness, affine_add_g2, affine_double_g2,
    bn254_ate_naf, g2_frobenius_p, g2_neg_frobenius_p2,
};

const LIMB_BITS: usize = 90;
const TOP_LIMB_BITS: usize = 254 - 2 * LIMB_BITS; // 74 bits

// ---------------------------------------------------------------------------
// Exact signed arbitrary-precision integer helper for CRT witness computation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigU(Vec<u64>);

impl BigU {
    fn zero() -> Self {
        Self(Vec::new())
    }
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    fn from_u128(v: u128) -> Self {
        let mut s = Self(vec![v as u64, (v >> 64) as u64]);
        s.trim();
        s
    }
    fn from_limbs(limbs: &[u64]) -> Self {
        let mut s = Self(limbs.to_vec());
        s.trim();
        s
    }
    fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
        if self.0.len() != other.0.len() {
            return self.0.len().cmp(&other.0.len());
        }
        for i in (0..self.0.len()).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }
    fn add(&self, other: &Self) -> Self {
        let n = self.0.len().max(other.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = *self.0.get(i).unwrap_or(&0) as u128;
            let b = *other.0.get(i).unwrap_or(&0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_mag(other) != std::cmp::Ordering::Less);
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0i128;
        for i in 0..self.0.len() {
            let a = self.0[i] as i128;
            let b = *other.0.get(i).unwrap_or(&0) as i128;
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u64);
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.0.len() + other.0.len()];
        for (i, &ai) in self.0.iter().enumerate() {
            let mut c = 0u128;
            for (j, &bj) in other.0.iter().enumerate() {
                let p = (ai as u128) * (bj as u128) + (out[i + j] as u128) + c;
                out[i + j] = p as u64;
                c = p >> 64;
            }
            out[i + other.0.len()] = c as u64;
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn shl_bits(&self, shift: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut out = vec![0u64; word_shift + self.0.len() + 1];
        let mut carry = 0u64;
        for (i, &w) in self.0.iter().enumerate() {
            if bit_shift == 0 {
                out[i + word_shift] = w;
            } else {
                out[i + word_shift] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
        }
        if carry != 0 {
            out[word_shift + self.0.len()] = carry;
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn bit_len(&self) -> usize {
        match self.0.last() {
            None => 0,
            Some(&top) => (self.0.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }
    fn get_bit(&self, bit: usize) -> bool {
        let w = bit / 64;
        let b = bit % 64;
        self.0.get(w).is_some_and(|&word| ((word >> b) & 1) == 1)
    }
    fn set_bit(&mut self, bit: usize) {
        let w = bit / 64;
        if w >= self.0.len() {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1u64 << (bit % 64);
    }
    fn shl1(&mut self) {
        let mut c = 0u64;
        for w in &mut self.0 {
            let nc = *w >> 63;
            *w = (*w << 1) | c;
            c = nc;
        }
        if c != 0 {
            self.0.push(c);
        }
    }
    fn div_rem(&self, den: &Self) -> (Self, Self) {
        debug_assert!(!den.is_zero());
        if self.cmp_mag(den) == std::cmp::Ordering::Less {
            return (Self::zero(), self.clone());
        }
        let mut q = Self::zero();
        let mut r = Self::zero();
        for bit in (0..self.bit_len()).rev() {
            r.shl1();
            if self.get_bit(bit) {
                if r.0.is_empty() {
                    r.0.push(1);
                } else {
                    r.0[0] |= 1;
                }
            }
            if r.cmp_mag(den) != std::cmp::Ordering::Less {
                r = r.sub(den);
                q.set_bit(bit);
            }
        }
        q.trim();
        r.trim();
        (q, r)
    }
    /// Extract a slice of `width <= 128` bits starting at `offset`.
    fn extract_bits_u128(&self, offset: usize, width: usize) -> u128 {
        debug_assert!(width <= 128);
        let mut out = 0u128;
        for b in 0..width {
            if self.get_bit(offset + b) {
                out |= 1u128 << b;
            }
        }
        out
    }
    fn shr_exact_bits(&self, shift: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        for b in 0..shift {
            debug_assert!(
                !self.get_bit(b),
                "shr_exact_bits({shift}) failed: bit {b} is non-zero"
            );
        }
        let total = self.bit_len();
        if total <= shift {
            return Self::zero();
        }
        let out_bits = total - shift;
        let mut out = Self(vec![0u64; out_bits.div_ceil(64)]);
        for b in 0..out_bits {
            if self.get_bit(shift + b) {
                out.set_bit(b);
            }
        }
        out.trim();
        out
    }
    fn to_u128(&self) -> u128 {
        debug_assert!(self.0.len() <= 2);
        let lo = *self.0.first().unwrap_or(&0) as u128;
        let hi = *self.0.get(1).unwrap_or(&0) as u128;
        lo | (hi << 64)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigI {
    neg: bool,
    mag: BigU,
}

impl BigI {
    fn zero() -> Self {
        Self {
            neg: false,
            mag: BigU::zero(),
        }
    }
    fn from_i128(v: i128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self {
                neg: true,
                mag: BigU::from_u128(v.unsigned_abs()),
            }
        } else {
            Self {
                neg: false,
                mag: BigU::from_u128(v as u128),
            }
        }
    }
    fn from_u128_3_limbs_90(limbs: [u128; 3]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut mag = BigU::from_u128(v);
                mag = mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&Self { neg: false, mag });
            }
        }
        acc
    }
    fn from_signed_3_limbs_90(limbs: [i128; 3]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut term = Self::from_i128(v);
                term.mag = term.mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&term);
            }
        }
        acc
    }
    fn neg(&self) -> Self {
        if self.mag.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag.clone(),
            }
        }
    }
    fn add(&self, other: &Self) -> Self {
        if self.mag.is_zero() {
            return other.clone();
        }
        if other.mag.is_zero() {
            return self.clone();
        }
        if self.neg == other.neg {
            Self {
                neg: self.neg,
                mag: self.mag.add(&other.mag),
            }
        } else {
            match self.mag.cmp_mag(&other.mag) {
                std::cmp::Ordering::Greater => Self {
                    neg: self.neg,
                    mag: self.mag.sub(&other.mag),
                },
                std::cmp::Ordering::Less => Self {
                    neg: other.neg,
                    mag: other.mag.sub(&self.mag),
                },
                std::cmp::Ordering::Equal => Self::zero(),
            }
        }
    }
    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }
    fn mul(&self, other: &Self) -> Self {
        if self.mag.is_zero() || other.mag.is_zero() {
            return Self::zero();
        }
        Self {
            neg: self.neg ^ other.neg,
            mag: self.mag.mul(&other.mag),
        }
    }
    fn div_exact_pos(&self, den: &BigU) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(den);
        debug_assert!(r.is_zero(), "exact division failed with non-zero remainder");
        Self {
            neg: self.neg && !q.is_zero(),
            mag: q,
        }
    }
    fn div_exact_pow2_90(&self) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let mag = self.mag.shr_exact_bits(LIMB_BITS);
        Self {
            neg: self.neg && !mag.is_zero(),
            mag,
        }
    }
}

/// Decompose a canonical BN254 `Fq` element into 3 little-endian 90-bit limbs (`90 + 90 + 74`).
fn fq_to_limbs_90(x: Fq) -> [u128; 3] {
    let raw = BigU::from_limbs(&x.into_bigint().0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn bn254_p_limbs_90() -> [u128; 3] {
    let raw = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn bn254_p_mod_q() -> Fr {
    Fr::from_le_bytes_mod_order(&<Fq as PrimeField>::MODULUS.to_bytes_le())
}

fn i128_to_fr(v: i128) -> Fr {
    if v >= 0 {
        Fr::from(v as u128)
    } else {
        -Fr::from(v.unsigned_abs())
    }
}

fn limb_bits_form(bits: &[BitVar]) -> Vec<(usize, Fr)> {
    let mut out = Vec::with_capacity(bits.len());
    let mut coeff = Fr::one();
    for &bv in bits {
        out.push((bv.0, coeff));
        coeff.double_in_place();
    }
    out
}

fn compact_form(terms: Vec<(usize, Fr)>) -> Vec<(usize, Fr)> {
    if terms.len() <= 1 {
        return terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    }
    let mut sorted = terms;
    sorted.sort_unstable_by_key(|&(w, _)| w);
    let mut out: Vec<(usize, Fr)> = Vec::with_capacity(sorted.len());
    for (w, c) in sorted {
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

// ---------------------------------------------------------------------------
// 3 x 90-bit allocated Fq variable and zero-cost symbolic linear expression
// ---------------------------------------------------------------------------

/// Allocated BN254 `Fq` witness represented as 3 Boolean limbs (`90 + 90 + 74 = 254` bits)
/// laid out contiguously starting at `base_bit`.
#[derive(Clone, Copy, Debug)]
pub struct Fq90Var {
    pub base_bit: u32,
    pub value: Fq,
}

impl Fq90Var {
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fq) -> Self {
        let ls = fq_to_limbs_90(val);
        let widths = [LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
        let base_bit_usize = b.num_vars() + 1;
        let base_bit = u32::try_from(base_bit_usize).expect("Fq90Var base_bit overflowed u32");
        for (i, &width) in widths.iter().enumerate() {
            let lv = ls[i];
            for bit in 0..width {
                let bv = b.alloc_bit(((lv >> bit) & 1) == 1);
                debug_assert_eq!(bv.0, base_bit_usize + i * LIMB_BITS + bit);
            }
        }
        Self {
            base_bit,
            value: val,
        }
    }

    #[inline]
    const fn limb_span(&self, idx: usize) -> (usize, usize) {
        match idx {
            0 => (self.base_bit as usize, LIMB_BITS),
            1 => (self.base_bit as usize + LIMB_BITS, LIMB_BITS),
            2 => (self.base_bit as usize + 2 * LIMB_BITS, TOP_LIMB_BITS),
            _ => panic!("Fq90Var limb index out of bounds"),
        }
    }

    #[inline]
    fn push_limb_form(&self, idx: usize, scale: Fr, out: &mut Vec<(usize, Fr)>) {
        let (start, len) = self.limb_span(idx);
        out.reserve(len);
        let mut coeff = Fr::one();
        for offset in 0..len {
            out.push((start + offset, scale * coeff));
            coeff.double_in_place();
        }
    }

    fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        let (_, len) = self.limb_span(idx);
        let mut out = Vec::with_capacity(len);
        self.push_limb_form(idx, Fr::one(), &mut out);
        out
    }

    fn full_form(&self) -> Vec<(usize, Fr)> {
        let start = self.base_bit as usize;
        let mut out = Vec::with_capacity(254);
        let mut pow = Fr::one();
        for offset in 0..254 {
            out.push((start + offset, pow));
            pow.double_in_place();
        }
        out
    }
}

/// Symbolic integer linear combination of allocated `Fq90Var`s plus a 3×90-bit constant.
#[derive(Clone, Debug)]
pub struct SymFq {
    pub terms: Vec<(i64, Fq90Var)>,
    pub const_limbs: [i128; 3],
    pub fq_val: Fq,
}

impl SymFq {
    pub fn zero() -> Self {
        Self {
            terms: Vec::new(),
            const_limbs: [0; 3],
            fq_val: Fq::zero(),
        }
    }

    pub fn from_const(c: Fq) -> Self {
        let l = fq_to_limbs_90(c);
        Self {
            terms: Vec::new(),
            const_limbs: [l[0] as i128, l[1] as i128, l[2] as i128],
            fq_val: c,
        }
    }

    pub fn from_var(v: Fq90Var) -> Self {
        let val = v.value;
        Self {
            terms: vec![(1, v)],
            const_limbs: [0; 3],
            fq_val: val,
        }
    }

    pub fn is_zero_symbolic(&self) -> bool {
        self.terms.is_empty() && self.const_limbs == [0; 3]
    }

    pub fn is_const_symbolic(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn scale(&self, k: i64) -> Self {
        if k == 0 {
            return Self::zero();
        }
        let fq_k = if k >= 0 {
            Fq::from(k as u64)
        } else {
            -Fq::from(k.unsigned_abs())
        };
        let terms = self.terms.iter().map(|&(c, v)| (c * k, v)).collect();
        let k128 = k as i128;
        Self {
            terms,
            const_limbs: [
                self.const_limbs[0] * k128,
                self.const_limbs[1] * k128,
                self.const_limbs[2] * k128,
            ],
            fq_val: self.fq_val * fq_k,
        }
    }

    pub fn neg(&self) -> Self {
        self.scale(-1)
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for &(c, v) in &other.terms {
            if let Some(slot) = terms.iter_mut().find(|(_, tv)| tv.base_bit == v.base_bit) {
                slot.0 += c;
            } else {
                terms.push((c, v));
            }
        }
        terms.retain(|(c, _)| *c != 0);
        Self {
            terms,
            const_limbs: [
                self.const_limbs[0] + other.const_limbs[0],
                self.const_limbs[1] + other.const_limbs[1],
                self.const_limbs[2] + other.const_limbs[2],
            ],
            fq_val: self.fq_val + other.fq_val,
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    fn limb_ints(&self) -> [i128; 3] {
        let mut out = self.const_limbs;
        for (c, v) in &self.terms {
            let vl = fq_to_limbs_90(v.value);
            let c128 = *c as i128;
            for i in 0..3 {
                out[i] += c128 * (vl[i] as i128);
            }
        }
        out
    }

    fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        let mut form = Vec::new();
        if self.const_limbs[idx] != 0 {
            form.push((0, i128_to_fr(self.const_limbs[idx])));
        }
        for &(c, v) in &self.terms {
            let c_fr = i128_to_fr(c as i128);
            v.push_limb_form(idx, c_fr, &mut form);
        }
        compact_form(form)
    }

    fn mod_q_form(&self) -> Vec<(usize, Fr)> {
        let mut form = Vec::new();
        let two_90 = Fr::from(1u128 << LIMB_BITS);
        let mut scale = Fr::one();
        for idx in 0..3 {
            if self.const_limbs[idx] != 0 {
                form.push((0, i128_to_fr(self.const_limbs[idx]) * scale));
            }
            for &(c, v) in &self.terms {
                let c_fr = i128_to_fr(c as i128) * scale;
                v.push_limb_form(idx, c_fr, &mut form);
            }
            scale *= two_90;
        }
        compact_form(form)
    }
}

/// Fused 3×90-bit bilinear CRT check over BN254 `Fq`:
///
/// Enforces:
/// ```text
///   ∑_m alpha_m * A_m * B_m + ∑_l beta_l * C_l ≡ R  (mod p_BN254)
/// ```
/// using **only 4 Praxis gates** (`t = 0, 1, 2` checking `mod 2^270` + 1 gate checking `mod q`).
/// Since `gcd(2^270, q) = 1` and `2^270 * q ≈ 2^523.6 > |E - k*p|`, this proves exact
/// integer equality over `Z`.
fn enforce_fq_bilinear_eq(
    b: &mut BooleanRelationBuilder,
    prods: &[(i64, SymFq, SymFq)],
    lins: &[(i64, SymFq)],
    const_rhs: Fq,
    alloc_result: bool,
) -> Option<Fq90Var> {
    let mut fq_sum = Fq::zero();
    for (alpha, a, bb) in prods {
        let af = if *alpha >= 0 {
            Fq::from(*alpha as u64)
        } else {
            -Fq::from(alpha.unsigned_abs())
        };
        fq_sum += af * a.fq_val * bb.fq_val;
    }
    for (beta, c) in lins {
        let bf = if *beta >= 0 {
            Fq::from(*beta as u64)
        } else {
            -Fq::from(beta.unsigned_abs())
        };
        fq_sum += bf * c.fq_val;
    }

    let (r_var_opt, r_limbs) = if alloc_result {
        let r_val = fq_sum;
        let r_var = Fq90Var::alloc(b, r_val);
        let rl = fq_to_limbs_90(r_val);
        (Some(r_var), rl)
    } else {
        debug_assert_eq!(
            fq_sum, const_rhs,
            "fused zero/const residual mismatch mod p"
        );
        (None, fq_to_limbs_90(const_rhs))
    };

    let prod_limbs: Vec<(i64, [i128; 3], [i128; 3])> = prods
        .iter()
        .map(|(alpha, a, bb)| (*alpha, a.limb_ints(), bb.limb_ints()))
        .collect();
    let lin_limbs: Vec<(i64, [i128; 3])> = lins
        .iter()
        .map(|(beta, c)| (*beta, c.limb_ints()))
        .collect();

    let mut e_z = BigI::zero();
    for &(alpha, al, bl) in &prod_limbs {
        let ai = BigI::from_signed_3_limbs_90(al);
        let bi = BigI::from_signed_3_limbs_90(bl);
        e_z = e_z.add(&BigI::from_i128(alpha as i128).mul(&ai.mul(&bi)));
    }
    for &(beta, cl) in &lin_limbs {
        let ci = BigI::from_signed_3_limbs_90(cl);
        e_z = e_z.add(&BigI::from_i128(beta as i128).mul(&ci));
    }
    e_z = e_z.sub(&BigI::from_u128_3_limbs_90(r_limbs));

    let p_limbs = bn254_p_limbs_90();
    let p_bigu = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    let k_signed = e_z.div_exact_pos(&p_bigu);

    // Bias k by K_BIAS = 2^263 so k_biased = k + 2^263 ∈ [0, 2^264) (3 limbs: 90 + 90 + 84).
    const K_BIAS_BITS: usize = 263;
    const K_TOTAL_BITS: usize = 264;
    const K_TOP_BITS: usize = K_TOTAL_BITS - 2 * LIMB_BITS; // 84 bits
    let k_bias_bigu = BigU(vec![1]).shl_bits(K_BIAS_BITS);
    let k_biased_bigi = k_signed.add(&BigI {
        neg: false,
        mag: k_bias_bigu,
    });
    debug_assert!(!k_biased_bigi.neg, "k_biased underflowed (< -2^263)");
    debug_assert!(
        k_biased_bigi.mag.bit_len() <= K_TOTAL_BITS,
        "k_biased overflowed (> 2^264): {} bits",
        k_biased_bigi.mag.bit_len()
    );

    let kb_limbs: [u128; 3] = [
        k_biased_bigi.mag.extract_bits_u128(0, LIMB_BITS),
        k_biased_bigi.mag.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        k_biased_bigi
            .mag
            .extract_bits_u128(2 * LIMB_BITS, K_TOP_BITS),
    ];

    let kb_widths = [LIMB_BITS, LIMB_BITS, K_TOP_BITS];
    let kb_bits: [Vec<BitVar>; 3] = std::array::from_fn(|idx| {
        let lv = kb_limbs[idx];
        (0..kb_widths[idx])
            .map(|bit| b.alloc_bit(((lv >> bit) & 1) == 1))
            .collect()
    });

    type LimbForms3 = [Vec<(usize, Fr)>; 3];
    type ProdFormEntry = (i64, LimbForms3, LimbForms3, bool, bool);
    type LinFormEntry = (i64, LimbForms3);

    let prod_forms: Vec<ProdFormEntry> = prods
        .iter()
        .map(|(alpha, a, bb)| {
            (
                *alpha,
                std::array::from_fn(|i| a.limb_form(i)),
                std::array::from_fn(|i| bb.limb_form(i)),
                a.is_const_symbolic(),
                bb.is_const_symbolic(),
            )
        })
        .collect();
    let lin_forms: Vec<LinFormEntry> = lins
        .iter()
        .map(|(beta, c)| (*beta, std::array::from_fn(|i| c.limb_form(i))))
        .collect();

    // 2. Limb gates t = 0, 1, 2 checking X ≡ 0 (mod 2^270)
    // |S_t| < 2^191 => |carry_t = S_t / 2^90| < 2^101 => bias by 2^101, 102 bits.
    const CARRY_BIAS_BITS: usize = 101;
    const CARRY_TOTAL_BITS: usize = 102;
    let carry_bias_u128: u128 = 1u128 << CARRY_BIAS_BITS;
    let carry_bias_fr = Fr::from(carry_bias_u128);
    let two_90_fr = Fr::from(1u128 << LIMB_BITS);

    // 2^263 * p ≡ 2^180 * ((p_0 & 0x7f) << 83) (mod 2^270), since 263 = 2*90 + 83
    let bias_p_l2_u128: u128 = (p_limbs[0] & 0x7f) << (K_BIAS_BITS - 2 * LIMB_BITS);

    let mut prev_carry = BigI::zero();
    let mut prev_carry_bits: Option<Vec<BitVar>> = None;

    for t in 0..3 {
        let mut s_t = prev_carry.clone();
        for &(alpha, al, bl) in &prod_limbs {
            let a_bi = BigI::from_i128(alpha as i128);
            for (i, &ali) in al.iter().enumerate().take(t + 1) {
                let j = t - i;
                let p_ij = BigI::from_i128(ali).mul(&BigI::from_i128(bl[j]));
                s_t = s_t.add(&a_bi.mul(&p_ij));
            }
        }
        for &(beta, cl) in &lin_limbs {
            s_t = s_t.add(&BigI::from_i128(beta as i128).mul(&BigI::from_i128(cl[t])));
        }
        s_t = s_t.sub(&BigI::from_i128(r_limbs[t] as i128));
        for (i, &kbi) in kb_limbs.iter().enumerate().take(t + 1) {
            let j = t - i;
            let kp = BigI::from_i128(kbi as i128).mul(&BigI::from_i128(p_limbs[j] as i128));
            s_t = s_t.sub(&kp);
        }
        if t == 2 {
            s_t = s_t.add(&BigI::from_i128(bias_p_l2_u128 as i128));
        }

        let carry_t = s_t.div_exact_pow2_90();
        let carry_biased = carry_t.add(&BigI::from_i128(carry_bias_u128 as i128));
        debug_assert!(!carry_biased.neg, "carry_t underflowed at limb {t}");
        let carry_biased_u128 = carry_biased.mag.to_u128();
        debug_assert!(
            carry_biased_u128 < (1u128 << CARRY_TOTAL_BITS),
            "carry_t overflowed 102 bits at limb {t}"
        );

        let carry_bits: Vec<BitVar> = (0..CARRY_TOTAL_BITS)
            .map(|bit| b.alloc_bit(((carry_biased_u128 >> bit) & 1) == 1))
            .collect();

        let mut g = Gate::empty();
        let mut rhs_lin: Vec<(usize, Fr)> = Vec::new();

        for (idx_p, (alpha, af, bf, a_const, b_const)) in prod_forms.iter().enumerate() {
            let alpha_fr = i128_to_fr(*alpha as i128);
            let (_, al_int, bl_int) = prod_limbs[idx_p];
            for i in 0..=t {
                let j = t - i;
                if af[i].is_empty() || bf[j].is_empty() {
                    continue;
                }
                if *a_const {
                    let s = alpha_fr * i128_to_fr(al_int[i]);
                    for &(w, c) in &bf[j] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else if *b_const {
                    let s = alpha_fr * i128_to_fr(bl_int[j]);
                    for &(w, c) in &af[i] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else {
                    let lf: Vec<(usize, Fr)> =
                        af[i].iter().map(|&(w, c)| (w, alpha_fr * c)).collect();
                    g.add_product(lf, bf[j].clone());
                }
            }
        }

        for (beta, cf) in &lin_forms {
            let neg_beta = -i128_to_fr(*beta as i128);
            for &(w, c) in &cf[t] {
                rhs_lin.push((w, neg_beta * c));
            }
        }
        if let Some(rv) = r_var_opt {
            rv.push_limb_form(t, Fr::one(), &mut rhs_lin);
        } else if r_limbs[t] != 0 {
            rhs_lin.push((0, Fr::from(r_limbs[t])));
        }

        for (i, bits) in kb_bits.iter().enumerate().take(t + 1) {
            let j = t - i;
            let pj = Fr::from(p_limbs[j]);
            for (w, c) in limb_bits_form(bits) {
                rhs_lin.push((w, c * pj));
            }
        }

        if t == 2 {
            rhs_lin.push((0, -Fr::from(bias_p_l2_u128)));
        }

        if let Some(ref prev_bits) = prev_carry_bits {
            rhs_lin.push((0, carry_bias_fr));
            for (w, c) in limb_bits_form(prev_bits) {
                rhs_lin.push((w, -c));
            }
        }

        rhs_lin.push((0, -(carry_bias_fr * two_90_fr)));
        for (w, c) in limb_bits_form(&carry_bits) {
            rhs_lin.push((w, c * two_90_fr));
        }

        g.linear = compact_form(rhs_lin);
        b.push_gate(g);

        prev_carry = carry_t;
        prev_carry_bits = Some(carry_bits);
    }

    // 3. Mod-q gate
    let mut g_q = Gate::empty();
    let mut rhs_q: Vec<(usize, Fr)> = Vec::new();

    for (alpha, a, bb) in prods {
        let alpha_fr = i128_to_fr(*alpha as i128);
        let af = a.mod_q_form();
        let bf = bb.mod_q_form();
        if af.is_empty() || bf.is_empty() {
            continue;
        }
        if a.is_const_symbolic() {
            let a_const_fr = af.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * a_const_fr;
            for (w, c) in bf {
                rhs_q.push((w, -(s * c)));
            }
        } else if bb.is_const_symbolic() {
            let b_const_fr = bf.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * b_const_fr;
            for (w, c) in af {
                rhs_q.push((w, -(s * c)));
            }
        } else {
            let lf: Vec<(usize, Fr)> = af.into_iter().map(|(w, c)| (w, alpha_fr * c)).collect();
            g_q.add_product(lf, bf);
        }
    }

    for (beta, c) in lins {
        let neg_beta = -i128_to_fr(*beta as i128);
        for (w, coeff) in c.mod_q_form() {
            rhs_q.push((w, neg_beta * coeff));
        }
    }

    if let Some(ref rv) = r_var_opt {
        rhs_q.extend(rv.full_form());
    } else {
        let r_mod_q = Fr::from_le_bytes_mod_order(&const_rhs.into_bigint().to_bytes_le());
        if !r_mod_q.is_zero() {
            rhs_q.push((0, r_mod_q));
        }
    }

    let p_mod_q = bn254_p_mod_q();
    let mut two_90_pow = Fr::one();
    for bits in &kb_bits {
        let scale = two_90_pow * p_mod_q;
        for (w, c) in limb_bits_form(bits) {
            rhs_q.push((w, c * scale));
        }
        two_90_pow *= two_90_fr;
    }

    let two_263_mod_q = Fr::from(2u64).pow([K_BIAS_BITS as u64]);
    rhs_q.push((0, -(two_263_mod_q * p_mod_q)));

    g_q.linear = compact_form(rhs_q);
    b.push_gate(g_q);

    r_var_opt
}

// ---------------------------------------------------------------------------
// Symbolic Fq2, G2, and Fq12 operations
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymFq2 {
    c0: SymFq,
    c1: SymFq,
}

impl SymFq2 {
    fn from_const(v: Fq2) -> Self {
        Self {
            c0: SymFq::from_const(v.c0),
            c1: SymFq::from_const(v.c1),
        }
    }
    fn alloc(b: &mut BooleanRelationBuilder, v: Fq2) -> Self {
        Self {
            c0: SymFq::from_var(Fq90Var::alloc(b, v.c0)),
            c1: SymFq::from_var(Fq90Var::alloc(b, v.c1)),
        }
    }
    fn sub(&self, other: &Self) -> Self {
        Self {
            c0: self.c0.sub(&other.c0),
            c1: self.c1.sub(&other.c1),
        }
    }
    fn neg(&self) -> Self {
        Self {
            c0: self.c0.neg(),
            c1: self.c1.neg(),
        }
    }
    fn scale(&self, k: i64) -> Self {
        Self {
            c0: self.c0.scale(k),
            c1: self.c1.scale(k),
        }
    }
    fn conjugate(&self) -> Self {
        Self {
            c0: self.c0.clone(),
            c1: self.c1.neg(),
        }
    }
    fn mul_fused(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let r0 = enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c0.clone()),
                (-1, a.c1.clone(), y.c1.clone()),
            ],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();
        let r1 = enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c1.clone()),
                (1, a.c1.clone(), y.c0.clone()),
            ],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();
        Self {
            c0: SymFq::from_var(r0),
            c1: SymFq::from_var(r1),
        }
    }
    fn enforce_mul_plus_lin_zero(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, lin: &Self) {
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c0.clone()),
                (-1, a.c1.clone(), y.c1.clone()),
            ],
            &[(1, lin.c0.clone())],
            Fq::zero(),
            false,
        );
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c1.clone()),
                (1, a.c1.clone(), y.c0.clone()),
            ],
            &[(1, lin.c1.clone())],
            Fq::zero(),
            false,
        );
    }
}

#[derive(Clone, Debug)]
struct SymG1 {
    x: SymFq,
    y: SymFq,
}

#[derive(Clone, Debug)]
struct SymG2 {
    x: SymFq2,
    y: SymFq2,
    value: G2Affine,
}

fn fused_g2_double_and_eval_at_g1(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    a: &SymG1,
) -> (SymG2, SymFq12) {
    let (t2_val, line_val) = affine_double_g2(t.value);
    let lam = SymFq2::alloc(b, line_val.lambda);
    let x3 = SymFq2::alloc(b, t2_val.x);
    let y3 = SymFq2::alloc(b, t2_val.y);

    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam.c0.clone()),
            (-2, t.y.c1.clone(), lam.c1.clone()),
            (-3, t.x.c0.clone(), t.x.c0.clone()),
            (3, t.x.c1.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam.c1.clone()),
            (2, t.y.c1.clone(), lam.c0.clone()),
            (-6, t.x.c0.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );

    let rhs_x = t.x.scale(-2).sub(&x3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &lam, &rhs_x);

    let dx = t.x.sub(&x3);
    let neg_y_sum = t.y.neg().sub(&y3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx, &neg_y_sum);

    let neg_lam_xa0 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c0.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_lam_xa1 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c1.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu0 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), t.x.c0.clone()),
            (-1, lam.c1.clone(), t.x.c1.clone()),
        ],
        &[(-1, t.y.c0.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu1 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), t.x.c1.clone()),
            (1, lam.c1.clone(), t.x.c0.clone()),
        ],
        &[(-1, t.y.c1.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();

    let line = SymFq12::from_sparse_034(
        a.y.clone(),
        SymFq2 {
            c0: SymFq::from_var(neg_lam_xa0),
            c1: SymFq::from_var(neg_lam_xa1),
        },
        SymFq2 {
            c0: SymFq::from_var(neg_mu0),
            c1: SymFq::from_var(neg_mu1),
        },
    );

    (
        SymG2 {
            x: x3,
            y: y3,
            value: t2_val,
        },
        line,
    )
}

fn fused_g2_add_and_eval_at_g1(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
    a: &SymG1,
) -> (SymG2, SymFq12) {
    let (t3_val, line_val) = affine_add_g2(t.value, q.value);
    let lam = SymFq2::alloc(b, line_val.lambda);
    let x3 = SymFq2::alloc(b, t3_val.x);
    let y3 = SymFq2::alloc(b, t3_val.y);

    let dx_qt = q.x.sub(&t.x);
    let neg_dy_qt = t.y.sub(&q.y);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx_qt, &neg_dy_qt);

    let neg_x_sum = t.x.neg().sub(&q.x).sub(&x3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &lam, &neg_x_sum);

    let dx = t.x.sub(&x3);
    let neg_y_sum = t.y.neg().sub(&y3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx, &neg_y_sum);

    let neg_lam_xa0 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c0.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_lam_xa1 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c1.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu0 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), t.x.c0.clone()),
            (-1, lam.c1.clone(), t.x.c1.clone()),
        ],
        &[(-1, t.y.c0.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu1 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), t.x.c1.clone()),
            (1, lam.c1.clone(), t.x.c0.clone()),
        ],
        &[(-1, t.y.c1.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();

    let line = SymFq12::from_sparse_034(
        a.y.clone(),
        SymFq2 {
            c0: SymFq::from_var(neg_lam_xa0),
            c1: SymFq::from_var(neg_lam_xa1),
        },
        SymFq2 {
            c0: SymFq::from_var(neg_mu0),
            c1: SymFq::from_var(neg_mu1),
        },
    );

    (
        SymG2 {
            x: x3,
            y: y3,
            value: t3_val,
        },
        line,
    )
}

fn fused_eval_const_line_at_g1(
    b: &mut BooleanRelationBuilder,
    line: &AffineLine,
    p: &SymG1,
) -> SymFq12 {
    let neg_lam = -line.lambda;
    let neg_mu = -line.mu;
    let l0 = enforce_fq_bilinear_eq(
        b,
        &[(1, p.x.clone(), SymFq::from_const(neg_lam.c0))],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let l1 = enforce_fq_bilinear_eq(
        b,
        &[(1, p.x.clone(), SymFq::from_const(neg_lam.c1))],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    SymFq12::from_sparse_034(
        p.y.clone(),
        SymFq2 {
            c0: SymFq::from_var(l0),
            c1: SymFq::from_var(l1),
        },
        SymFq2::from_const(neg_mu),
    )
}

// ---------------------------------------------------------------------------
// Exact Fq12 multiplication structure derived directly from `ark_bn254::Fq12`
// ---------------------------------------------------------------------------

fn fq12_to_coords(x: Fq12) -> [Fq; 12] {
    [
        x.c0.c0.c0, x.c0.c0.c1, x.c0.c1.c0, x.c0.c1.c1, x.c0.c2.c0, x.c0.c2.c1, x.c1.c0.c0,
        x.c1.c0.c1, x.c1.c1.c0, x.c1.c1.c1, x.c1.c2.c0, x.c1.c2.c1,
    ]
}

fn fq12_from_coords(c: [Fq; 12]) -> Fq12 {
    Fq12::new(
        Fq6::new(
            Fq2::new(c[0], c[1]),
            Fq2::new(c[2], c[3]),
            Fq2::new(c[4], c[5]),
        ),
        Fq6::new(
            Fq2::new(c[6], c[7]),
            Fq2::new(c[8], c[9]),
            Fq2::new(c[10], c[11]),
        ),
    )
}

fn fq_to_small_i64(x: Fq) -> i64 {
    if x.is_zero() {
        return 0;
    }
    for v in 1..=20i64 {
        if x == Fq::from(v as u64) {
            return v;
        }
        if x == -Fq::from(v as u64) {
            return -v;
        }
    }
    panic!("unexpected non-small basis product entry in Fq12 multiplication table");
}

fn fq12_mul_table() -> &'static [Vec<(i64, usize, usize)>; 12] {
    static TABLE: OnceLock<[Vec<(i64, usize, usize)>; 12]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut basis = [Fq12::zero(); 12];
        for i in 0..12 {
            let mut c = [Fq::zero(); 12];
            c[i] = Fq::one();
            basis[i] = fq12_from_coords(c);
        }
        let mut out: [Vec<(i64, usize, usize)>; 12] = std::array::from_fn(|_| Vec::new());
        for (u, &bu) in basis.iter().enumerate() {
            for (v, &bv) in basis.iter().enumerate() {
                let prod = fq12_to_coords(bu * bv);
                for (k, &pk) in prod.iter().enumerate() {
                    let alpha = fq_to_small_i64(pk);
                    if alpha != 0 {
                        out[k].push((alpha, u, v));
                    }
                }
            }
        }
        out
    })
}

#[derive(Clone, Debug)]
struct SymFq12 {
    c: [SymFq; 12],
}

impl SymFq12 {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fq12) -> Self {
        let coords = fq12_to_coords(val);
        Self {
            c: std::array::from_fn(|i| SymFq::from_var(Fq90Var::alloc(b, coords[i]))),
        }
    }

    fn from_const(val: Fq12) -> Self {
        let coords = fq12_to_coords(val);
        Self {
            c: std::array::from_fn(|i| SymFq::from_const(coords[i])),
        }
    }

    fn from_sparse_034(y_p: SymFq, d0: SymFq2, d1: SymFq2) -> Self {
        Self {
            c: [
                y_p,
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                d0.c0,
                d0.c1,
                d1.c0,
                d1.c1,
                SymFq::zero(),
                SymFq::zero(),
            ],
        }
    }

    /// Fused `Fq12 * Fq12` automatically skipping identically zero output coordinates
    /// (e.g., `034 × 034` sparse line pairing automatically emits only **10** CRT reductions
    /// instead of 12, saving 2 reductions per Miller loop step!).
    fn mul_fused(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let table = fq12_mul_table();
        let out = std::array::from_fn(|k| {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            if prods.is_empty() {
                return SymFq::zero();
            }
            let r = enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), true).unwrap();
            SymFq::from_var(r)
        });
        Self { c: out }
    }

    fn square_fused(b: &mut BooleanRelationBuilder, a: &Self) -> Self {
        let table = fq12_mul_table();
        let out = std::array::from_fn(|k| {
            let mut pairs: std::collections::BTreeMap<(usize, usize), i64> =
                std::collections::BTreeMap::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || a.c[v].is_zero_symbolic() {
                    continue;
                }
                let key = if u <= v { (u, v) } else { (v, u) };
                *pairs.entry(key).or_insert(0) += alpha;
            }
            let mut prods = Vec::new();
            for ((u, v), coeff) in pairs {
                if coeff != 0 {
                    prods.push((coeff, a.c[u].clone(), a.c[v].clone()));
                }
            }
            if prods.is_empty() {
                return SymFq::zero();
            }
            let r = enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), true).unwrap();
            SymFq::from_var(r)
        });
        Self { c: out }
    }

    fn enforce_mul_eq_const(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, target: Fq12) {
        let table = fq12_mul_table();
        let target_c = fq12_to_coords(target);
        for (k, &tk) in target_c.iter().enumerate() {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            enforce_fq_bilinear_eq(b, &prods, &[], tk, false);
        }
    }

    fn enforce_mul_eq_mul(
        b: &mut BooleanRelationBuilder,
        a1: &Self,
        b1: &Self,
        a2: &Self,
        b2: &Self,
    ) {
        let table = fq12_mul_table();
        for row in table {
            let mut prods = Vec::new();
            for &(alpha, u, v) in row {
                if !a1.c[u].is_zero_symbolic() && !b1.c[v].is_zero_symbolic() {
                    prods.push((alpha, a1.c[u].clone(), b1.c[v].clone()));
                }
                if !a2.c[u].is_zero_symbolic() && !b2.c[v].is_zero_symbolic() {
                    prods.push((-alpha, a2.c[u].clone(), b2.c[v].clone()));
                }
            }
            enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), false);
        }
    }

    fn frobenius_fused(b: &mut BooleanRelationBuilder, a: &Self, power: usize) -> Self {
        let mut mat = [[Fq::zero(); 12]; 12];
        for u in 0..12 {
            let mut c = [Fq::zero(); 12];
            c[u] = Fq::one();
            let mut e = fq12_from_coords(c);
            e.frobenius_map_in_place(power);
            let res = fq12_to_coords(e);
            for k in 0..12 {
                mat[k][u] = res[k];
            }
        }
        let out = std::array::from_fn(|k| {
            let mut prods = Vec::new();
            let mut lins = Vec::new();
            for (u, &m) in mat[k].iter().enumerate() {
                if m.is_zero() || a.c[u].is_zero_symbolic() {
                    continue;
                }
                if m == Fq::one() {
                    lins.push((1, a.c[u].clone()));
                } else if m == -Fq::one() {
                    lins.push((-1, a.c[u].clone()));
                } else {
                    prods.push((1, a.c[u].clone(), SymFq::from_const(m)));
                }
            }
            if prods.is_empty() && lins.len() == 1 && (lins[0].0 == 1 || lins[0].0 == -1) {
                return lins[0].1.scale(lins[0].0);
            }
            let r = enforce_fq_bilinear_eq(b, &prods, &lins, Fq::zero(), true).unwrap();
            SymFq::from_var(r)
        });
        Self { c: out }
    }
}

fn fused_g2_frobenius_p(b: &mut BooleanRelationBuilder, q: &SymG2) -> SymG2 {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
    p_m1[0] -= 1;
    let div_by = |limbs: [u64; 4], d: u64| -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (limbs[i] as u128);
            out[i] = (cur / (d as u128)) as u64;
            rem = cur % (d as u128);
        }
        out
    };
    let cx = SymFq2::from_const(xi.pow(div_by(p_m1, 3)));
    let cy = SymFq2::from_const(xi.pow(div_by(p_m1, 2)));
    let x_conj = q.x.conjugate();
    let y_conj = q.y.conjugate();
    SymG2 {
        x: SymFq2::mul_fused(b, &x_conj, &cx),
        y: SymFq2::mul_fused(b, &y_conj, &cy),
        value: g2_frobenius_p(q.value),
    }
}

fn fused_g2_neg_frobenius_p2(b: &mut BooleanRelationBuilder, q: &SymG2) -> SymG2 {
    let q1 = fused_g2_frobenius_p(b, q);
    let q2 = fused_g2_frobenius_p(b, &q1);
    SymG2 {
        x: q2.x,
        y: q2.y.neg(),
        value: g2_neg_frobenius_p2(q.value),
    }
}

fn fused_select_w0_pow(b: &mut BooleanRelationBuilder, k: u8, w0: Fq12) -> SymFq12 {
    let k0 = b.alloc_bit(k == 1);
    let k1 = b.alloc_bit(k == 2);
    let mut g = Gate::empty();
    g.add_product(vec![(k0.0, Fr::one())], vec![(k1.0, Fr::one())]);
    b.push_gate(g);

    let c_one = fq12_to_coords(Fq12::one());
    let c_w0 = fq12_to_coords(w0);
    let c_w02 = fq12_to_coords(w0.square());
    let selected = fq12_to_coords(match k {
        0 => Fq12::one(),
        1 => w0,
        2 => w0.square(),
        _ => unreachable!(),
    });

    let out = std::array::from_fn(|idx| {
        let v = Fq90Var::alloc(b, selected[idx]);
        let l_one = fq_to_limbs_90(c_one[idx]);
        let l_w0 = fq_to_limbs_90(c_w0[idx]);
        let l_w02 = fq_to_limbs_90(c_w02[idx]);
        for t in 0..3 {
            let mut gl = Gate::empty();
            let mut lin = v.limb_form(t);
            let f0 = Fr::from(l_one[t]);
            let d1 = Fr::from(l_w0[t]) - f0;
            let d2 = Fr::from(l_w02[t]) - f0;
            lin.push((0, -f0));
            lin.push((k0.0, -d1));
            lin.push((k1.0, -d2));
            gl.linear = compact_form(lin);
            b.push_gate(gl);
        }
        SymFq::from_var(v)
    });
    SymFq12 { c: out }
}

fn fused_enforce_g1_on_curve(b: &mut BooleanRelationBuilder, p: &SymG1) {
    let x2 =
        enforce_fq_bilinear_eq(b, &[(1, p.x.clone(), p.x.clone())], &[], Fq::zero(), true).unwrap();
    let x2_sym = SymFq::from_var(x2);
    enforce_fq_bilinear_eq(
        b,
        &[(1, p.y.clone(), p.y.clone()), (-1, x2_sym, p.x.clone())],
        &[],
        Fq::from(3u64),
        false,
    );
}

fn fused_enforce_g2_on_curve(b: &mut BooleanRelationBuilder, q: &SymG2) {
    let x2 = SymFq2::mul_fused(b, &q.x, &q.x);
    let b_twist = Fq2::from(3u64) * Fq2::new(Fq::from(9u64), Fq::one()).inverse().unwrap();
    enforce_fq_bilinear_eq(
        b,
        &[
            (1, q.y.c0.clone(), q.y.c0.clone()),
            (-1, q.y.c1.clone(), q.y.c1.clone()),
            (-1, x2.c0.clone(), q.x.c0.clone()),
            (1, x2.c1.clone(), q.x.c1.clone()),
        ],
        &[],
        b_twist.c0,
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, q.y.c0.clone(), q.y.c1.clone()),
            (-1, x2.c0.clone(), q.x.c1.clone()),
            (-1, x2.c1.clone(), q.x.c0.clone()),
        ],
        &[],
        b_twist.c1,
        false,
    );
}

/// Compile the **complete BN254 Groth16 optimal Ate pairing verifier** into a compressed
/// Praxis `Relation<Fr>` using 3×90-bit symbolic-limb CRT gates (`mod 2^270` + `mod q`)
/// and fused `034 × 034` sparse line pairing.
pub fn compile_fused_groth16_pairing_verifier(
    pkg: &IronwoodGroth16Package,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    let pw = Groth16PairingWitness::compute(pkg)?;
    let naf = bn254_ate_naf();
    let mut b = BooleanRelationBuilder::new();

    // 1. Allocate proof (A, B, C) and enforce curve membership with zero-residual gates
    let a_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(&mut b, pkg.proof.a.x)),
        y: SymFq::from_var(Fq90Var::alloc(&mut b, pkg.proof.a.y)),
    };
    fused_enforce_g1_on_curve(&mut b, &a_sym);

    let b_sym = SymG2 {
        x: SymFq2::alloc(&mut b, pkg.proof.b.x),
        y: SymFq2::alloc(&mut b, pkg.proof.b.y),
        value: pkg.proof.b,
    };
    fused_enforce_g2_on_curve(&mut b, &b_sym);

    let c_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(&mut b, pkg.proof.c.x)),
        y: SymFq::from_var(Fq90Var::alloc(&mut b, pkg.proof.c.y)),
    };
    fused_enforce_g1_on_curve(&mut b, &c_sym);

    let neg_c_sym = SymG1 {
        x: c_sym.x.clone(),
        y: c_sym.y.neg(),
    };
    let neg_b_sym = SymG2 {
        x: b_sym.x.clone(),
        y: b_sym.y.neg(),
        value: -pkg.proof.b,
    };

    // 2. Allocate c, c_inv ∈ Fq12* and enforce c * c_inv == 1 with 0 output vars
    let c_fq12 = SymFq12::alloc(&mut b, pw.c);
    let c_inv_fq12 = SymFq12::alloc(&mut b, pw.c_inv);
    SymFq12::enforce_mul_eq_const(&mut b, &c_fq12, &c_inv_fq12, Fq12::one());

    // 3. Fused 64-step optimal Ate Miller loop with 034 x 034 sparse line pairing
    let mut t_sym = b_sym.clone();
    let mut f_sym = c_inv_fq12.clone();
    let mut d_idx = 0usize;

    for &digit in naf.iter().rev().skip(1) {
        let (t2, l_b) = fused_g2_double_and_eval_at_g1(&mut b, &t_sym, &a_sym);
        t_sym = t2;
        let l_d = fused_eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_sym);
        d_idx += 1;

        let f2 = SymFq12::square_fused(&mut b, &f_sym);
        // Pair two 034 sparse lines (only 10 non-zero Fq coords!) before multiplying into f2
        let l_pair = SymFq12::mul_fused(&mut b, &l_b, &l_d);
        f_sym = SymFq12::mul_fused(&mut b, &f2, &l_pair);

        if digit == 1 {
            let (t3, l_b_add) = fused_g2_add_and_eval_at_g1(&mut b, &t_sym, &b_sym, &a_sym);
            t_sym = t3;
            let l_d_add = fused_eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_sym);
            d_idx += 1;
            let l_pair_add = SymFq12::mul_fused(&mut b, &l_b_add, &l_d_add);
            let f_lp = SymFq12::mul_fused(&mut b, &f_sym, &l_pair_add);
            f_sym = SymFq12::mul_fused(&mut b, &f_lp, &c_inv_fq12);
        } else if digit == -1 {
            let (t3, l_b_sub) = fused_g2_add_and_eval_at_g1(&mut b, &t_sym, &neg_b_sym, &a_sym);
            t_sym = t3;
            let l_d_sub = fused_eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_sym);
            d_idx += 1;
            let l_pair_sub = SymFq12::mul_fused(&mut b, &l_b_sub, &l_d_sub);
            let f_lp = SymFq12::mul_fused(&mut b, &f_sym, &l_pair_sub);
            f_sym = SymFq12::mul_fused(&mut b, &f_lp, &c_fq12);
        }
    }

    // 4. Two Frobenius steps Q1 = pi_p(B), Q2 = -pi_{p^2}(B)
    let q1_sym = fused_g2_frobenius_p(&mut b, &b_sym);
    let q2_sym = fused_g2_neg_frobenius_p2(&mut b, &b_sym);

    let (t_f1, l_b1) = fused_g2_add_and_eval_at_g1(&mut b, &t_sym, &q1_sym, &a_sym);
    let l_d1 = fused_eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_sym);
    d_idx += 1;
    let l_pair1 = SymFq12::mul_fused(&mut b, &l_b1, &l_d1);
    let f_1 = SymFq12::mul_fused(&mut b, &f_sym, &l_pair1);

    let (_t_f2, l_b2) = fused_g2_add_and_eval_at_g1(&mut b, &t_f1, &q2_sym, &a_sym);
    let l_d2 = fused_eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_sym);
    let l_pair2 = SymFq12::mul_fused(&mut b, &l_b2, &l_d2);
    let f_end = SymFq12::mul_fused(&mut b, &f_1, &l_pair2);

    // 5. Final pairing identity: f_end * M_const * w0^k * c^(p^2) - c^p * c^(p^3) == 0
    let w0_k_sym = fused_select_w0_pow(&mut b, pw.k, pw.w0);
    let m_const_sym = SymFq12::from_const(pw.m_const);
    let f_m = SymFq12::mul_fused(&mut b, &f_end, &m_const_sym);
    let f_mw = SymFq12::mul_fused(&mut b, &f_m, &w0_k_sym);

    let c_p = SymFq12::frobenius_fused(&mut b, &c_fq12, 1);
    let c_p2 = SymFq12::frobenius_fused(&mut b, &c_fq12, 2);
    let c_p3 = SymFq12::frobenius_fused(&mut b, &c_fq12, 3);

    SymFq12::enforce_mul_eq_mul(&mut b, &f_mw, &c_p2, &c_p, &c_p3);

    let num_vars = b.num_vars();
    let num_gates = b.num_gates();
    let (rel, witness) = b.build_unpadded();
    let max_products_per_gate = rel.gates.iter().map(|g| g.products()).max().unwrap_or(0);

    let metrics = FullGroth16VerifierMetrics {
        num_vars,
        num_gates,
        max_products_per_gate,
        miller_loop_steps: naf.len() - 1,
        k_residue: pw.k,
    };

    Ok((rel, witness, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_bridge::prove_full_ironwood_action_groth16;
    use crate::ironwood_crypto::FullIronwoodActionWitness;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn fused_bn254_groth16_pairing_verifier_compiles_verifies_and_compresses_dramatically() {
        let mut rng = StdRng::seed_from_u64(0xF05E_D001);
        let wit = FullIronwoodActionWitness::sample(2026, 250_000_000, 100_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();
        let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &wit, true, &mut rng)
            .expect("Groth16 prove");
        assert!(pkg.verify().unwrap());

        let (rel, praxis_wit, metrics) =
            compile_fused_groth16_pairing_verifier(&pkg).expect("fused Groth16 compile");
        assert!(rel.is_witness(&praxis_wit));

        // Verify 3x90-bit CRT + 034x034 line pairing compresses under 3.5M vars / 18k gates
        assert!(
            metrics.num_vars < 3_500_000,
            "expected < 3.5M vars, got {}",
            metrics.num_vars
        );
        assert!(
            metrics.num_gates < 18_000,
            "expected < 18k gates, got {}",
            metrics.num_gates
        );
        assert!(
            metrics.max_products_per_gate <= 2047,
            "exceeded Params.main products_max: {}",
            metrics.max_products_per_gate
        );

        let mut bad_wit = praxis_wit;
        bad_wit[1] = Fr::one() - bad_wit[1];
        assert!(!rel.is_witness(&bad_wit));
    }

    #[test]
    fn fq90_var_copy_layout_matches_contiguous_bits_and_symfq_forms() {
        let mut b = BooleanRelationBuilder::new();
        let x_val = Fq::from(123_456_789u64);
        let y_val = Fq::from(987_654_321u64);
        let x = Fq90Var::alloc(&mut b, x_val);
        let y = Fq90Var::alloc(&mut b, y_val);

        assert_eq!(x.base_bit, 1);
        assert_eq!(y.base_bit, 255);
        assert_eq!(b.num_vars(), 508);

        // Verify Copy semantics (no .clone() needed) and exact limb/full bit forms
        let x_copy = x;
        assert_eq!(x_copy.base_bit, x.base_bit);
        assert_eq!(x_copy.value, x_val);

        let full = x.full_form();
        assert_eq!(full.len(), 254);
        let mut expected_pow = Fr::one();
        for (i, &(wire, coeff)) in full.iter().enumerate() {
            assert_eq!(wire, 1 + i);
            assert_eq!(coeff, expected_pow);
            expected_pow.double_in_place();
        }

        assert_eq!(x.limb_form(0).len(), LIMB_BITS);
        assert_eq!(x.limb_form(1).len(), LIMB_BITS);
        assert_eq!(x.limb_form(2).len(), TOP_LIMB_BITS);
        assert_eq!(x.limb_form(0)[0], (1, Fr::one()));
        assert_eq!(x.limb_form(1)[0], (1 + LIMB_BITS, Fr::one()));
        assert_eq!(x.limb_form(2)[0], (1 + 2 * LIMB_BITS, Fr::one()));

        // SymFq::add deduplicates by base_bit and SymFq::mod_q_form compacts identically
        let sx = SymFq::from_var(x);
        let sy = SymFq::from_var(y);
        let lin = sx.scale(3).add(&sx.scale(-1)).sub(&sy.scale(2));
        assert_eq!(lin.terms.len(), 2);
        assert_eq!(lin.terms[0].0, 2);
        assert_eq!(lin.terms[0].1.base_bit, x.base_bit);
        assert_eq!(lin.terms[1].0, -2);
        assert_eq!(lin.terms[1].1.base_bit, y.base_bit);
        assert_eq!(lin.fq_val, x_val * Fq::from(2u64) - y_val * Fq::from(2u64));
        assert_eq!(lin.limb_form(0).len(), 2 * LIMB_BITS);
        assert_eq!(lin.mod_q_form().len(), 508);

        let zero_lin = sx.sub(&sx);
        assert!(zero_lin.terms.is_empty());
        assert!(zero_lin.mod_q_form().is_empty());
    }
}
