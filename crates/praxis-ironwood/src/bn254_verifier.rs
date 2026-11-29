//! Non-native BN254 base-field (`Fq`), `Fq2`, `G1`, and `G2` Boolean quadratic-gate gadgets
//! for compiling a BN254 Groth16 verifier into a Praxis `Relation<Fr>`.
//!
//! Uses CRT-sound 4x64-bit limb arithmetic: checking `a * b - k * p - r == 0` simultaneously
//! modulo `2^256` (4 limb gates with signed carries) and modulo BN254 `Fr` order `q` (1 gate)
//! proves exact integer equality over `Z` because `2^256 * q > 2^509 > |a*b - k*p - r|`.

use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::AffineRepr;
use ark_ff::{BigInt, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Params, Relation, Result};

use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::groth16_bridge::IronwoodGroth16Package;

/// BN254 base field modulus `p` limbs (little-endian `[u64; 4]`).
fn bn254_p_limbs() -> [u64; 4] {
    <Fq as PrimeField>::MODULUS.0
}

/// BN254 base field modulus `p` reduced modulo BN254 scalar field order `q`.
fn bn254_p_mod_q() -> Fr {
    let limbs = bn254_p_limbs();
    limbs_to_fr(&limbs)
}

/// Convert 4 little-endian 64-bit limbs into `Fr` (`∑ limbs[i] * 2^(64*i) mod q`).
fn limbs_to_fr(limbs: &[u64; 4]) -> Fr {
    let two_64 = Fr::from(1u128 << 64);
    let mut acc = Fr::zero();
    let mut base = Fr::one();
    for &l in limbs {
        acc += Fr::from(l) * base;
        base *= two_64;
    }
    acc
}

/// Convert an `Fq` element into 4 little-endian 64-bit limbs.
fn fq_to_limbs(x: Fq) -> [u64; 4] {
    x.into_bigint().0
}

/// Exact 512-bit unsigned multiplication of two 256-bit numbers `[u64; 4] -> [u64; 8]`.
fn mul_256x256(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let prod = (a[i] as u128) * (b[j] as u128) + (out[i + j] as u128) + carry;
            out[i + j] = prod as u64;
            carry = prod >> 64;
        }
        out[i + 4] = carry as u64;
    }
    out
}

/// Exact integer division `num / den` for 512-bit `num` by 256-bit `den`, returning `(quot, rem)`.
/// `quot` fits in `[u64; 4]` whenever `num < den * 2^256`.
fn div_rem_512_by_256(num: &[u64; 8], den: &[u64; 4]) -> ([u64; 4], [u64; 4]) {
    // Simple bit-by-bit long division (512 iterations, exact and dependency-free).
    let mut q = [0u64; 8];
    let mut r = [0u64; 5]; // 320-bit remainder to hold shifted-in bit cleanly

    let ge_den = |rem: &[u64; 5], d: &[u64; 4]| -> bool {
        if rem[4] != 0 {
            return true;
        }
        for i in (0..4).rev() {
            if rem[i] != d[i] {
                return rem[i] > d[i];
            }
        }
        true
    };

    let sub_den = |rem: &mut [u64; 5], d: &[u64; 4]| {
        let mut borrow: u128 = 0;
        for i in 0..4 {
            let lhs = rem[i] as u128;
            let rhs = (d[i] as u128) + borrow;
            if lhs >= rhs {
                rem[i] = (lhs - rhs) as u64;
                borrow = 0;
            } else {
                rem[i] = ((1u128 << 64) + lhs - rhs) as u64;
                borrow = 1;
            }
        }
        rem[4] = rem[4].wrapping_sub(borrow as u64);
    };

    for bit in (0..512).rev() {
        // r <<= 1
        let mut carry = 0u64;
        for word in r.iter_mut() {
            let next_carry = *word >> 63;
            *word = (*word << 1) | carry;
            carry = next_carry;
        }
        // r[0] |= bit of num
        let num_bit = (num[bit / 64] >> (bit % 64)) & 1;
        r[0] |= num_bit;

        if ge_den(&r, den) {
            sub_den(&mut r, den);
            q[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    debug_assert_eq!(q[4], 0);
    debug_assert_eq!(q[5], 0);
    debug_assert_eq!(q[6], 0);
    debug_assert_eq!(q[7], 0);
    debug_assert_eq!(r[4], 0);
    ([q[0], q[1], q[2], q[3]], [r[0], r[1], r[2], r[3]])
}

/// A BN254 base-field (`Fq`) element represented as 4 limbs of Boolean wires (total 254 or 255 bits).
#[derive(Clone, Debug)]
pub struct NonNativeFqVar {
    /// Four little-endian limbs; `limbs[0..3]` have 64 bits and `limbs[3]` has `top_bits` (62 for Fq, 63 for quotient).
    pub limbs: [Vec<BitVar>; 4],
    pub value: Fq,
}

impl NonNativeFqVar {
    /// Allocate a 254-bit BN254 `Fq` witness variable (`64 + 64 + 64 + 62 = 254` Boolean wires).
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fq) -> Self {
        let raw = fq_to_limbs(val);
        let l0 = b.alloc_u64_bits(raw[0], 64);
        let l1 = b.alloc_u64_bits(raw[1], 64);
        let l2 = b.alloc_u64_bits(raw[2], 64);
        let l3 = b.alloc_u64_bits(raw[3], 62);
        Self {
            limbs: [l0, l1, l2, l3],
            value: val,
        }
    }

    /// Build the sparse linear form `∑_{i} 2^i * limb[idx][i]` in `Fr`.
    pub(crate) fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        let mut out = Vec::with_capacity(self.limbs[idx].len());
        let mut pow = Fr::one();
        let two = Fr::from(2u64);
        for &bit in &self.limbs[idx] {
            out.push((bit.0, pow));
            pow *= two;
        }
        out
    }

    /// Build the full sparse linear form `∑_{l=0}^3 2^(64*l) * limb_form(l)` in `Fr`.
    pub(crate) fn full_form(&self) -> Vec<(usize, Fr)> {
        let mut out = Vec::with_capacity(254);
        let mut pow = Fr::one();
        let two = Fr::from(2u64);
        for limb in &self.limbs {
            for &bit in limb {
                out.push((bit.0, pow));
                pow *= two;
            }
        }
        out
    }

    /// Enforce `self == expected` (constant in `Fq`) using 1 gate (exact since both `< 2^254`
    /// and checking `self_mod_q == expected_mod_q` + low limb match `mod 2^64`).
    pub fn enforce_const(&self, b: &mut BooleanRelationBuilder, expected: Fq) {
        let raw = fq_to_limbs(expected);
        // Limb-by-limb exact equality takes 4 tiny linear gates (or 1 gate if < q, since each limb < 2^64 << q).
        for (idx, &limb_val) in raw.iter().enumerate() {
            let mut g = Gate::empty();
            g.linear = self.limb_form(idx);
            g.linear.push((0, -Fr::from(limb_val)));
            b.push_gate(g);
        }
    }

    /// Enforce `a == b` (exact limb-by-limb equality in `Fq`, 4 linear gates).
    pub fn enforce_eq(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) {
        for idx in 0..4 {
            let mut g = Gate::empty();
            g.linear = x.limb_form(idx);
            for (wire, coeff) in y.limb_form(idx) {
                g.linear.push((wire, -coeff));
            }
            b.push_gate(g);
        }
    }

    /// Enforce `a + b == c (mod p)` in BN254 `Fq` (2 gates: mod `2^64` + mod `q`, CRT-sound
    /// since `2^64 * q > 2^317 >> 2^255 > |a + b - k*p - c|`).
    pub fn add(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        let sum_val = x.value + y.value;
        let out = Self::alloc(b, sum_val);

        let xl = fq_to_limbs(x.value);
        let yl = fq_to_limbs(y.value);
        let ol = fq_to_limbs(out.value);
        let pl = bn254_p_limbs();

        // Did `x + y >= p`? (Exact integer check via top limbs)
        let x_plus_y_ge_p = {
            let mut sum = [0u64; 5];
            let mut c = 0u128;
            for i in 0..4 {
                let s = xl[i] as u128 + yl[i] as u128 + c;
                sum[i] = s as u64;
                c = s >> 64;
            }
            sum[4] = c as u64;
            if sum[4] != 0 {
                true
            } else {
                let mut ge = true;
                for i in (0..4).rev() {
                    if sum[i] != pl[i] {
                        ge = sum[i] > pl[i];
                        break;
                    }
                }
                ge
            }
        };

        let k_bit = b.alloc_bit(x_plus_y_ge_p);
        let k_i128 = if x_plus_y_ge_p { 1i128 } else { 0i128 };

        // Gate 1: exact mod 2^64 check on limb 0:
        // xl[0] + yl[0] - k * pl[0] - ol[0] = carry0 * 2^64, carry0 in {-1, 0, 1}
        let s0 = (xl[0] as i128) + (yl[0] as i128) - k_i128 * (pl[0] as i128) - (ol[0] as i128);
        debug_assert_eq!(s0.rem_euclid(1i128 << 64), 0);
        let carry0 = s0 >> 64; // in {-1, 0, 1}
        let c0_biased = (carry0 + 1) as u64; // in {0, 1, 2} -> 2 bits
        let c0_bits = b.alloc_u64_bits(c0_biased, 2);

        let two_64 = Fr::from(1u128 << 64);
        let mut g1 = Gate::empty();
        g1.linear.extend(x.limb_form(0));
        g1.linear.extend(y.limb_form(0));
        g1.linear.push((k_bit.0, -Fr::from(pl[0])));
        for (w, c) in out.limb_form(0) {
            g1.linear.push((w, -c));
        }
        // Subtract (c0_biased - 1) * 2^64
        g1.linear.push((c0_bits[0].0, -two_64));
        g1.linear.push((c0_bits[1].0, -(two_64 + two_64)));
        g1.linear.push((0, two_64));
        b.push_gate(g1);

        // Gate 2: exact mod q check: x + y - k * p - out == 0 (mod q)
        let mut g2 = Gate::empty();
        g2.linear.extend(x.full_form());
        g2.linear.extend(y.full_form());
        g2.linear.push((k_bit.0, -bn254_p_mod_q()));
        for (w, c) in out.full_form() {
            g2.linear.push((w, -c));
        }
        b.push_gate(g2);

        out
    }

    /// Enforce `x - y == out (mod p)` via `out + y == x (mod p)`.
    pub fn sub(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        let diff_val = x.value - y.value;
        let out = Self::alloc(b, diff_val);
        // Check out + y == x (mod p)
        let sum = Self::add(b, &out, y);
        Self::enforce_eq(b, &sum, x);
        out
    }

    /// Enforce `x * y == r (mod p)` in BN254 `Fq` using **5 CRT-sound Praxis gates**:
    /// - 4 limb gates verifying `x * y - k * p - r == 0 (mod 2^256)` with bounded signed carries,
    /// - 1 mod-`q` gate verifying `x * y - k * p - r == 0 (mod q)`.
    ///
    /// Because `2^256 * q > 2^509 > |x*y - k*p - r|`, this proves exact integer equality over `Z`.
    pub fn mul(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        let xl = fq_to_limbs(x.value);
        let yl = fq_to_limbs(y.value);
        let pl = bn254_p_limbs();

        let prod512 = mul_256x256(&xl, &yl);
        let (kl, rl) = div_rem_512_by_256(&prod512, &pl);

        let r_val = Fq::from_bigint(BigInt::new(rl)).expect("r < p");
        debug_assert_eq!(r_val, x.value * y.value);

        let r_var = Self::alloc(b, r_val);
        // Quotient k = floor(x*y / p) < 2^255 (limbs: 64 + 64 + 64 + 63 = 255 bits)
        let k_limbs = [
            b.alloc_u64_bits(kl[0], 64),
            b.alloc_u64_bits(kl[1], 64),
            b.alloc_u64_bits(kl[2], 64),
            b.alloc_u64_bits(kl[3], 63),
        ];

        let limb_form_vec = |bits: &[BitVar]| -> Vec<(usize, Fr)> {
            let mut out = Vec::with_capacity(bits.len());
            let mut pow = Fr::one();
            let two = Fr::from(2u64);
            for &bit in bits {
                out.push((bit.0, pow));
                pow *= two;
            }
            out
        };

        let k_full_form = || -> Vec<(usize, Fr)> {
            let mut out = Vec::with_capacity(255);
            let mut pow = Fr::one();
            let two = Fr::from(2u64);
            for limb in &k_limbs {
                for &bit in limb {
                    out.push((bit.0, pow));
                    pow *= two;
                }
            }
            out
        };

        // 4 limb gates for t = 0..4 checking mod 2^256 with signed carries.
        // At limb t: S_t = ∑_{i+j=t} x_i * y_j - ∑_{i+j=t} k_i * p_j - r_t + carry_{t-1} = carry_t * 2^64.
        // Max |S_t| < 4 * 2^128 + 2^68 => |carry_t| < 2^66, so bias by +2^67 and allocate 68 bits!
        const CARRY_BITS: usize = 68;
        let carry_bias: i128 = 1i128 << (CARRY_BITS - 1);
        let carry_bias_fr = Fr::from(carry_bias as u128);
        let two_64_fr = Fr::from(1u128 << 64);

        let mut prev_carry_val: i128 = 0;
        let mut prev_carry_bits: Option<Vec<BitVar>> = None;

        for (t, &rl_t) in rl.iter().enumerate() {
            // Compute exact integer S_t in i128? Note 4 * 2^128 could overflow i128!
            // Compute exact carry_t using u128 positive & negative accumulators cleanly:
            let mut pos_hi: u128 = 0;
            let mut pos_lo: u128 = 0;
            let mut neg_hi: u128 = 0;
            let mut neg_lo: u128 = 0;

            let add_u128 = |hi: &mut u128, lo: &mut u128, v: u128| {
                let (nlo, ov) = lo.overflowing_add(v);
                *lo = nlo;
                if ov {
                    *hi += 1;
                }
            };

            for i in 0..=t {
                let j = t - i;
                add_u128(&mut pos_hi, &mut pos_lo, (xl[i] as u128) * (yl[j] as u128));
                add_u128(&mut neg_hi, &mut neg_lo, (kl[i] as u128) * (pl[j] as u128));
            }
            add_u128(&mut neg_hi, &mut neg_lo, rl_t as u128);
            if prev_carry_val >= 0 {
                add_u128(&mut pos_hi, &mut pos_lo, prev_carry_val as u128);
            } else {
                add_u128(&mut neg_hi, &mut neg_lo, prev_carry_val.unsigned_abs());
            }

            // S_t = (pos - neg); compute exact signed quotient by 2^64.
            let carry_t: i128 = if (pos_hi, pos_lo) >= (neg_hi, neg_lo) {
                let (dlo, borrow) = pos_lo.overflowing_sub(neg_lo);
                let dhi = pos_hi - neg_hi - (borrow as u128);
                debug_assert_eq!(dlo as u64, 0, "limb {t} sum not divisible by 2^64");
                ((dhi << 64) | (dlo >> 64)) as i128
            } else {
                let (dlo, borrow) = neg_lo.overflowing_sub(pos_lo);
                let dhi = neg_hi - pos_hi - (borrow as u128);
                debug_assert_eq!(dlo as u64, 0, "limb {t} sum not divisible by 2^64");
                -(((dhi << 64) | (dlo >> 64)) as i128)
            };

            let biased_u128 = (carry_t + carry_bias) as u128;
            debug_assert!(biased_u128 < (1u128 << CARRY_BITS));
            let carry_bits: Vec<BitVar> = (0..CARRY_BITS)
                .map(|bit| b.alloc_bit(((biased_u128 >> bit) & 1) == 1))
                .collect();

            // Build Praxis Gate for limb t:
            // ∑_{i+j=t} x_i * y_j = ∑_{i+j=t} k_i * p_j + r_t - carry_{t-1} + carry_t * 2^64
            let mut g = Gate::empty();
            for i in 0..=t {
                let j = t - i;
                g.add_product(x.limb_form(i), y.limb_form(j));
            }
            // Linear RHS:
            for (i, ki_bits) in k_limbs.iter().enumerate().take(t + 1) {
                let j = t - i;
                let pj = Fr::from(pl[j]);
                for (w, c) in limb_form_vec(ki_bits) {
                    g.linear.push((w, c * pj));
                }
            }
            g.linear.extend(r_var.limb_form(t));

            // - carry_{t-1} = -(prev_biased - carry_bias) = carry_bias - prev_biased
            if let Some(ref prev_bits) = prev_carry_bits {
                g.linear.push((0, carry_bias_fr));
                for (w, c) in limb_form_vec(prev_bits) {
                    g.linear.push((w, -c));
                }
            }

            // + carry_t * 2^64 = (carry_biased - carry_bias) * 2^64
            g.linear.push((0, -(carry_bias_fr * two_64_fr)));
            for (w, c) in limb_form_vec(&carry_bits) {
                g.linear.push((w, c * two_64_fr));
            }

            b.push_gate(g);
            prev_carry_val = carry_t;
            prev_carry_bits = Some(carry_bits);
        }

        // Gate 5: exact mod q check: x(mod q) * y(mod q) = k(mod q) * p(mod q) + r(mod q)
        let mut g_mod_q = Gate::empty();
        g_mod_q.add_product(x.full_form(), y.full_form());
        let p_mod_q = bn254_p_mod_q();
        for (w, c) in k_full_form() {
            g_mod_q.linear.push((w, c * p_mod_q));
        }
        g_mod_q.linear.extend(r_var.full_form());
        b.push_gate(g_mod_q);

        r_var
    }

    pub fn square(b: &mut BooleanRelationBuilder, x: &Self) -> Self {
        Self::mul(b, x, x)
    }
}

/// A BN254 `Fq2 = Fq[u] / (u^2 + 1)` variable (`c0 + c1 * u`).
#[derive(Clone, Debug)]
pub struct NonNativeFq2Var {
    pub c0: NonNativeFqVar,
    pub c1: NonNativeFqVar,
    pub value: Fq2,
}

impl NonNativeFq2Var {
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fq2) -> Self {
        Self {
            c0: NonNativeFqVar::alloc(b, val.c0),
            c1: NonNativeFqVar::alloc(b, val.c1),
            value: val,
        }
    }

    pub fn add(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        Self {
            c0: NonNativeFqVar::add(b, &x.c0, &y.c0),
            c1: NonNativeFqVar::add(b, &x.c1, &y.c1),
            value: x.value + y.value,
        }
    }

    pub fn sub(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        Self {
            c0: NonNativeFqVar::sub(b, &x.c0, &y.c0),
            c1: NonNativeFqVar::sub(b, &x.c1, &y.c1),
            value: x.value - y.value,
        }
    }

    /// Karatsuba multiplication in `Fq2` (3 `Fq` muls instead of 4).
    pub fn mul(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        let v0 = NonNativeFqVar::mul(b, &x.c0, &y.c0);
        let v1 = NonNativeFqVar::mul(b, &x.c1, &y.c1);
        let c0 = NonNativeFqVar::sub(b, &v0, &v1);

        let x_sum = NonNativeFqVar::add(b, &x.c0, &x.c1);
        let y_sum = NonNativeFqVar::add(b, &y.c0, &y.c1);
        let xy = NonNativeFqVar::mul(b, &x_sum, &y_sum);
        let v0_plus_v1 = NonNativeFqVar::add(b, &v0, &v1);
        let c1 = NonNativeFqVar::sub(b, &xy, &v0_plus_v1);

        Self {
            c0,
            c1,
            value: x.value * y.value,
        }
    }

    pub fn square(b: &mut BooleanRelationBuilder, x: &Self) -> Self {
        Self::mul(b, x, x)
    }

    pub fn enforce_eq(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) {
        NonNativeFqVar::enforce_eq(b, &x.c0, &y.c0);
        NonNativeFqVar::enforce_eq(b, &x.c1, &y.c1);
    }
}

/// Affine BN254 `G1` point variable `(x, y)` in `Fq x Fq`.
#[derive(Clone, Debug)]
pub struct Bn254G1Var {
    pub x: NonNativeFqVar,
    pub y: NonNativeFqVar,
    pub value: G1Affine,
}

impl Bn254G1Var {
    /// Allocate an affine BN254 `G1` point and enforce `y^2 == x^3 + 3 (mod p)`.
    pub fn alloc_and_check_on_curve(b: &mut BooleanRelationBuilder, pt: G1Affine) -> Self {
        assert!(!pt.is_zero(), "affine point must be non-identity");
        let x = NonNativeFqVar::alloc(b, pt.x);
        let y = NonNativeFqVar::alloc(b, pt.y);

        let x2 = NonNativeFqVar::square(b, &x);
        let x3 = NonNativeFqVar::mul(b, &x2, &x);
        let three = NonNativeFqVar::alloc(b, Fq::from(3u64));
        three.enforce_const(b, Fq::from(3u64));
        let rhs = NonNativeFqVar::add(b, &x3, &three);
        let y2 = NonNativeFqVar::square(b, &y);
        NonNativeFqVar::enforce_eq(b, &y2, &rhs);

        Self { x, y, value: pt }
    }
}

/// Affine BN254 `G2` point variable `(x, y)` in `Fq2 x Fq2`.
#[derive(Clone, Debug)]
pub struct Bn254G2Var {
    pub x: NonNativeFq2Var,
    pub y: NonNativeFq2Var,
    pub value: G2Affine,
}

impl Bn254G2Var {
    /// Allocate an affine BN254 `G2` point and enforce `y^2 == x^3 + b_G2` over `Fq2`,
    /// where `b_G2 = 3 / (9 + u)`.
    pub fn alloc_and_check_on_curve(b: &mut BooleanRelationBuilder, pt: G2Affine) -> Self {
        assert!(!pt.is_zero(), "affine G2 point must be non-identity");
        let x = NonNativeFq2Var::alloc(b, pt.x);
        let y = NonNativeFq2Var::alloc(b, pt.y);

        // BN254 twist coefficient b' = 3 / (9 + u)
        let b_twist = Fq2::new(Fq::from(3u64), Fq::zero())
            * Fq2::new(Fq::from(9u64), Fq::one()).inverse().unwrap();
        let b_var = NonNativeFq2Var::alloc(b, b_twist);
        b_var.c0.enforce_const(b, b_twist.c0);
        b_var.c1.enforce_const(b, b_twist.c1);

        let x2 = NonNativeFq2Var::square(b, &x);
        let x3 = NonNativeFq2Var::mul(b, &x2, &x);
        let rhs = NonNativeFq2Var::add(b, &x3, &b_var);
        let y2 = NonNativeFq2Var::square(b, &y);
        NonNativeFq2Var::enforce_eq(b, &y2, &rhs);

        Self { x, y, value: pt }
    }
}

/// Compilation summary for a BN254 Groth16 proof verifier relation against `Params::main_bn254()`.
#[derive(Clone, Debug)]
pub struct Groth16RelationSummary {
    pub num_vars: usize,
    pub num_gates: usize,
    pub fits_main_params: bool,
}

/// Compile the BN254 Groth16 proof structural & curve-membership checks (`A ∈ G1`, `B ∈ G2`, `C ∈ G1`)
/// for an `IronwoodGroth16Package` into a Praxis `Relation<Fr>`.
///
/// This is the front half of the full Groth16 verifier circuit (which then feeds `(A, B, C)` into
/// the BN254 Miller loop + final exponentiation pairing equation `e(A, B) == e(alpha, beta) * e(L, gamma) * e(C, delta)`).
pub fn compile_groth16_proof_curve_checks(
    pkg: &IronwoodGroth16Package,
    params: &Params,
) -> Result<(Relation<Fr>, Vec<Fr>, Groth16RelationSummary)> {
    let mut b = BooleanRelationBuilder::new();
    let _a = Bn254G1Var::alloc_and_check_on_curve(&mut b, pkg.proof.a);
    let _b_pt = Bn254G2Var::alloc_and_check_on_curve(&mut b, pkg.proof.b);
    let _c = Bn254G1Var::alloc_and_check_on_curve(&mut b, pkg.proof.c);

    let main = Params::main_bn254();
    let summary = Groth16RelationSummary {
        num_vars: b.num_vars(),
        num_gates: b.num_gates(),
        fits_main_params: b.num_vars() <= main.n_vars && b.num_gates() <= main.gates_max,
    };

    let (rel, witness) = b.build(params)?;
    Ok((rel, witness, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_bridge::prove_ironwood_action_groth16;
    use crate::types::IronwoodActionPublic;
    use group::Group;
    use pasta_curves::pallas;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn non_native_bn254_fq_mul_and_add_satisfy_praxis_relation() {
        let mut b = BooleanRelationBuilder::new();
        let a_val = Fq::from(0xDEAD_BEEF_CAFE_BABEu64) * Fq::from(0x1234_5678_9ABC_DEF1u64);
        let b_val = Fq::from(0xFFFF_FFFF_FFFF_FF01u64).square();

        let a = NonNativeFqVar::alloc(&mut b, a_val);
        let y = NonNativeFqVar::alloc(&mut b, b_val);
        let prod = NonNativeFqVar::mul(&mut b, &a, &y);
        let sum = NonNativeFqVar::add(&mut b, &prod, &a);
        sum.enforce_const(&mut b, a_val * b_val + a_val);

        let params = Params::for_bn254_circuit(
            b.num_vars(),
            b.num_gates().next_multiple_of(2),
            8,
            8,
            2,
            2,
            2,
            2,
            2,
            5,
        )
        .unwrap();
        let (rel, witness) = b.build(&params).unwrap();
        assert!(rel.is_witness(&witness));

        // Flipping one bit in the product must break satisfaction
        let mut bad = witness.clone();
        bad[prod.limbs[0][0].0] = Fr::one() - bad[prod.limbs[0][0].0];
        assert!(!rel.is_witness(&bad));
    }

    #[test]
    fn groth16_proof_curve_checks_compile_inside_params_main_budget() {
        let mut rng = StdRng::seed_from_u64(0x2026_6300);
        let g = pallas::Point::generator();
        let action_pub = IronwoodActionPublic {
            rt: pallas::Base::from(11u64),
            cv_net: g * pallas::Scalar::from(22u64),
            nf_old: pallas::Base::from(33u64),
            rk: g * pallas::Scalar::from(44u64),
            cm_x: pallas::Base::from(55u64),
            enable_spends: true,
            enable_outputs: true,
        };
        let nk = pallas::Base::from(77u64);
        let rho = pallas::Base::from(88u64);
        let rseed = pallas::Base::from(99u64);
        let (_pk, pkg) =
            prove_ironwood_action_groth16(action_pub, 100_000, &nk, &rho, &rseed, &mut rng)
                .unwrap();
        assert!(pkg.verify().unwrap());

        // Compile A, B, C on-curve checks into a Praxis Relation and verify satisfaction!
        let mut probe = BooleanRelationBuilder::new();
        let _ = Bn254G1Var::alloc_and_check_on_curve(&mut probe, pkg.proof.a);
        let _ = Bn254G2Var::alloc_and_check_on_curve(&mut probe, pkg.proof.b);
        let _ = Bn254G1Var::alloc_and_check_on_curve(&mut probe, pkg.proof.c);

        let params = Params::for_bn254_circuit(
            probe.num_vars(),
            probe.num_gates().next_multiple_of(2),
            8,
            8,
            2,
            2,
            2,
            4,
            2,
            5,
        )
        .unwrap();

        let (rel, wit, summary) = compile_groth16_proof_curve_checks(&pkg, &params).unwrap();
        assert!(summary.fits_main_params);
        assert!(rel.is_witness(&wit));
    }
}
