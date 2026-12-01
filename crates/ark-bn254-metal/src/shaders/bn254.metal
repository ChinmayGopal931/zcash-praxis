#include <metal_stdlib>
using namespace metal;

// BN254 base field Fq parameters (little-endian 4 x 64-bit limbs)
// p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
constant ulong FQ_P[4] = {
    0x3c208c16d87cfd47ul,
    0x97816a916871ca8dul,
    0xb85045b68181585dul,
    0x30644e72e131a029ul
};

// R = 2^256 mod p (Montgomery representation of 1)
constant ulong FQ_ONE[4] = {
    0xd35d438dc58f0d9dul,
    0x0a78eb28f5c70b3dul,
    0x666ea36f7879462cul,
    0x0e0a77c19a07df2ful
};

// -p^{-1} mod 2^64
constant ulong FQ_INV = 0x87d20782e4866389ul;

struct GpuU256 {
    ulong limbs[4];
};

struct GpuFq2 {
    GpuU256 c0;
    GpuU256 c1;
};

struct GpuFq6 {
    GpuFq2 c0;
    GpuFq2 c1;
    GpuFq2 c2;
};

struct GpuFq12 {
    GpuFq6 c0;
    GpuFq6 c1;
};

struct GpuG1Affine {
    GpuU256 x;
    GpuU256 y;
    uint infinity;
    uint _pad;
};

struct GpuG1Proj {
    GpuU256 x;
    GpuU256 y;
    GpuU256 z;
};

struct GpuG2Affine {
    GpuFq2 x;
    GpuFq2 y;
    uint infinity;
    uint _pad;
};

struct GpuG2Proj {
    GpuFq2 x;
    GpuFq2 y;
    GpuFq2 z;
};

struct GpuKangarooParams {
    ulong dp_mask;
    uint n_walkers;
    uint steps_per_dispatch;
    uint max_dps;
    uint _pad;
};

struct GpuKangarooWalker {
    GpuFq12 pt;
    ulong dist_lo;
    ulong dist_hi;
    uint is_tame;
    uint walker_id;
};

struct GpuKangarooJump {
    GpuFq12 pt;
    ulong dist_lo;
    ulong dist_hi;
};

struct GpuKangarooDp {
    GpuFq12 pt;
    ulong tag;
    ulong dist_lo;
    ulong dist_hi;
    uint is_tame;
    uint walker_id;
};

// ============================================================================
// Fq (254-bit prime field, Montgomery form)
// ============================================================================

inline GpuU256 fq_zero() {
    GpuU256 z;
    z.limbs[0] = 0ul;
    z.limbs[1] = 0ul;
    z.limbs[2] = 0ul;
    z.limbs[3] = 0ul;
    return z;
}

inline GpuU256 fq_one() {
    GpuU256 o;
    o.limbs[0] = FQ_ONE[0];
    o.limbs[1] = FQ_ONE[1];
    o.limbs[2] = FQ_ONE[2];
    o.limbs[3] = FQ_ONE[3];
    return o;
}

inline bool fq_is_zero(GpuU256 a) {
    return (a.limbs[0] | a.limbs[1] | a.limbs[2] | a.limbs[3]) == 0ul;
}

inline bool fq_eq(GpuU256 a, GpuU256 b) {
    return ((a.limbs[0] ^ b.limbs[0]) |
            (a.limbs[1] ^ b.limbs[1]) |
            (a.limbs[2] ^ b.limbs[2]) |
            (a.limbs[3] ^ b.limbs[3])) == 0ul;
}

inline GpuU256 fq_reduce_once(GpuU256 a) {
    GpuU256 d;
    ulong borrow = 0ul;
    for (uint i = 0u; i < 4u; ++i) {
        ulong ai = a.limbs[i];
        ulong pi = FQ_P[i];
        ulong tmp = ai - pi;
        ulong b1 = (ai < pi) ? 1ul : 0ul;
        ulong res = tmp - borrow;
        ulong b2 = (tmp < borrow) ? 1ul : 0ul;
        d.limbs[i] = res;
        borrow = b1 + b2;
    }
    return (borrow == 0ul) ? d : a;
}

inline GpuU256 fq_add(GpuU256 a, GpuU256 b) {
    GpuU256 s;
    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; ++i) {
        ulong ai = a.limbs[i];
        ulong bi = b.limbs[i];
        ulong s1 = ai + bi;
        ulong c1 = (s1 < ai) ? 1ul : 0ul;
        ulong res = s1 + carry;
        ulong c2 = (res < s1) ? 1ul : 0ul;
        s.limbs[i] = res;
        carry = c1 + c2;
    }
    return fq_reduce_once(s);
}

inline GpuU256 fq_sub(GpuU256 a, GpuU256 b) {
    GpuU256 d;
    ulong borrow = 0ul;
    for (uint i = 0u; i < 4u; ++i) {
        ulong ai = a.limbs[i];
        ulong bi = b.limbs[i];
        ulong tmp = ai - bi;
        ulong b1 = (ai < bi) ? 1ul : 0ul;
        ulong res = tmp - borrow;
        ulong b2 = (tmp < borrow) ? 1ul : 0ul;
        d.limbs[i] = res;
        borrow = b1 + b2;
    }
    if (borrow != 0ul) {
        ulong carry = 0ul;
        for (uint i = 0u; i < 4u; ++i) {
            ulong di = d.limbs[i];
            ulong pi = FQ_P[i];
            ulong s1 = di + pi;
            ulong c1 = (s1 < di) ? 1ul : 0ul;
            ulong res = s1 + carry;
            ulong c2 = (res < s1) ? 1ul : 0ul;
            d.limbs[i] = res;
            carry = c1 + c2;
        }
    }
    return d;
}

inline GpuU256 fq_neg(GpuU256 a) {
    if (fq_is_zero(a)) {
        return a;
    }
    GpuU256 d;
    ulong borrow = 0ul;
    for (uint i = 0u; i < 4u; ++i) {
        ulong pi = FQ_P[i];
        ulong ai = a.limbs[i];
        ulong tmp = pi - ai;
        ulong b1 = (pi < ai) ? 1ul : 0ul;
        ulong res = tmp - borrow;
        ulong b2 = (tmp < borrow) ? 1ul : 0ul;
        d.limbs[i] = res;
        borrow = b1 + b2;
    }
    return d;
}

inline GpuU256 fq_dbl(GpuU256 a) {
    return fq_add(a, a);
}

inline ulong mac(ulong a, ulong b, ulong c, thread ulong& carry) {
    ulong p_lo = b * c;
    ulong p_hi = mulhi(b, c);
    ulong s1 = p_lo + a;
    ulong c1 = (s1 < p_lo) ? 1ul : 0ul;
    ulong lo = s1 + carry;
    ulong c2 = (lo < s1) ? 1ul : 0ul;
    carry = p_hi + c1 + c2;
    return lo;
}

inline GpuU256 fq_mont_mul(GpuU256 a, GpuU256 b) {
    ulong t[4] = {0ul, 0ul, 0ul, 0ul};
    for (uint i = 0u; i < 4u; ++i) {
        ulong bi = b.limbs[i];
        ulong carry = 0ul;
        for (uint j = 0u; j < 4u; ++j) {
            t[j] = mac(t[j], a.limbs[j], bi, carry);
        }
        ulong m = t[0] * FQ_INV;
        ulong carry2 = 0ul;
        (void)mac(t[0], m, FQ_P[0], carry2);
        for (uint j = 1u; j < 4u; ++j) {
            t[j - 1] = mac(t[j], m, FQ_P[j], carry2);
        }
        t[3] = carry + carry2;
    }
    GpuU256 out;
    out.limbs[0] = t[0];
    out.limbs[1] = t[1];
    out.limbs[2] = t[2];
    out.limbs[3] = t[3];
    return fq_reduce_once(out);
}

inline GpuU256 fq_mont_sqr(GpuU256 a) {
    return fq_mont_mul(a, a);
}

// ============================================================================
// Fq2 = Fq[u] / (u^2 + 1), NONRESIDUE = -1
// ============================================================================

inline GpuFq2 fq2_zero() {
    GpuFq2 z;
    z.c0 = fq_zero();
    z.c1 = fq_zero();
    return z;
}

inline GpuFq2 fq2_one() {
    GpuFq2 o;
    o.c0 = fq_one();
    o.c1 = fq_zero();
    return o;
}

inline bool fq2_is_zero(GpuFq2 a) {
    return fq_is_zero(a.c0) && fq_is_zero(a.c1);
}

inline bool fq2_eq(GpuFq2 a, GpuFq2 b) {
    return fq_eq(a.c0, b.c0) && fq_eq(a.c1, b.c1);
}

inline GpuFq2 fq2_add(GpuFq2 a, GpuFq2 b) {
    GpuFq2 r;
    r.c0 = fq_add(a.c0, b.c0);
    r.c1 = fq_add(a.c1, b.c1);
    return r;
}

inline GpuFq2 fq2_sub(GpuFq2 a, GpuFq2 b) {
    GpuFq2 r;
    r.c0 = fq_sub(a.c0, b.c0);
    r.c1 = fq_sub(a.c1, b.c1);
    return r;
}

inline GpuFq2 fq2_neg(GpuFq2 a) {
    GpuFq2 r;
    r.c0 = fq_neg(a.c0);
    r.c1 = fq_neg(a.c1);
    return r;
}

inline GpuFq2 fq2_dbl(GpuFq2 a) {
    GpuFq2 r;
    r.c0 = fq_dbl(a.c0);
    r.c1 = fq_dbl(a.c1);
    return r;
}

inline GpuFq2 fq2_mul(GpuFq2 a, GpuFq2 b) {
    GpuU256 v0 = fq_mont_mul(a.c0, b.c0);
    GpuU256 v1 = fq_mont_mul(a.c1, b.c1);
    GpuU256 sa = fq_add(a.c0, a.c1);
    GpuU256 sb = fq_add(b.c0, b.c1);
    GpuU256 s = fq_mont_mul(sa, sb);
    GpuFq2 r;
    r.c0 = fq_sub(v0, v1);
    r.c1 = fq_sub(fq_sub(s, v0), v1);
    return r;
}

inline GpuFq2 fq2_sqr(GpuFq2 a) {
    GpuU256 ab = fq_mont_mul(a.c0, a.c1);
    GpuU256 sum = fq_add(a.c0, a.c1);
    GpuU256 diff = fq_sub(a.c0, a.c1);
    GpuFq2 r;
    r.c0 = fq_mont_mul(sum, diff);
    r.c1 = fq_dbl(ab);
    return r;
}

// Multiply Fq2 by Fq6 nonresidue (9 + u): (9*c0 - c1) + u*(9*c1 + c0)
inline GpuFq2 fq2_mul_by_nonresidue(GpuFq2 a) {
    GpuFq2 f = fq2_dbl(fq2_dbl(fq2_dbl(a))); // 8*a
    GpuFq2 r;
    r.c0 = fq_sub(fq_add(f.c0, a.c0), a.c1);
    r.c1 = fq_add(fq_add(f.c1, a.c1), a.c0);
    return r;
}

// ============================================================================
// Fq6 = Fq2[v] / (v^3 - (9 + u)) & Fq12 = Fq6[w] / (w^2 - v)
// ============================================================================

inline GpuFq6 fq6_add(GpuFq6 a, GpuFq6 b) {
    GpuFq6 r;
    r.c0 = fq2_add(a.c0, b.c0);
    r.c1 = fq2_add(a.c1, b.c1);
    r.c2 = fq2_add(a.c2, b.c2);
    return r;
}

inline GpuFq6 fq6_sub(GpuFq6 a, GpuFq6 b) {
    GpuFq6 r;
    r.c0 = fq2_sub(a.c0, b.c0);
    r.c1 = fq2_sub(a.c1, b.c1);
    r.c2 = fq2_sub(a.c2, b.c2);
    return r;
}

inline GpuFq6 fq6_mul(GpuFq6 d_e_f, GpuFq6 a_b_c) {
    GpuFq2 d = d_e_f.c0;
    GpuFq2 e = d_e_f.c1;
    GpuFq2 f = d_e_f.c2;

    GpuFq2 a = a_b_c.c0;
    GpuFq2 b = a_b_c.c1;
    GpuFq2 c = a_b_c.c2;

    GpuFq2 ad = fq2_mul(d, a);
    GpuFq2 be = fq2_mul(e, b);
    GpuFq2 cf = fq2_mul(f, c);

    GpuFq2 x = fq2_sub(fq2_sub(fq2_mul(fq2_add(e, f), fq2_add(b, c)), be), cf);
    GpuFq2 y = fq2_sub(fq2_sub(fq2_mul(fq2_add(d, e), fq2_add(a, b)), ad), be);
    GpuFq2 z = fq2_sub(fq2_add(fq2_sub(fq2_mul(fq2_add(d, f), fq2_add(a, c)), ad), be), cf);

    GpuFq6 r;
    r.c0 = fq2_add(ad, fq2_mul_by_nonresidue(x));
    r.c1 = fq2_add(y, fq2_mul_by_nonresidue(cf));
    r.c2 = z;
    return r;
}

inline GpuFq6 fq6_mul_by_nonresidue(GpuFq6 fe) {
    GpuFq6 r;
    r.c0 = fq2_mul_by_nonresidue(fe.c2);
    r.c1 = fe.c0;
    r.c2 = fe.c1;
    return r;
}

inline GpuFq12 fq12_mul(GpuFq12 a, GpuFq12 b) {
    GpuFq6 v0 = fq6_mul(a.c0, b.c0);
    GpuFq6 v1 = fq6_mul(a.c1, b.c1);
    GpuFq6 sum_a = fq6_add(a.c0, a.c1);
    GpuFq6 sum_b = fq6_add(b.c0, b.c1);
    GpuFq12 r;
    r.c1 = fq6_sub(fq6_sub(fq6_mul(sum_a, sum_b), v0), v1);
    r.c0 = fq6_add(v0, fq6_mul_by_nonresidue(v1));
    return r;
}

// ============================================================================
// G1 & G2 Jacobian Arithmetic (COEFF_A = 0, dbl-2009-l & madd-2007-bl)
// ============================================================================

inline GpuG1Proj g1_proj_zero() {
    GpuG1Proj z;
    z.x = fq_one();
    z.y = fq_one();
    z.z = fq_zero();
    return z;
}

inline GpuG1Proj g1_double(GpuG1Proj p) {
    if (fq_is_zero(p.z)) {
        return p;
    }
    GpuU256 a = fq_mont_sqr(p.x);
    GpuU256 b = fq_mont_sqr(p.y);
    GpuU256 c = fq_mont_sqr(b);

    GpuU256 d = fq_dbl(fq_dbl(fq_mont_mul(p.x, b)));
    GpuU256 e = fq_add(a, fq_dbl(a));

    GpuU256 z3 = fq_dbl(fq_mont_mul(p.z, p.y));
    GpuU256 x3 = fq_sub(fq_mont_sqr(e), fq_dbl(d));
    GpuU256 c8 = fq_dbl(fq_dbl(fq_dbl(c)));
    GpuU256 y3 = fq_sub(fq_mont_mul(e, fq_sub(d, x3)), c8);

    GpuG1Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG1Proj g1_madd(GpuG1Proj acc, GpuG1Affine other) {
    if (other.infinity != 0u) {
        return acc;
    }
    if (fq_is_zero(acc.z)) {
        GpuG1Proj out;
        out.x = other.x;
        out.y = other.y;
        out.z = fq_one();
        return out;
    }
    GpuU256 z1z1 = fq_mont_sqr(acc.z);
    GpuU256 u2 = fq_mont_mul(other.x, z1z1);
    GpuU256 s2 = fq_mont_mul(fq_mont_mul(acc.z, other.y), z1z1);

    if (fq_eq(acc.x, u2)) {
        if (fq_eq(acc.y, s2)) {
            return g1_double(acc);
        } else {
            return g1_proj_zero();
        }
    }

    GpuU256 h = fq_sub(u2, acc.x);
    GpuU256 hh = fq_mont_sqr(h);
    GpuU256 i = fq_dbl(fq_dbl(hh));
    GpuU256 j = fq_neg(fq_mont_mul(h, i));
    GpuU256 r = fq_dbl(fq_sub(s2, acc.y));
    GpuU256 v = fq_mont_mul(acc.x, i);

    GpuU256 x3 = fq_sub(fq_add(fq_mont_sqr(r), j), fq_dbl(v));
    GpuU256 y3 = fq_add(fq_mont_mul(r, fq_sub(v, x3)), fq_mont_mul(fq_dbl(acc.y), j));
    GpuU256 z3 = fq_dbl(fq_mont_mul(acc.z, h));

    GpuG1Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG2Proj g2_proj_zero() {
    GpuG2Proj z;
    z.x = fq2_one();
    z.y = fq2_one();
    z.z = fq2_zero();
    return z;
}

inline GpuG2Proj g2_double(GpuG2Proj p) {
    if (fq2_is_zero(p.z)) {
        return p;
    }
    GpuFq2 a = fq2_sqr(p.x);
    GpuFq2 b = fq2_sqr(p.y);
    GpuFq2 c = fq2_sqr(b);

    GpuFq2 d = fq2_dbl(fq2_dbl(fq2_mul(p.x, b)));
    GpuFq2 e = fq2_add(a, fq2_dbl(a));

    GpuFq2 z3 = fq2_dbl(fq2_mul(p.z, p.y));
    GpuFq2 x3 = fq2_sub(fq2_sqr(e), fq2_dbl(d));
    GpuFq2 c8 = fq2_dbl(fq2_dbl(fq2_dbl(c)));
    GpuFq2 y3 = fq2_sub(fq2_mul(e, fq2_sub(d, x3)), c8);

    GpuG2Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG2Proj g2_madd(GpuG2Proj acc, GpuG2Affine other) {
    if (other.infinity != 0u) {
        return acc;
    }
    if (fq2_is_zero(acc.z)) {
        GpuG2Proj out;
        out.x = other.x;
        out.y = other.y;
        out.z = fq2_one();
        return out;
    }
    GpuFq2 z1z1 = fq2_sqr(acc.z);
    GpuFq2 u2 = fq2_mul(other.x, z1z1);
    GpuFq2 s2 = fq2_mul(fq2_mul(acc.z, other.y), z1z1);

    if (fq2_eq(acc.x, u2)) {
        if (fq2_eq(acc.y, s2)) {
            return g2_double(acc);
        } else {
            return g2_proj_zero();
        }
    }

    GpuFq2 h = fq2_sub(u2, acc.x);
    GpuFq2 hh = fq2_sqr(h);
    GpuFq2 i = fq2_dbl(fq2_dbl(hh));
    GpuFq2 j = fq2_neg(fq2_mul(h, i));
    GpuFq2 r = fq2_dbl(fq2_sub(s2, acc.y));
    GpuFq2 v = fq2_mul(acc.x, i);

    GpuFq2 x3 = fq2_sub(fq2_add(fq2_sqr(r), j), fq2_dbl(v));
    GpuFq2 y3 = fq2_add(fq2_mul(r, fq2_sub(v, x3)), fq2_mul(fq2_dbl(acc.y), j));
    GpuFq2 z3 = fq2_dbl(fq2_mul(acc.z, h));

    GpuG2Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

// ============================================================================
// Batch Fq & Fq2 Compute Kernels
// ============================================================================

kernel void fq_add_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_add(a[gid], b[gid]);
}

kernel void fq_sub_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_sub(a[gid], b[gid]);
}

kernel void fq_mul_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_mont_mul(a[gid], b[gid]);
}

kernel void fq_sqr_batch(
    device const GpuU256* a [[buffer(0)]],
    device GpuU256* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_mont_sqr(a[gid]);
}

kernel void fq2_add_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_add(a[gid], b[gid]);
}

kernel void fq2_sub_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_sub(a[gid], b[gid]);
}

kernel void fq2_mul_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_mul(a[gid], b[gid]);
}

kernel void fq2_sqr_batch(
    device const GpuFq2* a [[buffer(0)]],
    device GpuFq2* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_sqr(a[gid]);
}

// ============================================================================
// 10-bit Signed Booth Batch Encoding Kernels (G1 & G2)
// ============================================================================

kernel void batch_enc1_proj(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device GpuG1Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG1Proj acc = g1_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 26u; ++i) {
        uint bit = i * 10u;
        uint limb_idx = bit / 64u;
        uint bit_in_limb = bit % 64u;
        ulong lo = s.limbs[limb_idx] >> bit_in_limb;
        ulong hi = (bit_in_limb + 10u > 64u && limb_idx < 3u)
            ? (s.limbs[limb_idx + 1u] << (64u - bit_in_limb))
            : 0ul;
        uint u_i = uint((lo | hi) & 1023ul);
        uint val = u_i + carry;
        if (val > 512u) {
            uint mag = 1024u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG1Affine pt = table[i * 512u + (mag - 1u)];
                pt.y = fq_neg(pt.y);
                acc = g1_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG1Affine pt = table[i * 512u + (val - 1u)];
                acc = g1_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

kernel void batch_enc2_proj(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG2Affine* table [[buffer(1)]],
    device GpuG2Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG2Proj acc = g2_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 26u; ++i) {
        uint bit = i * 10u;
        uint limb_idx = bit / 64u;
        uint bit_in_limb = bit % 64u;
        ulong lo = s.limbs[limb_idx] >> bit_in_limb;
        ulong hi = (bit_in_limb + 10u > 64u && limb_idx < 3u)
            ? (s.limbs[limb_idx + 1u] << (64u - bit_in_limb))
            : 0ul;
        uint u_i = uint((lo | hi) & 1023ul);
        uint val = u_i + carry;
        if (val > 512u) {
            uint mag = 1024u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG2Affine pt = table[i * 512u + (mag - 1u)];
                pt.y = fq2_neg(pt.y);
                acc = g2_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG2Affine pt = table[i * 512u + (val - 1u)];
                acc = g2_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

// ============================================================================
// Parallel Fq12 Pollard's Kangaroo Kernel
// ============================================================================

inline ulong splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31u);
}

kernel void kangaroo_step(
    device GpuKangarooWalker* walkers [[buffer(0)]],
    device const GpuKangarooJump* jumps [[buffer(1)]],
    device GpuKangarooDp* dps [[buffer(2)]],
    device atomic_uint* dp_count [[buffer(3)]],
    constant GpuKangarooParams& params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n_walkers) return;
    GpuKangarooWalker w = walkers[gid];
    for (uint step = 0u; step < params.steps_per_dispatch; ++step) {
        ulong fp = splitmix64(w.pt.c0.c0.c0.limbs[0]);
        if ((fp & params.dp_mask) == 0ul) {
            uint slot = atomic_fetch_add_explicit(dp_count, 1u, memory_order_relaxed);
            if (slot < params.max_dps) {
                GpuKangarooDp rec;
                rec.pt = w.pt;
                rec.tag = fp;
                rec.dist_lo = w.dist_lo;
                rec.dist_hi = w.dist_hi;
                rec.is_tame = w.is_tame;
                rec.walker_id = w.walker_id;
                dps[slot] = rec;
            }
        }
        uint j = uint((fp >> 32u) & 31ul);
        GpuKangarooJump jmp = jumps[j];
        w.pt = fq12_mul(w.pt, jmp.pt);
        ulong new_lo = w.dist_lo + jmp.dist_lo;
        ulong carry = (new_lo < w.dist_lo) ? 1ul : 0ul;
        ulong new_hi = w.dist_hi + jmp.dist_hi + carry;
        if (new_hi < w.dist_hi || (carry != 0ul && new_hi == w.dist_hi)) {
            w.dist_lo = 0xfffffffffffffffful;
            w.dist_hi = 0xfffffffffffffffful;
        } else {
            w.dist_lo = new_lo;
            w.dist_hi = new_hi;
        }
    }
    walkers[gid] = w;
}
