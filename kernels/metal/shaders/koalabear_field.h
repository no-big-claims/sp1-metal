// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/sp1-metal-probes/src/shaders.metal (lines 1-237).
#pragma once
#include <metal_stdlib>
using namespace metal;

// KoalaBear base field, Montgomery form with R = 2^32, mirroring p3-koala-bear
// (p3-koala-bear-0.4.3-succinct/src/koala_bear.rs). All arithmetic stays in
// 32-bit integer lanes: Apple GPUs emulate 64-bit integer ops.
constant uint KB_P = 0x7f000001u;
// P^-1 mod 2^32 (p3's borrow-free convention: MU = P^-1, not -P^-1).
constant uint KB_MU = 0x81000001u;
// monty(3): the binomial-extension constant W for x^4 - 3.
constant uint KB_W_MONTY = 0x05fffffau;

// Montgomery reduction of the 64-bit value (hi, lo), valid for hi < P.
// Since t = lo * P^-1 mod 2^32, the low limb of t*P equals lo exactly, so the
// subtraction only involves the high limbs.
inline uint kb_redc(uint hi, uint lo) {
    uint t = lo * KB_MU;
    uint u = mulhi(t, KB_P);
    uint r = hi - u;
    return (hi < u) ? (r + KB_P) : r;
}

inline uint kb_mul(uint a, uint b) {
    return kb_redc(mulhi(a, b), a * b);
}

inline uint kb_add(uint a, uint b) {
    uint s = a + b;
    return (s >= KB_P) ? (s - KB_P) : s;
}

inline uint kb_sub(uint a, uint b) {
    return (a >= b) ? (a - b) : (a + (KB_P - b));
}

inline uint kb_neg(uint a) {
    return (a == 0u) ? 0u : (KB_P - a);
}

inline uint kb_double(uint a) {
    return kb_add(a, a);
}

inline uint kb_cube(uint x) {
    return kb_mul(kb_mul(x, x), x);
}

// Degree-4 binomial extension over x^4 = 3; uint4 lanes are the coefficients
// (c0, c1, c2, c3) in Montgomery form, matching p3's BinomialExtensionField.
inline uint4 ext_add(uint4 a, uint4 b) {
    return uint4(kb_add(a.x, b.x), kb_add(a.y, b.y), kb_add(a.z, b.z), kb_add(a.w, b.w));
}

inline uint4 ext_sub(uint4 a, uint4 b) {
    return uint4(kb_sub(a.x, b.x), kb_sub(a.y, b.y), kb_sub(a.z, b.z), kb_sub(a.w, b.w));
}

inline uint4 ext_mul_base(uint4 a, uint b) {
    return uint4(kb_mul(a.x, b), kb_mul(a.y, b), kb_mul(a.z, b), kb_mul(a.w, b));
}

inline uint4 ext_mul(uint4 a, uint4 b) {
    uint c0 = kb_add(
        kb_mul(a.x, b.x),
        kb_mul(KB_W_MONTY, kb_add(kb_add(kb_mul(a.y, b.w), kb_mul(a.z, b.z)), kb_mul(a.w, b.y))));
    uint c1 = kb_add(
        kb_add(kb_mul(a.x, b.y), kb_mul(a.y, b.x)),
        kb_mul(KB_W_MONTY, kb_add(kb_mul(a.z, b.w), kb_mul(a.w, b.z))));
    uint c2 = kb_add(
        kb_add(kb_mul(a.x, b.z), kb_mul(a.y, b.y)),
        kb_add(kb_mul(a.z, b.x), kb_mul(KB_W_MONTY, kb_mul(a.w, b.w))));
    uint c3 = kb_add(
        kb_add(kb_mul(a.x, b.w), kb_mul(a.y, b.z)),
        kb_add(kb_mul(a.z, b.y), kb_mul(a.w, b.x)));
    return uint4(c0, c1, c2, c3);
}

// ---------------------------------------------------------------------------
// A cheaper extension multiply.
//
// Two facts about this field make the schoolbook version wasteful.
//
// W is monty(3), and Montgomery form is linear, so multiplying by W is
// tripling: three multiplies become two additions.
//
// Montgomery reduction is also linear, so REDC(ab) + REDC(cd) = REDC(ab + cd)
// as long as the 64-bit sum stays below P * 2^32. Two products of reduced
// inputs reach at most 2*(P-1)^2 = 9.079e18 against a bound of 9.152e18, so
// every pair of products can share a single reduction.
//
// Together these take the multiply from 19 kb_mul (76 integer multiplies) to
// 52 integer multiplies, with the same result bit for bit.
// ---------------------------------------------------------------------------

struct kb_wide {
    uint hi;
    uint lo;
};

inline kb_wide kb_wmul(uint a, uint b) {
    kb_wide r;
    r.lo = a * b;
    r.hi = mulhi(a, b);
    return r;
}

inline kb_wide kb_wadd(kb_wide a, kb_wide b) {
    kb_wide r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + ((r.lo < a.lo) ? 1u : 0u);
    return r;
}

/// a*b + c*d, with one Montgomery reduction instead of two.
inline uint kb_mul2(uint a, uint b, uint c, uint d) {
    kb_wide t = kb_wadd(kb_wmul(a, b), kb_wmul(c, d));
    return kb_redc(t.hi, t.lo);
}

/// Multiplication by W = monty(3).
inline uint kb_triple(uint x) {
    return kb_add(kb_add(x, x), x);
}

inline uint4 ext_mul_fast(uint4 a, uint4 b) {
    uint c0 = kb_add(
        kb_mul(a.x, b.x),
        kb_triple(kb_add(kb_mul2(a.y, b.w, a.z, b.z), kb_mul(a.w, b.y))));
    uint c1 = kb_add(
        kb_mul2(a.x, b.y, a.y, b.x),
        kb_triple(kb_mul2(a.z, b.w, a.w, b.z)));
    uint c2 = kb_add(
        kb_add(kb_mul2(a.x, b.z, a.y, b.y), kb_mul(a.z, b.x)),
        kb_triple(kb_mul(a.w, b.w)));
    uint c3 = kb_add(kb_mul2(a.x, b.w, a.y, b.z), kb_mul2(a.z, b.y, a.w, b.x));
    return uint4(c0, c1, c2, c3);
}

// ---------------------------------------------------------------------------
// Karatsuba over the same extension.
//
// Splitting a = A0 + A1 x^2 and b = B0 + B1 x^2 turns the quartic product into
// three products of linear factors, and each of those is itself a Karatsuba,
// so 16 base multiplies become 9. Reassembly uses x^4 = W:
//
//   a*b = P0 + M x^2 + P1 x^4,   M = P2 - P0 - P1,  P2 = (A0+A1)(B0+B1)
//
// which gives c0 = p00 + W(m2 + p10), c1 = p01 + W p11,
//             c2 = p02 + m0 + W p12,  c3 = m1.
// ---------------------------------------------------------------------------

struct kb_deg2 {
    uint r0;
    uint r1;
    uint r2;
};

/// (c0 + c1 x)(d0 + d1 x) as a quadratic, in three multiplies.
inline kb_deg2 kb_kmul2(uint c0, uint c1, uint d0, uint d1) {
    kb_deg2 r;
    r.r0 = kb_mul(c0, d0);
    r.r2 = kb_mul(c1, d1);
    r.r1 = kb_sub(kb_mul(kb_add(c0, c1), kb_add(d0, d1)), kb_add(r.r0, r.r2));
    return r;
}

inline uint4 ext_mul_kara(uint4 a, uint4 b) {
    kb_deg2 p0 = kb_kmul2(a.x, a.y, b.x, b.y);
    kb_deg2 p1 = kb_kmul2(a.z, a.w, b.z, b.w);
    kb_deg2 p2 = kb_kmul2(
        kb_add(a.x, a.z), kb_add(a.y, a.w), kb_add(b.x, b.z), kb_add(b.y, b.w));
    uint m0 = kb_sub(p2.r0, kb_add(p0.r0, p1.r0));
    uint m1 = kb_sub(p2.r1, kb_add(p0.r1, p1.r1));
    uint m2 = kb_sub(p2.r2, kb_add(p0.r2, p1.r2));
    return uint4(
        kb_add(p0.r0, kb_triple(kb_add(m2, p1.r0))),
        kb_add(p0.r1, kb_triple(p1.r1)),
        kb_add(kb_add(p0.r2, m0), kb_triple(p1.r2)),
        m1);
}

// Mixed base/extension arithmetic, for generated constraint code where a
// constant-only subexpression stays in the base field while anything touching a
// trace column does not.
inline uint4 ext_add_base(uint4 a, uint b) {
    a.x = kb_add(a.x, b);
    return a;
}

inline uint4 ext_sub_base(uint4 a, uint b) {
    a.x = kb_sub(a.x, b);
    return a;
}

inline uint4 base_sub_ext(uint a, uint4 b) {
    uint4 r = uint4(kb_sub(a, b.x), kb_neg(b.y), kb_neg(b.z), kb_neg(b.w));
    return r;
}

inline uint4 ext_neg(uint4 a) {
    return uint4(kb_neg(a.x), kb_neg(a.y), kb_neg(a.z), kb_neg(a.w));
}

// A column's value with the last variable set to 2 or 4, read straight from the
// two rows of a pair rather than staged into an array: a wide chip's row would
// not fit in registers. When the pair has no odd row the partner is zero, which
// is what the CPU does with a short final chunk.
inline uint4 zc_at_2(device const uint4* m, uint b0, uint b1, uint i, bool has1) {
    uint4 a = m[b0 + i];
    uint4 s = has1 ? ext_sub(m[b1 + i], a) : ext_neg(a);
    return ext_add(a, ext_add(s, s));
}

inline uint4 zc_at_4(device const uint4* m, uint b0, uint b1, uint i, bool has1) {
    uint4 a = m[b0 + i];
    uint4 s = has1 ? ext_sub(m[b1 + i], a) : ext_neg(a);
    uint4 s2 = ext_add(s, s);
    return ext_add(a, ext_add(s2, s2));
}

// The same interpolation where the columns are still base-field elements, as
// they are in the zerocheck's first round.
inline uint zc_at_2_base(device const uint* m, uint b0, uint b1, uint i, bool has1) {
    uint a = m[b0 + i];
    uint s = has1 ? kb_sub(m[b1 + i], a) : kb_neg(a);
    return kb_add(a, kb_add(s, s));
}

inline uint zc_at_4_base(device const uint* m, uint b0, uint b1, uint i, bool has1) {
    uint a = m[b0 + i];
    uint s = has1 ? kb_sub(m[b1 + i], a) : kb_neg(a);
    uint s2 = kb_add(s, s);
    return kb_add(a, kb_add(s2, s2));
}

// ---- end of shared field arithmetic ----

// monty(1) = 2^32 mod P.
constant uint KB_ONE = 0x01fffffeu;
