#pragma once
#include <metal_stdlib>
using namespace metal;

struct Fr {
    uint limbs[8];
};

// r = 21888242871839275222246405745257275088548364400416034343698204186575808495617
constant uint FR_P[8] = {
    0xf0000001, 0x43e1f593, 0x79b97091, 0x2833e848,
    0x8181585d, 0xb85045b6, 0xe131a029, 0x30644e72
};

constant uint FR_INV = 0xefffffffu;

constant uint FR_R2[8] = {
    0xae216da7, 0x1bb8e645, 0xe35c59e3, 0x53fe3ab1,
    0x53bb8085, 0x8c49833d, 0x7f4e44a5, 0x0216d0b1
};

inline bool fr_gte_p(Fr a) {
    for (int i = 7; i >= 0; i--) {
        if (a.limbs[i] > FR_P[i]) return true;
        if (a.limbs[i] < FR_P[i]) return false;
    }
    return true;
}

inline Fr fr_add(Fr a, Fr b) {
    Fr r;
    uint carry = 0;
    for (uint i = 0; i < 8; i++) {
        uint tmp = a.limbs[i] + b.limbs[i];
        uint c1 = uint(tmp < a.limbs[i]);
        uint s = tmp + carry;
        uint c2 = uint(s < tmp);
        r.limbs[i] = s;
        carry = c1 + c2;
    }
    if (carry || fr_gte_p(r)) {
        uint borrow = 0;
        for (uint i = 0; i < 8; i++) {
            uint diff = r.limbs[i] - FR_P[i];
            uint b1 = uint(r.limbs[i] < FR_P[i]);
            uint diff2 = diff - borrow;
            uint b2 = uint(diff < borrow);
            r.limbs[i] = diff2;
            borrow = b1 + b2;
        }
    }
    return r;
}

inline Fr fr_mul(Fr a, Fr b) {
    uint t[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (uint i = 0; i < 8; i++) {
        uint C = 0;
        for (uint j = 0; j < 8; j++) {
            uint lo = a.limbs[j] * b.limbs[i];
            uint hi = metal::mulhi(a.limbs[j], b.limbs[i]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j] = s2;
            C = hi + c1 + c2;
        }
        uint s = t[8] + C;
        uint co = uint(s < t[8]);
        t[8] = s;
        t[9] = co;

        uint m = t[0] * FR_INV;
        {
            uint lo = m * FR_P[0];
            uint hi = metal::mulhi(m, FR_P[0]);
            uint ss = t[0] + lo;
            C = hi + uint(ss < t[0]);
        }
        for (uint j = 1; j < 8; j++) {
            uint lo = m * FR_P[j];
            uint hi = metal::mulhi(m, FR_P[j]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j - 1] = s2;
            C = hi + c1 + c2;
        }
        {
            uint s2 = t[8] + C;
            uint c2 = uint(s2 < t[8]);
            t[7] = s2;
            t[8] = t[9] + c2;
        }
    }

    Fr result;
    for (uint i = 0; i < 8; i++) result.limbs[i] = t[i];

    if (t[8] != 0 || fr_gte_p(result)) {
        uint borrow = 0;
        for (uint i = 0; i < 8; i++) {
            uint diff = result.limbs[i] - FR_P[i];
            uint b1 = uint(result.limbs[i] < FR_P[i]);
            uint diff2 = diff - borrow;
            uint b2 = uint(diff < borrow);
            result.limbs[i] = diff2;
            borrow = b1 + b2;
        }
    }
    return result;
}

inline Fr fr_to_mont(Fr a) {
    Fr r2;
    for (uint i = 0; i < 8; i++) r2.limbs[i] = FR_R2[i];
    return fr_mul(a, r2);
}

inline Fr fr_zero() {
    Fr r;
    for (uint i = 0; i < 8; i++) r.limbs[i] = 0;
    return r;
}

inline Fr fr_double(Fr a) {
    return fr_add(a, a);
}
