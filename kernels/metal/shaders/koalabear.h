#pragma once
#include <metal_stdlib>
using namespace metal;

constant uint KOALABEAR_P = 0x7f000001u;
constant ulong MONTY_MU = 0x81000001ul;
constant uint MONTY_ONE = 0x01fffffeu;

struct Ext4 {
    uint v[4];
};

inline uint kb_add(uint lhs, uint rhs) {
    uint sum = lhs + rhs;
    return sum >= KOALABEAR_P ? sum - KOALABEAR_P : sum;
}

inline uint kb_sub(uint lhs, uint rhs) {
    return lhs >= rhs ? lhs - rhs : lhs + KOALABEAR_P - rhs;
}

inline uint kb_mul(uint lhs, uint rhs) {
    ulong product = ulong(lhs) * ulong(rhs);
    ulong t = (product * MONTY_MU) & 0xfffffffful;
    ulong u = t * ulong(KOALABEAR_P);
    ulong difference = product - u;
    uint result = uint(difference >> 32);
    return product < u ? result + KOALABEAR_P : result;
}

inline uint kb_mul_three(uint value) {
    return kb_add(kb_add(value, value), value);
}

inline Ext4 ext_zero() {
    Ext4 result;
    result.v[0] = 0u;
    result.v[1] = 0u;
    result.v[2] = 0u;
    result.v[3] = 0u;
    return result;
}

inline Ext4 ext_one() {
    Ext4 result = ext_zero();
    result.v[0] = MONTY_ONE;
    return result;
}

inline Ext4 ext_add(Ext4 lhs, Ext4 rhs) {
    Ext4 result;
    for (uint index = 0; index < 4; ++index) {
        result.v[index] = kb_add(lhs.v[index], rhs.v[index]);
    }
    return result;
}

inline Ext4 ext_sub(Ext4 lhs, Ext4 rhs) {
    Ext4 result;
    for (uint index = 0; index < 4; ++index) {
        result.v[index] = kb_sub(lhs.v[index], rhs.v[index]);
    }
    return result;
}

inline Ext4 ext_mul(Ext4 lhs, Ext4 rhs) {
    Ext4 result = ext_zero();
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            uint product = kb_mul(lhs.v[i], rhs.v[j]);
            uint destination = i + j;
            if (destination >= 4) {
                destination -= 4;
                product = kb_mul_three(product);
            }
            result.v[destination] = kb_add(result.v[destination], product);
        }
    }
    return result;
}

inline Ext4 ext_scale(Ext4 value, uint scalar) {
    Ext4 result;
    for (uint index = 0; index < 4; ++index) {
        result.v[index] = kb_mul(value.v[index], scalar);
    }
    return result;
}
