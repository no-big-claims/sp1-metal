#include <metal_stdlib>
#include "bn254_fr.h"

using namespace metal;

// SP1 v6 outer permutation: BN254 Fr, width 3, x^5 S-box,
// 8 external rounds and 56 internal rounds.

inline Fr fr_pow5(Fr value) {
    Fr square = fr_mul(value, value);
    Fr fourth = fr_mul(square, square);
    return fr_mul(fourth, value);
}

inline void external_linear_layer(thread Fr state[3]) {
    Fr sum = fr_add(fr_add(state[0], state[1]), state[2]);
    state[0] = fr_add(state[0], sum);
    state[1] = fr_add(state[1], sum);
    state[2] = fr_add(state[2], sum);
}

inline void internal_linear_layer(thread Fr state[3]) {
    Fr sum = fr_add(fr_add(state[0], state[1]), state[2]);
    state[0] = fr_add(state[0], sum);
    state[1] = fr_add(state[1], sum);
    state[2] = fr_add(fr_double(state[2]), sum);
}

inline void poseidon2_permute(thread Fr state[3], device const Fr *round_constants) {
    external_linear_layer(state);

    for (uint round = 0; round < 4; round++) {
        for (uint lane = 0; lane < 3; lane++) {
            state[lane] = fr_add(state[lane], round_constants[round * 3 + lane]);
            state[lane] = fr_pow5(state[lane]);
        }
        external_linear_layer(state);
    }

    for (uint round = 0; round < 56; round++) {
        state[0] = fr_add(state[0], round_constants[(round + 4) * 3]);
        state[0] = fr_pow5(state[0]);
        internal_linear_layer(state);
    }

    for (uint round = 0; round < 4; round++) {
        uint constants_round = round + 60;
        for (uint lane = 0; lane < 3; lane++) {
            state[lane] = fr_add(
                state[lane], round_constants[constants_round * 3 + lane]
            );
            state[lane] = fr_pow5(state[lane]);
        }
        external_linear_layer(state);
    }
}

inline uint koalabear_from_mont(uint value) {
    constexpr ulong modulus = 0x7f000001ul;
    constexpr ulong monty_mu = 0x81000001ul;
    ulong x = ulong(value);
    ulong t = (x * monty_mu) & 0xfffffffful;
    ulong correction = t * modulus;
    bool underflow = x < correction;
    ulong difference = x - correction;
    return uint(difference >> 32) + (underflow ? uint(modulus) : 0u);
}

// Equivalent to p3_field::reduce_31 for at most eight KoalaBear elements.
// Eight 31-bit digits fit below 2^248 and therefore below the BN254 modulus,
// so the canonical integer can be assembled directly before one Montgomery
// conversion.
inline Fr pack_koalabear_digits(
    device const uint *row,
    uint start,
    uint count
) {
    Fr canonical = fr_zero();
    for (uint digit = 0; digit < count; digit++) {
        uint value = koalabear_from_mont(row[start + digit]);
        uint bit = digit * 31;
        uint limb = bit >> 5;
        uint shift = bit & 31;
        canonical.limbs[limb] |= value << shift;
        if (shift > 1) {
            canonical.limbs[limb + 1] |= value >> (32 - shift);
        }
    }
    return fr_to_mont(canonical);
}

kernel void poseidon2_bn254_hash_rows(
    device const uint *values [[buffer(0)]],
    device Fr *digests [[buffer(1)]],
    device const Fr *round_constants [[buffer(2)]],
    constant uint &height [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    uint row_index [[thread_position_in_grid]]
) {
    if (row_index >= height) return;

    device const uint *row = values + ulong(row_index) * ulong(width);
    Fr state[3] = {fr_zero(), fr_zero(), fr_zero()};

    for (uint block_start = 0; block_start < width; block_start += 16) {
        uint block_count = min(16u, width - block_start);
        uint first_count = min(8u, block_count);
        state[0] = pack_koalabear_digits(row, block_start, first_count);
        if (block_count > 8) {
            state[1] = pack_koalabear_digits(row, block_start + 8, block_count - 8);
        }
        poseidon2_permute(state, round_constants);
    }

    digests[row_index] = state[0];
}

// SP1's outer Merkle compressor is TruncatedPermutation<Poseidon2, 2, 1, 3>:
// place the left and right digests in the first two lanes, leave the capacity
// lane at zero, permute, and retain the first lane.
kernel void poseidon2_bn254_compress_pairs(
    device const Fr *digests [[buffer(0)]],
    device Fr *parents [[buffer(1)]],
    device const Fr *round_constants [[buffer(2)]],
    constant uint &parent_count [[buffer(3)]],
    uint parent_index [[thread_position_in_grid]]
) {
    if (parent_index >= parent_count) return;

    Fr state[3] = {
        digests[2 * parent_index],
        digests[2 * parent_index + 1],
        fr_zero(),
    };
    poseidon2_permute(state, round_constants);
    parents[parent_index] = state[0];
}
