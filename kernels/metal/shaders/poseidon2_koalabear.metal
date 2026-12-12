#include <metal_stdlib>
#include "koalabear.h"
using namespace metal;

struct Digest8 {
    uint v[8];
};

inline uint kb_monty_reduce_wide(ulong value) {
    ulong t = (value * MONTY_MU) & 0xfffffffful;
    ulong u = t * ulong(KOALABEAR_P);
    ulong difference = value - u;
    uint result = uint(difference >> 32);
    return value < u ? result + KOALABEAR_P : result;
}

inline uint kb_cube(uint value) {
    return kb_mul(kb_mul(value, value), value);
}

inline void external_matrix(thread uint* state) {
    for (uint block = 0; block < 4; ++block) {
        uint offset = block * 4;
        uint x0 = state[offset];
        uint x1 = state[offset + 1];
        uint x2 = state[offset + 2];
        uint x3 = state[offset + 3];
        uint t01 = kb_add(x0, x1);
        uint t23 = kb_add(x2, x3);
        uint t0123 = kb_add(t01, t23);
        uint t01123 = kb_add(t0123, x1);
        uint t01233 = kb_add(t0123, x3);
        state[offset + 3] = kb_add(t01233, kb_add(x0, x0));
        state[offset + 1] = kb_add(t01123, kb_add(x2, x2));
        state[offset] = kb_add(t01123, t01);
        state[offset + 2] = kb_add(t01233, t23);
    }
    uint sums[4] = {0u, 0u, 0u, 0u};
    for (uint index = 0; index < 16; ++index) {
        sums[index & 3u] = kb_add(sums[index & 3u], state[index]);
    }
    for (uint index = 0; index < 16; ++index) {
        state[index] = kb_add(state[index], sums[index & 3u]);
    }
}

inline void internal_matrix(thread uint* state) {
    uint original[16];
    for (uint index = 0; index < 16; ++index) {
        original[index] = state[index];
    }
    ulong part_sum = 0ul;
    for (uint index = 1; index < 16; ++index) {
        part_sum += ulong(original[index]);
    }
    ulong full_sum = part_sum + ulong(original[0]);
    uint neg_zero = original[0] == 0u ? 0u : KOALABEAR_P - original[0];
    state[0] = kb_monty_reduce_wide(part_sum + ulong(neg_zero));
    uint shifts[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15};
    for (uint index = 1; index < 16; ++index) {
        ulong value = full_sum + (ulong(original[index]) << shifts[index - 1]);
        state[index] = kb_monty_reduce_wide(value);
    }
}

inline void poseidon2_permute(
    thread uint* state,
    device const uint* external_constants,
    device const uint* internal_constants
) {
    external_matrix(state);
    for (uint round = 0; round < 4; ++round) {
        for (uint lane = 0; lane < 16; ++lane) {
            state[lane] = kb_cube(kb_add(state[lane], external_constants[round * 16 + lane]));
        }
        external_matrix(state);
    }
    for (uint round = 0; round < 20; ++round) {
        state[0] = kb_cube(kb_add(state[0], internal_constants[round]));
        internal_matrix(state);
    }
    for (uint round = 4; round < 8; ++round) {
        for (uint lane = 0; lane < 16; ++lane) {
            state[lane] = kb_cube(kb_add(state[lane], external_constants[round * 16 + lane]));
        }
        external_matrix(state);
    }
}

kernel void poseidon2_koalabear_hash_rows(
    device const uint* values [[buffer(0)]],
    device Digest8* output [[buffer(1)]],
    device const uint* external_constants [[buffer(2)]],
    device const uint* internal_constants [[buffer(3)]],
    constant uint2& params [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    uint height = params.x;
    uint width = params.y;
    if (row >= height) {
        return;
    }
    uint state[16] = {0u};
    uint row_start = row * width;
    for (uint offset = 0; offset < width; offset += 8) {
        uint chunk = min(8u, width - offset);
        for (uint lane = 0; lane < chunk; ++lane) {
            state[lane] = values[row_start + offset + lane];
        }
        poseidon2_permute(state, external_constants, internal_constants);
    }
    for (uint lane = 0; lane < 8; ++lane) {
        output[row].v[lane] = state[lane];
    }
}

kernel void poseidon2_koalabear_compress_pairs(
    device const Digest8* input [[buffer(0)]],
    device Digest8* output [[buffer(1)]],
    device const uint* external_constants [[buffer(2)]],
    device const uint* internal_constants [[buffer(3)]],
    constant uint& parent_count [[buffer(4)]],
    uint parent [[thread_position_in_grid]]
) {
    if (parent >= parent_count) {
        return;
    }
    uint state[16];
    for (uint lane = 0; lane < 8; ++lane) {
        state[lane] = input[parent * 2].v[lane];
        state[lane + 8] = input[parent * 2 + 1].v[lane];
    }
    poseidon2_permute(state, external_constants, internal_constants);
    for (uint lane = 0; lane < 8; ++lane) {
        output[parent].v[lane] = state[lane];
    }
}
