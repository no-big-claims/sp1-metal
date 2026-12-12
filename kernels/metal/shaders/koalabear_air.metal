#include <metal_stdlib>
#include "koalabear.h"
using namespace metal;

constant uint THREADGROUP_WIDTH = 256u;

struct AirTerm {
    Ext4 coefficient;
    uint variables[3];
    uint degree;
};

struct ReductionOutput {
    Ext4 y_0;
    Ext4 y_2;
    Ext4 y_4;
};

struct BaseTriple {
    uint x_0;
    uint x_2;
    uint x_4;
};

struct ExtTriple {
    Ext4 x_0;
    Ext4 x_2;
    Ext4 x_4;
};

inline BaseTriple interpolate_base(uint a, uint b) {
    uint slope = kb_sub(b, a);
    uint twice = kb_add(slope, slope);
    BaseTriple result;
    result.x_0 = a;
    result.x_2 = kb_add(a, twice);
    result.x_4 = kb_add(a, kb_add(twice, twice));
    return result;
}

inline ExtTriple interpolate_ext(Ext4 a, Ext4 b) {
    Ext4 slope = ext_sub(b, a);
    Ext4 twice = ext_add(slope, slope);
    ExtTriple result;
    result.x_0 = a;
    result.x_2 = ext_add(a, twice);
    result.x_4 = ext_add(a, ext_add(twice, twice));
    return result;
}

inline void reduce_threadgroup(
    threadgroup Ext4* y_0,
    threadgroup Ext4* y_2,
    threadgroup Ext4* y_4,
    uint lane
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = THREADGROUP_WIDTH / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            y_0[lane] = ext_add(y_0[lane], y_0[lane + offset]);
            y_2[lane] = ext_add(y_2[lane], y_2[lane + offset]);
            y_4[lane] = ext_add(y_4[lane], y_4[lane + offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void koalabear_air_reduce_base(
    device const uint* main_values [[buffer(0)]],
    device const Ext4* partial_lagrange [[buffer(1)]],
    device const Ext4* gkr_powers [[buffer(2)]],
    device const AirTerm* terms [[buffer(3)]],
    device ReductionOutput* output [[buffer(4)]],
    constant uint4& params [[buffer(5)]],
    constant uint4& flags [[buffer(6)]],
    uint pair [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup Ext4 y_0_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 y_2_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 y_4_scratch[THREADGROUP_WIDTH];
    Ext4 y_0 = ext_zero();
    Ext4 y_2 = ext_zero();
    Ext4 y_4 = ext_zero();

    uint width = params.x;
    uint row_count = params.y;
    uint row_pairs = params.z;
    uint term_count = params.w;
    bool first_round = flags.x != 0u;
    if (pair < row_pairs) {
        uint row_0 = pair * 2u;
        bool has_row_1 = row_0 + 1u < row_count;
        uint row_0_start = row_0 * width;
        uint row_1_start = (row_0 + 1u) * width;
        for (uint column = 0; column < width; ++column) {
            uint a = main_values[row_0_start + column];
            uint b = has_row_1 ? main_values[row_1_start + column] : 0u;
            BaseTriple values = interpolate_base(a, b);
            Ext4 power = gkr_powers[column];
            y_0 = ext_add(y_0, ext_scale(power, values.x_0));
            y_2 = ext_add(y_2, ext_scale(power, values.x_2));
            y_4 = ext_add(y_4, ext_scale(power, values.x_4));
        }
        for (uint term_index = 0; term_index < term_count; ++term_index) {
            AirTerm term = terms[term_index];
            Ext4 term_0 = term.coefficient;
            Ext4 term_2 = term.coefficient;
            Ext4 term_4 = term.coefficient;
            for (uint variable = 0; variable < term.degree; ++variable) {
                uint column = term.variables[variable];
                uint a = main_values[row_0_start + column];
                uint b = has_row_1 ? main_values[row_1_start + column] : 0u;
                BaseTriple values = interpolate_base(a, b);
                if (!first_round) {
                    term_0 = ext_scale(term_0, values.x_0);
                }
                term_2 = ext_scale(term_2, values.x_2);
                term_4 = ext_scale(term_4, values.x_4);
            }
            if (!first_round) {
                y_0 = ext_add(y_0, term_0);
            }
            y_2 = ext_add(y_2, term_2);
            y_4 = ext_add(y_4, term_4);
        }
        Ext4 eq = partial_lagrange[pair];
        y_0 = ext_mul(y_0, eq);
        y_2 = ext_mul(y_2, eq);
        y_4 = ext_mul(y_4, eq);
    }

    y_0_scratch[lane] = y_0;
    y_2_scratch[lane] = y_2;
    y_4_scratch[lane] = y_4;
    reduce_threadgroup(y_0_scratch, y_2_scratch, y_4_scratch, lane);
    if (lane == 0) {
        output[group].y_0 = y_0_scratch[0];
        output[group].y_2 = y_2_scratch[0];
        output[group].y_4 = y_4_scratch[0];
    }
}

kernel void koalabear_air_reduce_extension(
    device const Ext4* main_values [[buffer(0)]],
    device const Ext4* partial_lagrange [[buffer(1)]],
    device const Ext4* gkr_powers [[buffer(2)]],
    device const AirTerm* terms [[buffer(3)]],
    device ReductionOutput* output [[buffer(4)]],
    constant uint4& params [[buffer(5)]],
    constant uint4& flags [[buffer(6)]],
    uint pair [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup Ext4 y_0_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 y_2_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 y_4_scratch[THREADGROUP_WIDTH];
    Ext4 y_0 = ext_zero();
    Ext4 y_2 = ext_zero();
    Ext4 y_4 = ext_zero();

    uint width = params.x;
    uint row_count = params.y;
    uint row_pairs = params.z;
    uint term_count = params.w;
    bool first_round = flags.x != 0u;
    if (pair < row_pairs) {
        uint row_0 = pair * 2u;
        bool has_row_1 = row_0 + 1u < row_count;
        uint row_0_start = row_0 * width;
        uint row_1_start = (row_0 + 1u) * width;
        for (uint column = 0; column < width; ++column) {
            Ext4 a = main_values[row_0_start + column];
            Ext4 b = has_row_1 ? main_values[row_1_start + column] : ext_zero();
            ExtTriple values = interpolate_ext(a, b);
            Ext4 power = gkr_powers[column];
            y_0 = ext_add(y_0, ext_mul(power, values.x_0));
            y_2 = ext_add(y_2, ext_mul(power, values.x_2));
            y_4 = ext_add(y_4, ext_mul(power, values.x_4));
        }
        for (uint term_index = 0; term_index < term_count; ++term_index) {
            AirTerm term = terms[term_index];
            Ext4 term_0 = term.coefficient;
            Ext4 term_2 = term.coefficient;
            Ext4 term_4 = term.coefficient;
            for (uint variable = 0; variable < term.degree; ++variable) {
                uint column = term.variables[variable];
                Ext4 a = main_values[row_0_start + column];
                Ext4 b = has_row_1 ? main_values[row_1_start + column] : ext_zero();
                ExtTriple values = interpolate_ext(a, b);
                if (!first_round) {
                    term_0 = ext_mul(term_0, values.x_0);
                }
                term_2 = ext_mul(term_2, values.x_2);
                term_4 = ext_mul(term_4, values.x_4);
            }
            if (!first_round) {
                y_0 = ext_add(y_0, term_0);
            }
            y_2 = ext_add(y_2, term_2);
            y_4 = ext_add(y_4, term_4);
        }
        Ext4 eq = partial_lagrange[pair];
        y_0 = ext_mul(y_0, eq);
        y_2 = ext_mul(y_2, eq);
        y_4 = ext_mul(y_4, eq);
    }

    y_0_scratch[lane] = y_0;
    y_2_scratch[lane] = y_2;
    y_4_scratch[lane] = y_4;
    reduce_threadgroup(y_0_scratch, y_2_scratch, y_4_scratch, lane);
    if (lane == 0) {
        output[group].y_0 = y_0_scratch[0];
        output[group].y_2 = y_2_scratch[0];
        output[group].y_4 = y_4_scratch[0];
    }
}
