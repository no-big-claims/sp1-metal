#include <metal_stdlib>
#include "koalabear.h"
using namespace metal;

constant uint THREADGROUP_WIDTH = 256u;

struct ReductionOutput {
    Ext4 eval_zero;
    Ext4 eval_half;
    Ext4 eq_sum;
};

inline void reduce_threadgroup(
    threadgroup Ext4* zero,
    threadgroup Ext4* half_values,
    threadgroup Ext4* eq,
    uint lane
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = THREADGROUP_WIDTH / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
            zero[lane] = ext_add(zero[lane], zero[lane + offset]);
            half_values[lane] = ext_add(half_values[lane], half_values[lane + offset]);
            eq[lane] = ext_add(eq[lane], eq[lane + offset]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void koalabear_logup_reduce_base(
    device const uint* numerator_0 [[buffer(0)]],
    device const uint* numerator_1 [[buffer(1)]],
    device const Ext4* denominator_0 [[buffer(2)]],
    device const Ext4* denominator_1 [[buffer(3)]],
    device const Ext4* eq_interaction [[buffer(4)]],
    device const Ext4* eq_row [[buffer(5)]],
    device ReductionOutput* output [[buffer(6)]],
    constant uint4& params [[buffer(7)]],
    constant Ext4& lambda [[buffer(8)]],
    uint pair [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup Ext4 zero_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 half_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 eq_scratch[THREADGROUP_WIDTH];
    Ext4 eval_zero = ext_zero();
    Ext4 eval_half = ext_zero();
    Ext4 eq_sum = ext_zero();

    uint width = params.x;
    uint value_len = params.y;
    uint row_pairs = params.z;
    if (pair < row_pairs) {
        uint row_start = pair * 2u * width;
        bool has_second_row = value_len - row_start > width;
        Ext4 eq_0 = eq_row[pair * 2u];
        Ext4 eq_1 = eq_row[pair * 2u + 1u];
        Ext4 eq_row_half = ext_add(eq_0, eq_1);
        Ext4 numerator_zero = ext_zero();
        Ext4 denominator_zero = ext_zero();
        Ext4 numerator_half = ext_zero();
        Ext4 denominator_half = ext_zero();
        Ext4 eq_inter_sum = ext_zero();
        for (uint column = 0; column < width; ++column) {
            uint index_0 = row_start + column;
            uint n0_0 = numerator_0[index_0];
            uint n1_0 = numerator_1[index_0];
            Ext4 d0_0 = denominator_0[index_0];
            Ext4 d1_0 = denominator_1[index_0];
            Ext4 e = eq_interaction[column];
            Ext4 numerator_term = ext_add(
                ext_scale(d0_0, n1_0),
                ext_scale(d1_0, n0_0)
            );
            numerator_zero = ext_add(numerator_zero, ext_mul(e, numerator_term));
            denominator_zero = ext_add(denominator_zero, ext_mul(e, ext_mul(d0_0, d1_0)));

            uint n0_half = n0_0;
            uint n1_half = n1_0;
            Ext4 d0_half = ext_add(d0_0, ext_one());
            Ext4 d1_half = ext_add(d1_0, ext_one());
            if (has_second_row) {
                uint index_1 = index_0 + width;
                n0_half = kb_add(n0_0, numerator_0[index_1]);
                n1_half = kb_add(n1_0, numerator_1[index_1]);
                d0_half = ext_add(d0_0, denominator_0[index_1]);
                d1_half = ext_add(d1_0, denominator_1[index_1]);
            }
            Ext4 numerator_half_term = ext_add(
                ext_scale(d0_half, n1_half),
                ext_scale(d1_half, n0_half)
            );
            numerator_half = ext_add(numerator_half, ext_mul(e, numerator_half_term));
            denominator_half = ext_add(denominator_half, ext_mul(e, ext_mul(d0_half, d1_half)));
            eq_inter_sum = ext_add(eq_inter_sum, e);
        }
        eval_zero = ext_mul(ext_add(ext_mul(lambda, numerator_zero), denominator_zero), eq_0);
        eval_half = ext_mul(
            ext_add(ext_mul(lambda, numerator_half), denominator_half),
            eq_row_half
        );
        eq_sum = ext_mul(eq_inter_sum, eq_row_half);
    }

    zero_scratch[lane] = eval_zero;
    half_scratch[lane] = eval_half;
    eq_scratch[lane] = eq_sum;
    reduce_threadgroup(zero_scratch, half_scratch, eq_scratch, lane);
    if (lane == 0) {
        output[group].eval_zero = zero_scratch[0];
        output[group].eval_half = half_scratch[0];
        output[group].eq_sum = eq_scratch[0];
    }
}

kernel void koalabear_logup_reduce_extension(
    device const Ext4* numerator_0 [[buffer(0)]],
    device const Ext4* numerator_1 [[buffer(1)]],
    device const Ext4* denominator_0 [[buffer(2)]],
    device const Ext4* denominator_1 [[buffer(3)]],
    device const Ext4* eq_interaction [[buffer(4)]],
    device const Ext4* eq_row [[buffer(5)]],
    device ReductionOutput* output [[buffer(6)]],
    constant uint4& params [[buffer(7)]],
    constant Ext4& lambda [[buffer(8)]],
    uint pair [[thread_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup Ext4 zero_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 half_scratch[THREADGROUP_WIDTH];
    threadgroup Ext4 eq_scratch[THREADGROUP_WIDTH];
    Ext4 eval_zero = ext_zero();
    Ext4 eval_half = ext_zero();
    Ext4 eq_sum = ext_zero();

    uint width = params.x;
    uint value_len = params.y;
    uint row_pairs = params.z;
    if (pair < row_pairs) {
        uint row_start = pair * 2u * width;
        bool has_second_row = value_len - row_start > width;
        Ext4 eq_0 = eq_row[pair * 2u];
        Ext4 eq_1 = eq_row[pair * 2u + 1u];
        Ext4 eq_row_half = ext_add(eq_0, eq_1);
        Ext4 numerator_zero = ext_zero();
        Ext4 denominator_zero = ext_zero();
        Ext4 numerator_half = ext_zero();
        Ext4 denominator_half = ext_zero();
        Ext4 eq_inter_sum = ext_zero();
        for (uint column = 0; column < width; ++column) {
            uint index_0 = row_start + column;
            Ext4 n0_0 = numerator_0[index_0];
            Ext4 n1_0 = numerator_1[index_0];
            Ext4 d0_0 = denominator_0[index_0];
            Ext4 d1_0 = denominator_1[index_0];
            Ext4 e = eq_interaction[column];
            Ext4 numerator_term = ext_add(ext_mul(d0_0, n1_0), ext_mul(d1_0, n0_0));
            numerator_zero = ext_add(numerator_zero, ext_mul(e, numerator_term));
            denominator_zero = ext_add(denominator_zero, ext_mul(e, ext_mul(d0_0, d1_0)));

            Ext4 n0_half = n0_0;
            Ext4 n1_half = n1_0;
            Ext4 d0_half = ext_add(d0_0, ext_one());
            Ext4 d1_half = ext_add(d1_0, ext_one());
            if (has_second_row) {
                uint index_1 = index_0 + width;
                n0_half = ext_add(n0_0, numerator_0[index_1]);
                n1_half = ext_add(n1_0, numerator_1[index_1]);
                d0_half = ext_add(d0_0, denominator_0[index_1]);
                d1_half = ext_add(d1_0, denominator_1[index_1]);
            }
            Ext4 numerator_half_term = ext_add(
                ext_mul(d0_half, n1_half),
                ext_mul(d1_half, n0_half)
            );
            numerator_half = ext_add(numerator_half, ext_mul(e, numerator_half_term));
            denominator_half = ext_add(denominator_half, ext_mul(e, ext_mul(d0_half, d1_half)));
            eq_inter_sum = ext_add(eq_inter_sum, e);
        }
        eval_zero = ext_mul(ext_add(ext_mul(lambda, numerator_zero), denominator_zero), eq_0);
        eval_half = ext_mul(
            ext_add(ext_mul(lambda, numerator_half), denominator_half),
            eq_row_half
        );
        eq_sum = ext_mul(eq_inter_sum, eq_row_half);
    }

    zero_scratch[lane] = eval_zero;
    half_scratch[lane] = eval_half;
    eq_scratch[lane] = eq_sum;
    reduce_threadgroup(zero_scratch, half_scratch, eq_scratch, lane);
    if (lane == 0) {
        output[group].eval_zero = zero_scratch[0];
        output[group].eval_half = half_scratch[0];
        output[group].eq_sum = eq_scratch[0];
    }
}
