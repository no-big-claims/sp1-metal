// SPDX-License-Identifier: MIT OR Apache-2.0
// Register-allocated Metal DAG evaluator for KoalaBear AIR zerocheck rounds.
// Uses shared KoalaBear Montgomery arithmetic from koalabear_field.h.

#include "koalabear_field.h"

struct DagOp {
    uint a; // op:8 | dst:8 | src0:8 | src1:8
    uint b; // imm (column index, pv index, Montgomery constant, or constraint index)
};

struct DagParams {
    uint pairs;
    uint rows;
    uint main_w;
    uint prep_w;
    uint prep_rows;
    uint n_ops;
    uint pair_offset;
    uint is_first_round;
};

inline uint4 simd_ext_sum(uint4 v) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        v = ext_add(v, simd_shuffle_down(v, off));
    }
    return v;
}

#define TG_SIMDS 8u

inline uint load_base_pt(device const uint* tbl, uint b0, uint b1, uint col, bool has0, bool has1, uint pt) {
    if (!has0) {
        return 0u;
    }
    if (pt == 0u) {
        return tbl[b0 + col];
    }
    if (pt == 2u) {
        return zc_at_2_base(tbl, b0, b1, col, has1);
    }
    return zc_at_4_base(tbl, b0, b1, col, has1);
}

inline uint4 load_ext_pt(device const uint4* tbl, uint b0, uint b1, uint col, bool has0, bool has1, uint pt) {
    if (!has0) {
        return uint4(0u);
    }
    if (pt == 0u) {
        return tbl[b0 + col];
    }
    if (pt == 2u) {
        return zc_at_2(tbl, b0, b1, col, has1);
    }
    return zc_at_4(tbl, b0, b1, col, has1);
}

#define DEFINE_DAG_BASE(NAME, REGS) \
kernel void NAME(device const uint* main [[buffer(0)]], \
                 device const uint* prep [[buffer(1)]], \
                 device const uint* pv [[buffer(2)]], \
                 device const uint4* eq [[buffer(3)]], \
                 device const uint4* ap [[buffer(4)]], \
                 device const uint4* gp [[buffer(5)]], \
                 device const DagOp* ops [[buffer(6)]], \
                 device uint4* partials [[buffer(7)]], \
                 constant DagParams& p [[buffer(8)]], \
                 uint gid [[thread_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint tgid [[threadgroup_position_in_grid]], \
                 ushort sgid [[simdgroup_index_in_threadgroup]], \
                 ushort slane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 s0[TG_SIMDS], s2[TG_SIMDS], s4[TG_SIMDS]; \
    if (tid < TG_SIMDS) { \
        s0[tid] = uint4(0u); \
        s2[tid] = uint4(0u); \
        s4[tid] = uint4(0u); \
    } \
    uint4 y0 = uint4(0u), y2 = uint4(0u), y4 = uint4(0u); \
    if (gid < p.pairs) { \
        uint q = p.pair_offset + gid; \
        bool has0 = (2u * q) < p.rows; \
        bool has1 = (2u * q + 1u) < p.rows; \
        bool has0p = (2u * q) < p.prep_rows; \
        bool has1p = (2u * q + 1u) < p.prep_rows; \
        uint main_b0 = (2u * q) * p.main_w; \
        uint main_b1 = (2u * q + 1u) * p.main_w; \
        uint prep_b0 = (2u * q) * p.prep_w; \
        uint prep_b1 = (2u * q + 1u) * p.prep_w; \
        uint r[REGS]; \
        uint4 acc[3] = { uint4(0u), uint4(0u), uint4(0u) }; \
        uint pts[3] = { 0u, 2u, 4u }; \
        uint start_p = (p.is_first_round != 0u) ? 1u : 0u; \
        if (p.n_ops > 0u) { \
            for (uint pi = start_p; pi < 3u; ++pi) { \
                uint pt = pts[pi]; \
                uint4 a = uint4(0u); \
                for (uint pc = 0u; pc < p.n_ops; ++pc) { \
                    DagOp ins = ops[pc]; \
                    uint op = ins.a & 0xFFu; \
                    uint dst = (ins.a >> 8u) & 0xFFu; \
                    uint i0 = (ins.a >> 16u) & 0xFFu; \
                    uint i1 = (ins.a >> 24u) & 0xFFu; \
                    switch (op) { \
                        case 0u: r[dst] = load_base_pt(main, main_b0, main_b1, ins.b, has0, has1, pt); break; \
                        case 1u: r[dst] = load_base_pt(prep, prep_b0, prep_b1, ins.b, has0p, has1p, pt); break; \
                        case 2u: r[dst] = pv[ins.b]; break; \
                        case 3u: r[dst] = ins.b; break; \
                        case 4u: r[dst] = kb_add(r[i0], r[i1]); break; \
                        case 5u: r[dst] = kb_sub(r[i0], r[i1]); break; \
                        case 6u: r[dst] = kb_neg(r[i0]); break; \
                        case 7u: r[dst] = kb_mul(r[i0], r[i1]); break; \
                        default: a = ext_add(a, ext_mul_base(ap[ins.b], r[i0])); break; \
                    } \
                } \
                acc[pi] = a; \
            } \
        } \
        uint4 g0 = uint4(0u), g2 = uint4(0u); \
        if (has0) { \
            for (uint i = 0u; i < p.main_w; ++i) { \
                g0 = ext_add(g0, ext_mul_base(gp[i], main[main_b0 + i])); \
                g2 = ext_add(g2, ext_mul_base(gp[i], zc_at_2_base(main, main_b0, main_b1, i, has1))); \
            } \
        } \
        if (has0p) { \
            for (uint i = 0u; i < p.prep_w; ++i) { \
                uint4 w = gp[p.main_w + i]; \
                g0 = ext_add(g0, ext_mul_base(w, prep[prep_b0 + i])); \
                g2 = ext_add(g2, ext_mul_base(w, zc_at_2_base(prep, prep_b0, prep_b1, i, has1p))); \
            } \
        } \
        uint4 g4 = ext_sub(ext_add(g2, g2), g0); \
        uint4 e = eq[q]; \
        y0 = ext_mul_kara(ext_add(acc[0], g0), e); \
        y2 = ext_mul_kara(ext_add(acc[1], g2), e); \
        y4 = ext_mul_kara(ext_add(acc[2], g4), e); \
    } \
    y0 = simd_ext_sum(y0); \
    y2 = simd_ext_sum(y2); \
    y4 = simd_ext_sum(y4); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (slane == 0u) { \
        s0[sgid] = y0; \
        s2[sgid] = y2; \
        s4[sgid] = y4; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0u) { \
        uint4 t0 = s0[0], t2 = s2[0], t4 = s4[0]; \
        for (uint k = 1u; k < TG_SIMDS; ++k) { \
            t0 = ext_add(t0, s0[k]); \
            t2 = ext_add(t2, s2[k]); \
            t4 = ext_add(t4, s4[k]); \
        } \
        partials[3u * tgid] = t0; \
        partials[3u * tgid + 1u] = t2; \
        partials[3u * tgid + 2u] = t4; \
    } \
}

#define DEFINE_DAG_EXT(NAME, REGS) \
kernel void NAME(device const uint4* main [[buffer(0)]], \
                 device const uint4* prep [[buffer(1)]], \
                 device const uint* pv [[buffer(2)]], \
                 device const uint4* eq [[buffer(3)]], \
                 device const uint4* ap [[buffer(4)]], \
                 device const uint4* gp [[buffer(5)]], \
                 device const DagOp* ops [[buffer(6)]], \
                 device uint4* partials [[buffer(7)]], \
                 constant DagParams& p [[buffer(8)]], \
                 uint gid [[thread_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint tgid [[threadgroup_position_in_grid]], \
                 ushort sgid [[simdgroup_index_in_threadgroup]], \
                 ushort slane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 s0[TG_SIMDS], s2[TG_SIMDS], s4[TG_SIMDS]; \
    if (tid < TG_SIMDS) { \
        s0[tid] = uint4(0u); \
        s2[tid] = uint4(0u); \
        s4[tid] = uint4(0u); \
    } \
    uint4 y0 = uint4(0u), y2 = uint4(0u), y4 = uint4(0u); \
    if (gid < p.pairs) { \
        uint q = p.pair_offset + gid; \
        bool has0 = (2u * q) < p.rows; \
        bool has1 = (2u * q + 1u) < p.rows; \
        bool has0p = (2u * q) < p.prep_rows; \
        bool has1p = (2u * q + 1u) < p.prep_rows; \
        uint main_b0 = (2u * q) * p.main_w; \
        uint main_b1 = (2u * q + 1u) * p.main_w; \
        uint prep_b0 = (2u * q) * p.prep_w; \
        uint prep_b1 = (2u * q + 1u) * p.prep_w; \
        uint4 r[REGS]; \
        uint4 acc[3] = { uint4(0u), uint4(0u), uint4(0u) }; \
        uint pts[3] = { 0u, 2u, 4u }; \
        uint start_p = (p.is_first_round != 0u) ? 1u : 0u; \
        if (p.n_ops > 0u) { \
            for (uint pi = start_p; pi < 3u; ++pi) { \
                uint pt = pts[pi]; \
                uint4 a = uint4(0u); \
                for (uint pc = 0u; pc < p.n_ops; ++pc) { \
                    DagOp ins = ops[pc]; \
                    uint op = ins.a & 0xFFu; \
                    uint dst = (ins.a >> 8u) & 0xFFu; \
                    uint i0 = (ins.a >> 16u) & 0xFFu; \
                    uint i1 = (ins.a >> 24u) & 0xFFu; \
                    switch (op) { \
                        case 0u: r[dst] = load_ext_pt(main, main_b0, main_b1, ins.b, has0, has1, pt); break; \
                        case 1u: r[dst] = load_ext_pt(prep, prep_b0, prep_b1, ins.b, has0p, has1p, pt); break; \
                        case 2u: r[dst] = uint4(pv[ins.b], 0u, 0u, 0u); break; \
                        case 3u: r[dst] = uint4(ins.b, 0u, 0u, 0u); break; \
                        case 4u: r[dst] = ext_add(r[i0], r[i1]); break; \
                        case 5u: r[dst] = ext_add_base(r[i0], r[i1].x); break; \
                        case 6u: r[dst] = ext_sub(r[i0], r[i1]); break; \
                        case 7u: r[dst] = ext_sub_base(r[i0], r[i1].x); break; \
                        case 8u: r[dst] = base_sub_ext(r[i0].x, r[i1]); break; \
                        case 9u: r[dst] = ext_neg(r[i0]); break; \
                        case 10u: r[dst] = ext_mul_kara(r[i0], r[i1]); break; \
                        case 11u: r[dst] = ext_mul_base(r[i0], r[i1].x); break; \
                        case 12u: r[dst] = uint4(kb_add(r[i0].x, r[i1].x), 0u, 0u, 0u); break; \
                        case 13u: r[dst] = uint4(kb_sub(r[i0].x, r[i1].x), 0u, 0u, 0u); break; \
                        case 14u: r[dst] = uint4(kb_neg(r[i0].x), 0u, 0u, 0u); break; \
                        case 15u: r[dst] = uint4(kb_mul(r[i0].x, r[i1].x), 0u, 0u, 0u); break; \
                        case 16u: a = ext_add(a, ext_mul_kara(ap[ins.b], r[i0])); break; \
                        default: a = ext_add(a, ext_mul_base(ap[ins.b], r[i0].x)); break; \
                    } \
                } \
                acc[pi] = a; \
            } \
        } \
        uint4 g0 = uint4(0u), g2 = uint4(0u); \
        if (has0) { \
            for (uint i = 0u; i < p.main_w; ++i) { \
                g0 = ext_add(g0, ext_mul_kara(gp[i], main[main_b0 + i])); \
                g2 = ext_add(g2, ext_mul_kara(gp[i], zc_at_2(main, main_b0, main_b1, i, has1))); \
            } \
        } \
        if (has0p) { \
            for (uint i = 0u; i < p.prep_w; ++i) { \
                uint4 w = gp[p.main_w + i]; \
                g0 = ext_add(g0, ext_mul_kara(w, prep[prep_b0 + i])); \
                g2 = ext_add(g2, ext_mul_kara(w, zc_at_2(prep, prep_b0, prep_b1, i, has1p))); \
            } \
        } \
        uint4 g4 = ext_sub(ext_add(g2, g2), g0); \
        uint4 e = eq[q]; \
        y0 = ext_mul_kara(ext_add(acc[0], g0), e); \
        y2 = ext_mul_kara(ext_add(acc[1], g2), e); \
        y4 = ext_mul_kara(ext_add(acc[2], g4), e); \
    } \
    y0 = simd_ext_sum(y0); \
    y2 = simd_ext_sum(y2); \
    y4 = simd_ext_sum(y4); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (slane == 0u) { \
        s0[sgid] = y0; \
        s2[sgid] = y2; \
        s4[sgid] = y4; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0u) { \
        uint4 t0 = s0[0], t2 = s2[0], t4 = s4[0]; \
        for (uint k = 1u; k < TG_SIMDS; ++k) { \
            t0 = ext_add(t0, s0[k]); \
            t2 = ext_add(t2, s2[k]); \
            t4 = ext_add(t4, s4[k]); \
        } \
        partials[3u * tgid] = t0; \
        partials[3u * tgid + 1u] = t2; \
        partials[3u * tgid + 2u] = t4; \
    } \
}

DEFINE_DAG_BASE(zc_dag_base_16, 16)
DEFINE_DAG_BASE(zc_dag_base_64, 64)
DEFINE_DAG_BASE(zc_dag_base_256, 256)
DEFINE_DAG_EXT(zc_dag_ext_16, 16)
DEFINE_DAG_EXT(zc_dag_ext_64, 64)
DEFINE_DAG_EXT(zc_dag_ext_256, 256)
