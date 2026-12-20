// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/sp1-metal-probes/src/shaders.metal (Poseidon2-16 and Merkle tree kernels).
#include "koalabear_field.h"

// ---------------------------------------------------------------------------
// Probe: Poseidon2 width-16 over KoalaBear, D=3, 8 external + 20 internal
// rounds, mirroring p3-poseidon2 (external M4 light MDS + block sums) and
// p3-koala-bear's DiffusionMatrixKoalaBear (shift-based internal diagonal).
// Round constants arrive in Montgomery form via buffer(2): 8*16 external
// (first 4 rounds then last 4), then 20 internal.
// ---------------------------------------------------------------------------

constant uint P2_DIAG_SHIFTS[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15};

inline void p2_mat4(thread uint* x) {
    uint t01 = kb_add(x[0], x[1]);
    uint t23 = kb_add(x[2], x[3]);
    uint t0123 = kb_add(t01, t23);
    uint t01123 = kb_add(t0123, x[1]);
    uint t01233 = kb_add(t0123, x[3]);
    x[3] = kb_add(t01233, kb_double(x[0]));
    x[1] = kb_add(t01123, kb_double(x[2]));
    x[0] = kb_add(t01123, t01);
    x[2] = kb_add(t01233, t23);
}

inline void p2_external(thread uint* s) {
    for (uint i = 0; i < 16; i += 4) {
        p2_mat4(s + i);
    }
    uint sums[4];
    for (uint j = 0; j < 4; j++) {
        sums[j] = kb_add(kb_add(s[j], s[4 + j]), kb_add(s[8 + j], s[12 + j]));
    }
    for (uint i = 0; i < 16; i++) {
        s[i] = kb_add(s[i], sums[i & 3u]);
    }
}

inline void p2_full_round(thread uint* s, constant uint* rc) {
    for (uint i = 0; i < 16; i++) {
        s[i] = kb_cube(kb_add(s[i], rc[i]));
    }
    p2_external(s);
}

// The internal diffusion mirrors DiffusionMatrixKoalaBear::permute_mut, which
// accumulates raw Montgomery values into a 64-bit sum before one reduction;
// here the 64-bit accumulator is two explicit 32-bit limbs (hi stays tiny, so
// kb_redc's hi < P precondition holds).
inline void p2_internal(thread uint* s, uint rc) {
    s[0] = kb_cube(kb_add(s[0], rc));
    uint plo = 0u;
    uint phi = 0u;
    for (uint i = 1; i < 16; i++) {
        plo += s[i];
        phi += (plo < s[i]) ? 1u : 0u;
    }
    uint flo = plo + s[0];
    uint fhi = phi + ((flo < s[0]) ? 1u : 0u);
    uint n0 = kb_neg(s[0]);
    uint slo = plo + n0;
    uint shi = phi + ((slo < n0) ? 1u : 0u);
    uint new0 = kb_redc(shi, slo);
    for (uint i = 1; i < 16; i++) {
        uint v = s[i];
        uint sh = P2_DIAG_SHIFTS[i - 1];
        uint addlo = v << sh;
        uint addhi = (sh == 0u) ? 0u : (v >> (32u - sh));
        uint l = flo + addlo;
        uint h = fhi + addhi + ((l < addlo) ? 1u : 0u);
        s[i] = kb_redc(h, l);
    }
    s[0] = new0;
}

inline void p2_permute(thread uint* s, constant uint* rc) {
    p2_external(s);
    for (uint r = 0; r < 4; r++) {
        p2_full_round(s, rc + r * 16u);
    }
    for (uint r = 0; r < 20; r++) {
        p2_internal(s, rc[128u + r]);
    }
    for (uint r = 4; r < 8; r++) {
        p2_full_round(s, rc + r * 16u);
    }
}

kernel void poseidon2_16(device const uint* in [[buffer(0)]],
                         device uint* out [[buffer(1)]],
                         constant uint* rc [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    uint s[16];
    for (uint i = 0; i < 16; i++) {
        s[i] = in[gid * 16u + i];
    }
    p2_permute(s, rc);
    for (uint i = 0; i < 16; i++) {
        out[gid * 16u + i] = s[i];
    }
}


// ---------------------------------------------------------------------------
// Step 6: the Merkle tree over a committed codeword.
//
// slop commits a tensor by hashing each row of the row-major matrix into a
// digest with `PaddingFreeSponge<KoalaPerm, 16, 8, 8>` and then compressing
// pairs of digests up the tree with `TruncatedPermutation<KoalaPerm, 2, 8, 16>`.
// Both are the same width-16 Poseidon2 permutation, so both are one kernel each
// and neither needs the host between layers: the whole tree is a single
// submission, which is the lesson the challenger spike ended on.
// ---------------------------------------------------------------------------

// One digest per row. Overwrite-mode sponge: absorb the row eight elements at a
// time into the first eight lanes, permuting after each chunk, including a
// short final chunk.
kernel void merkle_leaves(device const uint* rows [[buffer(0)]],
                          device uint* digests [[buffer(1)]],
                          constant uint& width [[buffer(2)]],
                          constant uint& n_rows [[buffer(3)]],
                          constant uint* rc [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= n_rows) {
        return;
    }
    uint s[16];
    for (uint i = 0; i < 16; i++) {
        s[i] = 0u;
    }
    device const uint* row = rows + gid * width;
    uint base = 0u;
    uint remaining = width;
    while (remaining > 0u) {
        uint take = min(8u, remaining);
        for (uint i = 0; i < take; i++) {
            s[i] = row[base + i];
        }
        p2_permute(s, rc);
        remaining -= take;
        base += take;
    }
    for (uint i = 0; i < 8; i++) {
        digests[gid * 8u + i] = s[i];
    }
}

// One layer of the tree: a parent is the first eight lanes of the permutation
// applied to its two children laid end to end.
kernel void merkle_compress(device const uint* children [[buffer(0)]],
                            device uint* parents [[buffer(1)]],
                            constant uint& n_parents [[buffer(2)]],
                            constant uint* rc [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= n_parents) {
        return;
    }
    uint s[16];
    for (uint i = 0; i < 8; i++) {
        s[i] = children[(2u * gid) * 8u + i];
        s[8u + i] = children[(2u * gid + 1u) * 8u + i];
    }
    p2_permute(s, rc);
    for (uint i = 0; i < 8; i++) {
        parents[gid * 8u + i] = s[i];
    }
}

// The commitment is not the Merkle root. slop binds the shape into it:
// `compress([root, hash([log_height, total_width])])`, so a commitment carries
// the dimensions it was made over. A backend that returned the bare root would
// produce commitments the verifier rejects.
kernel void merkle_finalize(device const uint* root [[buffer(0)]],
                            device uint* out [[buffer(1)]],
                            constant uint& log_height [[buffer(2)]],
                            constant uint& total_width [[buffer(3)]],
                            constant uint* rc [[buffer(4)]]) {
    uint s[16];
    for (uint i = 0; i < 16; i++) {
        s[i] = 0u;
    }
    s[0] = log_height;
    s[1] = total_width;
    p2_permute(s, rc);
    uint h[8];
    for (uint i = 0; i < 8; i++) {
        h[i] = s[i];
    }
    for (uint i = 0; i < 8; i++) {
        s[i] = root[i];
        s[8u + i] = h[i];
    }
    p2_permute(s, rc);
    for (uint i = 0; i < 8; i++) {
        out[i] = s[i];
    }
}

// Gathers one tensor's columns into the interleaved row-major layout the leaf
// hash reads. slop hashes the concatenation of every tensor's row, and the
// tensors arrive as separate buffers.
kernel void merkle_gather(device const uint* src [[buffer(0)]],
                          device uint* dst [[buffer(1)]],
                          constant uint& src_width [[buffer(2)]],
                          constant uint& dst_width [[buffer(3)]],
                          constant uint& col_offset [[buffer(4)]],
                          constant uint& n [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    uint r = gid / src_width;
    uint c = gid - r * src_width;
    dst[r * dst_width + col_offset + c] = src[gid];
}
