// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/sp1-metal-probes/src/commit.rs and probes/poseidon2.rs.
//! slop's Merkle tree commitment, built on the GPU.
//!
//! What this reproduces exactly, because the commitment has to match:
//!
//! - the leaf layer is padded to a power of two with **zero** digests, which is
//!   what `first_digest_layer` does for rows past the matrix height;
//! - a leaf absorbs every tensor's row in order, so tensors are gathered into
//!   one interleaved buffer first;
//! - every layer is kept, since they are the prover data the opening proofs
//!   walk.
//!
//! The final `compress([root, hash([log_height, total_width])])` is left to the
//! caller on the CPU: it is two permutations, and doing it with slop's own
//! hasher removes any chance of the commitment differing.

use std::sync::OnceLock;

use metal::{Buffer, CommandQueue, ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use metal_core::{handoff, nocopy, queue, stats};
use slop_algebra::PrimeField32;
use slop_koala_bear::{
    KoalaBear, KoalaBear_BEGIN_EXT_CONSTS, KoalaBear_END_EXT_CONSTS, KoalaBear_PARTIAL_CONSTS,
};

const THREADS: u64 = 256;
const KB_P: u64 = 0x7f00_0001;

fn to_monty(x: KoalaBear) -> u32 {
    (((x.as_canonical_u32() as u64) << 32) % KB_P) as u32
}

/// Round constants in kernel layout: 4 beginning full rounds (16 each), then
/// 4 ending full rounds (16 each), then 20 partial-round constants; all in
/// Montgomery form.
fn rc_monty() -> Vec<u32> {
    let mut rc = Vec::with_capacity(8 * 16 + 20);
    for round in KoalaBear_BEGIN_EXT_CONSTS.iter() {
        rc.extend(round.iter().map(|&c| to_monty(c)));
    }
    for round in KoalaBear_END_EXT_CONSTS.iter() {
        rc.extend(round.iter().map(|&c| to_monty(c)));
    }
    rc.extend(KoalaBear_PARTIAL_CONSTS.iter().map(|&c| to_monty(c)));
    rc
}

fn shader_src() -> String {
    let header = include_str!("../../../kernels/metal/shaders/koalabear_field.h");
    let body = include_str!("../../../kernels/metal/shaders/koalabear_merkle.metal");
    let body = body.replace("#include \"koalabear_field.h\"", "");
    format!("{header}\n{body}")
}

struct Context {
    device: Device,
    gather: ComputePipelineState,
    leaves: ComputePipelineState,
    compress: ComputePipelineState,
    round_constants: Buffer,
}

impl Context {
    fn queue(&self) -> CommandQueue {
        nocopy::thread_queue(&self.device)
    }
}

fn context() -> &'static Context {
    static CTX: OnceLock<Context> = OnceLock::new();
    CTX.get_or_init(|| {
        let device = Device::system_default().expect("no Metal device found");
        let _compiling = metal_core::compile::lock();
        let library = device
            .new_library_with_source(&shader_src(), &metal::CompileOptions::new())
            .expect("shader compilation failed");
        let pso = |name: &str| {
            let f = library.get_function(name, None).expect("kernel not found");
            device
                .new_compute_pipeline_state_with_function(&f)
                .expect("pipeline")
        };
        let rc = rc_monty();
        let round_constants = device.new_buffer_with_data(
            rc.as_ptr().cast(),
            std::mem::size_of_val(rc.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        Context {
            gather: pso("merkle_gather"),
            leaves: pso("merkle_leaves"),
            compress: pso("merkle_compress"),
            round_constants,
            device,
        }
    })
}

/// Whether this build can reach a Metal device at all.
#[must_use]
pub fn available() -> bool {
    Device::system_default().is_some()
}

fn set_u32(enc: &metal::ComputeCommandEncoderRef, index: u64, v: u32) {
    enc.set_bytes(index, 4, (&v as *const u32).cast());
}

fn dispatch(enc: &metal::ComputeCommandEncoderRef, n: u64) {
    enc.dispatch_thread_groups(
        MTLSize::new(n.div_ceil(THREADS), 1, 1),
        MTLSize::new(THREADS, 1, 1),
    );
}

/// Takes a slice of Montgomery words without copying when it can.
fn upload(device: &Device, words: &[u32]) -> Buffer {
    let bytes = std::mem::size_of_val(words);
    let start = std::time::Instant::now();
    if let Some(buffer) = handoff::take(words.as_ptr().cast(), bytes) {
        stats::record_input(stats::Input::Resident, bytes, 0);
        return buffer;
    }
    if bytes > 0 && nocopy::takeable(words.as_ptr().cast()) {
        stats::record_input(stats::Input::Wrapped, bytes, 0);
        return device.new_buffer_with_bytes_no_copy(
            words.as_ptr().cast(),
            bytes as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );
    }
    queue::drain();
    let buffer = device.new_buffer_with_data(
        words.as_ptr().cast(),
        bytes.max(1) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    stats::record_input(
        stats::Input::Copied,
        bytes,
        start.elapsed().as_nanos() as u64,
    );
    buffer
}

/// Builds every digest layer of the tree slop would build, bottom up.
///
/// `tensors` gives each tensor's Montgomery words and its width; all of them
/// have `rows` rows, which is what upstream asserts before committing. Layer
/// zero has `rows.next_power_of_two()` entries; the last has one.
///
/// Returns `None` when there is nothing to commit to, leaving the caller to
/// fall back to the CPU committer.
#[must_use]
pub fn digest_layers(tensors: &[(&[u32], usize)], rows: usize) -> Option<Vec<Vec<[u32; 8]>>> {
    if rows == 0 || tensors.is_empty() {
        return None;
    }
    let total_width: usize = tensors.iter().map(|(_, w)| *w).sum();
    if total_width == 0 {
        return None;
    }
    metal::objc::rc::autoreleasepool(|| {
        let ctx = context();
        let padded = rows.next_power_of_two();
        let mut layers: Vec<Vec<[u32; 8]>> = (0..=padded.trailing_zeros())
            .map(|l| {
                let n = padded >> l;
                let mut v: Vec<[u32; 8]> = Vec::with_capacity(n);
                // SAFETY: the kernels write every digest before anything reads
                // them, except the padded tail of layer zero, zeroed below.
                unsafe { v.set_len(n) };
                v
            })
            .collect();
        let mut direct = Vec::with_capacity(layers.len());
        let levels: Vec<Buffer> = layers
            .iter_mut()
            .map(|v| {
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        v.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(v.as_slice()),
                    )
                };
                // SAFETY: the buffer is read and written only by the dispatches
                // below, which are awaited before the vectors are read.
                let (buffer, aliased) = unsafe { nocopy::write_into(&ctx.device, bytes) };
                direct.push(aliased);
                buffer
            })
            .collect();

        if padded > rows {
            // SAFETY: shared storage is host-writable, and this is inside the buffer.
            unsafe {
                let base = levels[0].contents().cast::<u32>().add(rows * 8);
                std::ptr::write_bytes(base, 0, (padded - rows) * 8);
            }
        }

        let uploaded: Vec<Buffer> = tensors
            .iter()
            .map(|(words, _)| upload(&ctx.device, words))
            .collect();
        let gathered = if tensors.len() == 1 {
            None
        } else {
            Some(ctx.device.new_buffer(
                (rows * total_width * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            ))
        };

        let queue = ctx.queue();
        let cb = queue.new_command_buffer();
        if let Some(dst) = &gathered {
            let mut col = 0usize;
            for ((_, width), src) in tensors.iter().zip(uploaded.iter()) {
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(&ctx.gather);
                enc.set_buffer(0, Some(src), 0);
                enc.set_buffer(1, Some(dst), 0);
                set_u32(enc, 2, *width as u32);
                set_u32(enc, 3, total_width as u32);
                set_u32(enc, 4, col as u32);
                set_u32(enc, 5, (rows * width) as u32);
                dispatch(enc, (rows * width) as u64);
                enc.end_encoding();
                col += width;
            }
        }
        let rows_buf = gathered.as_ref().unwrap_or(&uploaded[0]);
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&ctx.leaves);
        enc.set_buffer(0, Some(rows_buf), 0);
        enc.set_buffer(1, Some(&levels[0]), 0);
        set_u32(enc, 2, total_width as u32);
        set_u32(enc, 3, rows as u32);
        enc.set_buffer(4, Some(&ctx.round_constants), 0);
        dispatch(enc, rows as u64);
        enc.end_encoding();
        for l in 1..levels.len() {
            let parents = padded >> l;
            let enc = cb.new_compute_command_encoder();
            enc.set_compute_pipeline_state(&ctx.compress);
            enc.set_buffer(0, Some(&levels[l - 1]), 0);
            enc.set_buffer(1, Some(&levels[l]), 0);
            set_u32(enc, 2, parents as u32);
            enc.set_buffer(3, Some(&ctx.round_constants), 0);
            dispatch(enc, parents as u64);
            enc.end_encoding();
        }
        queue::submit(cb);

        let start = std::time::Instant::now();
        let mut copied = 0usize;
        for ((layer, buf), aliased) in layers.iter_mut().zip(levels.iter()).zip(direct) {
            if aliased {
                continue;
            }
            let bytes = std::mem::size_of_val(layer.as_slice());
            copied += bytes;
            // SAFETY: the kernels wrote eight words per digest into a buffer of
            // exactly this size.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buf.contents().cast::<u8>(),
                    layer.as_mut_ptr().cast::<u8>(),
                    bytes,
                );
            }
        }
        if copied > 0 {
            stats::record_output(
                stats::Output::Staged,
                copied,
                start.elapsed().as_nanos() as u64,
            );
        }
        Some(layers)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use slop_algebra::AbstractField;
    use slop_challenger::IopCtx;
    use slop_koala_bear::KoalaBearDegree4Duplex;
    use slop_symmetric::{CryptographicHasher, PseudoCompressionFunction};

    fn words(xs: &[KoalaBear]) -> &[u32] {
        unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u32>(), xs.len()) }
    }

    fn digest_words(d: &[KoalaBear; 8]) -> [u32; 8] {
        let w = words(d.as_slice());
        std::array::from_fn(|i| w[i])
    }

    fn check(widths: &[usize], rows: usize) {
        let (hasher, compressor) = KoalaBearDegree4Duplex::default_hasher_and_compressor();
        let mut seed = 1u32;
        let tensors: Vec<(Vec<KoalaBear>, usize)> = widths
            .iter()
            .map(|&width| {
                let vals: Vec<KoalaBear> = (0..rows * width)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        KoalaBear::from_canonical_u32(seed % 0x7f00_0001)
                    })
                    .collect();
                (vals, width)
            })
            .collect();

        // Build CPU reference layers matching slop_merkle_tree::first_digest_layer + compress.
        let padded = rows.next_power_of_two();
        let mut cpu_layers: Vec<Vec<[KoalaBear; 8]>> = Vec::new();
        let mut leaves = vec![[KoalaBear::zero(); 8]; padded];
        for r in 0..rows {
            let mut row = Vec::new();
            for (vals, width) in &tensors {
                row.extend_from_slice(&vals[r * width..(r + 1) * width]);
            }
            leaves[r] = hasher.hash_iter(row);
        }
        cpu_layers.push(leaves);
        while cpu_layers.last().unwrap().len() > 1 {
            let prev = cpu_layers.last().unwrap();
            let next: Vec<[KoalaBear; 8]> = prev
                .chunks_exact(2)
                .map(|pair| compressor.compress([pair[0], pair[1]]))
                .collect();
            cpu_layers.push(next);
        }

        let borrowed: Vec<(&[u32], usize)> = tensors
            .iter()
            .map(|(vals, width)| (words(vals), *width))
            .collect();
        let layers = digest_layers(&borrowed, rows).expect("metal commit");

        assert_eq!(layers.len(), cpu_layers.len());
        for (l, (got, want)) in layers.iter().zip(cpu_layers.iter()).enumerate() {
            assert_eq!(got.len(), want.len(), "layer {l} length");
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(*g, digest_words(w), "layer {l} digest {i}");
            }
        }
    }

    #[test]
    fn one_tensor_matches_slop() {
        check(&[13], 1024);
    }

    #[test]
    fn several_tensors_are_hashed_in_order() {
        check(&[5, 8, 3], 512);
    }

    #[test]
    fn a_height_that_is_not_a_power_of_two_pads_with_zero_digests() {
        check(&[7], 1000);
    }

    #[test]
    fn a_single_row_still_builds_a_tree() {
        check(&[16], 1);
    }

    #[test]
    fn a_wide_row_absorbs_in_several_chunks() {
        check(&[40], 256);
    }
}
