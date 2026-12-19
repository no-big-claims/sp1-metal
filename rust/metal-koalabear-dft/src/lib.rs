// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/vendor/slop-dft/src/metal.rs.
//! The Reed-Solomon encode, on the GPU.
//!
//! What upstream computes is not a coset LDE. `dft(src, log_blowup,
//! BitReversed, 0)` zero-pads each column to `rows << log_blowup`, takes a
//! forward DFT, and bit-reverses the rows. Decimation-in-frequency takes
//! natural-order input to bit-reversed output as it stands, so matching that
//! convention costs no permutation: the kernels are Gentleman-Sande and the
//! result is equal to upstream's element for element.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use metal_core::stats::{self, Input, Output, Phase};
use metal_core::{handoff, nocopy, queue};
use slop_algebra::TwoAdicField;

/// Threads per threadgroup, matching the tiled kernel's assumption of 256.
const THREADS: u64 = 256;

/// Rows and columns of the tile `dif_tail` holds in threadgroup memory, and how
/// many stages it runs while it is resident. Must match the shader.
const TILE_ROWS: usize = 64;
const TILE_COLS: usize = 64;
const TILE_STAGES: usize = 6;

/// Below this a dispatch and its round trip cost more than the transform saves.
const MIN_CELLS: usize = 1 << 14;

/// Kernel parameters, matching `DifParams` in the shader.
#[repr(C)]
#[derive(Clone, Copy)]
struct DifParams {
    log_n: u32,
    log_m: u32,
    cols: u32,
    log_blowup: u32,
}

struct Context {
    device: Device,
    spread: ComputePipelineState,
    stage: ComputePipelineState,
    stage4: ComputePipelineState,
    tail: ComputePipelineState,
    twiddles: Mutex<HashMap<usize, Buffer>>,
}

fn shader_source() -> String {
    let header = include_str!("../../../kernels/metal/shaders/koalabear_field.h");
    let body = include_str!("../../../kernels/metal/shaders/koalabear_dft.metal");
    let body = body.replace("#include \"koalabear_field.h\"", "");
    format!("{header}\n{body}")
}

fn context() -> Option<&'static Context> {
    static CTX: OnceLock<Option<Context>> = OnceLock::new();
    CTX.get_or_init(|| {
        let device = Device::system_default()?;
        let start = std::time::Instant::now();
        let _compiling = metal_core::compile::lock();
        let library = device
            .new_library_with_source(&shader_source(), &metal::CompileOptions::new())
            .ok()?;
        stats::record_compile(start.elapsed().as_secs_f64());
        let pso = |name: &str| -> Option<ComputePipelineState> {
            let f = library.get_function(name, None).ok()?;
            device.new_compute_pipeline_state_with_function(&f).ok()
        };
        Some(Context {
            spread: pso("dif_spread")?,
            stage: pso("dif_stage")?,
            stage4: pso("dif_stage4")?,
            tail: pso("dif_tail")?,
            twiddles: Mutex::new(HashMap::new()),
            device,
        })
    })
    .as_ref()
}

/// How the encode is switched, read once.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Cpu,
    Gpu,
    /// Run both and compare every codeword, which is slower than either.
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SP1_METAL_ENCODE").as_deref() {
        Ok("0") => Mode::Cpu,
        Ok("check") => Mode::Check,
        _ => Mode::Gpu,
    })
}

/// Whether the tiled tail applies: it needs its six stages to be below the ones
/// the spread already did, and a whole number of tiles in both directions.
fn tail_applies(n: usize, cols: usize, log_blowup: usize) -> bool {
    n % TILE_ROWS == 0
        && cols % TILE_COLS == 0
        && n.trailing_zeros() as usize >= TILE_STAGES + log_blowup
}

/// `w_n^j` for `j < n / 2`, in the Montgomery words the kernels read.
fn twiddle_words<F: TwoAdicField>(n: usize) -> Vec<u32> {
    let root = F::two_adic_generator(n.trailing_zeros() as usize);
    let mut cur = F::one();
    let mut w = Vec::with_capacity(n / 2);
    for _ in 0..n / 2 {
        w.push(cur);
        cur *= root;
    }
    // SAFETY: `F` is KoalaBear, checked by the caller, which is `repr(transparent)`
    // over the `u32` Montgomery word these kernels compute in.
    let mut w = std::mem::ManuallyDrop::new(w);
    unsafe { Vec::from_raw_parts(w.as_mut_ptr().cast::<u32>(), w.len(), w.capacity()) }
}

/// This height's twiddle table, built on first use and kept.
fn twiddles<F: TwoAdicField>(ctx: &Context, n: usize) -> Buffer {
    let mut cache = ctx.twiddles.lock().expect("twiddle cache poisoned");
    cache
        .entry(n)
        .or_insert_with(|| {
            let words = twiddle_words::<F>(n);
            ctx.device.new_buffer_with_data(
                words.as_ptr().cast(),
                (words.len() * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        })
        .clone()
}

fn set_params(enc: &ComputeCommandEncoderRef, index: u64, p: &DifParams) {
    enc.set_bytes(
        index,
        std::mem::size_of::<DifParams>() as u64,
        (p as *const DifParams).cast(),
    );
}

fn dispatch_2d(enc: &ComputeCommandEncoderRef, cols: u64, rows: u64) {
    let tw = THREADS.min(cols.max(1));
    let th = (THREADS / tw).max(1).min(rows.max(1));
    enc.dispatch_threads(MTLSize::new(cols, rows, 1), MTLSize::new(tw, th, 1));
}

#[allow(clippy::too_many_arguments)]
fn encode_dif(
    enc: &ComputeCommandEncoderRef,
    ctx: &Context,
    src: &Buffer,
    dst: &Buffer,
    tw: &Buffer,
    rows: usize,
    cols: usize,
    log_blowup: usize,
) {
    let n = rows << log_blowup;
    let log_n = n.trailing_zeros() as usize;
    let mut params = DifParams {
        log_n: log_n as u32,
        log_m: 0,
        cols: cols as u32,
        log_blowup: log_blowup as u32,
    };
    enc.set_compute_pipeline_state(&ctx.spread);
    enc.set_buffer(0, Some(src), 0);
    enc.set_buffer(1, Some(dst), 0);
    enc.set_buffer(2, Some(tw), 0);
    set_params(enc, 3, &params);
    dispatch_2d(enc, cols as u64, rows as u64);

    let lowest = if tail_applies(n, cols, log_blowup) {
        TILE_STAGES
    } else {
        0
    };
    let mut s = log_n - log_blowup;
    if (s - lowest) % 2 == 1 {
        s -= 1;
        params.log_m = s as u32;
        enc.set_compute_pipeline_state(&ctx.stage);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(tw), 0);
        set_params(enc, 2, &params);
        dispatch_2d(enc, cols as u64, (n / 2) as u64);
    }
    while s > lowest {
        params.log_m = (s - 1) as u32;
        enc.set_compute_pipeline_state(&ctx.stage4);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(tw), 0);
        set_params(enc, 2, &params);
        dispatch_2d(enc, cols as u64, (n / 4) as u64);
        s -= 2;
    }
    if lowest > 0 {
        params.log_m = 0;
        enc.set_compute_pipeline_state(&ctx.tail);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(tw), 0);
        set_params(enc, 2, &params);
        enc.dispatch_thread_groups(
            MTLSize::new((cols / TILE_COLS) as u64, (n / TILE_ROWS) as u64, 1),
            MTLSize::new(THREADS, 1, 1),
        );
    }
}

/// Whether this call is one the kernels compute exactly.
fn eligible<F: TwoAdicField>(
    rows: usize,
    cols: usize,
    shift: F,
    log_blowup: usize,
    bit_reversed: bool,
    dim: usize,
) -> bool {
    if mode() == Mode::Cpu || TypeId::of::<F>() != TypeId::of::<p3_koala_bear::KoalaBear>() {
        return false;
    }
    if dim != 0 || !bit_reversed || shift != F::one() {
        return false;
    }
    log_blowup >= 1 && rows >= 2 && rows.is_power_of_two() && cols > 0 && rows * cols >= MIN_CELLS
}

/// Runs the encode on the GPU, writing `((rows << log_blowup) * cols)` elements into `dst_ptr`.
///
/// # Safety
/// `dst_ptr` must point to uniquely borrowed writable memory with room for at least
/// `(rows << log_blowup) * cols` elements of type `F`. When this function returns `true`,
/// every one of those elements has been initialized.
#[allow(clippy::too_many_arguments)]
pub unsafe fn coset_dft_into_raw<F: TwoAdicField>(
    src: &[F],
    rows: usize,
    cols: usize,
    dst_ptr: *mut F,
    dst_cap: usize,
    shift: F,
    log_blowup: usize,
    bit_reversed: bool,
    dim: usize,
) -> bool {
    metal::objc::rc::autoreleasepool(|| {
        if !eligible(rows, cols, shift, log_blowup, bit_reversed, dim) {
            return false;
        }
        let Some(ctx) = context() else {
            return false;
        };
        assert_eq!(src.len(), rows * cols, "source length mismatch");
        let n = rows << log_blowup;
        let total = n * cols;
        assert!(dst_cap >= total, "destination has no room for the codeword");
        let _phase = stats::enter(Phase::Commit);

        let in_bytes = rows * cols * 4;
        let out_bytes = n * cols * 4;
        let start = std::time::Instant::now();
        let b_src = nocopy::read_only(
            &ctx.device,
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), in_bytes),
        );
        let upload = start.elapsed().as_nanos() as u64;
        stats::record_input(
            if nocopy::takeable(src.as_ptr().cast()) {
                Input::Wrapped
            } else {
                Input::Copied
            },
            in_bytes,
            upload,
        );
        let (b_dst, direct) = nocopy::write_into(
            &ctx.device,
            std::slice::from_raw_parts_mut(dst_ptr.cast::<u8>(), out_bytes),
        );
        if direct {
            handoff::keep(dst_ptr.cast::<u8>(), out_bytes, &b_dst);
        }
        let tw = twiddles::<F>(ctx, n);

        let queue = nocopy::thread_queue(&ctx.device);
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        encode_dif(enc, ctx, &b_src, &b_dst, &tw, rows, cols, log_blowup);
        enc.end_encoding();
        if direct && !checking() {
            queue::submit_deferred(cb);
            stats::record_output(Output::Direct, out_bytes, 0);
        } else {
            queue::submit(cb);
        }

        if direct {
            if checking() {
                stats::record_output(Output::Direct, out_bytes, 0);
            }
        } else {
            let start = std::time::Instant::now();
            std::ptr::copy_nonoverlapping(
                b_dst.contents().cast::<u8>(),
                dst_ptr.cast::<u8>(),
                out_bytes,
            );
            stats::record_output(Output::Staged, out_bytes, start.elapsed().as_nanos() as u64);
        }
        true
    })
}

/// Whether every codeword should also be computed on the CPU and compared.
#[must_use]
pub fn checking() -> bool {
    mode() == Mode::Check
}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
    use p3_matrix::bitrev::BitReversableMatrix;
    use p3_matrix::dense::RowMajorMatrix;
    use p3_matrix::Matrix;
    use slop_algebra::AbstractField;
    use slop_koala_bear::KoalaBear;

    fn check_shape(rows: usize, cols: usize, log_blowup: usize) {
        assert_eq!(
            TypeId::of::<KoalaBear>(),
            TypeId::of::<p3_koala_bear::KoalaBear>()
        );
        let mut seed = 42u32;
        let src: Vec<KoalaBear> = (0..rows * cols)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                KoalaBear::from_canonical_u32(seed % 0x7f00_0001)
            })
            .collect();

        let dft = Radix2DitParallel;
        let mut padded = src.clone();
        padded.resize(src.len() << log_blowup, KoalaBear::zero());
        let mat = RowMajorMatrix::new(padded, cols);
        let expected = dft
            .coset_dft_batch(mat, KoalaBear::one())
            .bit_reverse_rows()
            .to_row_major_matrix();

        let total = (rows << log_blowup) * cols;
        let mut out: Vec<KoalaBear> = Vec::with_capacity(total);
        let ran = unsafe {
            coset_dft_into_raw(
                &src,
                rows,
                cols,
                out.as_mut_ptr(),
                out.capacity(),
                KoalaBear::one(),
                log_blowup,
                true,
                0,
            )
        };
        assert!(ran, "expected GPU encode to run for ({rows}, {cols})");
        unsafe { out.set_len(total) };
        assert_eq!(out, expected.values);
    }

    #[test]
    fn tiled_tail_shape_matches_p3_dft() {
        // rows=256, cols=128, log_blowup=2 -> n=1024, uses dif_tail (64x64) + dif_stage4.
        check_shape(256, 128, 2);
    }

    #[test]
    fn non_tiled_shape_matches_p3_dft() {
        // cols=37 (not multiple of 64), log_blowup=2 -> exercises odd radix-2 + radix-4 without tail.
        check_shape(512, 37, 2);
    }

    #[test]
    fn blowup_one_shape_matches_p3_dft() {
        // log_blowup=1, even stages + tiled tail.
        check_shape(512, 64, 1);
    }
}
