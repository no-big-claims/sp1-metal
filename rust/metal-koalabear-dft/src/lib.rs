// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/vendor/slop-dft/src/metal.rs — hardened by No Big Claims with build-time
// embedded metallib, mandatory GPU execution (no CPU disable switch or silent
// device fallback), NSError completion checks, and metal-dispatch-hooks telemetry.
//! Reed-Solomon decimation-in-frequency encoding over KoalaBear on Apple Metal.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use metal_core::stats::{self, Output, Phase};
use metal_core::{nocopy, queue};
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

#[cfg(target_os = "macos")]
const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/koalabear_dft.metallib"));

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

fn context() -> &'static Context {
    static CTX: OnceLock<Context> = OnceLock::new();
    CTX.get_or_init(|| {
        let device =
            Device::system_default().expect("mandatory Metal device unavailable for KoalaBear DFT");
        let start = std::time::Instant::now();
        let _compiling = metal_core::compile::lock();
        let library = device
            .new_library_with_data(METALLIB)
            .expect("failed to load embedded KoalaBear DFT metallib");
        let pso = |name: &str| {
            let f = library
                .get_function(name, None)
                .unwrap_or_else(|e| panic!("missing Metal kernel {name}: {e}"));
            device
                .new_compute_pipeline_state_with_function(&f)
                .unwrap_or_else(|e| panic!("failed to create pipeline for {name}: {e}"))
        };
        let ctx = Context {
            spread: pso("dif_spread"),
            stage: pso("dif_stage"),
            stage4: pso("dif_stage4"),
            tail: pso("dif_tail"),
            twiddles: Mutex::new(HashMap::new()),
            device,
        };
        stats::record_compile(start.elapsed().as_secs_f64());
        ctx
    })
}

/// Parity-check toggle (`SP1_METAL_ENCODE=check` runs both GPU and CPU and compares).
/// Disabling GPU execution is intentionally unsupported.
fn check_enabled() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK.get_or_init(|| std::env::var("SP1_METAL_ENCODE").as_deref() == Ok("check"))
}

/// Whether the tiled tail applies: it needs its six stages to be below the ones
/// the spread already did, and a whole number of tiles in both directions.
fn tail_applies(n: usize, cols: usize, log_blowup: usize) -> bool {
    n.is_multiple_of(TILE_ROWS)
        && cols.is_multiple_of(TILE_COLS)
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
) -> usize {
    let mut dispatches = 0usize;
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
    dispatches += 1;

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
        dispatches += 1;
    }
    while s > lowest {
        params.log_m = (s - 1) as u32;
        enc.set_compute_pipeline_state(&ctx.stage4);
        enc.set_buffer(0, Some(dst), 0);
        enc.set_buffer(1, Some(tw), 0);
        set_params(enc, 2, &params);
        dispatch_2d(enc, cols as u64, (n / 4) as u64);
        dispatches += 1;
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
        dispatches += 1;
    }
    dispatches
}

/// Whether this call matches the exact KoalaBear BitReversed DFT shape handled on GPU.
fn eligible<F: TwoAdicField>(
    rows: usize,
    cols: usize,
    shift: F,
    log_blowup: usize,
    bit_reversed: bool,
    dim: usize,
) -> bool {
    if TypeId::of::<F>() != TypeId::of::<p3_koala_bear::KoalaBear>() {
        return false;
    }
    if dim != 0 || !bit_reversed || shift != F::one() {
        return false;
    }
    log_blowup >= 1
        && rows >= 2
        && rows.is_power_of_two()
        && cols > 0
        && rows
            .checked_mul(cols)
            .is_some_and(|cells| cells >= MIN_CELLS)
}

/// Validates input/output sizes against the 32-bit `uint` element indexing used
/// by `dif_spread`, `dif_stage`, `dif_stage4`, and `dif_tail`.
fn validate_dft_bounds(rows: usize, cols: usize, log_blowup: usize) -> (usize, usize, usize) {
    let src_cells = rows.checked_mul(cols).expect("DFT input size overflow");
    let blowup_u32 = u32::try_from(log_blowup).expect("DFT log_blowup overflow");
    assert!(blowup_u32 < 32, "DFT log_blowup exceeds u32 shift range");
    let n = rows
        .checked_shl(blowup_u32)
        .expect("DFT codeword height overflow");
    let total = n.checked_mul(cols).expect("DFT codeword size overflow");
    u32::try_from(n).expect("DFT codeword height exceeds u32 shader index range");
    u32::try_from(cols).expect("DFT column count exceeds u32 shader index range");
    u32::try_from(total).expect("DFT codeword element count exceeds u32 shader index range");
    (src_cells, n, total)
}

/// Runs the encode on the GPU, writing `((rows << log_blowup) * cols)` elements into `dst_ptr`.
///
/// Returns `false` only for unsupported shapes/fields or below `MIN_CELLS`. For all
/// eligible KoalaBear transforms, Metal execution is mandatory and panics on GPU,
/// shader 32-bit index overflow, or dispatch-observer failure.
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
        let ctx = context();
        let (src_cells, n, total) = validate_dft_bounds(rows, cols, log_blowup);
        assert_eq!(src.len(), src_cells, "source length mismatch");
        assert!(dst_cap >= total, "destination has no room for the codeword");
        let _phase = stats::enter(Phase::Commit);

        let in_bytes = src_cells.checked_mul(4).expect("DFT input bytes overflow");
        let out_bytes = total.checked_mul(4).expect("DFT output bytes overflow");
        let b_src = nocopy::read_only(
            &ctx.device,
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), in_bytes),
        );
        let (b_dst, direct) = nocopy::write_into_raw(&ctx.device, dst_ptr.cast::<u8>(), out_bytes);
        let tw = twiddles::<F>(ctx, n);

        let queue = nocopy::thread_queue(&ctx.device);
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        let dispatches = encode_dif(enc, ctx, &b_src, &b_dst, &tw, rows, cols, log_blowup);
        enc.end_encoding();

        let context_str =
            format!("op=koalabear_dft rows={rows} cols={cols} log_blowup={log_blowup}");
        queue::submit_stage_or_panic(cb, "dft", ctx.device.name(), dispatches, &context_str);

        if !direct {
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
    check_enabled()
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
    use std::sync::{Arc, Mutex};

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
        check_shape(256, 128, 2);
    }

    #[test]
    fn non_tiled_shape_matches_p3_dft() {
        check_shape(512, 37, 2);
    }

    #[test]
    fn blowup_one_shape_matches_p3_dft() {
        check_shape(512, 64, 1);
    }

    static HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn notifies_dft_dispatch_hook_and_not_inner_merkle() {
        let _guard = HOOK_TEST_LOCK.lock().unwrap();
        let stages = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&stages);
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |dispatch| {
            sink.lock().unwrap().push(dispatch.stage.to_string());
            Ok(())
        })));
        let rows = 256;
        let cols = 64;
        let src = vec![KoalaBear::from_canonical_u32(3); rows * cols];
        let mut out = Vec::<KoalaBear>::with_capacity((rows << 2) * cols);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            coset_dft_into_raw(
                &src,
                rows,
                cols,
                out.as_mut_ptr(),
                out.capacity(),
                KoalaBear::one(),
                2,
                true,
                0,
            )
        }));
        metal_dispatch_hooks::set_dispatch_observer(None);
        assert!(res.expect("DFT dispatch should succeed"));
        let observed = stages.lock().unwrap();
        assert!(
            observed.iter().any(|s| s == "dft"),
            "expected dft hook, got {observed:?}"
        );
        assert!(
            !observed.iter().any(|s| s == "inner-merkle"),
            "standalone DFT must never emit inner-merkle hook, got {observed:?}"
        );
    }

    #[test]
    fn below_cutoff_emits_no_dispatch_hooks() {
        let _guard = HOOK_TEST_LOCK.lock().unwrap();
        let stages = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&stages);
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |dispatch| {
            sink.lock().unwrap().push(dispatch.stage.to_string());
            Ok(())
        })));
        let rows = 8;
        let cols = 4;
        let src = vec![KoalaBear::from_canonical_u32(3); rows * cols];
        let mut out = Vec::<KoalaBear>::with_capacity((rows << 2) * cols);
        let ran = unsafe {
            coset_dft_into_raw(
                &src,
                rows,
                cols,
                out.as_mut_ptr(),
                out.capacity(),
                KoalaBear::one(),
                2,
                true,
                0,
            )
        };
        metal_dispatch_hooks::set_dispatch_observer(None);
        assert!(!ran, "shape below MIN_CELLS should decline GPU");
        assert!(
            stages.lock().unwrap().is_empty(),
            "declined DFT must emit zero dispatch hooks"
        );
    }

    #[test]
    #[should_panic(expected = "DFT codeword element count exceeds u32 shader index range")]
    fn rejects_codeword_exceeding_u32_shader_index_range() {
        // rows = 1<<20, log_blowup = 2 -> n = 1<<22; cols = 1024 -> total = 1<<32 > u32::MAX.
        let _ = validate_dft_bounds(1usize << 20, 1024, 2);
    }

    #[test]
    #[should_panic(expected = "DFT codeword height exceeds u32 shader index range")]
    fn rejects_codeword_height_exceeding_u32_shader_index_range() {
        // rows = 1<<31, log_blowup = 1 -> n = 1<<32 > u32::MAX.
        let _ = validate_dft_bounds(1usize << 31, 1, 1);
    }

    #[test]
    fn eligible_handles_multiplication_overflow_without_panicking() {
        assert!(!eligible(
            1usize << 40,
            1usize << 30,
            KoalaBear::one(),
            2,
            true,
            0
        ));
    }
}
