// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/vendor/sp1-hypercube/src/logup_gkr/metal.rs (Context) — hardened by
// No Big Claims to load build-time embedded metallib under metal_core::compile::lock().
//! Embedded Apple Metal pipelines for KoalaBear LogUp/GKR proving.

use std::sync::{Mutex, OnceLock};

use metal::{Buffer, CommandQueue, ComputePipelineState, Device, MTLResourceOptions};
use metal_core::nocopy;

#[cfg(target_os = "macos")]
const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/koalabear_logup_gkr.metallib"));

/// Shared process-wide Apple Metal device and prebuilt GKR compute pipelines.
pub struct GkrContext {
    pub device: Device,
    pub ext: ComputePipelineState,
    pub base: ComputePipelineState,
    pub fold_ext: ComputePipelineState,
    pub fold_base: ComputePipelineState,
    pub transition_ext: ComputePipelineState,
    pub transition_base: ComputePipelineState,
    pub first_layer: ComputePipelineState,
    pub batch_ext: ComputePipelineState,
    pub batch_base: ComputePipelineState,
    pool: Mutex<Vec<Buffer>>,
}

impl GkrContext {
    fn new() -> Self {
        let device = Device::system_default()
            .expect("mandatory Metal device unavailable for KoalaBear LogUp/GKR");
        let _compiling = metal_core::compile::lock();
        let library = device
            .new_library_with_data(METALLIB)
            .expect("failed to load embedded KoalaBear LogUp/GKR metallib");
        let pso = |name: &str| {
            let f = library
                .get_function(name, None)
                .unwrap_or_else(|e| panic!("missing Metal kernel {name}: {e}"));
            device
                .new_compute_pipeline_state_with_function(&f)
                .unwrap_or_else(|e| panic!("failed to create pipeline for {name}: {e}"))
        };
        Self {
            ext: pso("logup_round_ext"),
            base: pso("logup_round_base"),
            fold_ext: pso("fold_padded_ext"),
            fold_base: pso("fold_padded_base"),
            transition_ext: pso("gkr_transition_ext"),
            transition_base: pso("gkr_transition_base"),
            first_layer: pso("first_layer"),
            batch_ext: pso("logup_round_batch_ext"),
            batch_base: pso("logup_round_batch_base"),
            device,
            pool: Mutex::new(Vec::new()),
        }
    }

    /// Takes a scratch buffer of at least `groups * 3 * 16` bytes from the pool.
    #[must_use]
    pub fn take_partials(&self, groups: usize) -> Buffer {
        let want = (groups * 3 * 16) as u64;
        let mut pool = self.pool.lock().expect("partials pool poisoned");
        if let Some(i) = pool.iter().position(|b| b.length() >= want) {
            return pool.swap_remove(i);
        }
        drop(pool);
        self.device
            .new_buffer(want.max(4096), MTLResourceOptions::StorageModeShared)
    }

    /// Returns a scratch partials buffer to the pool.
    pub fn return_partials(&self, buffer: Buffer) {
        let mut pool = self.pool.lock().expect("partials pool poisoned");
        if pool.len() < 32 {
            pool.push(buffer);
        }
    }

    /// Returns this thread's Metal command queue.
    #[must_use]
    pub fn queue(&self) -> CommandQueue {
        nocopy::thread_queue(&self.device)
    }
}

/// Returns the process-wide embedded LogUp/GKR Metal context.
#[must_use]
pub fn context() -> &'static GkrContext {
    static CTX: OnceLock<GkrContext> = OnceLock::new();
    CTX.get_or_init(GkrContext::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal::MTLSize;
    use metal_core::queue;

    #[test]
    fn loads_all_nine_embedded_gkr_pipelines_and_runs_fold_kernel() {
        let ctx = context();
        assert!(ctx.ext.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.base.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.fold_ext.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.fold_base.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.transition_ext.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.transition_base.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.first_layer.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.batch_ext.max_total_threads_per_threadgroup() >= 256);
        assert!(ctx.batch_base.max_total_threads_per_threadgroup() >= 256);

        // Smoke-test fold_padded_base with alpha = 0 (must select even row verbatim).
        const KB_ONE: u32 = 0x01ff_fffe;
        let input: [u32; 4] = [KB_ONE, 0, 0, KB_ONE];
        let padding: [u32; 2] = [0, 0];
        let alpha: [u32; 4] = [0, 0, 0, 0];
        #[repr(C)]
        struct FoldParams {
            out_rows: u32,
            rows: u32,
            width: u32,
        }
        let params = FoldParams {
            out_rows: 1,
            rows: 2,
            width: 2,
        };
        let b_in = ctx.device.new_buffer_with_data(
            input.as_ptr().cast(),
            std::mem::size_of_val(&input) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let b_pad = ctx.device.new_buffer_with_data(
            padding.as_ptr().cast(),
            std::mem::size_of_val(&padding) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let b_out = ctx
            .device
            .new_buffer(2 * 16, MTLResourceOptions::StorageModeShared);

        let q = ctx.queue();
        let cb = q.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&ctx.fold_base);
        enc.set_buffer(0, Some(&b_in), 0);
        enc.set_buffer(1, Some(&b_pad), 0);
        enc.set_buffer(2, Some(&b_out), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<FoldParams>() as u64,
            (&params as *const FoldParams).cast(),
        );
        enc.set_bytes(4, 16, alpha.as_ptr().cast());
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
        queue::submit_stage(cb, "logup", ctx.device.name(), 1, "op=gkr-unit-test").unwrap();

        let out = unsafe { std::slice::from_raw_parts(b_out.contents().cast::<[u32; 4]>(), 2) };
        assert_eq!(out[0], [KB_ONE, 0, 0, 0]);
        assert_eq!(out[1], [0, 0, 0, 0]);
    }
}
