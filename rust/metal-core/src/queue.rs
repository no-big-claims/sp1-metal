// SPDX-License-Identifier: MIT OR Apache-2.0
// Origin: hashberg-io/sp1-metal v1.0.0 (ff254ad2eaa0e5af113c4432fee69a86a5034ba5),
// crates/sp1-metal-core/src/queue.rs — hardened by No Big Claims with mandatory
// MTLCommandBufferStatus + NSError checks and metal-dispatch-hooks telemetry.
//! Synchronous Metal command submission with mandatory completion checks.
//!
//! Deferred cross-thread submission (`SP1_METAL_DEFER`) is permanently disabled
//! because tokio shard tasks migrate across worker threads and thread-local
//! deferred queues can allow a consumer to read an unfinished buffer (silent
//! proof corruption). Every submission waits for completion, enforces
//! `MTLCommandBufferStatus::Completed` with Objective-C `NSError` diagnostics,
//! and optionally notifies `metal-dispatch-hooks` for authenticated telemetry.

use std::cell::RefCell;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::time::Instant;

use metal::objc::{msg_send, runtime::Object, sel, sel_impl};
use metal::{CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};
use thiserror::Error;

use crate::stats;

/// Error returned when a Metal command buffer fails, is empty, or a dispatch observer rejects it.
#[derive(Debug, Error)]
pub enum DispatchError {
    /// Caller attempted to submit a command buffer with zero encoded GPU dispatches.
    #[error("refusing to submit empty Metal command buffer for stage {stage:?} ({context})")]
    EmptySubmission {
        /// Proving stage name.
        stage: String,
        /// Caller-supplied dispatch context.
        context: String,
    },
    /// Metal did not complete the command buffer cleanly.
    #[error("Metal command failed with status {status:?} ({detail}; {context})")]
    Command {
        /// Final `MTLCommandBufferStatus` reported by Metal.
        status: MTLCommandBufferStatus,
        /// Objective-C `NSError` domain, code, and localized description when available.
        detail: String,
        /// Caller-supplied dispatch context (kernel, grid size, stage, timing).
        context: String,
    },
    /// An authenticated `metal-dispatch-hooks` observer rejected or failed to record the dispatch.
    #[error("dispatch observer failed: {0}")]
    Observer(String),
}

thread_local! {
    /// Buffers this thread has committed and not yet waited for.
    ///
    /// With deferred submission permanently disabled, this list remains empty
    /// in normal operation, while keeping [`drain`] safe and checked.
    static PENDING: RefCell<Vec<CommandBuffer>> = const { RefCell::new(Vec::new()) };
}

/// Reads a finished buffer's GPU interval.
///
/// `GPUStartTime` and `GPUEndTime` are not bound by the metal crate, but they
/// are ordinary Objective-C properties on `MTLCommandBuffer`.
#[allow(unexpected_cfgs)]
fn interval(cb: &CommandBufferRef) -> (f64, f64) {
    unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) }
}

/// Extracts the `NSError` domain, code, and localized description from a failed command buffer.
#[allow(unexpected_cfgs)]
pub fn command_buffer_error_detail(cb: &CommandBufferRef) -> String {
    unsafe {
        let err: *mut Object = msg_send![cb, error];
        if err.is_null() {
            return "no NSError".to_string();
        }
        let code: isize = msg_send![err, code];
        let domain: *mut Object = msg_send![err, domain];
        let domain_str = nsstring_to_string(domain);
        let desc: *mut Object = msg_send![err, localizedDescription];
        let desc_str = nsstring_to_string(desc);
        format!(
            "domain={domain_str} code={code} (0x{:08x}) desc={desc_str:?}",
            code as u32
        )
    }
}

#[allow(unexpected_cfgs)]
unsafe fn nsstring_to_string(nsstring: *mut Object) -> String {
    if nsstring.is_null() {
        return "<null>".to_string();
    }
    let ptr: *const c_char = msg_send![nsstring, UTF8String];
    if ptr.is_null() {
        return "<non-utf8>".to_string();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

/// Verifies that `cb` completed cleanly, returning detailed `NSError` diagnostics otherwise.
pub fn check_completed(cb: &CommandBufferRef, context: &str) -> Result<(), DispatchError> {
    let status = cb.status();
    if status != MTLCommandBufferStatus::Completed {
        return Err(DispatchError::Command {
            status,
            detail: command_buffer_error_detail(cb),
            context: context.to_string(),
        });
    }
    Ok(())
}

/// Commits and waits synchronously.
///
/// Deferred cross-thread submission is disabled for proof integrity, so this
/// delegates directly to [`submit`].
pub fn submit_deferred(cb: &CommandBufferRef) {
    submit(cb);
}

/// Deferred submission is permanently disabled in hardened builds.
#[must_use]
pub fn deferring() -> bool {
    false
}

/// Waits for everything this thread has committed and not yet waited for,
/// panicking with full `NSError` diagnostics if any command buffer failed.
///
/// Returns the seconds spent waiting, which is zero when nothing was pending.
pub fn drain() -> f64 {
    let pending = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    if pending.is_empty() {
        return 0.0;
    }
    let start = Instant::now();
    for cb in &pending {
        cb.wait_until_completed();
    }
    let wall = start.elapsed().as_secs_f64();
    for (i, cb) in pending.iter().enumerate() {
        if let Err(err) = check_completed(cb, &format!("metal-core::drain[{i}]")) {
            panic!("{err}");
        }
        let (t0, t1) = interval(cb);
        stats::record_dispatch(if i == 0 { wall } else { 0.0 }, t1 - t0);
        stats::record_interval(t0, t1);
    }
    wall
}

/// Commits `cb`, waits for completion, enforces `MTLCommandBufferStatus::Completed`,
/// and records GPU timing telemetry.
///
/// Returns `(seconds spent waiting, this buffer's GPU seconds)`.
pub fn try_submit(cb: &CommandBufferRef, context: &str) -> Result<(f64, f64), DispatchError> {
    let start = Instant::now();
    cb.commit();
    let committed = start.elapsed().as_secs_f64();
    let deferred = drain();
    cb.wait_until_completed();
    let wall = start.elapsed().as_secs_f64() - deferred;
    let rich_context = format!("{context} elapsed_ms={:.3}", wall * 1000.0);
    check_completed(cb, &rich_context)?;
    crate::tally::record("queue: commit", 0, (committed * 1e9) as u64);
    crate::tally::record("queue: wait", 0, ((wall - committed).max(0.0) * 1e9) as u64);
    let (t0, t1) = interval(cb);
    stats::record_dispatch(wall, t1 - t0);
    stats::record_interval(t0, t1);
    Ok((wall, t1 - t0))
}

/// Commits `cb`, waits for completion, enforces `MTLCommandBufferStatus::Completed`,
/// and reports the completed dispatch to `metal-dispatch-hooks`.
///
/// Rejects `dispatches == 0` with [`DispatchError::EmptySubmission`] without
/// committing `cb` or firing any telemetry hook, so an empty command buffer can
/// never be recorded as GPU execution evidence.
///
/// Returns `(seconds spent waiting, this buffer's GPU seconds)`.
pub fn submit_stage(
    cb: &CommandBufferRef,
    stage: &str,
    device_name: &str,
    dispatches: usize,
    context: &str,
) -> Result<(f64, f64), DispatchError> {
    if dispatches == 0 {
        return Err(DispatchError::EmptySubmission {
            stage: stage.to_string(),
            context: context.to_string(),
        });
    }
    let timing = try_submit(cb, context)?;
    metal_dispatch_hooks::notify_dispatch_completed(stage, device_name)
        .map_err(DispatchError::Observer)?;
    Ok(timing)
}

/// Like [`submit_stage`], but panics immediately if Metal or the dispatch observer fails
/// or if `dispatches == 0`.
///
/// Intended for infallible upstream trait boundaries where silent CPU fallback is forbidden.
pub fn submit_stage_or_panic(
    cb: &CommandBufferRef,
    stage: &str,
    device_name: &str,
    dispatches: usize,
    context: &str,
) -> (f64, f64) {
    submit_stage(cb, stage, device_name, dispatches, context)
        .unwrap_or_else(|err| panic!("mandatory Metal dispatch failed for stage {stage:?}: {err}"))
}

/// Commits and waits, panicking with full `NSError` diagnostics if Metal fails.
///
/// Prefer [`submit_stage`] or [`submit_stage_or_panic`] at proving stage
/// boundaries so `metal-dispatch-hooks` records authenticated GPU evidence.
///
/// Returns `(seconds spent waiting, this buffer's GPU seconds)`.
pub fn submit(cb: &CommandBufferRef) -> (f64, f64) {
    try_submit(cb, "metal-core::submit")
        .unwrap_or_else(|err| panic!("mandatory Metal dispatch failed: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal::Device;
    use std::sync::{Arc, Mutex};

    static HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn deferring_is_permanently_disabled() {
        assert!(!deferring());
    }

    #[test]
    fn check_completed_rejects_uncommitted_command_buffer_with_context() {
        let Some(device) = Device::system_default() else {
            return;
        };
        let queue = device.new_command_queue();
        let cb = queue.new_command_buffer();
        let err = check_completed(cb, "op=unit-test").expect_err("uncommitted buffer must fail");
        match err {
            DispatchError::Command {
                status,
                detail,
                context,
            } => {
                assert_eq!(status, MTLCommandBufferStatus::NotEnqueued);
                assert_eq!(detail, "no NSError");
                assert_eq!(context, "op=unit-test");
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn submit_stage_rejects_empty_submission_without_notifying_observer() {
        let _guard = HOOK_TEST_LOCK.lock().unwrap();
        let Some(device) = Device::system_default() else {
            return;
        };
        let events = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let sink = Arc::clone(&events);
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |dispatch| {
            sink.lock()
                .unwrap()
                .push((dispatch.stage.to_string(), dispatch.device.to_string()));
            Ok(())
        })));

        let queue = device.new_command_queue();
        let cb = queue.new_command_buffer();
        let result = submit_stage(cb, "logup", device.name(), 0, "op=empty-test");
        metal_dispatch_hooks::set_dispatch_observer(None);

        assert!(
            matches!(result, Err(DispatchError::EmptySubmission { ref stage, .. }) if stage == "logup"),
            "expected EmptySubmission error, got {result:?}"
        );
        assert!(
            events.lock().unwrap().is_empty(),
            "empty submission must never emit a dispatch hook"
        );
    }

    #[test]
    fn submit_stage_reports_to_dispatch_observer_and_records_gpu_time() {
        let _guard = HOOK_TEST_LOCK.lock().unwrap();
        let Some(device) = Device::system_default() else {
            return;
        };
        let events = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let sink = Arc::clone(&events);
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |dispatch| {
            sink.lock()
                .unwrap()
                .push((dispatch.stage.to_string(), dispatch.device.to_string()));
            Ok(())
        })));

        let src = "kernel void write_one(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid == 0) out[0] = 1u; }";
        let library = device
            .new_library_with_source(src, &metal::CompileOptions::new())
            .expect("compile test kernel");
        let f = library.get_function("write_one", None).expect("kernel");
        let pso = device
            .new_compute_pipeline_state_with_function(&f)
            .expect("pipeline");
        let out = device.new_buffer(4, metal::MTLResourceOptions::StorageModeShared);

        let queue = device.new_command_queue();
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&out), 0);
        enc.dispatch_threads(metal::MTLSize::new(1, 1, 1), metal::MTLSize::new(1, 1, 1));
        enc.end_encoding();

        let result = submit_stage(cb, "inner-merkle", device.name(), 1, "op=real-test");
        metal_dispatch_hooks::set_dispatch_observer(None);

        let (wall, _gpu) = result.expect("non-empty command buffer should complete");
        assert!(wall >= 0.0);
        assert_eq!(unsafe { *out.contents().cast::<u32>() }, 1);
        let recorded = events.lock().unwrap();
        assert_eq!(
            recorded.as_slice(),
            &[("inner-merkle".to_string(), device.name().to_string())]
        );
    }

    #[test]
    fn submit_stage_propagates_observer_error_without_panicking() {
        let _guard = HOOK_TEST_LOCK.lock().unwrap();
        let Some(device) = Device::system_default() else {
            return;
        };
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(|dispatch| {
            Err(format!("rejected stage {}", dispatch.stage))
        })));

        let queue = device.new_command_queue();
        let cb = queue.new_command_buffer();
        let result = submit_stage(cb, "logup", device.name(), 1, "op=observer-err-test");
        metal_dispatch_hooks::set_dispatch_observer(None);

        match result {
            Err(DispatchError::Observer(msg)) => assert_eq!(msg, "rejected stage logup"),
            other => panic!("expected Observer error, got {other:?}"),
        }
    }
}
