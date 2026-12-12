//! Process-wide observation hooks for completed Metal GPU dispatches and
//! native Gnark helper launches.
//!
//! By default no observers are installed and notifications are no-ops. Callers
//! that need dispatch accounting, diagnostics, or external audit trails can
//! register observers via [`set_dispatch_observer`] and
//! [`set_helper_launch_observer`].

use std::path::Path;
use std::process::Command;
use std::sync::{Arc, RwLock};

/// Metadata for a single completed Metal GPU compute command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalDispatch<'a> {
    pub stage: &'a str,
    pub device: &'a str,
}

/// Callback invoked after a nonempty Metal command buffer completes.
/// Returning `Err` propagates the error to the kernel caller (fail-closed).
pub type MetalDispatchObserver = dyn Fn(MetalDispatch<'_>) -> Result<(), String> + Send + Sync;

/// Metadata for a native Gnark helper child process immediately after spawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeHelperLaunch<'a> {
    pub command: &'a str,
    pub path: &'a Path,
    pub sha256: &'a str,
    pub pid: u32,
}

/// Observer for native Gnark helper child process launches.
pub trait HelperLaunchObserver: Send + Sync {
    /// Inspect or modify the helper [`Command`] immediately before `spawn()`.
    fn prepare_command(&self, _command: &mut Command, _subcommand: &str) -> Result<(), String> {
        Ok(())
    }

    /// Observe the spawned child process PID and verified executable hash.
    /// Returning `Err` causes the launcher to terminate the child and fail.
    fn on_launched(&self, event: NativeHelperLaunch<'_>) -> Result<(), String>;
}

static DISPATCH_OBSERVER: RwLock<Option<Arc<MetalDispatchObserver>>> = RwLock::new(None);
static HELPER_LAUNCH_OBSERVER: RwLock<Option<Arc<dyn HelperLaunchObserver>>> = RwLock::new(None);

/// Install or clear the process-wide Metal dispatch observer.
pub fn set_dispatch_observer(observer: Option<Arc<MetalDispatchObserver>>) {
    *DISPATCH_OBSERVER
        .write()
        .expect("metal dispatch observer lock poisoned") = observer;
}

/// Notify the installed observer (if any) that a nonempty Metal command buffer
/// reached `Completed`. Releases the observer lock before invoking user code
/// and propagates any observer error to the caller.
pub fn notify_dispatch_completed(stage: &str, device: &str) -> Result<(), String> {
    let observer = DISPATCH_OBSERVER
        .read()
        .expect("metal dispatch observer lock poisoned")
        .as_ref()
        .map(Arc::clone);
    if let Some(observer) = observer {
        observer(MetalDispatch { stage, device })?;
    }
    Ok(())
}

/// Install or clear the process-wide native helper launch observer.
pub fn set_helper_launch_observer(observer: Option<Arc<dyn HelperLaunchObserver>>) {
    *HELPER_LAUNCH_OBSERVER
        .write()
        .expect("native helper launch observer lock poisoned") = observer;
}

/// Run the installed helper launch observer's pre-spawn command hook, if any.
/// Releases the observer lock before invoking user code.
pub fn prepare_helper_command(command: &mut Command, subcommand: &str) -> Result<(), String> {
    let observer = HELPER_LAUNCH_OBSERVER
        .read()
        .expect("native helper launch observer lock poisoned")
        .as_ref()
        .map(Arc::clone);
    if let Some(observer) = observer {
        observer.prepare_command(command, subcommand)?;
    }
    Ok(())
}

/// Notify the installed helper launch observer (if any) after spawning a
/// checksum-verified native helper child process. Releases the observer lock
/// before invoking user code.
pub fn notify_helper_launched(
    command: &str,
    path: &Path,
    sha256: &str,
    pid: u32,
) -> Result<(), String> {
    let observer = HELPER_LAUNCH_OBSERVER
        .read()
        .expect("native helper launch observer lock poisoned")
        .as_ref()
        .map(Arc::clone);
    if let Some(observer) = observer {
        observer.on_launched(NativeHelperLaunch {
            command,
            path,
            sha256,
            pid,
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn dispatch_observer_receives_events_and_clears_cleanly() {
        let _lock = test_lock();
        set_dispatch_observer(None);
        notify_dispatch_completed("air", "Apple M2 Ultra").unwrap();

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        set_dispatch_observer(Some(Arc::new(move |event| {
            seen_clone
                .lock()
                .unwrap()
                .push((event.stage.to_string(), event.device.to_string()));
            Ok(())
        })));
        notify_dispatch_completed("inner-merkle", "Apple M2 Ultra").unwrap();
        notify_dispatch_completed("air", "Apple M2 Ultra").unwrap();
        set_dispatch_observer(None);
        notify_dispatch_completed("logup", "Apple M2 Ultra").unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            vec![
                ("inner-merkle".to_string(), "Apple M2 Ultra".to_string()),
                ("air".to_string(), "Apple M2 Ultra".to_string()),
            ]
        );
    }

    #[test]
    fn dispatch_observer_error_propagates_without_panicking() {
        let _lock = test_lock();
        set_dispatch_observer(Some(Arc::new(|_| Err("audit failure".to_string()))));
        let err = notify_dispatch_completed("air", "Apple M2 Ultra").unwrap_err();
        set_dispatch_observer(None);
        assert_eq!(err, "audit failure");
    }

    #[test]
    fn dispatch_observer_can_clear_or_replace_itself_without_deadlock() {
        let _lock = test_lock();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_second = Arc::clone(&seen);
        set_dispatch_observer(Some(Arc::new(move |event| {
            let s = Arc::clone(&seen_second);
            s.lock().unwrap().push(format!("first:{}", event.stage));
            set_dispatch_observer(Some(Arc::new(move |next| {
                s.lock().unwrap().push(format!("second:{}", next.stage));
                set_dispatch_observer(None);
                Ok(())
            })));
            Ok(())
        })));
        notify_dispatch_completed("air", "Apple M2 Ultra").unwrap();
        notify_dispatch_completed("logup", "Apple M2 Ultra").unwrap();
        notify_dispatch_completed("inner-merkle", "Apple M2 Ultra").unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["first:air".to_string(), "second:logup".to_string()]
        );
    }

    #[test]
    fn helper_launch_observer_prepares_records_and_reenters_without_deadlock() {
        let _lock = test_lock();
        struct RecordingObserver {
            events: Arc<Mutex<Vec<(String, String, u32)>>>,
        }
        impl HelperLaunchObserver for RecordingObserver {
            fn prepare_command(
                &self,
                command: &mut Command,
                subcommand: &str,
            ) -> Result<(), String> {
                if subcommand == "reject" {
                    return Err("blocked subcommand".to_string());
                }
                command.env("OBSERVED_SUBCOMMAND", subcommand);
                Ok(())
            }

            fn on_launched(&self, event: NativeHelperLaunch<'_>) -> Result<(), String> {
                self.events.lock().unwrap().push((
                    event.command.to_string(),
                    event.sha256.to_string(),
                    event.pid,
                ));
                if event.command == "clear-self" {
                    set_helper_launch_observer(None);
                }
                Ok(())
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        set_helper_launch_observer(Some(Arc::new(RecordingObserver {
            events: Arc::clone(&events),
        })));
        let mut cmd = Command::new("/usr/bin/true");
        prepare_helper_command(&mut cmd, "prove").unwrap();
        assert!(prepare_helper_command(&mut cmd, "reject").is_err());
        notify_helper_launched("prove", Path::new("/bin/helper"), "abc", 42).unwrap();
        notify_helper_launched("clear-self", Path::new("/bin/helper"), "def", 43).unwrap();
        notify_helper_launched("after-clear", Path::new("/bin/helper"), "ghi", 44).unwrap();

        assert_eq!(
            *events.lock().unwrap(),
            vec![
                ("prove".to_string(), "abc".to_string(), 42),
                ("clear-self".to_string(), "def".to_string(), 43),
            ]
        );
    }
}
