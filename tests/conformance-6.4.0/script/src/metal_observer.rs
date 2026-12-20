use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, Mutex},
};

pub struct ObserverGuard {
    counts: Arc<Mutex<BTreeMap<String, u64>>>,
    launches: Arc<Mutex<Vec<serde_json::Value>>>,
}

struct LaunchRecorder(Arc<Mutex<Vec<serde_json::Value>>>);

impl metal_dispatch_hooks::HelperLaunchObserver for LaunchRecorder {
    fn on_launched(
        &self,
        event: metal_dispatch_hooks::NativeHelperLaunch<'_>,
    ) -> Result<(), String> {
        self.0.lock().unwrap().push(serde_json::json!({
            "command": event.command,
            "sha256": event.sha256,
            "pid": event.pid,
        }));
        Ok(())
    }
}

pub fn install() -> ObserverGuard {
    let counts = Arc::new(Mutex::new(BTreeMap::<String, u64>::new()));
    let launches = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let counts_cb = Arc::clone(&counts);
    metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |event| {
        *counts_cb
            .lock()
            .unwrap()
            .entry(event.stage.to_string())
            .or_insert(0) += 1;
        Ok(())
    })));
    metal_dispatch_hooks::set_helper_launch_observer(Some(Arc::new(LaunchRecorder(Arc::clone(
        &launches,
    )))));
    ObserverGuard { counts, launches }
}

impl Drop for ObserverGuard {
    fn drop(&mut self) {
        metal_dispatch_hooks::set_dispatch_observer(None);
        metal_dispatch_hooks::set_helper_launch_observer(None);
        if let Ok(path) = std::env::var("SP1_FIXTURE_OBSERVED_JSON") {
            let payload = serde_json::to_vec_pretty(&serde_json::json!({
                "stages": *self.counts.lock().unwrap(),
                "helper_launches": *self.launches.lock().unwrap(),
            }))
            .expect("serialize observed metal hooks");
            fs::write(path, payload).expect("write observed metal hooks");
        }
    }
}
