use std::process::Command;

#[test]
fn version_reports_package_release() {
    let binary = env!("CARGO_BIN_EXE_sp1-metal");
    let version = Command::new(binary).arg("--version").output().unwrap();
    assert!(version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&version.stdout).trim(),
        format!("sp1-metal {}", env!("CARGO_PKG_VERSION")),
    );
}
