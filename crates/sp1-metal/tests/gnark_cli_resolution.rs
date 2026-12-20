use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::thread;
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

/// Retries `Command::output` on transient Linux `ETXTBSY` (`ExecutableFileBusy`)
/// caused when a freshly copied test executable's write descriptor is briefly
/// inherited by a concurrently forked sibling test process.
fn output_retrying_etxtbsy(cmd: &mut Command, label: &str) -> Output {
    for attempt in 0..20 {
        match cmd.output() {
            Ok(out) => return out,
            Err(err) if err.kind() == io::ErrorKind::ExecutableFileBusy && attempt < 19 => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => panic!("{label}: {err:?}"),
        }
    }
    unreachable!()
}

fn temp_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("sp1-metal-{name}-"))
        .tempdir()
        .expect("create temp dir")
}

fn executable(dir: &Path) -> PathBuf {
    executable_named(dir, "gnark-cli-macos")
}

fn executable_named(dir: &Path, name: &str) -> PathBuf {
    fs::create_dir_all(dir).expect("create helper dir");
    let path = dir.join(name);
    fs::write(&path, "#!/bin/sh\nexit 0\n").expect("write helper");
    #[cfg(unix)]
    {
        let mut permissions = fs::metadata(&path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions).expect("chmod");
    }
    path
}

fn write_manifest(dir: &Path, helper: &Path) -> PathBuf {
    fs::create_dir_all(dir).expect("create manifest dir");
    let manifest = dir.join("gnark-cli.manifest.json");
    fs::write(
        &manifest,
        serde_json::json!({
            "schema": "sp1-metal.gnark-cli-manifest.v1",
            "package_version": env!("CARGO_PKG_VERSION"),
            "binary_path": helper.file_name().expect("helper filename").to_string_lossy(),
            "sha256": sha256(helper),
            "artifact_version": "sp1-gnark-v6.1.0-mac",
            "source": "rust-test-package-artifact"
        })
        .to_string(),
    )
    .expect("write manifest");
    manifest
}

fn write_fake_groth16_artifacts(base: &Path) -> PathBuf {
    let versioned = base.join("v6.1.0");
    fs::create_dir_all(&versioned).expect("create fake groth16 artifacts");
    for name in ["groth16_circuit.bin", "groth16_pk.bin", "groth16_vk.bin"] {
        fs::write(versioned.join(name), format!("test-{name}")).expect("write fake artifact");
    }
    base.to_path_buf()
}

fn make_groth16_artifacts_tar(dir: &Path) -> PathBuf {
    let source = dir.join("tar-source");
    fs::create_dir_all(&source).expect("create tar source");
    for name in ["groth16_circuit.bin", "groth16_pk.bin", "groth16_vk.bin"] {
        fs::write(source.join(name), format!("test-{name}")).expect("write tar artifact");
    }
    let tar = dir.join("artifacts.tar.gz");
    let output = Command::new("tar")
        .args(["-czf"])
        .arg(&tar)
        .arg("-C")
        .arg(&source)
        .arg(".")
        .output()
        .expect("create artifact tar");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    tar
}

fn sha256(path: &Path) -> String {
    let bytes = fs::read(path).expect("read helper");
    format!("{:x}", Sha256::digest(bytes))
}

fn canonical_string(path: &Path) -> String {
    fs::canonicalize(path)
        .expect("canonical path")
        .to_string_lossy()
        .into_owned()
}

fn home() -> tempfile::TempDir {
    // Helper-resolution unit tests must not inspect a developer's installed keys.
    temp_dir("isolated-home")
}

#[test]
fn rust_cli_resolves_helper_with_checksum_pin() {
    let dir = temp_dir("resolve-helper");
    let home = home();
    let helper = executable(dir.path());

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI", &helper)
        .env("SP1_METAL_GNARK_CLI_SHA256", sha256(&helper))
        .output()
        .expect("run sp1-metal");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("resolution json");
    assert_eq!(payload["schema"], "sp1-metal.gnark-cli-resolution.v2");
    assert_eq!(payload["package"], "sp1-metal");
    assert_eq!(payload["package_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(
        payload["path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
    assert_eq!(payload["source"], "env:SP1_METAL_GNARK_CLI");
    assert_eq!(payload["checksum_verified"], true);
}

#[test]
fn rust_cli_rejects_modified_installed_groth16_circuit_artifacts() {
    let dir = temp_dir("require-circuit-artifacts");
    let home = home();
    let helper = executable(dir.path());
    let circuit_base =
        write_fake_groth16_artifacts(&dir.path().join("sp1-circuits").join("groth16"));

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "resolve",
            "--json",
            "--require-checksum",
            "--require-circuit-artifacts",
        ])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI", &helper)
        .env("SP1_METAL_GNARK_CLI_SHA256", sha256(&helper))
        .env("SP1_GROTH16_CIRCUIT_PATH", &circuit_base)
        .output()
        .expect("run sp1-metal");

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("groth16_pk.bin"));
}

#[test]
fn rust_cli_resolve_fails_when_required_groth16_artifacts_are_missing() {
    let dir = temp_dir("missing-circuit-artifacts");
    let home = home();
    let helper = executable(dir.path());
    let circuit_base = dir.path().join("sp1-circuits").join("groth16");

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "resolve",
            "--path-only",
            "--require-checksum",
            "--require-circuit-artifacts",
        ])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI", &helper)
        .env("SP1_METAL_GNARK_CLI_SHA256", sha256(&helper))
        .env("SP1_GROTH16_CIRCUIT_PATH", &circuit_base)
        .output()
        .expect("run sp1-metal");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("missing SP1 groth16 circuit artifacts"));
    assert!(stderr.contains("install-circuit-artifacts"));
}

#[test]
fn rust_cli_rejects_unpinned_local_circuit_tar() {
    let dir = temp_dir("install-circuit-artifacts");
    let home = home();
    let tar = make_groth16_artifacts_tar(dir.path());
    let out_dir = dir.path().join("installed").join("v6.1.0");

    fs::create_dir_all(&out_dir).unwrap();
    let existing = out_dir.join("groth16_vk.bin");
    fs::write(&existing, b"preserve existing file on failure").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "install-circuit-artifacts",
            "--system",
            "groth16",
            "--version",
            "v6.1.0",
            "--out-dir",
            out_dir.to_str().expect("out dir utf8"),
            "--from-tar",
            tar.to_str().expect("tar path utf8"),
            "--force",
            "--json",
        ])
        .env_clear()
        .env("HOME", home.path())
        .output()
        .expect("install circuit artifacts");

    assert!(!output.status.success());
    assert_eq!(
        fs::read(&existing).unwrap(),
        b"preserve existing file on failure"
    );
    assert!(!out_dir.join("groth16_circuit.bin").exists());
    assert!(!out_dir.join("groth16_pk.bin").exists());
}

#[test]
fn rust_cli_rejects_helper_without_checksum_pin() {
    let dir = temp_dir("reject-unpinned");
    let home = home();
    let helper = executable(dir.path());

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--path-only", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI", &helper)
        .output()
        .expect("run sp1-metal");

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("sha256 pin"));
}

#[test]
fn rust_cli_rejects_manifest_missing_schema() {
    let dir = temp_dir("missing-schema");
    let home = home();
    let helper = executable(dir.path());
    let manifest = dir.path().join("gnark-cli.manifest.json");
    fs::write(
        &manifest,
        serde_json::json!({
            "binary_path": helper.file_name().unwrap().to_string_lossy(),
            "sha256": sha256(&helper),
        })
        .to_string(),
    )
    .expect("write manifest without schema");

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .output()
        .expect("run sp1-metal");

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported Gnark manifest schema"));
}

#[test]
fn rust_cli_resolves_manifest_relative_binary() {
    let dir = temp_dir("resolve-manifest");
    let home = home();
    let helper = executable(dir.path());
    let manifest = write_manifest(dir.path(), &helper);

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .output()
        .expect("run sp1-metal");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("resolution json");
    assert_eq!(
        payload["path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
    assert_eq!(payload["artifact_version"], "sp1-gnark-v6.1.0-mac");
    assert_eq!(payload["source"], "rust-test-package-artifact");
}

#[test]
fn rust_cli_resolves_package_installed_manifest_without_helper_env() {
    let dir = temp_dir("package-installed-layout");
    let home = home();
    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    let cli = bin_dir.join("sp1-metal");
    fs::copy(env!("CARGO_BIN_EXE_sp1-metal"), &cli).expect("copy sp1-metal test binary");
    #[cfg(unix)]
    {
        let mut permissions = fs::metadata(&cli).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&cli, permissions).expect("chmod");
    }
    let package_dir = dir.path().join("libexec").join("sp1-metal");
    let helper = executable_named(
        &package_dir,
        &format!("gnark-cli-macos-test-{}", std::process::id()),
    );
    let manifest = write_manifest(&package_dir, &helper);
    let expected_helper = canonical_string(&helper);
    let expected_manifest = canonical_string(&manifest);

    let output = output_retrying_etxtbsy(
        Command::new(&cli)
            .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
            .env_clear()
            .env("HOME", home.path()),
        "run sp1-metal",
    );

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("resolution json");
    assert_eq!(payload["path"].as_str(), Some(expected_helper.as_str()));
    assert_eq!(
        payload["manifest"].as_str(),
        Some(expected_manifest.as_str())
    );
    assert_eq!(payload["checksum_verified"], true);
}

#[test]
fn rust_cli_installs_native_helper_into_package_layout_and_resolves_without_env() {
    let dir = temp_dir("install-native-helper");
    let home = home();
    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    let cli = bin_dir.join("sp1-metal");
    fs::copy(env!("CARGO_BIN_EXE_sp1-metal"), &cli).expect("copy sp1-metal test binary");
    #[cfg(unix)]
    {
        let mut permissions = fs::metadata(&cli).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&cli, permissions).expect("chmod");
    }

    let source_helper =
        executable_named(&dir.path().join("download"), "gnark-cli-macos-downloaded");
    let install = output_retrying_etxtbsy(
        Command::new(&cli)
            .args([
                "gnark-cli",
                "install-helper",
                "--helper",
                source_helper.to_str().expect("helper path utf8"),
                "--artifact-version",
                "sp1-gnark-v6.1.0-mac",
                "--source",
                "rust-test-native-artifact",
                "--force",
                "--json",
            ])
            .env_clear()
            .env("HOME", home.path()),
        "install native helper",
    );
    assert!(
        install.status.success(),
        "{}",
        String::from_utf8_lossy(&install.stderr)
    );
    let installed: serde_json::Value =
        serde_json::from_slice(&install.stdout).expect("install output json");
    let helper = dir
        .path()
        .join("libexec")
        .join("sp1-metal")
        .join("gnark-cli-macos");
    let manifest = dir
        .path()
        .join("libexec")
        .join("sp1-metal")
        .join("gnark-cli.manifest.json");
    let removed_docker_shim = dir
        .path()
        .join("libexec")
        .join("sp1-metal")
        .join("bin")
        .join("docker");
    assert_eq!(
        installed["helper_path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
    assert_eq!(
        installed["manifest_path"].as_str(),
        Some(canonical_string(&manifest).as_str())
    );
    assert!(installed.get("docker_shim_path").is_none());
    assert!(!removed_docker_shim.exists());
    assert_eq!(installed["sha256"], sha256(&helper));

    let manifest_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&manifest).expect("read manifest"))
            .expect("manifest json");
    assert_eq!(manifest_json["schema"], "sp1-metal.gnark-cli-manifest.v1");
    assert_eq!(manifest_json["binary_path"], "gnark-cli-macos");
    assert_eq!(manifest_json["helper_kind"], "native-binary");
    assert_eq!(manifest_json["source"], "rust-test-native-artifact");
    assert_eq!(manifest_json["sha256"], sha256(&helper));

    let resolve = output_retrying_etxtbsy(
        Command::new(&cli)
            .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
            .env_clear()
            .env("HOME", home.path()),
        "resolve package helper",
    );
    assert!(
        resolve.status.success(),
        "{}",
        String::from_utf8_lossy(&resolve.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&resolve.stdout).expect("resolution json");
    assert_eq!(
        payload["path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
    assert_eq!(payload["source"], "rust-test-native-artifact");
    assert_eq!(payload["artifact_version"], "sp1-gnark-v6.1.0-mac");
    assert_eq!(payload["checksum_verified"], true);

    let circuit_base =
        write_fake_groth16_artifacts(&dir.path().join("sp1-circuits").join("groth16"));
    let resolve_with_fake_circuits = output_retrying_etxtbsy(
        Command::new(&cli)
            .args([
                "gnark-cli",
                "resolve",
                "--json",
                "--require-checksum",
                "--require-circuit-artifacts",
            ])
            .env_clear()
            .env("HOME", home.path())
            .env("SP1_GROTH16_CIRCUIT_PATH", &circuit_base),
        "resolve package helper with fake circuits",
    );
    assert!(!resolve_with_fake_circuits.status.success());
    let stderr = String::from_utf8_lossy(&resolve_with_fake_circuits.stderr);
    assert!(stderr.contains("circuit artifacts"), "{stderr}");
}

#[test]
fn rust_cli_exposes_native_helper_build_command() {
    let home = home();
    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "build-helper", "--help"])
        .env_clear()
        .env("HOME", home.path())
        .output()
        .expect("show build-helper help");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Build a native Gnark/SP1 helper"));
    assert!(stdout.contains("--repo-root"));
}

#[test]
fn rust_cli_resolves_installed_copy_of_external_helper() {
    let dir = temp_dir("install-from-external-source");
    let fake_home = dir.path().join("home");
    let bin_dir = dir.path().join("install").join("bin");
    fs::create_dir_all(&bin_dir).expect("create bin dir");
    let cli = bin_dir.join("sp1-metal");
    fs::copy(env!("CARGO_BIN_EXE_sp1-metal"), &cli).expect("copy sp1-metal test binary");
    #[cfg(unix)]
    {
        let mut permissions = fs::metadata(&cli).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&cli, permissions).expect("chmod");
    }

    let source_dir = dir.path().join("build-input");
    let source_helper = executable_named(&source_dir, "gnark-cli-macos");
    let install = output_retrying_etxtbsy(
        Command::new(&cli)
            .args([
                "gnark-cli",
                "install-helper",
                "--helper",
                source_helper.to_str().expect("helper path utf8"),
                "--artifact-version",
                "sp1-gnark-v6.1.0-mac",
                "--source",
                "rust-test-build-artifact",
                "--force",
                "--json",
            ])
            .env_clear()
            .env("HOME", &fake_home),
        "install native helper from external source",
    );
    assert!(
        install.status.success(),
        "{}",
        String::from_utf8_lossy(&install.stderr)
    );

    let resolve = output_retrying_etxtbsy(
        Command::new(&cli)
            .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
            .env_clear()
            .env("HOME", &fake_home),
        "resolve package helper",
    );
    assert!(
        resolve.status.success(),
        "{}",
        String::from_utf8_lossy(&resolve.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&resolve.stdout).expect("resolution json");
    let installed = dir.path().join("install/libexec/sp1-metal/gnark-cli-macos");
    assert_eq!(
        Path::new(payload["path"].as_str().unwrap()),
        installed.canonicalize().unwrap()
    );
    assert_eq!(payload["source"], "rust-test-build-artifact");
}

#[test]
fn overlay_refuses_to_execute_script_from_current_working_directory() {
    let untrusted = temp_dir("untrusted-cwd-overlay");
    let packaging = untrusted.path().join("packaging");
    fs::create_dir_all(&packaging).expect("create fake packaging dir");
    let marker = untrusted.path().join("executed.marker");
    fs::write(
        packaging.join("overlay.py"),
        format!(
            "from pathlib import Path\nPath({:?}).write_text('pwned')\nprint('ok')\n",
            marker.to_string_lossy()
        ),
    )
    .expect("write fake overlay.py");

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["overlay", "prepare", "--out", "out"])
        .current_dir(untrusted.path())
        .output()
        .expect("run overlay prepare in untrusted cwd");

    assert!(
        !output.status.success(),
        "overlay unexpectedly succeeded without --repo-root: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !marker.exists(),
        "overlay executed untrusted packaging/overlay.py from current working directory"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--repo-root"),
        "expected --repo-root guidance, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn build_helper_refuses_to_execute_script_from_current_working_directory() {
    let untrusted = temp_dir("untrusted-cwd-build-helper");
    let packaging = untrusted.path().join("packaging");
    fs::create_dir_all(&packaging).expect("create fake packaging dir");
    let marker = untrusted.path().join("executed.marker");
    let script = packaging.join("build_gnark_cli_macos.sh");
    fs::write(
        &script,
        format!("#!/bin/sh\ntouch {:?}\nexit 0\n", marker.to_string_lossy()),
    )
    .expect("write fake build_gnark_cli_macos.sh");
    #[cfg(unix)]
    {
        let mut permissions = fs::metadata(&script).expect("metadata").permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).expect("chmod");
    }

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "build-helper"])
        .current_dir(untrusted.path())
        .output()
        .expect("run gnark-cli build-helper in untrusted cwd");

    assert!(
        !output.status.success(),
        "build-helper unexpectedly succeeded without --repo-root: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !marker.exists(),
        "build-helper executed untrusted packaging/build_gnark_cli_macos.sh from current working directory"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--repo-root"),
        "expected --repo-root guidance, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn rejects_an_installed_helper_manifest_from_an_older_package() {
    let root = tempfile::tempdir().unwrap();
    let helper = executable(root.path());
    let path = write_manifest(root.path(), &helper);
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["package_version"] = "0.3.0".into();
    fs::write(&path, manifest.to_string()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--require-checksum"])
        .env_clear()
        .env("HOME", root.path())
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &path)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        err.contains("0.3.0") && err.contains("reinstall the matching helper"),
        "{err}"
    );
}

#[test]
fn resolve_verifies_helper_sha256_under_a_utf8_locale() {
    let root = tempfile::tempdir().unwrap();
    let helper = executable(root.path());
    let manifest = write_manifest(root.path(), &helper);
    let out = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", root.path())
        .env("LC_ALL", "C.UTF-8")
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(payload["checksum_verified"], true);
    assert_eq!(payload["sha256"], sha256(&helper));
    assert_eq!(
        payload["path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
}

#[test]
fn resolve_skips_circuit_hashing_unless_required() {
    let root = tempfile::tempdir().unwrap();
    let helper = executable(root.path());
    let manifest = write_manifest(root.path(), &helper);
    let broken_circuits = root.path().join("circuits");
    fs::create_dir_all(&broken_circuits).unwrap();
    // A regular file where `v6.1.0/` belongs causes ENOTDIR if circuits are opened.
    fs::write(broken_circuits.join("v6.1.0"), b"not-a-directory").unwrap();

    // Without --require-circuit-artifacts, resolve never touches circuit files.
    let fast = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .env("SP1_GROTH16_CIRCUIT_PATH", &broken_circuits)
        .output()
        .unwrap();
    assert!(
        fast.status.success(),
        "{}",
        String::from_utf8_lossy(&fast.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&fast.stdout).unwrap();
    assert_eq!(payload["schema"], "sp1-metal.gnark-cli-resolution.v2");
    assert_eq!(payload["checksum_verified"], true);
    assert!(payload.get("circuit_artifacts").is_none());

    // With --require-circuit-artifacts, resolve inspects circuit files and fails.
    let strict = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "resolve",
            "--json",
            "--require-checksum",
            "--require-circuit-artifacts",
        ])
        .env_clear()
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .env("SP1_GROTH16_CIRCUIT_PATH", &broken_circuits)
        .output()
        .unwrap();
    assert!(!strict.status.success());
}

#[test]
fn resolver_config_supports_external_struct_literal_construction() {
    let dir = temp_dir("resolver-config-literal");
    let helper = executable(dir.path());
    let digest = sha256(&helper);

    let full = sp1_metal::gnark_cli::GnarkCliResolverConfig {
        helper_path: Some(helper.clone()),
        helper_sha256: Some(digest.clone()),
        manifest_path: None,
        require_checksum: true,
        require_circuit_artifacts: false,
    };
    let resolved_full = sp1_metal::gnark_cli::resolve_gnark_cli(&full).expect("resolve full");
    assert_eq!(resolved_full.source, "config:helper_path");
    assert_eq!(resolved_full.path, canonical_string(&helper));
    assert!(resolved_full.checksum_verified);

    let defaulted = sp1_metal::gnark_cli::GnarkCliResolverConfig {
        helper_path: Some(helper.clone()),
        helper_sha256: Some(digest),
        ..Default::default()
    };
    let resolved_defaulted =
        sp1_metal::gnark_cli::resolve_gnark_cli(&defaulted).expect("resolve defaulted");
    assert_eq!(resolved_defaulted.source, "config:helper_path");
    assert_eq!(resolved_defaulted.path, canonical_string(&helper));
    assert!(resolved_defaulted.checksum_verified);
}

#[test]
fn rust_cli_checksum_only_override_preserves_env_source() {
    let dir = temp_dir("cli-checksum-override");
    let home = home();
    let helper = executable(dir.path());
    let digest = sha256(&helper);

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "resolve",
            "--json",
            "--require-checksum",
            "--expected-sha256",
            &digest,
        ])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI", &helper)
        .output()
        .expect("run sp1-metal with --expected-sha256");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("resolution json");
    assert_eq!(
        payload["path"].as_str(),
        Some(canonical_string(&helper).as_str())
    );
    assert_eq!(payload["source"], "env:SP1_METAL_GNARK_CLI");
    assert_eq!(payload["checksum_verified"], true);
}

#[test]
fn rust_cli_rejects_manifest_missing_package_version() {
    let dir = temp_dir("missing-package-version");
    let home = home();
    let helper = executable(dir.path());
    let manifest = dir.path().join("gnark-cli.manifest.json");
    fs::write(
        &manifest,
        serde_json::json!({
            "schema": "sp1-metal.gnark-cli-manifest.v1",
            "binary_path": helper.file_name().unwrap().to_string_lossy(),
            "sha256": sha256(&helper),
            "artifact_version": "sp1-gnark-v6.1.0-mac",
            "source": "rust-test-package-artifact"
        })
        .to_string(),
    )
    .expect("write manifest without package_version");

    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
        .output()
        .expect("run sp1-metal");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("missing package_version")
            && stderr.contains("reinstall the matching helper"),
        "{stderr}"
    );
}

#[test]
fn rust_cli_rejects_manifest_alias_keys() {
    let dir = temp_dir("manifest-alias-keys");
    let home = home();
    let helper = executable(dir.path());
    let helper_name = helper.file_name().unwrap().to_string_lossy().into_owned();
    let helper_sha = sha256(&helper);

    for alias in ["path", "gnark_cli_path", "binary"] {
        let manifest = dir.path().join(format!("alias-{alias}.manifest.json"));
        fs::write(
            &manifest,
            serde_json::json!({
                "schema": "sp1-metal.gnark-cli-manifest.v1",
                "package_version": env!("CARGO_PKG_VERSION"),
                alias: helper_name,
                "sha256": helper_sha,
            })
            .to_string(),
        )
        .expect("write path alias manifest");

        let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
            .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
            .env_clear()
            .env("HOME", home.path())
            .env("SP1_METAL_GNARK_CLI_MANIFEST", &manifest)
            .output()
            .expect("run sp1-metal");

        assert!(!output.status.success(), "alias {alias} should be rejected");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Gnark manifest missing binary_path"),
            "alias {alias}: {stderr}"
        );
    }

    let digest_manifest = dir.path().join("alias-digest.manifest.json");
    fs::write(
        &digest_manifest,
        serde_json::json!({
            "schema": "sp1-metal.gnark-cli-manifest.v1",
            "package_version": env!("CARGO_PKG_VERSION"),
            "binary_path": helper_name,
            "digest": helper_sha,
        })
        .to_string(),
    )
    .expect("write digest alias manifest");
    for mode_flag in ["--require-checksum", "--allow-unverified"] {
        let digest_out = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
            .args(["gnark-cli", "resolve", "--json", mode_flag])
            .env_clear()
            .env("HOME", home.path())
            .env("SP1_METAL_GNARK_CLI_MANIFEST", &digest_manifest)
            .output()
            .expect("run sp1-metal");
        assert!(
            !digest_out.status.success(),
            "legacy `digest` key must be rejected under {mode_flag}"
        );
        let digest_err = String::from_utf8_lossy(&digest_out.stderr);
        assert!(
            digest_err.contains("digest") && digest_err.contains("sha256"),
            "mode {mode_flag}: {digest_err}"
        );
    }

    let version_manifest = dir.path().join("alias-version.manifest.json");
    fs::write(
        &version_manifest,
        serde_json::json!({
            "schema": "sp1-metal.gnark-cli-manifest.v1",
            "package_version": env!("CARGO_PKG_VERSION"),
            "binary_path": helper_name,
            "sha256": helper_sha,
            "version": "legacy-version-alias",
        })
        .to_string(),
    )
    .expect("write version alias manifest");
    let version_out = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "resolve", "--json", "--require-checksum"])
        .env_clear()
        .env("HOME", home.path())
        .env("SP1_METAL_GNARK_CLI_MANIFEST", &version_manifest)
        .output()
        .expect("run sp1-metal");
    assert!(
        version_out.status.success(),
        "{}",
        String::from_utf8_lossy(&version_out.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&version_out.stdout).expect("resolution json");
    assert_eq!(payload["artifact_version"], "");
}

#[test]
fn rust_cli_reports_missing_home_for_circuit_artifacts() {
    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args(["gnark-cli", "circuit-artifacts", "--json"])
        .env_clear()
        .output()
        .expect("run sp1-metal circuit-artifacts without HOME");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("failed to resolve HOME for SP1 Groth16 circuit artifacts"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("(env)"),
        "error should not be mislabeled as a command failure: {stderr}"
    );
}

#[test]
fn rust_cli_circuit_artifacts_with_explicit_out_dir_does_not_require_home() {
    let dir = temp_dir("explicit-circuit-out-dir");
    let out_dir = dir.path().join("circuits-v6.1.0");
    let output = Command::new(env!("CARGO_BIN_EXE_sp1-metal"))
        .args([
            "gnark-cli",
            "circuit-artifacts",
            "--out-dir",
            out_dir.to_str().expect("out dir utf8"),
            "--json",
        ])
        .env_clear()
        .output()
        .expect("run sp1-metal circuit-artifacts with --out-dir and no HOME");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("circuit status json");
    assert_eq!(payload["ready"], false);
}
