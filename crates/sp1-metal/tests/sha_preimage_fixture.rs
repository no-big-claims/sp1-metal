use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const OVERLAY_SPEC: &str = "sp1-6.2.2-slop-6.5.0";
const REQUIRED_RUST_METAL_STAGES: [&str; 4] = ["inner-merkle", "outer-merkle", "logup", "air"];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("sp1-metal crate should live under sp1-metal/crates")
        .to_path_buf()
}

fn temp_dir(name: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("sp1-metal-{name}-"))
        .tempdir()
        .expect("create temp dir")
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").expect("HOME required for SP1 qualification"))
}

fn python_bin() -> String {
    std::env::var("SP1_METAL_PYTHON").unwrap_or_else(|_| "python3".to_string())
}

fn cargo_registry_cache_dir() -> Option<PathBuf> {
    let cargo_home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".cargo"));
    let cache_root = cargo_home.join("registry/cache");
    let mut dirs: Vec<PathBuf> = fs::read_dir(cache_root)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("index.crates.io-"))
                && path.join("sp1-prover-6.2.2.crate").is_file()
        })
        .collect();
    dirs.sort();
    dirs.into_iter().next()
}

fn copy_dir_filtered(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create copy destination");
    for entry in fs::read_dir(src).expect("read source directory") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        if name == "target" || name == ".git" || name == "__pycache__" {
            continue;
        }
        let target = dst.join(&name);
        if entry.file_type().expect("file type").is_dir() {
            copy_dir_filtered(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

fn run_checked(cmd: &mut Command, label: &str) -> std::process::Output {
    let output = cmd
        .output()
        .unwrap_or_else(|err| panic!("failed to execute {label}: {err}"));
    assert!(
        output.status.success(),
        "{label} failed (status {:?}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
#[ignore = "requires Apple Silicon Metal GPU, SP1 toolchain, and pinned native Gnark helpers; run with --ignored"]
fn sha_preimage_fixture_proves_real_groth16_with_all_five_metal_hooks() {
    let repo = repo_root();
    let cli = env!("CARGO_BIN_EXE_sp1-metal");
    let sp1_bin = home().join(".sp1/bin");
    assert!(
        sp1_bin.join("cargo-prove").is_file(),
        "~/.sp1/bin/cargo-prove is required for real SP1 Metal qualification"
    );

    let (metal_helper, metal_helper_sha) = if let (Some(h), Some(s)) = (
        std::env::var_os("SP1_NATIVE_GNARK_HELPER").map(PathBuf::from),
        std::env::var("SP1_NATIVE_GNARK_SHA256").ok(),
    ) {
        (h, s)
    } else {
        let resolved = run_checked(
            Command::new(cli).args([
                "gnark-cli",
                "resolve",
                "--json",
                "--require-checksum",
                "--require-circuit-artifacts",
            ]),
            "sp1-metal gnark-cli resolve",
        );
        let payload: serde_json::Value =
            serde_json::from_slice(&resolved.stdout).expect("resolver JSON");
        (
            PathBuf::from(payload["path"].as_str().expect("resolved helper path")),
            payload["sha256"]
                .as_str()
                .expect("resolved helper sha256")
                .to_string(),
        )
    };
    assert!(
        metal_helper.is_file(),
        "native Gnark Metal helper not found at {}",
        metal_helper.display()
    );

    let run_dir = temp_dir("sha-preimage-5hook-groth16");
    let run_root = run_dir.path();
    let target_dir = std::env::var_os("SP1_METAL_QUAL_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| run_root.join("target"));
    let elf_dir = run_root.join("elf");
    let elf_path = elf_dir.join("program.elf");
    let cpu_script = run_root.join("cpu-script");
    let metal_script = run_root.join("metal-script");
    let overlay_dir = run_root.join("overlay");
    let witness_path = run_root.join("witness.bin");
    let proof_path = run_root.join("proof.bin");
    let result_path = run_root.join("result.json");
    let verify_result_path = run_root.join("standard-verifier.json");
    let runtime_dir = run_root.join("runtime");

    let path = format!(
        "{}:/opt/homebrew/bin:{}",
        sp1_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    // 1. Build conformance guest ELF.
    let program_dir = repo.join("tests/conformance/program");
    run_checked(
        Command::new("cargo")
            .args([
                "prove",
                "build",
                "--locked",
                "--output-directory",
                elf_dir.to_str().unwrap(),
                "--elf-name",
                "program.elf",
            ])
            .current_dir(&program_dir)
            .env("PATH", &path),
        "cargo prove build conformance guest",
    );

    // 2. Build separately unpatched CPU reference verifier.
    copy_dir_filtered(&repo.join("tests/conformance/script"), &cpu_script);
    run_checked(
        Command::new("cargo")
            .args([
                "build",
                "--release",
                "--locked",
                "--manifest-path",
                cpu_script.join("Cargo.toml").to_str().unwrap(),
            ])
            .env("CARGO_TARGET_DIR", &target_dir)
            .env("PATH", &path),
        "build unpatched standard verifier",
    );
    let cpu_verifier_bin = run_root.join("cpu-reference");
    fs::copy(
        target_dir.join("release/sp1-metal-conformance"),
        &cpu_verifier_bin,
    )
    .expect("copy unpatched verifier binary");

    // 3. Prepare the Metal overlay and build with plain Cargo (no wrapper guards).
    copy_dir_filtered(&repo.join("tests/conformance/script"), &metal_script);
    let mut prepare_cmd = Command::new(cli);
    prepare_cmd
        .args([
            "overlay",
            "prepare",
            "--repo-root",
            repo.to_str().unwrap(),
            "--spec",
            OVERLAY_SPEC,
            "--out",
            overlay_dir.to_str().unwrap(),
            "--json",
        ])
        .env("SP1_METAL_PYTHON", python_bin())
        .env("PATH", &path);
    if let Some(crate_cache) = cargo_registry_cache_dir() {
        prepare_cmd.args(["--cache", crate_cache.to_str().unwrap()]);
    }
    let prepared_out = run_checked(&mut prepare_cmd, "sp1-metal overlay prepare");
    let prepared: serde_json::Value =
        serde_json::from_slice(&prepared_out.stdout).expect("prepared JSON");
    let cargo_patches = prepared["cargo_patches"]
        .as_str()
        .expect("cargo_patches string");

    let metal_manifest = metal_script.join("Cargo.toml");
    let mut manifest_text = fs::read_to_string(&metal_manifest).expect("read metal Cargo.toml");
    let hooks_crate = fs::canonicalize(overlay_dir.join("backend/crates/metal-dispatch-hooks"))
        .expect("canonicalize metal-dispatch-hooks");
    manifest_text = manifest_text.replacen(
        "[dependencies]\n",
        &format!(
            "[dependencies]\nmetal-dispatch-hooks = {{ path = {} }}\n",
            serde_json::to_string(hooks_crate.to_str().unwrap()).unwrap()
        ),
        1,
    );
    manifest_text.push_str(cargo_patches);
    fs::write(&metal_manifest, manifest_text).expect("append cargo patches");

    let metadata_out = run_checked(
        Command::new("cargo")
            .args([
                "metadata",
                "--format-version",
                "1",
                "--features",
                "observe-metal",
                "--manifest-path",
                metal_manifest.to_str().unwrap(),
            ])
            .env("PATH", &path),
        "materialize overlay Cargo.lock",
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&metadata_out.stdout).expect("parse cargo metadata");
    let expected_hooks_manifest = fs::canonicalize(hooks_crate.join("Cargo.toml"))
        .expect("canonicalize metal-dispatch-hooks Cargo.toml");
    let hooks_manifests: Vec<PathBuf> = metadata["packages"]
        .as_array()
        .expect("metadata packages")
        .iter()
        .filter(|pkg| pkg["name"].as_str() == Some("metal-dispatch-hooks"))
        .map(|pkg| {
            let raw = pkg["manifest_path"]
                .as_str()
                .expect("metal-dispatch-hooks manifest_path");
            fs::canonicalize(raw).unwrap_or_else(|_| PathBuf::from(raw))
        })
        .collect();
    assert_eq!(
        hooks_manifests,
        vec![expected_hooks_manifest],
        "conformance host and patched prover must share one metal-dispatch-hooks crate instance"
    );

    run_checked(
        Command::new("cargo")
            .args([
                "build",
                "--release",
                "--locked",
                "--features",
                "observe-metal",
                "--manifest-path",
                metal_manifest.to_str().unwrap(),
            ])
            .env("CARGO_TARGET_DIR", &target_dir)
            .env("PATH", &path),
        "cargo build Metal host",
    );
    let metal_prover_bin = run_root.join("metal-adapter");
    fs::copy(
        target_dir.join("release/sp1-metal-conformance"),
        &metal_prover_bin,
    )
    .expect("copy Metal adapter binary");

    // 4. Write witness and run direct 5-stage Metal Groth16 proving.
    let preimage = b"sp1-metal real 5-hook groth16 qualification";
    let digest: [u8; 32] = Sha256::digest(preimage).into();
    let mut witness = Vec::with_capacity(8 + preimage.len() + 32);
    witness.extend_from_slice(&(preimage.len() as u64).to_le_bytes());
    witness.extend_from_slice(preimage);
    witness.extend_from_slice(&digest);
    fs::write(&witness_path, &witness).expect("write witness");

    fs::create_dir_all(&runtime_dir).expect("create runtime dir");
    let observed_path = runtime_dir.join("observed.json");

    let prove_out = run_checked(
        Command::new(&metal_prover_bin)
            .args([
                "groth16",
                elf_path.to_str().unwrap(),
                witness_path.to_str().unwrap(),
                proof_path.to_str().unwrap(),
                result_path.to_str().unwrap(),
            ])
            .env("SP1_PROVER", "cpu")
            .env("SP1_METAL_INNER_MERKLE", "1")
            .env("SP1_METAL_OUTER_MERKLE", "1")
            .env("SP1_METAL_LOGUP_GKR", "1")
            .env("SP1_METAL_AIR_ZEROCHECK", "1")
            .env("SP1_METAL_LOGUP_MIN_VALUES", "1")
            .env("SP1_METAL_AIR_MIN_ROWS", "1")
            .env("GNARK_METAL_DEBUG", "1")
            .env("SP1_NATIVE_GNARK_HELPER", &metal_helper)
            .env("SP1_NATIVE_GNARK_SHA256", &metal_helper_sha)
            .env("SP1_FIXTURE_OBSERVED_JSON", &observed_path)
            .env("RAYON_NUM_THREADS", "8")
            .env("GOMAXPROCS", "8")
            .env("SHARD_SIZE", "1048576")
            .env("MINIMAL_TRACE_CHUNK_THRESHOLD", "1048576")
            .env("TRACE_CHUNK_SLOTS", "2")
            .env("SP1_WORKER_NUM_CORE_WORKERS", "1")
            .env("SP1_WORKER_CORE_BUFFER_SIZE", "1")
            .env("SP1_WORKER_NUM_SPLICING_WORKERS", "1")
            .env("SP1_WORKER_SPLICING_BUFFER_SIZE", "1")
            .env("SP1_WORKER_NUMBER_OF_SEND_SPLICE_WORKERS_PER_SPLICE", "1")
            .env("SP1_WORKER_SEND_SPLICE_INPUT_BUFFER_SIZE_PER_SPLICE", "1")
            .env("SP1_WORKER_GLOBAL_MEMORY_BUFFER_SIZE", "1")
            .env("PATH", &path),
        "metal-adapter groth16 prove",
    );

    // 5. Verify all 4 Rust Metal stages, native helper launch, and Metal MSM debug output.
    let observed: serde_json::Value =
        serde_json::from_slice(&fs::read(&observed_path).expect("read observed.json"))
            .expect("parse observed.json");
    let stages = observed["stages"].as_object().expect("stages object");
    for stage in REQUIRED_RUST_METAL_STAGES {
        let count = stages.get(stage).and_then(|v| v.as_u64()).unwrap_or(0);
        assert!(
            count >= 1,
            "missing Metal GPU dispatch for stage {stage}: {stages:?}"
        );
    }
    let launches = observed["helper_launches"]
        .as_array()
        .expect("helper_launches array");
    assert_eq!(
        launches.len(),
        1,
        "expected 1 native Gnark prove launch: {launches:?}"
    );
    assert_eq!(launches[0]["command"], "prove");
    assert_eq!(launches[0]["sha256"], metal_helper_sha);
    assert!(launches[0]["pid"].as_u64().unwrap() > 0);
    let prove_stdout = String::from_utf8_lossy(&prove_out.stdout);
    let prove_stderr = String::from_utf8_lossy(&prove_out.stderr);
    assert!(
        prove_stderr.contains("[gnark-metal] n="),
        "expected Metal MSM dispatch diagnostics on stderr from gnark-cli-macos"
    );
    assert!(
        !prove_stdout.contains("[gnark-cli]")
            && !prove_stdout.contains("[gnark-metal]")
            && !prove_stdout.contains("Reading R1CS took"),
        "native Gnark helper diagnostics must not pollute host stdout:\n{prove_stdout}"
    );

    // 6. Verify proof with the separately built, UNPATCHED standard verifier.
    run_checked(
        Command::new(&cpu_verifier_bin)
            .args([
                "verify",
                elf_path.to_str().unwrap(),
                witness_path.to_str().unwrap(),
                proof_path.to_str().unwrap(),
                verify_result_path.to_str().unwrap(),
            ])
            .env("PATH", &path),
        "unpatched standard verifier check",
    );

    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(&result_path).expect("read prove result"))
            .expect("prove result JSON");
    let verified: serde_json::Value =
        serde_json::from_slice(&fs::read(&verify_result_path).expect("read verifier result"))
            .expect("verifier result JSON");
    assert_eq!(result["status"], "verified");
    assert_eq!(verified["status"], "verified");
    assert_eq!(verified["proof_sha256"], result["proof_sha256"]);
    assert_eq!(
        result["public_values"],
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
}
