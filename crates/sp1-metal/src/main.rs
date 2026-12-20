use sp1_metal::gnark_cli::{
    circuit_artifacts_status, cli_name, current_package_install_root,
    default_groth16_circuit_artifacts_dir, install_circuit_artifacts, install_gnark_cli_helper,
    resolve_gnark_cli_from_env_with, CircuitArtifactsInstallConfig, GnarkCliInstallConfig,
    DEFAULT_GNARK_CLI_HELPER_NAME, DEFAULT_GROTH16_CIRCUIT_VERSION,
};
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if let Err(err) = run() {
        eprintln!("{}: {err}", cli_name());
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("--help" | "-h") => {
            print_help();
            Ok(())
        }
        Some("--version" | "-V") => {
            println!("{} {}", cli_name(), env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("gnark-cli") => {
            args.remove(0);
            run_gnark_cli(args)
        }
        Some("overlay") => {
            args.remove(0);
            run_overlay(args)
        }
        Some(other) => Err(format!("unexpected command: {other}").into()),
    }
}

fn run_gnark_cli(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        print_gnark_cli_help();
        return Ok(());
    };
    match command.as_str() {
        "resolve" => run_gnark_cli_resolve(args.collect()),
        "build-helper" => run_gnark_cli_build_helper(args.collect()),
        "install-helper" => run_gnark_cli_install_helper(args.collect()),
        "install-circuit-artifacts" => run_gnark_cli_install_circuit_artifacts(args.collect()),
        "circuit-artifacts" => run_gnark_cli_circuit_artifacts(args.collect()),
        "--help" | "-h" => {
            print_gnark_cli_help();
            Ok(())
        }
        other => Err(format!("unexpected gnark-cli command: {other}").into()),
    }
}

fn run_overlay(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = args.into_iter();
    let Some(action) = args.next() else {
        print_overlay_help();
        return Ok(());
    };
    if matches!(action.as_str(), "--help" | "-h") {
        print_overlay_help();
        return Ok(());
    }
    if !matches!(action.as_str(), "prepare" | "verify") {
        return Err(format!("unexpected overlay command: {action}").into());
    }
    let mut repo_root: Option<PathBuf> = None;
    let mut forwarded = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repo-root" => {
                repo_root = Some(PathBuf::from(
                    args.next().ok_or("--repo-root requires a value")?,
                ));
            }
            _ => forwarded.push(arg),
        }
    }
    let repo_root = resolve_trusted_repo_root(repo_root)?;
    let script = repo_root.join("packaging").join("overlay.py");
    if !script.is_file() {
        return Err(format!(
            "overlay helper not found at {}; pass --repo-root <sp1-metal checkout>",
            script.display()
        )
        .into());
    }
    let mut command =
        Command::new(env::var_os("SP1_METAL_PYTHON").unwrap_or_else(|| "python3".into()));
    command.arg(script).arg(&action).args(&forwarded);
    let output = command.output()?;
    if !output.status.success() {
        return Err(format!(
            "overlay {action} failed: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    print!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(())
}

fn run_gnark_cli_resolve(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut path_only = false;
    let mut require_checksum: Option<bool> = None;
    let mut require_circuit_artifacts = false;
    let mut helper_sha256: Option<String> = None;
    let mut manifest_path: Option<PathBuf> = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--path-only" => path_only = true,
            "--json" => {}
            "--require-checksum" => require_checksum = Some(true),
            "--allow-unverified" => require_checksum = Some(false),
            "--require-circuit-artifacts" => require_circuit_artifacts = true,
            "--expected-sha256" => {
                helper_sha256 = args.next();
                if helper_sha256.is_none() {
                    return Err("--expected-sha256 requires a value".into());
                }
            }
            "--manifest" => {
                manifest_path = args.next().map(PathBuf::from);
                if manifest_path.is_none() {
                    return Err("--manifest requires a value".into());
                }
            }
            "--help" | "-h" => {
                print_gnark_cli_help();
                return Ok(());
            }
            other => return Err(format!("unexpected gnark-cli resolve argument: {other}").into()),
        }
    }

    let resolution = resolve_gnark_cli_from_env_with(|config| {
        if let Some(require_checksum) = require_checksum {
            config.require_checksum = require_checksum;
        }
        if require_circuit_artifacts {
            config.require_circuit_artifacts = true;
        }
        if let Some(helper_sha256) = helper_sha256 {
            config.helper_sha256 = Some(helper_sha256);
        }
        if let Some(manifest_path) = manifest_path {
            config.manifest_path = Some(manifest_path);
        }
    })?;
    if path_only {
        println!("{}", resolution.path);
    } else {
        println!("{}", serde_json::to_string_pretty(&resolution)?);
    }
    Ok(())
}

fn run_gnark_cli_build_helper(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut repo_root: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut build_dir: Option<PathBuf> = None;
    let mut artifact_version: Option<String> = None;
    let mut source: Option<String> = None;
    let mut clean = false;
    let mut force = false;
    let mut json = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repo-root" => {
                repo_root = args.next().map(PathBuf::from);
                if repo_root.is_none() {
                    return Err("--repo-root requires a value".into());
                }
            }
            "--out-dir" => {
                out_dir = args.next().map(PathBuf::from);
                if out_dir.is_none() {
                    return Err("--out-dir requires a value".into());
                }
            }
            "--build-dir" => {
                build_dir = args.next().map(PathBuf::from);
                if build_dir.is_none() {
                    return Err("--build-dir requires a value".into());
                }
            }
            "--artifact-version" => {
                artifact_version = Some(args.next().ok_or("--artifact-version requires a value")?);
            }
            "--source" => {
                source = Some(args.next().ok_or("--source requires a value")?);
            }
            "--clean" => clean = true,
            "--force" => force = true,
            "--json" => json = true,
            "--help" | "-h" => {
                print_gnark_cli_build_helper_help();
                return Ok(());
            }
            other => {
                return Err(format!("unexpected gnark-cli build-helper argument: {other}").into())
            }
        }
    }

    let repo_root = resolve_trusted_repo_root(repo_root)?;
    let script = repo_root.join("packaging").join("build_gnark_cli_macos.sh");
    if !script.is_file() {
        return Err(format!(
            "native helper build script not found at {}; pass --repo-root <sp1-metal checkout>",
            script.display()
        )
        .into());
    }

    let out_dir = match out_dir {
        Some(dir) => dir,
        None => default_helper_dir()?,
    };
    let mut command = Command::new("bash");
    command.arg(&script).arg("--out-dir").arg(&out_dir);
    if let Some(build_dir) = build_dir {
        command.arg("--build-dir").arg(build_dir);
    }
    if let Some(artifact_version) = artifact_version {
        command.arg("--artifact-version").arg(artifact_version);
    }
    if let Some(source) = source {
        command.arg("--source").arg(source);
    }
    if clean {
        command.arg("--clean");
    }
    if force {
        command.arg("--force");
    }
    if json {
        command.arg("--json");
    }
    let status = command.status()?;
    if !status.success() {
        return Err(format!("native Gnark helper build failed with status {status}").into());
    }
    Ok(())
}

fn run_gnark_cli_install_helper(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut helper_path: Option<PathBuf> = None;
    let mut install_root: Option<PathBuf> = None;
    let mut helper_name = DEFAULT_GNARK_CLI_HELPER_NAME.to_string();
    let mut artifact_version = String::new();
    let mut source = "package-native-helper".to_string();
    let mut force = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--helper" => {
                helper_path = args.next().map(PathBuf::from);
                if helper_path.is_none() {
                    return Err("--helper requires a value".into());
                }
            }
            "--install-root" => {
                install_root = args.next().map(PathBuf::from);
                if install_root.is_none() {
                    return Err("--install-root requires a value".into());
                }
            }
            "--helper-name" => {
                helper_name = args.next().ok_or("--helper-name requires a value")?;
            }
            "--artifact-version" => {
                artifact_version = args.next().ok_or("--artifact-version requires a value")?;
            }
            "--source" => {
                source = args.next().ok_or("--source requires a value")?;
            }
            "--force" => force = true,
            "--json" => {}
            "--help" | "-h" => {
                print_gnark_cli_install_helper_help();
                return Ok(());
            }
            other => {
                return Err(format!("unexpected gnark-cli install-helper argument: {other}").into())
            }
        }
    }

    let helper_path = helper_path.ok_or("--helper is required")?;
    let install_root = match install_root {
        Some(root) => root,
        None => current_package_install_root()?,
    };
    let mut config = GnarkCliInstallConfig::new(helper_path, install_root);
    config.helper_name = helper_name;
    config.artifact_version = artifact_version;
    config.source = source;
    config.force = force;
    let record = install_gnark_cli_helper(&config)?;
    println!("{}", serde_json::to_string_pretty(&record)?);
    Ok(())
}

fn run_gnark_cli_install_circuit_artifacts(
    args: Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut system = "groth16".to_string();
    let mut version = DEFAULT_GROTH16_CIRCUIT_VERSION.to_string();
    let mut out_dir: Option<PathBuf> = None;
    let mut from_tar: Option<PathBuf> = None;
    let mut force = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--system" => system = args.next().ok_or("--system requires a value")?,
            "--version" => version = args.next().ok_or("--version requires a value")?,
            "--out-dir" => {
                out_dir = args.next().map(PathBuf::from);
                if out_dir.is_none() {
                    return Err("--out-dir requires a value".into());
                }
            }
            "--from-tar" => {
                from_tar = args.next().map(PathBuf::from);
                if from_tar.is_none() {
                    return Err("--from-tar requires a value".into());
                }
            }
            "--force" => force = true,
            "--json" => {}
            "--help" | "-h" => {
                print_gnark_cli_install_circuit_artifacts_help();
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unexpected gnark-cli install-circuit-artifacts argument: {other}"
                )
                .into())
            }
        }
    }

    let out_dir = match out_dir {
        Some(dir) => dir,
        None => default_groth16_circuit_artifacts_dir(&version)?,
    };
    let record = install_circuit_artifacts(&CircuitArtifactsInstallConfig {
        system,
        version,
        out_dir,
        from_tar,
        force,
    })?;
    println!("{}", serde_json::to_string_pretty(&record)?);
    Ok(())
}

fn run_gnark_cli_circuit_artifacts(args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mut system = "groth16".to_string();
    let mut version = DEFAULT_GROTH16_CIRCUIT_VERSION.to_string();
    let mut out_dir: Option<PathBuf> = None;
    let mut require = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--system" => system = args.next().ok_or("--system requires a value")?,
            "--version" => version = args.next().ok_or("--version requires a value")?,
            "--out-dir" => {
                out_dir = args.next().map(PathBuf::from);
                if out_dir.is_none() {
                    return Err("--out-dir requires a value".into());
                }
            }
            "--require" => require = true,
            "--json" => {}
            "--help" | "-h" => {
                print_gnark_cli_circuit_artifacts_help();
                return Ok(());
            }
            other => {
                return Err(
                    format!("unexpected gnark-cli circuit-artifacts argument: {other}").into(),
                )
            }
        }
    }

    let out_dir = match out_dir {
        Some(dir) => dir,
        None => default_groth16_circuit_artifacts_dir(&version)?,
    };
    let status = circuit_artifacts_status(&system, &version, out_dir)?;
    if require && !status.ready {
        return Err(format!(
            "missing SP1 {} circuit artifacts at {}: missing {}; run `{}`",
            status.system,
            status.path,
            status.missing_files.join(", "),
            status.install_command
        )
        .into());
    }
    println!("{}", serde_json::to_string_pretty(&status)?);
    Ok(())
}

fn resolve_trusted_repo_root(
    explicit: Option<PathBuf>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    let exe = env::current_exe()?;
    if let Some(exe_dir) = exe.parent() {
        let installed = exe_dir.join("..").join("share").join("sp1-metal");
        if installed.is_dir() {
            return Ok(installed);
        }
    }
    Err(
        "--repo-root <sp1-metal checkout> is required (refusing to execute scripts from the current working directory)"
            .into(),
    )
}

fn default_helper_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let exe = env::current_exe()?;
    let exe_dir = exe
        .parent()
        .ok_or("sp1-metal executable has no parent directory")?;
    Ok(exe_dir.join("..").join("libexec").join("sp1-metal"))
}

fn print_help() {
    let cli = cli_name();
    println!("SP1 Metal CLI — native Gnark helper and SP1/SLOP Metal Cargo overlay");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli resolve [--json|--path-only] --require-checksum");
    println!("  {cli} gnark-cli build-helper --repo-root <sp1-metal checkout> [--force]");
    println!("  {cli} gnark-cli install-helper --helper <gnark-cli-macos> [--install-root <root>] --force");
    println!("  {cli} gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0");
    println!("  {cli} overlay prepare --repo-root <sp1-metal checkout> --out <dir> [--emit-pins] [--emit-receipt] [--json]");
    println!("  {cli} overlay verify --repo-root <sp1-metal checkout> --overlay <dir> --manifest-path <Cargo.toml> [--spec <id>] [--locked] [--json]");
    println!("  {cli} --version");
}

fn print_gnark_cli_help() {
    let cli = cli_name();
    println!("Resolve or install the package-owned native Gnark/SP1 helper");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli resolve --json --require-checksum");
    println!("  {cli} gnark-cli resolve --path-only --require-checksum");
    println!("  {cli} gnark-cli resolve --json --require-checksum --require-circuit-artifacts");
    println!();
    println!("Note: `resolve` checks only the helper binary by default; pass `--require-circuit-artifacts`");
    println!("to SHA-256 verify the installed Groth16 circuit files and include `circuit_artifacts` in JSON.");
    println!();
    println!(
        "  {cli} gnark-cli build-helper --repo-root <sp1-metal checkout> [--out-dir <dir>] --force"
    );
    println!("  {cli} gnark-cli install-helper --helper <gnark-cli-macos> [--install-root <root>] --force");
    println!("  {cli} gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0");
    println!("  {cli} gnark-cli circuit-artifacts --json --require");
}

fn print_overlay_help() {
    let cli = cli_name();
    println!("Materialize the patched SP1/SLOP Metal Cargo overlay");
    println!();
    println!("Usage:");
    println!("  {cli} overlay prepare --repo-root <sp1-metal checkout> --out <dir> [--spec sp1-6.2.2-slop-6.5.0|sp1-6.4.0-slop-6.4.0] [--cache <crate-archives>] [--offline] [--emit-pins] [--emit-receipt] [--json]");
    println!("  {cli} overlay verify --repo-root <sp1-metal checkout> --overlay <dir> --manifest-path <Cargo.toml> [--spec sp1-6.2.2-slop-6.5.0|sp1-6.4.0-slop-6.4.0] [--cwd <dir>] [--locked] [--features <list>] [--json]");
}

fn print_gnark_cli_build_helper_help() {
    let cli = cli_name();
    println!("Build a native Gnark/SP1 helper from SP1 Metal source");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli build-helper --repo-root <sp1-metal checkout> [--out-dir <dir>] [--build-dir <dir>] [--artifact-version <version>] [--source <source>] [--clean] [--force] [--json]");
}

fn print_gnark_cli_install_helper_help() {
    let cli = cli_name();
    println!("Install a native Gnark/SP1 helper into the package-owned libexec layout");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli install-helper --helper <gnark-cli-macos> [--install-root <root>] [--artifact-version <version>] [--source <source>] [--force]");
}

fn print_gnark_cli_install_circuit_artifacts_help() {
    let cli = cli_name();
    println!("Install official SP1 circuit artifacts required by the package helper");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0 [--out-dir <dir>] [--from-tar <artifacts.tar.gz>] [--force]");
}

fn print_gnark_cli_circuit_artifacts_help() {
    let cli = cli_name();
    println!("Inspect SP1 circuit artifacts required by the package helper");
    println!();
    println!("Usage:");
    println!("  {cli} gnark-cli circuit-artifacts --system groth16 --version v6.1.0 [--out-dir <dir>] [--json] [--require]");
}
