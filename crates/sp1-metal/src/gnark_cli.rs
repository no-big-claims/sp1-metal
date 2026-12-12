use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

pub const fn cli_name() -> &'static str {
    "sp1-metal"
}

pub const GNARK_CLI_RESOLUTION_SCHEMA: &str = "sp1-metal.gnark-cli-resolution.v2";
pub const GNARK_CLI_INSTALL_SCHEMA: &str = "sp1-metal.gnark-cli-install.v1";
pub const GNARK_CLI_MANIFEST_SCHEMA: &str = "sp1-metal.gnark-cli-manifest.v1";
pub const CIRCUIT_ARTIFACTS_INSTALL_SCHEMA: &str = "sp1-metal.circuit-artifacts-install.v1";
pub const DEFAULT_GNARK_CLI_HELPER_NAME: &str = "gnark-cli-macos";
pub const DEFAULT_GROTH16_CIRCUIT_VERSION: &str = "v6.1.0";
pub const SP1_CIRCUIT_ARTIFACTS_URL_BASE: &str = "https://sp1-circuits.s3-us-east-2.amazonaws.com";
pub const SP1_METAL_PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub(super) const REQUIRED_GROTH16_CIRCUIT_FILES: &[&str] =
    &["groth16_circuit.bin", "groth16_pk.bin", "groth16_vk.bin"];

#[derive(Debug, thiserror::Error)]
pub enum GnarkCliResolutionError {
    #[error("invalid circuit artifacts: {0}")]
    CircuitIntegrity(String),
    #[error("circuit installation failed: {0}")]
    CircuitIo(#[from] std::io::Error),
    #[error("invalid sha256 pin: {0}")]
    InvalidSha256(String),
    #[error("failed to read Gnark manifest {path}: {source}")]
    ManifestRead {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("Gnark manifest is not valid JSON {path}: {source}")]
    ManifestJson {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("Gnark manifest must be a JSON object: {0}")]
    ManifestNotObject(PathBuf),
    #[error("unsupported Gnark manifest schema: {0}")]
    UnsupportedManifestSchema(String),
    #[error("Gnark helper manifest {path} declares package version {found}, but this CLI requires {SP1_METAL_PACKAGE_VERSION}; reinstall the matching helper")]
    ManifestVersionMismatch { path: PathBuf, found: Value },
    #[error("Gnark helper manifest {0} is missing package_version (this CLI requires {SP1_METAL_PACKAGE_VERSION}; reinstall the matching helper)")]
    ManifestMissingPackageVersion(PathBuf),
    #[error(
        "Gnark helper manifest {0} uses unsupported legacy key `digest`; rename it to `sha256`"
    )]
    ManifestUnsupportedDigestKey(PathBuf),
    #[error("Gnark manifest missing binary_path: {0}")]
    ManifestMissingBinary(PathBuf),
    #[error("Gnark helper is not an executable file: {0}")]
    NotExecutable(PathBuf),
    #[error(
        "missing Gnark helper sha256 pin; set SP1_METAL_GNARK_CLI_SHA256 or use a package manifest"
    )]
    MissingSha256Pin,
    #[error("failed to read Gnark helper {path}: {source}")]
    HelperRead {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid Gnark helper install name: {0}")]
    InvalidHelperName(String),
    #[error("failed to create Gnark helper install directory {path}: {source}")]
    InstallCreateDir {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("Gnark helper install target already exists; pass --force to replace it: {0}")]
    InstallTargetExists(PathBuf),
    #[error("failed to copy Gnark helper from {from} to {to}: {source}")]
    InstallCopy {
        from: PathBuf,
        to: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to copy Gnark helper permissions to {path}: {source}")]
    InstallPermissions {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to serialize Gnark helper manifest: {0}")]
    ManifestSerialize(serde_json::Error),
    #[error("failed to write Gnark helper manifest {path}: {source}")]
    InstallWriteManifest {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("sp1-metal executable is not under an install root with a bin/ parent")]
    InstallRootUnavailable,
    #[error("Gnark helper checksum mismatch for {path}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("sp1-metal is installed, but no package-managed Gnark helper manifest was found; install a package containing libexec/sp1-metal/gnark-cli.manifest.json, or set SP1_METAL_GNARK_CLI_MANIFEST, or set SP1_METAL_GNARK_CLI plus SP1_METAL_GNARK_CLI_SHA256")]
    NoCandidate,
    #[error("failed to discover current sp1-metal executable path: {0}")]
    CurrentExe(std::io::Error),
    #[error("failed to resolve HOME for SP1 Groth16 circuit artifacts: {0}")]
    HomeUnavailable(env::VarError),
    #[error("unsupported SP1 circuit artifact system: {0}")]
    UnsupportedCircuitSystem(String),
    #[error("missing SP1 {system} circuit artifacts at {path}: missing {missing}; run `{} gnark-cli install-circuit-artifacts --system {system} --version {version}`", cli_name())]
    MissingCircuitArtifacts {
        system: String,
        version: String,
        path: PathBuf,
        missing: String,
    },
    #[error("failed to run {action}: {source}")]
    CircuitArtifactsCommandStart {
        action: String,
        source: std::io::Error,
    },
    #[error("{action} failed with status {status}; stdout: {stdout}; stderr: {stderr}")]
    CircuitArtifactsCommandFailed {
        action: String,
        status: String,
        stdout: String,
        stderr: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GnarkCliResolution {
    pub schema: String,
    pub path: String,
    pub sha256: String,
    pub source: String,
    pub package: String,
    pub package_version: String,
    pub checksum_verified: bool,
    pub manifest: String,
    pub artifact_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_artifacts: Option<CircuitArtifactsStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GnarkCliInstallRecord {
    pub schema: String,
    pub helper_path: String,
    pub manifest_path: String,
    pub sha256: String,
    pub source: String,
    pub artifact_version: String,
    pub package: String,
    pub package_version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitArtifactsStatus {
    pub system: String,
    pub version: String,
    pub path: String,
    pub ready: bool,
    pub missing_files: Vec<String>,
    pub install_command: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitArtifactsInstallRecord {
    pub schema: String,
    pub system: String,
    pub version: String,
    pub path: String,
    pub ready: bool,
    pub source: String,
    pub missing_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GnarkCliResolverConfig {
    pub helper_path: Option<PathBuf>,
    pub helper_sha256: Option<String>,
    pub manifest_path: Option<PathBuf>,
    pub require_checksum: bool,
    pub require_circuit_artifacts: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GnarkCliInstallConfig {
    pub helper_path: PathBuf,
    pub install_root: PathBuf,
    pub helper_name: String,
    pub artifact_version: String,
    pub source: String,
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitArtifactsInstallConfig {
    pub system: String,
    pub version: String,
    pub out_dir: PathBuf,
    pub from_tar: Option<PathBuf>,
    pub force: bool,
}

impl Default for GnarkCliResolverConfig {
    fn default() -> Self {
        Self {
            helper_path: None,
            helper_sha256: None,
            manifest_path: None,
            require_checksum: true,
            require_circuit_artifacts: false,
        }
    }
}

impl GnarkCliInstallConfig {
    pub fn new(helper_path: PathBuf, install_root: PathBuf) -> Self {
        Self {
            helper_path,
            install_root,
            helper_name: DEFAULT_GNARK_CLI_HELPER_NAME.to_string(),
            artifact_version: String::new(),
            source: "package-native-helper".to_string(),
            force: false,
        }
    }
}

impl GnarkCliResolverConfig {
    pub fn from_env() -> Self {
        from_env_with_origin().0
    }
}

fn from_env_with_origin() -> (GnarkCliResolverConfig, Option<(PathBuf, String)>) {
    let (helper_path, env_helper_origin) =
        match first_env_path_with_name(&["SP1_METAL_GNARK_CLI", "SP1_GNARK_CLI"]) {
            Some((name, path)) => (Some(path.clone()), Some((path, format!("env:{name}")))),
            None => (None, None),
        };
    let helper_sha256 = first_env_value(&["SP1_METAL_GNARK_CLI_SHA256", "SP1_GNARK_CLI_SHA256"]);
    let manifest_path = first_env_path(&["SP1_METAL_GNARK_CLI_MANIFEST"]);
    let config = GnarkCliResolverConfig {
        helper_path,
        helper_sha256,
        manifest_path,
        require_checksum: true,
        require_circuit_artifacts: first_env_value(&["SP1_METAL_REQUIRE_GROTH16_ARTIFACTS"])
            .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
            .unwrap_or(false),
    };
    (config, env_helper_origin)
}

#[derive(Debug, Clone)]
struct Candidate {
    path: PathBuf,
    source: String,
    manifest_path: Option<PathBuf>,
    manifest: Option<Value>,
    artifact_version: String,
}

pub fn resolve_gnark_cli_from_env() -> Result<GnarkCliResolution, GnarkCliResolutionError> {
    resolve_gnark_cli_from_env_with(|_| {})
}

pub fn resolve_gnark_cli_from_env_with<F>(
    configure: F,
) -> Result<GnarkCliResolution, GnarkCliResolutionError>
where
    F: FnOnce(&mut GnarkCliResolverConfig),
{
    let (mut config, env_helper_origin) = from_env_with_origin();
    configure(&mut config);
    let helper_source = env_helper_origin
        .as_ref()
        .filter(|(env_path, _)| config.helper_path.as_deref() == Some(env_path.as_path()))
        .map(|(_, source)| source.as_str());
    resolve_gnark_cli_with_helper_source(&config, helper_source)
}

pub fn resolve_gnark_cli(
    config: &GnarkCliResolverConfig,
) -> Result<GnarkCliResolution, GnarkCliResolutionError> {
    resolve_gnark_cli_with_helper_source(config, None)
}

fn resolve_gnark_cli_with_helper_source(
    config: &GnarkCliResolverConfig,
    helper_source: Option<&str>,
) -> Result<GnarkCliResolution, GnarkCliResolutionError> {
    if let Some(manifest_path) = &config.manifest_path {
        let manifest_path = expand_path(manifest_path);
        return resolve_manifest(manifest_path, config);
    }

    if let Some(path) = &config.helper_path {
        let source = helper_source
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("config:helper_path")
            .to_string();
        let candidate = Candidate {
            path: expand_path(path),
            source,
            manifest_path: None,
            manifest: None,
            artifact_version: String::new(),
        };
        return resolve_candidate(candidate, config);
    }

    for manifest_path in default_manifest_candidates()? {
        if manifest_path.exists() {
            return resolve_manifest(manifest_path, config);
        }
    }

    Err(GnarkCliResolutionError::NoCandidate)
}

pub fn current_package_install_root() -> Result<PathBuf, GnarkCliResolutionError> {
    let exe = env::current_exe().map_err(GnarkCliResolutionError::CurrentExe)?;
    let exe_dir = exe
        .parent()
        .ok_or(GnarkCliResolutionError::InstallRootUnavailable)?;
    let root = exe_dir
        .parent()
        .ok_or(GnarkCliResolutionError::InstallRootUnavailable)?;
    Ok(canonicalize_existing(&absolute_path(root)))
}

pub fn default_groth16_circuit_artifacts_dir(
    version: &str,
) -> Result<PathBuf, GnarkCliResolutionError> {
    let base_path = match env::var("SP1_GROTH16_CIRCUIT_PATH") {
        Ok(path) if !path.trim().is_empty() => PathBuf::from(path),
        _ => {
            let home = env::var("HOME")
                .map(PathBuf::from)
                .map_err(GnarkCliResolutionError::HomeUnavailable)?;
            home.join(".sp1").join("circuits").join("groth16")
        }
    };
    Ok(base_path.join(version))
}

pub fn groth16_circuit_artifacts_status() -> Result<CircuitArtifactsStatus, GnarkCliResolutionError>
{
    circuit_artifacts_status(
        "groth16",
        DEFAULT_GROTH16_CIRCUIT_VERSION,
        default_groth16_circuit_artifacts_dir(DEFAULT_GROTH16_CIRCUIT_VERSION)?,
    )
}

pub fn circuit_artifacts_status(
    system: &str,
    version: &str,
    out_dir: PathBuf,
) -> Result<CircuitArtifactsStatus, GnarkCliResolutionError> {
    let required = required_circuit_files(system)?;
    if version != DEFAULT_GROTH16_CIRCUIT_VERSION {
        return Err(GnarkCliResolutionError::CircuitIntegrity(format!(
            "unsupported Groth16 circuit version {version}"
        )));
    }
    let path = canonicalize_existing(&absolute_path(&out_dir));
    let mut missing_files = Vec::new();
    for &name in required {
        if !crate::circuits::matches_pin(&path.join(name), name)? {
            missing_files.push(name.to_owned());
        }
    }
    Ok(CircuitArtifactsStatus {
        system: system.to_string(),
        version: version.to_string(),
        path: path.to_string_lossy().into_owned(),
        ready: missing_files.is_empty(),
        missing_files,
        install_command: format!(
            "{} gnark-cli install-circuit-artifacts --system {system} --version {version}",
            cli_name()
        ),
        source: format!("{SP1_CIRCUIT_ARTIFACTS_URL_BASE}/{version}-{system}.tar.gz"),
    })
}

pub fn install_circuit_artifacts(
    config: &CircuitArtifactsInstallConfig,
) -> Result<CircuitArtifactsInstallRecord, GnarkCliResolutionError> {
    let system = normalize_circuit_system(&config.system)?;
    let version = if config.version.trim().is_empty() {
        DEFAULT_GROTH16_CIRCUIT_VERSION.to_string()
    } else {
        config.version.trim().to_string()
    };
    if version != DEFAULT_GROTH16_CIRCUIT_VERSION {
        return Err(GnarkCliResolutionError::CircuitIntegrity(format!(
            "unsupported Groth16 circuit version {version}"
        )));
    }
    let out_dir = absolute_path(&config.out_dir);

    fs::create_dir_all(&out_dir).map_err(|source| GnarkCliResolutionError::InstallCreateDir {
        path: out_dir.clone(),
        source,
    })?;
    if !fs::symlink_metadata(&out_dir)?.is_dir() {
        return Err(GnarkCliResolutionError::CircuitIntegrity(
            "output must be a directory".into(),
        ));
    }
    if !config.force {
        let before = circuit_artifacts_status(&system, &version, out_dir.clone())?;
        if before.ready {
            return Ok(CircuitArtifactsInstallRecord {
                schema: CIRCUIT_ARTIFACTS_INSTALL_SCHEMA.to_string(),
                system,
                version,
                path: before.path,
                ready: true,
                source: before.source,
                missing_files: Vec::new(),
            });
        }
    }
    let stage = tempfile::Builder::new()
        .prefix(".sp1-install-")
        .tempdir_in(&out_dir)?;
    let source = if let Some(from_tar) = &config.from_tar {
        crate::circuits::install_archive(from_tar, &out_dir, stage.path())?;
        from_tar.to_string_lossy().into_owned()
    } else {
        let url = format!("{SP1_CIRCUIT_ARTIFACTS_URL_BASE}/{version}-{system}.tar.gz");
        let archive = stage.path().join("download");
        download_circuit_artifacts(&url, &archive)?;
        if file_sha256(&archive)? != crate::circuits::pin("archive")? {
            return Err(GnarkCliResolutionError::CircuitIntegrity(
                "upstream archive digest mismatch".into(),
            ));
        }
        crate::circuits::install_archive(&archive, &out_dir, stage.path())?;
        url
    };
    // `install_archive` has already verified the exact size and SHA-256 of
    // every required circuit file before renaming it into `out_dir`.
    let installed_path = canonicalize_existing(&out_dir);
    Ok(CircuitArtifactsInstallRecord {
        schema: CIRCUIT_ARTIFACTS_INSTALL_SCHEMA.to_string(),
        system,
        version,
        path: installed_path.to_string_lossy().into_owned(),
        ready: true,
        source,
        missing_files: Vec::new(),
    })
}

pub fn install_gnark_cli_helper(
    config: &GnarkCliInstallConfig,
) -> Result<GnarkCliInstallRecord, GnarkCliResolutionError> {
    let helper = canonicalize_existing(&absolute_path(&config.helper_path));
    if !is_executable_file(&helper) {
        return Err(GnarkCliResolutionError::NotExecutable(helper));
    }

    let helper_name = validate_helper_name(&config.helper_name)?;
    let install_root = canonicalize_existing(&absolute_path(&config.install_root));
    let install_dir = install_root.join("libexec").join("sp1-metal");
    fs::create_dir_all(&install_dir).map_err(|source| {
        GnarkCliResolutionError::InstallCreateDir {
            path: install_dir.clone(),
            source,
        }
    })?;

    let helper_dest = install_dir.join(helper_name);
    let helper_dest_abs = absolute_path(&helper_dest);
    let helper_dest_canonical = canonicalize_existing(&helper_dest_abs);
    if helper_dest_canonical != helper {
        if helper_dest_abs.exists() && !config.force {
            let existing = fs::read(&helper_dest_abs).map_err(|source| {
                GnarkCliResolutionError::HelperRead {
                    path: helper_dest_abs.clone(),
                    source,
                }
            })?;
            let source =
                fs::read(&helper).map_err(|source| GnarkCliResolutionError::HelperRead {
                    path: helper.clone(),
                    source,
                })?;
            if existing != source {
                return Err(GnarkCliResolutionError::InstallTargetExists(
                    helper_dest_abs.clone(),
                ));
            }
        } else {
            fs::copy(&helper, &helper_dest_abs).map_err(|source| {
                GnarkCliResolutionError::InstallCopy {
                    from: helper.clone(),
                    to: helper_dest_abs.clone(),
                    source,
                }
            })?;
        }
        copy_permissions(&helper, &helper_dest_abs)?;
    }

    let helper_path = canonicalize_existing(&helper_dest_abs);
    if !is_executable_file(&helper_path) {
        return Err(GnarkCliResolutionError::NotExecutable(helper_path));
    }
    let sha256 = file_sha256(&helper_path)?;
    let manifest_path = install_dir.join("gnark-cli.manifest.json");
    let manifest_value = serde_json::json!({
        "schema": GNARK_CLI_MANIFEST_SCHEMA,
        "binary_path": helper_path.file_name().and_then(|name| name.to_str()).unwrap_or(DEFAULT_GNARK_CLI_HELPER_NAME),
        "sha256": sha256,
        "artifact_version": config.artifact_version,
        "source": config.source,
        "package": "sp1-metal",
        "package_version": SP1_METAL_PACKAGE_VERSION,
        "helper_kind": "native-binary"
    });
    let manifest_text = serde_json::to_string_pretty(&manifest_value)
        .map_err(GnarkCliResolutionError::ManifestSerialize)?
        + "\n";
    if manifest_path.exists() && !config.force {
        let existing = fs::read_to_string(&manifest_path).map_err(|source| {
            GnarkCliResolutionError::ManifestRead {
                path: manifest_path.clone(),
                source,
            }
        })?;
        if existing != manifest_text {
            return Err(GnarkCliResolutionError::InstallTargetExists(
                manifest_path.clone(),
            ));
        }
    } else {
        fs::write(&manifest_path, manifest_text).map_err(|source| {
            GnarkCliResolutionError::InstallWriteManifest {
                path: manifest_path.clone(),
                source,
            }
        })?;
    }

    Ok(GnarkCliInstallRecord {
        schema: GNARK_CLI_INSTALL_SCHEMA.to_string(),
        helper_path: helper_path.to_string_lossy().into_owned(),
        manifest_path: canonicalize_existing(&absolute_path(&manifest_path))
            .to_string_lossy()
            .into_owned(),
        sha256,
        source: config.source.clone(),
        artifact_version: config.artifact_version.clone(),
        package: "sp1-metal".to_string(),
        package_version: SP1_METAL_PACKAGE_VERSION.to_string(),
    })
}

pub fn default_manifest_candidates() -> Result<Vec<PathBuf>, GnarkCliResolutionError> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let exe = env::current_exe().map_err(GnarkCliResolutionError::CurrentExe)?;
    if let Some(exe_dir) = exe.parent() {
        paths.push(exe_dir.join("gnark-cli.manifest.json"));
        paths.push(
            exe_dir
                .join("..")
                .join("libexec")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
        paths.push(
            exe_dir
                .join("..")
                .join("share")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
    }
    if let Ok(home) = env::var("HOME") {
        let home = PathBuf::from(home);
        paths.push(
            home.join("Library")
                .join("Application Support")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
        paths.push(
            home.join(".local")
                .join("share")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
    }
    for root in ["/opt/homebrew", "/usr/local"] {
        let root = PathBuf::from(root);
        paths.push(
            root.join("libexec")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
        paths.push(
            root.join("share")
                .join("sp1-metal")
                .join("gnark-cli.manifest.json"),
        );
    }

    let mut deduped = Vec::new();
    for path in paths {
        let path = absolute_path(&path);
        if !deduped.contains(&path) {
            deduped.push(path);
        }
    }
    Ok(deduped)
}

fn validate_helper_name(name: &str) -> Result<&str, GnarkCliResolutionError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || Path::new(trimmed)
            .file_name()
            .and_then(|part| part.to_str())
            != Some(trimmed)
    {
        return Err(GnarkCliResolutionError::InvalidHelperName(name.to_string()));
    }
    Ok(trimmed)
}

fn copy_permissions(from: &Path, to: &Path) -> Result<(), GnarkCliResolutionError> {
    let permissions = fs::metadata(from)
        .map_err(|source| GnarkCliResolutionError::HelperRead {
            path: from.to_path_buf(),
            source,
        })?
        .permissions();
    fs::set_permissions(to, permissions).map_err(|source| {
        GnarkCliResolutionError::InstallPermissions {
            path: to.to_path_buf(),
            source,
        }
    })
}

pub fn normalize_sha256(value: &str) -> Result<String, GnarkCliResolutionError> {
    let mut text = value.trim().to_ascii_lowercase();
    if let Some(rest) = text.strip_prefix("sha256:") {
        text = rest.to_string();
    }
    if let Some(rest) = text.strip_prefix("0x") {
        text = rest.to_string();
    }
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(GnarkCliResolutionError::InvalidSha256(value.to_string()));
    }
    Ok(text)
}

pub fn file_sha256(path: &Path) -> Result<String, GnarkCliResolutionError> {
    let mut file = fs::File::open(path).map_err(|source| GnarkCliResolutionError::HelperRead {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1024 * 64];
    loop {
        let count =
            file.read(&mut buffer)
                .map_err(|source| GnarkCliResolutionError::HelperRead {
                    path: path.to_path_buf(),
                    source,
                })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn resolve_candidate(
    candidate: Candidate,
    config: &GnarkCliResolverConfig,
) -> Result<GnarkCliResolution, GnarkCliResolutionError> {
    let path = canonicalize_existing(&absolute_path(&candidate.path));
    if !is_executable_file(&path) {
        return Err(GnarkCliResolutionError::NotExecutable(path));
    }

    let expected = expected_sha256(config, candidate.manifest.as_ref())?;
    if config.require_checksum && expected.is_none() {
        return Err(GnarkCliResolutionError::MissingSha256Pin);
    }

    let actual = file_sha256(&path)?;
    if let Some(expected) = &expected {
        if &actual != expected {
            return Err(GnarkCliResolutionError::ChecksumMismatch {
                path,
                expected: expected.clone(),
                actual,
            });
        }
    }
    let circuit_artifacts = if config.require_circuit_artifacts {
        let status = groth16_circuit_artifacts_status()?;
        if !status.ready {
            return Err(GnarkCliResolutionError::MissingCircuitArtifacts {
                system: status.system.clone(),
                version: status.version.clone(),
                path: PathBuf::from(&status.path),
                missing: status.missing_files.join(", "),
            });
        }
        Some(status)
    } else {
        None
    };

    Ok(GnarkCliResolution {
        schema: GNARK_CLI_RESOLUTION_SCHEMA.to_string(),
        path: path.to_string_lossy().into_owned(),
        sha256: actual,
        source: candidate.source,
        package: "sp1-metal".to_string(),
        package_version: SP1_METAL_PACKAGE_VERSION.to_string(),
        checksum_verified: expected.is_some(),
        manifest: candidate
            .manifest_path
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default(),
        artifact_version: candidate.artifact_version,
        circuit_artifacts,
    })
}

fn normalize_circuit_system(system: &str) -> Result<String, GnarkCliResolutionError> {
    let normalized = system.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" | "groth16" => Ok("groth16".to_string()),
        other => Err(GnarkCliResolutionError::UnsupportedCircuitSystem(
            other.to_string(),
        )),
    }
}

fn required_circuit_files(
    system: &str,
) -> Result<&'static [&'static str], GnarkCliResolutionError> {
    match normalize_circuit_system(system)?.as_str() {
        "groth16" => Ok(REQUIRED_GROTH16_CIRCUIT_FILES),
        other => Err(GnarkCliResolutionError::UnsupportedCircuitSystem(
            other.to_string(),
        )),
    }
}

fn download_circuit_artifacts(url: &str, out: &Path) -> Result<(), GnarkCliResolutionError> {
    let output = Command::new("curl")
        .args(["-L", "--fail", "--retry", "3", "-o"])
        .arg(out)
        .arg(url)
        .output()
        .map_err(
            |source| GnarkCliResolutionError::CircuitArtifactsCommandStart {
                action: format!("download SP1 circuit artifacts from {url}"),
                source,
            },
        )?;
    if !output.status.success() {
        return Err(GnarkCliResolutionError::CircuitArtifactsCommandFailed {
            action: format!("download SP1 circuit artifacts from {url}"),
            status: output.status.to_string(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(())
}

fn expected_sha256(
    config: &GnarkCliResolverConfig,
    manifest: Option<&Value>,
) -> Result<Option<String>, GnarkCliResolutionError> {
    if let Some(value) = &config.helper_sha256 {
        return normalize_sha256(value).map(Some);
    }
    if let Some(manifest) = manifest {
        if let Some(value) = manifest
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
        {
            return normalize_sha256(value).map(Some);
        }
    }
    Ok(None)
}

fn read_manifest(path: &Path) -> Result<Value, GnarkCliResolutionError> {
    let text =
        fs::read_to_string(path).map_err(|source| GnarkCliResolutionError::ManifestRead {
            path: path.to_path_buf(),
            source,
        })?;
    let value: Value =
        serde_json::from_str(&text).map_err(|source| GnarkCliResolutionError::ManifestJson {
            path: path.to_path_buf(),
            source,
        })?;
    if !value.is_object() {
        return Err(GnarkCliResolutionError::ManifestNotObject(
            path.to_path_buf(),
        ));
    }
    match value.get("schema").and_then(Value::as_str) {
        Some(schema) if schema == GNARK_CLI_MANIFEST_SCHEMA => {}
        Some(schema) => {
            return Err(GnarkCliResolutionError::UnsupportedManifestSchema(
                schema.to_string(),
            ));
        }
        None => {
            return Err(GnarkCliResolutionError::UnsupportedManifestSchema(
                "<missing>".to_string(),
            ));
        }
    }
    match value.get("package_version") {
        Some(found) if found.as_str() == Some(SP1_METAL_PACKAGE_VERSION) => {}
        Some(found) => {
            return Err(GnarkCliResolutionError::ManifestVersionMismatch {
                path: path.to_path_buf(),
                found: found.clone(),
            });
        }
        None => {
            return Err(GnarkCliResolutionError::ManifestMissingPackageVersion(
                path.to_path_buf(),
            ));
        }
    }
    if value.get("digest").is_some() {
        return Err(GnarkCliResolutionError::ManifestUnsupportedDigestKey(
            path.to_path_buf(),
        ));
    }
    Ok(value)
}

fn resolve_manifest(
    manifest_path: PathBuf,
    config: &GnarkCliResolverConfig,
) -> Result<GnarkCliResolution, GnarkCliResolutionError> {
    let manifest_path = canonicalize_existing(&absolute_path(&manifest_path));
    let manifest = read_manifest(&manifest_path)?;
    let candidate = candidate_from_manifest(manifest_path, manifest)?;
    resolve_candidate(candidate, config)
}

fn candidate_from_manifest(
    manifest_path: PathBuf,
    manifest: Value,
) -> Result<Candidate, GnarkCliResolutionError> {
    let raw = manifest
        .get("binary_path")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| GnarkCliResolutionError::ManifestMissingBinary(manifest_path.clone()))?;
    let mut path = expand_path(Path::new(raw));
    if path.is_relative() {
        path = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(path);
    }
    let source = manifest
        .get("source")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("manifest:{}", manifest_path.display()));
    let artifact_version = manifest
        .get("artifact_version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(Candidate {
        path,
        source,
        manifest_path: Some(absolute_path(&manifest_path)),
        manifest: Some(manifest),
        artifact_version,
    })
}

fn first_env_path(names: &[&str]) -> Option<PathBuf> {
    first_env_path_with_name(names).map(|(_, path)| path)
}

fn first_env_path_with_name<'a>(names: &'a [&'a str]) -> Option<(&'a str, PathBuf)> {
    names
        .iter()
        .filter_map(|name| env::var(name).ok().map(|value| (*name, value)))
        .map(|(name, value)| (name, value.trim().to_string()))
        .find(|(_, value)| !value.is_empty())
        .map(|(name, value)| (name, PathBuf::from(value)))
}

fn first_env_value(names: &[&str]) -> Option<String> {
    names
        .iter()
        .filter_map(|name| env::var(name).ok())
        .map(|value| value.trim().to_string())
        .find(|value| !value.is_empty())
}

fn expand_path(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if text == "~" {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    if let Some(rest) = text.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

fn absolute_path(path: &Path) -> PathBuf {
    let path = expand_path(path);
    if path.is_absolute() {
        path
    } else {
        env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

fn canonicalize_existing(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&Path>)]) -> Self {
            let mut saved = Vec::with_capacity(vars.len());
            for &(key, value) in vars {
                saved.push((key, env::var_os(key)));
                match value {
                    Some(v) => env::set_var(key, v),
                    None => env::remove_var(key),
                }
            }
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                match value {
                    Some(v) => env::set_var(key, v),
                    None => env::remove_var(key),
                }
            }
        }
    }

    fn write_executable(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, format!("#!/bin/sh\n# {name}\nexit 0\n")).expect("write helper");
        #[cfg(unix)]
        {
            let mut perms = fs::metadata(&path).expect("metadata").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).expect("chmod");
        }
        path
    }

    #[test]
    fn same_path_has_distinct_source_for_config_and_env_entry_points() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("tempdir");
        let helper = write_executable(dir.path(), "shared-helper");
        let helper_sha = file_sha256(&helper).expect("sha256");
        let helper_sha_path = PathBuf::from(&helper_sha);

        for (path_var, sha_var, expected_env_source) in [
            (
                "SP1_METAL_GNARK_CLI",
                "SP1_METAL_GNARK_CLI_SHA256",
                "env:SP1_METAL_GNARK_CLI",
            ),
            ("SP1_GNARK_CLI", "SP1_GNARK_CLI_SHA256", "env:SP1_GNARK_CLI"),
        ] {
            let _env = EnvGuard::set(&[
                ("SP1_METAL_GNARK_CLI", None),
                ("SP1_METAL_GNARK_CLI_SHA256", None),
                ("SP1_GNARK_CLI", None),
                ("SP1_GNARK_CLI_SHA256", None),
                ("SP1_METAL_GNARK_CLI_MANIFEST", None),
                ("SP1_METAL_REQUIRE_GROTH16_ARTIFACTS", None),
                (path_var, Some(helper.as_path())),
                (sha_var, Some(helper_sha_path.as_path())),
            ]);

            let from_env = resolve_gnark_cli_from_env().expect("resolve via env entry point");
            let from_config = resolve_gnark_cli(&GnarkCliResolverConfig {
                helper_path: Some(helper.clone()),
                helper_sha256: Some(helper_sha.clone()),
                ..Default::default()
            })
            .expect("resolve same path via explicit config");

            assert_eq!(
                from_env.path,
                canonicalize_existing(&helper).to_string_lossy()
            );
            assert_eq!(from_config.path, from_env.path);
            assert!(from_env.checksum_verified);
            assert!(from_config.checksum_verified);
            assert_eq!(from_env.source, expected_env_source);
            assert_eq!(from_config.source, "config:helper_path");
        }
    }

    #[test]
    fn explicit_helper_path_is_not_mislabeled_by_unrelated_env_vars() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("tempdir");
        let explicit_helper = write_executable(dir.path(), "explicit-helper");
        let env_helper = write_executable(dir.path(), "env-helper");
        let explicit_sha = file_sha256(&explicit_helper).expect("sha256");

        let _env = EnvGuard::set(&[
            ("SP1_METAL_GNARK_CLI", Some(env_helper.as_path())),
            ("SP1_GNARK_CLI", Some(env_helper.as_path())),
            ("SP1_METAL_GNARK_CLI_MANIFEST", None),
        ]);

        let resolved = resolve_gnark_cli(&GnarkCliResolverConfig {
            helper_path: Some(explicit_helper.clone()),
            helper_sha256: Some(explicit_sha),
            ..Default::default()
        })
        .expect("resolve explicit helper");

        assert_eq!(resolved.source, "config:helper_path");
        assert_eq!(
            PathBuf::from(&resolved.path),
            canonicalize_existing(&explicit_helper)
        );
    }

    #[test]
    fn from_env_override_reports_explicit_config_source() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("tempdir");
        let env_helper = write_executable(dir.path(), "env-helper");
        let override_helper = write_executable(dir.path(), "override-helper");
        let env_sha = PathBuf::from(file_sha256(&env_helper).expect("sha256"));
        let override_sha = file_sha256(&override_helper).expect("sha256");
        assert_ne!(env_sha.to_string_lossy(), override_sha);

        for (path_var, sha_var) in [
            ("SP1_METAL_GNARK_CLI", "SP1_METAL_GNARK_CLI_SHA256"),
            ("SP1_GNARK_CLI", "SP1_GNARK_CLI_SHA256"),
        ] {
            let _env = EnvGuard::set(&[
                ("SP1_METAL_GNARK_CLI", None),
                ("SP1_METAL_GNARK_CLI_SHA256", None),
                ("SP1_GNARK_CLI", None),
                ("SP1_GNARK_CLI_SHA256", None),
                ("SP1_METAL_GNARK_CLI_MANIFEST", None),
                ("SP1_METAL_REQUIRE_GROTH16_ARTIFACTS", None),
                (path_var, Some(env_helper.as_path())),
                (sha_var, Some(env_sha.as_path())),
            ]);

            let mut config = GnarkCliResolverConfig::from_env();
            config.helper_path = Some(override_helper.clone());
            config.helper_sha256 = Some(override_sha.clone());

            let resolved = resolve_gnark_cli(&config).expect("resolve overridden helper");
            assert_eq!(resolved.source, "config:helper_path");
            assert_eq!(
                PathBuf::from(&resolved.path),
                canonicalize_existing(&override_helper)
            );
            assert_eq!(resolved.sha256, override_sha);
            assert!(resolved.checksum_verified);

            let resolved_with = resolve_gnark_cli_from_env_with(|cfg| {
                cfg.helper_path = Some(override_helper.clone());
                cfg.helper_sha256 = Some(override_sha.clone());
            })
            .expect("resolve overridden helper via from_env_with");
            assert_eq!(resolved_with.source, "config:helper_path");
            assert_eq!(
                PathBuf::from(&resolved_with.path),
                canonicalize_existing(&override_helper)
            );
            assert_eq!(resolved_with.sha256, override_sha);
            assert!(resolved_with.checksum_verified);
        }
    }

    #[test]
    fn from_env_preserves_env_source_labels() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().expect("tempdir");
        let primary = write_executable(dir.path(), "primary-helper");
        let legacy = write_executable(dir.path(), "legacy-helper");
        let primary_sha_str = file_sha256(&primary).expect("sha256");
        let primary_sha = PathBuf::from(&primary_sha_str);
        let legacy_sha = PathBuf::from(file_sha256(&legacy).expect("sha256"));

        {
            let _env = EnvGuard::set(&[
                ("SP1_METAL_GNARK_CLI", Some(primary.as_path())),
                ("SP1_METAL_GNARK_CLI_SHA256", Some(primary_sha.as_path())),
                ("SP1_GNARK_CLI", Some(legacy.as_path())),
                ("SP1_GNARK_CLI_SHA256", Some(legacy_sha.as_path())),
                ("SP1_METAL_GNARK_CLI_MANIFEST", None),
                ("SP1_METAL_REQUIRE_GROTH16_ARTIFACTS", None),
            ]);
            let resolved = resolve_gnark_cli_from_env().expect("resolve primary env");
            assert_eq!(resolved.source, "env:SP1_METAL_GNARK_CLI");
            assert_eq!(
                PathBuf::from(&resolved.path),
                canonicalize_existing(&primary)
            );
        }

        {
            let _env = EnvGuard::set(&[
                ("SP1_METAL_GNARK_CLI", Some(primary.as_path())),
                ("SP1_METAL_GNARK_CLI_SHA256", None),
                ("SP1_GNARK_CLI", None),
                ("SP1_GNARK_CLI_SHA256", None),
                ("SP1_METAL_GNARK_CLI_MANIFEST", None),
                ("SP1_METAL_REQUIRE_GROTH16_ARTIFACTS", None),
            ]);
            let resolved = resolve_gnark_cli_from_env_with(|config| {
                config.helper_sha256 = Some(primary_sha_str);
            })
            .expect("resolve env helper with checksum-only override");
            assert_eq!(resolved.source, "env:SP1_METAL_GNARK_CLI");
        }

        {
            let _env = EnvGuard::set(&[
                ("SP1_METAL_GNARK_CLI", None),
                ("SP1_METAL_GNARK_CLI_SHA256", None),
                ("SP1_GNARK_CLI", Some(legacy.as_path())),
                ("SP1_GNARK_CLI_SHA256", Some(legacy_sha.as_path())),
                ("SP1_METAL_GNARK_CLI_MANIFEST", None),
                ("SP1_METAL_REQUIRE_GROTH16_ARTIFACTS", None),
            ]);
            let resolved = resolve_gnark_cli_from_env().expect("resolve legacy env");
            assert_eq!(resolved.source, "env:SP1_GNARK_CLI");
            assert_eq!(
                PathBuf::from(&resolved.path),
                canonicalize_existing(&legacy)
            );
        }
    }
}
