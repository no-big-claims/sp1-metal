#!/usr/bin/env bash
# Build the package-owned native gnark-cli-macos helper from the checked-out sources.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
GNARK_DIR="$REPO_ROOT/verification/gnark-metal"
OUT_DIR="$REPO_ROOT/target/libexec/sp1-metal"
BUILD_DIR="$REPO_ROOT/target/gnark-cli-build"
ARTIFACT_VERSION="${SP1_METAL_GNARK_ARTIFACT_VERSION:-sp1-gnark-v6.1.0-mac-native-metal-v1}"
SOURCE_LABEL="${SP1_METAL_GNARK_SOURCE:-sp1-metal-native-build}"
PYTHON="${SP1_METAL_PYTHON:-python3}"
CLEAN=false
FORCE=false
JSON_OUTPUT=false

usage() {
  cat <<'EOF'
Build native gnark-cli-macos from sp1-metal source.

Usage:
  build_gnark_cli_macos.sh [--out-dir <dir>] [--build-dir <dir>] [--artifact-version <version>] [--source <label>] [--clean] [--force] [--json]

Options:
  --out-dir <dir>             Directory receiving gnark-cli-macos and manifests.
  --build-dir <dir>           Staging directory for Go and Metal build inputs.
  --artifact-version <value>  Artifact version recorded in gnark-cli.manifest.json.
  --source <label>            Provenance label recorded in manifests.
  --clean                     Remove the staging directory before building.
  --force                     Replace an existing output helper/manifest.
  --json                      Print the install manifest JSON after building.
  --help                      Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --artifact-version)
      ARTIFACT_VERSION="$2"
      shift 2
      ;;
    --source)
      SOURCE_LABEL="$2"
      shift 2
      ;;
    --clean)
      CLEAN=true
      shift
      ;;
    --force)
      FORCE=true
      shift
      ;;
    --json)
      JSON_OUTPUT=true
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "unexpected argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

export PATH="/opt/homebrew/bin:/usr/local/go/bin:/usr/local/bin:$PATH"

require_tool() {
  local name="$1"
  if ! command -v "$name" >/dev/null 2>&1; then
    echo "missing required tool: $name" >&2
    exit 1
  fi
}

abs_path() {
  "$PYTHON" - "$1" <<'PY'
import pathlib
import sys

print(pathlib.Path(sys.argv[1]).expanduser().resolve(strict=False))
PY
}

sha256_file() {
  "$PYTHON" - "$1" <<'PY'
import hashlib
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
h = hashlib.sha256()
with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
print(h.hexdigest())
PY
}

require_tool "$PYTHON"
require_tool go
require_tool clang
require_tool patch
require_tool xcrun

OUT_DIR="$(abs_path "$OUT_DIR")"
BUILD_DIR="$(abs_path "$BUILD_DIR")"

GNARK_CRYPTO_VERSION="$(
  awk '$1 == "github.com/consensys/gnark-crypto" { print $2; exit }' "$GNARK_DIR/go.mod"
)"
if [[ -z "$GNARK_CRYPTO_VERSION" ]]; then
  echo "could not find github.com/consensys/gnark-crypto version in $GNARK_DIR/go.mod" >&2
  exit 1
fi
PACKAGE_VERSION="$(
  awk -F'"' '$1 ~ /^version = / { print $2; exit }' "$REPO_ROOT/crates/sp1-metal/Cargo.toml"
)"
if [[ -z "$PACKAGE_VERSION" ]]; then
  echo "could not find package version in crates/sp1-metal/Cargo.toml" >&2
  exit 1
fi

if [[ "$CLEAN" == true ]]; then
  rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR" "$OUT_DIR"
rm -rf "$BUILD_DIR/sp1" "$BUILD_DIR/cmd" "$BUILD_DIR/prooflock"
cp "$GNARK_DIR/go.mod" "$BUILD_DIR/go.mod"
cp "$GNARK_DIR/go.sum" "$BUILD_DIR/go.sum"
cp -R "$GNARK_DIR/sp1" "$BUILD_DIR/sp1"
cp -R "$GNARK_DIR/prooflock" "$BUILD_DIR/prooflock"
mkdir -p "$BUILD_DIR/cmd"
cp "$GNARK_DIR/cmd_main.go" "$BUILD_DIR/cmd/main.go"

"$PYTHON" "$SCRIPT_DIR/gnark_metal.py" --build-dir "$BUILD_DIR"

HELPER="$OUT_DIR/gnark-cli-macos"
if [[ -e "$HELPER" && "$FORCE" != true ]]; then
  echo "$HELPER already exists; pass --force to replace it" >&2
  exit 1
fi

(
  cd "$BUILD_DIR"
  bash "$SCRIPT_DIR/build_go_helper.sh" "$HELPER"
)
chmod 0755 "$HELPER"
HELPER_SHA256="$(sha256_file "$HELPER")"

BUILD_MANIFEST="$OUT_DIR/gnark-cli.build-manifest.json"
INSTALL_MANIFEST="$OUT_DIR/gnark-cli.manifest.json"
SOURCE_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
SOURCE_DIRTY="$(git -C "$REPO_ROOT" status --short 2>/dev/null | sed -n '1p' || true)"

"$PYTHON" - \
  "$REPO_ROOT" \
  "$HELPER_SHA256" \
  "$ARTIFACT_VERSION" \
  "$SOURCE_LABEL" \
  "$PACKAGE_VERSION" \
  "$GNARK_CRYPTO_VERSION" \
  "$SOURCE_COMMIT" \
  "$SOURCE_DIRTY" \
  "$BUILD_MANIFEST" \
  "$INSTALL_MANIFEST" <<'PY'
import hashlib
import json
import pathlib
import sys

(
    repo_root_arg,
    helper_sha256,
    artifact_version,
    source_label,
    package_version,
    gnark_crypto_version,
    source_commit,
    source_dirty,
    build_manifest_arg,
    install_manifest_arg,
) = sys.argv[1:]
repo_root = pathlib.Path(repo_root_arg)
build_manifest = pathlib.Path(build_manifest_arg)
install_manifest = pathlib.Path(install_manifest_arg)

def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

tracked = [
    "verification/gnark-metal/go.mod",
    "verification/gnark-metal/go.sum",
    "verification/gnark-metal/sp1/groth16-v6.1.0.sha256",
    "verification/gnark-metal/cmd_main.go",
    "verification/gnark-metal/prooflock/lock_unix.go",
    "packaging/gnark-metal.lock.json",
    "packaging/gnark_metal.py",
    "packaging/build_go_helper.sh",
    "packaging/sp1-metal-go-tool",
    "packaging/build_gnark_cli_macos.sh",
]
tracked.extend(
    str(path.relative_to(repo_root))
    for path in sorted((repo_root / "verification/gnark-metal/sp1").rglob("*.go"))
    if not path.name.endswith("_test.go")
)
tracked_inputs = [
    {"path": item, "sha256": sha(repo_root / item)}
    for item in tracked
]
build_manifest_value = {
    "schema": "sp1-metal.gnark-cli-build.v1",
    "package": "sp1-metal",
    "package_version": package_version,
    "helper_kind": "native-binary",
    "binary_path": "gnark-cli-macos",
    "sha256": helper_sha256,
    "artifact_version": artifact_version,
    "source": source_label,
    "source_repo": "sp1-metal",
    "source_commit": source_commit,
    "source_dirty": bool(source_dirty),
    "gnark_metal": json.loads((repo_root / "packaging/gnark-metal.lock.json").read_text()),
    "go_module": "github.com/succinctlabs/sp1-recursion-gnark",
    "gnark_crypto_version": gnark_crypto_version,
    "tracked_inputs": tracked_inputs,
}
build_manifest.write_text(json.dumps(build_manifest_value, indent=2, sort_keys=True) + "\n")
install_manifest_value = {
    "schema": "sp1-metal.gnark-cli-manifest.v1",
    "binary_path": "gnark-cli-macos",
    "sha256": helper_sha256,
    "artifact_version": artifact_version,
    "source": source_label,
    "package": "sp1-metal",
    "package_version": package_version,
    "helper_kind": "native-binary",
    "build_manifest_path": "gnark-cli.build-manifest.json",
    "build_manifest_sha256": sha(build_manifest),
}
install_manifest.write_text(json.dumps(install_manifest_value, indent=2, sort_keys=True) + "\n")
PY

if [[ "$JSON_OUTPUT" == true ]]; then
  cat "$INSTALL_MANIFEST"
else
  echo "built $HELPER"
  echo "manifest $INSTALL_MANIFEST"
fi
