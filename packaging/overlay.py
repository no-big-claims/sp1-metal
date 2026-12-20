#!/usr/bin/env python3
"""Materialize the patched SP1/SLOP Metal Cargo overlay from pinned crates.io archives."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = "sp1-6.2.2-slop-6.5.0"
HUNK_DRIFT = re.compile(
    r"(?m)^\s*Hunk #\d+\b.*\b(fuzz|offset|ignored|failed)\b", re.IGNORECASE
)


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def inventory(root: Path) -> dict[str, str]:
    result = {}
    root = Path(root)
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {"target", "__pycache__", ".git"})
        for name in sorted(dirs + files):
            p = Path(directory) / name
            if p.is_symlink():
                raise ValueError(f"symlink forbidden in overlay: {p}")
            if p.is_file() and p != root / "overlay.json":
                result[p.relative_to(root).as_posix()] = digest(p)
    return result


def load_spec(spec_id: str = DEFAULT_SPEC) -> tuple[dict, Path]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]+", spec_id):
        raise ValueError(f"invalid overlay spec id: {spec_id}")
    spec_dir = (ROOT / "backends" / spec_id).resolve()
    if not spec_dir.is_relative_to((ROOT / "backends").resolve()):
        raise ValueError("overlay spec escaped backends directory")
    spec_file = spec_dir / "overlay.json"
    spec = json.loads(spec_file.read_text())
    if spec.get("schema") != "sp1-metal.overlay-spec.v1" or spec.get("id") != spec_id:
        raise ValueError(f"invalid overlay spec: {spec_file}")
    for patch in spec["patches"]:
        if not re.fullmatch(r"[a-f0-9]{64}", patch["upstream_sha256"]):
            raise ValueError(f"invalid upstream digest for {patch['package']}")
        patch_file = (spec_dir / patch["patch"]).resolve()
        if not patch_file.is_relative_to(spec_dir) or not patch_file.is_file():
            raise ValueError(f"missing or unsafe patch file: {patch['patch']}")
        if "patch_sha256" in patch:
            raise ValueError(
                f"unsupported patch_sha256 field in overlay spec for {patch['package']}: "
                "remove patch_sha256 from overlay.json"
            )
    return spec, spec_dir


def fetch_crate_archive(
    package: str, version: str, expected_sha: str, cache: Path, *, offline: bool = False
) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{package}-{version}.crate"
    if not path.exists():
        if offline:
            raise ValueError(f"offline build missing cached crate archive: {path.name}")
        url = f"https://static.crates.io/crates/{package}/{package}-{version}.crate"
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                temp_path.write_bytes(response.read())
            if digest(temp_path) != expected_sha:
                raise ValueError(f"downloaded archive digest mismatch: {package}")
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    if digest(path) != expected_sha:
        raise ValueError(f"cached archive digest mismatch: {path.name}")
    return path


def extract_crate(archive: Path, destination: Path, prefix: str) -> None:
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if (
                not parts
                or parts[0] != prefix
                or ".." in parts
                or Path(member.name).is_absolute()
                or member.issym()
                or member.islnk()
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"unsafe crate archive member: {member.name}")
        tar.extractall(destination, filter="data")


def render_cargo_pins(spec: dict) -> str:
    lines = [
        "# Exact Cargo [dependencies] pins required so Cargo resolves patched",
        "# crates to the local overlay instead of newer crates.io releases.",
        f'sp1-sdk = "={spec["sp1_version"]}"',
    ]
    for entry in spec["patches"]:
        name = entry["package"]
        version = entry["version"]
        lines.append(f'{name} = {{ version = "={version}", default-features = false }}')
    return "\n".join(lines) + "\n"


def verify_resolution(
    manifest_path: Path,
    overlay_root: Path,
    *,
    spec_id: str = DEFAULT_SPEC,
    locked: bool = False,
    features: str | None = None,
    cwd: Path | None = None,
) -> dict:
    spec, _ = load_spec(spec_id)
    manifest = Path(manifest_path).resolve()
    if not manifest.is_file():
        raise ValueError(f"Cargo manifest not found: {manifest}")
    overlay_dir = Path(overlay_root).resolve()
    if not overlay_dir.is_dir():
        raise ValueError(f"overlay directory not found: {overlay_dir}")
    # Cargo discovers `.cargo/config.toml` hierarchically starting from the
    # working directory, NOT `--manifest-path`. Default to `manifest.parent` so
    # consumer-local `.cargo/config.toml` overrides are always evaluated.
    work_dir = Path(cwd).resolve() if cwd is not None else manifest.parent
    if not work_dir.is_dir():
        raise ValueError(f"Cargo working directory not found: {work_dir}")

    cmd = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--manifest-path",
        str(manifest),
    ]
    if locked:
        cmd.append("--locked")
    if features:
        cmd.extend(["--features", features])
    result = subprocess.run(
        cmd,
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            f"cargo metadata failed for {manifest}:\n{result.stdout}{result.stderr}"
        )
    metadata = json.loads(result.stdout)
    by_name: dict[str, list[dict]] = {}
    for pkg in metadata.get("packages", []):
        by_name.setdefault(pkg["name"], []).append(pkg)

    problems: list[str] = []
    verified_crates: dict[str, dict[str, str]] = {}
    for entry in spec["patches"]:
        name = entry["package"]
        version = entry["version"]
        expected = (overlay_dir / f"{name}-{version}" / "Cargo.toml").resolve()
        resolved = by_name.get(name, [])
        if not resolved:
            problems.append(
                f"  - {name} {version}: missing from Cargo dependency graph"
            )
            continue
        matched = False
        for pkg in resolved:
            pkg_manifest = Path(pkg["manifest_path"]).resolve()
            if (
                pkg.get("source") is None
                and pkg.get("version") == version
                and pkg_manifest == expected
            ):
                matched = True
            else:
                problems.append(
                    f"  - {name}: resolved to version {pkg.get('version')} "
                    f"(source={pkg.get('source')!r}, manifest={pkg_manifest}) "
                    f"instead of overlay {expected}"
                )
        if not matched and not any(f"  - {name}:" in p for p in problems):
            problems.append(
                f"  - {name} {version}: did not resolve to overlay {expected}"
            )
        elif matched and len(resolved) == 1:
            verified_crates[name] = {
                "version": version,
                "manifest_path": str(expected),
            }

    if problems:
        raise ValueError(
            "overlay resolution verification failed; patched crates bypassed the overlay:\n"
            + "\n".join(problems)
            + "\n\nAdd these exact pins under [dependencies] in your Cargo.toml:\n"
            + render_cargo_pins(spec)
        )

    return {
        "schema": "sp1-metal.overlay-verification.v1",
        "spec": spec["id"],
        "manifest_path": str(manifest),
        "cwd": str(work_dir),
        "overlay_root": str(overlay_dir),
        "verified": True,
        "patched_crates": verified_crates,
    }


def prepare(
    output: Path,
    *,
    spec_id: str = DEFAULT_SPEC,
    cache: Path | None = None,
    offline: bool = False,
    emit_receipt: bool = False,
) -> dict:
    if cache is None:
        cache = Path.home() / ".cache/sp1-metal/crates"
    spec, spec_dir = load_spec(spec_id)
    spec_sha256 = digest(spec_dir / "overlay.json")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"fresh overlay output directory required: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "overlay"
        stage.mkdir()
        backend = stage / "backend"
        backend.mkdir()
        for rel in (
            "kernels",
            "rust",
            "crates/metal-dispatch-hooks",
        ):
            shutil.copytree(
                ROOT / rel,
                backend / rel,
                ignore=shutil.ignore_patterns(
                    "target", "__pycache__", "*.pyc", ".DS_Store"
                ),
            )
        provenance = []
        replacements = spec["kernel_bindings"]
        for entry in spec["patches"]:
            name = entry["package"]
            version = entry["version"]
            prefix = f"{name}-{version}"
            crate_archive = fetch_crate_archive(
                name, version, entry["upstream_sha256"], cache, offline=offline
            )
            extract_crate(crate_archive, stage, prefix)
            crate = stage / prefix
            patch_file = spec_dir / entry["patch"]
            patch_bytes = patch_file.read_bytes()
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            result = subprocess.run(
                [
                    "patch",
                    "--verbose",
                    "-t",
                    # -N must follow -t on Apple patch so batch mode cannot assume -R.
                    "-N",
                    "-F",
                    "0",
                    "-p1",
                    "-d",
                    str(crate),
                ],
                input=patch_bytes,
                capture_output=True,
                check=False,
                env={**os.environ, "LC_ALL": "C"},
            )
            stdout = result.stdout.decode(errors="replace")
            stderr = result.stderr.decode(errors="replace")
            if (
                result.returncode
                or HUNK_DRIFT.search(stdout)
                or HUNK_DRIFT.search(stderr)
            ):
                raise ValueError(
                    f"patch failed to apply cleanly: {patch_file.name}\n{stdout}{stderr}"
                )
            cargo = crate / "Cargo.toml"
            text = cargo.read_text()
            for token, local in replacements.items():
                text = text.replace(
                    token, json.dumps(str(output / "backend" / local))[1:-1]
                )
            cargo.write_text(text)
            if emit_receipt:
                provenance.append(
                    {
                        "package": name,
                        "version": version,
                        "upstream_sha256": entry["upstream_sha256"],
                        "patch": entry["patch"],
                        "patch_sha256": patch_sha,
                    }
                )
        if emit_receipt:
            receipt = {
                "schema": "sp1-metal.overlay.v3",
                "spec": spec["id"],
                "spec_sha256": spec_sha256,
                "provenance": provenance,
                "files": inventory(stage),
            }
            (stage / "overlay.json").write_bytes(canonical(receipt) + b"\n")
        stage.rename(output)

    lines = ["", "[patch.crates-io]"]
    for entry in spec["patches"]:
        name = entry["package"]
        version = entry["version"]
        lines.append(
            f"{name} = {{ path = {json.dumps(str(output / f'{name}-{version}'))} }}"
        )
    cargo_patches = "\n".join(lines) + "\n"
    cargo_pins = render_cargo_pins(spec)
    response = {
        "schema": "sp1-metal.prepared-overlay.v2",
        "spec": spec["id"],
        "spec_sha256": spec_sha256,
        "overlay_root": str(output),
        "cargo_pins": cargo_pins,
        "cargo_patches": cargo_patches,
    }
    if emit_receipt:
        response["provenance"] = str(output / "overlay.json")
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Prepare a patched SP1/SLOP Metal overlay")
    prep.add_argument("--spec", default=DEFAULT_SPEC)
    prep.add_argument("--out", "--output-dir", dest="out", type=Path, required=True)
    prep.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/sp1-metal/crates"
    )
    prep.add_argument("--offline", action="store_true")
    prep.add_argument(
        "--emit-receipt",
        action="store_true",
        help="Write an overlay.json build receipt inside the prepared overlay directory",
    )
    prep.add_argument(
        "--emit-pins",
        action="store_true",
        help="Also print exact [dependencies] version pins required for Cargo to select the overlay",
    )
    prep.add_argument("--json", action="store_true")

    ver = sub.add_parser(
        "verify",
        help="Verify via cargo metadata that every patched crate resolves to the overlay",
    )
    ver.add_argument("--spec", default=DEFAULT_SPEC)
    ver.add_argument("--overlay", type=Path, required=True)
    ver.add_argument("--manifest-path", type=Path, required=True)
    ver.add_argument(
        "--cwd",
        type=Path,
        default=None,
        help="Working directory for cargo metadata (defaults to manifest directory so .cargo/config.toml is respected)",
    )
    ver.add_argument("--locked", action="store_true")
    ver.add_argument("--features", default=None)
    ver.add_argument("--json", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare":
        offline = (
            args.offline or os.environ.get("CARGO_NET_OFFLINE", "").lower() == "true"
        )
        prepared = prepare(
            args.out,
            spec_id=args.spec,
            cache=args.cache.resolve(),
            offline=offline,
            emit_receipt=args.emit_receipt,
        )
        if args.json:
            print(json.dumps(prepared, indent=2))
        else:
            if args.emit_pins:
                print(prepared["cargo_pins"], end="")
            print(prepared["cargo_patches"], end="")
    elif args.command == "verify":
        report = verify_resolution(
            args.manifest_path,
            args.overlay,
            spec_id=args.spec,
            locked=args.locked,
            features=args.features,
            cwd=args.cwd,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"Verified {len(report['patched_crates'])} patched crates for "
                f"{report['spec']} against {report['overlay_root']}"
            )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"sp1-metal overlay error: {error}")
