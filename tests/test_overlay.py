"""Unit tests for compact SP1/SLOP Metal overlay preparation."""

import hashlib
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGING = Path(__file__).resolve().parents[1] / "packaging"
sys.path.insert(0, str(PACKAGING))
import overlay  # noqa: E402


class OverlayTests(unittest.TestCase):
    def test_default_spec_loads_and_patches_exist(self):
        spec, spec_dir = overlay.load_spec()
        self.assertEqual(spec["schema"], "sp1-metal.overlay-spec.v1")
        self.assertEqual(spec["id"], overlay.DEFAULT_SPEC)
        self.assertEqual(len(spec["patches"]), 4)
        for item in spec["patches"]:
            self.assertTrue((spec_dir / item["patch"]).is_file())
            self.assertNotIn("patch_sha256", item)

    def test_sp1_640_spec_loads_and_patches_exist(self):
        spec, spec_dir = overlay.load_spec("sp1-6.4.0-slop-6.4.0")
        self.assertEqual(spec["schema"], "sp1-metal.overlay-spec.v1")
        self.assertEqual(spec["id"], "sp1-6.4.0-slop-6.4.0")
        self.assertEqual(spec["sp1_version"], "6.4.0")
        self.assertEqual(spec["slop_version"], "6.4.0")
        self.assertEqual(len(spec["patches"]), 8)
        for local_rel in spec["kernel_bindings"].values():
            self.assertTrue((overlay.ROOT / local_rel / "Cargo.toml").is_file())
        for item in spec["patches"]:
            self.assertTrue((spec_dir / item["patch"]).is_file())
            self.assertNotIn("patch_sha256", item)

    def test_unknown_spec_and_traversal_rejected(self):
        for bad in ("../escape", "nonexistent-spec", "UPPERCASE"):
            with self.assertRaises((ValueError, FileNotFoundError)):
                overlay.load_spec(bad)

    def test_offline_cache_miss_never_hits_network(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                overlay.urllib.request,
                "urlopen",
                side_effect=AssertionError("network must not be called offline"),
            ),
            self.assertRaisesRegex(ValueError, "offline build missing cached"),
        ):
            overlay.fetch_crate_archive(
                "sp1-prover", "6.2.2", "0" * 64, Path(tmp), offline=True
            )

    def test_bad_archive_digest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            archive = cache / "sp1-prover-6.2.2.crate"
            archive.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "cached archive digest mismatch"):
                overlay.fetch_crate_archive(
                    "sp1-prover", "6.2.2", "0" * 64, cache, offline=True
                )

    def test_unsafe_archive_members_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.crate"
            payload = root / "file.txt"
            payload.write_text("hi")
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(payload, arcname="pkg-1.0.0/../escape.txt")
            out = root / "out"
            out.mkdir()
            with self.assertRaisesRegex(ValueError, "unsafe crate archive member"):
                overlay.extract_crate(archive, out, "pkg-1.0.0")
            self.assertEqual(list(out.iterdir()), [])

    def test_prepare_applies_patch_replaces_tokens_and_emits_cargo_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "repo"
            for rel in (
                "kernels/metal/shaders",
                "rust/metal-bn254-poseidon2",
                "crates/metal-dispatch-hooks",
            ):
                (fake_repo / rel).mkdir(parents=True)
                (fake_repo / rel / "placeholder.txt").write_text(rel)

            spec_dir = fake_repo / "backends" / "test-spec"
            spec_dir.mkdir(parents=True)

            # Build a fake upstream crate archive with one Cargo.toml.
            pkg_src = root / "pkg-1.0.0"
            pkg_src.mkdir()
            (pkg_src / "Cargo.toml").write_text(
                '[package]\nname = "demo"\nversion = "1.0.0"\n'
            )
            cache = root / "cache"
            cache.mkdir()
            crate_tar = cache / "demo-1.0.0.crate"
            with tarfile.open(crate_tar, "w:gz") as tar:
                tar.add(pkg_src, arcname="demo-1.0.0")
            upstream_sha = hashlib.sha256(crate_tar.read_bytes()).hexdigest()

            patch_file = spec_dir / "demo.patch"
            patch_file.write_text(
                "--- a/Cargo.toml\n"
                "+++ b/Cargo.toml\n"
                "@@ -1,3 +1,6 @@\n"
                " [package]\n"
                ' name = "demo"\n'
                ' version = "1.0.0"\n'
                "+\n"
                "+[dependencies]\n"
                '+metal-dispatch-hooks = { path = "__SP1_METAL_DISPATCH_HOOKS_CRATE__" }\n'
            )
            patch_sha = hashlib.sha256(patch_file.read_bytes()).hexdigest()

            (spec_dir / "overlay.json").write_text(
                json.dumps(
                    {
                        "schema": "sp1-metal.overlay-spec.v1",
                        "id": "test-spec",
                        "sp1_version": "6.2.2",
                        "slop_version": "6.5.0",
                        "target": "aarch64-apple-darwin",
                        "kernel_bindings": {
                            "__SP1_METAL_DISPATCH_HOOKS_CRATE__": "crates/metal-dispatch-hooks"
                        },
                        "patches": [
                            {
                                "package": "demo",
                                "version": "1.0.0",
                                "upstream_sha256": upstream_sha,
                                "patch": "demo.patch",
                            }
                        ],
                    }
                )
            )

            out_plain = root / "prepared-plain"
            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(
                    overlay, "inventory", wraps=overlay.inventory
                ) as inv_plain,
            ):
                result_plain = overlay.prepare(
                    out_plain, spec_id="test-spec", cache=cache, offline=True
                )

            self.assertEqual(result_plain["schema"], "sp1-metal.prepared-overlay.v2")
            self.assertNotIn("provenance", result_plain)
            self.assertIn('sp1-sdk = "=6.2.2"', result_plain["cargo_pins"])
            self.assertIn(
                'demo = { version = "=1.0.0", default-features = false }',
                result_plain["cargo_pins"],
            )
            self.assertIn("[patch.crates-io]", result_plain["cargo_patches"])
            self.assertIn(
                str(out_plain.resolve() / "demo-1.0.0"), result_plain["cargo_patches"]
            )
            patched_toml = (out_plain / "demo-1.0.0" / "Cargo.toml").read_text()
            self.assertIn(
                str(out_plain.resolve() / "backend/crates/metal-dispatch-hooks"),
                patched_toml,
            )
            self.assertNotIn("__SP1_METAL_DISPATCH_HOOKS_CRATE__", patched_toml)
            # No custom build.rs or opt-in receipt should be written by default.
            self.assertFalse((out_plain / "demo-1.0.0" / "build.rs").exists())
            self.assertFalse((out_plain / "overlay.json").exists())
            self.assertEqual(inv_plain.call_count, 0)

            out_receipt = root / "prepared-receipt"
            real_run = overlay.subprocess.run

            def run_and_mutate_patch(cmd, *args, **kwargs):
                res = real_run(cmd, *args, **kwargs)
                # Mutating the patch file on disk after `patch` reads stdin must
                # not change the digest recorded in the receipt.
                patch_file.write_text("# modified after apply\n")
                return res

            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(
                    overlay, "inventory", wraps=overlay.inventory
                ) as inv_receipt,
                patch.object(
                    overlay.subprocess, "run", side_effect=run_and_mutate_patch
                ),
            ):
                result_receipt = overlay.prepare(
                    out_receipt,
                    spec_id="test-spec",
                    cache=cache,
                    offline=True,
                    emit_receipt=True,
                )

            self.assertEqual(result_receipt["schema"], "sp1-metal.prepared-overlay.v2")
            self.assertEqual(
                result_receipt["provenance"],
                str(out_receipt.resolve() / "overlay.json"),
            )
            # Single final inventory walk only (no pre/post per-crate walks).
            self.assertEqual(inv_receipt.call_count, 1)
            receipt = json.loads((out_receipt / "overlay.json").read_text())
            self.assertEqual(receipt["schema"], "sp1-metal.overlay.v3")
            self.assertEqual(
                receipt["provenance"],
                [
                    {
                        "package": "demo",
                        "version": "1.0.0",
                        "upstream_sha256": upstream_sha,
                        "patch": "demo.patch",
                        "patch_sha256": patch_sha,
                    }
                ],
            )
            self.assertEqual(overlay.inventory(out_receipt), receipt["files"])

    def _build_fixture(
        self, root: Path, files: dict[str, str], patch_text: str
    ) -> tuple[Path, Path]:
        fake_repo = root / "repo"
        for rel in (
            "kernels/metal/shaders",
            "rust/metal-bn254-poseidon2",
            "crates/metal-dispatch-hooks",
        ):
            (fake_repo / rel).mkdir(parents=True)
            (fake_repo / rel / "placeholder.txt").write_text(rel)

        spec_dir = fake_repo / "backends" / "test-spec"
        spec_dir.mkdir(parents=True)

        pkg_src = root / "pkg-1.0.0"
        for rel, content in files.items():
            target = pkg_src / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        cache = root / "cache"
        cache.mkdir()
        crate_tar = cache / "demo-1.0.0.crate"
        with tarfile.open(crate_tar, "w:gz") as tar:
            tar.add(pkg_src, arcname="demo-1.0.0")
        upstream_sha = hashlib.sha256(crate_tar.read_bytes()).hexdigest()

        (spec_dir / "demo.patch").write_text(patch_text)
        (spec_dir / "overlay.json").write_text(
            json.dumps(
                {
                    "schema": "sp1-metal.overlay-spec.v1",
                    "id": "test-spec",
                    "sp1_version": "6.2.2",
                    "slop_version": "6.5.0",
                    "target": "aarch64-apple-darwin",
                    "kernel_bindings": {},
                    "patches": [
                        {
                            "package": "demo",
                            "version": "1.0.0",
                            "upstream_sha256": upstream_sha,
                            "patch": "demo.patch",
                        }
                    ],
                }
            )
        )
        return fake_repo, cache

    def test_prepare_allows_clean_patch_on_file_named_offset_fuzz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo, cache = self._build_fixture(
                root,
                {
                    "Cargo.toml": '[package]\nname = "demo"\nversion = "1.0.0"\n',
                    "src/offset_fuzz.txt": "line 1\nline 2\n",
                },
                (
                    "--- a/src/offset_fuzz.txt\n"
                    "+++ b/src/offset_fuzz.txt\n"
                    "@@ -1,2 +1,3 @@\n"
                    " line 1\n"
                    "+line 1.5\n"
                    " line 2\n"
                ),
            )
            out = root / "prepared"
            with patch.object(overlay, "ROOT", fake_repo):
                overlay.prepare(out, spec_id="test-spec", cache=cache, offline=True)
            self.assertEqual(
                (out / "demo-1.0.0" / "src/offset_fuzz.txt").read_text(),
                "line 1\nline 1.5\nline 2\n",
            )

    def test_prepare_rejects_shifted_hunk_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo, cache = self._build_fixture(
                root,
                {
                    "Cargo.toml": '[package]\nname = "demo"\nversion = "1.0.0"\n',
                    "src/lib.rs": (
                        "// shifted header 1\n"
                        "// shifted header 2\n"
                        "pub fn a() {}\n"
                        "pub fn b() {}\n"
                        "pub fn c() {}\n"
                    ),
                },
                (
                    "--- a/src/lib.rs\n"
                    "+++ b/src/lib.rs\n"
                    "@@ -1,3 +1,4 @@\n"
                    " pub fn a() {}\n"
                    " pub fn b() {}\n"
                    "+pub fn inserted() {}\n"
                    " pub fn c() {}\n"
                ),
            )
            out = root / "prepared"
            with (
                patch.object(overlay, "ROOT", fake_repo),
                self.assertRaisesRegex(
                    ValueError,
                    r"(?s)patch failed to apply cleanly: demo\.patch.*offset 2 lines",
                ),
            ):
                overlay.prepare(out, spec_id="test-spec", cache=cache, offline=True)
            self.assertFalse(out.exists())

    def test_prepare_rejects_explicit_patch_sha256_in_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo, cache = self._build_fixture(
                root,
                {"Cargo.toml": '[package]\nname = "demo"\nversion = "1.0.0"\n'},
                (
                    "--- a/Cargo.toml\n"
                    "+++ b/Cargo.toml\n"
                    "@@ -1,3 +1,4 @@\n"
                    " [package]\n"
                    ' name = "demo"\n'
                    ' version = "1.0.0"\n'
                    "+# touched\n"
                ),
            )
            spec_file = fake_repo / "backends" / "test-spec" / "overlay.json"
            spec = json.loads(spec_file.read_text())
            spec["patches"][0]["patch_sha256"] = "0" * 64
            spec_file.write_text(json.dumps(spec))

            out = root / "prepared"
            with (
                patch.object(overlay, "ROOT", fake_repo),
                self.assertRaisesRegex(ValueError, r"unsupported patch_sha256"),
            ):
                overlay.prepare(out, spec_id="test-spec", cache=cache, offline=True)
            self.assertFalse(out.exists())

    def test_prepare_rejects_already_applied_patch_without_reversing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            applied_content = "line 1\nline 1.5\nline 2\n"
            fake_repo, cache = self._build_fixture(
                root,
                {
                    "Cargo.toml": '[package]\nname = "demo"\nversion = "1.0.0"\n',
                    "src/lib.rs": applied_content,
                },
                (
                    "--- a/src/lib.rs\n"
                    "+++ b/src/lib.rs\n"
                    "@@ -1,2 +1,3 @@\n"
                    " line 1\n"
                    "+line 1.5\n"
                    " line 2\n"
                ),
            )
            out = root / "prepared"
            real_run = overlay.subprocess.run
            observed_after_patch: list[str] = []

            def run_and_inspect(cmd, *args, **kwargs):
                res = real_run(cmd, *args, **kwargs)
                crate_dir = Path(cmd[cmd.index("-d") + 1])
                observed_after_patch.append((crate_dir / "src/lib.rs").read_text())
                return res

            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(overlay.subprocess, "run", side_effect=run_and_inspect),
                self.assertRaisesRegex(
                    ValueError, r"patch failed to apply cleanly: demo\.patch"
                ),
            ):
                overlay.prepare(out, spec_id="test-spec", cache=cache, offline=True)
            self.assertEqual(observed_after_patch, [applied_content])
            self.assertFalse(out.exists())

    def test_verify_resolution_accepts_overlay_and_rejects_registry_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo, cache = self._build_fixture(
                root,
                {"Cargo.toml": '[package]\nname = "demo"\nversion = "1.0.0"\n'},
                (
                    "--- a/Cargo.toml\n"
                    "+++ b/Cargo.toml\n"
                    "@@ -1,3 +1,4 @@\n"
                    " [package]\n"
                    ' name = "demo"\n'
                    ' version = "1.0.0"\n'
                    "+# patched\n"
                ),
            )
            out = root / "prepared"
            with patch.object(overlay, "ROOT", fake_repo):
                overlay.prepare(out, spec_id="test-spec", cache=cache, offline=True)
            manifest = root / "consumer" / "Cargo.toml"
            manifest.parent.mkdir()
            manifest.write_text('[package]\nname = "consumer"\nversion = "0.1.0"\n')

            ok_meta = json.dumps(
                {
                    "packages": [
                        {
                            "name": "demo",
                            "version": "1.0.0",
                            "source": None,
                            "manifest_path": str(
                                (out / "demo-1.0.0" / "Cargo.toml").resolve()
                            ),
                        }
                    ]
                }
            )
            bypass_meta = json.dumps(
                {
                    "packages": [
                        {
                            "name": "demo",
                            "version": "1.1.0",
                            "source": "registry+https://github.com/rust-lang/crates.io-index",
                            "manifest_path": str(
                                root / "registry/demo-1.1.0/Cargo.toml"
                            ),
                        }
                    ]
                }
            )

            class _Proc:
                def __init__(self, stdout: str):
                    self.returncode = 0
                    self.stdout = stdout
                    self.stderr = ""

            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(
                    overlay.subprocess, "run", return_value=_Proc(ok_meta)
                ) as run_ok,
            ):
                report = overlay.verify_resolution(manifest, out, spec_id="test-spec")
            self.assertTrue(report["verified"])
            self.assertIn("demo", report["patched_crates"])
            self.assertEqual(report["cwd"], str(manifest.parent.resolve()))
            self.assertEqual(run_ok.call_args.kwargs["cwd"], manifest.parent.resolve())

            build_subdir = manifest.parent / "subdir"
            build_subdir.mkdir()
            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(
                    overlay.subprocess, "run", return_value=_Proc(ok_meta)
                ) as run_cwd,
            ):
                report_cwd = overlay.verify_resolution(
                    manifest, out, spec_id="test-spec", cwd=build_subdir
                )
            self.assertEqual(report_cwd["cwd"], str(build_subdir.resolve()))
            self.assertEqual(run_cwd.call_args.kwargs["cwd"], build_subdir.resolve())

            with (
                patch.object(overlay, "ROOT", fake_repo),
                patch.object(
                    overlay.subprocess, "run", return_value=_Proc(bypass_meta)
                ),
                self.assertRaisesRegex(
                    ValueError,
                    r"(?s)patched crates bypassed the overlay.*demo.*version 1\.1\.0.*demo = \{ version = \"=1\.0\.0\"",
                ),
            ):
                overlay.verify_resolution(manifest, out, spec_id="test-spec")


if __name__ == "__main__":
    unittest.main()
