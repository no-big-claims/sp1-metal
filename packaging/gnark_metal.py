#!/usr/bin/env python3
"""Materialize the pinned Gnark Metal source and prepare the wrapper's Go dependencies."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_FILE = ROOT / "packaging/gnark-metal.lock.json"


def prepare(build, wrapper, metallib=None):
    pin = json.loads(PIN_FILE.read_text())
    rev = pin["commit"]
    if not re.fullmatch(r"[a-f0-9]{40}", rev):
        raise ValueError("Gnark Metal requires an exact Git commit")
    build.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as temp:
        stage = Path(temp)
        store = os.environ.get("GNARK_METAL_SOURCE")
        if not store:
            store = str(stage / "repository")
            subprocess.run(["git", "init", "-q", "--bare", store], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    store,
                    "-c",
                    "credential.useHttpPath=true",
                    "fetch",
                    "-q",
                    "--depth=1",
                    pin["repository"],
                    rev,
                ],
                check=True,
            )
        source = stage / "gnark-metal-source"
        source.mkdir()
        archive = stage / "source.tar"
        git = ["git", "--no-replace-objects", "-C", store]
        if (
            subprocess.check_output([*git, "cat-file", "-t", rev], text=True).strip()
            != "commit"
        ):
            raise ValueError("Gnark Metal pin must identify a commit")
        subprocess.run([*git, "archive", "-o", str(archive), rev], check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        modules = stage / "modules"
        command = [
            sys.executable,
            str(source / "packaging/prepare.py"),
            "--profile",
            pin["profile"],
            "--proving-decoder",
            "--out",
            str(modules),
        ]
        if metallib:
            command.extend(["--metallib", str(metallib)])
        subprocess.run(command, check=True)
        record = json.loads((modules / "modules.json").read_text())
        mod = wrapper.read_text()
        expected = "github.com/consensys/gnark-crypto " + record["gnark_crypto_version"]
        replacement = (
            "replace github.com/consensys/gnark => github.com/p4u/gnark "
            + record["gnark_version"]
        )
        if (
            expected not in {line.strip() for line in mod.splitlines()}
            or replacement not in mod.splitlines()
        ):
            raise ValueError(
                "Gnark Metal module versions disagree with the SP1 wrapper"
            )
        for path in [source, modules / "gnark-crypto-local", modules / "gnark-local"]:
            target = build / path.name
            if target.exists():
                shutil.rmtree(target)
            path.rename(target)
        wrapper.write_text(
            mod.replace(
                replacement, "replace github.com/consensys/gnark => ./gnark-local"
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--metallib", type=Path)
    args = parser.parse_args()
    prepare(args.build_dir.resolve(), args.build_dir / "go.mod", args.metallib)
