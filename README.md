# SP1 Metal

> **Experimental · Independent review welcome**
>
> This project is independently developed and has not undergone a formal security or cryptographic audit. It is intended for research, benchmarking, and evaluation. Independent review is strongly encouraged before production use.
>
> **Trust boundary:** This backend accelerates prover-side computation only; it does not modify circuit constraints, guest programs, or the upstream verifier. Every generated proof is still verified by the unmodified upstream verifier (`sp1-verifier` / `gnark`). However, prover-side bugs in Metal field/curve/MSM kernels can still cause failed or invalid proofs, edge-case arithmetic errors (e.g. carries, point-at-infinity, bucket splits), crashes, or subtle side-channel / blinding issues.
>
> **Review and testing welcome:**
> - **Cryptography & shader review:** finite-field arithmetic (KoalaBear AIR / LogUp / Poseidon2 kernels and BN254 `bn254.h` via Gnark Metal), fixed-window signed-digit recoding / bucket accumulation, edge cases, and CGo/Objective-C memory safety.
> - **Hardware testing:** testing across M1 / M2 / M3 / M4 Macs and different unified memory sizes (16 GB to 192 GB), especially under large MSMs / multi-shard proofs.
> - Please open an issue or PR for bugs, test reports, or benchmark results.

SP1 Metal accelerates selected stages of the SP1 prover on Apple Silicon using Metal kernels and a native Gnark helper. Upstream SP1 uses BN254 for its Groth16 wrapper. The KoalaBear AIR, LogUp/GKR, Reed–Solomon DFT, and Poseidon2 Metal kernels accelerate the STARK stages independently of that wrapper.

The Groth16 wrapper fetches [Gnark Metal](https://github.com/no-big-claims/gnark-metal) at the commit in [the dependency lock](packaging/gnark-metal.lock.json). Generic gnark circuits can use that project directly.

Two side-by-side Cargo overlay specs are provided:

- **`sp1-6.2.2-slop-6.5.0` (default):** Pins upstream SP1 6.2.2 / SLOP 6.5.0 crate archives with four Metal patches (controlled via `SP1_METAL_*=1` env toggles).
- **`sp1-6.4.0-slop-6.4.0`:** Combined SP1 6.4.0 / SLOP 6.4.0 backend pairing the No Big Claims outer Groth16 & integrity stack (upgraded to single-submission whole-tree outer BN254 Merkle, wrap-PK cache, native Gnark Metal helper, mandatory GPU execution with zero `SP1_METAL_*` env toggles, strict `MTLCommandBufferStatus` + `NSError` diagnostics, empty-submission rejection, and six-stage `metal-dispatch-hooks` telemetry: `dft`, `inner-merkle`, `outer-merkle`, `logup`, `air`, `gnark-msm`) with a hardened Hashberg `v1.0.0` inner Metal engine (GPU Reed–Solomon DFT, single-submission inner KoalaBear Merkle, batched LogUp/GKR + GPU first-layer/transitions/folds, CPU multilinear/basefold scheduling speedups, `p3-uni-stark` preprocessed-column fix) and a build-time embedded register-allocated Metal DAG AIR evaluator (`rust/metal-koalabear-air-dag`) covering all 268 SP1 6.4.0 chip variants with zero runtime shader compilation and zero error/compile CPU fallback (operations below fixed small-size latency cutoffs run deterministically on CPU; env vars cannot raise cutoffs or disable GPU). See [`backends/sp1-6.4.0-slop-6.4.0/PROVENANCE.md`](backends/sp1-6.4.0-slop-6.4.0/PROVENANCE.md).

Note that [two open Plonky3 advisories](SECURITY.md#sp1-622-and-slop-650) affect the upstream `0.4.3-succinct` Plonky3 dependency set in both overlays. See the [overlay guide](docs/sp1-v6-metal-overlay.md).

## Quick start

On an Apple Silicon Mac with [Xcode Metal tools, Rust, Go 1.26.12, Python 3.12+, `protoc`, and `cargo prove` v6.2.2](#installation-on-apple-silicon-macos) installed, install `sp1-metal`, build the native Gnark helper, and verify the official v6.1.0 Groth16 circuits from the repository root (set `GNARK_METAL_SOURCE` to a local Gnark Metal checkout for offline builds):

```sh
export SP1_METAL_PYTHON="${SP1_METAL_PYTHON:-$(command -v python3)}"
export PATH="$HOME/.sp1/bin:$HOME/.cargo/bin:$PATH"

"$SP1_METAL_PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), sys.version' && \
cargo install --locked --path crates/sp1-metal --bin sp1-metal && \
sp1-metal gnark-cli build-helper --repo-root "$PWD" --force && \
sp1-metal gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0 && \
sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts
```

Then run the end-to-end SHA-256 preimage Groth16 fixture (exercises all four Rust Metal stages plus Metal BN254 MSM in `gnark-cli-macos`, and cross-verifies the proof with the unmodified upstream verifier):

```sh
helper_manifest=$(sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts |
  "${SP1_METAL_PYTHON:-python3}" -c 'import json, sys; print(json.load(sys.stdin)["manifest"])') &&
SP1_METAL_GNARK_CLI_MANIFEST="$helper_manifest" \
cargo test --locked --release -p sp1-metal --test sha_preimage_fixture \
  sha_preimage_fixture_proves_real_groth16_with_all_five_metal_hooks -- --ignored --nocapture
```

To use the Metal overlay in your own SP1 Cargo workspace, generate the patched crates with `--emit-pins`, add the exact `=` dependency pins under `[dependencies]` (required because upstream `sp1-sdk` / `sp1-prover` declare caret requirements that otherwise resolve newer registry versions and bypass `[patch.crates-io]`), append the printed `[patch.crates-io]` block to your workspace `Cargo.toml`, and verify resolution with `sp1-metal overlay verify`:

```sh
sp1-metal overlay prepare --repo-root "$PWD" --spec sp1-6.4.0-slop-6.4.0 --out "$PWD/target/sp1-metal-overlay" --emit-pins
sp1-metal overlay verify --repo-root "$PWD" --spec sp1-6.4.0-slop-6.4.0 --overlay "$PWD/target/sp1-metal-overlay" --manifest-path /path/to/Cargo.toml
```

Then build normally with `cargo build --release`. The `sp1-6.4.0-slop-6.4.0` overlay runs all six Metal stages unconditionally (no `SP1_METAL_*` toggles needed); the default `sp1-6.2.2-slop-6.5.0` overlay uses `SP1_METAL_INNER_MERKLE=1`, `SP1_METAL_OUTER_MERKLE=1`, `SP1_METAL_LOGUP_GKR=1`, `SP1_METAL_AIR_ZEROCHECK=1`.

## Benchmarks

### Combined `sp1-6.4.0-slop-6.4.0` vs `sp1-6.2.2-slop-6.5.0` (Apple M2 Ultra, 64 GiB)

Measured on 19–20 December 2026 on an **Apple M2 Ultra** (64 GiB unified memory) with the SHA-256 preimage guest (`78,968,396` guest instructions for the 1 MiB input, v6.1.0 Groth16 circuit with `15,972,262` constraints, `RAYON_NUM_THREADS=8`, `SHARD_SIZE=1048576`). Every proof was independently verified by the unmodified upstream verifier (`sp1-verifier` + `gnark`), which accepted the proof and rejected both tampered public values and a wrong verification key.

| Workload | Backend | `prove` total | `start → shrink` | `shrink → wrap` (`prove wrap`) | `prove groth16` | Peak RSS | Verified Metal hooks |
|---|---|---:|---:|---:|---:|---:|---|
| 43 B `groth16` | `6.2.2` (Dec 12) | 97.1 s | ~49.9 s | ~20.3 s (`20.3 s`) | 26.9 s | — | `air=638, logup=16383, inner=1961, outer=344, gnark=60` |
| 43 B `groth16` | **`6.4.0` (zero `SP1_METAL_*` env)** | **74.5 s** | **21.2 s** | **22.8 s** (`17.8 s`) | 30.1 s | 12.3 GiB | `air=742, logup=3439, inner=180, outer=23, gnark=60` |
| 1 MiB `compressed` | `6.2.2` (prior) | 734 s | — | — | — | — | 4 Global AIR failures on repeat |
| 1 MiB `compressed` | **`6.4.0`** | **426.0 s** (`7m 06s`) | — | — | — | **14.89 GiB** | `air=6819, logup=24634, inner=1224` (0 errors) |
| 1 MiB `groth16` | `6.2.2` baseline (`69cbf06`) | 658.0 s (`10m 58s`) | 603.5 s | 27.4 s (`22.4 s`) | 26.8 s | 28.83 GiB | `air=401, logup=5999, inner=13815, outer=344, gnark=60` |
| 1 MiB `groth16` | **`6.4.0` Run 1** | **438.0 s** (`7m 18s`) | **381.4 s** | **24.4 s** (`19.4 s`) | 31.7 s | **16.17 GiB** | `air=7046, logup=25573, inner=1252, outer=23, gnark=60` |
| 1 MiB `groth16` | **`6.4.0` Run 2** | **456.0 s** (`7m 36s`) | **408.3 s** | **19.7 s** (`14.7 s`) | 27.7 s | **20.33 GiB** | `air=7046, logup=25573, inner=1252, outer=23, gnark=60` |

Note: The three 1 MiB `6.4.0` runs completed with zero Metal errors while a separate local background MLX/Qwen3 workload was active on the same machine (`loadavg` 8.7–13.3); idle-GPU times may be lower.

### Latest verified `6.2.2` Groth16 fixture run

On 12 December 2026, the SHA-256 preimage fixture ran on an **Apple M2 Ultra** with 64 GiB of unified memory at `sp1-metal` `7238388` and `gnark-metal` `0d9f080`, using the 43-byte preimage, guest ELF `fe2e4d81686e…`, SP1 6.2.2, SLOP 6.5.0, and the v6.1.0 Groth16 circuit (`15,972,262` constraints). [Fixture source](crates/sp1-metal/tests/sha_preimage_fixture.rs)

| Stage | Time |
| --- | ---: |
| SP1 `prove` span (total) | **97.1 s** |
| `prove wrap` (within total) | 20.3 s |
| `prove groth16` (within total) | 26.9 s |
| Gnark proof generation (within `prove groth16`) | 16.9 s |

The total is the SP1 `prove` span (excluding compilation, initial prover setup, and independent verification). `prove groth16` includes loading the R1CS (`5.24 s`) and proving key (`4.09 s`), plus Gnark constraint solving (`2.90 s`) and BN254 Metal proving (`13.98 s`).

Observed via `metal-dispatch-hooks` and `GNARK_METAL_DEBUG=1`, the run executed 1,961 inner Merkle, 344 outer Merkle, 16,383 LogUp, 638 AIR, and 60 Gnark Metal MSM batches. These counts vary with the workload and configuration. The unmodified upstream verifier accepted the proof and rejected altered public values and a wrong verification key. See [Developer checks](#developer-checks) to run the fixture.

### Earlier CPU, Metal and CUDA comparison

An earlier SHA-256 preimage comparison used guest ELF `a00beffc…` and the input sizes below. CPU and Metal ran on the M2 Ultra. The NVIDIA L4 measurement used a GCP `g2-standard-8` with upstream `sp1-gpu-server` 6.5.0. CPU speedups apply only within this table because the current fixture uses a different ELF and witness.

| Workload (SHA-256 preimage) | Mode | Upstream CPU (M2 Ultra) | SP1 Metal (M2 Ultra) | Upstream CUDA (NVIDIA L4) | Metal vs CPU |
|---|---|---:|---:|---:|---:|
| 0 bytes | `compressed` | 49.4 s | 41.5 s | n/a | 1.19× |
| 64 bytes | `compressed` | 49.6 s | 41.1 s | 29.2 s (10.4 GiB VRAM) | 1.21× |
| 4,096 bytes | `compressed` | 51.8 s | 42.4 s | n/a | 1.22× |
| 0 bytes | `groth16` | 332 s | 85.9 s | n/a | 3.86× |
| 64 bytes | `groth16` | 322 s | 90.6 s (`wrap` 21.4 s, `groth16` 20.4 s) | n/a | 3.55× |
| 4,096 bytes | `groth16` | 326 s | 87.5 s | n/a | 3.73× |

For the 64-byte Groth16 proof, the wrap stage took 181.9 s on CPU and 21.4 s on Metal. The Groth16 stage took 33.4 s on CPU and 20.4 s on Metal.

## Using the prover

The public command is `sp1-metal`. It resolves the native Gnark/SP1 helper, checks its version and checksum, installs official circuit artifacts, and prepares the pinned SP1/SLOP Metal Cargo overlay.

## Installation on Apple Silicon macOS

### 1. Install the source-build tools

Install the full Xcode app from the Mac App Store or Apple Developer Downloads. The standalone Command Line Tools omit the Metal shader compiler. Select Xcode and review and accept its license on your Mac.

```sh
sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -license
```

On Xcode 26 or newer, install the Metal Toolchain component if it is missing. [Apple’s component installation guide](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components)

```sh
xcodebuild -downloadComponent metalToolchain
```

Verify the active developer directory and both tools.

```sh
xcode-select -p
xcrun -sdk macosx --find metal
xcrun -sdk macosx --find metallib
```

Install Rust and Cargo with [rustup](https://rustup.rs). Install Go 1.26 or newer, Protocol Buffers (`protoc`, needed by SP1 host build scripts), and Python 3.12 or newer. Helper builds pin Go 1.26.12. Older Python releases lack `tomllib` or `tarfile` `filter="data"`. With Homebrew, ensure a Python 3.12+ interpreter is selected via `SP1_METAL_PYTHON` (or first on `PATH`).

```sh
brew install go protobuf python@3.12
export SP1_METAL_PYTHON="${SP1_METAL_PYTHON:-$(command -v python3)}"
"$SP1_METAL_PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), sys.version'
"$SP1_METAL_PYTHON" --version
cargo --version
go version
protoc --version
```

For guest compilation and the end-to-end fixture, install the matching SP1 toolchain.

```sh
curl -fsSL https://sp1.succinct.xyz | bash
"$HOME/.sp1/bin/sp1up" --version v6.2.2
export PATH="$HOME/.sp1/bin:$PATH"
cargo prove --version
```

### 2. Install the CLI and build the native helper

Source builds need read access to both repositories. Git fetches the exact Gnark Metal commit recorded in the lock file. An offline build can use `GNARK_METAL_SOURCE` pointing to an explicit Git checkout that contains that commit.

```sh
git clone https://github.com/no-big-claims/sp1-metal.git
cd sp1-metal
cargo install --locked --path crates/sp1-metal --bin sp1-metal
sp1-metal gnark-cli build-helper --repo-root "$PWD" --force
```

When installing directly with `cargo install --git` (which ignores repository-level `.cargo/config.toml`), pass explicit path remapping so personal home directories are not embedded in the binary:

```sh
RUSTFLAGS="--remap-path-prefix=${HOME}=/build --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup" \
  cargo install --locked --git https://github.com/no-big-claims/sp1-metal.git --bin sp1-metal sp1-metal
```

### 3. Install the official circuit files for Groth16 wrapping

```sh
sp1-metal gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0
```

The installer checks the archive and each circuit file against the v6.1.0 SHA-256 pins. A local archive supplied with `--from-tar` must contain the same pinned files. The circuit, proving key and verification key go in `~/.sp1/circuits/groth16/v6.1.0`. STARK-only use can skip this step.

### 4. Verify the installation

```sh
sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts
```

A ready installation reports `checksum_verified: true` and `circuit_artifacts.ready: true` (schema `sp1-metal.gnark-cli-resolution.v2`). By default `gnark-cli resolve` verifies only the helper binary and omits `circuit_artifacts`; pass `--require-circuit-artifacts` to SHA-256 verify the installed Groth16 circuit files and include `circuit_artifacts` in the JSON output. A prebuilt Mac package supplies the CLI, native helper, and manifest. At runtime it needs Apple Silicon macOS and the circuit files for Groth16 wrapping. Go and Xcode are source-build dependencies.

### Developer checks

Install Ruff 0.17.6, ShellCheck, Gitleaks 8.30.1, Go and rustfmt. Enable the hook once per clone from the repository root.

```sh
git config --local core.hooksPath .githooks
.githooks/pre-commit
```

The hook checks staged content for secrets, whitespace, lint and formatting errors without editing files. Run `ruff check --fix` and `ruff format` on the affected Python files, then review and stage your changes. CI runs `.githooks/pre-commit --ci` with a full history scan.

```sh
cargo test --locked --workspace
"$SP1_METAL_PYTHON" -m unittest discover -s tests -p "test_*.py" -v
helper_manifest=$(sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts |
  "${SP1_METAL_PYTHON:-python3}" -c 'import json, sys; print(json.load(sys.stdin)["manifest"])') &&
SP1_METAL_GNARK_CLI_MANIFEST="$helper_manifest" \
cargo test --locked --release -p sp1-metal --test sha_preimage_fixture \
  sha_preimage_fixture_proves_real_groth16_with_all_five_metal_hooks -- --ignored --nocapture
```

The normal Mac package layout is:

```text
bin/sp1-metal
libexec/sp1-metal/gnark-cli-macos
libexec/sp1-metal/gnark-cli.manifest.json
share/sp1-metal/                       # optional staged overlay sources for checkout-free `overlay prepare`
~/.sp1/circuits/groth16/v6.1.0/groth16_circuit.bin
~/.sp1/circuits/groth16/v6.1.0/groth16_pk.bin
~/.sp1/circuits/groth16/v6.1.0/groth16_vk.bin
```

`gnark-cli.manifest.json` contains the helper path, version/provenance, and
SHA256. `sp1-metal gnark-cli resolve` finds that manifest automatically from
the installed CLI location. `SP1_METAL_GNARK_CLI_MANIFEST`, or
`SP1_METAL_GNARK_CLI` plus `SP1_METAL_GNARK_CLI_SHA256`, is only for an
explicit override or development install.

Package installers can ship the helper and manifest directly in that layout,
or build them from this repository with `sp1-metal gnark-cli build-helper`.
The lower-level `install-helper --helper <gnark-cli-macos>` command is for
package assembly after downloading a pinned release artifact. The patched
`sp1-recursion-gnark-ffi` crate invokes the checksum-verified native helper
directly (either via explicit `SP1_NATIVE_GNARK_HELPER` + `SP1_NATIVE_GNARK_SHA256`
pins or by calling `sp1-metal gnark-cli resolve`) without Docker or a `bin/docker`
shim. A normal Mac user should only need the installed `sp1-metal` binary on
`PATH`. Callers can use it to resolve the helper, verify its checksum, and check
the official SP1 Groth16 circuit files.

The package tests use the SHA-preimage conformance fixture under `tests/conformance`
so package installation and real Groth16 proving can be checked using a known
input and digest. Callers can observe completed Metal dispatches and native
Gnark helper launches in-process through the `metal-dispatch-hooks` crate. The
helper bounds each Metal MSM dispatch to 1,048,576 points (~190 MiB peak GPU
working set across split command buffers) and fails closed on
any Metal error; all scalar multiplications stay on Metal and only the batch
results are summed on the CPU. Set `SP1_METAL_DEBUG=1` or `GNARK_METAL_DEBUG=1`
to log per-stage timings to stderr.
After building the helper, run the real large-boundary correctness test in its
generated `gnark-crypto-local` directory:

```bash
GNARK_METAL_LARGE_MSM_TEST=1 go test ./ecc/bn254 -run TestMetalMultiExp -count=1
```

Consumers integrate through the versioned Rust CLI or crate.

The native `gnark-cli-macos prove` helper reserves UDP port 39761 on IPv4
loopback while proving. This kernel lock works across local accounts and is
released on process exit. A busy port makes the helper exit immediately.

## License

Original SP1 Metal contributions are licensed under either the [Apache License, Version 2.0](LICENSE-APACHE)
or the [MIT license](LICENSE-MIT), at your option. See [NOTICE](NOTICE) for third-party attributions.
