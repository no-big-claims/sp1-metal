# SP1 v6 Metal Cargo Overlay

This repository provides minimal Cargo overlays for Apple Silicon
(`aarch64-apple-darwin`) without modifying upstream verifier or guest circuit
semantics:

- **`sp1-6.2.2-slop-6.5.0` (default):** SP1 6.2.2 / SLOP 6.5.0 with 4 patches
  (outer BN254 Merkle, inner KoalaBear Merkle, LogUp/GKR, generic AIR zerocheck,
  wrap-PK cache, native Gnark Metal helper).
- **`sp1-6.4.0-slop-6.4.0`:** Combined SP1 6.4.0 / SLOP 6.4.0 overlay with 8
  patches pairing the No Big Claims outer Groth16 & integrity stack (upgraded to
  single-submission whole-tree outer BN254 Merkle, wrap-PK cache, native Gnark
  Metal helper, mandatory GPU execution with zero `SP1_METAL_*` env toggles,
  strict `MTLCommandBufferStatus` + `NSError` checks, empty-submission
  rejection, and six-stage `metal-dispatch-hooks` telemetry) with a hardened
  Hashberg `v1.0.0` inner Metal engine (`metal-core`, GPU Reed–Solomon DFT,
  single-submission inner KoalaBear Merkle, batched LogUp/GKR + GPU
  first-layer/transitions/folds, CPU multilinear/basefold speedups,
  `p3-uni-stark` preprocessed-column fix) and a build-time embedded
  register-allocated Metal DAG AIR evaluator (`rust/metal-koalabear-air-dag`)
  covering all 268 SP1 6.4.0 chip variants with zero runtime shader compilation
  and zero error/compile CPU fallback (fixed small-size latency cutoffs apply
  below the GPU thresholds listed below and cannot be raised via env vars). See
  [`backends/sp1-6.4.0-slop-6.4.0/PROVENANCE.md`](../backends/sp1-6.4.0-slop-6.4.0/PROVENANCE.md).

## Accelerated prover stages

### `sp1-6.2.2-slop-6.5.0`

1. **Inner KoalaBear Poseidon2 Merkle hashing** (`rust/metal-koalabear-poseidon2`, patched into `slop-merkle-tree` 6.5.0, enabled via `SP1_METAL_INNER_MERKLE=1`).
2. **Outer BN254 Poseidon2 Merkle hashing** (`rust/metal-bn254-poseidon2`, patched into `slop-merkle-tree` 6.5.0, enabled via `SP1_METAL_OUTER_MERKLE=1`).
3. **LogUp / GKR sumcheck reductions** (`rust/metal-koalabear-logup`, patched into `sp1-hypercube` 6.5.0, enabled via `SP1_METAL_LOGUP_GKR=1`).
4. **AIR zerocheck evaluation** (`rust/metal-koalabear-air`, patched into `sp1-hypercube` 6.5.0, enabled via `SP1_METAL_AIR_ZEROCHECK=1`).
5. **Native Groth16 BN254 MSM wrapping** (`verification/gnark-metal` + [Gnark Metal](https://github.com/no-big-claims/gnark-metal), invoked directly by patched `sp1-recursion-gnark-ffi` 6.5.0 without Docker).
6. **Wrap proving-key caching** (patched into `sp1-prover` 6.2.2).

### `sp1-6.4.0-slop-6.4.0` (always-on Metal, no `SP1_METAL_*` toggles required)

1. **GPU Reed–Solomon DFT** (`rust/metal-koalabear-dft`, patched into `slop-dft` 6.4.0; telemetry stage `dft`; small-size CPU cutoff `< 16,384` cells).
2. **Single-submission inner KoalaBear Merkle** (`rust/metal-koalabear-commit`, patched into `sp1-hypercube` 6.4.0; telemetry stage `inner-merkle`).
3. **Single-submission whole-tree outer BN254 Poseidon2 Merkle** (`rust/metal-bn254-poseidon2::build_tree_raw`, patched into `slop-merkle-tree` 6.4.0; telemetry stage `outer-merkle`).
4. **Batched LogUp / GKR + GPU first-layer, transitions, and folds** (`rust/metal-koalabear-gkr`, patched into `sp1-hypercube` 6.4.0; telemetry stage `logup`; small-size CPU cutoffs `< 16,384` entries per chip for folds/first-layer/transitions and `< 64` entries for whole batched rounds; upper-clamped so env vars cannot raise them).
5. **Embedded register-allocated Metal DAG AIR zerocheck** (`rust/metal-koalabear-air-dag`, patched into `sp1-hypercube` 6.4.0 + `p3-uni-stark` 0.4.3-succinct preprocessed-column fix; telemetry stage `air`; trailing small-round CPU cutoff `< 64` row pairs, upper-clamped).
6. **Multilinear / BaseFold CPU scheduling improvements** (patched into `slop-multilinear` 6.4.0 and `slop-basefold-prover` 6.4.0).
7. **Wrap proving-key caching & native Groth16 BN254 MSM wrapping** (patched into `sp1-prover` 6.4.0 and `sp1-recursion-gnark-ffi` 6.4.0; telemetry stage `gnark-msm`).

## Preparing the overlay

```sh
sp1-metal overlay prepare \
  --repo-root /path/to/sp1-metal \
  --spec sp1-6.4.0-slop-6.4.0 \
  --out /absolute/path/to/overlay \
  --emit-pins
```

Omit `--spec` (or pass `--spec sp1-6.2.2-slop-6.5.0`) for the default SP1 6.2.2
overlay. Or run `python3 packaging/overlay.py prepare --spec <id> --out /absolute/path/to/overlay --emit-pins`
directly.

`overlay.py` verifies the exact SHA-256 digests of the pinned upstream crates.io
archives (`backends/<spec>/overlay.json`), extracts them safely, applies every
patch with zero fuzz, binds the local Metal kernel crates, and prints the
`[patch.crates-io]` block (and with `--emit-pins` or `--json`'s `cargo_pins`,
the exact `=version` `[dependencies]` pins).

> **Important (Cargo SemVer resolution):** Upstream `sp1-sdk` and `sp1-prover`
> declare caret (`^6.4.0` / `^6.5.0`) dependencies on `sp1-hypercube` and
> `slop-*`. When newer compatible versions (e.g., `6.5.0`–`6.10.0`) exist on
> crates.io, `[patch.crates-io]` alone does **not** force Cargo to choose the
> local `6.4.0` overlay crates. Standalone workspaces must include the exact
> `=version` pins from `--emit-pins` (or `cargo_pins` in `--json`) under
> `[dependencies]` (or lock to a verified `Cargo.lock`), and check resolution
> with:
>
> ```sh
> sp1-metal overlay verify \
>   --repo-root /path/to/sp1-metal \
>   --spec sp1-6.4.0-slop-6.4.0 \
>   --overlay /absolute/path/to/overlay \
>   --manifest-path /path/to/Cargo.toml
> ```
>
> `overlay verify` inspects `cargo metadata` from the consumer's manifest
> directory (or an explicit `--cwd <build-dir>`) so hierarchical
> `.cargo/config.toml` overrides are evaluated identically to `cargo build`,
> and fails closed if any patched crate resolved outside the local overlay.

Pass `--emit-receipt` to also hash the generated overlay tree and write an
`overlay.json` build receipt (`sp1-metal.overlay.v3`) recording the upstream
crate digests, applied patch digests, and final file inventory (and including
`"provenance"` in `--json` output, schema `sp1-metal.prepared-overlay.v2`).

## Runtime observation hooks

Each Metal kernel crate invokes `metal_dispatch_hooks::notify_dispatch_completed`
after a nonempty command buffer completes on Metal, and the patched
`sp1-recursion-gnark-ffi` crate invokes `metal_dispatch_hooks::prepare_helper_command`
and `metal_dispatch_hooks::notify_helper_launched` around spawning the
checksum-verified native Gnark helper. By default no observers are installed;
consumers that require dispatch accounting or audit logging register callbacks
via `metal-dispatch-hooks` (and `bn254.SetMetalMSMObserver` in `gnark-metal`).
