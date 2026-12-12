# SP1 v6 Metal Cargo Overlay

This repository provides a minimal Cargo overlay for SP1 6.2.2 / SLOP 6.5.0 on
Apple Silicon (`aarch64-apple-darwin`) without modifying upstream verifier or
guest circuit semantics.

## Accelerated prover stages

1. **Inner KoalaBear Poseidon2 Merkle hashing** (`rust/metal-koalabear-poseidon2`, patched into `slop-merkle-tree` 6.5.0, enabled via `SP1_METAL_INNER_MERKLE=1`).
2. **Outer BN254 Poseidon2 Merkle hashing** (`rust/metal-bn254-poseidon2`, patched into `slop-merkle-tree` 6.5.0, enabled via `SP1_METAL_OUTER_MERKLE=1`).
3. **LogUp / GKR sumcheck reductions** (`rust/metal-koalabear-logup`, patched into `sp1-hypercube` 6.5.0, enabled via `SP1_METAL_LOGUP_GKR=1`).
4. **AIR zerocheck evaluation** (`rust/metal-koalabear-air`, patched into `sp1-hypercube` 6.5.0, enabled via `SP1_METAL_AIR_ZEROCHECK=1`).
5. **Native Groth16 BN254 MSM wrapping** (`verification/gnark-metal` + [Gnark Metal](https://github.com/no-big-claims/gnark-metal), invoked directly by patched `sp1-recursion-gnark-ffi` 6.5.0 without Docker).
6. **Wrap proving-key caching** (patched into `sp1-prover` 6.2.2).

## Preparing the overlay

```sh
sp1-metal overlay prepare \
  --repo-root /path/to/sp1-metal \
  --out /absolute/path/to/overlay
```

Or run `python3 packaging/overlay.py prepare --out /absolute/path/to/overlay` directly.

`overlay.py` verifies the exact SHA-256 digests of the four pinned upstream
crates.io archives (`backends/sp1-6.2.2-slop-6.5.0/overlay.json`), extracts them
safely, applies the four patches with zero fuzz, binds the local Metal kernel
crates, and prints a `[patch.crates-io]` block. Append that block to your
workspace `Cargo.toml` and build with plain `cargo build --release` or
`cargo test`.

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
