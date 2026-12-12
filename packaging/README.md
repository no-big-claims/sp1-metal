# SP1 Metal / packaging

Rust/package/container release boundary.

For the SP1/SLOP Metal Cargo overlay, use `overlay.py` (`sp1-metal overlay prepare`) and the
[overlay guide](../docs/sp1-v6-metal-overlay.md).

The native wrapper consumes [Gnark Metal](https://github.com/no-big-claims/gnark-metal) at the exact revision in [gnark-metal.lock.json](gnark-metal.lock.json). Set `GNARK_METAL_SOURCE` to an explicit Git checkout containing that commit for an offline source fetch. Generic BN254 module preparation and export instructions live with that dependency.

Release artifacts must keep these surfaces separate:

- `sp1-metal` Rust CLI: resolver and provenance contract for the native
  Gnark/SP1 helper used for Groth16 wrapping.
- Native helper artifact: downloaded or packaged with a manifest containing
  version, source, and SHA256. Consumers must verify the checksum before use.

Runtime prerequisites for a user installing a prebuilt Mac package are small:
Apple Silicon macOS, `sp1-metal` on `PATH`, the packaged helper/manifest, and
the official SP1 Groth16 circuit artifacts under `~/.sp1/circuits/groth16/v6.1.0`.
Those users should not need Go, Xcode, or local source checkout access.

Source-build prerequisites for package builders and local developers are
stricter:

- Rust/Cargo to install or run the `sp1-metal` CLI.
- Go on `PATH`; the build downloads the pinned `github.com/consensys/gnark-crypto`
  version recorded in `verification/gnark-metal/go.mod`.
- `python3`, `git`, and network access for Go modules and SP1 circuit artifacts.
- Apple's C/Metal toolchain on `PATH`: `clang` and `xcrun`.
- Full Xcode and its Metal toolchain. Follow the [Apple Silicon installation steps](../README.md#installation-on-apple-silicon-macos).

The common Mac install shape is:

```text
<package-root>/bin/sp1-metal
<package-root>/libexec/sp1-metal/gnark-cli-macos
<package-root>/libexec/sp1-metal/gnark-cli.manifest.json
~/.sp1/circuits/groth16/v6.1.0/groth16_circuit.bin
~/.sp1/circuits/groth16/v6.1.0/groth16_pk.bin
~/.sp1/circuits/groth16/v6.1.0/groth16_vk.bin
```

The CLI also checks `<package-root>/share/sp1-metal/gnark-cli.manifest.json`,
`~/Library/Application Support/sp1-metal/gnark-cli.manifest.json`,
`~/.local/share/sp1-metal/gnark-cli.manifest.json`, and Homebrew-style
`/opt/homebrew` or `/usr/local` `libexec/share` locations. A user with the Mac
package installed should not need to set `SP1_METAL_GNARK_CLI`.

For a package builder or local developer install, build the native helper from
this repository and lay it out with checksum/provenance manifests:

```sh
sp1-metal gnark-cli build-helper \
  --repo-root /path/to/sp1-metal \
  --force
sp1-metal gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0
sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts
```

Without `--out-dir`, `build-helper` uses the package root inferred from the
running binary, for example `<package-root>/bin/sp1-metal` builds into
`<package-root>/libexec/sp1-metal`. The build script records a
`gnark-cli.build-manifest.json` beside `gnark-cli.manifest.json` with the
source commit, tracked input hashes, pinned `gnark-crypto` version, and helper
SHA256. Homebrew/pkg installers may instead
ship those files directly. The patched `sp1-recursion-gnark-ffi` crate invokes
the checksum-verified native helper directly (from explicit
`SP1_NATIVE_GNARK_HELPER` + `SP1_NATIVE_GNARK_SHA256` pins or via
`sp1-metal gnark-cli resolve`) without Docker or a `bin/docker` shim.

The package-local real 5-hook Metal Groth16 end-to-end fixture test is marked `#[ignore]`
so normal `cargo test` runs never report a skipped proof as passed:

```sh
helper_manifest=$(sp1-metal gnark-cli resolve --json --require-checksum --require-circuit-artifacts |
  "${SP1_METAL_PYTHON:-python3}" -c 'import json, sys; print(json.load(sys.stdin)["manifest"])') &&
SP1_METAL_GNARK_CLI_MANIFEST="$helper_manifest" \
cargo test --locked --release -p sp1-metal --test sha_preimage_fixture \
  sha_preimage_fixture_proves_real_groth16_with_all_five_metal_hooks -- --ignored --nocapture
```

Use `install-helper --helper <gnark-cli-macos>` to install a helper from a pinned release artifact.
