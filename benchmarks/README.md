# BN254 Poseidon2 kernel benchmark

From the repository root on Apple Silicon with the Xcode Metal tools installed, run:

```sh
cargo run --locked --release -p metal-bn254-poseidon2 --example benchmark -- 65536 27
```

The example hashes 65,536 rows of 27 zero-valued KoalaBear elements and compresses the resulting leaves into a binary Merkle tree. It reports the Metal device, dimensions, and layer count. `leaves` is the elapsed row-hashing time in seconds. `tree` is the total time for row hashing and all compression layers, including host overhead.

For end-to-end proving and verification, see the [overlay guide](../docs/sp1-v6-metal-overlay.md) and the [Quick start](../README.md#quick-start).
