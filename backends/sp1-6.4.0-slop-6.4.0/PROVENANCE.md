# SP1 6.4.0 / SLOP 6.4.0 Overlay Provenance

This backend specification builds a zero-fuzz Cargo patch overlay on top of
checksum-pinned crates.io releases for SP1 `6.4.0` and SLOP `6.4.0`.

## Upstream Sources

- **SP1 & SLOP `6.4.0`** — Succinct Labs (`MIT OR Apache-2.0`),
  `https://github.com/succinctlabs/sp1`
- **Plonky3 `0.4.3-succinct`** — The Plonky3 Authors (`MIT OR Apache-2.0`),
  `https://github.com/Plonky3/Plonky3`
- **Hashberg SP1 Metal `v1.0.0`** — Hashberg Ltd (`MIT OR Apache-2.0`),
  `https://github.com/hashberg-io/sp1-metal`, commit
  `ff254ad2eaa0e5af113c4432fee69a86a5034ba5` (inner SP1 Metal acceleration,
  integrated stage-by-stage with separate `import` and `harden` commits)

## Patch Ledger

| Patch | Pristine crates.io archive SHA-256 | Origin | No Big Claims changes |
| --- | --- | --- | --- |
| `sp1-prover-6.4.0-wrap-pk-cache.patch` | `a423e8b3d8a6346ef16103e0175e35fa1ca578daa136c4ebd7051a4c9f25b4e5` | No Big Claims | Retain `WrapProver` proving key across setup and call `prove_shard_with_pk`, preserving `6.4.0` permit duration accounting |
| `sp1-recursion-gnark-ffi-6.4.0-native-helper.patch` | `e470a218ab7e27fa039ce550e355855a0bad071b563403c2b87696150c2f218e` | No Big Claims | Direct checksum-verified native `gnark-cli-macos` helper execution with `metal-dispatch-hooks` launch observation |
| `slop-merkle-tree-6.4.0-metal.patch` | `9afe290c55814c02447b1808ef9f5a8cf9cd685d9cc32d0fa52da570a63fbe59` | No Big Claims | Metal BN254 outer Merkle hashing (and KoalaBear inner fallback prior to Stage 3a `MetalMerkleProver`) |
