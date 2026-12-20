# Provenance for `sp1-6.4.0-slop-6.4.0`

This backend combines:

1. **Upstream Succinct SP1 / SLOP 6.4.0** (crates.io archives pinned by SHA-256 in `overlay.json`, MIT OR Apache-2.0).
2. **No Big Claims outer Groth16 & integrity stack** (MIT OR Apache-2.0):
   - `sp1-prover-6.4.0-wrap-pk-cache.patch` — caches `WrapProver` proving keys across runs.
   - `sp1-recursion-gnark-ffi-6.4.0-native-helper.patch` — dispatches BN254 Groth16 proving to the checksum-pinned native `gnark-cli-macos` Metal helper.
   - `slop-merkle-tree-6.4.0-metal.patch` — routes outer BN254 Poseidon2 Merkle trees unconditionally to `rust/metal-bn254-poseidon2` single-submission whole-tree `build_tree_raw`.
   - `metal-dispatch-hooks` authenticated telemetry, mandatory `MTLCommandBufferStatus::Completed` + Objective-C `NSError` diagnostics, and build-time embedded `.metallib` compilation.
3. **Hashberg inner Metal engine components** (`hashberg-io/sp1-metal` `v1.0.0`, commit `ff254ad2eaa0e5af113c4432fee69a86a5034ba5`, MIT OR Apache-2.0), hardened by No Big Claims:
   - `rust/metal-core` — imported from `crates/sp1-metal-core`; hardened to check `MTLCommandBufferStatus::Completed` + `NSError`, wire `metal-dispatch-hooks`, and disable unsafe deferred/pointer-reuse toggles (`SP1_METAL_DEFER`, `SP1_METAL_REUSE`).
   - `kernels/metal/shaders/koalabear_field.h`, `koalabear_merkle.metal`, `koalabear_dft.metal` — imported from `crates/sp1-metal-probes/src/shaders.metal` and `crates/vendor/slop-dft/src/shaders.metal`; compiled at build time into embedded `.metallib` archives.
   - `rust/metal-koalabear-commit` + `sp1-hypercube-6.4.0-metal.patch` (`src/prover/metal_tcs.rs`) — imported from `crates/sp1-metal-probes/src/commit.rs` and `crates/vendor/sp1-hypercube/src/prover/metal_tcs.rs`; hardened for embedded `.metallib`, mandatory GPU execution (no CPU disable switch), and `inner-merkle` telemetry.
   - `rust/metal-koalabear-dft` + `slop-dft-6.4.0-metal.patch` — imported from `crates/vendor/slop-dft/src/metal.rs`; hardened for embedded `.metallib`, mandatory GPU execution (no CPU disable switch or silent fallback), fixed input-byte telemetry double-count, and `inner-merkle` telemetry.
   - `kernels/metal/shaders/koalabear_logup_gkr.metal`, `rust/metal-koalabear-gkr`, and `sp1-hypercube-6.4.0-metal.patch` (`src/logup_gkr/*`, `src/prover/zerocheck/fix_last_variable.rs`) — imported from `crates/vendor/sp1-hypercube/src/logup_gkr/*` and `fix_last_variable.rs`; hardened with build-time embedded `.metallib`, mandatory GPU execution (removed `=0` CPU disable switches), `NSError` completion enforcement, and `logup` telemetry.
   - `slop-multilinear-6.4.0-metal.patch` (`src/restrict.rs`) and `slop-basefold-prover-6.4.0-metal.patch` (`src/fri.rs`) — pure CPU scheduling/parallelism improvements ported from Hashberg `v1.0.0`.
   - `p3-uni-stark-0.4.3-succinct-preprocessed.patch` (`src/symbolic_builder.rs`) — 1-line fix (`Entry::Main` → `Entry::Preprocessed`) ported from Hashberg `v1.0.0` enabling symbolic AIR evaluation of chips with preprocessed columns.
   - `sp1-hypercube-6.4.0-metal.patch` (`src/prover/zerocheck/sum_as_poly.rs` `eq_cache`) — eq-polynomial caching ported from Hashberg `v1.0.0`.
4. **No Big Claims Metal DAG AIR evaluator** (MIT OR Apache-2.0):
   - `kernels/metal/shaders/koalabear_air_dag.metal`, `rust/metal-koalabear-air-dag`, and `sp1-hypercube-6.4.0-metal.patch` (`src/prover/zerocheck/metal.rs`, `src/prover/zerocheck/sum_as_poly.rs`) — build-time embedded register-allocated Metal DAG evaluator (`zc_dag_{base,ext}_{16,64,256}`) replacing Hashberg's per-chip runtime MSL JIT + CPU fallback. Covers all 268 SP1 6.4.0 chip variants (`RiscvAir`, `CompressAir`, `ShrinkAir`, `WrapAir`) including `Global` and preprocessed chips, with automatic row-pair chunking, zero runtime shader compilation, zero CPU fallback, `NSError` enforcement, and `air` dispatch telemetry.
