# Provenance for `sp1-6.4.0-slop-6.4.0`

This backend combines:

1. **Upstream Succinct SP1 / SLOP 6.4.0** (crates.io archives pinned by SHA-256 in `overlay.json`, MIT OR Apache-2.0).
2. **No Big Claims outer Groth16 & integrity stack** (MIT OR Apache-2.0):
   - `sp1-prover-6.4.0-wrap-pk-cache.patch` — caches `WrapProver` proving keys across runs.
   - `sp1-recursion-gnark-ffi-6.4.0-native-helper.patch` — dispatches BN254 Groth16 proving to the checksum-pinned native `gnark-cli-macos` Metal helper.
   - `slop-merkle-tree-6.4.0-metal.patch` — routes outer BN254 Poseidon2 Merkle trees unconditionally to `rust/metal-bn254-poseidon2` single-submission whole-tree `build_tree_raw`.
   - `metal-dispatch-hooks` authenticated telemetry, mandatory `MTLCommandBufferStatus::Completed` + Objective-C `NSError` diagnostics, and build-time embedded `.metallib` compilation.
3. **Hashberg inner Metal engine components** (`hashberg-io/sp1-metal` `v1.0.0`, commit `ff254ad2eaa0e5af113c4432fee69a86a5034ba5`, MIT OR Apache-2.0), hardened by No Big Claims:
   - `rust/metal-core` — imported from `crates/sp1-metal-core`; hardened to check `MTLCommandBufferStatus::Completed` + `NSError`, reject empty command buffer submissions (`dispatches == 0`), wire `metal-dispatch-hooks`, provide `nocopy::write_into_raw` (avoiding `&mut [u8]` over uninitialized memory), and disable unsafe deferred/pointer-reuse toggles (`SP1_METAL_DEFER`, `SP1_METAL_REUSE`).
   - `kernels/metal/shaders/koalabear_field.h`, `koalabear_merkle.metal`, `koalabear_dft.metal` — imported from `crates/sp1-metal-probes/src/shaders.metal` and `crates/vendor/slop-dft/src/shaders.metal`; compiled at build time into embedded `.metallib` archives.
   - `rust/metal-koalabear-commit` + `sp1-hypercube-6.4.0-metal.patch` (`src/prover/metal_tcs.rs`) — imported from `crates/sp1-metal-probes/src/commit.rs` and `crates/vendor/sp1-hypercube/src/prover/metal_tcs.rs`; hardened for embedded `.metallib`, tensor-length validation before upload, post-completion `Vec::set_len`, mandatory GPU execution (no CPU disable switch), and `inner-merkle` telemetry.
   - `rust/metal-koalabear-dft` + `slop-dft-6.4.0-metal.patch` — imported from `crates/vendor/slop-dft/src/metal.rs`; hardened for embedded `.metallib`, mandatory GPU execution above the `MIN_CELLS = 16,384` small-matrix cutoff (no CPU disable switch or silent error fallback), fixed input-byte telemetry double-count, and dedicated `dft` telemetry.
   - `kernels/metal/shaders/koalabear_logup_gkr.metal`, `rust/metal-koalabear-gkr`, and `sp1-hypercube-6.4.0-metal.patch` (`src/logup_gkr/*`, `src/prover/zerocheck/fix_last_variable.rs`) — imported from `crates/vendor/sp1-hypercube/src/logup_gkr/*` and `fix_last_variable.rs`; hardened with build-time embedded `.metallib`, post-completion `Vec::set_len`, lazy non-empty command buffer submission (no empty `logup` hooks when all tables are below cutoff), upper-clamped small-size cutoffs (`<= 16,384` entries per chip, `<= 64` entries per batched layer; removed `=0` CPU disable switches), `NSError` completion enforcement, and `logup` telemetry.
   - `slop-multilinear-6.4.0-metal.patch` (`src/restrict.rs`) and `slop-basefold-prover-6.4.0-metal.patch` (`src/fri.rs`) — pure CPU scheduling/parallelism improvements ported from Hashberg `v1.0.0`.
   - `p3-uni-stark-0.4.3-succinct-preprocessed.patch` (`src/symbolic_builder.rs`) — 1-line fix (`Entry::Main` → `Entry::Preprocessed`) ported from Hashberg `v1.0.0` enabling symbolic AIR evaluation of chips with preprocessed columns.
   - `sp1-hypercube-6.4.0-metal.patch` (`src/prover/zerocheck/sum_as_poly.rs` `eq_cache`) — eq-polynomial caching ported from Hashberg `v1.0.0`.
4. **No Big Claims Metal DAG AIR evaluator** (MIT OR Apache-2.0):
   - `kernels/metal/shaders/koalabear_air_dag.metal`, `rust/metal-koalabear-air-dag`, and `sp1-hypercube-6.4.0-metal.patch` (`src/prover/zerocheck/metal.rs`, `src/prover/zerocheck/sum_as_poly.rs`) — build-time embedded register-allocated Metal DAG evaluator (`zc_dag_{base,ext}_{16,64,256}`) replacing Hashberg's per-chip runtime MSL JIT + compile-failure CPU fallback. Covers all 268 SP1 6.4.0 chip variants (`RiscvAir`, `CompressAir`, `ShrinkAir`, `WrapAir`) including `Global` and preprocessed chips, with automatic row-pair chunking, zero runtime shader compilation, zero error/compile CPU fallback (trailing rounds `< 64` pairs run deterministically on CPU; `SP1_METAL_AIR_MIN_PAIRS` is clamped to `1..=64`), `NSError` enforcement, and `air` dispatch telemetry.

## Verification summary (Apple M2 Ultra, 64 GiB)

- **Bit-for-bit GPU/CPU parity (`=check` mode):** Verified 43-byte Groth16 end-to-end with `SP1_METAL_ENCODE=check SP1_METAL_MERKLE=check`, `SP1_METAL_GKR_ROUND=check SP1_METAL_FIRST_LAYER=check SP1_METAL_BATCH=check`, and `SP1_METAL_ZEROCHECK=check` (1,814 Metal DAG AIR rounds checked against `ConstraintSumcheckFolder`) with zero mismatches.
- **Zero-toggle PBT bounded-env check:** Verified 43-byte Groth16 with zero `SP1_METAL_*` environment variables (`prove` 74.5 s; `air=742`, `inner-merkle=180`, `logup=3439`, `outer-merkle=23`, `gnark-msm=60`).
- **1 MiB SHA-256 (`78,968,396` guest instructions):**
  - Compressed: `426.0 s` (`7m 06s`), `14.89 GiB` peak RSS (`air=6819`, `inner-merkle=1224`, `logup=24634`), zero Metal errors.
  - Groth16 Run 1: `438.0 s` (`7m 18s`; `start→shrink 381.4 s`, `shrink→wrap 24.4 s`, `groth16 31.7 s`), `16.17 GiB` peak RSS (`air=7046`, `inner-merkle=1252`, `logup=25573`, `outer-merkle=23`, `gnark-msm=60`).
  - Groth16 Run 2: `456.0 s` (`7m 36s`; `start→shrink 408.3 s`, `shrink→wrap 19.7 s` / `prove wrap 14.7 s`, `groth16 27.7 s`), `20.33 GiB` peak RSS (same hook counts).
  - All proofs accepted by the unmodified upstream verifier with tampered public-value and wrong-VK rejection verified.
