// SPDX-License-Identifier: MIT OR Apache-2.0
//! Register-allocated Metal DAG evaluator for KoalaBear AIR zerocheck rounds.
//!
//! All six pipelines (`zc_dag_{base,ext}_{16,64,256}`) are compiled at build
//! time into one embedded `.metallib` (~75 KiB) with zero runtime Metal source
//! compilation and zero silent CPU fallback. Every SP1 6.4.0 chip across Core,
//! Compress, Shrink, and Wrap fits in `<= 202` live registers and executes
//! chunked row-pair reductions on Metal with mandatory `NSError` checks and
//! `metal-dispatch-hooks` `"air"` telemetry.

use std::sync::{Mutex, OnceLock};

use metal::{Buffer, ComputePipelineState, Device, MTLResourceOptions, MTLSize};
use metal_core::stats::{self, Output, Phase};
use metal_core::{nocopy, queue};

const THREADS: u64 = 256;
const KB_P: u32 = 0x7f00_0001;
/// Target upper bound on DAG ops * row-pairs per Metal command buffer so heavy
/// chips (e.g. Global, KeccakPermute, EC precompiles) stay well below macOS GPU
/// watchdog limits.
const MAX_WORK_PER_CHUNK: usize = 512_000_000;
const MIN_CHUNK_PAIRS: usize = 1024;
const MAX_CHUNK_PAIRS: usize = 65_536;

#[cfg(target_os = "macos")]
const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/koalabear_air_dag.metallib"));

/// Packed 64-bit DAG bytecode instruction matching `struct DagOp` in Metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagOp {
    /// `op:8 | dst:8 | src0:8 | src1:8`
    pub a: u32,
    /// Immediate payload (column index, pv index, Montgomery constant, or constraint index).
    pub b: u32,
}

impl DagOp {
    /// Packs an opcode, register indices, and immediate into a `DagOp`.
    #[must_use]
    pub const fn pack(op: u8, dst: u8, src0: u8, src1: u8, imm: u32) -> Self {
        Self {
            a: (op as u32) | ((dst as u32) << 8) | ((src0 as u32) << 16) | ((src1 as u32) << 24),
            b: imm,
        }
    }
}

/// Base-field DAG opcodes (used when `ext_columns == false`, i.e., first round).
pub mod base_op {
    pub const LOAD_MAIN: u8 = 0;
    pub const LOAD_PREP: u8 = 1;
    pub const LOAD_PV: u8 = 2;
    pub const CONST: u8 = 3;
    pub const ADD: u8 = 4;
    pub const SUB: u8 = 5;
    pub const NEG: u8 = 6;
    pub const MUL: u8 = 7;
    pub const ACC: u8 = 8;
}

/// Extension-field DAG opcodes (used when `ext_columns == true`, i.e., rounds 2+).
pub mod ext_op {
    pub const LOAD_MAIN: u8 = 0;
    pub const LOAD_PREP: u8 = 1;
    pub const LOAD_PV: u8 = 2;
    pub const CONST: u8 = 3;
    pub const ADD_EE: u8 = 4;
    pub const ADD_EB: u8 = 5;
    pub const SUB_EE: u8 = 6;
    pub const SUB_EB: u8 = 7;
    pub const SUB_BE: u8 = 8;
    pub const NEG_E: u8 = 9;
    pub const MUL_EE: u8 = 10;
    pub const MUL_EB: u8 = 11;
    pub const ADD_BB: u8 = 12;
    pub const SUB_BB: u8 = 13;
    pub const NEG_B: u8 = 14;
    pub const MUL_BB: u8 = 15;
    pub const ACC_E: u8 = 16;
    pub const ACC_B: u8 = 17;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DagParams {
    pairs: u32,
    rows: u32,
    main_w: u32,
    prep_w: u32,
    prep_rows: u32,
    n_ops: u32,
    pair_offset: u32,
    is_first_round: u32,
}

/// Resident Metal bytecode program for one SP1 chip variant.
pub struct DagProgram {
    buffer: Buffer,
    n_ops: usize,
    regs: usize,
    ext_cols: bool,
}

// SAFETY: `metal::Buffer` is thread-safe for concurrent read-only binding across
// Metal command encoders once initialized.
unsafe impl Send for DagProgram {}
unsafe impl Sync for DagProgram {}

impl DagProgram {
    /// Number of bytecode instructions in this DAG program.
    #[must_use]
    pub fn n_ops(&self) -> usize {
        self.n_ops
    }

    /// Peak live register count required by this DAG program.
    #[must_use]
    pub fn regs(&self) -> usize {
        self.regs
    }
}

/// Shared process-wide Apple Metal device and prebuilt DAG AIR pipelines.
pub struct AirDagContext {
    device: Device,
    base_16: ComputePipelineState,
    base_64: ComputePipelineState,
    base_256: ComputePipelineState,
    ext_16: ComputePipelineState,
    ext_64: ComputePipelineState,
    ext_256: ComputePipelineState,
    partials_pool: Mutex<Vec<Buffer>>,
}

impl AirDagContext {
    fn new() -> Self {
        let device = Device::system_default()
            .expect("mandatory Metal device unavailable for KoalaBear AIR zerocheck");
        let _compiling = metal_core::compile::lock();
        let library = device
            .new_library_with_data(METALLIB)
            .expect("failed to load embedded KoalaBear AIR DAG metallib");
        let pso = |name: &str| {
            let f = library
                .get_function(name, None)
                .unwrap_or_else(|e| panic!("missing Metal kernel {name}: {e}"));
            device
                .new_compute_pipeline_state_with_function(&f)
                .unwrap_or_else(|e| panic!("failed to create pipeline for {name}: {e}"))
        };
        Self {
            base_16: pso("zc_dag_base_16"),
            base_64: pso("zc_dag_base_64"),
            base_256: pso("zc_dag_base_256"),
            ext_16: pso("zc_dag_ext_16"),
            ext_64: pso("zc_dag_ext_64"),
            ext_256: pso("zc_dag_ext_256"),
            device,
            partials_pool: Mutex::new(Vec::new()),
        }
    }

    /// Uploads a chip's DAG bytecode into a resident Metal buffer.
    #[must_use]
    pub fn upload_program(&self, ops: &[DagOp], regs: usize, ext_cols: bool) -> DagProgram {
        assert!(
            regs <= 256,
            "AIR DAG requires {regs} live registers, exceeding 256-register limit"
        );
        let dummy = [DagOp::pack(0, 0, 0, 0, 0)];
        let slice = if ops.is_empty() { &dummy[..] } else { ops };
        let buffer = self.device.new_buffer_with_data(
            slice.as_ptr().cast(),
            std::mem::size_of_val(slice) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        DagProgram {
            buffer,
            n_ops: ops.len(),
            regs,
            ext_cols,
        }
    }

    fn pipeline_for(&self, program: &DagProgram) -> &ComputePipelineState {
        match (program.ext_cols, program.regs) {
            (false, 0..=16) => &self.base_16,
            (false, 17..=64) => &self.base_64,
            (false, _) => &self.base_256,
            (true, 0..=16) => &self.ext_16,
            (true, 17..=64) => &self.ext_64,
            (true, _) => &self.ext_256,
        }
    }

    fn take_partials(&self, groups: usize) -> Buffer {
        let want = (groups * 3 * 16) as u64;
        let mut pool = self.partials_pool.lock().expect("partials pool poisoned");
        if let Some(i) = pool.iter().position(|b| b.length() >= want) {
            return pool.swap_remove(i);
        }
        drop(pool);
        self.device
            .new_buffer(want.max(4096), MTLResourceOptions::StorageModeShared)
    }

    fn return_partials(&self, buffer: Buffer) {
        let mut pool = self.partials_pool.lock().expect("partials pool poisoned");
        if pool.len() < 32 {
            pool.push(buffer);
        }
    }

    /// Evaluates one AIR zerocheck sumcheck round over `pairs` row pairs on Metal,
    /// returning `[[u32; 4]; 3]` (`y0, y2, y4` in raw KoalaBear Montgomery limbs).
    ///
    /// `main_bytes` and `prep_bytes` contain raw KoalaBear base (`u32`, when
    /// `!program.ext_cols`) or degree-4 extension (`[u32; 4]`, when
    /// `program.ext_cols`) Montgomery words in row-major order.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_round(
        &self,
        chip_key: &str,
        program: &DagProgram,
        is_first_round: bool,
        main_bytes: &[u8],
        prep_bytes: &[u8],
        pv_monty: &[u32],
        eq_bytes: &[u8],
        ap_bytes: &[u8],
        gp_bytes: &[u8],
        pairs: usize,
        rows: usize,
        main_w: usize,
        prep_w: usize,
        prep_rows: usize,
    ) -> [[u32; 4]; 3] {
        assert!(pairs > 0 && rows > 0 && main_w > 0);
        let _phase = stats::enter(Phase::Zerocheck);
        let pso = self.pipeline_for(program);
        let empty = [0u8; 16];

        // SAFETY: All borrowed buffers remain alive until every chunk command
        // buffer below completes before `reduce_round` returns.
        let upload = |bytes: &[u8]| unsafe {
            if bytes.is_empty() {
                nocopy::read_only(&self.device, &empty)
            } else {
                nocopy::read_only(&self.device, bytes)
            }
        };
        let b_main = upload(main_bytes);
        let b_prep = upload(prep_bytes);
        let pv_bytes = unsafe {
            std::slice::from_raw_parts(
                pv_monty.as_ptr().cast::<u8>(),
                std::mem::size_of_val(pv_monty),
            )
        };
        let b_pv = upload(pv_bytes);
        let b_eq = upload(eq_bytes);
        let b_ap = upload(ap_bytes);
        let b_gp = upload(gp_bytes);

        let work_per_pair = program.n_ops.max(64);
        let chunk_pairs = (MAX_WORK_PER_CHUNK / work_per_pair)
            .clamp(MIN_CHUNK_PAIRS, MAX_CHUNK_PAIRS)
            .min(pairs);
        let max_groups = chunk_pairs.div_ceil(THREADS as usize);
        let partials = self.take_partials(max_groups);

        let mut acc = [[0u32; 4]; 3];
        let mut offset = 0usize;
        while offset < pairs {
            let count = (pairs - offset).min(chunk_pairs);
            let groups = (count as u64).div_ceil(THREADS);
            let params = DagParams {
                pairs: count as u32,
                rows: rows as u32,
                main_w: main_w as u32,
                prep_w: prep_w as u32,
                prep_rows: prep_rows as u32,
                n_ops: program.n_ops as u32,
                pair_offset: offset as u32,
                is_first_round: u32::from(is_first_round),
            };
            metal::objc::rc::autoreleasepool(|| {
                let q = nocopy::thread_queue(&self.device);
                let cb = q.new_command_buffer();
                let enc = cb.new_compute_command_encoder();
                enc.set_compute_pipeline_state(pso);
                for (i, b) in [
                    &b_main,
                    &b_prep,
                    &b_pv,
                    &b_eq,
                    &b_ap,
                    &b_gp,
                    &program.buffer,
                    &partials,
                ]
                .into_iter()
                .enumerate()
                {
                    enc.set_buffer(i as u64, Some(b), 0);
                }
                enc.set_bytes(
                    8,
                    std::mem::size_of::<DagParams>() as u64,
                    (&params as *const DagParams).cast(),
                );
                enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(THREADS, 1, 1));
                enc.end_encoding();

                let ctx_str = format!(
                    "op=air_dag chip={chip_key} pairs={count}/{pairs} offset={offset} ops={} regs={}",
                    program.n_ops, program.regs
                );
                queue::submit_stage_or_panic(cb, "air", self.device.name(), 1, &ctx_str);
            });

            stats::record_output(Output::Staged, groups as usize * 3 * 16, 0);
            let raw = unsafe {
                std::slice::from_raw_parts(
                    partials.contents().cast::<[u32; 4]>(),
                    groups as usize * 3,
                )
            };
            for g in 0..groups as usize {
                for p_idx in 0..3 {
                    acc[p_idx] = add_ext4(acc[p_idx], raw[3 * g + p_idx]);
                }
            }
            offset += count;
        }
        self.return_partials(partials);
        acc
    }
}

#[inline]
fn add_ext4(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let mut out = [0u32; 4];
    for i in 0..4 {
        let s = a[i].wrapping_add(b[i]);
        out[i] = if s >= KB_P { s - KB_P } else { s };
    }
    out
}

/// Returns the process-wide embedded KoalaBear AIR DAG Metal context.
#[must_use]
pub fn context() -> &'static AirDagContext {
    static CTX: OnceLock<AirDagContext> = OnceLock::new();
    CTX.get_or_init(AirDagContext::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use slop_algebra::extension::BinomialExtensionField;
    use slop_algebra::{AbstractExtensionField, AbstractField, PrimeField32};
    use slop_koala_bear::KoalaBear;
    use std::sync::{Arc, Mutex};

    type F = KoalaBear;
    type EF = BinomialExtensionField<KoalaBear, 4>;

    fn to_monty(x: F) -> u32 {
        (((x.as_canonical_u32() as u64) << 32) % KB_P as u64) as u32
    }

    fn as_bytes<T>(xs: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) }
    }

    fn ef_from_limbs(limbs: [u32; 4]) -> EF {
        unsafe { std::mem::transmute(limbs) }
    }

    #[test]
    fn loads_all_six_dag_pipelines_and_matches_cpu_base_and_ext_with_prep_and_pv() {
        let ctx = context();
        let mut rng = StdRng::seed_from_u64(0xda9_2026);

        // Constraint 0: (main[0] * prep[0] - pv[1]) + const(7)
        // Constraint 1: (main[1] - main[0]) * main[2]
        let rows = 15usize; // intentionally odd to test zero-padding on last pair
        let prep_rows = 11usize; // intentionally shorter so trailing pairs have has0p == false
        let pairs = rows.div_ceil(2);
        let main_w = 3usize;
        let prep_w = 2usize;

        let main_f: Vec<F> = (0..rows * main_w).map(|_| rng.gen()).collect();
        let prep_f: Vec<F> = (0..prep_rows * prep_w).map(|_| rng.gen()).collect();
        let pv_f: Vec<F> = (0..4).map(|_| rng.gen()).collect();
        let pv_m: Vec<u32> = pv_f.iter().map(|&x| to_monty(x)).collect();
        let eq: Vec<EF> = (0..pairs).map(|_| rng.gen()).collect();
        let ap: Vec<EF> = (0..2).map(|_| rng.gen()).collect();
        let gp: Vec<EF> = (0..main_w + prep_w).map(|_| rng.gen()).collect();
        let c7 = F::from_canonical_u32(7);

        // Base-field DAG program
        let base_ops = vec![
            DagOp::pack(base_op::LOAD_MAIN, 0, 0, 0, 0),
            DagOp::pack(base_op::LOAD_PREP, 1, 0, 0, 0),
            DagOp::pack(base_op::MUL, 1, 0, 1, 0),
            DagOp::pack(base_op::LOAD_PV, 2, 0, 0, 1),
            DagOp::pack(base_op::SUB, 1, 1, 2, 0),
            DagOp::pack(base_op::CONST, 2, 0, 0, to_monty(c7)),
            DagOp::pack(base_op::ADD, 1, 1, 2, 0),
            DagOp::pack(base_op::ACC, 0, 1, 0, 0),
            DagOp::pack(base_op::LOAD_MAIN, 1, 0, 0, 1),
            DagOp::pack(base_op::SUB, 1, 1, 0, 0),
            DagOp::pack(base_op::LOAD_MAIN, 2, 0, 0, 2),
            DagOp::pack(base_op::MUL, 1, 1, 2, 0),
            DagOp::pack(base_op::ACC, 0, 1, 0, 1),
        ];
        let base_prog = ctx.upload_program(&base_ops, 3, false);

        for is_first in [true, false] {
            let gpu_raw = ctx.reduce_round(
                "unit_base",
                &base_prog,
                is_first,
                as_bytes(&main_f),
                as_bytes(&prep_f),
                &pv_m,
                as_bytes(&eq),
                as_bytes(&ap),
                as_bytes(&gp),
                pairs,
                rows,
                main_w,
                prep_w,
                prep_rows,
            );
            let gpu = gpu_raw.map(ef_from_limbs);

            let mut cpu = [EF::zero(); 3];
            let pts = [
                F::zero(),
                F::from_canonical_u32(2),
                F::from_canonical_u32(4),
            ];
            for q in 0..pairs {
                for (pi, &pt) in pts.iter().enumerate() {
                    let interp = |tbl: &[F], r_cnt: usize, w: usize, c: usize| -> F {
                        let a = if 2 * q < r_cnt {
                            tbl[2 * q * w + c]
                        } else {
                            F::zero()
                        };
                        let b = if 2 * q + 1 < r_cnt {
                            tbl[(2 * q + 1) * w + c]
                        } else {
                            F::zero()
                        };
                        a + pt * (b - a)
                    };
                    let m: Vec<F> = (0..main_w)
                        .map(|c| interp(&main_f, rows, main_w, c))
                        .collect();
                    let pr: Vec<F> = (0..prep_w)
                        .map(|c| interp(&prep_f, prep_rows, prep_w, c))
                        .collect();
                    let mut sum = EF::zero();
                    if !(is_first && pi == 0) {
                        let c0 = m[0] * pr[0] - pv_f[1] + c7;
                        let c1 = (m[1] - m[0]) * m[2];
                        sum += ap[0] * c0 + ap[1] * c1;
                    }
                    for c in 0..main_w {
                        sum += gp[c] * m[c];
                    }
                    for c in 0..prep_w {
                        sum += gp[main_w + c] * pr[c];
                    }
                    cpu[pi] += sum * eq[q];
                }
            }
            assert_eq!(gpu, cpu, "base parity mismatch is_first={is_first}");
        }

        // Extension-field DAG program + dispatch hook verification
        let main_ef: Vec<EF> = (0..rows * main_w).map(|_| rng.gen()).collect();
        let prep_ef: Vec<EF> = (0..prep_rows * prep_w).map(|_| rng.gen()).collect();
        let ext_ops = vec![
            DagOp::pack(ext_op::LOAD_MAIN, 0, 0, 0, 0),
            DagOp::pack(ext_op::LOAD_PREP, 1, 0, 0, 0),
            DagOp::pack(ext_op::MUL_EE, 1, 0, 1, 0),
            DagOp::pack(ext_op::LOAD_PV, 2, 0, 0, 1),
            DagOp::pack(ext_op::SUB_EB, 1, 1, 2, 0),
            DagOp::pack(ext_op::CONST, 2, 0, 0, to_monty(c7)),
            DagOp::pack(ext_op::ADD_EB, 1, 1, 2, 0),
            DagOp::pack(ext_op::ACC_E, 0, 1, 0, 0),
            DagOp::pack(ext_op::LOAD_MAIN, 1, 0, 0, 1),
            DagOp::pack(ext_op::SUB_EE, 1, 1, 0, 0),
            DagOp::pack(ext_op::LOAD_MAIN, 2, 0, 0, 2),
            DagOp::pack(ext_op::MUL_EE, 1, 1, 2, 0),
            DagOp::pack(ext_op::ACC_E, 0, 1, 0, 1),
        ];
        let ext_prog = ctx.upload_program(&ext_ops, 3, true);

        let stages = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&stages);
        metal_dispatch_hooks::set_dispatch_observer(Some(Arc::new(move |dispatch| {
            sink.lock().unwrap().push(dispatch.stage.to_string());
            Ok(())
        })));
        let gpu_raw = ctx.reduce_round(
            "unit_ext",
            &ext_prog,
            false,
            as_bytes(&main_ef),
            as_bytes(&prep_ef),
            &pv_m,
            as_bytes(&eq),
            as_bytes(&ap),
            as_bytes(&gp),
            pairs,
            rows,
            main_w,
            prep_w,
            prep_rows,
        );
        metal_dispatch_hooks::set_dispatch_observer(None);
        assert!(stages.lock().unwrap().iter().any(|s| s == "air"));

        let gpu = gpu_raw.map(ef_from_limbs);
        let mut cpu = [EF::zero(); 3];
        let pts = [
            EF::zero(),
            EF::from_canonical_u32(2),
            EF::from_canonical_u32(4),
        ];
        for q in 0..pairs {
            for (pi, &pt) in pts.iter().enumerate() {
                let interp = |tbl: &[EF], r_cnt: usize, w: usize, c: usize| -> EF {
                    let a = if 2 * q < r_cnt {
                        tbl[2 * q * w + c]
                    } else {
                        EF::zero()
                    };
                    let b = if 2 * q + 1 < r_cnt {
                        tbl[(2 * q + 1) * w + c]
                    } else {
                        EF::zero()
                    };
                    a + pt * (b - a)
                };
                let m: Vec<EF> = (0..main_w)
                    .map(|c| interp(&main_ef, rows, main_w, c))
                    .collect();
                let pr: Vec<EF> = (0..prep_w)
                    .map(|c| interp(&prep_ef, prep_rows, prep_w, c))
                    .collect();
                let c0 = m[0] * pr[0] - EF::from_base(pv_f[1]) + EF::from_base(c7);
                let c1 = (m[1] - m[0]) * m[2];
                let mut sum = ap[0] * c0 + ap[1] * c1;
                for c in 0..main_w {
                    sum += gp[c] * m[c];
                }
                for c in 0..prep_w {
                    sum += gp[main_w + c] * pr[c];
                }
                cpu[pi] += sum * eq[q];
            }
        }
        assert_eq!(gpu, cpu, "ext parity mismatch");
    }

    #[test]
    fn empty_constraint_program_evaluates_gkr_linear_combination_on_gpu() {
        let ctx = context();
        let mut rng = StdRng::seed_from_u64(0xe000_2026);
        let rows = 8usize;
        let pairs = 4usize;
        let main_w = 4usize;
        let main_f: Vec<F> = (0..rows * main_w).map(|_| rng.gen()).collect();
        let eq: Vec<EF> = (0..pairs).map(|_| rng.gen()).collect();
        let gp: Vec<EF> = (0..main_w).map(|_| rng.gen()).collect();
        let prog = ctx.upload_program(&[], 0, false);

        let gpu = ctx
            .reduce_round(
                "unit_empty",
                &prog,
                true,
                as_bytes(&main_f),
                &[],
                &[],
                as_bytes(&eq),
                &[],
                as_bytes(&gp),
                pairs,
                rows,
                main_w,
                0,
                0,
            )
            .map(ef_from_limbs);

        let mut cpu = [EF::zero(); 3];
        let pts = [
            F::zero(),
            F::from_canonical_u32(2),
            F::from_canonical_u32(4),
        ];
        for q in 0..pairs {
            for (pi, &pt) in pts.iter().enumerate() {
                let mut sum = EF::zero();
                for c in 0..main_w {
                    let a = main_f[2 * q * main_w + c];
                    let b = main_f[(2 * q + 1) * main_w + c];
                    sum += gp[c] * (a + pt * (b - a));
                }
                cpu[pi] += sum * eq[q];
            }
        }
        assert_eq!(gpu, cpu);
    }
}
