//! A transient, data-driven Metal evaluator for degree-three KoalaBear AIR
//! polynomials. The caller owns the term program; this crate does not read or
//! write a circuit cache.

use metal::{
    objc::{msg_send, rc::autoreleasepool, runtime::Object, sel, sel_impl},
    Buffer, CommandBufferRef, CommandQueue, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};
use std::{
    ffi::{c_void, CStr},
    mem::size_of,
    os::raw::c_char,
    time::Instant,
};
use thiserror::Error;

const THREADGROUP_WIDTH: usize = 256;
const KOALABEAR_P: u32 = 0x7f00_0001;

/// Raw Montgomery limbs of `BinomialExtensionField<KoalaBear, 4>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Ext4 {
    pub limbs: [u32; 4],
}

/// One coefficient-times-monomial term in the transient AIR program.
///
/// Variables address columns in the main trace row. Unused indices must be
/// zero and `degree` must be at most three.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AirTerm {
    pub coefficient: Ext4,
    pub variables: [u32; 3],
    pub degree: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ReductionOutput {
    y_0: Ext4,
    y_2: Ext4,
    y_4: Ext4,
}

#[derive(Debug, Error)]
pub enum AirMetalError {
    #[error("no Metal device is available")]
    NoDevice,
    #[error("failed to load the Metal library: {0}")]
    Library(String),
    #[error("failed to create a Metal pipeline: {0}")]
    Pipeline(String),
    #[error("invalid AIR buffers: {0}")]
    InvalidBuffers(String),
    #[error("Metal command failed with status {status:?} ({detail}; {context})")]
    Command {
        status: MTLCommandBufferStatus,
        detail: String,
        context: String,
    },
    #[error("dispatch observer failed: {0}")]
    Observer(String),
}

pub struct MetalAirReducer {
    device: Device,
    queue: CommandQueue,
    base_pipeline: ComputePipelineState,
    extension_pipeline: ComputePipelineState,
}

impl MetalAirReducer {
    pub fn new() -> Result<Self, AirMetalError> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or(AirMetalError::NoDevice)?;
            let queue = device.new_command_queue();
            let library_data = include_bytes!(concat!(env!("OUT_DIR"), "/koalabear_air.metallib"));
            let library = device
                .new_library_with_data(library_data)
                .map_err(AirMetalError::Library)?;
            let base_function = library
                .get_function("koalabear_air_reduce_base", None)
                .map_err(AirMetalError::Library)?;
            let extension_function = library
                .get_function("koalabear_air_reduce_extension", None)
                .map_err(AirMetalError::Library)?;
            let base_pipeline = device
                .new_compute_pipeline_state_with_function(&base_function)
                .map_err(|error| AirMetalError::Pipeline(format!("{error:?}")))?;
            let extension_pipeline = device
                .new_compute_pipeline_state_with_function(&extension_function)
                .map_err(|error| AirMetalError::Pipeline(format!("{error:?}")))?;
            Ok(Self {
                device,
                queue,
                base_pipeline,
                extension_pipeline,
            })
        })
    }

    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_base(
        &self,
        main_values: &[u32],
        partial_lagrange: &[Ext4],
        gkr_powers: &[Ext4],
        width: usize,
        row_count: usize,
        terms: &[AirTerm],
        is_first_round: bool,
    ) -> Result<[Ext4; 3], AirMetalError> {
        self.validate(
            main_values.len(),
            partial_lagrange.len(),
            gkr_powers.len(),
            width,
            row_count,
            terms,
        )?;
        autoreleasepool(|| {
            self.dispatch(
                &self.base_pipeline,
                bytes_buffer(&self.device, main_values),
                partial_lagrange,
                gkr_powers,
                width,
                row_count,
                terms,
                is_first_round,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_extension(
        &self,
        main_values: &[Ext4],
        partial_lagrange: &[Ext4],
        gkr_powers: &[Ext4],
        width: usize,
        row_count: usize,
        terms: &[AirTerm],
        is_first_round: bool,
    ) -> Result<[Ext4; 3], AirMetalError> {
        self.validate(
            main_values.len(),
            partial_lagrange.len(),
            gkr_powers.len(),
            width,
            row_count,
            terms,
        )?;
        autoreleasepool(|| {
            self.dispatch(
                &self.extension_pipeline,
                bytes_buffer(&self.device, main_values),
                partial_lagrange,
                gkr_powers,
                width,
                row_count,
                terms,
                is_first_round,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        main_len: usize,
        eq_len: usize,
        gkr_len: usize,
        width: usize,
        row_count: usize,
        terms: &[AirTerm],
    ) -> Result<(), AirMetalError> {
        if width == 0 || row_count == 0 {
            return Err(AirMetalError::InvalidBuffers(
                "width and row count must be non-zero".into(),
            ));
        }
        let expected = row_count
            .checked_mul(width)
            .ok_or_else(|| AirMetalError::InvalidBuffers("dimension overflow".into()))?;
        if expected > u32::MAX as usize || terms.len() > u32::MAX as usize {
            return Err(AirMetalError::InvalidBuffers(
                "dimensions exceed Metal 32-bit indexing".into(),
            ));
        }
        if main_len < expected {
            return Err(AirMetalError::InvalidBuffers(format!(
                "main buffer has {main_len} values, expected at least {}",
                expected
            )));
        }
        if eq_len < row_count.div_ceil(2) {
            return Err(AirMetalError::InvalidBuffers(format!(
                "partial Lagrange buffer has {eq_len} values, expected at least {}",
                row_count.div_ceil(2)
            )));
        }
        if gkr_len != width {
            return Err(AirMetalError::InvalidBuffers(format!(
                "GKR power count {gkr_len} does not equal width {width}"
            )));
        }
        if terms.is_empty() {
            return Err(AirMetalError::InvalidBuffers("AIR program is empty".into()));
        }
        if let Some(term) = terms.iter().find(|term| {
            term.degree > 3
                || term.variables[..term.degree as usize]
                    .iter()
                    .any(|index| *index as usize >= width)
        }) {
            return Err(AirMetalError::InvalidBuffers(format!(
                "invalid AIR term {term:?} for width {width}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pipeline: &ComputePipelineState,
        main_buffer: Buffer,
        partial_lagrange: &[Ext4],
        gkr_powers: &[Ext4],
        width: usize,
        row_count: usize,
        terms: &[AirTerm],
        is_first_round: bool,
    ) -> Result<[Ext4; 3], AirMetalError> {
        let row_pairs = row_count.div_ceil(2);
        let group_count = row_pairs.div_ceil(THREADGROUP_WIDTH);
        let output_buffer = self.device.new_buffer(
            (group_count * size_of::<ReductionOutput>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let eq_buffer = bytes_buffer(&self.device, &partial_lagrange[..row_pairs]);
        let gkr_buffer = bytes_buffer(&self.device, gkr_powers);
        let terms_buffer = bytes_buffer(&self.device, terms);
        let params = [
            width as u32,
            row_count as u32,
            row_pairs as u32,
            terms.len() as u32,
        ];
        let flags = [u32::from(is_first_round), 0u32, 0, 0];

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&main_buffer), 0);
        encoder.set_buffer(1, Some(&eq_buffer), 0);
        encoder.set_buffer(2, Some(&gkr_buffer), 0);
        encoder.set_buffer(3, Some(&terms_buffer), 0);
        encoder.set_buffer(4, Some(&output_buffer), 0);
        encoder.set_bytes(
            5,
            std::mem::size_of_val(&params) as u64,
            params.as_ptr().cast::<c_void>(),
        );
        encoder.set_bytes(
            6,
            std::mem::size_of_val(&flags) as u64,
            flags.as_ptr().cast::<c_void>(),
        );
        encoder.dispatch_thread_groups(
            MTLSize::new(group_count as u64, 1, 1),
            MTLSize::new(THREADGROUP_WIDTH as u64, 1, 1),
        );
        encoder.end_encoding();
        let started = Instant::now();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        if command_buffer.status() != MTLCommandBufferStatus::Completed {
            return Err(AirMetalError::Command {
                status: command_buffer.status(),
                detail: command_buffer_error_detail(command_buffer),
                context: format!(
                    "rows={row_count} width={width} row_pairs={row_pairs} groups={group_count} terms={} first_round={is_first_round} elapsed_ms={:.3}",
                    terms.len(),
                    started.elapsed().as_secs_f64() * 1000.0,
                ),
            });
        }
        metal_dispatch_hooks::notify_dispatch_completed("air", self.device_name())
            .map_err(AirMetalError::Observer)?;

        let outputs = unsafe {
            std::slice::from_raw_parts(
                output_buffer.contents().cast::<ReductionOutput>(),
                group_count,
            )
        };
        let mut total = ReductionOutput::default();
        for output in outputs {
            total.y_0 = add_ext(total.y_0, output.y_0);
            total.y_2 = add_ext(total.y_2, output.y_2);
            total.y_4 = add_ext(total.y_4, output.y_4);
        }
        Ok([total.y_0, total.y_2, total.y_4])
    }
}

#[allow(unexpected_cfgs)]
fn command_buffer_error_detail(cb: &CommandBufferRef) -> String {
    unsafe {
        let err: *mut Object = msg_send![cb, error];
        if err.is_null() {
            return "no NSError".to_string();
        }
        let code: isize = msg_send![err, code];
        let domain: *mut Object = msg_send![err, domain];
        let domain_str = nsstring_to_string(domain);
        let desc: *mut Object = msg_send![err, localizedDescription];
        let desc_str = nsstring_to_string(desc);
        format!(
            "domain={domain_str} code={code} (0x{:08x}) desc={desc_str:?}",
            code as u32
        )
    }
}

#[allow(unexpected_cfgs)]
unsafe fn nsstring_to_string(obj: *mut Object) -> String {
    if obj.is_null() {
        return "<nil>".to_string();
    }
    let ptr: *const c_char = msg_send![obj, UTF8String];
    if ptr.is_null() {
        "<nil>".to_string()
    } else {
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

fn bytes_buffer<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn add_ext(lhs: Ext4, rhs: Ext4) -> Ext4 {
    let mut out = Ext4::default();
    for (index, limb) in out.limbs.iter_mut().enumerate() {
        let sum = lhs.limbs[index] as u64 + rhs.limbs[index] as u64;
        *limb = (sum % KOALABEAR_P as u64) as u32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_algebra::{extension::BinomialExtensionField, AbstractExtensionField, AbstractField};
    use slop_koala_bear::KoalaBear;

    type EF = BinomialExtensionField<KoalaBear, 4>;

    fn raw_ext(value: EF) -> Ext4 {
        assert_eq!(size_of::<EF>(), size_of::<Ext4>());
        unsafe { std::mem::transmute(value) }
    }

    fn ext(raw: Ext4) -> EF {
        unsafe { std::mem::transmute(raw) }
    }

    fn raw_base(values: &[KoalaBear]) -> &[u32] {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    fn raw_exts(values: &[EF]) -> &[Ext4] {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    fn cpu_reduce<K: Copy + Into<EF>>(
        main: &[K],
        eq: &[EF],
        gkr: &[EF],
        width: usize,
        rows: usize,
        terms: &[(EF, Vec<usize>)],
        first: bool,
    ) -> [EF; 3] {
        let mut out = [EF::zero(); 3];
        for (pair, &eq_pair) in eq.iter().enumerate().take(rows.div_ceil(2)) {
            let row_0 = pair * 2;
            let has_row_1 = row_0 + 1 < rows;
            let mut values = vec![[EF::zero(); 3]; width];
            for (column, value_slot) in values.iter_mut().enumerate().take(width) {
                let a: EF = main[row_0 * width + column].into();
                let b: EF = if has_row_1 {
                    main[(row_0 + 1) * width + column].into()
                } else {
                    EF::zero()
                };
                let slope = b - a;
                *value_slot = [a, a + slope.double(), a + slope.double().double()];
            }
            for point in 0..3 {
                let mut value = values
                    .iter()
                    .zip(gkr)
                    .map(|(values, power)| values[point] * *power)
                    .sum::<EF>();
                if !(first && point == 0) {
                    value += terms
                        .iter()
                        .map(|(coefficient, variables)| {
                            variables
                                .iter()
                                .fold(*coefficient, |term, index| term * values[*index][point])
                        })
                        .sum::<EF>();
                }
                out[point] += value * eq_pair;
            }
        }
        out
    }

    #[test]
    fn rejects_empty_air_program_and_malformed_buffers() {
        let gpu = MetalAirReducer::new().unwrap();
        assert!(gpu
            .reduce_base(&[], &[], &[], usize::MAX, 2, &[], true)
            .is_err());
        assert!(gpu.reduce_base(&[], &[], &[], 0, 0, &[], true).is_err());
        assert!(gpu
            .reduce_extension(&[], &[], &[], 1, 2, &[], true)
            .is_err());
    }

    #[test]
    fn transient_air_program_matches_cpu_for_base_and_extension_rows() {
        let reducer = MetalAirReducer::new().expect("Metal must be available for this test");
        let mut rng = StdRng::seed_from_u64(0xa17c_0de5);
        let width = 11usize;
        let rows = 513usize;
        let main_base = (0..rows * width)
            .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
            .collect::<Vec<_>>();
        let main_ext = (0..rows * width)
            .map(|_| {
                EF::from_base_fn(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
            })
            .collect::<Vec<_>>();
        let eq = (0..rows.div_ceil(2))
            .map(|_| {
                EF::from_base_fn(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
            })
            .collect::<Vec<_>>();
        let gkr = (0..width)
            .map(|_| {
                EF::from_base_fn(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
            })
            .collect::<Vec<_>>();
        let cpu_terms = vec![
            (EF::one(), vec![]),
            (EF::from_canonical_u32(7), vec![0]),
            (EF::from_canonical_u32(9), vec![2, 5]),
            (EF::from_canonical_u32(13), vec![1, 7, 10]),
        ];
        let terms = cpu_terms
            .iter()
            .map(|(coefficient, variables)| {
                let mut indices = [0; 3];
                for (destination, source) in indices.iter_mut().zip(variables) {
                    *destination = *source as u32;
                }
                AirTerm {
                    coefficient: raw_ext(*coefficient),
                    variables: indices,
                    degree: variables.len() as u32,
                }
            })
            .collect::<Vec<_>>();

        for first in [false, true] {
            let expected_base = cpu_reduce(&main_base, &eq, &gkr, width, rows, &cpu_terms, first);
            let actual_base = reducer
                .reduce_base(
                    raw_base(&main_base),
                    raw_exts(&eq),
                    raw_exts(&gkr),
                    width,
                    rows,
                    &terms,
                    first,
                )
                .unwrap()
                .map(ext);
            assert_eq!(actual_base, expected_base);

            let expected_ext = cpu_reduce(&main_ext, &eq, &gkr, width, rows, &cpu_terms, first);
            let actual_ext = reducer
                .reduce_extension(
                    raw_exts(&main_ext),
                    raw_exts(&eq),
                    raw_exts(&gkr),
                    width,
                    rows,
                    &terms,
                    first,
                )
                .unwrap()
                .map(ext);
            assert_eq!(actual_ext, expected_ext);
        }
    }

    #[test]
    fn repeated_worker_thread_dispatches_stay_consistent() {
        std::thread::spawn(|| {
            let reducer = MetalAirReducer::new().unwrap();
            let width = 4;
            let rows = 4;
            let base = vec![KoalaBear::from_canonical_u32(3); rows * width];
            let ef_val = EF::from_base(KoalaBear::from_canonical_u32(5));
            let exts = vec![ef_val; rows * width];
            let eq = vec![ef_val; rows / 2];
            let gkr = vec![ef_val; width];
            let cpu_terms = vec![(EF::from_canonical_u32(7), vec![0, 2])];
            let terms = vec![AirTerm {
                coefficient: raw_ext(EF::from_canonical_u32(7)),
                variables: [0, 2, 0],
                degree: 2,
            }];
            let expected_base = cpu_reduce(&base, &eq, &gkr, width, rows, &cpu_terms, false);
            let expected_ext = cpu_reduce(&exts, &eq, &gkr, width, rows, &cpu_terms, false);
            for _ in 0..32 {
                let actual_base = reducer
                    .reduce_base(
                        raw_base(&base),
                        raw_exts(&eq),
                        raw_exts(&gkr),
                        width,
                        rows,
                        &terms,
                        false,
                    )
                    .unwrap()
                    .map(ext);
                assert_eq!(actual_base, expected_base);
                let actual_ext = reducer
                    .reduce_extension(
                        raw_exts(&exts),
                        raw_exts(&eq),
                        raw_exts(&gkr),
                        width,
                        rows,
                        &terms,
                        false,
                    )
                    .unwrap()
                    .map(ext);
                assert_eq!(actual_ext, expected_ext);
            }
        })
        .join()
        .unwrap();
    }
}
