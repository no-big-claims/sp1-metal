//! Metal reductions for the KoalaBear degree-four extension arithmetic in the
//! SP1 v6 logup/GKR sumcheck.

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ReductionOutput {
    eval_zero: Ext4,
    eval_half: Ext4,
    eq_sum: Ext4,
}

#[derive(Debug, Error)]
pub enum LogupMetalError {
    #[error("no Metal device is available")]
    NoDevice,
    #[error("failed to load the Metal library: {0}")]
    Library(String),
    #[error("failed to create a Metal pipeline: {0}")]
    Pipeline(String),
    #[error("invalid logup buffers: {0}")]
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

pub struct MetalLogupReducer {
    device: Device,
    queue: CommandQueue,
    base_pipeline: ComputePipelineState,
    extension_pipeline: ComputePipelineState,
}

impl MetalLogupReducer {
    pub fn new() -> Result<Self, LogupMetalError> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or(LogupMetalError::NoDevice)?;
            let queue = device.new_command_queue();
            let library_data =
                include_bytes!(concat!(env!("OUT_DIR"), "/koalabear_logup.metallib"));
            let library = device
                .new_library_with_data(library_data)
                .map_err(LogupMetalError::Library)?;
            let base_function = library
                .get_function("koalabear_logup_reduce_base", None)
                .map_err(LogupMetalError::Library)?;
            let extension_function = library
                .get_function("koalabear_logup_reduce_extension", None)
                .map_err(LogupMetalError::Library)?;
            let base_pipeline = device
                .new_compute_pipeline_state_with_function(&base_function)
                .map_err(|error| LogupMetalError::Pipeline(format!("{error:?}")))?;
            let extension_pipeline = device
                .new_compute_pipeline_state_with_function(&extension_function)
                .map_err(|error| LogupMetalError::Pipeline(format!("{error:?}")))?;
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
    pub fn reduce_base_numerators(
        &self,
        numerator_0: &[u32],
        numerator_1: &[u32],
        denominator_0: &[Ext4],
        denominator_1: &[Ext4],
        eq_interaction: &[Ext4],
        eq_row: &[Ext4],
        width: usize,
        lambda: Ext4,
    ) -> Result<[Ext4; 3], LogupMetalError> {
        self.validate(
            numerator_0.len(),
            numerator_1.len(),
            denominator_0.len(),
            denominator_1.len(),
            eq_interaction.len(),
            eq_row.len(),
            width,
        )?;
        autoreleasepool(|| {
            self.dispatch(
                &self.base_pipeline,
                bytes_buffer(&self.device, numerator_0),
                bytes_buffer(&self.device, numerator_1),
                denominator_0,
                denominator_1,
                eq_interaction,
                eq_row,
                width,
                numerator_0.len(),
                lambda,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_extension_numerators(
        &self,
        numerator_0: &[Ext4],
        numerator_1: &[Ext4],
        denominator_0: &[Ext4],
        denominator_1: &[Ext4],
        eq_interaction: &[Ext4],
        eq_row: &[Ext4],
        width: usize,
        lambda: Ext4,
    ) -> Result<[Ext4; 3], LogupMetalError> {
        self.validate(
            numerator_0.len(),
            numerator_1.len(),
            denominator_0.len(),
            denominator_1.len(),
            eq_interaction.len(),
            eq_row.len(),
            width,
        )?;
        autoreleasepool(|| {
            self.dispatch(
                &self.extension_pipeline,
                bytes_buffer(&self.device, numerator_0),
                bytes_buffer(&self.device, numerator_1),
                denominator_0,
                denominator_1,
                eq_interaction,
                eq_row,
                width,
                numerator_0.len(),
                lambda,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        numerator_0_len: usize,
        numerator_1_len: usize,
        denominator_0_len: usize,
        denominator_1_len: usize,
        eq_interaction_len: usize,
        eq_row_len: usize,
        width: usize,
    ) -> Result<(), LogupMetalError> {
        if width > u32::MAX as usize || numerator_0_len > u32::MAX as usize {
            return Err(LogupMetalError::InvalidBuffers(
                "dimensions exceed Metal 32-bit indexing".into(),
            ));
        }
        if width == 0 {
            return Err(LogupMetalError::InvalidBuffers("width is zero".into()));
        }
        if numerator_0_len == 0
            || numerator_0_len != numerator_1_len
            || numerator_0_len != denominator_0_len
            || numerator_0_len != denominator_1_len
            || !numerator_0_len.is_multiple_of(width)
        {
            return Err(LogupMetalError::InvalidBuffers(format!(
                "value lengths differ or are not a multiple of width ({numerator_0_len}, {numerator_1_len}, {denominator_0_len}, {denominator_1_len}; width={width})"
            )));
        }
        if eq_interaction_len != width {
            return Err(LogupMetalError::InvalidBuffers(format!(
                "eq-interaction length {eq_interaction_len} does not equal width {width}"
            )));
        }
        let row_count = numerator_0_len / width;
        let row_pairs = row_count.div_ceil(2);
        if eq_row_len < row_pairs * 2 {
            return Err(LogupMetalError::InvalidBuffers(format!(
                "eq-row length {eq_row_len} is smaller than {}",
                row_pairs * 2
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pipeline: &ComputePipelineState,
        numerator_0_buffer: Buffer,
        numerator_1_buffer: Buffer,
        denominator_0: &[Ext4],
        denominator_1: &[Ext4],
        eq_interaction: &[Ext4],
        eq_row: &[Ext4],
        width: usize,
        value_len: usize,
        lambda: Ext4,
    ) -> Result<[Ext4; 3], LogupMetalError> {
        let row_pairs = (value_len / width).div_ceil(2);
        let group_count = row_pairs.div_ceil(THREADGROUP_WIDTH);
        let output_buffer = self.device.new_buffer(
            (group_count * size_of::<ReductionOutput>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let denominator_0_buffer = bytes_buffer(&self.device, denominator_0);
        let denominator_1_buffer = bytes_buffer(&self.device, denominator_1);
        let eq_interaction_buffer = bytes_buffer(&self.device, eq_interaction);
        let eq_row_buffer = bytes_buffer(&self.device, eq_row);
        let params = [width as u32, value_len as u32, row_pairs as u32, 0u32];

        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(&numerator_0_buffer), 0);
        encoder.set_buffer(1, Some(&numerator_1_buffer), 0);
        encoder.set_buffer(2, Some(&denominator_0_buffer), 0);
        encoder.set_buffer(3, Some(&denominator_1_buffer), 0);
        encoder.set_buffer(4, Some(&eq_interaction_buffer), 0);
        encoder.set_buffer(5, Some(&eq_row_buffer), 0);
        encoder.set_buffer(6, Some(&output_buffer), 0);
        encoder.set_bytes(
            7,
            std::mem::size_of_val(&params) as u64,
            params.as_ptr().cast::<c_void>(),
        );
        encoder.set_bytes(
            8,
            size_of::<Ext4>() as u64,
            (&lambda as *const Ext4).cast::<c_void>(),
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
            return Err(LogupMetalError::Command {
                status: command_buffer.status(),
                detail: command_buffer_error_detail(command_buffer),
                context: format!(
                    "values={value_len} width={width} row_pairs={row_pairs} groups={group_count} elapsed_ms={:.3}",
                    started.elapsed().as_secs_f64() * 1000.0,
                ),
            });
        }
        metal_dispatch_hooks::notify_dispatch_completed("logup", self.device_name())
            .map_err(LogupMetalError::Observer)?;

        let outputs = unsafe {
            std::slice::from_raw_parts(
                output_buffer.contents().cast::<ReductionOutput>(),
                group_count,
            )
        };
        let mut total = ReductionOutput::default();
        for output in outputs {
            total.eval_zero = add_ext(total.eval_zero, output.eval_zero);
            total.eval_half = add_ext(total.eval_half, output.eval_half);
            total.eq_sum = add_ext(total.eq_sum, output.eq_sum);
        }
        Ok([total.eval_zero, total.eval_half, total.eq_sum])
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

    #[allow(clippy::too_many_arguments)]
    fn cpu_reduce<F: Copy + Into<EF>>(
        n0: &[F],
        n1: &[F],
        d0: &[EF],
        d1: &[EF],
        eq_interaction: &[EF],
        eq_row: &[EF],
        width: usize,
        lambda: EF,
    ) -> [EF; 3] {
        let rows = n0.len() / width;
        let mut result = [EF::zero(); 3];
        for pair in 0..rows.div_ceil(2) {
            let row_0 = pair * 2;
            let has_row_1 = row_0 + 1 < rows;
            let eq_0 = eq_row[pair * 2];
            let eq_1 = eq_row[pair * 2 + 1];
            let mut numerator_zero = EF::zero();
            let mut denominator_zero = EF::zero();
            let mut numerator_half = EF::zero();
            let mut denominator_half = EF::zero();
            let mut eq_sum = EF::zero();
            for (column, &e) in eq_interaction.iter().enumerate().take(width) {
                let index_0 = row_0 * width + column;
                let n0_0 = n0[index_0].into();
                let n1_0 = n1[index_0].into();
                let d0_0 = d0[index_0];
                let d1_0 = d1[index_0];
                numerator_zero += e * (d0_0 * n1_0 + d1_0 * n0_0);
                denominator_zero += e * d0_0 * d1_0;
                let (n0_half, n1_half, d0_half, d1_half) = if has_row_1 {
                    let index_1 = index_0 + width;
                    (
                        n0_0 + n0[index_1].into(),
                        n1_0 + n1[index_1].into(),
                        d0_0 + d0[index_1],
                        d1_0 + d1[index_1],
                    )
                } else {
                    (n0_0, n1_0, d0_0 + EF::one(), d1_0 + EF::one())
                };
                numerator_half += e * (d0_half * n1_half + d1_half * n0_half);
                denominator_half += e * d0_half * d1_half;
                eq_sum += e * (eq_0 + eq_1);
            }
            result[0] += (lambda * numerator_zero + denominator_zero) * eq_0;
            result[1] += (lambda * numerator_half + denominator_half) * (eq_0 + eq_1);
            result[2] += eq_sum;
        }
        result
    }

    fn random_ef(rng: &mut StdRng) -> EF {
        let limbs: [KoalaBear; 4] =
            std::array::from_fn(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..KOALABEAR_P)));
        EF::from_base_slice(&limbs)
    }

    #[test]
    fn rejects_zero_width_and_mismatched_numerators() {
        let gpu = MetalLogupReducer::new().unwrap();
        assert!(gpu
            .reduce_base_numerators(&[], &[], &[], &[], &[], &[], 0, Ext4::default())
            .is_err());
        assert!(gpu
            .reduce_base_numerators(&[1], &[], &[], &[], &[], &[], 1, Ext4::default())
            .is_err());
    }

    #[test]
    fn matches_cpu_for_base_and_extension_numerators() {
        let gpu = MetalLogupReducer::new().unwrap();
        let mut rng = StdRng::seed_from_u64(0x10_6f_67_75_70);
        for rows in [512usize, 513] {
            let width = 11;
            let base_n0 = (0..rows * width)
                .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..KOALABEAR_P)))
                .collect::<Vec<_>>();
            let base_n1 = (0..rows * width)
                .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..KOALABEAR_P)))
                .collect::<Vec<_>>();
            let ext_n0 = (0..rows * width)
                .map(|_| random_ef(&mut rng))
                .collect::<Vec<_>>();
            let ext_n1 = (0..rows * width)
                .map(|_| random_ef(&mut rng))
                .collect::<Vec<_>>();
            let d0 = (0..rows * width)
                .map(|_| random_ef(&mut rng))
                .collect::<Vec<_>>();
            let d1 = (0..rows * width)
                .map(|_| random_ef(&mut rng))
                .collect::<Vec<_>>();
            let eq_interaction = (0..width).map(|_| random_ef(&mut rng)).collect::<Vec<_>>();
            let eq_row = (0..rows.div_ceil(2) * 2)
                .map(|_| random_ef(&mut rng))
                .collect::<Vec<_>>();
            let lambda = random_ef(&mut rng);

            let expected_base = cpu_reduce(
                &base_n0,
                &base_n1,
                &d0,
                &d1,
                &eq_interaction,
                &eq_row,
                width,
                lambda,
            );
            let actual_base = gpu
                .reduce_base_numerators(
                    raw_base(&base_n0),
                    raw_base(&base_n1),
                    raw_exts(&d0),
                    raw_exts(&d1),
                    raw_exts(&eq_interaction),
                    raw_exts(&eq_row),
                    width,
                    raw_ext(lambda),
                )
                .unwrap()
                .map(ext);
            assert_eq!(actual_base, expected_base, "base rows={rows}");

            let expected_ext = cpu_reduce(
                &ext_n0,
                &ext_n1,
                &d0,
                &d1,
                &eq_interaction,
                &eq_row,
                width,
                lambda,
            );
            let actual_ext = gpu
                .reduce_extension_numerators(
                    raw_exts(&ext_n0),
                    raw_exts(&ext_n1),
                    raw_exts(&d0),
                    raw_exts(&d1),
                    raw_exts(&eq_interaction),
                    raw_exts(&eq_row),
                    width,
                    raw_ext(lambda),
                )
                .unwrap()
                .map(ext);
            assert_eq!(actual_ext, expected_ext, "extension rows={rows}");
        }
    }

    #[test]
    fn repeated_worker_thread_dispatches_stay_consistent() {
        std::thread::spawn(|| {
            let gpu = MetalLogupReducer::new().unwrap();
            let width = 4;
            let rows = 4;
            let base = vec![KoalaBear::from_canonical_u32(3); rows * width];
            let ef_val = EF::from_base(KoalaBear::from_canonical_u32(5));
            let exts = vec![ef_val; rows * width];
            let eq_inter = vec![ef_val; width];
            let eq_row = vec![ef_val; rows];
            let lambda = EF::from_base(KoalaBear::from_canonical_u32(11));
            let expected_base = cpu_reduce(
                &base, &base, &exts, &exts, &eq_inter, &eq_row, width, lambda,
            );
            let expected_ext = cpu_reduce(
                &exts, &exts, &exts, &exts, &eq_inter, &eq_row, width, lambda,
            );
            for _ in 0..32 {
                let actual_base = gpu
                    .reduce_base_numerators(
                        raw_base(&base),
                        raw_base(&base),
                        raw_exts(&exts),
                        raw_exts(&exts),
                        raw_exts(&eq_inter),
                        raw_exts(&eq_row),
                        width,
                        raw_ext(lambda),
                    )
                    .unwrap()
                    .map(ext);
                assert_eq!(actual_base, expected_base);
                let actual_ext = gpu
                    .reduce_extension_numerators(
                        raw_exts(&exts),
                        raw_exts(&exts),
                        raw_exts(&exts),
                        raw_exts(&exts),
                        raw_exts(&eq_inter),
                        raw_exts(&eq_row),
                        width,
                        raw_ext(lambda),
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
