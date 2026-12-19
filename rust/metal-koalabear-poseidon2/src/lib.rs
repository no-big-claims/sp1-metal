//! Metal implementation of the KoalaBear Poseidon2 hasher and compressor used
//! by SP1 v6 inner Merkle commitments.

use metal::{
    objc::{msg_send, rc::autoreleasepool, runtime::Object, sel, sel_impl},
    Buffer, CommandBufferRef, CommandQueue, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};
use slop_koala_bear::{
    KoalaBear, KoalaBear_BEGIN_EXT_CONSTS, KoalaBear_END_EXT_CONSTS, KoalaBear_PARTIAL_CONSTS,
};
use std::{
    ffi::{c_void, CStr},
    mem::size_of,
    os::raw::c_char,
    time::Instant,
};
use thiserror::Error;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Digest8 {
    pub limbs: [u32; 8],
}

#[derive(Debug, Error)]
pub enum Poseidon2Error {
    #[error("no Metal device is available")]
    NoDevice,
    #[error("dimensions exceed Metal 32-bit indexing")]
    IndexOverflow,
    #[error("failed to load the Metal library: {0}")]
    Library(String),
    #[error("failed to create a Metal pipeline: {0}")]
    Pipeline(String),
    #[error("row buffer length {actual} does not equal height*width ({expected})")]
    InvalidDimensions { actual: usize, expected: usize },
    #[error("digest count {0} must be a non-zero even number")]
    InvalidDigestCount(usize),
    #[error("Metal command failed with status {status:?} ({detail}; {context})")]
    Command {
        status: MTLCommandBufferStatus,
        detail: String,
        context: String,
    },
    #[error("dispatch observer failed: {0}")]
    Observer(String),
}

pub struct MetalKoalaBearPoseidon2 {
    device: Device,
    queue: CommandQueue,
    hash_pipeline: ComputePipelineState,
    compress_pipeline: ComputePipelineState,
    external_constants: Buffer,
    internal_constants: Buffer,
}

impl MetalKoalaBearPoseidon2 {
    pub fn new() -> Result<Self, Poseidon2Error> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or(Poseidon2Error::NoDevice)?;
            let queue = device.new_command_queue();
            let library_data =
                include_bytes!(concat!(env!("OUT_DIR"), "/poseidon2_koalabear.metallib"));
            let library = device
                .new_library_with_data(library_data)
                .map_err(Poseidon2Error::Library)?;
            let hash_function = library
                .get_function("poseidon2_koalabear_hash_rows", None)
                .map_err(Poseidon2Error::Library)?;
            let compress_function = library
                .get_function("poseidon2_koalabear_compress_pairs", None)
                .map_err(Poseidon2Error::Library)?;
            let hash_pipeline = device
                .new_compute_pipeline_state_with_function(&hash_function)
                .map_err(|error| Poseidon2Error::Pipeline(format!("{error:?}")))?;
            let compress_pipeline = device
                .new_compute_pipeline_state_with_function(&compress_function)
                .map_err(|error| Poseidon2Error::Pipeline(format!("{error:?}")))?;

            let external = KoalaBear_BEGIN_EXT_CONSTS
                .iter()
                .chain(KoalaBear_END_EXT_CONSTS.iter())
                .flatten()
                .copied()
                .map(raw_koalabear)
                .collect::<Vec<_>>();
            let internal = KoalaBear_PARTIAL_CONSTS
                .iter()
                .copied()
                .map(raw_koalabear)
                .collect::<Vec<_>>();
            let external_constants = buffer_from_slice(&device, &external);
            let internal_constants = buffer_from_slice(&device, &internal);
            Ok(Self {
                device,
                queue,
                hash_pipeline,
                compress_pipeline,
                external_constants,
                internal_constants,
            })
        })
    }

    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    pub fn hash_rows_raw(
        &self,
        values: &[u32],
        height: usize,
        width: usize,
    ) -> Result<Vec<Digest8>, Poseidon2Error> {
        let expected = height
            .checked_mul(width)
            .ok_or(Poseidon2Error::IndexOverflow)?;
        if height > u32::MAX as usize || width > u32::MAX as usize || expected > u32::MAX as usize {
            return Err(Poseidon2Error::IndexOverflow);
        }
        if values.len() != expected {
            return Err(Poseidon2Error::InvalidDimensions {
                actual: values.len(),
                expected,
            });
        }
        if height == 0 {
            return Ok(Vec::new());
        }
        if width == 0 {
            return Ok(vec![Digest8::default(); height]);
        }

        autoreleasepool(|| {
            let values_buffer = buffer_from_slice(&self.device, values);
            let output_buffer = self.device.new_buffer(
                (height * size_of::<Digest8>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let params = [height as u32, width as u32];
            self.dispatch(
                &self.hash_pipeline,
                &values_buffer,
                &output_buffer,
                &params,
                height,
            )?;
            Ok(unsafe {
                std::slice::from_raw_parts(output_buffer.contents().cast::<Digest8>(), height)
                    .to_vec()
            })
        })
    }

    pub fn compress_pairs(&self, digests: &[Digest8]) -> Result<Vec<Digest8>, Poseidon2Error> {
        if digests.is_empty() || !digests.len().is_multiple_of(2) {
            return Err(Poseidon2Error::InvalidDigestCount(digests.len()));
        }
        let parent_count = digests.len() / 2;
        if parent_count > u32::MAX as usize {
            return Err(Poseidon2Error::IndexOverflow);
        }
        autoreleasepool(|| {
            let input_buffer = buffer_from_slice(&self.device, digests);
            let output_buffer = self.device.new_buffer(
                (parent_count * size_of::<Digest8>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let params = [parent_count as u32];
            self.dispatch(
                &self.compress_pipeline,
                &input_buffer,
                &output_buffer,
                &params,
                parent_count,
            )?;
            Ok(unsafe {
                std::slice::from_raw_parts(output_buffer.contents().cast::<Digest8>(), parent_count)
                    .to_vec()
            })
        })
    }

    fn dispatch<T>(
        &self,
        pipeline: &ComputePipelineState,
        input: &Buffer,
        output: &Buffer,
        params: &[T],
        thread_count: usize,
    ) -> Result<(), Poseidon2Error> {
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(input), 0);
        encoder.set_buffer(1, Some(output), 0);
        encoder.set_buffer(2, Some(&self.external_constants), 0);
        encoder.set_buffer(3, Some(&self.internal_constants), 0);
        encoder.set_bytes(
            4,
            std::mem::size_of_val(params) as u64,
            params.as_ptr().cast::<c_void>(),
        );
        let group_width = pipeline
            .thread_execution_width()
            .min(pipeline.max_total_threads_per_threadgroup())
            .max(1);
        encoder.dispatch_threads(
            MTLSize::new(thread_count as u64, 1, 1),
            MTLSize::new(group_width, 1, 1),
        );
        encoder.end_encoding();
        let started = Instant::now();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        if command_buffer.status() != MTLCommandBufferStatus::Completed {
            return Err(Poseidon2Error::Command {
                status: command_buffer.status(),
                detail: command_buffer_error_detail(command_buffer),
                context: format!(
                    "threads={thread_count} group_width={group_width} elapsed_ms={:.3}",
                    started.elapsed().as_secs_f64() * 1000.0,
                ),
            });
        }
        metal_dispatch_hooks::notify_dispatch_completed("inner-merkle", self.device_name())
            .map_err(Poseidon2Error::Observer)?;
        Ok(())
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

fn buffer_from_slice<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast::<c_void>(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn raw_koalabear(value: KoalaBear) -> u32 {
    assert_eq!(size_of::<KoalaBear>(), size_of::<u32>());
    unsafe { std::mem::transmute(value) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_algebra::AbstractField;
    use slop_challenger::IopCtx;
    use slop_koala_bear::KoalaBearDegree4Duplex;
    use slop_symmetric::{CryptographicHasher, PseudoCompressionFunction};

    fn raw_values(values: &[KoalaBear]) -> &[u32] {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
    }

    fn digest(values: [KoalaBear; 8]) -> Digest8 {
        unsafe { std::mem::transmute(values) }
    }

    #[test]
    fn rejects_malformed_dimensions_and_empty_digest_pairs() {
        let gpu = MetalKoalaBearPoseidon2::new().unwrap();
        assert!(gpu.hash_rows_raw(&[1], 2, 2).is_err());
        assert!(gpu.hash_rows_raw(&[1], 2, 0).is_err());
        assert!(gpu.hash_rows_raw(&[], usize::MAX, 2).is_err());
        assert!(gpu.compress_pairs(&[]).is_err());
    }

    #[test]
    fn hashes_empty_width_rows_without_dispatching_zero_byte_buffer() {
        let gpu = MetalKoalaBearPoseidon2::new().unwrap();
        let (hasher, _) = KoalaBearDegree4Duplex::default_hasher_and_compressor();
        let expected = digest(hasher.hash_iter(std::iter::empty()));
        let actual = gpu.hash_rows_raw(&[], 4, 0).unwrap();
        assert_eq!(actual, vec![expected; 4]);
    }

    #[test]
    fn matches_sp1_row_hashes_and_compression() {
        let gpu = MetalKoalaBearPoseidon2::new().unwrap();
        let (hasher, compressor) = KoalaBearDegree4Duplex::default_hasher_and_compressor();
        let mut rng = StdRng::seed_from_u64(0x004b_5032_2026);
        for width in [1usize, 7, 8, 9, 16, 17, 31, 48] {
            let height = 65;
            let values = (0..height * width)
                .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
                .collect::<Vec<_>>();
            let actual = gpu
                .hash_rows_raw(raw_values(&values), height, width)
                .unwrap();
            let expected = values
                .chunks(width)
                .map(|row| digest(hasher.hash_iter(row.iter().copied())))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "width={width}");
        }

        let leaves = (0..128)
            .map(|_| {
                digest(std::array::from_fn(|_| {
                    KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001))
                }))
            })
            .collect::<Vec<_>>();
        let actual = gpu.compress_pairs(&leaves).unwrap();
        let expected = leaves
            .chunks_exact(2)
            .map(|pair| {
                let pair: [[KoalaBear; 8]; 2] = unsafe {
                    [
                        std::mem::transmute::<Digest8, [KoalaBear; 8]>(pair[0]),
                        std::mem::transmute::<Digest8, [KoalaBear; 8]>(pair[1]),
                    ]
                };
                digest(compressor.compress(pair))
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[test]
    fn repeated_worker_thread_dispatches_stay_consistent() {
        std::thread::spawn(|| {
            let gpu = MetalKoalaBearPoseidon2::new().unwrap();
            let (hasher, compressor) = KoalaBearDegree4Duplex::default_hasher_and_compressor();
            let row = [KoalaBear::from_canonical_u32(7); 16];
            let expected_leaf = hasher.hash_iter(row.iter().copied());
            let expected_parent = digest(compressor.compress([expected_leaf, expected_leaf]));
            let expected_leaf = digest(expected_leaf);
            let values = [KoalaBear::from_canonical_u32(7); 32];
            for _ in 0..32 {
                let leaves = gpu.hash_rows_raw(raw_values(&values), 2, 16).unwrap();
                assert_eq!(leaves, vec![expected_leaf, expected_leaf]);
                let parents = gpu.compress_pairs(&leaves).unwrap();
                assert_eq!(parents, vec![expected_parent]);
            }
        })
        .join()
        .unwrap();
    }
}
