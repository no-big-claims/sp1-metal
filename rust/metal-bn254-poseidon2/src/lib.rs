//! Metal implementation of the BN254 Poseidon2 row hasher used by the SP1 v6
//! outer Merkle commitment.

use ff::PrimeField;
use metal::{
    objc::{msg_send, rc::autoreleasepool, runtime::Object, sel, sel_impl},
    Buffer, CommandBufferRef, CommandQueue, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};
use slop_bn254::{bn254_poseidon2_rc3, Bn254Fr, FFBn254Fr};
use std::{
    ffi::{c_void, CStr},
    mem::size_of,
    os::raw::c_char,
    time::Instant,
};
use thiserror::Error;

const FR_P: [u32; 8] = [
    0xf000_0001,
    0x43e1_f593,
    0x79b9_7091,
    0x2833_e848,
    0x8181_585d,
    0xb850_45b6,
    0xe131_a029,
    0x3064_4e72,
];
const FR_INV: u32 = 0xefff_ffff;
const FR_R2: [u32; 8] = [
    0xae21_6da7,
    0x1bb8_e645,
    0xe35c_59e3,
    0x53fe_3ab1,
    0x53bb_8085,
    0x8c49_833d,
    0x7f4e_44a5,
    0x0216_d0b1,
];

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Fr {
    pub limbs: [u32; 8],
}

impl Fr {
    /// Converts a `Bn254Fr` into Metal's Montgomery limb representation using
    /// `ff::PrimeField::to_repr()` instead of relying on internal struct layout.
    pub fn from_bn254(value: Bn254Fr) -> Self {
        let repr = value.value.to_repr();
        let bytes = repr.as_ref();
        let mut canonical = [0u32; 8];
        for (limb, chunk) in canonical.iter_mut().zip(bytes.chunks_exact(4)) {
            *limb = u32::from_le_bytes(chunk.try_into().expect("4-byte limb chunk"));
        }
        Self {
            limbs: mont_mul(canonical, FR_R2),
        }
    }

    /// Converts Metal's Montgomery limbs back to `Bn254Fr` via `ff::PrimeField::from_repr()`.
    pub fn to_bn254(self) -> Result<Bn254Fr, Poseidon2Error> {
        if limbs_gte_p(&self.limbs) {
            return Err(Poseidon2Error::InvalidFieldElement);
        }
        let canonical = mont_reduce(self.limbs);
        let mut repr = <FFBn254Fr as PrimeField>::Repr::default();
        for (chunk, limb) in repr.as_mut().chunks_exact_mut(4).zip(canonical) {
            chunk.copy_from_slice(&limb.to_le_bytes());
        }
        Option::<FFBn254Fr>::from(FFBn254Fr::from_repr(repr))
            .map(|value| Bn254Fr { value })
            .ok_or(Poseidon2Error::InvalidFieldElement)
    }
}

#[derive(Debug, Error)]
pub enum Poseidon2Error {
    #[error("no Metal device is available")]
    NoDevice,
    #[error("dimensions exceed Metal 32-bit indexing")]
    IndexOverflow,
    #[error("failed to load the Metal library: {0}")]
    Library(String),
    #[error("failed to create the Metal pipeline: {0}")]
    Pipeline(String),
    #[error("row buffer length {actual} does not equal height*width ({expected})")]
    InvalidDimensions { actual: usize, expected: usize },
    #[error("digest count {0} must be a non-zero even number")]
    InvalidDigestCount(usize),
    #[error("non-canonical BN254 scalar field element")]
    InvalidFieldElement,
    #[error("Metal command failed with status {status:?} ({detail}; {context})")]
    Command {
        status: MTLCommandBufferStatus,
        detail: String,
        context: String,
    },
    #[error("dispatch observer failed: {0}")]
    Observer(String),
}

pub struct MetalPoseidon2 {
    device: Device,
    queue: CommandQueue,
    hash_pipeline: ComputePipelineState,
    compress_pipeline: ComputePipelineState,
    round_constants: Buffer,
}

impl MetalPoseidon2 {
    pub fn new() -> Result<Self, Poseidon2Error> {
        autoreleasepool(|| {
            let device = Device::system_default().ok_or(Poseidon2Error::NoDevice)?;
            let queue = device.new_command_queue();
            let library_data =
                include_bytes!(concat!(env!("OUT_DIR"), "/poseidon2_bn254.metallib"));
            let library = device
                .new_library_with_data(library_data)
                .map_err(Poseidon2Error::Library)?;
            let hash_function = library
                .get_function("poseidon2_bn254_hash_rows", None)
                .map_err(Poseidon2Error::Library)?;
            let hash_pipeline = device
                .new_compute_pipeline_state_with_function(&hash_function)
                .map_err(|error| Poseidon2Error::Pipeline(format!("{error:?}")))?;
            let compress_function = library
                .get_function("poseidon2_bn254_compress_pairs", None)
                .map_err(Poseidon2Error::Library)?;
            let compress_pipeline = device
                .new_compute_pipeline_state_with_function(&compress_function)
                .map_err(|error| Poseidon2Error::Pipeline(format!("{error:?}")))?;

            let constants = bn254_poseidon2_rc3()
                .into_iter()
                .flatten()
                .map(Fr::from_bn254)
                .collect::<Vec<_>>();
            let round_constants = buffer_from_slice(&device, &constants);

            Ok(Self {
                device,
                queue,
                hash_pipeline,
                compress_pipeline,
                round_constants,
            })
        })
    }

    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    /// Hashes a row-major matrix of raw in-memory KoalaBear values.
    ///
    /// SP1 stores KoalaBear elements in a 32-bit Montgomery representation;
    /// the shader converts each digit to canonical form before applying the
    /// same `reduce_31` packing and BN254 Poseidon2 permutation as the CPU path.
    pub fn hash_rows_raw(
        &self,
        values: &[u32],
        height: usize,
        width: usize,
    ) -> Result<Vec<Fr>, Poseidon2Error> {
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
            return Ok(vec![Fr::default(); height]);
        }

        autoreleasepool(|| {
            let values_buffer = buffer_from_slice(&self.device, values);
            let digest_buffer = self.device.new_buffer(
                (height * size_of::<Fr>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let height_u32 = height as u32;
            let width_u32 = width as u32;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.hash_pipeline);
            encoder.set_buffer(0, Some(&values_buffer), 0);
            encoder.set_buffer(1, Some(&digest_buffer), 0);
            encoder.set_buffer(2, Some(&self.round_constants), 0);
            encoder.set_bytes(
                3,
                size_of::<u32>() as u64,
                (&height_u32 as *const u32).cast::<c_void>(),
            );
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&width_u32 as *const u32).cast::<c_void>(),
            );
            let threadgroup_width = self
                .hash_pipeline
                .thread_execution_width()
                .min(self.hash_pipeline.max_total_threads_per_threadgroup())
                .max(1);
            encoder.dispatch_threads(
                MTLSize::new(height as u64, 1, 1),
                MTLSize::new(threadgroup_width, 1, 1),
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
                        "op=hash_rows height={height} width={width} elapsed_ms={:.3}",
                        started.elapsed().as_secs_f64() * 1000.0,
                    ),
                });
            }
            metal_dispatch_hooks::notify_dispatch_completed("outer-merkle", self.device_name())
                .map_err(Poseidon2Error::Observer)?;

            let output = unsafe {
                std::slice::from_raw_parts(digest_buffer.contents().cast::<Fr>(), height).to_vec()
            };
            Ok(output)
        })
    }

    /// Compresses adjacent BN254 digests into the next SP1 outer Merkle layer.
    pub fn compress_pairs(&self, digests: &[Fr]) -> Result<Vec<Fr>, Poseidon2Error> {
        if digests.is_empty() || !digests.len().is_multiple_of(2) {
            return Err(Poseidon2Error::InvalidDigestCount(digests.len()));
        }

        let parent_count = digests.len() / 2;
        if parent_count > u32::MAX as usize {
            return Err(Poseidon2Error::IndexOverflow);
        }

        autoreleasepool(|| {
            let digest_buffer = buffer_from_slice(&self.device, digests);
            let parent_buffer = self.device.new_buffer(
                (parent_count * size_of::<Fr>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let parent_count_u32 = parent_count as u32;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.compress_pipeline);
            encoder.set_buffer(0, Some(&digest_buffer), 0);
            encoder.set_buffer(1, Some(&parent_buffer), 0);
            encoder.set_buffer(2, Some(&self.round_constants), 0);
            encoder.set_bytes(
                3,
                size_of::<u32>() as u64,
                (&parent_count_u32 as *const u32).cast::<c_void>(),
            );
            let threadgroup_width = self
                .compress_pipeline
                .thread_execution_width()
                .min(self.compress_pipeline.max_total_threads_per_threadgroup())
                .max(1);
            encoder.dispatch_threads(
                MTLSize::new(parent_count as u64, 1, 1),
                MTLSize::new(threadgroup_width, 1, 1),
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
                        "op=compress_pairs parents={parent_count} elapsed_ms={:.3}",
                        started.elapsed().as_secs_f64() * 1000.0,
                    ),
                });
            }
            metal_dispatch_hooks::notify_dispatch_completed("outer-merkle", self.device_name())
                .map_err(Poseidon2Error::Observer)?;

            let output = unsafe {
                std::slice::from_raw_parts(parent_buffer.contents().cast::<Fr>(), parent_count)
                    .to_vec()
            };
            Ok(output)
        })
    }

    /// Hashes all rows and builds every BN254 Poseidon2 Merkle tree layer in a
    /// single Metal command buffer submission.
    pub fn build_tree_raw(
        &self,
        values: &[u32],
        height: usize,
        width: usize,
    ) -> Result<Vec<Vec<Fr>>, Poseidon2Error> {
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
        let padded = height.next_power_of_two();
        if padded > u32::MAX as usize {
            return Err(Poseidon2Error::IndexOverflow);
        }

        autoreleasepool(|| {
            let num_levels = padded.trailing_zeros() as usize + 1;
            let levels: Vec<Buffer> = (0..num_levels)
                .map(|l| {
                    let count = padded >> l;
                    self.device.new_buffer(
                        (count * size_of::<Fr>()) as u64,
                        MTLResourceOptions::StorageModeShared,
                    )
                })
                .collect();

            if width == 0 {
                unsafe {
                    std::ptr::write_bytes(levels[0].contents().cast::<Fr>(), 0, padded);
                }
                if padded == 1 {
                    return Ok(vec![vec![Fr::default()]]);
                }
            } else if padded > height {
                unsafe {
                    std::ptr::write_bytes(
                        levels[0].contents().cast::<Fr>().add(height),
                        0,
                        padded - height,
                    );
                }
            }

            let values_buffer = if width > 0 {
                let bytes = std::mem::size_of_val(values);
                if bytes > 0 && (values.as_ptr() as usize).is_multiple_of(16 * 1024) {
                    Some(self.device.new_buffer_with_bytes_no_copy(
                        values.as_ptr().cast(),
                        bytes as u64,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    ))
                } else {
                    Some(buffer_from_slice(&self.device, values))
                }
            } else {
                None
            };

            let command_buffer = self.queue.new_command_buffer();
            if let Some(ref values_buf) = values_buffer {
                let height_u32 = height as u32;
                let width_u32 = width as u32;
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.hash_pipeline);
                encoder.set_buffer(0, Some(values_buf), 0);
                encoder.set_buffer(1, Some(&levels[0]), 0);
                encoder.set_buffer(2, Some(&self.round_constants), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&height_u32 as *const u32).cast::<c_void>(),
                );
                encoder.set_bytes(
                    4,
                    size_of::<u32>() as u64,
                    (&width_u32 as *const u32).cast::<c_void>(),
                );
                let threadgroup_width = self
                    .hash_pipeline
                    .thread_execution_width()
                    .min(self.hash_pipeline.max_total_threads_per_threadgroup())
                    .max(1);
                encoder.dispatch_threads(
                    MTLSize::new(height as u64, 1, 1),
                    MTLSize::new(threadgroup_width, 1, 1),
                );
                encoder.end_encoding();
            }

            let compress_tg = self
                .compress_pipeline
                .thread_execution_width()
                .min(self.compress_pipeline.max_total_threads_per_threadgroup())
                .max(1);
            for l in 1..num_levels {
                let parents = padded >> l;
                let parents_u32 = parents as u32;
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.compress_pipeline);
                encoder.set_buffer(0, Some(&levels[l - 1]), 0);
                encoder.set_buffer(1, Some(&levels[l]), 0);
                encoder.set_buffer(2, Some(&self.round_constants), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&parents_u32 as *const u32).cast::<c_void>(),
                );
                encoder.dispatch_threads(
                    MTLSize::new(parents as u64, 1, 1),
                    MTLSize::new(compress_tg, 1, 1),
                );
                encoder.end_encoding();
            }

            let started = Instant::now();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            if command_buffer.status() != MTLCommandBufferStatus::Completed {
                return Err(Poseidon2Error::Command {
                    status: command_buffer.status(),
                    detail: command_buffer_error_detail(command_buffer),
                    context: format!(
                        "op=build_tree height={height} padded={padded} width={width} levels={num_levels} elapsed_ms={:.3}",
                        started.elapsed().as_secs_f64() * 1000.0,
                    ),
                });
            }
            metal_dispatch_hooks::notify_dispatch_completed("outer-merkle", self.device_name())
                .map_err(Poseidon2Error::Observer)?;

            let mut output = Vec::with_capacity(num_levels);
            for (l, buf) in levels.iter().enumerate() {
                let count = padded >> l;
                let layer = unsafe {
                    std::slice::from_raw_parts(buf.contents().cast::<Fr>(), count).to_vec()
                };
                output.push(layer);
            }
            Ok(output)
        })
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

fn limbs_gte_p(limbs: &[u32; 8]) -> bool {
    for i in (0..8).rev() {
        if limbs[i] > FR_P[i] {
            return true;
        }
        if limbs[i] < FR_P[i] {
            return false;
        }
    }
    true
}

fn sub_p(limbs: &mut [u32; 8]) {
    let mut borrow = 0u32;
    for (limb, &p) in limbs.iter_mut().zip(&FR_P) {
        let (d1, b1) = limb.overflowing_sub(p);
        let (d2, b2) = d1.overflowing_sub(borrow);
        *limb = d2;
        borrow = u32::from(b1) + u32::from(b2);
    }
}

fn mont_mul(a: [u32; 8], b: [u32; 8]) -> [u32; 8] {
    let mut t = [0u32; 10];
    for &bi in &b {
        let mut carry = 0u64;
        for j in 0..8 {
            let prod = u64::from(a[j]) * u64::from(bi) + u64::from(t[j]) + carry;
            t[j] = prod as u32;
            carry = prod >> 32;
        }
        let sum = u64::from(t[8]) + carry;
        t[8] = sum as u32;
        t[9] = (sum >> 32) as u32;

        let m = t[0].wrapping_mul(FR_INV);
        let mut carry = (u64::from(t[0]) + u64::from(m) * u64::from(FR_P[0])) >> 32;
        for j in 1..8 {
            let prod = u64::from(t[j]) + u64::from(m) * u64::from(FR_P[j]) + carry;
            t[j - 1] = prod as u32;
            carry = prod >> 32;
        }
        let sum = u64::from(t[8]) + carry;
        t[7] = sum as u32;
        t[8] = t[9].wrapping_add((sum >> 32) as u32);
    }
    let mut out = [0u32; 8];
    out.copy_from_slice(&t[..8]);
    if t[8] != 0 || limbs_gte_p(&out) {
        sub_p(&mut out);
    }
    out
}

fn mont_reduce(limbs: [u32; 8]) -> [u32; 8] {
    let mut t = [0u32; 9];
    t[..8].copy_from_slice(&limbs);
    for _ in 0..8 {
        let m = t[0].wrapping_mul(FR_INV);
        let mut carry = (u64::from(t[0]) + u64::from(m) * u64::from(FR_P[0])) >> 32;
        for j in 1..8 {
            let prod = u64::from(t[j]) + u64::from(m) * u64::from(FR_P[j]) + carry;
            t[j - 1] = prod as u32;
            carry = prod >> 32;
        }
        let sum = u64::from(t[8]) + carry;
        t[7] = sum as u32;
        t[8] = (sum >> 32) as u32;
    }
    let mut out = [0u32; 8];
    out.copy_from_slice(&t[..8]);
    if t[8] != 0 || limbs_gte_p(&out) {
        sub_p(&mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_algebra::{reduce_31, AbstractField};
    use slop_bn254::outer_perm;
    use slop_koala_bear::KoalaBear;
    use slop_symmetric::Permutation;

    fn as_raw(values: &[KoalaBear]) -> &[u32] {
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) }
    }

    fn cpu_hash(row: &[KoalaBear]) -> Bn254Fr {
        let mut state = [Bn254Fr::zero(); 3];
        let permutation = outer_perm();
        for block in row.chunks(16) {
            for (lane, digits) in block.chunks(8).enumerate() {
                state[lane] = reduce_31(digits);
            }
            permutation.permute_mut(&mut state);
        }
        state[0]
    }

    #[test]
    fn bn254_fr_round_trips_without_layout_casts() {
        let mut cases = vec![
            Bn254Fr::zero(),
            Bn254Fr::one(),
            Bn254Fr::two(),
            Bn254Fr::neg_one(),
        ];
        cases.extend(bn254_poseidon2_rc3().into_iter().flatten());
        let mut rng = StdRng::seed_from_u64(0x2540_c0de);
        for _ in 0..128 {
            cases.push(Bn254Fr::from_canonical_u64(rng.gen()));
        }
        for value in cases {
            let encoded = Fr::from_bn254(value);
            assert_eq!(encoded.to_bn254().unwrap(), value);
        }
        assert!(matches!(
            Fr { limbs: FR_P }.to_bn254(),
            Err(Poseidon2Error::InvalidFieldElement)
        ));
    }

    #[test]
    fn rejects_malformed_dimensions_and_empty_digest_pairs() {
        let gpu = MetalPoseidon2::new().unwrap();
        assert!(gpu.hash_rows_raw(&[1], 2, 2).is_err());
        assert!(gpu.hash_rows_raw(&[1], 2, 0).is_err());
        assert!(gpu.hash_rows_raw(&[], usize::MAX, 2).is_err());
        assert!(gpu.compress_pairs(&[]).is_err());
    }

    #[test]
    fn hashes_empty_width_rows_without_dispatching_zero_byte_buffer() {
        let gpu = MetalPoseidon2::new().unwrap();
        let actual = gpu.hash_rows_raw(&[], 4, 0).unwrap();
        assert_eq!(actual.len(), 4);
        for digest in actual {
            assert_eq!(digest.to_bn254().unwrap(), cpu_hash(&[]));
        }
    }

    #[test]
    fn matches_sp1_cpu_rows_for_partial_and_full_blocks() {
        let gpu = MetalPoseidon2::new().unwrap();
        let mut rng = StdRng::seed_from_u64(0x5a17_2026);

        for width in [1usize, 8, 9, 16, 17, 27, 32, 49] {
            let height = 9;
            let values = (0..height * width)
                .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
                .collect::<Vec<_>>();
            let actual = gpu.hash_rows_raw(as_raw(&values), height, width).unwrap();
            for (row, digest) in values.chunks(width).zip(actual) {
                assert_eq!(digest.to_bn254().unwrap(), cpu_hash(row), "width={width}");
            }
        }
    }

    #[test]
    fn matches_sp1_cpu_merkle_compression() {
        let gpu = MetalPoseidon2::new().unwrap();
        let mut rng = StdRng::seed_from_u64(0xc011_2026);
        let permutation = outer_perm();
        let digests = (0..128)
            .map(|_| Bn254Fr::from_canonical_u32(rng.gen()))
            .collect::<Vec<_>>();
        let raw = digests
            .iter()
            .copied()
            .map(Fr::from_bn254)
            .collect::<Vec<_>>();
        let actual = gpu.compress_pairs(&raw).unwrap();

        for ((pair, digest), index) in digests.chunks_exact(2).zip(actual).zip(0..) {
            let mut state = [pair[0], pair[1], Bn254Fr::zero()];
            permutation.permute_mut(&mut state);
            assert_eq!(digest.to_bn254().unwrap(), state[0], "parent={index}");
        }
    }

    #[test]
    fn repeated_worker_thread_dispatches_stay_consistent() {
        std::thread::spawn(|| {
            let gpu = MetalPoseidon2::new().unwrap();
            let row = [KoalaBear::from_canonical_u32(7); 16];
            let expected_leaf = cpu_hash(&row);
            let mut expected_parent_state = [expected_leaf, expected_leaf, Bn254Fr::zero()];
            outer_perm().permute_mut(&mut expected_parent_state);
            let values = [row[0]; 32];
            let raw = as_raw(&values);
            for _ in 0..32 {
                let leaves = gpu.hash_rows_raw(raw, 2, 16).unwrap();
                assert_eq!(leaves[0].to_bn254().unwrap(), expected_leaf);
                assert_eq!(leaves[1].to_bn254().unwrap(), expected_leaf);
                let parents = gpu.compress_pairs(&leaves).unwrap();
                assert_eq!(parents[0].to_bn254().unwrap(), expected_parent_state[0]);
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn build_tree_raw_matches_layer_by_layer_reference() {
        let gpu = MetalPoseidon2::new().unwrap();
        let mut rng = StdRng::seed_from_u64(0xb01d_2026);
        for (height, width) in [(1usize, 9usize), (13, 21), (64, 17)] {
            let values = (0..height * width)
                .map(|_| KoalaBear::from_canonical_u32(rng.gen_range(0..0x7f00_0001)))
                .collect::<Vec<_>>();
            let raw = as_raw(&values);
            let actual = gpu.build_tree_raw(raw, height, width).unwrap();

            let mut expected_leaves = gpu.hash_rows_raw(raw, height, width).unwrap();
            expected_leaves.resize(height.next_power_of_two(), Fr::default());
            let mut expected = vec![expected_leaves];
            while expected.last().unwrap().len() > 1 {
                expected.push(gpu.compress_pairs(expected.last().unwrap()).unwrap());
            }

            assert_eq!(
                actual.len(),
                expected.len(),
                "height={height} width={width}"
            );
            for (l, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(got, want, "height={height} width={width} level={l}");
            }
        }
    }
}
