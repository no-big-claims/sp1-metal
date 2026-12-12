use metal_bn254_poseidon2::MetalPoseidon2;
use std::time::Instant;

fn main() {
    let height = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(1 << 20);
    let width = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(27);

    // Raw KoalaBear Montgomery zero is also integer zero.
    let values = vec![0u32; height * width];
    let gpu = MetalPoseidon2::new().expect("Metal Poseidon2 initialization failed");
    let started = Instant::now();
    let digests = gpu
        .hash_rows_raw(&values, height, width)
        .expect("Metal Poseidon2 dispatch failed");
    let leaves_elapsed = started.elapsed();
    let mut layers = vec![digests];
    while layers.last().unwrap().len() > 1 {
        let parents = gpu
            .compress_pairs(layers.last().unwrap())
            .expect("Metal Poseidon2 compression failed");
        layers.push(parents);
    }
    println!(
        "device={} height={} width={} layers={} leaves={:.3}s tree={:.3}s",
        gpu.device_name(),
        height,
        width,
        layers.len(),
        leaves_elapsed.as_secs_f64(),
        started.elapsed().as_secs_f64()
    );
}
