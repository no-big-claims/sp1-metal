use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let crate_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = crate_dir.join("../../kernels/metal/shaders");
    let output_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let air = output_dir.join("poseidon2_bn254.air");
    let metallib = output_dir.join("poseidon2_bn254.metallib");

    let compile_status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c"])
        .arg(shader_dir.join("poseidon2_bn254.metal"))
        .arg("-o")
        .arg(&air)
        .arg(format!("-I{}", shader_dir.display()))
        .arg("-std=metal3.0")
        .status()
        .expect("failed to launch the Metal compiler");
    assert!(
        compile_status.success(),
        "failed to compile BN254 Poseidon2 Metal shader"
    );

    let link_status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&metallib)
        .status()
        .expect("failed to launch the Metal library linker");
    assert!(
        link_status.success(),
        "failed to link BN254 Poseidon2 Metal library"
    );

    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("bn254_fr.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("poseidon2_bn254.metal").display()
    );
}
