use std::{env, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let crate_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = crate_dir.join("../../kernels/metal/shaders");
    let shader = shader_dir.join("koalabear_logup_gkr.metal");
    let header = shader_dir.join("koalabear_field.h");
    let output_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let air = output_dir.join("koalabear_logup_gkr.air");
    let metallib = output_dir.join("koalabear_logup_gkr.metallib");

    let compile_status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c"])
        .arg(&shader)
        .arg("-o")
        .arg(&air)
        .arg(format!("-I{}", shader_dir.display()))
        .arg("-std=metal3.0")
        .status()
        .expect("failed to launch the Metal compiler");
    assert!(
        compile_status.success(),
        "failed to compile KoalaBear LogUp GKR shader"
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
        "failed to link KoalaBear LogUp GKR Metal library"
    );

    println!("cargo:rerun-if-changed={}", header.display());
    println!("cargo:rerun-if-changed={}", shader.display());
}
