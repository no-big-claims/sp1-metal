use flate2::{write::GzEncoder, Compression};
use std::fs::{self, File};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use tar::{Builder, EntryType, Header};

// The 492-byte public verification key from the pinned v6.1.0 distribution.
const VK: &[u8] = include_bytes!("fixtures/groth16-v6.1.0.vk");
const NAME: &str = "groth16_vk.bin";

fn archive(path: &Path, entries: &[(&str, EntryType, &[u8])]) {
    let mut tar = Builder::new(GzEncoder::new(
        File::create(path).unwrap(),
        Compression::fast(),
    ));
    for &(name, kind, bytes) in entries {
        let mut header = Header::new_ustar();
        // Preserve the wire name so the installer itself has to validate it.
        header.as_ustar_mut().unwrap().name[..name.len()].copy_from_slice(name.as_bytes());
        header.set_entry_type(kind);
        if kind == EntryType::Symlink {
            header.set_link_name("unused").unwrap();
        }
        header.set_size(bytes.len() as u64);
        header.set_cksum();
        tar.append(&header, bytes).unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap();
}

fn assert_install_rejected(root: &Path, from_tar: Option<&Path>, expected: &str) {
    let installed = root.join("installed");
    fs::create_dir(&installed).unwrap();
    fs::write(installed.join(NAME), VK).unwrap();
    let mut install = Command::new(env!("CARGO_BIN_EXE_sp1-metal"));
    install
        .env_clear()
        .env("HOME", root)
        .env("PATH", root)
        .args([
            "gnark-cli",
            "install-circuit-artifacts",
            "--force",
            "--out-dir",
        ])
        .arg(&installed);
    if let Some(path) = from_tar {
        install.arg("--from-tar").arg(path);
    }
    let out = install.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        stderr.contains(expected),
        "expected {expected:?}, got {stderr}"
    );
    assert_eq!(fs::read(installed.join(NAME)).unwrap(), VK);
    assert_eq!(fs::read_dir(installed).unwrap().count(), 1);
}

#[test]
fn rejects_invalid_circuit_members_before_replacing_installed_files() {
    let file = EntryType::Regular;
    let valid = (NAME, file, VK);
    let corrupt = [0; VK.len()];
    let cases: &[(&str, EntryType, &[u8], &str)] = &[
        (
            "../unexpected.txt",
            file,
            b"",
            "unexpected member: ../unexpected.txt",
        ),
        ("other", file, b"", "unexpected member: other"),
        (NAME, EntryType::Symlink, b"", "invalid member type"),
        (NAME, file, b"wrong size", "invalid size"),
        (NAME, file, &corrupt, "SHA-256 mismatch"),
    ];
    for &(name, kind, bytes, error) in cases {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("input.tar.gz");
        archive(&path, &[(name, kind, bytes)]);
        assert_install_rejected(root.path(), Some(&path), error);
    }
    for (entries, error) in [
        (vec![valid, valid], "duplicate"),
        (vec![valid], "archive is missing required circuit files"),
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("input.tar.gz");
        archive(&path, &entries);
        assert_install_rejected(root.path(), Some(&path), error);
    }
}

#[test]
fn rejects_download_with_wrong_digest_before_unpacking() {
    let root = tempfile::tempdir().unwrap();
    let curl = root.path().join("curl");
    fs::write(&curl, "#!/bin/sh\nwhile [ $# -gt 1 ]; do\n  if [ \"$1\" = -o ]; then printf invalid > \"$2\"; exit 0; fi\n  shift\ndone\nexit 1\n").unwrap();
    fs::set_permissions(curl, fs::Permissions::from_mode(0o755)).unwrap();
    assert_install_rejected(root.path(), None, "upstream archive digest mismatch");
}
