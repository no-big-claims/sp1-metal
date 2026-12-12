use crate::gnark_cli::{GnarkCliResolutionError as Error, REQUIRED_GROTH16_CIRCUIT_FILES};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

const PINS: &str = include_str!("../../../verification/gnark-metal/sp1/groth16-v6.1.0.sha256");

pub(super) fn pin(name: &str) -> Result<&'static str, Error> {
    PINS.lines()
        .filter_map(|line| line.split_once("  "))
        .find_map(|(digest, file)| (file == name).then_some(digest))
        .ok_or_else(|| Error::CircuitIntegrity(format!("unexpected member {name}")))
}

fn expected_size(name: &str) -> Option<u64> {
    Some(match name {
        "groth16_circuit.bin" => 2_437_991_441,
        "groth16_pk.bin" => 5_862_173_061,
        "groth16_vk.bin" => 492,
        "Groth16Verifier.sol" => 26_770,
        "SP1VerifierGroth16.sol" => 3_236,
        "constraints.json" => 111_997_113,
        "groth16_witness.json" => 2_802_920,
        _ => return None,
    })
}

pub(super) fn matches_pin(path: &Path, name: &str) -> Result<bool, Error> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let mut f = match options.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(libc::ELOOP) => {
            return Ok(false)
        }
        Err(e) => return Err(e.into()),
    };
    let meta = f.metadata()?;
    if !meta.is_file() || Some(meta.len()) != expected_size(name) {
        return Ok(false);
    }
    let mut digest = Sha256::new();
    io::copy(&mut f, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()) == pin(name)?)
}

pub(super) fn install_archive(archive: &Path, dest: &Path, stage: &Path) -> Result<(), Error> {
    let mut tar = tar::Archive::new(GzDecoder::new(File::open(archive)?));
    let mut names = BTreeSet::new();
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let raw = path
            .to_str()
            .ok_or_else(|| Error::CircuitIntegrity("invalid member name".into()))?;
        if matches!(raw, "." | "./") && entry.header().entry_type().is_dir() {
            continue;
        }
        let name = raw.strip_prefix("./").unwrap_or(raw);
        if !entry.header().entry_type().is_file() {
            return Err(Error::CircuitIntegrity(format!(
                "invalid member type: {name}"
            )));
        }
        if let Some(metadata) = name.strip_prefix("._") {
            if (metadata == "." || expected_size(metadata).is_some()) && entry.size() == 163 {
                continue;
            }
        }
        if Some(entry.size()) != expected_size(name) || !names.insert(name.to_owned()) {
            return Err(Error::CircuitIntegrity(format!(
                "invalid size, duplicate or unexpected member: {name}"
            )));
        }
        let mut file = File::create_new(stage.join(name))?;
        let mut digest = Sha256::new();
        let mut buf = [0u8; 65536];
        loop {
            let count = entry.read(&mut buf)?;
            if count == 0 {
                break;
            }
            file.write_all(&buf[..count])?;
            digest.update(&buf[..count]);
        }
        if format!("{:x}", digest.finalize()) != pin(name)? {
            return Err(Error::CircuitIntegrity(format!("SHA-256 mismatch: {name}")));
        }
    }
    if !REQUIRED_GROTH16_CIRCUIT_FILES
        .iter()
        .all(|n| names.contains(*n))
    {
        return Err(Error::CircuitIntegrity(
            "archive is missing required circuit files".into(),
        ));
    }
    // Every published member has the pinned contents, including on concurrent
    // installation or retry. Unrelated files in a caller-supplied directory stay intact.
    for name in &names {
        match fs::symlink_metadata(dest.join(name)) {
            Ok(meta) if !meta.is_file() => {
                return Err(Error::CircuitIntegrity(format!(
                    "unsafe install destination: {name}"
                )));
            }
            Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err.into()),
            _ => {}
        }
    }
    for name in names {
        fs::rename(stage.join(&name), dest.join(name))?;
    }
    Ok(())
}
