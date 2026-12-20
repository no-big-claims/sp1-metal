//! Backend-neutral fixture driver. Built once against upstream and once with the
//! selected adapter. The guest ELF and serialized witness are external bytes.
#[cfg(feature = "observe-metal")]
mod metal_observer;

use bincode::Options;
use sha2::{Digest, Sha256};
use slop_algebra::AbstractField;
use sp1_sdk::{
    Elf, HashableKey, ProveRequest, Prover, ProverClient, ProvingKey, SP1ProofWithPublicValues,
    SP1PublicValues, SP1Stdin,
};
use std::{fs, path::Path};

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    sp1_sdk::utils::setup_logger();
    #[cfg(feature = "observe-metal")]
    let _observer_guard = metal_observer::install();
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 6 {
        return Err(
            "usage: driver execute|compressed|groth16|verify ELF WITNESS PROOF RESULT.json".into(),
        );
    }
    let mode = args[1].as_str();
    if !["execute", "compressed", "groth16", "verify"].contains(&mode) {
        return Err("unsupported proof mode".into());
    }
    // Reject malformed proof transport before initializing the expensive prover.
    let supplied_proof: Option<SP1ProofWithPublicValues> = if mode == "verify" {
        Some(bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(1 << 30)
            .reject_trailing_bytes()
            .deserialize(&fs::read(&args[4])?)?)
    } else { None };
    let elf_bytes = fs::read(&args[2])?;
    let witness = fs::read(&args[3])?;
    let elf: Elf = elf_bytes.clone().into();
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&witness);
    // Never from_env(): network/mock/CUDA cannot replace the local CPU/Metal host.
    let client = ProverClient::builder().cpu().build().await;
    let (public, execution) = match client.execute(elf.clone(), stdin.clone()).await {
        Ok(value) => value,
        Err(error) => {
            fs::write(
                &args[5],
                serde_json::to_vec(&serde_json::json!({
                    "status": "guest-rejected", "witness_sha256": sha(&witness),
                    "error": error.to_string(),
                }))?,
            )?;
            std::process::exit(10);
        }
    };
    // SP1 v6 can return Ok with a nonzero guest exit code (including panic).
    // Guest rejection must be established by execution, not inferred from logs.
    if execution.exit_code != 0 {
        fs::write(&args[5], serde_json::to_vec(&serde_json::json!({
            "status": "guest-rejected", "witness_sha256": sha(&witness),
            "exit_code": execution.exit_code,
        }))?)?;
        std::process::exit(10);
    }
    if mode == "execute" {
        fs::write(
            &args[5],
            serde_json::to_vec(&serde_json::json!({
                "status": "executed", "public_values": hex::encode(public.as_slice()),
                "elf_sha256": sha(&elf_bytes), "witness_sha256": sha(&witness),
            }))?,
        )?;
        return Ok(());
    }
    let pk = client
        .setup(elf)
        .await
        .map_err(|e| format!("setup failed: {e}"))?;
    let proof: SP1ProofWithPublicValues = match mode {
        "compressed" => client.prove(&pk, stdin).compressed().await?,
        "groth16" => client.prove(&pk, stdin).groth16().await?,
        "verify" => supplied_proof.expect("strict proof transport decoded above"),
        _ => unreachable!(),
    };
    client.verify(&proof, pk.verifying_key(), None)?;
    assert_eq!(
        proof.public_values.as_slice(),
        public.as_slice(),
        "proof/execution public values differ"
    );
    let mut tampered = proof.clone();
    let mut bad_public = proof.public_values.as_slice().to_vec();
    bad_public[0] ^= 1;
    tampered.public_values = SP1PublicValues::from(bad_public.as_slice());
    assert!(
        client.verify(&tampered, pk.verifying_key(), None).is_err(),
        "accepted tampered public values"
    );
    let mut wrong_vk = pk.verifying_key().clone();
    wrong_vk.vk.pc_start[0] += slop_koala_bear::KoalaBear::one();
    assert!(
        client.verify(&proof, &wrong_vk, None).is_err(),
        "accepted wrong program VK"
    );
    let bytes = bincode::serialize(&proof)?;
    if mode != "verify" {
        assert!(!Path::new(&args[4]).exists(), "refusing to overwrite proof");
        fs::write(&args[4], &bytes)?;
    }
    fs::write(
        &args[5],
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "sp1-metal.conformance-result.v1", "status": "verified",
            "mode": mode, "elf_sha256": sha(&elf_bytes), "witness_sha256": sha(&witness),
            "public_values": hex::encode(proof.public_values.as_slice()),
            "program_vk": pk.verifying_key().bytes32(), "proof_sha256": sha(&bytes),
            "tampered_public_values_rejected": true, "wrong_vk_rejected": true,
        }))?,
    )?;
    Ok(())
}
