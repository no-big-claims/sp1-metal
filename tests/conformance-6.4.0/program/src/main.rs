#![no_main]

sp1_zkvm::entrypoint!(main);

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Serialize, Deserialize)]
struct ShaPreimageWitness {
    preimage: Vec<u8>,
    public_hash: [u8; 32],
}

fn main() {
    let witness: ShaPreimageWitness = sp1_zkvm::io::read();
    let computed: [u8; 32] = Sha256::digest(&witness.preimage).into();

    assert_eq!(computed, witness.public_hash);
    sp1_zkvm::io::commit(&witness.public_hash);
}
