# SP1 Metal / kernels/metal

SP1 STARK shader sources compiled at build time by the crates under `rust/`. The Groth16 MSM shaders and Objective-C bridge live in [Gnark Metal](https://github.com/no-big-claims/gnark-metal).

- `shaders/koalabear.h`: shared KoalaBear base and degree-4 extension field arithmetic.
- `shaders/bn254_fr.h`: BN254 scalar field Montgomery arithmetic.
- `shaders/poseidon2_koalabear.metal`: width-16 KoalaBear Poseidon2 row hashing and binary Merkle compression (`metal-koalabear-poseidon2`).
- `shaders/poseidon2_bn254.metal`: width-3 BN254 Poseidon2 row packing, hashing, and outer Merkle compression (`metal-bn254-poseidon2`).
- `shaders/koalabear_logup.metal`: KoalaBear LogUp/GKR sumcheck reductions (`metal-koalabear-logup`).
- `shaders/koalabear_air.metal`: transient degree-3 KoalaBear AIR polynomial zerocheck reductions (`metal-koalabear-air`).
