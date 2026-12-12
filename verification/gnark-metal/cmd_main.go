package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"

	"github.com/succinctlabs/sp1-recursion-gnark/prooflock"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "Usage: gnark-cli <command> [args...]\n")
		os.Exit(1)
	}

	switch os.Args[1] {
	case "prove":
		prove()
	case "build":
		build()
	case "verify":
		verify()
	default:
		fmt.Fprintf(os.Stderr, "Unknown command: %s\n", os.Args[1])
		os.Exit(1)
	}
}

func requireFlagValue(args []string, i *int, flag string) string {
	*i++
	if *i >= len(args) {
		fmt.Fprintf(os.Stderr, "[gnark-cli] %s requires a value\n", flag)
		os.Exit(1)
	}
	return args[*i]
}

// Write a bincode-encoded string: u64 length prefix + raw bytes
func bincodeString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

// Write a bincode-encoded [u8; 32]: raw 32 bytes
func bincodeBytes32(buf *bytes.Buffer, b [32]byte) {
	buf.Write(b[:])
}

// Serialize ProofBn254 variant (Plonk=0, Groth16=1) in Rust bincode format.
func serializeProofBn254(variant uint32, proof sp1.Proof) []byte {
	var buf bytes.Buffer

	_ = binary.Write(&buf, binary.LittleEndian, variant)

	for i := 0; i < 5; i++ {
		bincodeString(&buf, proof.PublicInputs[i])
	}

	bincodeString(&buf, proof.EncodedProof)
	bincodeString(&buf, proof.RawProof)

	// SP1 computes the vkey hash from the VK file; leave zeros here.
	var vkHash [32]byte
	bincodeBytes32(&buf, vkHash)

	return buf.Bytes()
}

func prove() {
	var system, dataDir, witnessPath, outputPath string

	args := os.Args[2:]
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--system":
			system = requireFlagValue(args, &i, "--system")
		default:
			if dataDir == "" {
				dataDir = args[i]
			} else if witnessPath == "" {
				witnessPath = args[i]
			} else if outputPath == "" {
				outputPath = args[i]
			}
		}
	}

	if dataDir == "" || witnessPath == "" || outputPath == "" {
		fmt.Fprintf(os.Stderr, "Usage: gnark-cli prove --system groth16|plonk <data_dir> <witness_path> <output_path>\n")
		os.Exit(1)
	}

	// Host-wide guard preventing concurrent memory-heavy proofs.
	proverLock, err := prooflock.Acquire()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[gnark-cli] %v\n", err)
		os.Exit(75)
	}
	defer func() {
		if err := proverLock.Close(); err != nil {
			fmt.Fprintf(os.Stderr, "[gnark-cli] warning: %v\n", err)
		}
	}()

	fmt.Fprintf(os.Stderr, "[gnark-cli] proving %s\n", system)

	switch system {
	case "groth16":
		proof := sp1.ProveGroth16(dataDir, witnessPath)
		output := serializeProofBn254(1, proof)
		if err := os.WriteFile(outputPath, output, 0600); err != nil {
			panic(fmt.Sprintf("failed to write output: %v", err))
		}
		fmt.Fprintf(os.Stderr, "[gnark-cli] Groth16 proof written (%d bytes)\n", len(output))
	case "plonk":
		proof := sp1.ProvePlonk(dataDir, witnessPath)
		output := serializeProofBn254(0, proof)
		if err := os.WriteFile(outputPath, output, 0600); err != nil {
			panic(fmt.Sprintf("failed to write output: %v", err))
		}
	default:
		fmt.Fprintf(os.Stderr, "Unknown system: %s\n", system)
		os.Exit(1)
	}
}

func runBuild(args []string) error {
	var system, dataDir string
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--system":
			i++
			if i >= len(args) {
				return fmt.Errorf("--system requires a value")
			}
			system = args[i]
		default:
			if dataDir == "" {
				dataDir = args[i]
			}
		}
	}
	switch system {
	case "groth16":
		return fmt.Errorf(
			"groth16 local setup (`build --system groth16`) is not supported: prove and verify enforce the published v6.1.0 Groth16 circuit artifacts; install them with `sp1-metal gnark-cli install-circuit-artifacts --system groth16 --version v6.1.0`",
		)
	case "plonk":
		if dataDir == "" {
			return fmt.Errorf("Usage: gnark-cli build --system plonk <data_dir>")
		}
		sp1.BuildPlonk(dataDir)
		return nil
	default:
		return fmt.Errorf("Unknown system: %s", system)
	}
}

func build() {
	if err := runBuild(os.Args[2:]); err != nil {
		fmt.Fprintf(os.Stderr, "[gnark-cli] %v\n", err)
		os.Exit(1)
	}
}

func verify() {
	defer func() {
		if r := recover(); r != nil {
			fmt.Fprintf(os.Stderr, "[gnark-cli] verify panic: %v\n", r)
			os.Exit(1)
		}
	}()

	var system, dataDir, proofPath, vkeyHash, committedValuesDigest, exitCode, vkRoot, proofNonce, outputPath string
	args := os.Args[2:]
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--system":
			system = requireFlagValue(args, &i, "--system")
		case "--data-dir":
			dataDir = requireFlagValue(args, &i, "--data-dir")
		case "--proof-path":
			proofPath = requireFlagValue(args, &i, "--proof-path")
		case "--vkey-hash":
			vkeyHash = requireFlagValue(args, &i, "--vkey-hash")
		case "--committed-values-digest":
			committedValuesDigest = requireFlagValue(args, &i, "--committed-values-digest")
		case "--exit-code":
			exitCode = requireFlagValue(args, &i, "--exit-code")
		case "--vk-root":
			vkRoot = requireFlagValue(args, &i, "--vk-root")
		case "--proof-nonce":
			proofNonce = requireFlagValue(args, &i, "--proof-nonce")
		case "--output-path":
			outputPath = requireFlagValue(args, &i, "--output-path")
		}
	}

	if dataDir == "" || proofPath == "" || outputPath == "" {
		fmt.Fprintf(os.Stderr, "Usage: gnark-cli verify --system groth16|plonk --data-dir <dir> --proof-path <file> --output-path <file> ...\n")
		os.Exit(1)
	}

	proofData, err := os.ReadFile(proofPath)
	if err != nil {
		panic(fmt.Sprintf("failed to read proof: %v", err))
	}

	var verifyErr error
	switch system {
	case "groth16":
		verifyErr = sp1.VerifyGroth16(dataDir, string(proofData), vkeyHash, committedValuesDigest, exitCode, vkRoot, proofNonce)
	case "plonk":
		verifyErr = sp1.VerifyPlonk(dataDir, string(proofData), vkeyHash, committedValuesDigest, exitCode, vkRoot, proofNonce)
	default:
		fmt.Fprintf(os.Stderr, "Unknown system: %s\n", system)
		os.Exit(1)
	}

	if verifyErr != nil {
		if err := os.WriteFile(outputPath, []byte(verifyErr.Error()), 0644); err != nil {
			fmt.Fprintf(os.Stderr, "[gnark-cli] failed to write verify error: %v\n", err)
		}
		os.Exit(1)
	}
	if err := os.WriteFile(outputPath, []byte("OK"), 0644); err != nil {
		fmt.Fprintf(os.Stderr, "[gnark-cli] failed to write verify output: %v\n", err)
		os.Exit(1)
	}
}
