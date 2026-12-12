package sp1

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
)

var globalMutex sync.RWMutex
var globalR1cs constraint.ConstraintSystem = groth16.NewCS(ecc.BN254)
var globalR1csInitialized = false
var globalPk groth16.ProvingKey = groth16.NewProvingKey(ecc.BN254)
var globalPkInitialized = false
var globalVk groth16.VerifyingKey = groth16.NewVerifyingKey(ecc.BN254)
var globalVkInitialized = false

type provingConstraintReader interface {
	ReadFromForProving(io.Reader) (int64, error)
}

func ProveGroth16(dataDir string, witnessPath string) Proof {
	if dataDir == "" {
		panic("dataDirStr is required")
	}

	start := time.Now()
	os.Setenv("CONSTRAINTS_JSON", dataDir+"/"+constraintsJsonFile)
	os.Setenv("GROTH16", "1")
	fmt.Fprintf(os.Stderr, "Setting environment variables took %s\n", time.Since(start))

	// Read the R1CS.
	globalMutex.Lock()
	if !globalR1csInitialized {
		start = time.Now()
		r1csFile, err := openGroth16Artifact(dataDir, groth16CircuitPath)
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		// Pass the open *os.File directly so gnark's R1CS decoder can stat
		// the remaining size and allocate once instead of falling back to io.ReadAll.
		if provingReader, ok := globalR1cs.(provingConstraintReader); ok {
			_, err = provingReader.ReadFromForProving(r1csFile)
		} else {
			_, err = globalR1cs.ReadFrom(r1csFile)
		}
		_ = r1csFile.Close()
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		globalR1csInitialized = true
		fmt.Fprintf(os.Stderr, "Reading R1CS took %s\n", time.Since(start))
	}
	globalMutex.Unlock()

	// Read the proving key.
	globalMutex.Lock()
	if !globalPkInitialized {
		start = time.Now()
		pkFile, err := openGroth16Artifact(dataDir, groth16PkPath)
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		pkReader := bufio.NewReaderSize(pkFile, 1024*1024)
		err = globalPk.ReadDump(pkReader)
		_ = pkFile.Close()
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		globalPkInitialized = true
		fmt.Fprintf(os.Stderr, "Reading proving key took %s\n", time.Since(start))
	}
	globalMutex.Unlock()

	// Read the verifying key (for self-verification after proving).
	globalMutex.Lock()
	if !globalVkInitialized {
		start = time.Now()
		vkFile, err := openGroth16Artifact(dataDir, groth16VkPath)
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		_, err = globalVk.ReadFrom(vkFile)
		_ = vkFile.Close()
		if err != nil {
			globalMutex.Unlock()
			panic(err)
		}
		globalVkInitialized = true
		fmt.Fprintf(os.Stderr, "Reading verifying key took %s\n", time.Since(start))
	}
	globalMutex.Unlock()

	start = time.Now()
	data, err := os.ReadFile(witnessPath)
	if err != nil {
		panic(err)
	}
	fmt.Fprintf(os.Stderr, "Reading witness file took %s\n", time.Since(start))

	start = time.Now()
	var witnessInput WitnessInput
	err = json.Unmarshal(data, &witnessInput)
	if err != nil {
		panic(err)
	}
	fmt.Fprintf(os.Stderr, "Deserializing JSON data took %s\n", time.Since(start))

	start = time.Now()
	assignment := NewCircuit(witnessInput)
	witness, err := frontend.NewWitness(&assignment, ecc.BN254.ScalarField())
	if err != nil {
		panic(err)
	}
	fmt.Fprintf(os.Stderr, "Generating witness took %s\n", time.Since(start))

	start = time.Now()
	proof, err := groth16.Prove(globalR1cs, globalPk, witness)
	if err != nil {
		panic(fmt.Sprintf("proving failed: %v", err))
	}
	fmt.Fprintf(os.Stderr, "Generating proof took %s\n", time.Since(start))

	// Fail closed if the generated proof does not verify against the upstream VK.
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}
	verifyStart := time.Now()
	if verifyErr := groth16.Verify(proof, globalVk, publicWitness); verifyErr != nil {
		panic(fmt.Sprintf("proof self-verification failed (%s): %v", time.Since(verifyStart), verifyErr))
	}
	fmt.Fprintf(os.Stderr, "Self-verify OK (%s)\n", time.Since(verifyStart))

	return NewSP1Groth16Proof(&proof, witnessInput)
}
