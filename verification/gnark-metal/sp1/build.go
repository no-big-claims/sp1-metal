package sp1

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	kzg_bn254 "github.com/consensys/gnark-crypto/ecc/bn254/kzg"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/trusted_setup"
)

// Modify the PlonkVerifier so that it works with the SP1Verifier.
func modifyPlonkVerifier(file *os.File) {
	// Read the entire file
	content, err := os.ReadFile(file.Name())
	if err != nil {
		panic(err)
	}

	// Replace the pragma version
	modifiedContent := strings.Replace(
		string(content),
		"pragma solidity ^0.8.0;",
		"pragma solidity ^0.8.20;",
		1,
	)

	// Write the modified content back to the file
	err = os.WriteFile(file.Name(), []byte(modifiedContent), 0644)
	if err != nil {
		panic(err)
	}
}

func readSRSFile(path string) (kzg.SRS, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() < 4 {
		return nil, fmt.Errorf("invalid SRS file %s: too short (%d bytes)", path, info.Size())
	}
	var hdr [4]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return nil, err
	}
	g1Count := uint64(binary.BigEndian.Uint32(hdr[:]))
	if g1Count > uint64(info.Size()-4)/uint64(bn254.SizeOfG1AffineCompressed) {
		return nil, fmt.Errorf("invalid SRS file %s: header claims %d G1 points in %d bytes", path, g1Count, info.Size())
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	srs := kzg.NewSRS(ecc.BN254)
	if _, err := srs.ReadFrom(f); err != nil {
		return nil, err
	}
	if bnSRS, ok := srs.(*kzg_bn254.SRS); ok {
		want0 := bn254.PrecomputeLines(bnSRS.Vk.G2[0])
		want1 := bn254.PrecomputeLines(bnSRS.Vk.G2[1])
		if bnSRS.Vk.Lines[0] != want0 || bnSRS.Vk.Lines[1] != want1 {
			return nil, fmt.Errorf("invalid SRS file %s: verifying key pairing tables do not match Vk.G2; remove and regenerate the SRS file", path)
		}
	}
	return srs, nil
}

func writeSRSFile(path string, srs kzg.SRS) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".srs-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := srs.WriteTo(tmp); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func isDevDataDir(dataDir string) bool {
	base := filepath.Base(filepath.Clean(dataDir))
	return base == "dev" || strings.HasSuffix(base, "-dev") || strings.HasSuffix(base, "_dev")
}

func validateCanonicalSRSSize(cs constraint.ConstraintSystem, canonicalSRS kzg.SRS) error {
	sizeCanonical, _ := plonk.SRSSize(cs)
	bnSRS, ok := canonicalSRS.(*kzg_bn254.SRS)
	if !ok {
		return fmt.Errorf("unexpected KZG SRS type %T", canonicalSRS)
	}
	if len(bnSRS.Pk.G1) < sizeCanonical {
		return fmt.Errorf("kzg srs is too small for PLONK setup: got %d, need %d", len(bnSRS.Pk.G1), sizeCanonical)
	}
	return nil
}

func loadOrCreatePlonkSRS(
	dataDir string,
	cs constraint.ConstraintSystem,
	downloadSRS func(path string) error,
) (kzg.SRS, kzg.SRS, error) {
	srsFileName := filepath.Join(dataDir, srsFile)
	srsLagrangeFileName := filepath.Join(dataDir, srsLagrangeFile)

	if isDevDataDir(dataDir) {
		srs, srsLagrange, err := unsafekzg.NewSRS(cs)
		if err != nil {
			return nil, nil, err
		}
		if err := writeSRSFile(srsFileName, srs); err != nil {
			return nil, nil, err
		}
		if err := writeSRSFile(srsLagrangeFileName, srsLagrange); err != nil {
			return nil, nil, err
		}
		return srs, srsLagrange, nil
	}

	_, statErr := os.Stat(srsFileName)
	if errors.Is(statErr, os.ErrNotExist) {
		tmp, err := os.CreateTemp(dataDir, ".srs-download-*.tmp")
		if err != nil {
			return nil, nil, err
		}
		tmpName := tmp.Name()
		if err := tmp.Close(); err != nil {
			_ = os.Remove(tmpName)
			return nil, nil, err
		}
		cleanup := true
		defer func() {
			if cleanup {
				_ = os.Remove(tmpName)
			}
		}()
		if err := downloadSRS(tmpName); err != nil {
			return nil, nil, err
		}
		srs, err := readSRSFile(tmpName)
		if err != nil {
			return nil, nil, err
		}
		if err := validateCanonicalSRSSize(cs, srs); err != nil {
			return nil, nil, err
		}
		srsLagrange, err := trusted_setup.ToLagrangeE(cs, srs)
		if err != nil {
			return nil, nil, err
		}
		if err := os.Rename(tmpName, srsFileName); err != nil {
			return nil, nil, err
		}
		cleanup = false
		if err := writeSRSFile(srsLagrangeFileName, srsLagrange); err != nil {
			return nil, nil, err
		}
		return srs, srsLagrange, nil
	}
	if statErr != nil {
		return nil, nil, statErr
	}

	srs, err := readSRSFile(srsFileName)
	if err != nil {
		return nil, nil, err
	}
	if err := validateCanonicalSRSSize(cs, srs); err != nil {
		return nil, nil, err
	}
	srsLagrange, err := readSRSFile(srsLagrangeFileName)
	if errors.Is(err, os.ErrNotExist) {
		srsLagrange, err = trusted_setup.ToLagrangeE(cs, srs)
		if err != nil {
			return nil, nil, err
		}
		if err := writeSRSFile(srsLagrangeFileName, srsLagrange); err != nil {
			return nil, nil, err
		}
		return srs, srsLagrange, nil
	}
	if err != nil {
		return nil, nil, err
	}
	return srs, srsLagrange, nil
}

func BuildPlonk(dataDir string) {
	// Set the environment variable for the constraints file.
	//
	// TODO: There might be some non-determinism if a single process is running this command
	// multiple times.
	os.Setenv("CONSTRAINTS_JSON", dataDir+"/"+constraintsJsonFile)

	// Read the file.
	witnessInputPath := dataDir + "/" + plonkWitnessPath
	data, err := os.ReadFile(witnessInputPath)
	if err != nil {
		panic(err)
	}

	// Deserialize the JSON data into a slice of Instruction structs
	var witnessInput WitnessInput
	err = json.Unmarshal(data, &witnessInput)
	if err != nil {
		panic(err)
	}

	// Initialize the circuit.
	circuit := NewCircuit(witnessInput)

	// Compile the circuit.
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &circuit)
	if err != nil {
		panic(err)
	}

	// Load or generate the trusted setup without truncating existing SRS files.
	srs, srsLagrange, err := loadOrCreatePlonkSRS(dataDir, cs, func(path string) error {
		fmt.Println("downloading aztec ignition srs")
		return trusted_setup.DownloadAndSaveAztecIgnitionSrsE(174, path)
	})
	if err != nil {
		panic(err)
	}

	// Generate the proving and verifying key.
	pk, vk, err := plonk.Setup(cs, srs, srsLagrange)
	if err != nil {
		panic(err)
	}

	// Generate proof.
	assignment := NewCircuit(witnessInput)
	witness, err := frontend.NewWitness(&assignment, ecc.BN254.ScalarField())
	if err != nil {
		panic(err)
	}
	proof, err := plonk.Prove(cs, pk, witness)
	if err != nil {
		panic(err)
	}

	// Verify proof.
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}
	err = plonk.Verify(proof, vk, publicWitness)
	if err != nil {
		panic(err)
	}

	// Create the build directory.
	os.MkdirAll(dataDir, 0755)

	// Write the solidity verifier.
	solidityVerifierFile, err := os.Create(dataDir + "/" + plonkVerifierContractPath)
	if err != nil {
		panic(err)
	}
	vk.ExportSolidity(solidityVerifierFile)

	// Modify the solidity verifier.
	modifyPlonkVerifier(solidityVerifierFile)
	defer solidityVerifierFile.Close()

	// Write the R1CS.
	scsFile, err := os.Create(dataDir + "/" + plonkCircuitPath)
	if err != nil {
		panic(err)
	}
	defer scsFile.Close()
	_, err = cs.WriteTo(scsFile)
	if err != nil {
		panic(err)
	}

	// Write the verifier key.
	vkFile, err := os.Create(dataDir + "/" + plonkVkPath)
	if err != nil {
		panic(err)
	}
	defer vkFile.Close()
	_, err = vk.WriteTo(vkFile)
	if err != nil {
		panic(err)
	}

	// Write the proving key.
	pkFile, err := os.Create(dataDir + "/" + plonkPkPath)
	if err != nil {
		panic(err)
	}
	defer pkFile.Close()
	_, err = pk.WriteTo(pkFile)
	if err != nil {
		panic(err)
	}
}
