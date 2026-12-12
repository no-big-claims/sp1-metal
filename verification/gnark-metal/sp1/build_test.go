package sp1

import (
	"bytes"
	"errors"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	kzg_bn254 "github.com/consensys/gnark-crypto/ecc/bn254/kzg"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
)

type plonkSRSTestCircuit struct {
	Rounds int
	X      frontend.Variable
	Y      frontend.Variable `gnark:",public"`
}

func (c *plonkSRSTestCircuit) Define(api frontend.API) error {
	v := c.X
	for i := 0; i < c.Rounds; i++ {
		v = api.Mul(v, v)
	}
	api.AssertIsEqual(v, c.Y)
	return nil
}

func TestIsDevDataDirChecksBasenameOnly(t *testing.T) {
	cases := []struct {
		path string
		want bool
	}{
		{"dev", true},
		{"/tmp/plonk/dev", true},
		{"/tmp/plonk/dev/", true},
		{"/circuit_dev", true},
		{"/tmp/v6.1.0-dev", true},
		{"/Users/dev/circuits/prod", false},
		{"/tmp/dev-runner/plonk", false},
		{"/tmp/developer/circuits", false},
		{"/tmp/device", false},
		{"/tmp/prod", false},
	}
	for _, tc := range cases {
		if got := isDevDataDir(tc.path); got != tc.want {
			t.Fatalf("isDevDataDir(%q) = %v, want %v", tc.path, got, tc.want)
		}
	}
}

func TestLoadOrCreatePlonkSRSReusesExistingFilesWithoutTruncating(t *testing.T) {
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &plonkSRSTestCircuit{Rounds: 1})
	if err != nil {
		t.Fatalf("compile circuit: %v", err)
	}
	seedSRS, seedLagrange, err := unsafekzg.NewSRS(cs)
	if err != nil {
		t.Fatalf("generate seed SRS: %v", err)
	}

	// Non-dev directory nested under a parent directory named "dev" must still
	// use the production reuse path and never overwrite existing SRS files.
	reuseDir := filepath.Join(t.TempDir(), "dev", "prod")
	if err := os.MkdirAll(reuseDir, 0755); err != nil {
		t.Fatal(err)
	}
	srsPath := filepath.Join(reuseDir, srsFile)
	lagrangePath := filepath.Join(reuseDir, srsLagrangeFile)
	if err := writeSRSFile(srsPath, seedSRS); err != nil {
		t.Fatal(err)
	}
	if err := writeSRSFile(lagrangePath, seedLagrange); err != nil {
		t.Fatal(err)
	}
	origSRSBytes, err := os.ReadFile(srsPath)
	if err != nil {
		t.Fatal(err)
	}
	origLagrangeBytes, err := os.ReadFile(lagrangePath)
	if err != nil {
		t.Fatal(err)
	}

	downloaded := false
	loadedSRS, loadedLagrange, err := loadOrCreatePlonkSRS(reuseDir, cs, func(string) error {
		downloaded = true
		return nil
	})
	if err != nil {
		t.Fatalf("reuse existing SRS failed: %v", err)
	}
	if downloaded {
		t.Fatal("downloadSRS must not run when srs.bin already exists")
	}
	afterSRSBytes, err := os.ReadFile(srsPath)
	if err != nil {
		t.Fatal(err)
	}
	afterLagrangeBytes, err := os.ReadFile(lagrangePath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(origSRSBytes, afterSRSBytes) {
		t.Fatal("srs.bin was modified on reuse path")
	}
	if !bytes.Equal(origLagrangeBytes, afterLagrangeBytes) {
		t.Fatal("srs_lagrange.bin was truncated or modified on reuse path")
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup with reused SRS failed: %v", err)
	}

	// Existing srs.bin with missing srs_lagrange.bin derives Lagrange without re-downloading.
	if err := os.Remove(lagrangePath); err != nil {
		t.Fatal(err)
	}
	loadedSRS, loadedLagrange, err = loadOrCreatePlonkSRS(reuseDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin already exists")
		return nil
	})
	if err != nil {
		t.Fatalf("derive missing Lagrange SRS failed: %v", err)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup with derived Lagrange SRS failed: %v", err)
	}
	if info, err := os.Stat(lagrangePath); err != nil || info.Size() == 0 {
		t.Fatalf("expected regenerated srs_lagrange.bin, stat err=%v", err)
	}

	// Corrupt existing srs_lagrange.bin returns an error without truncating it.
	corrupt := []byte("corrupt-lagrange-data")
	if err := os.WriteFile(lagrangePath, corrupt, 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadOrCreatePlonkSRS(reuseDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin already exists")
		return nil
	}); err == nil {
		t.Fatal("expected error reading corrupt srs_lagrange.bin")
	}
	gotCorrupt, err := os.ReadFile(lagrangePath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotCorrupt, corrupt) {
		t.Fatal("corrupt srs_lagrange.bin should not be overwritten or truncated on read error")
	}

	// Dev basename generates unsafe SRS and writes both files without downloading.
	devDir := filepath.Join(t.TempDir(), "dev")
	if err := os.MkdirAll(devDir, 0755); err != nil {
		t.Fatal(err)
	}
	loadedSRS, loadedLagrange, err = loadOrCreatePlonkSRS(devDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run in dev mode")
		return nil
	})
	if err != nil {
		t.Fatalf("dev path failed: %v", err)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup on dev path failed: %v", err)
	}
}

func TestLoadOrCreatePlonkSRSExactPowerOfTwoDomain(t *testing.T) {
	// Find a small Rounds count whose sizeSystem = nbPublic + nbConstraints is an exact power of two.
	var cs constraint.ConstraintSystem
	for rounds := 1; rounds <= 32; rounds++ {
		compiled, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &plonkSRSTestCircuit{Rounds: rounds})
		if err != nil {
			t.Fatalf("compile rounds=%d: %v", rounds, err)
		}
		sizeSystem := compiled.GetNbPublicVariables() + compiled.GetNbConstraints()
		if sizeSystem >= 4 && (sizeSystem&(sizeSystem-1)) == 0 {
			cs = compiled
			break
		}
	}
	if cs == nil {
		t.Fatal("failed to construct an exact power-of-two SCS fixture")
	}

	seedSRS, _, err := unsafekzg.NewSRS(cs)
	if err != nil {
		t.Fatalf("generate seed SRS: %v", err)
	}

	// Missing-Lagrange recovery on exact power-of-two domain must match gnark's domain cardinality.
	recoverDir := filepath.Join(t.TempDir(), "pow2-recover")
	if err := os.MkdirAll(recoverDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeSRSFile(filepath.Join(recoverDir, srsFile), seedSRS); err != nil {
		t.Fatal(err)
	}
	loadedSRS, loadedLagrange, err := loadOrCreatePlonkSRS(recoverDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin already exists")
		return nil
	})
	if err != nil {
		t.Fatalf("missing-Lagrange recovery failed on exact power-of-two domain: %v", err)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup failed after exact power-of-two Lagrange recovery: %v", err)
	}

	// Fresh download on exact power-of-two domain must also succeed.
	freshDir := filepath.Join(t.TempDir(), "pow2-fresh")
	if err := os.MkdirAll(freshDir, 0755); err != nil {
		t.Fatal(err)
	}
	loadedSRS, loadedLagrange, err = loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		return writeSRSFile(dst, seedSRS)
	})
	if err != nil {
		t.Fatalf("fresh download failed on exact power-of-two domain: %v", err)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup failed after exact power-of-two fresh download: %v", err)
	}
}

func TestLoadOrCreatePlonkSRSInterruptedDownloadAllowsCleanRetry(t *testing.T) {
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &plonkSRSTestCircuit{Rounds: 1})
	if err != nil {
		t.Fatalf("compile circuit: %v", err)
	}
	seedSRS, _, err := unsafekzg.NewSRS(cs)
	if err != nil {
		t.Fatalf("generate seed SRS: %v", err)
	}

	freshDir := filepath.Join(t.TempDir(), "retry-fresh")
	if err := os.MkdirAll(freshDir, 0755); err != nil {
		t.Fatal(err)
	}

	// Attempt 1: download writes partial bytes and returns an error.
	if _, _, err := loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		_ = os.WriteFile(dst, []byte("partial-srs"), 0600)
		return errors.New("interrupted network write")
	}); err == nil {
		t.Fatal("expected error from interrupted download")
	}
	if _, err := os.Stat(filepath.Join(freshDir, srsFile)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("srs.bin must not exist after interrupted download, stat err=%v", err)
	}

	var fullSRSBuf bytes.Buffer
	if _, err := seedSRS.WriteTo(&fullSRSBuf); err != nil {
		t.Fatal(err)
	}
	truncatedValidSRS := fullSRSBuf.Bytes()[:fullSRSBuf.Len()/2]

	// Attempt 2: download writes garbage header bytes without returning an error.
	if _, _, err := loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		return os.WriteFile(dst, []byte("truncated-srs"), 0600)
	}); err == nil {
		t.Fatal("expected decode error from garbage download")
	}
	if _, err := os.Stat(filepath.Join(freshDir, srsFile)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("srs.bin must not exist after garbage download, stat err=%v", err)
	}

	// Attempt 3: download writes a mid-stream truncated valid SRS without returning an error.
	if _, _, err := loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		return os.WriteFile(dst, truncatedValidSRS, 0600)
	}); err == nil {
		t.Fatal("expected EOF error from mid-stream truncated SRS")
	}
	if _, err := os.Stat(filepath.Join(freshDir, srsFile)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("srs.bin must not exist after truncated SRS download, stat err=%v", err)
	}
	entries, err := os.ReadDir(freshDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected no leftover temporary files after failed downloads, found %d", len(entries))
	}

	// Attempt 4: clean retry downloads full SRS and succeeds.
	downloadCalls := 0
	loadedSRS, loadedLagrange, err := loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		downloadCalls++
		return writeSRSFile(dst, seedSRS)
	})
	if err != nil {
		t.Fatalf("retry after interrupted downloads failed: %v", err)
	}
	if downloadCalls != 1 {
		t.Fatalf("expected 1 retry download call, got %d", downloadCalls)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup on retry failed: %v", err)
	}
}

func TestLoadOrCreatePlonkSRSRejectsUndersizedCanonicalSRSBeforePublishing(t *testing.T) {
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &plonkSRSTestCircuit{Rounds: 1})
	if err != nil {
		t.Fatalf("compile circuit: %v", err)
	}
	sizeCanonical, sizeLagrange := plonk.SRSSize(cs)
	if sizeLagrange != 4 || sizeCanonical != 7 {
		t.Fatalf("expected 4-point domain needing 7 canonical points, got lagrange=%d canonical=%d", sizeLagrange, sizeCanonical)
	}

	tooSmallSRS, err := kzg_bn254.NewSRS(uint64(sizeCanonical-1), big.NewInt(42))
	if err != nil {
		t.Fatalf("generate undersized SRS: %v", err)
	}
	exactSRS, err := kzg_bn254.NewSRS(uint64(sizeCanonical), big.NewInt(42))
	if err != nil {
		t.Fatalf("generate valid SRS: %v", err)
	}

	dir := filepath.Join(t.TempDir(), "undersized")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}

	// Attempt 1: 6-point canonical SRS satisfies Lagrange (4) but not PLONK (7).
	// It must be rejected before publishing srs.bin so a retry can succeed.
	_, _, err = loadOrCreatePlonkSRS(dir, cs, func(dst string) error {
		return writeSRSFile(dst, tooSmallSRS)
	})
	if err == nil || !strings.Contains(err.Error(), "need 7") {
		t.Fatalf("expected undersized canonical SRS error mentioning need 7, got: %v", err)
	}
	if _, statErr := os.Stat(filepath.Join(dir, srsFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("srs.bin must not be published for undersized canonical SRS, stat err=%v", statErr)
	}
	if _, statErr := os.Stat(filepath.Join(dir, srsLagrangeFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("srs_lagrange.bin must not be published for undersized canonical SRS, stat err=%v", statErr)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected no leftover files after undersized download rejection, found %d", len(entries))
	}

	// Attempt 2: clean retry with 7 canonical points publishes and passes plonk.Setup.
	loadedSRS, loadedLagrange, err := loadOrCreatePlonkSRS(dir, cs, func(dst string) error {
		return writeSRSFile(dst, exactSRS)
	})
	if err != nil {
		t.Fatalf("retry with 7-point canonical SRS failed: %v", err)
	}
	if _, _, err := plonk.Setup(cs, loadedSRS, loadedLagrange); err != nil {
		t.Fatalf("plonk.Setup failed after retry: %v", err)
	}

	// Pre-existing undersized srs.bin on reuse path is also rejected without creating srs_lagrange.bin.
	reuseDir := filepath.Join(t.TempDir(), "reuse-undersized")
	if err := os.MkdirAll(reuseDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeSRSFile(filepath.Join(reuseDir, srsFile), tooSmallSRS); err != nil {
		t.Fatal(err)
	}
	_, _, err = loadOrCreatePlonkSRS(reuseDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin exists")
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "need 7") {
		t.Fatalf("expected undersized reuse error mentioning need 7, got: %v", err)
	}
	if _, statErr := os.Stat(filepath.Join(reuseDir, srsLagrangeFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("srs_lagrange.bin must not be created for undersized reused srs.bin, stat err=%v", statErr)
	}
}

func TestLoadOrCreatePlonkSRSRejectsMissingVerifyingKeyPairingTables(t *testing.T) {
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &plonkSRSTestCircuit{Rounds: 1})
	if err != nil {
		t.Fatalf("compile circuit: %v", err)
	}
	sizeCanonical, _ := plonk.SRSSize(cs)
	validSRS, err := kzg_bn254.NewSRS(uint64(sizeCanonical), big.NewInt(99))
	if err != nil {
		t.Fatalf("NewSRS: %v", err)
	}

	// Simulate a legacy srs.bin with valid G1/G2 points but zeroed Vk.Lines
	// pairing tables.
	legacySRS := &kzg_bn254.SRS{
		Pk: validSRS.Pk,
		Vk: kzg_bn254.VerifyingKey{
			G1: validSRS.Vk.G1,
			G2: validSRS.Vk.G2,
		},
	}

	// 1. Reuse path must reject a legacy srs.bin with a clear regeneration error
	//    and leave srs_lagrange.bin uncreated.
	reuseDir := filepath.Join(t.TempDir(), "legacy-reuse")
	if err := os.MkdirAll(reuseDir, 0755); err != nil {
		t.Fatal(err)
	}
	srsPath := filepath.Join(reuseDir, srsFile)
	if err := writeSRSFile(srsPath, legacySRS); err != nil {
		t.Fatal(err)
	}
	origBytes, err := os.ReadFile(srsPath)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = loadOrCreatePlonkSRS(reuseDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin exists")
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "pairing tables") || !strings.Contains(err.Error(), "regenerate") {
		t.Fatalf("expected pairing table regeneration error on legacy srs.bin reuse, got: %v", err)
	}
	afterBytes, err := os.ReadFile(srsPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(origBytes, afterBytes) {
		t.Fatal("legacy srs.bin should not be modified on rejection")
	}
	if _, statErr := os.Stat(filepath.Join(reuseDir, srsLagrangeFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("srs_lagrange.bin must not be created from legacy srs.bin, stat err=%v", statErr)
	}

	// 2. Reuse path must also reject a valid srs.bin paired with a legacy srs_lagrange.bin.
	lagrangeDir := filepath.Join(t.TempDir(), "legacy-lagrange")
	if err := os.MkdirAll(lagrangeDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeSRSFile(filepath.Join(lagrangeDir, srsFile), validSRS); err != nil {
		t.Fatal(err)
	}
	_, seedLagrange, err := unsafekzg.NewSRS(cs)
	if err != nil {
		t.Fatal(err)
	}
	bnLagrange := seedLagrange.(*kzg_bn254.SRS)
	legacyLagrange := &kzg_bn254.SRS{
		Pk: bnLagrange.Pk,
		Vk: kzg_bn254.VerifyingKey{
			G1: bnLagrange.Vk.G1,
			G2: bnLagrange.Vk.G2,
		},
	}
	if err := writeSRSFile(filepath.Join(lagrangeDir, srsLagrangeFile), legacyLagrange); err != nil {
		t.Fatal(err)
	}
	_, _, err = loadOrCreatePlonkSRS(lagrangeDir, cs, func(string) error {
		t.Fatal("downloadSRS must not run when srs.bin exists")
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "pairing tables") || !strings.Contains(err.Error(), "regenerate") {
		t.Fatalf("expected pairing table regeneration error on legacy srs_lagrange.bin, got: %v", err)
	}

	// 3. Fresh download producing zeroed Vk.Lines must be rejected before publishing srs.bin.
	freshDir := filepath.Join(t.TempDir(), "legacy-fresh")
	if err := os.MkdirAll(freshDir, 0755); err != nil {
		t.Fatal(err)
	}
	_, _, err = loadOrCreatePlonkSRS(freshDir, cs, func(dst string) error {
		return writeSRSFile(dst, legacySRS)
	})
	if err == nil || !strings.Contains(err.Error(), "pairing tables") {
		t.Fatalf("expected pairing table error on legacy fresh download, got: %v", err)
	}
	if _, statErr := os.Stat(filepath.Join(freshDir, srsFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("srs.bin must not be published when downloaded Vk.Lines are invalid, stat err=%v", statErr)
	}
}
