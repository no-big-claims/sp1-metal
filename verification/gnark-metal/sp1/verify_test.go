package sp1

import (
	"bytes"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/plonk"
)

func TestVerifyPlonkRejectsMalformedVerifyingKey(t *testing.T) {
	var proofBuf bytes.Buffer
	if _, err := plonk.NewProof(ecc.BN254).WriteTo(&proofBuf); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, plonkVkPath), []byte("truncated-vk"), 0600); err != nil {
		t.Fatal(err)
	}
	err := VerifyPlonk(dir, hex.EncodeToString(proofBuf.Bytes()), "0", "0", "0", "0", "0")
	if err == nil || !strings.Contains(err.Error(), "failed to read plonk verifying key") {
		t.Fatalf("expected plonk verifying key decode error, got: %v", err)
	}
}
