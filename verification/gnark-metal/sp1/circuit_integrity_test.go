package sp1

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRejectModifiedGroth16Artifact(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{groth16CircuitPath, groth16PkPath, groth16VkPath} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("corrupt"), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := openGroth16Artifact(dir, name); err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
			t.Fatalf("bad verification result for %s: %v", name, err)
		}
	}
}
