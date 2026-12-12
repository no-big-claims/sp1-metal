package sp1

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

//go:embed groth16-v6.1.0.sha256
var groth16Pins string

// Hash before deserializing and consume the same open file, even if its path
// is replaced after validation. The installed CLI uses the same pins.
func openGroth16Artifact(dir, name string) (*os.File, error) {
	var expected string
	for _, line := range strings.Split(groth16Pins, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 2 && fields[1] == name {
			expected = fields[0]
			break
		}
	}
	if expected == "" || name == "archive" {
		return nil, fmt.Errorf("unpinned Groth16 artifact %s", name)
	}
	path := filepath.Join(dir, name)
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		f.Close()
		return nil, fmt.Errorf("invalid Groth16 file %s", name)
	}
	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		f.Close()
		return nil, err
	}
	if fmt.Sprintf("%x", h.Sum(nil)) != expected {
		f.Close()
		return nil, fmt.Errorf("Groth16 SHA-256 mismatch: %s", name)
	}
	if _, err = f.Seek(0, io.SeekStart); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}
