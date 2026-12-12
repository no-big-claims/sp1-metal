package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"strings"
	"testing"

	"github.com/succinctlabs/sp1-recursion-gnark/sp1"
)

func TestSerializeProofBn254(t *testing.T) {
	proof := sp1.Proof{
		PublicInputs: [5]string{"1", "2", "3", "4", "5"},
		EncodedProof: "deadbeef",
		RawProof:     "cafebabe",
	}
	encoded := serializeProofBn254(1, proof)
	r := bytes.NewReader(encoded)
	var variant uint32
	if err := binary.Read(r, binary.LittleEndian, &variant); err != nil || variant != 1 {
		t.Fatalf("unexpected variant=%d err=%v", variant, err)
	}
	readStr := func() string {
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, n)
		if _, err := r.Read(buf); err != nil {
			t.Fatal(err)
		}
		return string(buf)
	}
	for i, want := range proof.PublicInputs {
		if got := readStr(); got != want {
			t.Fatalf("public input %d: got %q want %q", i, got, want)
		}
	}
	if got := readStr(); got != "deadbeef" {
		t.Fatalf("encoded proof: got %q", got)
	}
	if got := readStr(); got != "cafebabe" {
		t.Fatalf("raw proof: got %q", got)
	}
	var vkHash [32]byte
	if n, err := r.Read(vkHash[:]); err != nil || n != 32 || r.Len() != 0 {
		t.Fatalf("unexpected trailing bytes: n=%d rem=%d err=%v", n, r.Len(), err)
	}
}

func TestBuildRejectsGroth16(t *testing.T) {
	dir := t.TempDir()
	err := runBuild([]string{"--system", "groth16", dir})
	if err == nil {
		t.Fatalf("expected build --system groth16 to fail")
	}
	if !strings.Contains(err.Error(), "install-circuit-artifacts") {
		t.Fatalf("expected install-circuit-artifacts guidance, got: %v", err)
	}
	entries, readErr := os.ReadDir(dir)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if len(entries) != 0 {
		t.Fatalf("expected no generated files in %s, found %d", dir, len(entries))
	}
}
