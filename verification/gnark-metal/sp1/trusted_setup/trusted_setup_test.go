package trusted_setup

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math/big"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fp"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	kzg_bn254 "github.com/consensys/gnark-crypto/ecc/bn254/kzg"
	"github.com/consensys/gnark-ignition-verifier/ignition"
	"golang.org/x/crypto/blake2b"
)

func writeIgnitionFp(buf *bytes.Buffer, e fp.Element) {
	bits := e.Bits()
	for i := 0; i < 4; i++ {
		_ = binary.Write(buf, binary.BigEndian, bits[i])
	}
}

func makeIgnitionTranscript(t *testing.T, srs *kzg_bn254.SRS) []byte {
	t.Helper()
	_, _, _, g2gen := bn254.Generators()
	n := uint32(len(srs.Pk.G1))

	var buf bytes.Buffer
	header := [7]uint32{
		0, // TranscriptNumber
		1, // TotalTranscripts
		n, // TotalG1Points
		2, // TotalG2Points
		n, // NumG1Points
		2, // NumG2Points
		0, // StartFrom
	}
	for _, word := range header {
		_ = binary.Write(&buf, binary.BigEndian, word)
	}
	for _, pt := range srs.Pk.G1 {
		writeIgnitionFp(&buf, pt.X)
		writeIgnitionFp(&buf, pt.Y)
	}
	// G2[0] = [alpha]G2, G2[1] = g2gen (satisfies Follows when G1[0] == G1).
	for _, g2 := range [2]bn254.G2Affine{srs.Vk.G2[1], g2gen} {
		writeIgnitionFp(&buf, g2.X.A0)
		writeIgnitionFp(&buf, g2.X.A1)
		writeIgnitionFp(&buf, g2.Y.A0)
		writeIgnitionFp(&buf, g2.Y.A1)
	}
	sum := blake2b.Sum512(buf.Bytes())
	buf.Write(sum[:])
	return buf.Bytes()
}

func TestBuildSRSFromContributionPrecomputesVerifyingKeyLines(t *testing.T) {
	ref, err := kzg_bn254.NewSRS(64, big.NewInt(1337))
	if err != nil {
		t.Fatalf("NewSRS: %v", err)
	}

	imported, err := buildSRSFromContribution(ref.Pk.G1, ref.Vk.G2[1])
	if err != nil {
		t.Fatalf("buildSRSFromContribution: %v", err)
	}

	var encoded bytes.Buffer
	if _, err := imported.WriteTo(&encoded); err != nil {
		t.Fatalf("WriteTo: %v", err)
	}
	var reloaded kzg_bn254.SRS
	if _, err := reloaded.ReadFrom(bytes.NewReader(encoded.Bytes())); err != nil {
		t.Fatalf("ReadFrom: %v", err)
	}

	if !reloaded.Vk.G1.Equal(&ref.Vk.G1) {
		t.Fatal("reloaded Vk.G1 does not match reference")
	}
	if reloaded.Vk.G2 != ref.Vk.G2 {
		t.Fatal("reloaded Vk.G2 does not match reference")
	}
	if reloaded.Vk.Lines != ref.Vk.Lines {
		t.Fatal("reloaded Vk.Lines pairing tables do not match reference")
	}
	if err := sanityCheck(&reloaded); err != nil {
		t.Fatalf("sanityCheck failed on reloaded SRS: %v", err)
	}

	// Confirm pairing verification actually rejects a tampered opening proof.
	f := randomPolynomial(8)
	digest, err := kzg_bn254.Commit(f, reloaded.Pk)
	if err != nil {
		t.Fatal(err)
	}
	var point fr.Element
	point.SetUint64(99)
	proof, err := kzg_bn254.Open(f, point, reloaded.Pk)
	if err != nil {
		t.Fatal(err)
	}
	if err := kzg_bn254.Verify(&digest, &proof, point, reloaded.Vk); err != nil {
		t.Fatalf("valid opening proof rejected: %v", err)
	}
	var one fr.Element
	one.SetOne()
	proof.ClaimedValue.Add(&proof.ClaimedValue, &one)
	if err := kzg_bn254.Verify(&digest, &proof, point, reloaded.Vk); err == nil {
		t.Fatal("tampered opening proof unexpectedly verified")
	}
}

func TestDownloadAndSaveAztecIgnitionSrsRetriesAfterInterruptedManifest(t *testing.T) {
	srs0, err := kzg_bn254.NewSRS(64, big.NewInt(17))
	if err != nil {
		t.Fatal(err)
	}
	srs1, err := kzg_bn254.NewSRS(64, big.NewInt(29))
	if err != nil {
		t.Fatal(err)
	}
	t0 := makeIgnitionTranscript(t, srs0)
	t1 := makeIgnitionTranscript(t, srs1)

	manifestPayload, err := json.Marshal(ignition.Manifest{
		Name:                "TEST_CEREMONY",
		NumG1Points:         64,
		NumG2Points:         2,
		PointsPerTranscript: 64,
		Participants: []ignition.Participant{
			{Address: "0x01", Position: 0},
			{Address: "0x02", Position: 1},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var manifestReqs atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/TEST_CEREMONY/manifest.json":
			if manifestReqs.Add(1) == 1 {
				// Simulate an interrupted manifest response on attempt 1.
				_, _ = w.Write(manifestPayload[:len(manifestPayload)/2])
				return
			}
			_, _ = w.Write(manifestPayload)
		case "/TEST_CEREMONY/000_0x01/transcript00.dat":
			_, _ = w.Write(t0)
		case "/TEST_CEREMONY/001_0x02/transcript00.dat":
			_, _ = w.Write(t1)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	workDir := t.TempDir()
	t.Chdir(workDir)
	outPath := filepath.Join(workDir, "srs.bin")

	// Attempt 1: interrupted manifest must fail cleanly without creating ./data or srs.bin.
	if err := downloadAndSaveAztecIgnitionSrs(srv.URL, "TEST_CEREMONY", 0, outPath); err == nil {
		t.Fatal("expected error on interrupted manifest")
	}
	if _, err := os.Stat(outPath); !os.IsNotExist(err) {
		t.Fatalf("srs.bin must not exist after failed manifest download, stat err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(workDir, "data")); !os.IsNotExist(err) {
		t.Fatalf("./data cache must not be created after failed manifest download, stat err=%v", err)
	}

	// Attempt 2: retry must contact the server again and complete cleanly.
	if err := downloadAndSaveAztecIgnitionSrs(srv.URL, "TEST_CEREMONY", 0, outPath); err != nil {
		t.Fatalf("retry after interrupted manifest failed: %v", err)
	}
	if got := manifestReqs.Load(); got != 2 {
		t.Fatalf("expected retry to fetch manifest from server (2 requests), got %d", got)
	}
	if _, err := os.Stat(filepath.Join(workDir, "data")); !os.IsNotExist(err) {
		t.Fatalf("./data cache must not be created on disk, stat err=%v", err)
	}

	f, err := os.Open(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var loaded kzg_bn254.SRS
	if _, err := loaded.ReadFrom(f); err != nil {
		t.Fatalf("read saved SRS: %v", err)
	}
	if !loaded.Vk.G1.Equal(&srs1.Vk.G1) || loaded.Vk.G2 != srs1.Vk.G2 || loaded.Vk.Lines != srs1.Vk.Lines {
		t.Fatal("downloaded SRS verifying key or pairing tables do not match reference")
	}
}
