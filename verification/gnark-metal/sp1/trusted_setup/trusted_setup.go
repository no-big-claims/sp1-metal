package trusted_setup

import (
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	kzg_bn254 "github.com/consensys/gnark-crypto/ecc/bn254/kzg"
	"github.com/consensys/gnark-crypto/kzg"
	"github.com/consensys/gnark-ignition-verifier/ignition"
	"github.com/consensys/gnark/constraint"
)

func sanityCheck(srs *kzg_bn254.SRS) error {
	// we can now use the SRS to verify a proof
	// create a polynomial
	f := randomPolynomial(60)

	// commit the polynomial
	digest, err := kzg_bn254.Commit(f, srs.Pk)
	if err != nil {
		return fmt.Errorf("kzg commit: %w", err)
	}

	// compute opening proof at a random point
	var point fr.Element
	point.SetString("4321")
	proof, err := kzg_bn254.Open(f, point, srs.Pk)
	if err != nil {
		return fmt.Errorf("kzg open: %w", err)
	}

	// verify the claimed value
	expected := eval(f, point)
	if !proof.ClaimedValue.Equal(&expected) {
		return fmt.Errorf("inconsistent claimed value")
	}

	// verify correct proof
	if err := kzg_bn254.Verify(&digest, &proof, point, srs.Vk); err != nil {
		return fmt.Errorf("kzg verify: %w", err)
	}
	return nil
}

func randomPolynomial(size int) []fr.Element {
	f := make([]fr.Element, size)
	for i := 0; i < size; i++ {
		f[i].SetRandom()
	}
	return f
}

// eval returns p(point) where p is interpreted as a polynomial
// ∑_{i<len(p)}p[i]Xⁱ
func eval(p []fr.Element, point fr.Element) fr.Element {
	var res fr.Element
	n := len(p)
	res.Set(&p[n-1])
	for i := n - 2; i >= 0; i-- {
		res.Mul(&res, &point).Add(&res, &p[i])
	}
	return res
}

func buildSRSFromContribution(g1 []bn254.G1Affine, g2Alpha bn254.G2Affine) (kzg_bn254.SRS, error) {
	if len(g1) == 0 {
		return kzg_bn254.SRS{}, fmt.Errorf("empty G1 contribution")
	}
	_, _, _, g2gen := bn254.Generators()
	srs := kzg_bn254.SRS{
		Pk: kzg_bn254.ProvingKey{
			G1: g1,
		},
		Vk: kzg_bn254.VerifyingKey{
			G1: g1[0],
			G2: [2]bn254.G2Affine{
				g2gen,
				g2Alpha,
			},
		},
	}
	srs.Vk.Lines[0] = bn254.PrecomputeLines(srs.Vk.G2[0])
	srs.Vk.Lines[1] = bn254.PrecomputeLines(srs.Vk.G2[1])
	return srs, nil
}

func downloadAndSaveAztecIgnitionSrs(baseURL, ceremony string, startIdx int, fileName string) error {
	config := ignition.Config{
		BaseURL:  baseURL,
		Ceremony: ceremony,
		// Leave CacheDir empty so gnark-ignition-verifier never persists
		// partial files that would break subsequent retries.
		CacheDir: "",
	}

	log.Println("fetch manifest")

	manifest, err := ignition.NewManifest(config)
	if err != nil {
		return fmt.Errorf("fetching manifest: %w", err)
	}
	if manifest.NumG1Points <= 0 {
		return fmt.Errorf("invalid manifest numG1Points: %d", manifest.NumG1Points)
	}
	if startIdx < 0 || startIdx+1 >= len(manifest.Participants) {
		return fmt.Errorf("invalid startIdx %d for %d participants", startIdx, len(manifest.Participants))
	}

	current, next := ignition.NewContribution(manifest.NumG1Points), ignition.NewContribution(manifest.NumG1Points)

	if err := current.Get(manifest.Participants[startIdx], config); err != nil {
		return fmt.Errorf("fetching contribution %d: %w", startIdx, err)
	}
	if err := next.Get(manifest.Participants[startIdx+1], config); err != nil {
		return fmt.Errorf("fetching contribution %d: %w", startIdx+1, err)
	}
	if !next.Follows(&current) {
		return fmt.Errorf("contribution %d does not follow contribution %d", startIdx+1, startIdx)
	}

	for i := startIdx + 2; i < len(manifest.Participants); i++ {
		log.Println("processing contribution ", i+1)
		current, next = next, current
		if err := next.Get(manifest.Participants[i], config); err != nil {
			return fmt.Errorf("fetching contribution %d: %w", i+1, err)
		}
		if !next.Follows(&current) {
			return fmt.Errorf("contribution %d does not follow contribution %d", i+1, i)
		}
	}

	log.Println("success ✅: all contributions are valid")

	// Use the last contribution to build a KZG SRS for BN254 with precomputed pairing lines.
	srs, err := buildSRSFromContribution(next.G1, next.G2[0])
	if err != nil {
		return err
	}

	// sanity check
	if err := sanityCheck(&srs); err != nil {
		return fmt.Errorf("kzg sanity check failed: %w", err)
	}
	log.Println("success ✅: kzg sanity check with SRS")

	fSRS, err := os.CreateTemp(filepath.Dir(fileName), ".srs-*.tmp")
	if err != nil {
		return fmt.Errorf("creating srs temp file: %w", err)
	}
	tmpName := fSRS.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := srs.WriteTo(fSRS); err != nil {
		_ = fSRS.Close()
		return fmt.Errorf("writing srs file: %w", err)
	}
	if err := fSRS.Close(); err != nil {
		return fmt.Errorf("closing srs file: %w", err)
	}
	if err := os.Rename(tmpName, fileName); err != nil {
		return fmt.Errorf("publishing srs file: %w", err)
	}
	cleanup = false
	return nil
}

func DownloadAndSaveAztecIgnitionSrsE(startIdx int, fileName string) error {
	return downloadAndSaveAztecIgnitionSrs(
		"https://aztec-ignition.s3.amazonaws.com/",
		"MAIN IGNITION",
		startIdx,
		fileName,
	)
}

func DownloadAndSaveAztecIgnitionSrs(startIdx int, fileName string) {
	if err := DownloadAndSaveAztecIgnitionSrsE(startIdx, fileName); err != nil {
		log.Fatal(err)
	}
}

func ToLagrangeE(scs constraint.ConstraintSystem, canonicalSRS kzg.SRS) (kzg.SRS, error) {
	switch srs := canonicalSRS.(type) {
	case *kzg_bn254.SRS:
		sizeSystem := scs.GetNbPublicVariables() + scs.GetNbConstraints()
		nextPowerTwo := ecc.NextPowerOfTwo(uint64(sizeSystem))
		if nextPowerTwo > uint64(len(srs.Pk.G1)) {
			return nil, fmt.Errorf("kzg srs is too small for Lagrange conversion: got %d, need %d", len(srs.Pk.G1), nextPowerTwo)
		}
		newSRS := &kzg_bn254.SRS{Vk: srs.Vk}
		var err error
		newSRS.Pk.G1, err = kzg_bn254.ToLagrangeG1(srs.Pk.G1[:nextPowerTwo])
		if err != nil {
			return nil, err
		}
		return newSRS, nil
	default:
		return nil, fmt.Errorf("unrecognized curve")
	}
}

func ToLagrange(scs constraint.ConstraintSystem, canonicalSRS kzg.SRS) kzg.SRS {
	lagrangeSRS, err := ToLagrangeE(scs, canonicalSRS)
	if err != nil {
		panic(err)
	}
	return lagrangeSRS
}
