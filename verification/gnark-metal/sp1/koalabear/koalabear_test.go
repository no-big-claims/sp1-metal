package koalabear

import (
	"math/big"
	"math/rand"
	"testing"
)

const kbP uint64 = 0x7f000001

func mulExt4(a, b [4]uint64) [4]uint64 {
	var out [4]uint64
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			prod := (a[i] * b[j]) % kbP
			idx := i + j
			if idx >= 4 {
				idx -= 4
				prod = (prod * 3) % kbP
			}
			out[idx] = (out[idx] + prod) % kbP
		}
	}
	return out
}

func modP(v *big.Int) uint64 {
	return new(big.Int).Mod(v, modulus).Uint64()
}

func TestInvFHint(t *testing.T) {
	cases := []*big.Int{
		big.NewInt(0),
		big.NewInt(1),
		big.NewInt(2),
		big.NewInt(int64(kbP - 1)),
		big.NewInt(int64(kbP)),
		big.NewInt(int64(kbP + 7)),
		big.NewInt(-1),
		big.NewInt(-42),
		new(big.Int).Mul(modulus, big.NewInt(3)),
	}
	rng := rand.New(rand.NewSource(0x4b42_0001))
	for i := 0; i < 200; i++ {
		cases = append(cases, big.NewInt(int64(rng.Uint32()%uint32(kbP))))
	}

	for _, x := range cases {
		res := []*big.Int{new(big.Int)}
		if err := InvFHint(nil, []*big.Int{x}, res); err != nil {
			t.Fatalf("InvFHint(%v) error: %v", x, err)
		}
		got := res[0].Uint64()
		if got >= kbP {
			t.Fatalf("InvFHint(%v) = %d >= p", x, got)
		}
		a := modP(x)
		if a == 0 {
			if got != 0 {
				t.Fatalf("InvFHint(%v) = %d, want 0", x, got)
			}
			continue
		}
		if prod := (a * got) % kbP; prod != 1 {
			t.Fatalf("InvFHint(%v) = %d, got product %d != 1", x, got, prod)
		}
	}
}

func TestInvEHint(t *testing.T) {
	cases := [][4]*big.Int{
		{big.NewInt(0), big.NewInt(0), big.NewInt(0), big.NewInt(0)},
		{big.NewInt(int64(kbP)), big.NewInt(0), big.NewInt(int64(2 * kbP)), big.NewInt(-int64(kbP))},
		{big.NewInt(1), big.NewInt(0), big.NewInt(0), big.NewInt(0)},
		{big.NewInt(0), big.NewInt(1), big.NewInt(0), big.NewInt(0)},
		{big.NewInt(0), big.NewInt(0), big.NewInt(1), big.NewInt(0)},
		{big.NewInt(0), big.NewInt(0), big.NewInt(0), big.NewInt(1)},
		{big.NewInt(int64(kbP - 1)), big.NewInt(int64(kbP + 5)), big.NewInt(-3), big.NewInt(17)},
	}
	rng := rand.New(rand.NewSource(0x4b42_0004))
	for i := 0; i < 200; i++ {
		cases = append(cases, [4]*big.Int{
			big.NewInt(int64(rng.Uint32() % uint32(kbP))),
			big.NewInt(int64(rng.Uint32() % uint32(kbP))),
			big.NewInt(int64(rng.Uint32() % uint32(kbP))),
			big.NewInt(int64(rng.Uint32() % uint32(kbP))),
		})
	}

	for _, tc := range cases {
		in := []*big.Int{tc[0], tc[1], tc[2], tc[3]}
		res := []*big.Int{new(big.Int), new(big.Int), new(big.Int), new(big.Int)}
		if err := InvEHint(nil, in, res); err != nil {
			t.Fatalf("InvEHint(%v) error: %v", tc, err)
		}
		var a, inv [4]uint64
		for i := 0; i < 4; i++ {
			a[i] = modP(tc[i])
			inv[i] = res[i].Uint64()
			if inv[i] >= kbP {
				t.Fatalf("InvEHint(%v)[%d] = %d >= p", tc, i, inv[i])
			}
		}
		if a == [4]uint64{0, 0, 0, 0} {
			if inv != [4]uint64{0, 0, 0, 0} {
				t.Fatalf("InvEHint(0) = %v, want zero", inv)
			}
			continue
		}
		if prod := mulExt4(a, inv); prod != [4]uint64{1, 0, 0, 0} {
			t.Fatalf("InvEHint(%v) = %v, product = %v != [1 0 0 0]", a, inv, prod)
		}
	}
}
