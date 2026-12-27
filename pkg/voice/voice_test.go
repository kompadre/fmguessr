package voice

import (
	"encoding/base64"
	"math/rand"
	"testing"
)

func TestKey(t *testing.T) {
	var v [Size]byte
	rng := rand.New(rand.NewSource(1))
	for i := range v {
		v[i] = byte(rng.Intn(128)) & used[i]
	}
	key := Key(v)
	if len(key) != 16 {
		t.Fatalf("key %q", key)
	}
	for i := range v {
		for bit := range 8 {
			other := v
			other[i] ^= 1 << bit
			same := used[i]&(1<<bit) == 0 || i >= transpose // unused, transpose or name
			if (Key(other) == key) != same {
				t.Errorf("byte %d, bit %d: same key: %v, want %v", i, bit, !same, same)
			}
		}
	}
}

func TestDecode(t *testing.T) {
	var v [Size]byte
	v[5] = 99
	text := base64.StdEncoding.EncodeToString(v[:])
	for _, good := range []string{text, text[:len(text)-1], " " + text[:20] + "\n\t" + text[20:] + " "} {
		if got, ok := Decode(good); !ok || got != v {
			t.Errorf("%q: %v", good, ok)
		}
	}
	for _, bad := range []string{"", "AAAA", text[4:], text + "AAAA", "é" + text[2:], text[:len(text)-2] + "!="} {
		if _, ok := Decode(bad); ok {
			t.Errorf("%q is no voice", bad)
		}
	}
}
