package match

import (
	"math"
	"slices"
	"testing"
	"time"
)

// tremoloSwing renders a sine with the given LFO amplitude settings and returns how far its level
// moves, in dB, relative to the same sine without tremolo.
func tremoloSwing(depth, sensitivity uint8) float64 {
	render := func(depth uint8) []float64 {
		c := SineBase()
		c.RawBase[112], c.RawBase[113] = 35, 0    // LFO speed, delay
		c.RawBase[114], c.RawBase[115] = 0, depth // pitch depth, amplitude depth
		c.RawBase[116] = 4 << 1                   // sine LFO
		for op := 0; op < 6; op++ {
			c.RawBase[op*17+13] = c.RawBase[op*17+13]&^3 | sensitivity
		}
		return RenderCandidate(c, 60, time.Second)
	}
	plain, wobbly := render(0), render(depth)
	lo, hi := math.Inf(1), math.Inf(-1)
	const win = RenderSampleRate / 100
	for i := 0; i+win <= RenderSampleRate; i += win {
		db := 20 * math.Log10(math.Max(CalcRMS(wobbly[i:i+win]), 1e-5)/CalcRMS(plain[i:i+win]))
		lo, hi = math.Min(lo, db), math.Max(hi, db)
	}
	return hi - lo
}

func TestTremolo(t *testing.T) {
	if d := tremoloSwing(99, 0); d != 0 {
		t.Errorf("insensitive operators swing %.1f dB", d)
	}
	prev := 0.0
	for sens := uint8(1); sens <= 3; sens++ {
		d := tremoloSwing(99, sens)
		t.Logf("full depth, sensitivity %d: %.1f dB", sens, d)
		if d < prev+1 {
			t.Errorf("sensitivity %d swings %.1f dB, barely more than %.1f dB", sens, d, prev)
		}
		prev = d
	}
	if a, b := tremoloSwing(40, 3), tremoloSwing(80, 3); a <= 0.5 || b <= a {
		t.Errorf("swing should grow with depth: 40 gives %.1f dB, 80 gives %.1f dB", a, b)
	}
}

func TestNoTremoloLeavesSoundAlone(t *testing.T) {
	a, b := DecodeVoicePatch(epiano), DecodeVoicePatch(epiano)
	for op := 0; op < 6; op++ {
		b.RawBase[op*17+13] |= 3
	}
	if !slices.Equal(RenderCandidate(a, 60, time.Second), RenderCandidate(b, 60, time.Second)) {
		t.Error("sensitivity without LFO amplitude depth changed the sound")
	}
}
