package match

import (
	"math"
	"testing"
)

// flutteringTone has upper partials that swell and fade while the fundamental stays.
func flutteringTone(rate, depth, phase float64) []float64 {
	out := make([]float64, 2*RenderSampleRate)
	for i := range out {
		at := float64(i) / RenderSampleRate
		moved := 1 + depth*math.Sin(2*math.Pi*(rate*at+phase))
		out[i] = 0.4 * math.Sin(2*math.Pi*440*at)
		for k := 5.0; k < 10; k++ {
			out[i] += 0.1 * moved * math.Sin(2*math.Pi*440*k*at)
		}
	}
	return NormalizeRMS(out)
}

func TestFlutterIgnoresTiming(t *testing.T) {
	bands := newSoundBands(69)
	of := func(rate, depth, phase float64) flutter {
		return bands.flutterOf(bands.spectra(flutteringTone(rate, depth, phase)))
	}
	target := of(5.5, 0.4, 0)
	late, still, strong, slow := target.difference(of(5.5, 0.4, 0.5)), target.difference(of(5.5, 0, 0)),
		target.difference(of(5.5, 0.95, 0.5)), target.difference(of(2.5, 0.4, 0.5))
	t.Logf("same at other moments %.3f, none %.3f, too strong %.3f, too slow %.3f", late, still, strong, slow)
	for name, d := range map[string]float64{"no flutter": still, "too strong": strong, "too slow": slow} {
		if d < 3*late {
			t.Errorf("%s: difference %.3f, but %.3f for the right flutter at other moments", name, d, late)
		}
	}
}
