package main

import (
	"math"
	"math/rand"
	"testing"

	"github.com/kompadre/fmguessr/pkg/match"
)

// testTone is a decaying note with four harmonics.
func testTone(freq, decay float64) []float64 {
	out := make([]float64, 2*rate)
	for i := range out {
		t := float64(i) / rate
		for h := 1.0; h <= 4; h++ {
			out[i] += math.Exp(-t*decay) * math.Sin(2*math.Pi*freq*h*t) / h
		}
	}
	return match.NormalizeRMS(out)
}

func mustCompare(t *testing.T, a, b []float64) Verdict {
	t.Helper()
	v, err := (&judge{}).compare(a, b)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestJudgeIdenticalSoundIsPerfect(t *testing.T) {
	a := testTone(220, 2)
	v := mustCompare(t, a, a)
	if v.Spectrum > 1e-9 || v.Envelope > 1e-9 || v.PitchCents == nil || *v.PitchCents > 1e-6 {
		t.Errorf("identical sounds scored %+v", v)
	}
}

func TestJudgeIgnoresLeadIn(t *testing.T) {
	a := testTone(220, 2)
	late := append(make([]float64, rate/20), a...)
	if v := mustCompare(t, a, late); v.Envelope > 1 || v.Spectrum > 0.3 {
		t.Errorf("50 ms of lead-in scored %+v", v)
	}
}

func TestJudgeEachFlawShowsInItsMeasure(t *testing.T) {
	a := testTone(220, 2)
	semitone := mustCompare(t, a, testTone(220*math.Exp2(1.0/12), 2))
	if math.Abs(*semitone.PitchCents-100) > 5 || semitone.Envelope > 1 {
		t.Errorf("one semitone up scored %+v (pitch %.1f)", semitone, *semitone.PitchCents)
	}
	slower := mustCompare(t, a, testTone(220, 0.2))
	if slower.Envelope < 5 || *slower.PitchCents > 5 {
		t.Errorf("slower decay scored %+v (pitch %.1f)", slower, *slower.PitchCents)
	}
	rng := rand.New(rand.NewSource(1))
	last := 0.0
	for _, level := range []float64{0.003, 0.03, 0.3} {
		noisy := make([]float64, len(a))
		for i := range a {
			noisy[i] = a[i] + level*rng.NormFloat64()
		}
		v := mustCompare(t, a, noisy)
		if v.Spectrum <= last {
			t.Errorf("noise %.3f scored spectrum %.4f, not worse than less noise (%.4f)", level, v.Spectrum, last)
		}
		last = v.Spectrum
	}
}

func TestBootstrapSeparatesEffectFromNoise(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var effect, noise []float64
	for i := 0; i < 20; i++ {
		n := rng.NormFloat64()
		noise = append(noise, n)
		effect = append(effect, n-3)
	}
	if _, hi := bootstrap(effect); hi >= 0 {
		t.Errorf("clear improvement not detected (upper bound %.2f)", hi)
	}
	if lo, hi := bootstrap(noise); lo > 0 || hi < 0 {
		t.Errorf("noise reported as an effect [%.2f, %.2f]", lo, hi)
	}
}
