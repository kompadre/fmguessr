package match

import (
	"context"
	"math"
	"testing"
	"time"
)

func withRumble(samples []float64) []float64 {
	out := append([]float64(nil), samples...)
	level := 2 * CalcRMS(samples)
	for i := range out {
		out[i] += level * math.Sin(2*math.Pi*1.5*float64(i)/RenderSampleRate)
	}
	return out
}

func TestRumbleDoesNotCount(t *testing.T) {
	truth := threePairPatch()
	audio := RenderCandidate(truth, 60, 2*time.Second)[:2*RenderSampleRate]
	noisy := withRumble(audio)

	eval := NewEvaluator(noisy, 0, 60, 2*time.Second)
	if d := eval.Fitness(context.Background(), truth); d > 0.05 {
		t.Errorf("the true patch scores %.3f once the target has rumble", d)
	}
	clean, got := ExtractFeatures(audio, RenderSampleRate), ExtractFeatures(noisy, RenderSampleRate)
	if math.Abs(1200*math.Log2(got.F0/clean.F0)) > 5 || math.Abs(got.TargetRMS/clean.TargetRMS-1) > 0.05 {
		t.Errorf("rumble changed F0 %.1f -> %.1f, level %.3f -> %.3f", clean.F0, got.F0, clean.TargetRMS, got.TargetRMS)
	}
	for _, hz := range []float64{32.7, 440} {
		tone := make([]float64, RenderSampleRate)
		for i := range tone {
			tone[i] = math.Sin(2 * math.Pi * hz * float64(i) / RenderSampleRate)
		}
		if kept := CalcRMS(RemoveRumble(tone, RenderSampleRate)) / CalcRMS(tone); kept < 0.95 {
			t.Errorf("a %.0f Hz tone keeps only %.2f of its level", hz, kept)
		}
	}
}

func TestExtremePitchesGetPlayableKeys(t *testing.T) {
	tone := func(f0 float64) []float64 {
		out := make([]float64, 2*RenderSampleRate)
		for i := range out {
			for h := 1.0; h <= 5 && h*f0 < 15000; h++ {
				out[i] += math.Sin(2*math.Pi*f0*h*float64(i)/RenderSampleRate) / h
			}
		}
		return out
	}
	for _, c := range []struct {
		hz   float64
		note int
	}{{16.35, 12}, {27.5, 21}, {2960, 78}} {
		f := ExtractFeatures(tone(c.hz), RenderSampleRate)
		if note, cents := ResolveNote(f, -1); note != c.note || math.Abs(cents) > 5 {
			t.Errorf("%.1f Hz: detected %.1f Hz, key %d %+.0f cents, want key %d", c.hz, f.F0, note, cents, c.note)
		}
	}
}

func TestPairSearchAvoidsFoldBack(t *testing.T) {
	eval := evaluatorFor(threePairPatch(), 96, time.Second)
	keyHz := 440 * math.Exp2((96-69)/12.0)
	for _, p := range newPairSearch(eval).renderTunings(context.Background()) {
		if hz := keyHz * float64(max(p.carrier, p.modulator)); hz > RenderSampleRate/2 {
			t.Fatalf("pair %d:%d has an operator at %.0f Hz", p.carrier, p.modulator, hz)
		}
	}
}
