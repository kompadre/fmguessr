package match

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

// Every one of these used to read one or more octaves low above C4.
func TestDetectPitchAcrossKeyboard(t *testing.T) {
	patches := map[string]*Candidate{
		"sine": SineBase(), "square": SquareBase(), "saw": SawtoothBase(), "epiano": DecodeVoicePatch(epiano),
	}
	for name, c := range patches {
		for note := 36; note <= 96; note += 5 {
			f := ExtractFeatures(RenderCandidate(c, uint8(note), time.Second), RenderSampleRate)
			if got, _ := ResolveNote(f, -1); got != note {
				t.Errorf("%s at %s: detected %s (%.1f Hz, confidence %.2f)", name, MidiNoteName(note), MidiNoteName(got), f.F0, f.F0Confidence)
			}
		}
	}
}

func TestResolveNoteMeasuresDetune(t *testing.T) {
	inTune := RenderCandidate(SawtoothBase(), 55, time.Second)
	_, base := ResolveNote(ExtractFeatures(inTune, RenderSampleRate), -1)
	for _, cents := range []float64{-40, -15, 15, 40} {
		f := ExtractFeatures(Retune(inTune, cents), RenderSampleRate)
		note, got := ResolveNote(f, -1)
		if note != 55 || math.Abs(got-base-cents) > 3 {
			t.Errorf("detuned %+.0f cents: note %d, measured %+.1f", cents, note, got-base)
		}
		// Patches often sound an octave away from their key; the detune counts all the same.
		for _, key := range []int{43, 67} {
			if note, got := ResolveNote(f, key); note != key || math.Abs(got-base-cents) > 3 {
				t.Errorf("detuned %+.0f cents, requested %d: note %d, measured %+.1f", cents, key, note, got-base)
			}
		}
	}
	// A requested note far from the detected pitch wins, and must not be "corrected".
	if note, cents := ResolveNote(ExtractFeatures(inTune, RenderSampleRate), 61); note != 61 || cents != 0 {
		t.Errorf("requested 61: got note %d, %+.1f cents", note, cents)
	}
}

func TestNoiseHasNoPitch(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	noise := make([]float64, RenderSampleRate)
	for i := range noise {
		noise[i] = 0.1 * rng.NormFloat64()
	}
	f := ExtractFeatures(noise, RenderSampleRate)
	if f.F0Confidence >= minNoteConfidence {
		t.Errorf("white noise: %.1f Hz with confidence %.2f", f.F0, f.F0Confidence)
	}
	if note, cents := ResolveNote(f, -1); note != 60 || cents != 0 {
		t.Errorf("white noise resolved to note %d %+.0f cents, want the C4 fallback", note, cents)
	}
}

// Matching a detuned copy must do as well as matching the original.
func TestRunCompensatesDetune(t *testing.T) {
	const dur = time.Second
	audio := TrimOrPad(RenderCandidate(DecodeVoicePatch(epiano), 60, dur), RenderSampleRate)
	score := func(target []float64) float64 {
		f := ExtractFeatures(target, RenderSampleRate)
		note, cents := ResolveNote(f, -1)
		cfg := DefaultConfig()
		cfg.RenderDur, cfg.MIDINote, cfg.DetuneCents, cfg.MaxRenders = dur, uint8(note), cents, 300
		return Run(NormalizeRMS(target), f, cfg).BestDist
	}
	in, det := score(audio), score(Retune(audio, 35))
	if det > in+0.01 {
		t.Errorf("in tune %.4f, 35 cents sharp %.4f", in, det)
	}
}
