package match

import (
	"context"
	"math"
	"testing"
	"time"
)

func TestNoteEnd(t *testing.T) {
	const second = RenderSampleRate
	tone := testTone(220, RenderSampleRate, second/2)
	faded := make([]float64, len(tone))
	for i, v := range tone {
		faded[i] = v * math.Exp(-10*float64(i)/second)
	}
	for _, tc := range []struct {
		name    string
		samples []float64
		end     float64
		cutOff  bool
	}{
		{"sounds throughout", tone, 0.5, false},
		{"cut off, then silence", TrimOrPad(tone, 2*second), 0.5, true},
		{"fades, then silence", TrimOrPad(faded, 2*second), 0.46, false},
		{"very short click", TrimOrPad(tone[:second/20], 2*second), 0.05, false},
		{"silence", make([]float64, second), 1, false},
	} {
		end, cutOff := NoteEnd(tc.samples, RenderSampleRate)
		if got := float64(end) / second; math.Abs(got-tc.end) > 0.03 || cutOff != tc.cutOff {
			t.Errorf("%s: ends at %.2fs (cut off %v), want %.2fs (%v)", tc.name, got, cutOff, tc.end, tc.cutOff)
		}
	}
}

// A patch must score as perfect against its own short note, silence and loudness included.
func TestShortNoteMatchesItself(t *testing.T) {
	const gate, dur = 300 * time.Millisecond, 2 * time.Second
	c := DecodeVoicePatch(epiano)
	raw := TrimOrPad(RenderCandidateWithGate(c, 60, gate, dur), 2*RenderSampleRate)
	eval := NewEvaluator(NormalizeRMS(raw), CalcRMS(raw[:RenderSampleRate*3/10]), 60, dur)
	held := eval.Fitness(context.Background(), c)
	eval.Gate, eval.End = gate, gate
	if got := eval.Fitness(context.Background(), c); got > 1e-6 || held < 0.05 {
		t.Errorf("released with the target: %.4f (want 0); held throughout: %.4f", got, held)
	}
}
