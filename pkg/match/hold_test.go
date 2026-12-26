package match

import (
	"context"
	"encoding/base64"
	"math"
	"slices"
	"testing"
	"time"
)

// This match for a tom of 0.78 s fades out, but swelled up to a hum when the key was held for 2 s.
const hummingTom = "XQdjAGMCVgAAAABQUABjPWNbJmMyAEcAAAAAAFBQAGMDYWIrUj1VDCgAAAAAUnAUYzM0WF5jOVdjJQAAAABQIABjNQBNTQAATwQMAAAAAFAwAFIVQk0wGjpjA00AY38AUzgUYzUAY2NjYzIyMjIKDzcAAACGGFNOQVJFIERSVU0="

func TestHeldKeyBringsNoHum(t *testing.T) {
	raw, err := base64.StdEncoding.DecodeString(hummingTom)
	if err != nil {
		t.Fatal(err)
	}
	const note, dur = 41, 3 * time.Second
	eval := NewEvaluator(make([]float64, 2*RenderSampleRate), 0.1, note, 2*time.Second)
	eval.Gate = 780 * time.Millisecond
	before := DecodeVoicePatch(raw)
	after := DecodeVoicePatch(raw)
	eval.tameHold(context.Background(), after)

	if !slices.Equal(RenderCandidateWithGate(before, note, eval.Gate, dur), RenderCandidateWithGate(after, note, eval.Gate, dur)) {
		t.Error("the matched part of the sound changed")
	}
	swell := func(c *Candidate) float64 { // dB from the quietest moment to the loudest one after it
		pcm := RenderCandidateWithGate(c, note, dur, dur)
		quietest, most := math.Inf(1), 0.0
		for at := RenderSampleRate / 2; at+4410 <= 3*RenderSampleRate; at += 4410 {
			db := 20 * math.Log10(CalcRMS(pcm[at:at+4410])+1e-5)
			quietest = math.Min(quietest, db)
			most = math.Max(most, db-quietest)
		}
		return most
	}
	was, is := swell(before), swell(after)
	t.Logf("swell with the key held: %.1f dB, was %.1f dB", is, was)
	if was < 6 || is > 1.5 {
		t.Errorf("swell with the key held: %.1f dB, was %.1f dB", is, was)
	}
}

// Rendering more than the synth's buffer per channel holds used to write past its end.
func TestLongNoteDoesNotCrash(t *testing.T) {
	raw, _ := base64.StdEncoding.DecodeString(hummingTom)
	if n := len(RenderCandidateWithGate(DecodeVoicePatch(raw), 41, 20*time.Second, 21*time.Second)); n < 21*RenderSampleRate {
		t.Errorf("%d samples", n)
	}
}
