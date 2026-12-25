package match

import (
	"context"
	"math"
	"testing"
	"time"
)

func releasedSound(c *Candidate, note uint8, gate time.Duration) []float64 {
	return TrimOrPad(RenderCandidateWithGate(c, note, gate, 2*time.Second), 2*RenderSampleRate)
}

func TestFindReleases(t *testing.T) {
	c := threePairPatch()
	for _, note := range []uint8{45, 60, 72} {
		for _, gate := range []time.Duration{500 * time.Millisecond, time.Second, 1500 * time.Millisecond} {
			found := findReleases(releasedSound(c, note, gate))
			if len(found) == 0 || found[0].chance < 0.5 || (found[0].at-gate).Abs() > 30*time.Millisecond {
				t.Errorf("note %d released at %v: found %v", note, gate, found)
			}
		}
		if found := findReleases(releasedSound(c, note, 2*time.Second)); len(found) > 0 && found[0].chance > 0.3 {
			t.Errorf("note %d held: found %v", note, found)
		}
	}
	if found := findReleases(make([]float64, 2*RenderSampleRate)); len(found) > 0 {
		t.Errorf("silence: found %v", found)
	}
}

func TestSimulatedReleaseMatchesEngine(t *testing.T) {
	const hop, release = 1024, RenderSampleRate
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	for _, env := range [][8]uint8{{99, 45, 30, 40, 99, 80, 70, 0}, {99, 50, 50, 60, 99, 90, 80, 0}, {99, 50, 50, 45, 99, 70, 60, 90}} {
		silent := pairOp{1, 0, held}
		audio := releasedSound(pairPatch([6]pairOp{silent, {1, 99, env}}, 0), 84, time.Second)
		full := CalcRMS(releasedSound(pairPatch([6]pairOp{silent, {1, 99, held}}, 0), 84, 2*time.Second)[hop : 20*hop])
		sim := make([]float64, 80)
		simulateEnvelope(env, sim, hop, release)
		for i := 8; i < 79; i++ {
			got := 20 * math.Log10(CalcRMS(audio[i*hop-hop/2:i*hop+hop/2])/full+1e-9)
			if got > -45 && math.Abs(got-sim[i]) > 1.5 {
				t.Errorf("env %v frame %d: engine %.1f dB, simulated %.1f dB", env, i, got, sim[i])
				break
			}
		}
	}
}

// The pair search must notice the release and pass it on.
func TestPairSearchHearsRelease(t *testing.T) {
	const gate = 1200 * time.Millisecond
	target := releasedSound(threePairPatch(), 60, gate)
	eval := NewEvaluator(target, CalcRMS(target), 60, 2*time.Second)
	held := newPairSearch(eval).best(context.Background(), false)[0]
	r := (&PairSearch{}).Run(context.Background(), MatcherInput{Eval: eval, Config: DefaultConfig(), State: &MatcherState{}})
	if r.Eval == nil || (r.Eval.Gate-gate).Abs() > 30*time.Millisecond {
		t.Fatalf("the release was not found")
	}
	t.Logf("held %.3f, released at %v %.3f", held.Fitness, r.Eval.Gate, r.Cohort.Best.Fitness)
	if r.Cohort.Best.Fitness > held.Fitness {
		t.Errorf("released %.3f is worse than held %.3f", r.Cohort.Best.Fitness, held.Fitness)
	}
	voice := r.Cohort.Best.Encode()
	for op := 0; op < 6; op++ {
		if IsCarrier(voice[110], op) && voice[op*17+14] > 0 && voice[op*17+7] > 0 {
			t.Errorf("carrier %d never falls silent", 6-op)
		}
	}
}

// A patch may move its pitch when the key is let go (6% of the codebook does), and Movement has to
// find that, but must not add it to a sound that keeps its pitch.
func TestMovementFindsPitchRelease(t *testing.T) {
	const gate = time.Second
	steady := threePairPatch()
	for _, level := range []uint8{50, 45, 56} {
		voice := steady.Encode()
		copy(voice[voicePitchRates:], []byte{99, 99, 99, 99, 50, 50, 50, level})
		target := releasedSound(DecodeVoicePatch(voice), 60, gate)
		eval := NewEvaluator(target, CalcRMS(target), 60, 2*time.Second)
		eval.Gate = gate
		start := steady.Copy()
		start.Ops[1].Rate3 += 15 // not a perfect match
		start.Fitness = eval.Fitness(context.Background(), start)
		got := addMovement(context.Background(), eval, start, movement{}).Encode()[voicePitchLevels+3]
		if got != level {
			t.Errorf("pitch goes to level %d on release, want %d", got, level)
		}
	}
}
