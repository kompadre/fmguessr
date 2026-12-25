package match

import (
	"bytes"
	"context"
	"math"
	"math/rand"
	"testing"
	"time"
)

func threePairPatch() *Candidate {
	env := func(r1, r2, r3, l2, l3 uint8) [8]uint8 { return [8]uint8{r1, r2, r3, 60, 99, l2, l3, 0} }
	return pairPatch([6]pairOp{
		{1, 75, env(99, 40, 30, 80, 60)}, {1, 95, env(90, 35, 30, 90, 70)},
		{14, 60, env(99, 60, 50, 60, 0)}, {1, 90, env(99, 50, 40, 70, 0)},
		{3, 70, env(99, 30, 30, 90, 80)}, {4, 85, env(50, 30, 30, 90, 80)},
	}, 0)
}

func TestSimulatedEnvelopeMatchesEngine(t *testing.T) {
	const hop = 1024
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	for _, env := range [][8]uint8{{99, 45, 30, 60, 99, 80, 50, 0}, {60, 30, 50, 60, 99, 90, 0, 0}, {99, 70, 40, 60, 80, 40, 70, 0}} {
		audio := RenderCandidate(pairPatch([6]pairOp{{1, 0, held}, {1, 99, env}}, 0), 84, 2*time.Second)
		full := CalcRMS(RenderCandidate(pairPatch([6]pairOp{{1, 0, held}, {1, 99, held}}, 0), 84, 2*time.Second)[hop : 20*hop])
		sim := make([]float64, 80)
		simulateEnvelope(env, sim, hop, 0)
		for i := 8; i < 79; i++ { // past the attack, which moves too fast to compare by frame
			got := 20 * math.Log10(CalcRMS(audio[i*hop-hop/2:i*hop+hop/2])/full+1e-9)
			if got > -45 && math.Abs(got-sim[i]) > 1.5 {
				t.Errorf("env %v frame %d: engine %.1f dB, simulated %.1f dB", env, i, got, sim[i])
				break
			}
		}
	}
}

func TestPairSearchRecoversPairs(t *testing.T) {
	truth := threePairPatch()
	eval := evaluatorFor(truth, 60, 2*time.Second)
	ctx := context.Background()
	if d := eval.Fitness(ctx, truth); d > 1e-6 {
		t.Fatalf("the true patch scores %g", d)
	}
	cands, _ := newPairSearch(eval).candidates(ctx)
	fits, _ := eval.FitnessBatch(ctx, cands)
	best := 0
	for i := range fits {
		if fits[i] < fits[best] {
			best = i
		}
	}
	random := eval.Fitness(ctx, RandomCandidate(rand.New(rand.NewSource(1))))
	t.Logf("best %.3f, random patch %.3f", fits[best], random)
	if fits[best] > 0.4 || fits[best] > random/2 {
		t.Errorf("best candidate scores %.3f (random patch %.3f)", fits[best], random)
	}
	if again, _ := newPairSearch(eval).candidates(ctx); !bytes.Equal(again[best].Encode(), cands[best].Encode()) {
		t.Error("two searches gave different patches")
	}
}

func TestCorrectPairsFixesLoudness(t *testing.T) {
	eval := evaluatorFor(threePairPatch(), 60, 2*time.Second)
	ctx := context.Background()
	cands, sets := newPairSearch(eval).candidates(ctx)
	fits, _ := eval.FitnessBatch(ctx, cands)
	best := 0
	for i := range fits {
		if fits[i] < fits[best] {
			best = i
		}
	}
	// Spoil the loudest pair: too quiet, and fading in instead of out.
	spoiled := append([]pairFit(nil), sets[best]...)
	gain := append([]float64(nil), spoiled[0].gain...)
	for i := range gain {
		gain[i] *= 0.2 + 0.6*float64(i)/float64(len(gain))
	}
	spoiled[0].gain = gain
	c, _ := pairsToPatch(spoiled, eval.sound.bands.hop, 0)
	before := eval.Fitness(ctx, c)

	got := newPairSearch(eval).correct(ctx, [][]pairFit{spoiled})[0]
	t.Logf("unspoiled %.3f, spoiled %.3f, corrected %.3f", fits[best], before, got.Fitness)
	if got.Fitness > (before+fits[best])/2 {
		t.Errorf("correction went from %.3f to %.3f only", before, got.Fitness)
	}
	if again := newPairSearch(eval).correct(ctx, [][]pairFit{spoiled})[0]; !bytes.Equal(again.Encode(), got.Encode()) {
		t.Error("two corrections gave different patches")
	}
}

func TestSoundDistanceOrdersFlaws(t *testing.T) {
	truth := threePairPatch()
	eval := evaluatorFor(truth, 60, 2*time.Second)
	quiet := NormalizeRMS(eval.Target)
	for i := range quiet {
		quiet[i] *= 0.1
	}
	if d := eval.sound.distance(quiet); d > 1e-6 {
		t.Errorf("a quieter copy scores %g", d)
	}
	at := func(note uint8) float64 {
		return eval.sound.distance(RenderCandidate(truth, note, 2*time.Second)[:2*RenderSampleRate])
	}
	if semitone := at(61); semitone < 0.3 {
		t.Errorf("one semitone off scores only %.3f", semitone)
	}
}

func TestGroupClimbImproves(t *testing.T) {
	truth := threePairPatch()
	eval := evaluatorFor(truth, 60, 2*time.Second)
	ctx := context.Background()
	start := truth.Copy()
	start.Ops[0].OutputLevel -= 12
	start.Ops[1].Rate2 += 15
	start.Ops[5].OutputLevel -= 10
	start.Fitness = eval.Fitness(ctx, start)
	got := groupClimb(ctx, eval, start, 20, rand.New(rand.NewSource(1)))
	t.Logf("%.3f -> %.3f", start.Fitness, got.Fitness)
	if got.Fitness > start.Fitness*0.7 {
		t.Errorf("climb went from %.3f to %.3f only", start.Fitness, got.Fitness)
	}
	if got.Encode()[transposeByte] != neutralTranspose {
		t.Error("climb changed the transpose")
	}
}
