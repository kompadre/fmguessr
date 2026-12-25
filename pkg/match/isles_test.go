package match

import (
	"context"
	"math"
	"testing"
	"time"
)

func TestTuneFixedMatchesEngine(t *testing.T) {
	for _, hz := range []float64{145, 220, 550, 1700} {
		voice := pairPatch([6]pairOp{{1, 0, [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}}, {1, 99, [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}}}, 0).Encode()
		tuneFixed(voice[1*17:], hz)
		audio := RenderCandidate(DecodeVoicePatch(voice), 48, time.Second)
		if f := ExtractFeatures(audio, RenderSampleRate); math.Abs(1200*math.Log2(f.F0/hz)) > 30 {
			t.Errorf("tuned to %.0f Hz, sounds at %.1f Hz", hz, f.F0)
		}
	}
}

func isleInput(target []float64, note uint8, start *Candidate) MatcherInput {
	eval := NewEvaluator(target, CalcRMS(target), note, 2*time.Second)
	eval.clean = true
	start = start.Copy()
	start.Fitness = eval.Fitness(context.Background(), start)
	return MatcherInput{Eval: eval, Config: DefaultConfig(), Cohort: &ResultsCohort{Best: *start}, State: &MatcherState{}}
}

// Whatever an isle starts with has to end, stay below half the sample rate and hum-free.
func TestIsleStartsArePlayable(t *testing.T) {
	c := threePairPatch()
	for _, note := range []uint8{36, 96} {
		in := isleInput(TrimOrPad(RenderCandidate(c, note, 2*time.Second), 2*RenderSampleRate), note, c)
		voices := map[string][][]byte{"detuned": detunedCopies(c.Encode()), "sawtooth": sawtooths(c.Encode()),
			"burst": bursts(c.Encode(), note), "sines": loneSines(c.Encode(), note)}
		for kind, all := range voices {
			if len(all) == 0 {
				t.Errorf("note %d: no %s", note, kind)
			}
			for _, v := range all {
				for op := 0; op < 6; op++ {
					if IsCarrier(v[110], op) && v[op*17+14] > 0 && v[op*17+7] > 0 {
						t.Fatalf("note %d, %s: carrier %d never falls silent", note, kind, 6-op)
					}
				}
			}
		}
		starts := isleStarts(context.Background(), in)
		if len(starts) < 5 || len(starts) > isleRounds[0].isles {
			t.Errorf("note %d: %d isles", note, len(starts))
		}
		for _, i := range starts {
			v := i.best.Encode()
			calm := append([]byte(nil), v...)
			if steadyFeedback(calm, note); string(calm) != string(v) {
				t.Errorf("note %d, %s: unstable feedback", note, i.kind)
			}
		}
	}
}

func TestTradePairsOnlyImproves(t *testing.T) {
	good := threePairPatch()
	target := TrimOrPad(RenderCandidate(good, 60, 2*time.Second), 2*RenderSampleRate)
	worse := good.Encode()
	copy(voicePair(worse, 1), voicePair(sawtooths(worse)[0], 0))
	in := isleInput(target, 60, DecodeVoicePatch(worse))
	home := isle{"home", in.Cohort.Best.Copy(), 0.5}
	other := isle{"other", good, 1}
	got := tradePairs(context.Background(), in.Eval, home, []isle{home, other})
	if got.kind != "home+other" || got.best.Fitness >= home.best.Fitness || got.size != 1 {
		t.Errorf("got %s with %.4f (was %.4f)", got.kind, got.best.Fitness, home.best.Fitness)
	}
	if alone := tradePairs(context.Background(), in.Eval, home, []isle{home}); alone.best != home.best || alone.size != home.size {
		t.Errorf("an isle without neighbours changed")
	}
}

func TestIslesImproveAndRepeat(t *testing.T) {
	good := threePairPatch()
	target := TrimOrPad(RenderCandidate(good, 60, 2*time.Second), 2*RenderSampleRate)
	start := DecodeVoicePatch(sawtooths(good.Encode())[0])
	var first string
	for range 2 {
		in := isleInput(target, 60, start)
		ctx, meter := withRenderMeter(context.Background(), 1200)
		r := (&Isles{}).Run(ctx, in)
		meter.cancel()
		if r.Cohort.Best.Fitness >= in.Cohort.Best.Fitness || r.Note == "" {
			t.Fatalf("no better than the start: %.4f, was %.4f", r.Cohort.Best.Fitness, in.Cohort.Best.Fitness)
		}
		voice := string(r.Cohort.Best.Encode())
		if first != "" && voice != first {
			t.Errorf("same seed, different patch")
		}
		first = voice
	}
}

// The patch the isles start from makes slow, chopped noise, and so does the target.
func TestIslesEndWithoutChoppedNoise(t *testing.T) {
	const note = 41
	decay := [8]uint8{99, 40, 45, 60, 99, 90, 0, 0}
	voice := pairPatch([6]pairOp{{0, 99, decay}, {1, 99, decay}}, 7).Encode()
	if !isChopped(voice, note) {
		t.Fatal("the noise of the start is not chopped")
	}
	start := DecodeVoicePatch(voice)
	in := isleInput(TrimOrPad(RenderCandidate(start, note, 2*time.Second), 2*RenderSampleRate), note, start)
	in.Eval.clean = false
	in.Cohort.Best.Fitness = 1 // so that the isles have to report something of their own
	got := (&Isles{}).Run(context.Background(), in)
	if isChopped(got.Cohort.Best.Encode(), note) {
		t.Error("the best patch has chopped noise")
	}
	for _, c := range got.Cohort.Full[:got.Cohort.FullN] {
		if isChopped(c.Encode(), note) {
			t.Errorf("an alternative with %.4f has chopped noise", c.Fitness)
		}
	}
}
