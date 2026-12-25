package match

import (
	"context"
	"math"
	"testing"
	"time"
)

func TestScoreViewsZeroForSamePatch(t *testing.T) {
	c := DecodeVoicePatch(epiano)
	eval := evaluatorFor(c, 48, time.Second)
	eval.ScoreViews(context.Background(), []*Candidate{c})
	// Fitness is the root of a difference, which turns rounding errors of 1e-15 into 3e-8.
	if c.Fitness > 1e-6 || c.Scores[ScoreTimbre] > 1e-9 || c.Scores[ScoreTemporal] > 1e-9 {
		t.Errorf("same patch: fitness=%g scores=%v, want ~0", c.Fitness, c.Scores)
	}
}

// Same spectrum, different envelope: the over-time view must notice, the timbre view must not.
func TestViewsSeparateTimbreFromEnvelope(t *testing.T) {
	c := SineBase()
	eval := evaluatorFor(c, 60, 1500*time.Millisecond)
	decaying := c.Copy()
	for op := range decaying.Ops {
		decaying.Ops[op].Rate2, decaying.Ops[op].Level3 = 45, 0
	}
	eval.ScoreViews(context.Background(), []*Candidate{decaying})
	timbre, temporal := decaying.Scores[ScoreTimbre], decaying.Scores[ScoreTemporal]
	if timbre > 0.05 || temporal < 0.05 {
		t.Errorf("decaying copy: timbre=%.4f (want near 0), over-time=%.4f (want clearly above 0)", timbre, temporal)
	}
}

func TestFitnessBatchReplacesInheritedScores(t *testing.T) {
	eval := evaluatorFor(SquareBase(), 60, 500*time.Millisecond)
	child := SineBase()
	child.Fitness, child.Scores = 0.001, [NumScoreTypes]float64{0.001, 0.001}
	fits, _ := eval.FitnessBatch(context.Background(), []*Candidate{child})
	if child.Fitness != fits[0] || child.Fitness == 0.001 {
		t.Errorf("Fitness %g, want the new score %g", child.Fitness, fits[0])
	}
	if !math.IsNaN(child.Scores[ScoreTimbre]) {
		t.Error("view scores of the parent survived re-evaluation")
	}
}

// The distances we report must be those of the patches we export.
func TestReportedDistancesMatchExportedPatches(t *testing.T) {
	res := runSmall(nil, 3, 1200)
	target := NormalizeRMS(TrimOrPad(RenderCandidate(DecodeVoicePatch(epiano), 48, 500*time.Millisecond), RenderSampleRate/2))
	eval := NewEvaluator(target, ExtractFeatures(target, RenderSampleRate).TargetRMS, 55, 500*time.Millisecond)
	if res.BestDist != res.Top[0].Fitness {
		t.Errorf("BestDist %g but Top[0] is %g", res.BestDist, res.Top[0].Fitness)
	}
	for name, list := range map[string][]*Candidate{"top": res.Top, "timbral": res.TimbralTop5, "full": res.FullTop5} {
		if len(list) == 0 {
			t.Errorf("%s list is empty", name)
		}
		for i, c := range list {
			if got := eval.Fitness(context.Background(), DecodeVoicePatch(c.Encode())); math.Abs(got-c.Fitness) > 1e-9 {
				t.Errorf("%s #%d: reported %.6f, exported patch scores %.6f", name, i+1, c.Fitness, got)
			}
		}
	}
}

func evaluatorFor(c *Candidate, note uint8, dur time.Duration) *Evaluator {
	audio := TrimOrPad(RenderCandidate(c, note, dur), int(dur.Seconds()*RenderSampleRate))
	return NewEvaluator(NormalizeRMS(audio), CalcRMS(audio), note, dur)
}
