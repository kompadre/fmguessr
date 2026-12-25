package match

import (
	"bytes"
	"testing"
	"time"
)

// olderSteps are the search steps that are off by default, as far as they need no model file.
var olderSteps = []string{"CodebookSearch", "PairSearch", "Movement", "BeamSearch", "CSPOAStep", "GAStep", "HillClimbStep"}

// runSmall runs the given steps (nil = the default ones) on a small render budget.
func runSmall(steps []string, seed int64, maxRenders int) Result {
	const dur = 500 * time.Millisecond
	target := NormalizeRMS(TrimOrPad(RenderCandidate(DecodeVoicePatch(epiano), 48, dur), RenderSampleRate/2))
	cfg := DefaultConfig()
	cfg.RenderDur = dur
	cfg.MIDINote = 55 // deliberately wrong, so the search cannot finish early
	cfg.Steps = steps
	cfg.Seed = seed
	cfg.MaxRenders = maxRenders
	cfg.GA.Population = 64
	cfg.GA.Generations = 12
	return Run(target, ExtractFeatures(target, RenderSampleRate), cfg)
}

func TestRunIsRepeatableForSameSeed(t *testing.T) {
	for _, steps := range [][]string{nil, olderSteps} {
		// One budget that cuts the search short and one that reaches the last step.
		for _, budget := range []int{400, 2500} {
			a, b := runSmall(steps, 7, budget), runSmall(steps, 7, budget)
			if !bytes.Equal(SysexBulkDumpMultiple(a.Top), SysexBulkDumpMultiple(b.Top)) {
				t.Errorf("steps %v, budget %d: same seed gave different patches", steps, budget)
			}
			if a.BestDist != b.BestDist || a.Renders != b.Renders {
				t.Errorf("steps %v, budget %d: same seed gave dist %v/%v, renders %d/%d", steps, budget, a.BestDist, b.BestDist, a.Renders, b.Renders)
			}
			if a.Renders < budget {
				t.Errorf("steps %v, budget %d: stopped after %d renders", steps, budget, a.Renders)
			}
			t.Logf("steps %v, budget %d: %d renders, dist %.6f", steps, budget, a.Renders, a.BestDist)
		}
	}
}

func TestRunSeedChangesSearch(t *testing.T) {
	for _, steps := range [][]string{nil, olderSteps} {
		a, b := runSmall(steps, 1, 1200), runSmall(steps, 2, 1200)
		if bytes.Equal(SysexBulkDumpMultiple(a.Top), SysexBulkDumpMultiple(b.Top)) {
			t.Errorf("steps %v: different seeds gave identical results; the seed is not reaching the search", steps)
		}
	}
}
