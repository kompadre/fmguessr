package match

import (
	"bytes"
	"testing"
	"time"
)

// runSmall runs every search step that needs no model file, on a small render budget.
func runSmall(seed int64, maxRenders int) Result {
	const dur = 500 * time.Millisecond
	target := NormalizeRMS(TrimOrPad(RenderCandidate(DecodeVoicePatch(epiano), 48, dur), RenderSampleRate/2))
	cfg := DefaultConfig()
	cfg.RenderDur = dur
	cfg.MIDINote = 55 // deliberately wrong, so the search cannot finish early
	cfg.Seed = seed
	cfg.MaxRenders = maxRenders
	cfg.GA.Population = 64
	cfg.GA.Generations = 12
	return Run(target, ExtractFeatures(target, RenderSampleRate), cfg)
}

func TestRunIsRepeatableForSameSeed(t *testing.T) {
	// One budget that cuts the search short and one that reaches hill climbing.
	for _, budget := range []int{400, 2500} {
		a, b := runSmall(7, budget), runSmall(7, budget)
		if !bytes.Equal(SysexBulkDumpMultiple(a.Top), SysexBulkDumpMultiple(b.Top)) {
			t.Errorf("budget %d: same seed gave different patches", budget)
		}
		if a.BestDist != b.BestDist || a.Renders != b.Renders {
			t.Errorf("budget %d: same seed gave dist %v/%v, renders %d/%d", budget, a.BestDist, b.BestDist, a.Renders, b.Renders)
		}
		if a.Renders < budget {
			t.Errorf("budget %d: stopped after %d renders", budget, a.Renders)
		}
		t.Logf("budget %d: %d renders, dist %.6f", budget, a.Renders, a.BestDist)
	}
}

func TestRunSeedChangesSearch(t *testing.T) {
	a, b := runSmall(1, 1200), runSmall(2, 1200)
	if bytes.Equal(SysexBulkDumpMultiple(a.Top), SysexBulkDumpMultiple(b.Top)) {
		t.Error("different seeds gave identical results; the seed is not reaching the search")
	}
}
