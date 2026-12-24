package match

import (
	"testing"
	"time"
)

func TestCodebookRefreshed(t *testing.T) {
	a, b := DecodeVoicePatch(epiano), SineBase()
	stale := &Codebook{Entries: []CodebookEntry{
		{Name: "A", Candidate: a, Tags: 1}, {Name: "B", Candidate: b}, {Name: "A2", Candidate: a.Copy()},
	}}
	fresh := stale.Refreshed(48, 500*time.Millisecond)
	if len(fresh.Entries) != 2 || fresh.Entries[0].Name != "A" || fresh.Entries[0].Tags != 1 {
		t.Fatalf("want A (tags kept) and B, got %d entries", len(fresh.Entries))
	}
	if want := ComputeFingerprint(RenderCandidate(a, 48, 500*time.Millisecond), RenderSampleRate); fresh.Entries[0].Fingerprint != want {
		t.Error("fingerprint was not recomputed")
	}
	timbre := &TimbreCodebook{}
	if n := timbre.BackfillFromCodebook(fresh, 48, 500*time.Millisecond); n != 2 || timbre.Entries[1].Name != "B" {
		t.Errorf("timbre backfill added %d entries", n)
	}
}

func TestFormantPeaksAreDistinct(t *testing.T) {
	for name, c := range map[string]*Candidate{"saw": SawtoothBase(), "epiano": DecodeVoicePatch(epiano)} {
		peaks := ExtractFormants(RenderCandidate(c, 60, time.Second), RenderSampleRate, 4)
		if len(peaks) < 2 {
			t.Errorf("%s: only %d peaks", name, len(peaks))
		}
		for i := 1; i < len(peaks); i++ {
			if gap := peaks[i].Frequency - peaks[i-1].Frequency; gap < formantMinSpacingHz {
				t.Errorf("%s: peaks %.1f Hz apart at %.1f Hz", name, gap, peaks[i].Frequency)
			}
		}
	}
}
