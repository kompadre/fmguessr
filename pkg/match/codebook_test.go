package match_test

import (
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/kompadre/fmguessr/pkg/match"
	"github.com/kompadre/fmguessr/pkg/voice"
)

// saveTestCodebook writes a fingerprint and a timbre codebook holding c under each name.
func saveTestCodebook(t *testing.T, path string, c *match.Candidate, names ...string) {
	t.Helper()
	fp := match.ComputeFingerprint(match.RenderCandidate(c, 60, time.Second), match.RenderSampleRate)
	cb, tcb := &match.Codebook{}, &match.TimbreCodebook{}
	for _, name := range names {
		cb.AddEntriesDeduplicated([]match.CodebookEntry{{Name: name, Candidate: c, Fingerprint: fp}})
	}
	tcb.BackfillFromCodebook(cb, 60, time.Second)
	if err := cb.Save(path); err != nil {
		t.Fatal(err)
	}
	if err := tcb.Save(timbrePathFor(path)); err != nil {
		t.Fatal(err)
	}
}

func timbrePathFor(path string) string {
	return path[:len(path)-len(".bin")] + "_timbre.bin"
}

func TestCodebookSaveLoad(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cb.bin")
	saveTestCodebook(t, path, match.RandomCandidate(rand.New(rand.NewSource(999))), "TEST_PATCH", "TEST_PATCH")

	cb, err := match.LoadCodebook(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(cb.Entries) != 1 || cb.Entries[0].Name != "TEST_PATCH" {
		t.Errorf("fingerprint codebook: %d entries, want 1 named TEST_PATCH", len(cb.Entries))
	}
	tcb, err := match.LoadTimbreCodebook(timbrePathFor(path))
	if err != nil {
		t.Fatal(err)
	}
	if len(tcb.Entries) != 1 || tcb.Entries[0].Name != "TEST_PATCH" {
		t.Errorf("timbre codebook: %d entries, want 1 named TEST_PATCH", len(tcb.Entries))
	}
}

// The codebook holds vetted patches only: matching reads it and must never write to it.
func TestMatchingNeverChangesCodebook(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cb.bin")
	saveTestCodebook(t, path, match.RandomCandidate(rand.New(rand.NewSource(5))), "VETTED")
	files := []string{path, timbrePathFor(path)}
	var before [][]byte
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		before = append(before, data)
	}

	cfg := match.DefaultConfig()
	cfg.RenderDur, cfg.MIDINote, cfg.MaxRenders, cfg.CodebookPath = time.Second, 60, 200, path
	target := match.NormalizeRMS(match.RenderCandidate(match.SawtoothBase(), 60, time.Second))
	match.Run(target, match.ExtractFeatures(target, match.RenderSampleRate), cfg)

	for i, f := range files {
		if after, err := os.ReadFile(f); err != nil || !bytes.Equal(before[i], after) {
			t.Errorf("matching changed %s (err %v)", filepath.Base(f), err)
		}
	}
}

func TestCodebookDrop(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	cb, tcb := &match.Codebook{}, &match.TimbreCodebook{}
	var keys []string
	for _, name := range []string{"A", "B", "C"} {
		c := match.RandomCandidate(rng)
		cb.Entries = append(cb.Entries, match.CodebookEntry{Name: name, Candidate: c})
		tcb.Entries = append(tcb.Entries, match.TimbreCodebookEntry{Name: name, Candidate: c})
		keys = append(keys, voice.Key([voice.Size]byte(c.Encode())))
	}
	if got := cb.Drop([]string{"0123456789abcdef"}); len(got) != 0 || len(cb.Entries) != 3 {
		t.Errorf("an unknown key dropped %v", got)
	}
	if got := cb.Drop(keys[1:2]); len(got) != 1 || got[0] != "B" || len(cb.Entries) != 2 || cb.Entries[1].Name != "C" {
		t.Errorf("dropped %v, %d left", got, len(cb.Entries))
	}
	if got := tcb.Drop(keys[:2]); len(got) != 2 || len(tcb.Entries) != 1 || tcb.Entries[0].Name != "C" {
		t.Errorf("timbre: dropped %v, %d left", got, len(tcb.Entries))
	}
}
