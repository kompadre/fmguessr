package match

import (
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestTransposeShiftsPlayedNote(t *testing.T) {
	const dur = 300 * time.Millisecond
	neutral := DecodeVoicePatch(epiano)
	for _, semitones := range []int{-24, -12, 7, 24} {
		c := DecodeVoicePatch(epiano)
		c.RawBase[transposeByte] = uint8(neutralTranspose + semitones)
		if !slices.Equal(RenderCandidate(c, 60, dur), RenderCandidate(neutral, uint8(60+semitones), dur)) {
			t.Errorf("transpose %+d at note 60 differs from note %d", semitones, 60+semitones)
		}
	}
}

func TestBuiltInPatchesAreNotTransposed(t *testing.T) {
	for name, c := range map[string]*Candidate{
		"template": {}, "epiano": DecodeVoicePatch(epiano), "init": DecodeVoicePatch(initVoice),
		"sine": SineBase(), "square": SquareBase(), "saw": SawtoothBase(),
	} {
		if got := c.Encode()[transposeByte]; got != neutralTranspose {
			t.Errorf("%s: transpose byte %d, want %d", name, got, neutralTranspose)
		}
	}
}

// A bank voice stored with a transpose must still be matched, and exported, at the played note.
func TestCodebookNeutralizesTranspose(t *testing.T) {
	c := DecodeVoicePatch(epiano)
	c.RawBase[transposeByte] = 12
	path := filepath.Join(t.TempDir(), "cb.bin")
	if err := (&Codebook{Entries: []CodebookEntry{{Name: "LOW", Candidate: c}}}).Save(path); err != nil {
		t.Fatal(err)
	}
	cb, err := LoadCodebook(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := cb.Entries[0].Candidate.Encode()[transposeByte]; got != neutralTranspose {
		t.Errorf("transpose byte %d after loading, want %d", got, neutralTranspose)
	}
}
