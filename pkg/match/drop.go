package match

import (
	"slices"

	"github.com/kompadre/fmguessr/pkg/voice"
)

// Drop takes the patches with these keys (voice.Key) out and returns their names.
func (cb *Codebook) Drop(keys []string) (names []string) {
	cb.Entries = slices.DeleteFunc(cb.Entries, func(e CodebookEntry) bool {
		gone := slices.Contains(keys, voice.Key([voice.Size]byte(e.Candidate.Encode())))
		if gone {
			names = append(names, e.Name)
		}
		return gone
	})
	return names
}

// Drop is the same for the timbre codebook.
func (tc *TimbreCodebook) Drop(keys []string) (names []string) {
	tc.Entries = slices.DeleteFunc(tc.Entries, func(e TimbreCodebookEntry) bool {
		gone := slices.Contains(keys, voice.Key([voice.Size]byte(e.Candidate.Encode())))
		if gone {
			names = append(names, e.Name)
		}
		return gone
	})
	return names
}
