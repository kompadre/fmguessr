package match

import (
	"bytes"
	"testing"
)

// Reading a DX7 voice and writing it back must keep its pitch envelope (bytes 102-109). It was
// once reset to neutral, which flattened every drum and sweep in the codebook.
func TestVoiceKeepsPitchEnvelope(t *testing.T) {
	for _, env := range [][]byte{
		{99, 99, 99, 99, 50, 50, 50, 50},
		{58, 49, 98, 98, 99, 0, 0, 0}, // SNARE DR.2
		{12, 78, 45, 98, 99, 89, 11, 0},
		{98, 98, 39, 98, 52, 0, 94, 0},
		{0, 10, 20, 30, 0, 0, 40, 50}, // zero is a legal value, not "unset"
	} {
		voice := append([]byte(nil), epiano[:128]...)
		copy(voice[102:110], env)
		c := DecodeVoicePatch(voice)
		if got := c.Encode()[102:110]; !bytes.Equal(got, env) {
			t.Errorf("pitch envelope %v became %v", env, got)
		}
		if got := c.Copy().Encode()[102:110]; !bytes.Equal(got, env) {
			t.Errorf("pitch envelope %v became %v in a copy", env, got)
		}
	}
	// Setting level 2 still holds that pitch, whatever level 3 was.
	c := DecodeVoicePatch(epiano)
	c.PitchLevel2 = 60
	if got := c.Encode(); got[107] != 60 || got[108] != 60 {
		t.Errorf("level 2 set to 60: got levels 2 and 3 = %d, %d", got[107], got[108])
	}
	// A candidate built from scratch has a neutral envelope.
	if got := (&Candidate{}).Encode()[102:110]; got[0] != 99 || got[4] != 50 || got[5] != 50 || got[6] != 50 {
		t.Errorf("empty candidate has pitch envelope %v", got)
	}
}
