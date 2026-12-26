package match

import (
	"context"
	"slices"
	"time"
)

// The search hears a patch only for as long as the target lasts. What the envelopes do after that is
// left to chance: hold the key longer and an operator that nobody has heard may swell up and hum.

// tameHold makes the envelopes stay where the target left them if the key is held for longer: no
// operator gets louder and the pitch does not move. What was matched does not change by a sample,
// because an envelope that moves towards another level moves the same way until it gets there.
func (e *Evaluator) tameHold(ctx context.Context, c *Candidate) {
	held := e.Gate
	if held == 0 {
		held = time.Duration(len(e.Target)) * time.Second / RenderSampleRate
	}
	play := func(v []byte) []float64 {
		countRenders(ctx, 1)
		pcm := RenderCandidateWithGate(DecodeVoicePatch(v), e.Note, held, held)
		return pcm[:min(len(pcm), int(held.Seconds()*RenderSampleRate))]
	}
	v := c.Encode()
	heard := play(v)
	// settle moves a level as close to the one before it as it can without being heard.
	settle := func(at int, before byte) {
		old := v[at]
		step, room := 1, int(old)-int(before)
		if room < 0 {
			step, room = -1, -room
		}
		same := func(closer int) bool {
			v[at] = byte(int(old) - step*closer)
			return slices.Equal(play(v), heard)
		}
		lo, hi := 0, room+1 // lo is not heard, hi is heard or out of range
		for next := 1; hi-lo > 1; next = (lo + hi) / 2 {
			if same(next) {
				lo = next
			} else {
				hi = next
			}
		}
		v[at] = byte(int(old) - step*lo)
	}
	for op := range 6 {
		o := op * 17
		if v[o+14] == 0 {
			continue // muted
		}
		for k, before := range [3]int{7, 4, 5} { // the first level is reached from the last one
			if v[o+4+k] > v[o+before] {
				settle(o+4+k, v[o+before])
			}
		}
	}
	for k, before := range [3]int{109, 106, 107} {
		if v[106+k] != v[before] {
			settle(106+k, v[before])
		}
	}
	tamed := DecodeVoicePatch(v)
	tamed.Fitness, tamed.Scores, tamed.Name = c.Fitness, c.Scores, c.Name
	*c = *tamed
}
