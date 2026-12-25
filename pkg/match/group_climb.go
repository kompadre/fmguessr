package match

import (
	"context"
	"math"
	"math/rand"
)

// climbKnob is one patch byte (or part of it) that groupClimb may change.
type climbKnob struct {
	at, shift, mask, max int
	spread               float64 // typical change
}

func (k climbKnob) add(voice []byte, delta int) {
	old := int(voice[k.at]) >> k.shift & k.mask
	v := min(k.max, max(0, old+delta))
	voice[k.at] = voice[k.at]&^byte(k.mask<<k.shift) | byte(v<<k.shift)
}

// climbKnobs lists what may change. What happens after the key release only counts if it is heard.
func climbKnobs(voice []byte, release bool) []climbKnob {
	knobs := []climbKnob{{at: 111, mask: 7, max: 7, spread: 1}} // feedback
	for op := 0; op < 6; op++ {
		base := op * 17
		if voice[base+14] == 0 {
			continue // silent
		}
		for _, i := range []int{0, 1, 2, 4, 5, 6, 14} { // envelope rates and levels, output level
			knobs = append(knobs, climbKnob{at: base + i, mask: 127, max: 99, spread: 8})
		}
		if release {
			knobs = append(knobs, climbKnob{at: base + 3, mask: 127, max: 99, spread: 8})
			if !IsCarrier(voice[110], op) { // a carrier would never fall silent
				knobs = append(knobs, climbKnob{at: base + 7, mask: 127, max: 99, spread: 8})
			}
		}
		knobs = append(knobs,
			climbKnob{at: base + 16, mask: 127, max: 99, spread: 2},          // fine tuning
			climbKnob{at: base + 12, shift: 3, mask: 15, max: 14, spread: 1}, // detune
			climbKnob{at: base + 15, shift: 1, mask: 31, max: 31, spread: 0.4},
		)
	}
	return knobs
}

// groupClimb improves a patch by changing random small groups of knobs and keeping the best of
// each batch. Knobs of an FM patch depend on each other, so one at a time gets stuck early. The
// size of the changes adapts to whether they still help. c must have been scored.
func groupClimb(ctx context.Context, eval *Evaluator, c *Candidate, rounds int, rng *rand.Rand) *Candidate {
	best, _ := climbOn(ctx, eval, c, rounds, 1, rng)
	return best
}

// climbOn is groupClimb for a climb with breaks: it takes and returns the size of the changes.
func climbOn(ctx context.Context, eval *Evaluator, c *Candidate, rounds int, size float64, rng *rand.Rand) (*Candidate, float64) {
	const batch = 48
	best := c.Copy()
	for round := 0; round < rounds && ctx.Err() == nil; round++ {
		voice := best.Encode()
		knobs := climbKnobs(voice, eval.hearsRelease())
		cands := make([]*Candidate, batch)
		for i := range cands {
			v := append([]byte(nil), voice...)
			scale := size * math.Exp(rng.NormFloat64()*0.7)
			for n := 1 + rng.Intn(4); n > 0; n-- {
				k := knobs[rng.Intn(len(knobs))]
				delta := int(math.Round(rng.NormFloat64() * k.spread * scale))
				if delta == 0 {
					delta = 1 - 2*rng.Intn(2)
				}
				k.add(v, delta)
			}
			if eval.clean {
				steadyFeedback(v, eval.Note)
			}
			cands[i] = DecodeVoicePatch(v)
		}
		fits, _ := eval.FitnessBatch(ctx, cands)
		improved := false
		for i, f := range fits {
			if f < best.Fitness {
				best, improved = cands[i], true
			}
		}
		if improved {
			size = math.Min(2, size*1.15)
		} else {
			size = math.Max(0.15, size*0.85)
		}
	}
	return best, size
}
