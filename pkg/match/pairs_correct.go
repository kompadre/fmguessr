package match

import (
	"context"
	"math"
)

const (
	correctStarts = 8
	correctRounds = 12
)

// correctPairs renders each set of pairs, compares it with the target slice by slice, corrects
// the loudness curve of every pair by the difference, refits the envelopes and repeats. This
// catches what the fit ignores: pairs that interfere, and envelopes that cannot follow a curve.
// It costs one render per round, whatever the number of knobs. Returns the best patch of each set.
func correctPairs(ctx context.Context, eval *Evaluator, sets [][]pairFit) []*Candidate {
	if ctx.Err() != nil || !reserveRenders(ctx, len(sets)*(correctRounds+1)) {
		return nil
	}
	out := make([]*Candidate, len(sets))
	parallelFor(len(sets), func(i int) { out[i] = correctSet(ctx, eval, sets[i]) })
	return out
}

func correctSet(ctx context.Context, eval *Evaluator, start []pairFit) *Candidate {
	target, hop := pairTarget(eval), eval.sound.bands.hop
	pairs := start
	var (
		best   *Candidate
		played []pairFit   // what best really plays
		ratios [][]float64 // how much louder each pair of best should be, per frame
	)
	step := 0.8
	for round := 0; round <= correctRounds; round++ {
		c, real := pairsToPatch(pairs, hop)
		norm, rawRMS := eval.render(c)
		c.Fitness, c.Scores = eval.fitness(norm, rawRMS), nanScores()
		if best == nil || c.Fitness < best.Fitness {
			best, played, ratios = c, real, loudnessRatios(eval, target, norm, real)
			step = math.Min(1, step*1.1)
		} else if step *= 0.6; step < 0.1 {
			break
		}
		if ctx.Err() != nil {
			break
		}
		// Always continue from the best patch, with a smaller step after a failure.
		next := make([]pairFit, len(start))
		for k, p := range played {
			next[k] = pairFit{tuning: p.tuning, level: p.level, gain: make([]float64, len(p.gain))}
			for t, g := range p.gain {
				// The floor lets a pair that is silent here come back.
				next[k].gain[t] = math.Max(g, 1e-3) * math.Pow(ratios[k][t], step)
			}
		}
		pairs = next
	}
	return best
}

// loudnessRatios compares target and rendered audio through the spectrum of each pair.
func loudnessRatios(eval *Evaluator, target [][]float64, audio []float64, pairs []pairFit) [][]float64 {
	rendered := eval.sound.bands.spectra(audio)
	dot, energy := 0.0, 1e-12
	for t, row := range target {
		for b, v := range row {
			rendered[t][b] *= eval.sound.weights[b]
			dot += rendered[t][b] * v
			energy += rendered[t][b] * rendered[t][b]
		}
	}
	level := dot / energy // best matching volume
	ratios := make([][]float64, len(pairs))
	for k, p := range pairs {
		ratios[k] = make([]float64, len(target))
		for t, row := range target {
			want, have := 1e-9, 1e-9
			for b, v := range p.tuning.spectrum(p.level[t]) {
				want += row[b] * v
				have += level * rendered[t][b] * v
			}
			ratios[k][t] = math.Min(2, math.Max(0.5, want/have))
		}
	}
	return ratios
}
