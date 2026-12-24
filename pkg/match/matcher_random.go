package match

import (
	"context"
	"math"
)

// RandomSearch scores random patches until the render budget is spent. It is the baseline any
// real search has to beat, so it only runs when Config.Steps names it.
type RandomSearch struct{}

func (s *RandomSearch) Name() string { return "RandomSearch" }

func (s *RandomSearch) Run(ctx context.Context, in MatcherInput) MatcherResult {
	const batch = 64
	result := MatcherResult{}
	best := math.MaxFloat64
	rng := newStreamRNG(in.Config.Seed, "random-search")
	// Without a budget nothing else would end the loop.
	for n := 0; ctx.Err() == nil && (in.Config.MaxRenders > 0 || n < 1000); n += batch {
		cands := make([]*Candidate, batch)
		for i := range cands {
			cands[i] = RandomCandidate(rng)
		}
		fits, _ := in.Eval.FitnessBatch(ctx, cands)
		for i, f := range fits {
			if f < best {
				best = f
				result.Cohort.Best = *cands[i]
			}
		}
	}
	return result
}
