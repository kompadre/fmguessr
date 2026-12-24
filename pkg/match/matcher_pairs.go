package match

import (
	"context"
	"fmt"
)

// PairSearch explains the target with up to three operator pairs, see searchPairs.
type PairSearch struct{}

func (s *PairSearch) Name() string { return "PairSearch" }

func (s *PairSearch) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	if budget := in.Config.MaxRenders; budget > 0 && budget < 2*pairSearchCost(in.Eval.Dur) {
		return result // would leave too little for the rest of the search
	}
	cands := searchPairs(ctx, in.Eval)
	if len(cands) == 0 {
		return result
	}
	fits, _ := in.Eval.FitnessBatch(ctx, cands)
	best := 0
	for i, f := range fits {
		if f < fits[best] {
			best = i
		}
	}
	result.Cohort.Best = *cands[best]
	if in.Config.Verbose {
		fmt.Printf("Pair search: best of %d candidates %.6f\n", len(cands), fits[best])
	}
	return result
}
