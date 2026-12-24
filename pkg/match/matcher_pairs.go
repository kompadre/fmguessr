package match

import (
	"context"
	"fmt"
	"sort"
)

// PairSearch explains the target with up to three operator pairs (searchPairs), then corrects
// the most promising ones by listening to what they really play (correctPairs).
type PairSearch struct{}

func (s *PairSearch) Name() string { return "PairSearch" }

func (s *PairSearch) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	if budget := in.Config.MaxRenders; budget > 0 && budget < 2*pairSearchCost(in.Eval.Dur) {
		return result // would leave too little for the rest of the search
	}
	cands, sets := searchPairs(ctx, in.Eval)
	if len(cands) == 0 {
		return result
	}
	fits, _ := in.Eval.FitnessBatch(ctx, cands)
	order := make([]int, len(cands))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return fits[order[i]] < fits[order[j]] })
	best := cands[order[0]]
	found := best.Fitness

	var promising [][]pairFit
	for _, i := range order[:min(len(order), correctStarts)] {
		promising = append(promising, sets[i])
	}
	for _, c := range correctPairs(ctx, in.Eval, promising) {
		if c.Fitness < best.Fitness {
			best = c
		}
	}
	result.Cohort.Best = *best
	if in.Config.Verbose {
		fmt.Printf("Pair search: best of %d candidates %.6f, corrected %.6f\n", len(cands), found, best.Fitness)
	}
	return result
}
