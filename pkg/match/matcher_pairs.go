package match

import (
	"context"
	"fmt"
	"sort"
	"time"
)

// PairSearch explains the target with up to three operator pairs (pairSearch), then corrects
// the most promising ones by listening to what they really play.
type PairSearch struct{}

func (s *PairSearch) Name() string { return "PairSearch" }

func (s *PairSearch) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	if budget := in.Config.MaxRenders; budget > 0 && budget < 2*pairSearchCost(in.Eval.Dur) {
		return result // would leave too little for the rest of the search
	}
	search := newPairSearch(in.Eval)
	found := search.best(ctx, in.Config.Verbose)
	if len(found) == 0 {
		return result
	}
	sounding := in.Eval.Target
	if end := in.Eval.End; end > 0 {
		sounding = sounding[:min(len(sounding), int(end.Seconds()*RenderSampleRate))]
	}
	for _, r := range findReleases(sounding) {
		if in.Config.Verbose {
			fmt.Printf("Key release at %.2fs? (chance %.2f)\n", r.at.Seconds(), r.chance)
		}
		released := search.releasedAt(r.at)
		if f := released.best(ctx, in.Config.Verbose); len(f) > 0 && f[0].Fitness < found[0].Fitness {
			found, result.Eval = f, released.eval
		}
	}
	best := found[0]
	if result.Eval != nil {
		best, result.Eval = fineTuneRelease(ctx, result.Eval, best)
	}
	result.Cohort.Best = *best
	in.State.PairSets = found[1:]
	return result
}

// best returns patches of up to three pairs, best first, or nil if there was no time for any.
func (s *pairSearch) best(ctx context.Context, verbose bool) []*Candidate {
	cands, sets := s.candidates(ctx)
	if len(cands) == 0 {
		return nil
	}
	fits, _ := s.eval.FitnessBatch(ctx, cands)
	order := make([]int, len(cands))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return fits[order[i]] < fits[order[j]] })
	best := []*Candidate{cands[order[0]]}

	var promising [][]pairFit
	for _, i := range order[:min(len(order), correctStarts)] {
		promising = append(promising, sets[i])
	}
	best = append(best, s.correct(ctx, promising)...)
	sort.SliceStable(best, func(i, j int) bool { return best[i].Fitness < best[j].Fitness })
	if verbose {
		fmt.Printf("Pair search: best of %d candidates %.6f, corrected %.6f\n", len(cands), fits[order[0]], best[0].Fitness)
	}
	return best
}

// fineTuneRelease moves the key release a little, as it was only found to within a few frames.
func fineTuneRelease(ctx context.Context, eval *Evaluator, c *Candidate) (*Candidate, *Evaluator) {
	best, bestEval := c, eval
	for ms := time.Duration(-50); ms <= 50; ms += 10 {
		at := eval.Gate + ms*time.Millisecond
		if ms == 0 || at <= 0 || at >= eval.Dur || eval.End > 0 && at >= eval.End {
			continue
		}
		moved, e := c.Copy(), eval.releasedAt(at)
		if e.FitnessBatch(ctx, []*Candidate{moved}); moved.Fitness < best.Fitness {
			best, bestEval = moved, e
		}
	}
	return best, bestEval
}
