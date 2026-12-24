package match

import (
	"context"
	"fmt"
	"math"
)

type HillClimbStep struct{}

func (s *HillClimbStep) Name() string { return "HillClimbStep" }

func (s *HillClimbStep) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	cfg := in.Config

	if in.Cohort.Best == EmptyCandidate || in.Cohort.Best.Fitness >= math.MaxFloat64 {
		return result
	}

	best := in.Cohort.Best
	gaBestDist := best.Fitness

	liveOpt := newLiveOptimizer(ctx, in.Eval, &best, 500, cfg.Verbose).WithRNG(newStreamRNG(cfg.Seed, s.Name()))
	finalPatch := liveOpt.Run()
	finalDist := liveOpt.bestDist

	diffOpt := newDiffOptimizer(ctx, in.Eval, finalPatch, 5, cfg.Verbose)
	diffPatch := diffOpt.RunAlternating(3)
	if diffOpt.bestDist < finalDist {
		finalPatch = diffPatch
		finalDist = diffOpt.bestDist
	}

	if cfg.Verbose {
		fmt.Printf("[%dms] Phase 3 final distance: %.6f (GA was: %.6f)\n", logMs(), finalDist, gaBestDist)
	}

	finalDistBlended := in.Eval.Fitness(ctx, finalPatch)
	if finalDistBlended < gaBestDist {
		result.Cohort.Best = *finalPatch
		result.Cohort.Best.Fitness = finalDistBlended
	}
	return result
}
