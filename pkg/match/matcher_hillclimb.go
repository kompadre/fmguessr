package match

import (
	"context"
	"fmt"
	"math"
)

const climbRounds = 40

type HillClimbStep struct{}

func (s *HillClimbStep) Name() string { return "HillClimbStep" }

func (s *HillClimbStep) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	cfg := in.Config

	if in.Cohort.Best == EmptyCandidate || in.Cohort.Best.Fitness >= math.MaxFloat64 {
		return result
	}

	best := groupClimb(ctx, in.Eval, &in.Cohort.Best, climbRounds, newStreamRNG(cfg.Seed, s.Name()))
	if cfg.Verbose {
		fmt.Printf("[%dms] Hill climb: %.6f (was %.6f)\n", logMs(), best.Fitness, in.Cohort.Best.Fitness)
	}
	if best.Fitness < in.Cohort.Best.Fitness {
		result.Cohort.Best = *best
	}
	return result
}
