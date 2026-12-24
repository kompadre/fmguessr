package match

import (
	"context"
	"fmt"
	"math"
	"sort"
)

func finalize(
	ctx context.Context,
	cohort *ResultsCohort,
	pool *CandidatePool,
	state *MatcherState,
	eval *Evaluator,
	cfg Config,
) Result {
	best := cohort.Best
	if best == EmptyCandidate || best.Fitness >= math.MaxFloat64 {
		poolBest := pool.Best()
		if poolBest != EmptyCandidate {
			best = poolBest
		}
	}
	if best == EmptyCandidate || best.Fitness >= math.MaxFloat64 {
		best = *DecodeVoicePatch(epiano)
		best.Fitness = eval.Fitness(ctx, &best)
	}

	seen := make(map[string]bool)
	var topN []*Candidate
	addUnique := func(c *Candidate) {
		if c == nil || c.Fitness >= math.MaxFloat64 {
			return
		}
		sig := string(c.Encode())
		if !seen[sig] {
			seen[sig] = true
			topN = append(topN, c)
		}
	}

	// Add copies: calibration below must not alter the per-view lists.
	first := best
	addUnique(&first)
	for i := 0; i < cohort.TimbralN; i++ {
		c := cohort.Timbral[i]
		addUnique(&c)
	}
	for i := 0; i < cohort.FullN; i++ {
		c := cohort.Full[i]
		addUnique(&c)
	}
	for i := 0; i < cohort.FormantN; i++ {
		c := cohort.Formant[i]
		addUnique(&c)
	}
	for _, nc := range state.NNCandidates {
		c := *nc
		addUnique(&c)
	}
	for i := 0; i < pool.N; i++ {
		c := pool.Slots[i]
		if c != EmptyCandidate {
			addUnique(&c)
		}
	}

	// Sort by Fitness (mel distance) so top-32 is ordered by quality
	sort.Slice(topN, func(i, j int) bool {
		return topN[i].Fitness < topN[j].Fitness
	})

	if len(topN) > 32 {
		topN = topN[:32]
	}

	// Calibration changes the patches, so score what is actually exported, then re-rank.
	countRenders(ctx, len(topN))
	for _, c := range topN {
		c.CalibrateCarrierLevels(eval.TargetRMS, cfg.MIDINote, cfg.RenderDur)
	}
	eval.ScoreViews(ctx, topN)
	sort.SliceStable(topN, func(i, j int) bool {
		return topN[i].Fitness < topN[j].Fitness
	})
	best = *topN[0]

	timbralTop5 := make([]*Candidate, 0, cohort.TimbralN)
	for i := 0; i < cohort.TimbralN; i++ {
		c := cohort.Timbral[i]
		timbralTop5 = append(timbralTop5, &c)
	}
	fullTop5 := make([]*Candidate, 0, cohort.FullN)
	for i := 0; i < cohort.FullN; i++ {
		c := cohort.Full[i]
		fullTop5 = append(fullTop5, &c)
	}
	formantTop5 := make([]*Candidate, 0, cohort.FormantN)
	for i := 0; i < cohort.FormantN; i++ {
		c := cohort.Formant[i]
		formantTop5 = append(formantTop5, &c)
	}

	favorites := findFavorites(timbralTop5, fullTop5)
	if cfg.Verbose && len(favorites) > 0 {
		fmt.Printf("Favorites (in both cohorts): %d candidates\n", len(favorites))
	}

	reportProgress(cfg, 100, "Completed")

	return Result{
		Best:        &best,
		BestDist:    best.Fitness,
		Top:         topN,
		TimbralTop5: timbralTop5,
		FullTop5:    fullTop5,
		Favorites:   favorites,
		FormantTop5: formantTop5,
		SeenBefore:  state.SeenBefore,
		BestMatch:   state.BestMatch,
	}
}
