package match

import (
	"context"
	"math"
)

const (
	MaxCohortLen = 5
)

type ResultsCohort struct {
	Best     Candidate
	Timbral  [MaxCohortLen]Candidate
	Full     [MaxCohortLen]Candidate
	TimbralN int
	FullN    int
}

// CodebookMatchDetails provides metadata for the top codebook match.
type CodebookMatchDetails struct {
	Name      string  `json:"name"`
	Distance  float64 `json:"distance"`
	Algorithm int     `json:"algorithm"`
	Feedback  int     `json:"feedback"`
}

type MatcherState struct {
	NNCandidates  []*Candidate
	ClassifierMap map[uint8]int
	LiveOptBest   *Candidate
	LiveOpt       *LiveOptimizer // for permutation candidate generation in GA
	KNNMap        map[uint8]*Candidate // codebook best per algorithm, populated by CodebookSearch
	BeamResult    *PatchEvolution      // beam search result, populated by BeamSearch
	SeenBefore    bool                  // codebook match found with dist <= 1e-3
	BestMatch     *CodebookMatchDetails // best codebook match metadata
	PairSets      []*Candidate          // what PairSearch found, best first
}

type MatcherInput struct {
	Target    []float64
	Features  TargetFeatures
	Config    Config
	Eval      *Evaluator
	Cohort    *ResultsCohort
	Codebook  *Codebook
	TimbreCB  *TimbreCodebook
	State     *MatcherState
}

type MatcherResult struct {
	Cohort      ResultsCohort
	EarlyReturn bool
	Err         error
	Note        string     // how the step got there, for reports
	Eval        *Evaluator // replaces the shared one: the step found out when the key was let go
}

type Matcher interface {
	Name() string
	Run(ctx context.Context, in MatcherInput) MatcherResult
}

// rescore brings what earlier steps found up to date with a new evaluator.
func rescore(ctx context.Context, eval *Evaluator, cohort *ResultsCohort, state *MatcherState) {
	var cands []*Candidate
	if cohort.Best != EmptyCandidate {
		cands = append(cands, &cohort.Best)
	}
	for _, c := range state.KNNMap {
		cands = append(cands, c)
	}
	eval.ScoreViews(ctx, cands)
	*cohort = scoreCohort(ctx, eval, *cohort)
}

// scoreCohort scores everything a step returned on every view and lets each candidate compete
// in every list, whichever list the step put it in.
func scoreCohort(ctx context.Context, eval *Evaluator, in ResultsCohort) ResultsCohort {
	var cands []*Candidate
	seen := make(map[string]bool)
	add := func(c Candidate) {
		if c == EmptyCandidate || c.Fitness >= math.MaxFloat64 {
			return
		}
		if sig := string(c.Encode()); !seen[sig] {
			seen[sig] = true
			cands = append(cands, &c)
		}
	}
	add(in.Best)
	for i := 0; i < MaxCohortLen; i++ {
		if i < in.TimbralN {
			add(in.Timbral[i])
		}
		if i < in.FullN {
			add(in.Full[i])
		}
	}
	eval.ScoreViews(ctx, cands)

	out := ResultsCohort{Best: in.Best}
	for _, c := range cands {
		insertIntoCohort(out.Timbral[:], &out.TimbralN, *c, ScoreTimbre)
		insertIntoCohort(out.Full[:], &out.FullN, *c, ScoreTemporal)
	}
	return out
}

func (rc *ResultsCohort) Reconcile(other ResultsCohort) {
	if other.Best != EmptyCandidate && other.Best.Fitness < math.MaxFloat64 {
		if rc.Best == EmptyCandidate || other.Best.Fitness < rc.Best.Fitness {
			rc.Best = other.Best
		}
	}
	for i := 0; i < other.TimbralN; i++ {
		c := other.Timbral[i]
		if c == EmptyCandidate || c.Fitness >= math.MaxFloat64 {
			continue
		}
		insertIntoCohort(rc.Timbral[:], &rc.TimbralN, c, ScoreTimbre)
	}
	for i := 0; i < other.FullN; i++ {
		c := other.Full[i]
		if c == EmptyCandidate || c.Fitness >= math.MaxFloat64 {
			continue
		}
		insertIntoCohort(rc.Full[:], &rc.FullN, c, ScoreTemporal)
	}
}

func insertIntoCohort(slice []Candidate, count *int, c Candidate, scoreIdx int) {
	dist := c.Scores[scoreIdx]
	if math.IsNaN(dist) {
		return
	}
	sig := string(c.Encode())
	for i := 0; i < *count; i++ {
		if string(slice[i].Encode()) == sig {
			return
		}
	}
	if *count >= MaxCohortLen && dist >= slice[*count-1].Scores[scoreIdx] {
		return
	}
	pos := *count
	for i := 0; i < *count; i++ {
		if dist < slice[i].Scores[scoreIdx] {
			pos = i
			break
		}
	}
	if *count < MaxCohortLen {
		*count++
	}
	for i := *count - 1; i > pos; i-- {
		slice[i] = slice[i-1]
	}
	slice[pos] = c
	if *count > MaxCohortLen {
		*count = MaxCohortLen
	}
}
