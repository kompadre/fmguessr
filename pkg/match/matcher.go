package match

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"
)

// Config holds optimization parameters.
type Config struct {
	RenderDur    time.Duration
	MIDINote     uint8
	NoteFreq     float64 // User-specified note frequency (0 = use detected F0)
	DetuneCents  float64 // Tuning of the target relative to MIDINote; corrected before matching
	CodebookPath string  // Path to pre-indexed dx7_codebook.bin (optional)
	ModelPath    string  // Path to ONNX model for NN prediction (optional)
	ModelData    []byte  // Optional: raw ONNX model bytes (overrides ModelPath)
	Verbose      bool
	GA           GAConfig
	ProgressCallback func(percent int, phase string) // Optional callback for API server progress reporting

	// Constructive Beam Search (experimental)
	UseBeamSearch  bool // Enable the 6-step constructive beam builder
	BeamWidth      int  // K best candidates per step (default 4)
	BeamMaxRenders int  // Render budget cap (default 20000)

	// CSPOA: Codebook-Seeded Progressive Operator Attachment (explorative)
	CSPOA CSPOAConfig

	// Patch Classifier: standalone NN that classifies patches from codebook
	ClassifierPath  string // Path to patch classifier ONNX model (optional)

	// Seed drives every random choice in the search. Same seed, target and config = same patch.
	Seed int64

	// MaxRenders stops the search after this many renders (0 = unlimited). Unlike a
	// deadline on Ctx, it keeps runs repeatable.
	MaxRenders int

	// Ctx for cancellation/budget. If nil, a default context is used.
	// Cancel or set deadline to stop matching early.
	Ctx context.Context

	// Steps names the steps to run, in pipeline order (nil = defaultSteps).
	Steps []string

	// OnStep, if set, is called after every step, failed ones included.
	OnStep func(StepReport)

	// Optimization budget: skip expensive optimization on candidates
	// whose distance exceeds bestKnown * (1 + OptMargin).
	// Default 0.3 = allow optimization up to 30% worse than best.
	OptMargin float64
}

// StepReport says what one pipeline step cost and what it gained.
type StepReport struct {
	Name          string
	Renders       int
	Elapsed       time.Duration
	Before, After float64   // best fitness; math.MaxFloat64 = nothing found yet
	Gate          time.Duration // when the key is let go, as far as known after the step; 0 = held
	Best          Candidate // best patch after the step
	Note          string    // how it got there, if the step says so
	Err           error     // the step failed and contributed nothing
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{
		RenderDur: 2 * time.Second,
		MIDINote:  60,
		Verbose:   false,
		GA:        DefaultGAConfig(),
		OptMargin: 0.3,
		Seed:      1,
	}
}

// Result holds the output of the optimization.
type Result struct {
	Best        *Candidate
	BestDist    float64
	Renders     int          // Synth renders used by this run
	Gate        time.Duration // When the key is let go in the target (0 = held)
	Top         []*Candidate // Top 32 candidates for .syx export
	TimbralTop5 []*Candidate // Top 5 by static timbre distance (deduplicated)
	FullTop5    []*Candidate // Top 5 by temporal distance (deduplicated)
	Favorites   []*Candidate // Candidates appearing in both TimbralTop5 and FullTop5
	SeenBefore  bool                  // codebook match found with dist <= 1e-3
	BestMatch   *CodebookMatchDetails // best codebook match metadata
}

func reportProgress(cfg Config, percent int, phase string) {
	if cfg.ProgressCallback != nil {
		cfg.ProgressCallback(percent, phase)
	}
}

var runStart time.Time

func logElapsed(cfg Config, format string, args ...interface{}) {
	if cfg.Verbose {
		fmt.Printf("[%dms] "+format, append([]interface{}{logMs()}, args...)...)
	}
}

// logMs returns milliseconds since runStart. Available to all package files.
func logMs() int64 {
	if runStart.IsZero() {
		return 0
	}
	return time.Since(runStart).Milliseconds()
}

// loadedCodebooks holds codebooks loaded once at the start of Run().
// All pipeline stages share these references instead of re-loading from disk.
type loadedCodebooks struct {
	fp     *Codebook        // fingerprint codebook (may be nil)
	timbre *TimbreCodebook  // timbre codebook (may be nil)
}

// loadCodebooksOnce loads both codebooks from disk exactly once.
func loadCodebooksOnce(codebookPath string, verbose bool) loadedCodebooks {
	var cb loadedCodebooks
	if codebookPath == "" {
		return cb
	}

	// Fingerprint codebook
	fp, fpErr := LoadCodebook(codebookPath)
	if fpErr != nil {
		if verbose {
			fmt.Printf("Warning: could not load fingerprint codebook: %v\n", fpErr)
		}
	} else if len(fp.Entries) > 0 {
		cb.fp = fp
		if verbose {
			fmt.Printf("Loaded fingerprint codebook: %d entries\n", len(fp.Entries))
		}
	}

	// Timbre codebook (auto-derived path: *_timbre.bin)
	timbrePath := codebookPath
	if len(codebookPath) > 4 && codebookPath[len(codebookPath)-4:] == ".bin" {
		timbrePath = codebookPath[:len(codebookPath)-4] + "_timbre.bin"
	} else {
		timbrePath = codebookPath + "_timbre.bin"
	}
	if tc, err := LoadTimbreCodebook(timbrePath); err == nil && len(tc.Entries) > 0 {
		cb.timbre = tc
		if verbose {
			fmt.Printf("Loaded timbre codebook: %d entries\n", len(tc.Entries))
		}
	} else if verbose && codebookPath != "" {
		if err != nil {
			fmt.Printf("Note: timbre codebook not loaded: %v\n", err)
		}
	}

	return cb
}

// LibraryEntries loads the codebook for browsing. The entries are read only.
func LibraryEntries(codebookPath string) []CodebookEntry {
	if cb := loadCodebooksOnce(codebookPath, false).fp; cb != nil {
		return cb.Entries
	}
	return nil
}

// defaultSteps is what finds the best patches for the renders it takes. The benchmark gave the
// other steps no part in that: with the same number of renders, these beat all of the older ones
// together on 37 of 40 sounds. Those run only when Config.Steps names them.
var defaultSteps = []string{"CodebookSearch", "PairSearch", "Movement", "Isles"}

// Run executes the matching pipeline: codebook search → pair search → movement → isles, or
// whatever Config.Steps names. Each step is a Matcher that returns partial results reconciled
// into a shared ResultsCohort.
func Run(target []float64, features TargetFeatures, cfg Config) Result {
	runStart = time.Now()

	if cfg.Verbose {
		printFeatures(features)
	}

	if cfg.DetuneCents != 0 {
		target = Retune(target, -cfg.DetuneCents)
	}

	targetRMS := features.TargetRMS
	if targetRMS <= 0 {
		targetRMS = CalcRMS(target)
	}
	gate := time.Duration(0)
	if end, cutOff := NoteEnd(RemoveRumble(target, RenderSampleRate), RenderSampleRate); end < len(target) {
		held := time.Duration(end) * time.Second / RenderSampleRate
		if cutOff {
			// Nobody knows how it would have gone on: compare only what was recorded.
			target = NormalizeRMS(target[:end])
			cfg.RenderDur = held
		} else {
			gate = held
		}
		if cfg.Verbose {
			fmt.Printf("Target ends after %.2fs (cut off: %v)\n", held.Seconds(), cutOff)
		}
	}
	eval := NewEvaluator(target, targetRMS, cfg.MIDINote, cfg.RenderDur)
	eval.Gate, eval.End = gate, gate // until a step hears an earlier release
	eval.clean = !isNoisy(eval.Target, cfg.MIDINote)
	if features.Bend != [8]byte{} {
		if eval.bend = newUnbender(features.Bend, len(eval.Target)); eval.bend != nil {
			eval.bend.hidden = features.BendHidden
		}
	}

	ctx := cfg.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, meter := withRenderMeter(ctx, cfg.MaxRenders)
	defer meter.cancel()

	cbs := loadCodebooksOnce(cfg.CodebookPath, cfg.Verbose)
	cb := cbs.fp
	timbreCB := cbs.timbre

	cohort := ResultsCohort{}
	state := MatcherState{}

	type stepDef struct {
		matcher    Matcher
		startPct   int
	}
	steps := []stepDef{
		{&CodebookSearch{}, 0},
		{&PairSearch{}, 10},
		{&Movement{}, 18},
		{&NNPredict{}, 20},
		{&NNRefine{}, 25},
		{&BeamSearch{}, 35},
		{&CSPOAStep{}, 40},
		{&ClassifierStep{}, 45},
		{&GAStep{}, 50},
		{&HillClimbStep{}, 80},
		{&Isles{}, 25},
		{&RandomSearch{}, 50},
	}
	if cfg.Steps == nil {
		cfg.Steps = defaultSteps
	}

	bestFitness := func() float64 {
		if cohort.Best == EmptyCandidate {
			return math.MaxFloat64
		}
		return cohort.Best.Fitness
	}

	for _, sd := range steps {
		if !slices.Contains(cfg.Steps, sd.matcher.Name()) {
			continue
		}
		reportProgress(cfg, sd.startPct, fmt.Sprintf("Running: %s", sd.matcher.Name()))

		in := MatcherInput{
			Target:    target,
			Features:  features,
			Config:    cfg,
			Eval:      eval,
			Cohort:    &cohort,
			Codebook:  cb,
			TimbreCB:  timbreCB,
			State:     &state,
		}

		start, rendersBefore, before := time.Now(), meter.used.Load(), bestFitness()
		result := sd.matcher.Run(ctx, in)
		report := func() {
			if cfg.OnStep != nil {
				cfg.OnStep(StepReport{
					Name:    sd.matcher.Name(),
					Renders: int(meter.used.Load() - rendersBefore),
					Elapsed: time.Since(start),
					Before:  before,
					Gate:    eval.Gate,
					Note:    result.Note,
					After:   bestFitness(),
					Best:    cohort.Best,
					Err:     result.Err,
				})
			}
		}

		if result.Err != nil {
			report()
			if cfg.Verbose {
				fmt.Printf("Step %s: %v (skipping)\n", sd.matcher.Name(), result.Err)
			}
			continue
		}

		if result.Eval != nil {
			eval = result.Eval
			rescore(ctx, eval, &cohort, &state)
		}
		cohort.Reconcile(scoreCohort(ctx, eval, result.Cohort))
		report()

		if result.EarlyReturn {
			if cfg.Verbose {
				fmt.Printf("Step %s: early return\n", sd.matcher.Name())
			}
			break
		}
	}

	result := finalize(ctx, &cohort, &state, eval, cfg)
	result.Renders = int(meter.used.Load())
	result.Gate = eval.Gate
	return result
}

// findFavorites returns candidates that appear in both lists (by encoded patch signature).
func findFavorites(timbral, full []*Candidate) []*Candidate {
	fullSet := make(map[string]bool, len(full))
	for _, c := range full {
		fullSet[string(c.Encode())] = true
	}
	var favs []*Candidate
	for _, c := range timbral {
		if fullSet[string(c.Encode())] {
			favs = append(favs, c)
		}
	}
	return favs
}

// checkExactMatch returns true if any island has found a match <= 0.0001.
func checkExactMatch(islandGAs []*GA) bool {
	for _, ga := range islandGAs {
		if ga != nil && ga.bestEverFit <= 1e-4 {
			return true
		}
	}
	return false
}

func printFeatures(f TargetFeatures) {
	fmt.Println("--- Target Features ---")
	if f.F0 > 0 {
		fmt.Printf("  F0: %.1f Hz (confidence: %.2f)\n", f.F0, f.F0Confidence)
	}
	fmt.Printf("  Attack: %.1f ms, Decay: %.1f ms, Sustain: %.2f, Release: %.1f ms\n",
		f.AttackMs, f.DecayMs, f.SustainLevel, f.ReleaseMs)
	fmt.Printf("  Brightness: %.2f, Harmonicity: %.2f\n", f.BrightnessScore, f.Harmonicity)
	fmt.Printf("  Spectral centroid: %.0f Hz\n", f.SpectralCentroidHz)
	if len(f.FrequencyRatios) > 0 {
		fmt.Printf("  Frequency ratios: %v\n", f.FrequencyRatios)
	}
	fmt.Println("-----------------------")
}
