package match

import (
	"context"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// Evaluator is the only place that scores candidates against the target. Every search step
// shares it, so their distances are directly comparable.
type Evaluator struct {
	Target    []float64 // RMS-normalized target audio
	TargetRMS float64   // Target level before normalization (<= 1e-4 disables the loudness penalty)
	Note      uint8
	Dur       time.Duration
	Gate      time.Duration // Key release time for targets that end early (0 = held for Dur)

	mel *PrecomputedTargetMel

	// Target side of the per-view scores, built on first use by ScoreViews.
	viewsOnce sync.Once
	temporal  TemporalTimbreSpec
	formants  []FormantPeak
}

// NewEvaluator prepares the target once for repeated scoring.
func NewEvaluator(target []float64, targetRMS float64, note uint8, dur time.Duration) *Evaluator {
	return &Evaluator{
		Target:    target,
		TargetRMS: targetRMS,
		Note:      note,
		Dur:       dur,
		mel:       ComputeTargetMel(target, RenderSampleRate),
	}
}

// Render plays the candidate the way the target was played: same note, same key release.
// The caller accounts for the render.
func (e *Evaluator) Render(c *Candidate) []float64 {
	if e.Gate > 0 {
		return RenderCandidateWithGate(c, e.Note, e.Gate, e.Dur)
	}
	return RenderCandidate(c, e.Note, e.Dur)
}

// held returns how long the key is down.
func (e *Evaluator) held() time.Duration {
	if e.Gate > 0 {
		return e.Gate
	}
	return e.Dur
}

// render returns the candidate's audio cut to the target length and RMS-normalized,
// plus its level before normalization. The caller accounts for the render.
func (e *Evaluator) render(c *Candidate) (norm []float64, rawRMS float64) {
	pcm := TrimOrPad(e.Render(c), len(e.Target))
	rawRMS, norm = CalcRMSAndNormalize(0.1, pcm)
	if e.Gate > 0 {
		// The target's level was measured while it sounded, so leave out the silence after it.
		rawRMS = CalcRMS(pcm[:min(len(pcm), int(e.Gate.Seconds()*RenderSampleRate))])
	}
	return norm, rawRMS
}

// fitness is the search objective: mel spectrogram distance plus a penalty for being too quiet.
func (e *Evaluator) fitness(norm []float64, rawRMS float64) float64 {
	dist := MelCosineDistanceCached(e.mel, norm, RenderSampleRate)
	if e.TargetRMS > 1e-4 {
		dist += CalcDBPenalty(rawRMS, e.TargetRMS)
	}
	return dist
}

// Fitness scores one candidate. It always renders, even once the render budget is spent.
func (e *Evaluator) Fitness(ctx context.Context, c *Candidate) float64 {
	countRenders(ctx, 1)
	return e.fitness(e.render(c))
}

// FitnessBatch scores candidates concurrently across CPU cores. Candidates left unscored
// because ctx was cancelled or the render budget is spent get math.MaxFloat64.
// Each candidate's Fitness is updated and its view scores are cleared, so a copy never keeps
// the scores of the patch it was mutated from.
func (e *Evaluator) FitnessBatch(ctx context.Context, candidates []*Candidate) ([]float64, []TargetFeatures) {
	n := len(candidates)
	results := make([]float64, n)
	features := make([]TargetFeatures, n)

	if !reserveRenders(ctx, n) {
		for i, c := range candidates {
			results[i] = math.MaxFloat64
			c.Fitness = math.MaxFloat64
			c.Scores = nanScores()
		}
		return results, features
	}

	parallelFor(n, func(i int) {
		if ctx.Err() != nil {
			results[i] = math.MaxFloat64
			return
		}
		norm, rawRMS := e.render(candidates[i])
		results[i] = e.fitness(norm, rawRMS)
		features[i] = ExtractBrightness(norm, RenderSampleRate)
	})
	for i, c := range candidates {
		c.Fitness = results[i]
		c.Scores = nanScores()
	}

	return results, features
}

// ScoreViews renders each candidate once and fills in Fitness plus one score per view of the
// sound. The views disagree on purpose: a patch can have the right spectrum but the wrong
// movement over time, or the reverse, and a single number hides which.
//
//	ScoreTimbre   - spectrum of the stable part, blind to envelopes and modulation
//	ScoreTemporal - spectrum per phase, loudness envelope and spectral flux over time
//	ScoreFormant  - resonance peaks (NaN if the target has none)
//
// Used to rank final results, so it always renders, even once the render budget is spent.
func (e *Evaluator) ScoreViews(ctx context.Context, candidates []*Candidate) {
	e.viewsOnce.Do(func() {
		e.temporal = ExtractTemporalTimbreSpec(e.Target, RenderSampleRate)
		e.formants = ExtractFormants(e.Target, RenderSampleRate, 4)
	})
	noteFreq := 440.0 * math.Pow(2, float64(int(e.Note)-69)/12.0)

	countRenders(ctx, len(candidates))
	parallelFor(len(candidates), func(i int) {
		c := candidates[i]
		norm, rawRMS := e.render(c)
		spec := ExtractTemporalTimbreSpec(norm, RenderSampleRate)
		c.Fitness = e.fitness(norm, rawRMS)
		c.Scores = nanScores()
		c.Scores[ScoreTimbre] = cosineSpecDistance(e.temporal.StaticSpec, spec.StaticSpec)
		c.Scores[ScoreTemporal] = TemporalTimbreDistance(e.temporal, spec)
		if len(e.formants) > 0 {
			c.Scores[ScoreFormant] = FormantDistance(e.formants, PredictSpectralPeaks(c, noteFreq))
		}
	})
}

// parallelFor runs fn(0..n-1) across CPU cores and waits for all of them.
func parallelFor(n int, fn func(i int)) {
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := min(runtime.GOMAXPROCS(0), n); w > 0; w-- {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := int(next.Add(1)) - 1; i < n; i = int(next.Add(1)) - 1 {
				fn(i)
			}
		}()
	}
	wg.Wait()
}
