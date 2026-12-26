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
	Target    []float64 // RMS-normalized target audio without rumble
	TargetRMS float64   // Target level before normalization (<= 1e-4 disables the loudness penalty)
	Note      uint8
	Dur       time.Duration
	Gate      time.Duration // Key release time (0 = held for Dur)
	End       time.Duration // When the target falls silent (0 = sounds for all of Dur)

	sound *soundTarget
	bend  *unbender // the target's pitch envelope; nil = steady pitch
	clean bool      // the target has no noise, see steadyFeedback
	fast  bool      // noise has to be fast enough to sound smooth, see fastNoise

	// Target side of the per-view scores, built on first use by ScoreViews.
	viewsOnce sync.Once
	temporal  TemporalTimbreSpec
}

// NewEvaluator prepares the target once for repeated scoring.
func NewEvaluator(target []float64, targetRMS float64, note uint8, dur time.Duration) *Evaluator {
	target = NormalizeRMS(RemoveRumble(target, RenderSampleRate))
	return &Evaluator{
		Target:    target,
		TargetRMS: targetRMS,
		Note:      note,
		Dur:       dur,
		sound:     newSoundTarget(target, note),
	}
}

// releasedAt returns an evaluator for the same target that lets the key go at another time.
func (e *Evaluator) releasedAt(gate time.Duration) *Evaluator {
	return &Evaluator{
		Target: e.Target, TargetRMS: e.TargetRMS, Note: e.Note, Dur: e.Dur, Gate: gate, End: e.End,
		sound: e.sound, bend: e.bend, clean: e.clean, fast: e.fast,
	}
}

// forFinish returns an evaluator for the same target that allows no chopped noise.
func (e *Evaluator) forFinish() *Evaluator {
	finish := e.releasedAt(e.Gate)
	finish.fast = true
	return finish
}

// forAttack returns an evaluator for the same target to which the attack matters most. Its scores
// do not compare with those of any other evaluator.
func (e *Evaluator) forAttack() *Evaluator {
	sharp := e.releasedAt(e.Gate)
	sound, attack := *e.sound, *e.sound.attack
	attack.weight = lastAttackWeight
	sound.attack, sharp.sound = &attack, &sound
	return sharp
}

// hearsRelease tells whether the target still sounds after the key is let go.
func (e *Evaluator) hearsRelease() bool {
	return e.Gate > 0 && (e.End == 0 || e.Gate < e.End)
}

// Render plays the candidate the way the target was played: same note, same key release.
// The caller accounts for the render.
func (e *Evaluator) Render(c *Candidate) []float64 {
	if e.Gate > 0 {
		return RenderCandidateWithGate(c, e.Note, e.Gate, e.Dur)
	}
	return RenderCandidate(c, e.Note, e.Dur)
}

// render returns the candidate's audio cut to the target length and RMS-normalized,
// plus its level before normalization. The caller accounts for the render.
func (e *Evaluator) render(c *Candidate) (norm []float64, rawRMS float64) {
	pcm := RemoveRumble(TrimOrPad(e.Render(c), len(e.Target)), RenderSampleRate)
	rawRMS, norm = CalcRMSAndNormalize(0.1, pcm)
	if e.End > 0 {
		// The target's level was measured while it sounded, so leave out the silence after it.
		rawRMS = CalcRMS(pcm[:min(len(pcm), int(e.End.Seconds()*RenderSampleRate))])
	}
	return norm, rawRMS
}

// fitness is the search objective: spectrum and loudness over time, plus a small penalty for
// being much quieter than the target (a volume knob fixes that, a wrong sound it does not).
func (e *Evaluator) fitness(norm []float64, rawRMS float64) float64 {
	dist := e.sound.distance(norm)
	if e.TargetRMS > 1e-4 {
		dist += 0.05 * CalcDBPenalty(rawRMS, e.TargetRMS)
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
//
// Used to rank final results, so it always renders, even once the render budget is spent.
func (e *Evaluator) ScoreViews(ctx context.Context, candidates []*Candidate) {
	e.viewsOnce.Do(func() {
		e.temporal = ExtractTemporalTimbreSpec(e.Target, RenderSampleRate)
	})

	countRenders(ctx, len(candidates))
	parallelFor(len(candidates), func(i int) {
		c := candidates[i]
		norm, rawRMS := e.render(c)
		spec := ExtractTemporalTimbreSpec(norm, RenderSampleRate)
		c.Fitness = e.fitness(norm, rawRMS)
		c.Scores = nanScores()
		c.Scores[ScoreTimbre] = cosineSpecDistance(e.temporal.StaticSpec, spec.StaticSpec)
		c.Scores[ScoreTemporal] = TemporalTimbreDistance(e.temporal, spec)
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
