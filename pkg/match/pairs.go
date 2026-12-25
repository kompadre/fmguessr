package match

import (
	"context"
	"math"
	"sort"
	"time"
)

// Pair search takes the target apart into up to three carrier+modulator pairs, the 2+2+2 layout
// of DX7 algorithm 5. Only carriers add up in FM, so the building block is a pair, and pairs are
// subtracted as spectra, never as waveforms. Each frame of the target picks the modulator level
// that explains it best; that gives every pair a loudness and a brightness curve, which are then
// fitted with DX7 envelopes.

const (
	pairAlgorithm = 4 // DX7 algorithm 5
	pairFeedback  = 6
	pairRenderDur = 400 * time.Millisecond
	levelStepDB   = 0.7526 // one step of a DX7 level
)

var (
	pairModLevels  = []uint8{0, 45, 55, 62, 68, 74, 80, 86, 92, 99}
	pairCarriers   = []uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14}
	pairModulators = []uint8{0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 14, 17, 21}
)

// pairTuning is one carrier/modulator tuning with its steady spectrum at every modulator level.
type pairTuning struct {
	carrier, modulator, feedback uint8

	spectra [][]float64 // weighted like the target
	norms   []float64
}

// pairFit is how one tuning explains (part of) the target.
type pairFit struct {
	tuning    *pairTuning
	gain      []float64 // per frame, relative to a carrier at full level
	level     []float64 // per frame, modulator output level
	explained float64
}

// pairOp holds the settings of one operator. Operators are indexed as in the patch: 0 = Op6.
type pairOp struct {
	coarse, level uint8
	env           [8]uint8 // R1-R4, L1-L4
}

func pairPatch(ops [6]pairOp, feedback uint8) *Candidate {
	voice := InitVoice().Encode()
	for i, op := range ops {
		b := voice[i*17 : (i+1)*17]
		copy(b, op.env[:])
		b[12] = 7 << 3 // no detune
		b[14], b[15], b[16] = op.level, op.coarse<<1, 0
	}
	voice[110], voice[111] = pairAlgorithm, feedback|8
	return DecodeVoicePatch(voice)
}

// pairSearch is the target as the pairs get to see it: with its pitch envelope undone.
type pairSearch struct {
	eval    *Evaluator
	steady  *soundTarget
	tunings []*pairTuning // rendered on first use
}

// releasedAt returns a search that lets the key go at another time.
func (s *pairSearch) releasedAt(gate time.Duration) *pairSearch {
	return &pairSearch{eval: s.eval.releasedAt(gate), steady: s.steady, tunings: s.tunings}
}

func newPairSearch(eval *Evaluator) *pairSearch {
	s := &pairSearch{eval: eval, steady: eval.sound}
	if eval.bend != nil {
		s.steady = soundTargetFrom(eval.sound.bands, s.unbent(eval.Target), eval.sound.level)
	}
	return s
}

// spectra returns the spectra of a rendered patch, comparable with those of the steady target.
func (s *pairSearch) spectra(audio []float64) [][]float64 {
	if s.eval.bend == nil || s.eval.bend.hidden { // the patch has no pitch envelope
		return s.eval.sound.bands.spectra(audio)
	}
	return s.unbent(audio)
}

// unbent undoes the target's pitch envelope in a sound, but keeps its time.
func (s *pairSearch) unbent(audio []float64) [][]float64 {
	bands, bend := s.eval.sound.bands, s.eval.bend
	centers := make([]int, len(audio)/bands.hop+1)
	for t := range centers {
		centers[t] = bend.position(t * bands.hop)
	}
	return bands.spectraAt(bend.audio(audio), centers)
}

// patch is pairsToPatch plus the pitch envelope.
func (s *pairSearch) patch(pairs []pairFit) (*Candidate, []pairFit) {
	c, played := pairsToPatch(pairs, s.eval.sound.bands.hop, s.release())
	c = s.tame(c)
	if s.eval.bend != nil && !s.eval.bend.hidden {
		c = withPitchEnv(c, s.eval.bend.env)
	}
	return c, played
}

// tame keeps the feedback of op 6 stable if the target is clean.
func (s *pairSearch) tame(c *Candidate) *Candidate {
	if !s.eval.clean {
		return c
	}
	voice := c.Encode()
	steadyFeedback(voice, s.eval.Note)
	return DecodeVoicePatch(voice)
}

func withPitchEnv(c *Candidate, env [8]byte) *Candidate {
	voice := c.Encode()
	copy(voice[voicePitchRates:], env[:])
	return DecodeVoicePatch(voice)
}

// target is the part that pairs are fitted to: as long as it sounds.
func (s *pairSearch) target() [][]float64 {
	target := s.steady.spec
	if end := s.eval.End; end > 0 {
		target = target[:min(len(target), int(end.Seconds()*RenderSampleRate)/s.steady.bands.hop+1)]
	}
	return target
}

// release returns the sample at which the key is let go, or 0 if that is not heard.
func (s *pairSearch) release() int {
	if !s.eval.hearsRelease() {
		return 0
	}
	return int(s.eval.Gate.Seconds() * RenderSampleRate)
}

// candidates returns patches made of one, two and three pairs, and the pairs behind each.
func (s *pairSearch) candidates(ctx context.Context) ([]*Candidate, [][]pairFit) {
	target := s.target()
	if s.tunings == nil {
		s.tunings = s.renderTunings(ctx)
	}
	tunings := s.tunings
	if ctx.Err() != nil {
		return nil, nil
	}

	// Greedy, but keep several first and second picks alive: the best single pair is often not
	// part of the best three.
	var sets [][]pairFit
	for _, a := range bestPairs(target, tunings, false, 6) {
		afterA := a.subtractFrom(target)
		sets = append(sets, []pairFit{a})
		for _, b := range bestPairs(afterA, tunings, a.tuning.feedback > 0, 3) {
			fb := a.tuning.feedback > 0 || b.tuning.feedback > 0
			c := bestPairs(b.subtractFrom(afterA), tunings, fb, 1)
			sets = append(sets, []pairFit{a, b}, []pairFit{a, b, c[0]})
		}
	}

	out := make([]*Candidate, len(sets))
	parallelFor(len(sets), func(i int) {
		// Refit each pair to what the others leave over.
		for round := 0; round < 2 && len(sets[i]) > 1; round++ {
			for j := range sets[i] {
				rest := target
				for k, other := range sets[i] {
					if k != j {
						rest = other.subtractFrom(rest)
					}
				}
				sets[i][j] = sets[i][j].tuning.fit(rest)
			}
		}
		out[i], _ = s.patch(sets[i])
	})
	return out, sets
}

// pairSearchCost is what the library of pairs costs in full-length renders.
func pairSearchCost(dur time.Duration) int {
	n := 2 * len(pairCarriers) * len(pairModulators) * len(pairModLevels)
	return int(float64(n) * math.Min(1, pairRenderDur.Seconds()/dur.Seconds()))
}

func (s *pairSearch) renderTunings(ctx context.Context) []*pairTuning {
	const (
		from = RenderSampleRate / 10
		to   = RenderSampleRate * 3 / 10
	)
	// An operator above half the sample rate folds back as an unrelated tone.
	eval, bands, weights := s.eval, s.steady.bands, s.steady.weights
	highest := 0.45 * RenderSampleRate / (440 * math.Exp2((float64(eval.Note)-69)/12))
	var tunings []*pairTuning
	for _, fb := range []uint8{0, pairFeedback} {
		for _, c := range pairCarriers {
			for _, m := range pairModulators {
				if float64(max(c, m)) > highest {
					continue
				}
				tunings = append(tunings, &pairTuning{carrier: c, modulator: m, feedback: fb,
					spectra: make([][]float64, len(pairModLevels)), norms: make([]float64, len(pairModLevels))})
			}
		}
	}
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	n := len(tunings) * len(pairModLevels)
	countRenders(ctx, pairSearchCost(eval.Dur))
	parallelFor(n, func(i int) {
		if ctx.Err() != nil {
			return
		}
		t, l := tunings[i/len(pairModLevels)], i%len(pairModLevels)
		patch := s.tame(pairPatch([6]pairOp{
			{coarse: t.modulator, level: pairModLevels[l], env: held},
			{coarse: t.carrier, level: 99, env: held},
		}, t.feedback))
		rows := bands.spectra(RenderCandidate(patch, eval.Note, pairRenderDur)[from:to])
		rows = rows[len(rows)/2-1 : len(rows)/2+2] // the middle, clear of the padding
		mean, norm := make([]float64, len(weights)), 0.0
		for b := range mean {
			for _, row := range rows {
				mean[b] += row[b] * weights[b] / float64(len(rows))
			}
			norm += mean[b] * mean[b]
		}
		t.spectra[l], t.norms[l] = mean, math.Sqrt(norm)
	})
	return tunings
}

// spectrum returns the pair's spectrum at a modulator level, interpolating between the rendered ones.
func (t *pairTuning) spectrum(level float64) []float64 {
	i := 0
	for i < len(pairModLevels)-1 && float64(pairModLevels[i+1]) <= level {
		i++
	}
	below := float64(pairModLevels[i])
	if i == len(pairModLevels)-1 || level <= below {
		return t.spectra[i]
	}
	f := (level - below) / (float64(pairModLevels[i+1]) - below)
	out := make([]float64, len(t.spectra[i]))
	for b := range out {
		out[b] = t.spectra[i][b]*(1-f) + t.spectra[i+1][b]*f
	}
	return out
}

// fit lets every frame choose its modulator level and gain.
func (t *pairTuning) fit(target [][]float64) pairFit {
	f := pairFit{tuning: t, gain: make([]float64, len(target)), level: make([]float64, len(target))}
	for i, row := range target {
		best := 0.0
		for l, spectrum := range t.spectra {
			if t.norms[l] < 1e-9 {
				continue
			}
			dot := 0.0
			for b, v := range spectrum {
				dot += v * row[b]
			}
			if dot /= t.norms[l]; dot > best {
				best = dot
				f.gain[i], f.level[i] = dot/t.norms[l], float64(pairModLevels[l])
			}
		}
		f.explained += best * best
	}
	return f
}

func (f pairFit) subtractFrom(target [][]float64) [][]float64 {
	out := make([][]float64, len(target))
	for i, row := range target {
		out[i] = make([]float64, len(row))
		for b, v := range f.tuning.spectrum(f.level[i]) {
			out[i][b] = math.Max(0, row[b]-f.gain[i]*v)
		}
	}
	return out
}

// bestPairs returns the n tunings that explain most of the target. Algorithm 5 has one feedback
// loop, so once a pair uses it, the others have to do without.
func bestPairs(target [][]float64, tunings []*pairTuning, feedbackUsed bool, n int) []pairFit {
	fits := make([]pairFit, len(tunings))
	parallelFor(len(tunings), func(i int) {
		fits[i].tuning = tunings[i]
		if tunings[i].feedback == 0 || !feedbackUsed {
			fits[i] = tunings[i].fit(target)
		}
	})
	sort.SliceStable(fits, func(i, j int) bool { return fits[i].explained > fits[j].explained })
	return fits[:n]
}

// pairsToPatch also returns the curves the patch really plays: DX7 envelopes cannot follow
// every curve. release is the sample at which the key is let go, 0 = never.
func pairsToPatch(pairs []pairFit, hop, release int) (*Candidate, []pairFit) {
	played := make([]pairFit, len(pairs))
	loudest := 1e-9
	for _, p := range pairs {
		for _, g := range p.gain {
			loudest = math.Max(loudest, g)
		}
	}
	var ops [6]pairOp
	feedback := uint8(0)
	free := []int{2, 4, 0} // Op6, the feedback operator, goes last
	for k, p := range pairs {
		var at int
		if p.tuning.feedback > 0 {
			at, feedback = 0, p.tuning.feedback
		} else {
			at, free = free[0], free[1:]
		}

		peak, brightest := 1e-9, 0.0
		for _, g := range p.gain {
			peak = math.Max(peak, g)
		}
		for i, g := range p.gain {
			if g > 0.1*peak {
				brightest = math.Max(brightest, p.level[i])
			}
		}
		brightest = math.Round(brightest)
		n := len(p.gain)
		gainDB, gainWeight := make([]float64, n), make([]float64, n)
		modDB, modWeight := make([]float64, n), make([]float64, n)
		for i, g := range p.gain {
			gainDB[i] = math.Max(-60, 20*math.Log10(g/peak+1e-9))
			gainWeight[i] = g/peak + 0.1
			modDB[i] = math.Max(-60, math.Min(0, p.level[i]-brightest)*levelStepDB)
			modWeight[i] = g/peak + 0.01
		}
		modulator := pairOp{coarse: p.tuning.modulator, level: uint8(brightest), env: fitEnvelope(modDB, modWeight, hop, release, true)}
		level := math.Max(0, math.Round(99+20*math.Log10(peak/loudest)/levelStepDB))
		carrier := pairOp{coarse: p.tuning.carrier, level: uint8(level), env: fitEnvelope(gainDB, gainWeight, hop, release, false)}
		ops[at], ops[at+1] = modulator, carrier

		real := pairFit{tuning: p.tuning, gain: make([]float64, n), level: make([]float64, n)}
		simulateEnvelope(carrier.env, real.gain, hop, release)
		simulateEnvelope(modulator.env, real.level, hop, release)
		for i := range real.gain {
			real.gain[i] = math.Pow(10, (real.gain[i]+(level-99)*levelStepDB)/20)
			real.level[i] = math.Max(0, brightest+real.level[i]/levelStepDB)
		}
		played[k] = real
	}
	return pairPatch(ops, feedback), played
}

// fitEnvelope finds the DX7 envelope closest to a curve in dB (0 = peak). After the key release
// a modulator may also come in, but a carrier has to fade out: it would never fall silent.
func fitEnvelope(curve, weights []float64, hop, release int, modulator bool) [8]uint8 {
	sim := make([]float64, len(curve))
	cost := func(env [8]uint8) float64 {
		simulateEnvelope(env, sim, hop, release)
		sum := 0.0
		for i, v := range curve {
			d := sim[i] - v
			sum += weights[i] * math.Min(d*d, 400)
		}
		return sum
	}
	var best [8]uint8
	bestCost := math.Inf(1)
	for _, r1 := range []uint8{99, 70, 50, 35} {
		for _, r2 := range []uint8{75, 50, 35, 20} {
			for _, l2 := range []uint8{95, 80, 60} {
				for _, r3 := range []uint8{50, 30, 15} {
					for _, l3 := range []uint8{95, 70, 0} {
						env := [8]uint8{r1, r2, r3, 60, 99, l2, l3, 0}
						if c := cost(env); c < bestCost {
							best, bestCost = env, c
						}
					}
				}
			}
		}
	}
	knobs := []int{0, 1, 2, 4, 5, 6}
	if release > 0 {
		start, levels := best, []uint8{0}
		knobs = append(knobs, 3)
		if modulator {
			levels = []uint8{0, 70, 90}
			knobs = append(knobs, 7)
		}
		for _, r4 := range []uint8{99, 75, 45, 30, 15} {
			for _, l4 := range levels {
				env := start
				env[3], env[7] = r4, l4
				if c := cost(env); c < bestCost {
					best, bestCost = env, c
				}
			}
		}
	}
	for step := 16; step > 0; step /= 2 {
		for improved := true; improved; {
			improved = false
			for _, i := range knobs {
				for _, delta := range []int{-step, step} {
					env := best
					env[i] = uint8(min(99, max(0, int(env[i])+delta)))
					if c := cost(env); c < bestCost-1e-9 {
						best, bestCost, improved = env, c, true
					}
				}
			}
		}
	}
	return best
}

var lowLevels = [20]int{0, 5, 9, 13, 17, 20, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 42, 43, 45, 46}

// simulateEnvelope mirrors external/msfa/env.cc: the level in dB below maximum at every hop, for an
// operator at full output level. release is the sample at which the key is let go, 0 = never.
func simulateEnvelope(env [8]uint8, out []float64, hop, release int) {
	const (
		block   = 64
		doubled = 1 << 24 // level units per 6 dB
		jump    = 1716 << 16
	)
	target := func(stage int) int {
		l := int(env[4+stage])
		if l >= 20 {
			l += 28
		} else {
			l = lowLevels[l]
		}
		return max(16, (l>>1)<<6+127*32-4256) << 16
	}
	rate := func(stage int) int {
		q := int(env[stage]) * 41 >> 6
		return (4 + q&3) << (8 + q>>2)
	}
	level, stage, blocks := 0, 0, 0
	goal, inc := target(0), rate(0)
	rising, released := goal > level, false
	for i := range out {
		for ; blocks*block <= i*hop; blocks++ {
			if release > 0 && stage < 4 && !released && blocks*block >= release {
				released, stage = true, 3
				goal, inc = target(3), rate(3)
				rising = goal > level
			}
			if stage == 4 || stage == 3 && !released {
				continue
			}
			if rising {
				level = max(level, jump)
				level += ((17*doubled - level) >> 24) * inc
			} else {
				level -= inc
			}
			if rising == (level >= goal) || level == goal {
				level = goal
				if stage++; stage < 3 {
					goal, inc = target(stage), rate(stage)
					rising = goal > level
				}
			}
		}
		out[i] = math.Max(-60, float64(level-15*doubled)/doubled*6.0206)
	}
}
