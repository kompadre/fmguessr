package match

import (
	"context"
	"fmt"
	"math"
)

// Movement gives the best patch the target's pitch envelope, vibrato or tremolo, which no other
// step can find. The settings follow from the measured movement; the score only has the last word.
type Movement struct{}

func (s *Movement) Name() string { return "Movement" }

const (
	// Share of the pitch movement explained by a plain sine, or by the simulated LFO: either will
	// do, as noise hurts the one and other waveforms and fade-ins the other.
	minVibratoFit   = 0.4
	minLFOFit       = 0.6
	minVibratoAgree = 0.95
	minVibratoCents = 2
	minTremoloFit   = 0.3
	minTremoloDB    = 1
	minTremoloRate  = 2.5  // slower swells are envelopes
	minPitchRelease = 0.05 // by how much a pitch move on release must improve the score: it is rare
)

func (s *Movement) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	if in.Cohort.Best == EmptyCandidate || in.Cohort.Best.Fitness >= math.MaxFloat64 {
		return result
	}
	m := measureMovement(in.Eval.Target, in.Features.F0)
	best := addMovement(ctx, in.Eval, &in.Cohort.Best, m)
	if best.Fitness < in.Cohort.Best.Fitness {
		result.Cohort.Best = *best
	}
	if in.Config.Verbose {
		v := best.Encode()
		fmt.Printf("[%dms] Movement: pitch %.1f Hz %.0f cents (fit %.2f), level %.1f Hz %.1f dB (fit %.2f); LFO %v, %.6f (was %.6f)\n",
			logMs(), m.pitch.rate, m.pitch.depth, m.pitch.fit, m.loud.rate, m.loud.depth, m.loud.fit,
			v[voiceLFOSpeed:voiceLFOWave+1], best.Fitness, in.Cohort.Best.Fitness)
	}
	return result
}

func addMovement(ctx context.Context, eval *Evaluator, c *Candidate, m movement) *Candidate {
	best := c
	try := func(voices [][]byte) {
		cands := make([]*Candidate, len(voices))
		for i, v := range voices {
			cands[i] = DecodeVoicePatch(v)
		}
		fits, _ := eval.FitnessBatch(ctx, cands)
		for i, f := range fits {
			if f < best.Fitness {
				best = cands[i]
			}
		}
	}

	if eval.bend != nil && !eval.bend.hidden {
		try([][]byte{withPitchEnv(c, eval.bend.env).Encode()})
	}
	if v := best.Encode(); eval.hearsRelease() && string(v[voicePitchRates:voicePitchRates+8]) == string(InitVoice().Encode()[voicePitchRates:voicePitchRates+8]) {
		steady := best
		if try(pitchReleases(v)); best.Fitness > (1-minPitchRelease)*steady.Fitness {
			best = steady
		}
	}
	bent := best
	if v, ok := findVibrato(m); ok {
		try(v.voices(best.Encode()))
	}
	// The LFO has one speed: tremolo on top of vibrato has to share it.
	hasVibrato := best != bent
	if l := m.loud; hasVibrato || l.fit >= minTremoloFit && l.depth >= minTremoloDB && l.rate >= minTremoloRate {
		try(tremoloVoices(best, l.rate, hasVibrato))
	}
	return best
}

// pitchReleases lets the pitch move away when the key is let go. The last level of the envelope is
// also where the next note starts, so the first stage has to be instant.
func pitchReleases(voice []byte) [][]byte {
	var out [][]byte
	for _, level := range []uint8{38, 42, 44, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55, 56, 58, 62} {
		for _, rate := range []uint8{99, 75, 50, 25} {
			v := append([]byte(nil), voice...)
			copy(v[voicePitchRates:], []byte{99, 99, 99, rate, 50, 50, 50, level})
			out = append(out, v)
		}
	}
	return out
}

// vibrato holds the LFO settings that move the pitch like the target.
type vibrato struct {
	speed, delay, wave uint8
	sync               bool
	cents              float64
	fit                float64 // share of the pitch movement it explains
}

func findVibrato(m movement) (vibrato, bool) {
	p := m.pitch
	if p.fit < minVibratoFit/2 || p.agree < minVibratoAgree || p.depth < minVibratoCents {
		return vibrato{}, false
	}
	v := fitVibrato(m)
	return v, v.fit > 0 && (p.fit >= minVibratoFit || v.fit >= minLFOFit)
}

// fitVibrato plays the LFO at the settings around the measured rate and compares the pitch curves.
func fitVibrato(m movement) vibrato {
	rate := m.pitch.rate
	target := withoutTrend(m.cents, m.weight, rate)
	weight, moved := append([]float64(nil), m.weight...), 1e-9
	for t, v := range target {
		if math.Abs(v) > 6*m.pitch.depth+20 {
			weight[t] = 0 // the measurement slipped here
		}
		moved += weight[t] * v * v
	}
	var settings []vibrato
	near := int(lfoSpeed(rate))
	for speed := max(1, near-2); speed <= min(99, near+2); speed++ {
		for _, wave := range []uint8{lfoSine, lfoTriangle, lfoSawDown, lfoSawUp, lfoSquare} {
			for delay := uint8(0); delay <= 90; delay += 6 {
				settings = append(settings, vibrato{speed: uint8(speed), delay: delay, wave: wave},
					vibrato{speed: uint8(speed), delay: delay, wave: wave, sync: true})
			}
		}
	}
	parallelFor(len(settings), func(i int) {
		v := &settings[i]
		curve := withoutTrend(asMeasured(lfoCurve(v.speed, v.delay, v.wave, v.sync, len(target)), m.window), weight, rate)
		dot, energy := 0.0, 1e-9
		for t, x := range curve {
			dot += weight[t] * x * target[t]
			energy += weight[t] * x * x
		}
		v.cents, v.fit = dot/energy, dot*math.Abs(dot)/energy/moved
	})
	best := settings[0]
	for _, v := range settings {
		if v.fit > best.fit*1.003 { // the simplest wave wins a draw
			best = v
		}
	}
	return best
}

// asMeasured smooths a pitch curve the way measureMovement does: every tracking round adds what the
// filter lets through of the part still missing.
func asMeasured(x []float64, window float64) []float64 {
	seen, missing := make([]float64, len(x)), make([]float64, len(x))
	for round := 0; round <= trackRounds; round++ {
		if round > 0 {
			seen = blur(seen, window)
		}
		for t := range x {
			missing[t] = x[t] - seen[t]
		}
		for t, v := range blur(missing, window) {
			seen[t] += v
		}
	}
	return seen
}

// blur averages a movement curve over the window the measurement saw.
func blur(x []float64, window float64) []float64 {
	half := int(window * 50)
	out := make([]float64, len(x))
	for i := range x {
		sum, total := 0.0, 0.0
		for k := max(0, i-half); k <= min(len(x)-1, i+half); k++ {
			w := 1 + math.Cos(math.Pi*float64(k-i)/float64(half+1))
			sum += w * x[k]
			total += w
		}
		out[i] = sum / total
	}
	return out
}

// voices puts the vibrato on a voice at several depths: echoes and noise make it measure shallower
// than it is.
func (v vibrato) voices(voice []byte) [][]byte {
	var out [][]byte
	for _, scale := range []float64{0.7, 0.85, 1, 1.15, 1.3, 1.5, 1.75, 2, 2.3} {
		depth, sens := vibratoSettings(v.cents * scale)
		b := append([]byte(nil), voice...)
		b[voiceLFOSpeed], b[voiceLFODelay], b[voicePitchMod], b[voiceAmpMod] = v.speed, v.delay, depth, 0
		b[voiceLFOWave] = v.wave<<1 | sens<<4
		if v.sync {
			b[voiceLFOWave] |= 1
		}
		out = append(out, b)
	}
	return out
}

// tremoloVoices lets the LFO move the carriers (loudness), some or all of the modulators (brightness,
// like a filter that opens and closes) or everything, at several depths and, unless the vibrato fixed
// it, starting points of the wave.
func tremoloVoices(c *Candidate, rate float64, keepLFO bool) [][]byte {
	waves := []uint8{lfoTriangle << 1, lfoTriangle<<1 | 1, lfoSine << 1, lfoSine<<1 | 1}
	if keepLFO {
		waves = waves[:1]
	}
	voice := c.Encode()
	carriers, modulators := 0, 0 // sets of operators, one bit each
	for op := 0; op < 6; op++ {
		if voice[op*17+14] == 0 {
			continue // silent
		}
		if IsCarrier(c.Algorithm, op) {
			carriers |= 1 << op
		} else {
			modulators |= 1 << op
		}
	}
	groups := []int{carriers, carriers | modulators}
	for set := modulators; set > 0; set = (set - 1) & modulators {
		groups = append(groups, set)
	}
	var out [][]byte
	for _, moved := range groups {
		for _, depth := range []uint8{14, 20, 27, 35, 50, 65, 80, 99} {
			for _, wave := range waves {
				b := append([]byte(nil), voice...)
				if !keepLFO {
					b[voiceLFOSpeed], b[voiceLFODelay], b[voicePitchMod], b[voiceLFOWave] = lfoSpeed(rate), 0, 0, wave
				}
				b[voiceAmpMod] = depth
				for op := 0; op < 6; op++ {
					b[op*17+13] &^= 3
					if moved>>op&1 > 0 {
						b[op*17+13] |= 3
					}
				}
				out = append(out, b)
			}
		}
	}
	return out
}
