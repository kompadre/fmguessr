package match

import "math"

// Pitch drops are measured on the target too: the search score hears 90 ms or more at once, longer
// than many drops last. A map tells how periodic the sound is at every pitch and moment, and the
// pitch envelope whose path through the map is the most periodic wins. As only the DX7's own curves
// are tried, the pitch can't slip by an octave from one moment to the next.

const (
	bendHop    = 5   // ms between frames
	bendFrames = 400 // 2 s
	bendStep   = 25  // cents between the pitches of the map
	bendLowest = 27.5
	bendRows   = 7 * 1200 / bendStep    // seven octaves
	bendWindow = RenderSampleRate / 125 // shortest stretch to compare, samples
)

// periodMap holds the likeness (-1..1) of neighbouring periods, by frame and pitch.
type periodMap struct {
	likeness [][bendRows]float32
	level    []float64 // of each frame
	weight   []float64 // how much each frame counts, summing to 1
}

func newPeriodMap(samples []float64) *periodMap {
	n := min(bendFrames, len(samples)*1000/RenderSampleRate/bendHop)
	m := &periodMap{likeness: make([][bendRows]float32, n), level: make([]float64, n), weight: make([]float64, n)}
	longest := RenderSampleRate * 10 / 270 // samples, just beyond bendLowest
	energy := make([]float64, len(samples)+1)
	for i, v := range samples {
		energy[i+1] = energy[i] + v*v
	}
	parallelFor(n, func(t int) {
		center := t * bendHop * RenderSampleRate / 1000
		byLag := make([]float64, longest+1)
		moved := false // any wave resembles itself until it has first crossed zero
		for lag := 1; lag <= longest; lag++ {
			size := max(lag, bendWindow)
			from := center - (size+lag)/2
			lo, hi := max(0, from), min(len(samples)-lag, from+size)
			if hi-lo < size*3/4 {
				continue
			}
			dot := 0.0
			for i := lo; i < hi; i++ {
				dot += samples[i] * samples[i+lag]
			}
			if moved = moved || dot < 0; moved {
				byLag[lag] = dot / math.Sqrt((energy[hi]-energy[lo])*(energy[hi+lag]-energy[lo+lag])+1e-12)
			}
		}
		for row := range m.likeness[t] {
			// The best lag of the row's pitch range.
			from := RenderSampleRate / (bendLowest * math.Exp2((float64(row)+0.5)*bendStep/1200))
			to := RenderSampleRate / (bendLowest * math.Exp2((float64(row)-0.5)*bendStep/1200))
			at := func(lag float64) float64 {
				i := min(int(lag), longest-2)
				a, b, c, d := byLag[i-1], byLag[i], byLag[i+1], byLag[i+2]
				x := lag - float64(i)
				return b + 0.5*x*(c-a+x*(2*a-5*b+4*c-d+x*(3*(b-c)+d-a)))
			}
			best := math.Max(at((from+to)/2), math.Max(at(from), at(to)))
			for lag := int(from) + 1; float64(lag) < to; lag++ {
				best = math.Max(best, byLag[lag])
			}
			m.likeness[t][row] = float32(best)
		}
		// The ear hears the start best.
		half := RenderSampleRate / 200
		m.level[t] = math.Sqrt(energy[min(len(samples), center+half)] - energy[max(0, center-half)])
		m.weight[t] = m.level[t] / (1 + float64(t*bendHop)/100)
	})
	total := 1e-12
	for _, w := range m.weight {
		total += w
	}
	for t := range m.weight {
		m.weight[t] /= total
	}
	return m
}

// follow returns how periodic the sound is along a pitch curve (cents, one value per frame), at the
// best base pitch (the row of 0 cents).
func (m *periodMap) follow(curve []float64) (likeness float64, base int) {
	var sum [bendRows]float64
	low, high := 0, 0
	for t, w := range m.weight {
		if w < 1e-4 {
			continue
		}
		shift := int(math.Round(curve[t] / bendStep))
		low, high = min(low, shift), max(high, shift)
		row := &m.likeness[t]
		for b := max(0, -shift); b < min(bendRows, bendRows-shift); b++ {
			sum[b] += w * float64(row[b+shift])
		}
	}
	best := math.Inf(-1)
	for b, v := range sum {
		// Every multiple of the period fits as well: prefer the shortest.
		if v += 0.003 * float64(b) * bendStep / 1200; v > best {
			best, base = v, b
		}
	}
	return sum[base], base
}

var steadyPitch = [8]byte{99, 99, 99, 99, 50, 50, 50, 50}

// bend is a pitch envelope that follows the target.
type bend struct {
	env        [8]byte // voice bytes 102-109
	flat, bent float64 // likeness along a steady pitch and along the envelope
	cents      float64 // average distance from the final pitch over the first 300 ms, weighted
	moving     float64 // weight of the frames in which the pitch moves
	clear      float64 // likeness in those frames
	swell      float64 // their average level, dB below the loudest moment up to 100 ms later
}

func bendCurve(env []byte, frames int) []float64 {
	ms := pitchEnvCurve(env, frames*bendHop)
	out := make([]float64, frames)
	for t := range out {
		out[t] = ms[t*bendHop]
	}
	return out
}

func findBend(m *periodMap) bend {
	n := len(m.weight)
	b := bend{env: steadyPitch}
	b.flat, _ = m.follow(make([]float64, n))
	b.bent = b.flat

	type option struct {
		env  [8]byte
		cost float64
		like float64
	}
	eval := func(envs [][8]byte) []option {
		out := make([]option, len(envs))
		parallelFor(len(envs), func(i int) {
			e := envs[i]
			like, _ := m.follow(bendCurve(e[:], n))
			// Extra stages and levels have to pay for themselves.
			cost := -like
			for _, l := range e[4:] {
				if l != 50 {
					cost += 0.002
				}
			}
			out[i] = option{e, cost, like}
		})
		return out
	}
	levels := []byte{1, 4, 8, 12, 17, 24, 30, 36, 42, 46, 48, 52, 54, 58, 64, 70, 76, 82, 86, 90, 93, 96, 98}
	rates := []byte{5, 15, 25, 35, 45, 55, 65, 75, 85, 95}
	var envs [][8]byte
	for _, start := range levels {
		for _, r := range rates {
			envs = append(envs, [8]byte{r, 99, 99, 99, 50, 50, 50, start}) // one slope
		}
	}
	for _, turn := range levels {
		for _, up := range []byte{40, 60, 75, 98} {
			for _, down := range rates {
				envs = append(envs, [8]byte{up, down, 99, 99, turn, 50, 50, 50}) // away and back
			}
		}
		for _, start := range levels {
			for _, r := range []byte{98, 70, 50} {
				for _, r2 := range []byte{70, 50, 30, 15} {
					envs = append(envs, [8]byte{r, r2, 99, 99, turn, 50, 50, start}) // two slopes
				}
			}
		}
	}
	found := eval(envs)
	var tops []option
	for len(tops) < 6 {
		best := -1
		for i, o := range found {
			far := true
			for _, k := range tops {
				d := 0
				for j := range o.env {
					d += max(int(o.env[j])-int(k.env[j]), int(k.env[j])-int(o.env[j]))
				}
				far = far && d > 25
			}
			if far && (best < 0 || o.cost < found[best].cost) {
				best = i
			}
		}
		tops = append(tops, found[best])
	}
	best := option{env: steadyPitch, cost: -b.flat, like: b.flat}
	for _, o := range tops {
		for step := 16; step > 0; {
			var near [][8]byte
			for j := range o.env {
				if j == 3 {
					continue // the release is not measured
				}
				for _, d := range []int{-step, step} {
					e := o.env
					e[j] = byte(max(0, min(99, int(e[j])+d)))
					near = append(near, e)
				}
				if j >= 4 && o.env[j] != 50 {
					e := o.env
					e[j] = 50
					near = append(near, e)
				}
			}
			// The end pitch only counts relative to the levels before it, so move those together too.
			for _, last := range []int{4, 5} {
				for _, d := range []int{-step, step} {
					e := o.env
					for j := 4; j <= last; j++ {
						e[j] = byte(max(0, min(99, int(e[j])+d)))
					}
					e[7] = byte(max(0, min(99, int(e[7])+d)))
					near = append(near, e)
				}
			}
			better := false
			for _, k := range eval(near) {
				if k.cost < o.cost-1e-6 {
					o, better = k, true
				}
			}
			if !better {
				step /= 2
			}
		}
		if o.cost < best.cost {
			best = o
		}
	}
	b.env, b.bent = best.env, best.like
	curve := bendCurve(b.env[:], n)
	total := 0.0
	for t := 0; t < min(n, 60); t++ {
		b.cents += m.weight[t] * math.Abs(curve[t]-curve[n-1])
		total += m.weight[t]
	}
	b.cents /= total + 1e-12
	_, base := m.follow(curve)
	last, level, frames := 0, 0.0, 1e-12
	for t, w := range m.weight {
		if w > 0 && math.Abs(curve[t]-curve[n-1]) > 30 {
			row := base + int(math.Round(curve[t]/bendStep))
			b.moving += w
			b.clear += w * float64(m.likeness[t][max(0, min(bendRows-1, row))])
			level += m.level[t]
			frames++
			last = t
		}
	}
	b.clear /= b.moving + 1e-12
	loudest := 1e-12
	for _, l := range m.level[:min(n, last+100/bendHop)] {
		loudest = math.Max(loudest, l)
	}
	b.swell = -20 * math.Log10(level/frames/loudest+1e-9)
	return b
}

const (
	minBendGain     = 0.3 // share of the unlikeness along a steady pitch that the envelope removes
	minBendLikeness = 0.5 // below, it is noise
	minBendCents    = 15
	minBendRise     = 0.01 // in likeness: next to nothing is left to explain in a very steady sound

	// A slide hidden in the breath of a swelling attack is not heard as one, but a patch would play
	// it as a clean tone. So a brief, unclear one is only undone for the analysis.
	hiddenMoving = 0.25
	hiddenClear  = 0.8
	hiddenSwell  = 3 // dB

	maxUnbent = 4 // how much longer the sound may get with its bend undone
)

// MeasureBend looks for a pitch envelope in the target. If there is one it goes into f.Bend, and
// the pitch in f becomes the one the sound settles on.
func MeasureBend(samples []float64, sampleRate int, f *TargetFeatures) {
	samples = RemoveRumble(samples, sampleRate)
	if sampleRate != RenderSampleRate {
		samples = Resample(samples, sampleRate, RenderSampleRate)
	}
	b := findBend(newPeriodMap(samples))
	if b.bent-b.flat < minBendRise || b.cents < minBendCents || b.bent < minBendLikeness || b.bent-b.flat < minBendGain*(1-b.flat) {
		return
	}
	env := b.env
	settleAt(&env)
	u := newUnbender(env, len(samples))
	if u == nil {
		return
	}
	cands := DetectPitchCandidates(u.audio(samples), RenderSampleRate)
	if len(cands) == 0 {
		return
	}
	f.Bend, f.PitchCandidates = env, cands
	f.BendHidden = b.moving < hiddenMoving && b.clear < hiddenClear && b.swell > hiddenSwell
	f.F0, f.F0Confidence = cands[0].Freq, cands[0].Confidence
}

// settleAt moves an envelope up or down so that it ends at the pitch of the key.
func settleAt(env *[8]byte) {
	curve := pitchEnvCurve(env[:], bendFrames*bendHop)
	end := curve[len(curve)-1] / pitchEnvUnit
	for i, l := range env[4:] {
		want, near := float64(pitchEnvLevels[l])-end, 0
		for k, v := range pitchEnvLevels {
			if math.Abs(float64(v)-want) < math.Abs(float64(pitchEnvLevels[near])-want) {
				near = k
			}
		}
		env[4+i] = byte(near)
	}
}

// unbender plays a sound with a pitch envelope undone: slower where the envelope is above the key,
// faster where it is below.
type unbender struct {
	env    [8]byte
	hidden bool      // not heard as a slide: patches should not play it
	from   []float64 // position in the bent sound of every sample
	at     []int     // where every millisecond of the bent sound went
}

// newUnbender returns nil if undoing the envelope would stretch the sound too much.
func newUnbender(env [8]byte, n int) *unbender {
	u := &unbender{env: env}
	curve := pitchEnvCurve(env[:], n*1000/RenderSampleRate+2)
	for pos := 0.0; pos < float64(n); {
		if len(u.from) >= maxUnbent*n {
			return nil
		}
		ms := int(pos * 1000 / RenderSampleRate)
		for len(u.at) <= ms {
			u.at = append(u.at, len(u.from))
		}
		u.from = append(u.from, pos)
		pos += math.Exp2(-curve[ms] / 1200)
	}
	return u
}

// audio returns the sound with a steady pitch. Its time runs differently: see position.
func (u *unbender) audio(samples []float64) []float64 {
	const half = 12 // zero crossings of the interpolation filter
	out := make([]float64, len(u.from))
	for i, pos := range u.from {
		speed := 1.0
		if i > 0 {
			speed = math.Max(1, pos-u.from[i-1]) // playing faster needs a lower cutoff
		}
		reach := half * speed
		sum := 0.0
		for k := max(0, int(math.Ceil(pos-reach))); k <= min(len(samples)-1, int(pos+reach)); k++ {
			x := (float64(k) - pos) / speed
			w := 0.5 + 0.5*math.Cos(math.Pi*x/half)
			if math.Abs(x) > 1e-9 {
				w *= math.Sin(math.Pi*x) / (math.Pi * x)
			}
			sum += w * samples[k]
		}
		out[i] = sum / speed
	}
	return out
}

// position returns where a sample of the bent sound went.
func (u *unbender) position(sample int) int {
	ms := sample * 1000 / RenderSampleRate
	return u.at[min(ms, len(u.at)-1)]
}
