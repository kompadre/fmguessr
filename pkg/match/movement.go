package match

import (
	"math"
	"math/cmplx"
	"sort"
)

// Vibrato and tremolo are measured on the target and copied into a patch, not searched for: the
// search score hardly slopes towards the right speed. A regular movement of the pitch shows as
// all strong partials wobbling as one; beating partials each wobble on their own.

const (
	moveHop       = RenderSampleRate / 100 // movement curves have one value per 10 ms
	moveWindow    = 0.045                  // seconds seen by each pitch measurement
	movePartials  = 6
	trackRounds   = 2   // extra rounds that follow the pitch found so far
	slowestWobble = 1.5 // Hz; slower movement is an envelope
	fastestWobble = 14.0
)

// wobble is a regular movement.
type wobble struct {
	rate  float64 // Hz
	depth float64 // peak deviation, cents or dB
	fit   float64 // share of the movement explained by a sine at this rate
	agree float64 // 1 = all partials move as one
}

// movement describes how pitch and level of a sound move, apart from slow trends.
type movement struct {
	window      float64   // seconds seen by each measurement
	cents       []float64 // pitch curve
	weight      []float64 // 0 where a frame is too quiet or too early to trust
	pitch, loud wobble
}

// partialTrack follows one partial.
type partialTrack struct{ cents, level, power []float64 }

func measureMovement(samples []float64, f0 float64) movement {
	m := movement{window: moveWindow}
	apart := 30.0 // Hz between partials that can be told apart
	if f0 > 25 {
		m.window = math.Max(moveWindow, 2.2/f0)
		apart = math.Min(60, f0*0.7)
	}
	freqs := strongestPartials(samples, movePartials, apart)
	n := len(samples) / moveHop
	if len(freqs) == 0 || n < 40 {
		return m
	}
	// A deep vibrato carries high partials out of the tracking filter, which makes it look shallow.
	// So start from the low ones and let the filter follow the curve found so far.
	tracks := make([]partialTrack, len(freqs))
	follow := make([]float64, n)
	for round := 0; ; round++ {
		parallelFor(len(freqs), func(i int) { tracks[i] = trackPartial(samples, freqs[i], m.window, follow) })
		n = len(tracks[0].cents)
		if m.cents = medianPitch(tracks, freqs, round == 0); round == trackRounds {
			break
		}
		for t := range follow {
			follow[t] = math.Max(-400, math.Min(400, m.cents[min(t, n-1)]))
		}
		follow = blur(follow, m.window) // or the noise of one round would stay in the next
	}

	total, loudest := make([]float64, n), 0.0
	for t := range total {
		for _, p := range tracks {
			total[t] += p.power[t]
		}
		loudest = math.Max(loudest, total[t])
	}
	m.weight = make([]float64, n)
	level := make([]float64, n)
	for t := range total {
		level[t] = 10 * math.Log10(total[t]+1e-12)
		if t >= 8 && total[t] > 1e-3*loudest { // the first 80 ms are attack
			m.weight[t] = 1
		}
	}

	var pitches, levels, weights [][]float64
	for _, p := range tracks {
		peak := 0.0
		for _, v := range p.power {
			peak = math.Max(peak, v)
		}
		w := make([]float64, n)
		for t := range w {
			if m.weight[t] > 0 && p.power[t] > 1e-3*peak {
				w[t] = peak
			}
		}
		pitches, levels, weights = append(pitches, p.cents), append(levels, p.level), append(weights, w)
	}
	m.pitch = findWobble(m.cents, m.weight, pitches, weights)
	m.loud = findWobble(level, m.weight, levels, weights)
	return m
}

// medianPitch combines the tracks into one pitch curve. The weighted median ignores single partials
// that go astray.
func medianPitch(tracks []partialTrack, freqs []float64, preferLow bool) []float64 {
	out := make([]float64, len(tracks[0].cents))
	order, weights := make([]int, len(tracks)), make([]float64, len(tracks))
	for t := range out {
		half := 0.0
		for i, p := range tracks {
			order[i], weights[i] = i, math.Sqrt(p.power[t])
			if preferLow {
				weights[i] /= freqs[i] * freqs[i]
			}
			half += weights[i] / 2
		}
		sort.SliceStable(order, func(a, b int) bool { return tracks[order[a]].cents[t] < tracks[order[b]].cents[t] })
		for _, i := range order {
			if half -= weights[i]; half <= 0 {
				out[t] = tracks[i].cents[t]
				break
			}
		}
	}
	return out
}

// strongestPartials returns up to n peaks of the average spectrum, at most 30 dB below the top.
func strongestPartials(samples []float64, n int, apart float64) []float64 {
	const size = 1 << 16
	frame, mags := make([]float64, size), make([]float64, size/2+1)
	used := min(len(samples), size)
	win := getHannWindow(used)
	for i, v := range samples[:used] {
		frame[i] = v * win[i]
	}
	transform := getRealFFT(size)
	transform.magnitudes(frame, mags)
	transform.put()

	bin := float64(RenderSampleRate) / size
	var out []float64
	top := 0.0
	for len(out) < n {
		peak := 0
		for k := int(25 / bin); k < int(6000/bin); k++ {
			if mags[k] > mags[peak] || peak == 0 {
				peak = k
			}
		}
		top = math.Max(top, mags[peak])
		if mags[peak] <= 0.03*top || top < 1e-9 {
			break
		}
		f := float64(peak) * bin
		out = append(out, f)
		width := int(math.Max(apart, f*0.09) / bin)
		for k := max(0, peak-width); k <= min(len(mags)-1, peak+width); k++ {
			mags[k] = 0
		}
	}
	return out
}

// trackPartial shifts a partial down to 0 Hz and reads its pitch from the turning phase. The shift
// follows a pitch curve (cents), so that only the difference to it has to pass the filter.
func trackPartial(samples []float64, freq, window float64, follow []float64) partialTrack {
	const hop = moveHop / 4
	shifted := make([]complex128, len(samples))
	phase, step := 0.0, 0.0
	for i, v := range samples {
		if i%moveHop == 0 {
			step = freq * math.Exp2(follow[min(i/moveHop, len(follow)-1)]/1200) / RenderSampleRate
		}
		s, c := math.Sincos(2 * math.Pi * phase)
		shifted[i] = complex(v*c, -v*s)
		if phase += step; phase >= 1 {
			phase--
		}
	}
	size := int(window * RenderSampleRate)
	win := getHannWindow(size)
	z := make([]complex128, len(samples)/hop)
	for t := range z {
		sum, from := complex(0, 0), t*hop-size/2
		for i := max(0, -from); i < size && from+i < len(shifted); i++ {
			sum += shifted[from+i] * complex(win[i], 0)
		}
		z[t] = sum / complex(float64(size)/2, 0)
	}
	var p partialTrack
	for t := 0; t+4 < len(z); t += 4 {
		turn := complex(0, 0)
		for i := t; i < t+4; i++ {
			turn += z[i+1] * cmplx.Conj(z[i])
		}
		off := cmplx.Phase(turn) / (2 * math.Pi) * RenderSampleRate / hop
		mag := cmplx.Abs(z[t+2])
		base := math.Exp2(follow[min(t/4, len(follow)-1)] / 1200)
		p.cents = append(p.cents, 1200*math.Log2(math.Max(0.3, base+off/freq)))
		p.level = append(p.level, 20*math.Log10(mag+1e-6))
		p.power = append(p.power, mag*mag)
	}
	return p
}

// findWobble looks for the rate that explains most of a movement, and checks that the single
// partials follow it together.
func findWobble(curve, weight []float64, parts, partWeights [][]float64) wobble {
	usable := 0
	for _, w := range weight {
		if w > 0 {
			usable++
		}
	}
	var best wobble
	if usable < 40 {
		return best
	}
	// At least two and a half cycles, or any bend would pass for a wobble.
	for rate := math.Max(slowestWobble, 250/float64(usable)); rate <= fastestWobble; rate += 0.1 {
		if a, fit := fitSine(withoutTrend(curve, weight, rate), weight, rate); fit > best.fit {
			best = wobble{rate: rate, depth: cmplx.Abs(a), fit: fit}
		}
	}
	if best.rate == 0 {
		return best
	}
	sum, total := complex(0, 0), 0.0
	for i, part := range parts {
		a, _ := fitSine(withoutTrend(part, partWeights[i], best.rate), partWeights[i], best.rate)
		w := 0.0
		for _, v := range partWeights[i] {
			w += v
		}
		w = math.Sqrt(w)
		sum += a * complex(w, 0)
		total += cmplx.Abs(a) * w
	}
	if total > 0 {
		best.agree = cmplx.Abs(sum) / total
	}
	return best
}

// withoutTrend subtracts a moving average over two cycles of the rate.
func withoutTrend(x, weight []float64, rate float64) []float64 {
	span := int(100 / rate)
	taper := make([]float64, span+1)
	for i := range taper {
		taper[i] = 1 + math.Cos(math.Pi*float64(i)/float64(span+1))
	}
	out := make([]float64, len(x))
	for i := range x {
		sum, total := 0.0, 1e-12
		for k := max(0, i-span); k <= min(len(x)-1, i+span); k++ {
			w := weight[k] * taper[max(k-i, i-k)]
			sum += w * x[k]
			total += w
		}
		out[i] = x[i] - sum/total
	}
	return out
}

// fitSine returns amplitude and phase of the best sine at a rate, and the share it explains.
func fitSine(x, weight []float64, rate float64) (complex128, float64) {
	var w, s, c, v, ss, cc, sc, vs, vc, vv float64
	for i, y := range x {
		sin, cos := math.Sincos(2 * math.Pi * rate * float64(i) / 100)
		g := weight[i]
		w += g
		s += g * sin
		c += g * cos
		v += g * y
		ss += g * sin * sin
		cc += g * cos * cos
		sc += g * sin * cos
		vs += g * y * sin
		vc += g * y * cos
		vv += g * y * y
	}
	if w <= 0 {
		return 0, 0
	}
	ss, cc, sc = ss-s*s/w, cc-c*c/w, sc-s*c/w
	vs, vc, vv = vs-v*s/w, vc-v*c/w, vv-v*v/w
	det := ss*cc - sc*sc
	if det < 1e-12 || vv < 1e-12 {
		return 0, 0
	}
	a, b := (vs*cc-vc*sc)/det, (vc*ss-vs*sc)/det
	return complex(a, b), (a*vs + b*vc) / vv
}
