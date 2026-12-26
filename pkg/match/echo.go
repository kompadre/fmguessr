package match

import (
	"math"
	"slices"
)

// A delay effect repeats the waveform itself, later and quieter, and that shows in the
// autocorrelation as a spike at the delay time. Nothing in a single note repeats that exactly, so
// the echo can be measured and taken off the target before the match. The match alone cannot
// tell: it imitates the echo with its envelopes.

// Echo is a delay effect as found on a target. The zero value is no echo.
type Echo struct {
	Time     float64 // seconds
	Level    float64 // of the first repeat, against the dry sound
	Feedback float64 // of each repeat, against the one before
	Cutoff   float64 // Hz above which every repeat loses highs; 0 = none
}

// Mix is the dry/wet setting of a delay that crossfades between the two, as ours does.
func (e Echo) Mix() float64 { return e.Level / (1 + e.Level) }

const (
	echoShortest = 0.05 // seconds; shorter ones are heard as colour, not as repeats
	echoLongest  = 0.75 // the longest our delay can do
	echoFFT      = 1 << 18

	// How far the spike must stand out from everything else in the autocorrelation. The wrong
	// delay times found on 40 sounds stood out by 1.2 at most.
	echoClear = 1.5
	// A sample loop repeats too, but hardly fades.
	echoMaxFeedback = 0.8
	echoMaxLevel    = 1.2
	// The share of the spike that must sit in its middle. The delay time of a tape wobbles, which
	// smears the spike: the repeats no longer line up, and taking them off would add new ones.
	echoSharp = 0.5
)

// FindEcho looks for a delay effect.
func FindEcho(samples []float64, sampleRate int) (Echo, bool) {
	samples = samples[:min(len(samples), echoFFT/2)]
	rate := float64(sampleRate)
	lo, hi := int(echoShortest*rate), min(int(echoLongest*rate), len(samples)*19/20)
	if hi-lo < lo || CalcRMS(samples) < 1e-6 {
		return Echo{}, false
	}
	r := repeats(samples)
	at := lo
	for k := lo; k < hi; k++ {
		if r[k] > r[at] {
			at = k
		}
	}
	// The spike itself and its multiples do not count as something else.
	near := int(0.0023 * rate)
	other := 0.0
	for k := lo; k < hi; k++ {
		own := false
		for _, m := range []float64{1. / 3, 0.5, 1, 2, 3, 4} {
			own = own || math.Abs(float64(k)-m*float64(at)) < float64(near)
		}
		if !own {
			other = math.Max(other, math.Abs(r[k]))
		}
	}
	if r[at] < echoClear*other {
		return Echo{}, false
	}
	middle, all := spikeSize(r, at, rate, 0.00015), spikeSize(r, at, rate, 0.0015)
	if middle < echoSharp*all {
		return Echo{}, false
	}
	e := fitEcho(samples, at, rate, usualSize(r, rate))
	return e, e.Feedback <= echoMaxFeedback && e.Level <= echoMaxLevel
}

// WithoutEcho takes a delay effect off a sound, if there is one. Call it before anything is measured
// on a target: the echo would pass for the envelope and hide when the key was let go.
func WithoutEcho(samples []float64, sampleRate int) ([]float64, Echo) {
	e, found := FindEcho(samples, sampleRate)
	if !found {
		return samples, Echo{}
	}
	return e.Remove(samples, sampleRate), e
}

// repeats is the autocorrelation of the sound with its spectrum flattened, 1 at lag 0. Without the
// flattening it would show the pitch and nothing else.
func repeats(samples []float64) []float64 {
	const smooth = 32 // bins to either side
	transform := getRealFFT(echoFFT)
	defer transform.put()
	frame, power := make([]float64, echoFFT), make([]float64, echoFFT/2+1)
	copy(frame, samples)
	transform.magnitudes(frame, power)
	loudest := 0.0
	for i, v := range power {
		power[i] = v * v
		loudest = math.Max(loudest, power[i])
	}
	sum, total := 0.0, 0.0
	for i := 0; i < smooth; i++ {
		sum += power[i]
	}
	for i, v := range power {
		if i+smooth < len(power) {
			sum += power[i+smooth]
		}
		if i > smooth {
			sum -= power[i-smooth-1]
		}
		root := math.Sqrt(v / (math.Max(0, sum)/(2*smooth+1) + 1e-9*loudest + 1e-30))
		flat := root * math.Sqrt(root) // to the power of 0.75: not quite flat, or noise would take over
		frame[i], frame[(echoFFT-i)%echoFFT] = flat, flat
		total += 2 * flat
	}
	// The transform only gives sizes. A spike at 0 lifts the whole result above zero, so that
	// nothing loses its sign.
	lift := 2 * total
	frame[0] += lift
	out := make([]float64, echoFFT/2+1)
	transform.magnitudes(frame, out)
	first := out[0] - lift
	for i := range out {
		out[i] = (out[i] - lift) / first
	}
	return out
}

// spikeSize is the size of what is within reach (in seconds) of a lag. A filter smears a repeat
// to later times only.
func spikeSize(r []float64, at int, rate, reach float64) float64 {
	sum := 0.0
	for k := max(0, at-int(0.3*reach*rate)-2); k <= min(len(r)-1, at+int(reach*rate)); k++ {
		sum += r[k] * r[k]
	}
	return math.Sqrt(sum)
}

const echoReach = 0.0009 // seconds

// usualSize is the size of a stretch without a spike.
func usualSize(r []float64, rate float64) float64 {
	var sizes []float64
	for k := int(0.03 * rate); k < int(0.7*rate); k += int(0.0048 * rate) {
		sizes = append(sizes, spikeSize(r, k, rate, echoReach))
	}
	slices.Sort(sizes)
	return sizes[len(sizes)/2]
}

// fitEcho finds the settings that leave no spike behind at the delay time and its multiples once
// the echo is taken off.
func fitEcho(samples []float64, at int, rate, usual float64) Echo {
	cost := func(e Echo) float64 {
		r := repeats(e.Remove(samples, int(rate)))
		sum := 0.002 * (e.Level + e.Feedback)
		for k, weight := range []float64{1, 0.8, 0.5} {
			if lag := (k + 1) * at; lag < len(samples)*19/20 {
				sum += weight * math.Max(0, spikeSize(r, lag, rate, echoReach)-usual)
			}
		}
		return sum
	}
	cutoffs := []float64{1200, 1500, 2000, 2800, 4000, 6000, 10000, 0}
	type try struct {
		echo   Echo
		early  int // samples before the spike: a filter delays every repeat a little
		cutoff int
		cost   float64
	}
	best := try{cost: math.Inf(1)}
	improve := func(tries []try) {
		parallelFor(len(tries), func(i int) {
			t := &tries[i]
			t.echo.Time, t.echo.Cutoff = float64(at-t.early)/rate, cutoffs[t.cutoff]
			t.cost = cost(t.echo)
		})
		for _, t := range tries {
			if t.cost < best.cost {
				best = t
			}
		}
	}
	var grid []try
	for _, level := range []float64{0.1, 0.25, 0.45, 0.75} {
		for _, feedback := range []float64{0, 0.3, 0.6} {
			for _, cutoff := range []int{1, 4, 7} {
				grid = append(grid, try{echo: Echo{Level: level, Feedback: feedback}, cutoff: cutoff})
			}
		}
	}
	improve(grid)
	for _, step := range []float64{0.1, 0.05, 0.025, 0.012} {
		for pass := 0; pass < 2; pass++ {
			var tries []try
			for _, by := range []struct {
				level, feedback float64
				early, cutoff   int
			}{
				{step, 0, 0, 0}, {-step, 0, 0, 0}, {0, 1.5 * step, 0, 0}, {0, -1.5 * step, 0, 0},
				{step, -1.5 * step, 0, 0}, {-step, 1.5 * step, 0, 0},
				{0, 0, 0, 1}, {0, 0, 0, -1}, {step, 0, 0, -1}, {-step, 0, 0, 1},
				{0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 1, -1}, {step, 0, 1, -1}, {-step, 0, -1, 1},
			} {
				t := best
				t.echo.Level += by.level
				t.echo.Feedback = math.Max(0, t.echo.Feedback+by.feedback)
				t.early += by.early
				t.cutoff += by.cutoff
				if t.echo.Level > 0 && t.echo.Feedback < 0.95 && t.early >= 0 && t.early < 12 && t.cutoff >= 0 && t.cutoff < len(cutoffs) {
					tries = append(tries, t)
				}
			}
			improve(tries)
		}
	}
	return best.echo
}

// Add plays a sound through the delay.
func (e Echo) Add(samples []float64, sampleRate int) []float64 {
	return e.apply(samples, sampleRate, 1)
}

// Remove undoes Add.
func (e Echo) Remove(samples []float64, sampleRate int) []float64 {
	return e.apply(samples, sampleRate, -1)
}

func (e Echo) apply(samples []float64, sampleRate int, sign float64) []float64 {
	out := append([]float64(nil), samples...)
	n := int(math.Round(e.Time * float64(sampleRate)))
	if n <= 0 || e.Level == 0 {
		return out
	}
	open := 1.0
	if e.Cutoff > 0 {
		open = 1 - math.Exp(-2*math.Pi*e.Cutoff/float64(sampleRate))
	}
	line := make([]float64, len(samples)) // what goes into the delay: the dry sound and the feedback
	repeat := 0.0
	for i, v := range samples {
		if i >= n {
			repeat += open * (line[i-n] - repeat)
		}
		out[i] = v + sign*e.Level*repeat
		dry := v
		if sign < 0 {
			dry = out[i]
		}
		line[i] = dry + e.Feedback*repeat
	}
	return out
}
