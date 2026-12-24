package match

import "math"

const (
	resampleZeroCrossings = 32  // sinc lobes on each side of the centre tap
	resampleKaiserBeta    = 9.0 // ~90 dB stopband
	resampleRolloff       = 0.95
)

// Resample converts samples between sample rates with a Kaiser-windowed sinc (polyphase) filter.
// Pitch and duration are preserved; content above the lower Nyquist frequency is removed.
func Resample(samples []float64, srcRate, dstRate int) []float64 {
	if srcRate == dstRate || srcRate <= 0 || dstRate <= 0 || len(samples) == 0 {
		return samples
	}
	g := gcd(srcRate, dstRate)
	up, down := dstRate/g, srcRate/g

	cutoff := resampleRolloff
	if dstRate < srcRate {
		cutoff *= float64(dstRate) / float64(srcRate)
	}
	half := int(math.Ceil(resampleZeroCrossings / cutoff))

	// One FIR per fractional position, built on first use.
	phases := make([][]float64, up)
	out := make([]float64, (len(samples)*up+down-1)/down)
	for i := range out {
		pos := i * down
		center, phase := pos/up, pos%up
		taps := phases[phase]
		if taps == nil {
			taps = resampleTaps(float64(phase)/float64(up), cutoff, half)
			phases[phase] = taps
		}
		sum := 0.0
		for t, w := range taps {
			if k := center + t - half + 1; k >= 0 && k < len(samples) {
				sum += w * samples[k]
			}
		}
		out[i] = sum
	}
	return out
}

// resampleTaps builds the FIR for one fractional offset, normalized to unity DC gain.
func resampleTaps(frac, cutoff float64, half int) []float64 {
	taps := make([]float64, 2*half)
	sum := 0.0
	for t := range taps {
		x := float64(t-half+1) - frac
		r := x / float64(half)
		if math.Abs(r) >= 1 {
			continue
		}
		v := cutoff
		if x != 0 {
			v = math.Sin(math.Pi*cutoff*x) / (math.Pi * x)
		}
		taps[t] = v * besselI0(resampleKaiserBeta*math.Sqrt(1-r*r))
		sum += taps[t]
	}
	for t := range taps {
		taps[t] /= sum
	}
	return taps
}

// besselI0 is the zeroth-order modified Bessel function of the first kind.
func besselI0(x float64) float64 {
	sum, term := 1.0, 1.0
	for k := 1; term > 1e-12*sum; k++ {
		f := x / (2 * float64(k))
		term *= f * f
		sum += term
	}
	return sum
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}
