package match

import "math"

// Vibrato, a bow or a breath make a sound flutter: its low, middle and high parts swell and fade
// several times a second. No patch hits the exact moments, and comparing moment by moment rates
// flutter at slightly wrong times worse than none. So compare how much each part moves at which
// speed, and not when.

const (
	flutterRegions = 3 // up to 1.5 kHz, up to 5 kHz, above
	flutterHalves  = 2 // vibrato often starts late
	flutterSpeeds  = 4 // roughly 10-20, 5-10, 4-5 and 2-4 Hz

	// flutterWeight prefers a filter movement of the right depth to none, but also to one that is so
	// strong that it sounds like a change of pitch.
	flutterWeight = 0.06
)

type flutter struct {
	share [flutterRegions]float64                               // of the loudness
	moves [flutterRegions][flutterHalves][flutterSpeeds]float64 // percent of the level
}

// flutterOf takes spectra weighted by the sensitivity of the ear.
func (b soundBands) flutterOf(spec [][]float64) flutter {
	const slowest = 10 // frames to each side; slower movement is an envelope
	var f flutter
	n := len(spec)
	if n < 4*slowest {
		return f
	}
	bin := float64(RenderSampleRate) / float64(b.size)
	var level [flutterRegions][]float64
	for r := range level {
		level[r] = make([]float64, n)
	}
	total := 1e-12
	for t, row := range spec {
		for i, v := range row {
			r, hz := 0, float64(b.lo[i]+b.hi[i])/2*bin
			if hz > 5000 {
				r = 2
			} else if hz > 1500 {
				r = 1
			}
			level[r][t] += v * v
			total += v * v
		}
	}
	for r, x := range level {
		loudest := 1e-9
		for t, v := range x {
			f.share[r] += v / total
			x[t] = math.Sqrt(v)
			loudest = math.Max(loudest, x[t])
		}
		f.share[r] = math.Sqrt(f.share[r])
		for t, trend := range smoothFrames(x, slowest) {
			x[t] = x[t]/(trend+0.01*loudest) - 1
		}
		for speed, half := range [flutterSpeeds]int{1, 2, 5, 0} {
			rest := make([]float64, n) // the last speed is all that remains
			if half > 0 {
				rest = smoothFrames(x, half)
			}
			for h := range f.moves[r] {
				from, to := 5, n/2 // clear of attack and end
				if h == 1 {
					from, to = n/2, n-3
				}
				sum := 0.0
				for t := from; t < to; t++ {
					d := x[t] - rest[t]
					sum += d * d
				}
				f.moves[r][h][speed] = 100 * math.Sqrt(sum/float64(to-from))
			}
			x = rest
		}
	}
	return f
}

// difference is the mean factor (in octaves) between the movements of two sounds.
func (f flutter) difference(other flutter) float64 {
	sum, total := 0.0, 1e-9
	for r, share := range f.share {
		if share < 0.003 {
			continue // inaudible
		}
		for h := range f.moves[r] {
			for speed, v := range f.moves[r][h] {
				sum += share * math.Abs(math.Log2((other.moves[r][h][speed]+1)/(v+1)))
				total += share
			}
		}
	}
	return sum / total
}

// smoothFrames averages over up to half frames to each side.
func smoothFrames(x []float64, half int) []float64 {
	win := make([]float64, half+1)
	for i := range win {
		win[i] = 1 + math.Cos(math.Pi*float64(i)/float64(half+1))
	}
	out := make([]float64, len(x))
	for t := range x {
		sum, total := 0.0, 0.0
		for k := max(0, t-half); k <= min(len(x)-1, t+half); k++ {
			w := win[max(k-t, t-k)]
			sum += w * x[k]
			total += w
		}
		out[t] = sum / total
	}
	return out
}
