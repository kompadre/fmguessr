package match

import (
	"math"
	"sort"
	"time"
)

// When the key is let go, every part of a sound changes course at the same moment: it falls faster
// than it did before, in a straight line, and never gets loud again. findReleases looks for that
// moment. The weights were trained on 1500 codebook patches played with known release times.

const (
	releaseHop   = 220 // samples between frames, 5 ms
	releaseSize  = 1024
	releaseFloor = 1e-6 // -60 dB
	likelyEnough = 0.1  // chance that makes a release worth trying
	maxReleases  = 3    // to try per sound
)

var (
	releaseBands   = []float64{0, 170, 300, 480, 720, 1050, 1500, 2150, 3100, 4500, 6500, 9500, 16000} // Hz
	releaseWindows = [3][2]int{{16, 10}, {24, 20}, {30, 40}}                                           // frames before and after
)

// releaseSigns is what speaks for a release at one moment.
type releaseSigns struct {
	bends  [3]float64 // by window: how many dB the bands fall below their course, relative to their noise
	total  [3]float64 // the same for the whole sound
	share  [3]float64 // part of the sound that bends
	before [3]float64 // slope of the whole sound before, dB per frame
	rise   float64    // how much louder it gets again later, dB
	level  float64    // dB above the floor
}

// strength ranks the moments of one sound.
func (s releaseSigns) strength() float64 {
	return s.bends[0] + s.bends[1] + s.bends[2] + s.total[0]
}

func (s releaseSigns) chance() float64 {
	x := 0.7069*s.bends[0] + 0.4274*s.total[2] + 2.8006*s.share[2] - 6.9551*s.before[2] - 0.1077*s.rise + 0.11364*s.level - 11.637
	return 1 / (1 + math.Exp(-x))
}

// release is a moment at which the key may have been let go.
type release struct {
	at     time.Duration
	chance float64
}

// findReleases returns the moments worth trying, the most likely one first.
func findReleases(samples []float64) []release {
	const near = 6 // frames in which there is only one release
	var found []release
	signs := listenForRelease(samples)
	for t := 8; t < len(signs)-near; t++ {
		s := signs[t].strength()
		if s <= 0.5 {
			continue
		}
		strongest := true
		for i := max(0, t-near); i <= t+near; i++ {
			strongest = strongest && signs[i].strength() <= s
		}
		if c := signs[t].chance(); strongest && c > likelyEnough {
			found = append(found, release{time.Duration(t*releaseHop) * time.Second / RenderSampleRate, c})
		}
	}
	sort.SliceStable(found, func(i, j int) bool { return found[i].chance > found[j].chance })
	return found[:min(len(found), maxReleases)]
}

func listenForRelease(samples []float64) []releaseSigns {
	bands := soundBands{size: releaseSize, hop: releaseHop}
	bin := float64(RenderSampleRate) / releaseSize
	for i := 1; i < len(releaseBands); i++ {
		bands.lo = append(bands.lo, int(math.Ceil(releaseBands[i-1]/bin)))
		bands.hi = append(bands.hi, int(math.Ceil(releaseBands[i]/bin)))
	}
	energy := bands.spectra(samples)
	whole, loudest := make([]float64, len(energy)), 1e-12
	for t, row := range energy {
		for i, v := range row {
			row[i] = v * v
			whole[t] += row[i]
		}
		loudest = math.Max(loudest, whole[t])
	}
	db := func(v float64) float64 { return 10 * math.Log10(v/loudest+releaseFloor) }
	curves := make([][]float64, len(bands.lo)+1) // the last one is the whole sound
	for i := range curves {
		curves[i] = make([]float64, len(energy))
		for t, row := range energy {
			if i < len(row) {
				curves[i][t] = db(row[i])
			} else {
				curves[i][t] = db(whole[t])
			}
		}
	}
	level := curves[len(bands.lo)]

	signs := make([]releaseSigns, len(energy))
	for w, size := range releaseWindows {
		before, after := size[0], size[1]
		fit := newBrokenLine(before, after)
		for t := before; t < len(signs); t++ {
			s := &signs[t]
			if t >= len(signs)-after { // too close to the end: go by the shorter window
				if w > 0 {
					s.bends[w], s.total[w], s.share[w], s.before[w] = s.bends[w-1], s.total[w-1], s.share[w-1], s.before[w-1]
				}
				continue
			}
			sum, bent := 1e-9, 0.0
			for i := range bands.lo {
				weight := 0.0
				for _, row := range energy[t-before : t] {
					weight += row[i]
				}
				weight = math.Sqrt(weight / float64(before))
				_, bend := fit.bend(curves[i][t-before : t+after+1])
				sum += weight
				s.bends[w] += weight * math.Min(8, math.Max(-4, bend))
				if bend > 1 {
					bent += weight
				}
			}
			s.bends[w] /= sum
			slope, bend := fit.bend(level[t-before : t+after+1])
			s.total[w] = math.Min(8, math.Max(-4, bend))
			s.share[w], s.before[w] = bent/sum, math.Min(1, math.Max(-2, slope))
		}
	}
	for t := range signs {
		lowest := math.Inf(1)
		for _, v := range level[t:] {
			lowest = math.Min(lowest, v)
			signs[t].rise = math.Min(20, math.Max(signs[t].rise, v-lowest))
		}
		signs[t].level = level[t] + 60
	}
	return signs
}

// brokenLine fits a line that may bend at one point: y = a + b*x + c*max(0, x).
type brokenLine struct {
	before, after int
	inverse       [3][3]float64 // of the normal equations
}

func newBrokenLine(before, after int) brokenLine {
	var m [3][3]float64
	for x := -before; x <= after; x++ {
		v := [3]float64{1, float64(x), float64(max(0, x))}
		for i := range m {
			for j := range m {
				m[i][j] += v[i] * v[j]
			}
		}
	}
	f := brokenLine{before: before, after: after}
	minor := func(i, j int) float64 {
		a, b, c, d := (i+1)%3, (i+2)%3, (j+1)%3, (j+2)%3
		return m[a][c]*m[b][d] - m[a][d]*m[b][c]
	}
	det := m[0][0]*minor(0, 0) + m[0][1]*minor(0, 1) + m[0][2]*minor(0, 2)
	for i := range m {
		for j := range m {
			f.inverse[i][j] = minor(j, i) / det
		}
	}
	return f
}

// bend returns the slope before the bend, and how far the curve has fallen below that line at the
// end of the window, relative to how noisy the curve is.
func (f brokenLine) bend(curve []float64) (slope, bend float64) {
	var sum, c [3]float64
	for i, y := range curve {
		x := i - f.before
		sum[0] += y
		sum[1] += y * float64(x)
		sum[2] += y * float64(max(0, x))
	}
	for i := range c {
		for j := range sum {
			c[i] += f.inverse[i][j] * sum[j]
		}
	}
	noise := 0.0
	for i, y := range curve {
		x := i - f.before
		d := y - c[0] - c[1]*float64(x) - c[2]*float64(max(0, x))
		noise += d * d
	}
	noise = math.Sqrt(noise / float64(len(curve)))
	return c[1], -c[2] * float64(f.after) / (1.5 + 2*noise)
}
