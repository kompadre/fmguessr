package match

import "math"

// The attack is over long before the main spectra, 90 ms or more each, can tell what happens in
// it. So the first 100 ms are compared once more, in short slices and wide bands.

const (
	attackHop    = RenderSampleRate / 200 // 5 ms
	attackFrames = 20
	attackShift  = 2 // frames by which an attack may come early or late
	attackWeight = 0.3
	// The last climb listens to the attack this much. From the start it would cost the spectrum
	// and the loudness curve, because the search then settles for other kinds of sounds.
	lastAttackWeight = 2
)

// attack holds what the ear gets of the start of the target.
type attack struct {
	weight  float64 // in the score
	bands   soundBands
	hearing []float64
	loudest float64
	heard   [][]float64
	usual   float64 // energy that this many frames have on average over the whole sound
}

func newAttack(target []float64, note uint8) *attack {
	a := &attack{weight: attackWeight, bands: soundBands{size: 512, hop: attackHop}}
	if note < 45 {
		a.bands.size = 1024 // must hold a whole period
	}
	bin := float64(RenderSampleRate) / float64(a.bands.size)
	for at := 1; float64(at)*bin < 16000; {
		width := max(1, int(math.Round(float64(at)*0.25)))
		a.bands.lo, a.bands.hi = append(a.bands.lo, at), append(a.bands.hi, at+width)
		a.hearing = append(a.hearing, earSensitivity((float64(at)+float64(width-1)/2)*bin))
		at += width
	}
	whole := a.listen(target, len(target)/attackHop)
	for _, row := range whole {
		for _, v := range row {
			a.loudest = math.Max(a.loudest, v)
		}
	}
	a.compress(whole, 1)
	for _, row := range whole {
		for _, v := range row {
			a.usual += v * v
		}
	}
	a.usual *= attackFrames / math.Max(1, float64(len(whole)))
	a.heard = whole[:min(len(whole), attackFrames)]
	return a
}

func (a *attack) listen(samples []float64, frames int) [][]float64 {
	centers := make([]int, 0, frames)
	for t := 0; t < frames && t*attackHop < len(samples); t++ {
		centers = append(centers, t*attackHop)
	}
	rows := a.bands.spectraAt(samples[:min(len(samples), frames*attackHop+a.bands.size)], centers)
	for _, row := range rows {
		for i := range row {
			row[i] *= a.hearing[i]
		}
	}
	return rows
}

func (a *attack) compress(rows [][]float64, scale float64) {
	for _, row := range rows {
		for i, v := range row {
			row[i] = compress(v * scale / (a.loudest + 1e-12))
		}
	}
}

// difference is 0 for the same attack and 1 for nothing in common. A quiet attack counts less.
// scale brings the candidate to the level of the target.
func (a *attack) difference(candidate []float64, scale float64) float64 {
	rows := a.listen(candidate, attackFrames+attackShift)
	a.compress(rows, scale)
	best := math.Inf(1)
	for shift := -attackShift; shift <= attackShift; shift++ {
		diff, energy := 0.0, 1e-12
		for t := range a.heard {
			for i, want := range a.heard[t] {
				have := 0.0
				if at := t + shift; at >= 0 && at < len(rows) {
					have = rows[at][i]
				}
				diff += (want - have) * (want - have)
				energy += want*want + have*have
			}
		}
		best = math.Min(best, diff/math.Max(energy, a.usual))
	}
	return math.Sqrt(best)
}
