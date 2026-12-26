package match

import (
	"math"
)

// soundBands splits short-time spectra into bands: single FFT bins at the bottom, 1.5% wide
// further up, where the ear resolves relative rather than absolute differences.
type soundBands struct {
	size, hop int
	lo, hi    []int
}

func newSoundBands(note uint8) soundBands {
	b := soundBands{size: 4096, hop: 1024}
	if note < 45 {
		b.size = 8192 // partials are too close for the shorter window
	}
	bin := float64(RenderSampleRate) / float64(b.size)
	limit := int(12000 / bin)
	for at := int(math.Ceil(20 / bin)); at < limit; {
		width := max(1, int(float64(at)*0.015))
		b.lo, b.hi = append(b.lo, at), append(b.hi, at+width)
		at += width
	}
	return b
}

// spectra returns one row of band magnitudes per hop.
func (b soundBands) spectra(samples []float64) [][]float64 {
	centers := make([]int, len(samples)/b.hop+1)
	for t := range centers {
		centers[t] = t * b.hop
	}
	return b.spectraAt(samples, centers)
}

// spectraAt returns one row of band magnitudes per position.
func (b soundBands) spectraAt(samples []float64, centers []int) [][]float64 {
	padded := make([]float64, len(samples)+b.size)
	copy(padded[b.size/2:], samples)
	win := getHannWindow(b.size)
	transform := getRealFFT(b.size)
	defer transform.put()
	frame, mags := make([]float64, b.size), make([]float64, b.size/2+1)
	rows := make([][]float64, len(centers))
	flat := make([]float64, len(rows)*len(b.lo))
	for t, at := range centers {
		for i, v := range padded[at : at+b.size] {
			frame[i] = v * win[i]
		}
		transform.magnitudes(frame, mags)
		rows[t] = flat[t*len(b.lo) : (t+1)*len(b.lo)]
		for i := range rows[t] {
			energy := 0.0
			for k := b.lo[i]; k < b.hi[i]; k++ {
				energy += mags[k] * mags[k]
			}
			rows[t][i] = math.Sqrt(energy)
		}
	}
	return rows
}

// soundTarget is the target side of the search distance.
type soundTarget struct {
	bands   soundBands
	weights []float64   // per band
	spec    [][]float64 // weighted
	level   []float64

	// What the ear gets of it, see heard.
	hearing []float64   // sensitivity per band
	loudest float64     // cell after sensitivity
	rms     float64     // of all cells after sensitivity
	heard   [][]float64 // compressed
	energy  float64     // sum of squares of heard
	flutter flutter
	attack  *attack
}

// faintest is what the ear still hears next to the loudest cell: -60 dB.
const faintest = 1e-3

// earSensitivity follows the A-weighting curve, at 70% of its depth in dB: sounds are played louder
// than the quiet tones the curve was made for, and the ear is flatter there.
func earSensitivity(hz float64) float64 {
	f := hz * hz
	a := 12194 * 12194 * f * f / ((f + 20.6*20.6) * math.Sqrt((f+107.7*107.7)*(f+737.9*737.9)) * (f + 12194*12194))
	return math.Pow(1.2589*a, 0.7)
}

// compress turns a level relative to the loudest cell into something like loudness. The square
// root keeps quiet parts audible: a partial 40 dB down still counts a tenth, not a hundredth.
func compress(x float64) float64 {
	return math.Sqrt(x+faintest) - math.Sqrt(faintest)
}

func newSoundTarget(target []float64, note uint8) *soundTarget {
	bands := newSoundBands(note)
	s := soundTargetFrom(bands, bands.spectra(target), loudnessCurve(target))
	s.attack = newAttack(target, note)
	return s
}

func soundTargetFrom(bands soundBands, spec [][]float64, level []float64) *soundTarget {
	s := &soundTarget{bands: bands, spec: spec, level: level}
	s.weights = make([]float64, len(s.bands.lo))
	loudest := 0.0
	for i := range s.weights {
		for _, row := range s.spec {
			s.weights[i] += row[i] / float64(len(s.spec))
		}
		loudest = math.Max(loudest, s.weights[i])
	}
	// Quiet high partials matter to the ear far more than their energy suggests, so scale each
	// band by one over the square root of its average.
	for i := range s.weights {
		s.weights[i] = 1 / math.Sqrt(s.weights[i]+0.003*loudest+1e-12)
	}
	for _, row := range s.spec {
		for i := range row {
			row[i] *= s.weights[i]
		}
	}
	s.listen()
	return s
}

func (s *soundTarget) listen() {
	bin := float64(RenderSampleRate) / float64(s.bands.size)
	s.hearing = make([]float64, len(s.weights))
	for i := range s.hearing {
		s.hearing[i] = earSensitivity(float64(s.bands.lo[i]+s.bands.hi[i]) / 2 * bin)
	}
	s.heard = make([][]float64, len(s.spec))
	for t, row := range s.spec {
		s.heard[t] = make([]float64, len(row))
		for i, v := range row {
			v *= s.hearing[i] / s.weights[i]
			s.heard[t][i] = v
			s.loudest = math.Max(s.loudest, v)
			s.rms += v * v
		}
	}
	s.rms = math.Sqrt(s.rms)
	s.flutter = s.bands.flutterOf(s.heard)
	for _, row := range s.heard {
		for i, v := range row {
			row[i] = compress(v / (s.loudest + 1e-12))
			s.energy += row[i] * row[i]
		}
	}
}

// distance compares what the ear gets of both sounds over time, at equal overall level, plus
// the mean loudness error in units of 20 dB and a little for the wrong flutter and attack.
// 0 = identical; around 1 = nothing in common.
func (s *soundTarget) distance(candidate []float64) float64 {
	spec := s.bands.spectra(candidate)
	rms := 0.0
	for _, row := range spec {
		for i := range row {
			row[i] *= s.hearing[i]
			rms += row[i] * row[i]
		}
	}
	rms = math.Sqrt(rms)
	if rms < 1e-6 || s.energy < 1e-12 {
		return 10
	}
	flutterErr := s.flutter.difference(s.bands.flutterOf(spec))
	scale := s.rms / rms / s.loudest
	var dot, energy float64
	for t, row := range spec {
		for i, v := range row {
			v = compress(v * scale)
			dot += v * s.heard[t][i]
			energy += v * v
		}
	}
	// What is left after subtracting the best scaled candidate.
	left := math.Max(0, 1-dot*dot/(energy*s.energy))
	levelErr := 0.0
	for i, v := range loudnessCurve(candidate) {
		levelErr += math.Abs(v - s.level[i])
	}
	return math.Sqrt(left) + levelErr/float64(max(1, len(s.level)))/20 + flutterWeight*flutterErr + s.attack.weight*s.attack.difference(candidate, s.rms/rms)
}

// loudnessCurve returns the level every 10 ms, in dB below the loudest moment, down to -50.
func loudnessCurve(samples []float64) []float64 {
	const frame = RenderSampleRate / 100
	out := make([]float64, len(samples)/frame)
	loudest := 1e-9
	for i := range out {
		out[i] = CalcRMS(samples[i*frame : (i+1)*frame])
		loudest = math.Max(loudest, out[i])
	}
	for i := range out {
		out[i] = math.Max(-50, 20*math.Log10(out[i]/loudest+1e-9))
	}
	return out
}
