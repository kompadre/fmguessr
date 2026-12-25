package match

import (
	"math"
	"sort"
)

// Strong feedback turns an operator's saw wave into noise, by way of chirps and hums between the
// overtones. That noise is the only breath, bow or hiss a DX7 has, but on a clean sound it is heard
// as a cricket. So feedback may only become unstable when the target has noise itself.

// unstableFrom is the output level of op 6 from which its feedback is unstable, measured on our
// engine: one row per feedback setting from 4 (below that it hardly happens), one column per pitch
// in unstableHz.
var (
	unstableHz   = []float64{33, 98, 262, 458, 785, 1047, 1570, 2093, 3140, 3663, 6279, 7326, 14651}
	unstableFrom = [4][]float64{
		{100, 100, 100, 100, 99, 97, 95, 92, 88, 86, 78, 76, 61},
		{99, 99, 97, 96, 95, 93, 91, 89, 86, 84, 77, 75, 61},
		{94, 93, 92, 91, 90, 89, 87, 86, 83, 81, 75, 73, 60},
		{87, 86, 85, 85, 84, 82, 82, 79, 78, 77, 72, 70, 60},
	}
)

const (
	feedbackMargin = 1.5 // levels

	// By ear, viola (9 dB) and horn (9 dB) need unstable feedback, while a cello (19 dB) and a brass
	// patch (22 dB) are better without.
	noisyBelow = 14.0

	// The noise only sounds during part of each cycle of op 6. Below about this many cycles per
	// second the ear hears the single bursts, like a bit crusher or a helicopter.
	slowestNoise = 200.0
)

// fitFeedback keeps the feedback of op 6 from sounding broken: no noise if the target has none, and
// in the end no chopped noise if it has.
func (e *Evaluator) fitFeedback(voice []byte) {
	if e.clean {
		steadyFeedback(voice, e.Note)
	} else if e.fast && isChopped(voice, e.Note) {
		voice[15], voice[16] = slowestSmooth(e.Note)<<1, 0
	}
}

// feedbackOp returns the pitch and the highest level of op 6 in a voice of pairs. ok is false for
// other algorithms and if op 6 has a fixed pitch.
func feedbackOp(voice []byte, note uint8) (hz, level float64, ok bool) {
	if voice[110] != pairAlgorithm && voice[110] != twoPairsAlgorithm || voice[15]&1 != 0 {
		return 0, 0, false
	}
	ratio := float64(voice[15] >> 1)
	if ratio == 0 {
		ratio = 0.5
	}
	hz = noteHz(note) * ratio * (1 + float64(voice[16])/100)
	return hz, float64(voice[14]) - float64(99-max(voice[4], voice[5], voice[6], voice[7])), true
}

// isChopped tells whether op 6 makes noise, but too slowly.
func isChopped(voice []byte, note uint8) bool {
	hz, level, ok := feedbackOp(voice, note)
	fb := voice[111] & 7
	return ok && hz < slowestNoise && fb > 3 && level > unstableLevel(hz, fb)-feedbackMargin
}

// slowestSmooth is the lowest tuning at which noise sounds smooth.
func slowestSmooth(note uint8) byte { return byte(min(31, math.Ceil(slowestNoise/noteHz(note)))) }

// fastNoise returns the voice with every tuning of op 6 that makes smooth noise, or nothing if its
// noise is not chopped.
func fastNoise(voice []byte, note uint8) [][]byte {
	if !isChopped(voice, note) {
		return nil
	}
	var out [][]byte
	for coarse := slowestSmooth(note); coarse <= 31 && float64(coarse) <= highestRatio(note); coarse++ {
		v := append([]byte(nil), voice...)
		v[15], v[16] = coarse<<1, 0
		out = append(out, v)
	}
	return out
}

// steadyFeedback lowers the feedback of a voice of pairs until it is stable at this note.
func steadyFeedback(voice []byte, note uint8) {
	hz, level, ok := feedbackOp(voice, note)
	if !ok {
		return
	}
	for fb := voice[111] & 7; fb > 3 && level > unstableLevel(hz, fb)-feedbackMargin; fb-- {
		voice[111]--
	}
}

func unstableLevel(hz float64, feedback uint8) float64 {
	levels := unstableFrom[feedback-4]
	if hz <= unstableHz[0] {
		return levels[0]
	}
	for i := 1; i < len(levels); i++ {
		if hz <= unstableHz[i] {
			f := math.Log(hz/unstableHz[i-1]) / math.Log(unstableHz[i]/unstableHz[i-1])
			return levels[i-1] + f*(levels[i]-levels[i-1])
		}
	}
	return levels[len(levels)-1]
}

func noteHz(note uint8) float64 { return 440 * math.Exp2((float64(note)-69)/12) }

// isNoisy tells whether a sound needs noise. Sounds too short to tell count as noisy, which leaves
// the search free.
func isNoisy(samples []float64, note uint8) bool {
	return tonality(samples, note) < noisyBelow
}

// tonality tells in dB how much the energy from 600 to 2000 Hz is bunched into tones: the mean over
// the geometric mean of the spectrum, in the median of all frames that are not too quiet. Noise has
// about 2.5, or up to 10 with tones in it.
func tonality(samples []float64, note uint8) float64 {
	size := 4096
	if note < 45 {
		size = 8192 // overtones are too close for the shorter window
	}
	from, to := 600*size/RenderSampleRate, 2000*size/RenderSampleRate
	win, transform := getHannWindow(size), getRealFFT(size)
	defer transform.put()
	frame, mags := make([]float64, size), make([]float64, size/2+1)
	var energies, tonalities []float64
	loudest := 0.0
	for at := 0; at+size <= len(samples); at += 1024 {
		for i := range frame {
			frame[i] = samples[at+i] * win[i]
		}
		transform.magnitudes(frame, mags)
		energy, mean, logs := 0.0, 0.0, 0.0
		for k, m := range mags {
			energy += m * m
			if k >= from && k < to {
				mean += (m*m + 1e-14) / float64(to-from)
				logs += math.Log10(m*m+1e-14) / float64(to-from)
			}
		}
		loudest = math.Max(loudest, energy)
		energies = append(energies, energy)
		tonalities = append(tonalities, 10*(math.Log10(mean)-logs))
	}
	var loud []float64
	for i, energy := range energies {
		if energy > 1e-3*loudest {
			loud = append(loud, tonalities[i])
		}
	}
	if len(loud) == 0 {
		return 0
	}
	sort.Float64s(loud)
	return loud[len(loud)/2]
}
