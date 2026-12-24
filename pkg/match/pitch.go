package match

import (
	"math"
	"math/cmplx"
	"sort"

	"github.com/madelynnblue/go-dsp/fft"
)

const (
	pitchFrameSize = 4096
	pitchHopSize   = 1024
	pitchMinHz     = 30.0
	pitchMaxHz     = 4500.0
	maxPitchCands  = 4

	// Notes below pitchMinHz need a longer frame, which blurs everything else: second try only.
	deepFrameSize = 8192
	deepMinHz     = 15.0

	// The DX7's top key. Sounds above it are played two octaves lower: up there, only a handful of
	// ratios stay below half the sample rate, and hardly any reach partials below the key's pitch.
	highestKey = 96
)

// Confidence levels. White noise scores below 0.01; a clear single pitch scores above 0.7.
const (
	minNoteConfidence   = 0.15 // below this, fall back to C4
	minDetuneConfidence = 0.5  // below this, do not trust the cents offset
)

// PitchCandidate is one plausible fundamental. Confidences of all candidates sum to at most 1;
// the remainder is evidence for "no clear pitch".
type PitchCandidate struct {
	Freq       float64 `json:"freq_hz"`
	Confidence float64 `json:"confidence"`
}

// pitchThresholds are the peak-picking thresholds that vote in each frame, with their weights.
// A high threshold accepts only near-perfect repetition and favours long periods; a low one
// accepts the first rough repetition and favours short periods. Sounds with one clear pitch
// give the same answer at every threshold.
var pitchThresholds = []struct{ k, weight float64 }{
	{0.80, 0.10}, {0.85, 0.20}, {0.90, 0.30}, {0.94, 0.25}, {0.97, 0.15},
}

type lagPeak struct{ lag, val float64 }

// periodicityPeaks returns the local maxima of the normalized autocorrelation (McLeod's NSDF)
// within the pitch range, shortest period first. A value of 1 means perfect repetition.
func periodicityPeaks(frame []float64, sampleRate int, minHz float64) []lagPeak {
	n := len(frame)
	maxLag := min(int(float64(sampleRate)/minHz), n/2)
	minLag := max(int(float64(sampleRate)/pitchMaxHz), 2)
	if maxLag <= minLag+1 {
		return nil
	}

	mean := 0.0
	for _, v := range frame {
		mean += v
	}
	mean /= float64(n)

	size := 1
	for size < n+maxLag {
		size *= 2
	}
	buf := make([]complex128, size)
	energy := 0.0
	for i, v := range frame {
		v -= mean
		buf[i] = complex(v, 0)
		energy += v * v
	}
	if energy/float64(n) < 1e-10 {
		return nil
	}
	spectrum := fft.FFT(buf)
	for i, v := range spectrum {
		spectrum[i] = v * cmplx.Conj(v)
	}
	acorr := fft.IFFT(spectrum)

	nsdf := make([]float64, maxLag+1)
	norm := 2 * energy
	for lag := 0; lag <= maxLag; lag++ {
		if norm > 1e-12 {
			nsdf[lag] = 2 * real(acorr[lag]) / norm
		}
		a, b := frame[lag]-mean, frame[n-1-lag]-mean
		norm -= a*a + b*b
	}

	// Skip the lobe around lag 0: a peak only counts after the curve has gone negative.
	start := 1
	for start < maxLag && nsdf[start] > 0 {
		start++
	}

	var peaks []lagPeak
	for lag := max(start, minLag); lag < maxLag; lag++ {
		l, c, r := nsdf[lag-1], nsdf[lag], nsdf[lag+1]
		if c <= 0 || c < l || c <= r {
			continue
		}
		p := lagPeak{float64(lag), c}
		if d := l - 2*c + r; d < 0 { // parabolic interpolation: single lags are 50+ cents apart up high
			shift := 0.5 * (l - r) / d
			p.lag += shift
			p.val = c - 0.25*(l-r)*shift
		}
		peaks = append(peaks, p)
	}
	return peaks
}

type pitchVote struct{ freq, weight float64 }

// framePitchVotes lets each threshold pick the shortest period that repeats well enough.
func framePitchVotes(frame []float64, sampleRate int, minHz float64) []pitchVote {
	peaks := periodicityPeaks(frame, sampleRate, minHz)
	best := 0.0
	for _, p := range peaks {
		best = math.Max(best, p.val)
	}
	if best <= 0 {
		return nil
	}
	clarity := math.Min(best, 1)
	var votes []pitchVote
	for _, th := range pitchThresholds {
		for _, p := range peaks {
			if p.val >= th.k*best {
				votes = append(votes, pitchVote{float64(sampleRate) / p.lag, th.weight * clarity})
				break
			}
		}
	}
	return votes
}

// groupPitchVotes merges votes within half a semitone and returns them strongest first.
func groupPitchVotes(votes []pitchVote, total float64) []PitchCandidate {
	sort.SliceStable(votes, func(i, j int) bool { return votes[i].weight > votes[j].weight })
	type group struct{ logSum, weight, center float64 }
	var groups []group
	for _, v := range votes {
		lf, found := math.Log2(v.freq), false
		for g := range groups {
			if math.Abs(lf-groups[g].center) < 0.5/12 {
				groups[g].logSum += lf * v.weight
				groups[g].weight += v.weight
				groups[g].center = groups[g].logSum / groups[g].weight
				found = true
				break
			}
		}
		if !found {
			groups = append(groups, group{lf * v.weight, v.weight, lf})
		}
	}
	sort.SliceStable(groups, func(i, j int) bool { return groups[i].weight > groups[j].weight })
	var out []PitchCandidate
	for _, g := range groups {
		if len(out) == maxPitchCands {
			break
		}
		out = append(out, PitchCandidate{math.Exp2(g.center), g.weight / total})
	}
	return out
}

// DetectPitchFrame estimates the fundamental frequency of a single frame.
// Returns the frequency in Hz and a confidence of 0-1, or 0, 0 if nothing repeats.
func DetectPitchFrame(frame []float64, sampleRate int) (float64, float64) {
	cands := groupPitchVotes(framePitchVotes(frame, sampleRate, pitchMinHz), 1)
	if len(cands) == 0 {
		return 0, 0
	}
	return cands[0].Freq, cands[0].Confidence
}

// DetectPitchCandidates returns the plausible fundamentals of a sound, most likely first.
// Louder frames count for more. A single dominant candidate means a clear pitch; several close
// ones mean the sound is ambiguous (typically octaves, or inharmonic partials).
func DetectPitchCandidates(samples []float64, sampleRate int) []PitchCandidate {
	cands := detectPitchCandidates(samples, sampleRate, pitchFrameSize, pitchMinHz)
	if len(cands) > 0 && cands[0].Confidence >= minNoteConfidence {
		return cands
	}
	deep := detectPitchCandidates(samples, sampleRate, deepFrameSize, deepMinHz)
	if len(deep) > 0 && deep[0].Confidence >= minDetuneConfidence {
		return deep
	}
	return cands
}

func detectPitchCandidates(samples []float64, sampleRate, frameSize int, minHz float64) []PitchCandidate {
	size := min(frameSize, len(samples))
	if size < 512 {
		return nil
	}
	var rms []float64
	loudest := 0.0
	for start := 0; start+size <= len(samples); start += pitchHopSize {
		r := CalcRMS(samples[start : start+size])
		rms = append(rms, r)
		loudest = math.Max(loudest, r)
	}
	if loudest < 1e-5 {
		return nil
	}

	var votes []pitchVote
	total := 0.0
	for i, r := range rms {
		w := r / loudest
		if w < 0.05 { // tail noise
			continue
		}
		total += w
		start := i * pitchHopSize
		for _, v := range framePitchVotes(samples[start:start+size], sampleRate, minHz) {
			votes = append(votes, pitchVote{v.freq, v.weight * w})
		}
	}
	return groupPitchVotes(votes, total)
}

// ResolveNote picks the MIDI note to render at and how far the target is detuned from it, in
// cents. A requestedNote >= 0 wins over detection; the detune is then only used if the detected
// pitch is within half a semitone of that note in any octave, because patches often sound an
// octave away from their key. A detected pitch above highestKey gives a key two octaves lower.
func ResolveNote(f TargetFeatures, requestedNote int) (note int, detuneCents float64) {
	note = 60
	if requestedNote >= 0 {
		note = min(requestedNote, 127)
	}
	if f.F0 <= deepMinHz || f.F0Confidence < minNoteConfidence {
		return note, 0
	}
	exact := 69 + 12*math.Log2(f.F0/440)
	if requestedNote < 0 {
		for math.Round(exact) > highestKey {
			exact -= 24
		}
		note = max(0, min(127, int(math.Round(exact))))
	}
	off := exact - float64(note)
	off -= 12 * math.Round(off/12)
	if cents := 100 * off; f.F0Confidence >= minDetuneConfidence && math.Abs(cents) <= 50 {
		detuneCents = cents
	}
	return note, detuneCents
}

// Retune shifts samples by the given cents (positive = up), keeping the length. It is meant for
// detune-sized corrections: duration changes along with pitch, by about 3% at 50 cents.
func Retune(samples []float64, cents float64) []float64 {
	const step = 10 // rate granularity: 0.2 cents, with a filter bank small enough to build
	dst := int(math.Round(RenderSampleRate*math.Exp2(-cents/1200)/step)) * step
	if dst == RenderSampleRate {
		return samples
	}
	return TrimOrPad(Resample(samples, RenderSampleRate, dst), len(samples))
}
