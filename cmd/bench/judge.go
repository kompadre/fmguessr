package main

import (
	"math"
	"math/cmplx"
	"sync"
	"time"

	"github.com/madelynnblue/go-dsp/fft"

	"github.com/kompadre/fmguessr/pkg/match"
)

// Verdict scores a match with measures the search never optimises. Lower is better for all.
type Verdict struct {
	Spectrum   float64  `json:"spectrum"`              // multi-resolution STFT distance
	Envelope   float64  `json:"envelope_db"`           // mean loudness error over time, dB
	Attack     float64  `json:"attack_db"`             // mean error by frequency and time over the first 80 ms, dB
	PitchCents *float64 `json:"pitch_cents,omitempty"` // nil if the target has no clear pitch
	Clap       *float64 `json:"clap,omitempty"`        // 1 - cosine similarity of CLAP embeddings
}

const rate = match.RenderSampleRate

// prepared is a target the way the matcher and the judges get to hear it.
type prepared struct {
	audio    []float64 // padded to targetDur, original tuning; what Run receives
	features match.TargetFeatures
	note     int
	cents    float64

	heard []float64     // retuned to the note and cut to what was recorded
	gate  time.Duration // when it falls silent
	echo  match.Echo    // delay effect on heard; the matcher works without it
}

func loadTarget(path string, note int) (*prepared, error) {
	samples, sampleRate, err := match.LoadWav(path)
	if err != nil {
		return nil, err
	}
	n := int(targetDur.Seconds() * rate)
	samples = match.TrimLeadingSilence(samples, sampleRate)
	samples = samples[:min(len(samples), n)]

	wet := samples
	samples, echo := match.WithoutEcho(samples, sampleRate)
	p := &prepared{features: match.ExtractFeatures(samples, sampleRate), echo: echo}
	match.MeasureBend(samples, sampleRate, &p.features)
	requested := -1
	if note > 0 {
		requested = note
	}
	p.note, p.cents = match.ResolveNote(p.features, requested)
	p.audio = match.NormalizeRMS(match.TrimOrPad(match.NormalizeRMS(samples), n))

	dry := match.Retune(p.audio, -p.cents)
	p.heard, p.gate = dry, targetDur
	if echo.Time > 0 {
		p.heard = match.Retune(match.NormalizeRMS(match.TrimOrPad(match.NormalizeRMS(wet), n)), -p.cents)
		p.echo.Time *= math.Pow(2, p.cents/1200) // retuning stretches the delay too
	}
	if end, cutOff := match.NoteEnd(match.RemoveRumble(dry, rate), rate); end < len(dry) {
		p.gate = time.Duration(end) * time.Second / rate
		if cutOff {
			p.heard = p.heard[:end]
		}
	}
	return p, nil
}

// play renders a patch the way the target was played. released is when the matcher heard the key
// being let go, 0 = not.
func (p *prepared) play(c *match.Candidate, released time.Duration) []float64 {
	gate := p.gate
	if released > 0 {
		gate = min(gate, released)
	}
	audio := match.RenderCandidateWithGate(c, uint8(p.note), gate, targetDur)
	return match.TrimOrPad(p.echo.Add(audio, rate), len(p.heard))
}

type judge struct {
	clap *match.ClapTagger // nil = skip
	mu   sync.Mutex
}

// verdict compares a patch with the target. Both are aligned at their onset first, so how much
// lead-in a recording happens to have does not count.
func (j *judge) verdict(p *prepared, c *match.Candidate, released time.Duration) (Verdict, error) {
	return j.compare(p.heard, p.play(c, released))
}

func (j *judge) compare(target, cand []float64) (Verdict, error) {
	target, cand = alignOnsets(match.RemoveRumble(target, rate), match.RemoveRumble(cand, rate))
	v := Verdict{Spectrum: spectrumDistance(target, cand), Envelope: envelopeError(target, cand), Attack: attackError(target, cand)}

	// Any plausible reading of the target's pitch will do.
	want := match.DetectPitchCandidates(target, rate)
	if len(want) > 0 && want[0].Confidence >= 0.5 {
		off := 1200.0 // no pitch at all counts as an octave off
		if got := match.DetectPitchCandidates(cand, rate); len(got) > 0 {
			off = math.Inf(1)
			for _, w := range want {
				if w.Confidence >= want[0].Confidence/3 {
					off = math.Min(off, math.Abs(1200*math.Log2(got[0].Freq/w.Freq)))
				}
			}
		}
		v.PitchCents = &off
	}
	if j.clap != nil {
		j.mu.Lock()
		defer j.mu.Unlock()
		a, err := j.clap.Embed(match.Resample(target, rate, 48000))
		if err != nil {
			return v, err
		}
		b, err := j.clap.Embed(match.Resample(cand, rate, 48000))
		if err != nil {
			return v, err
		}
		dot := 0.0
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
		}
		d := 1 - dot
		v.Clap = &d
	}
	return v, nil
}

// alignOnsets starts both sounds at their onset and gives them the same length and level.
func alignOnsets(a, b []float64) (x, y []float64) {
	a, b = a[onset(a):], b[onset(b):]
	n := min(len(a), len(b))
	return match.NormalizeRMS(a[:n]), match.NormalizeRMS(b[:n])
}

func onset(samples []float64) int {
	const frame = rate / 200 // 5 ms
	loudest := 0.0
	for i := 0; i+frame <= len(samples); i += frame {
		loudest = math.Max(loudest, match.CalcRMS(samples[i:i+frame]))
	}
	for i := 0; i+frame <= len(samples); i += frame {
		if match.CalcRMS(samples[i:i+frame]) > 0.05*loudest {
			return min(i, len(samples)/2)
		}
	}
	return 0
}

// spectrumDistance averages spectral convergence and log-magnitude error over three window sizes,
// so neither fine pitch detail nor fast attacks are missed.
func spectrumDistance(a, b []float64) float64 {
	const floor = 1e-3 // relative to the loudest bin: 60 dB of range
	total := 0.0
	sizes := []int{512, 2048, 8192}
	for _, size := range sizes {
		sa, sb := stft(a, size), stft(b, size)
		peak := 0.0
		for i := range sa {
			peak = math.Max(peak, sa[i])
		}
		var diff, ref, logErr float64
		loud := 0
		for i := range sa {
			diff += (sa[i] - sb[i]) * (sa[i] - sb[i])
			ref += sa[i] * sa[i]
			// Bins that are inaudible in both say nothing.
			x, y := math.Max(sa[i]/peak, floor), math.Max(sb[i]/peak, floor)
			if x > floor || y > floor {
				logErr += math.Abs(math.Log10(x / y))
				loud++
			}
		}
		if ref > 0 && loud > 0 {
			total += math.Sqrt(diff/ref) + logErr/float64(loud)
		}
	}
	return total / float64(len(sizes))
}

// attackError is the mean difference in level over the first 80 ms, by frequency and time, in dB
// down to 50 dB below the loudest moment of the sound. Bands are half an octave wide.
func attackError(a, b []float64) float64 {
	const (
		size  = 512
		hops  = 2 * rate * 80 / 1000 / size
		floor = 1e-5 // energy
	)
	bands := func(s []float64) (levels []float64, loudest float64) {
		mags := stft(append(make([]float64, size/2), s...), size)
		for t := 0; (t+1)*(size/2+1) <= len(mags); t++ {
			row := mags[t*(size/2+1) : (t+1)*(size/2+1)]
			for from := 1.0; from < size/2; {
				to := math.Max(from+1, from*math.Sqrt2)
				if from == 1 {
					from = 0 // everything below the first band
				}
				energy := 0.0
				for k := int(from); k < min(int(to), len(row)); k++ {
					energy += row[k] * row[k]
				}
				if loudest = math.Max(loudest, energy); t < hops {
					levels = append(levels, energy)
				}
				from = to
			}
		}
		return levels, loudest
	}
	la, peak := bands(a)
	lb, _ := bands(b)
	sum, n := 0.0, 0
	for i := range min(len(la), len(lb)) {
		x, y := la[i]/(peak+1e-12), lb[i]/(peak+1e-12)
		if x > floor || y > floor {
			sum += math.Abs(10 * math.Log10(math.Max(x, floor)/math.Max(y, floor)))
			n++
		}
	}
	return sum / float64(max(1, n))
}

func stft(samples []float64, size int) []float64 {
	if len(samples) < size {
		samples = match.TrimOrPad(samples, size)
	}
	var out []float64
	frame := make([]float64, size)
	for at := 0; at+size <= len(samples); at += size / 2 {
		for i := range frame {
			frame[i] = samples[at+i] * (0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(size)))
		}
		for _, v := range fft.FFTReal(frame)[:size/2+1] {
			out = append(out, cmplx.Abs(v))
		}
	}
	return out
}

// envelopeError is the mean difference in loudness over time, in dB, down to 50 dB below the peak.
func envelopeError(a, b []float64) float64 {
	const frame = rate / 100
	level := func(s []float64) []float64 {
		var out []float64
		peak := 1e-9
		for i := 0; i+frame <= len(s); i += frame {
			r := match.CalcRMS(s[i : i+frame])
			out = append(out, r)
			peak = math.Max(peak, r)
		}
		for i := range out {
			out[i] = math.Max(-50, 20*math.Log10(out[i]/peak+1e-9))
		}
		return out
	}
	la, lb := level(a), level(b)
	if len(la) == 0 {
		return 0
	}
	sum := 0.0
	for i := range la {
		sum += math.Abs(la[i] - lb[i])
	}
	return sum / float64(len(la))
}
