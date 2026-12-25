package match

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

// betweenOvertones returns the share of the energy that is not close to an overtone, in dB.
func betweenOvertones(samples []float64, f0 float64) float64 {
	const size = 1 << 16
	frame, mags, win := make([]float64, size), make([]float64, size/2+1), getHannWindow(size)
	for i := range frame {
		frame[i] = samples[RenderSampleRate/4+i] * win[i]
	}
	transform := getRealFFT(size)
	defer transform.put()
	transform.magnitudes(frame, mags)
	between, all := 1e-12, 1e-12
	for k := 30 * size / RenderSampleRate; k < 16000*size/RenderSampleRate; k++ {
		hz := float64(k) * RenderSampleRate / size
		all += mags[k] * mags[k]
		if math.Abs(hz-math.Round(hz/f0)*f0) > 6 {
			between += mags[k] * mags[k]
		}
	}
	return 10 * math.Log10(between/all)
}

func TestSteadyFeedbackIsPeriodic(t *testing.T) {
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	for _, note := range []uint8{36, 60, 84} {
		for _, ratio := range []uint8{1, 3} {
			if note == 84 && ratio == 3 {
				continue // folds back at half the sample rate even without feedback
			}
			for feedback := uint8(5); feedback <= 7; feedback++ {
				voice := pairPatch([6]pairOp{{coarse: ratio, level: 99, env: held}, {coarse: 1, level: 99, env: held}}, feedback).Encode()
				steadyFeedback(voice, note)
				share := betweenOvertones(RenderCandidate(DecodeVoicePatch(voice), note, 2*time.Second), noteHz(note))
				if share > -45 {
					t.Errorf("note %d ratio %d feedback %d -> %d: %.0f dB between the overtones", note, ratio, feedback, voice[111]&7, share)
				}
			}
		}
	}
}

func TestIsNoisy(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	sound := func(noise, tone float64) []float64 {
		out := make([]float64, 2*RenderSampleRate)
		for i := range out {
			at := 2 * math.Pi * float64(i) / RenderSampleRate
			for k := 1.0; k <= 10; k++ {
				out[i] += math.Sin(at*220*k) / k
			}
			out[i] += noise*rng.NormFloat64() + tone*math.Sin(at*220*4.5)
		}
		return NormalizeRMS(out)
	}
	for _, c := range []struct {
		name        string
		noise, tone float64
		want        bool
	}{{"clean", 0, 0, false}, {"a little hiss", 0.02, 0, false}, {"breath", 0.6, 0, true}, {"another tone", 0, 0.3, false}} {
		samples := sound(c.noise, c.tone)
		if got := isNoisy(samples, 57); got != c.want {
			t.Errorf("%s: noisy = %v (tonality %.1f dB)", c.name, got, tonality(samples, 57))
		}
	}
}
