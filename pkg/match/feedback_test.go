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

// Slow noise is chopped: it only sounds during part of each cycle. The carrier is high, so that
// its own cycles are too short to count.
func TestFastNoiseIsSmooth(t *testing.T) {
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	// The strongest regular pulse of the highs at 10 to 70 per second, relative to their loudness.
	chopped := func(voice []byte, note uint8) float64 {
		audio := RenderCandidate(DecodeVoicePatch(voice), note, 2*time.Second)[RenderSampleRate/5:]
		const step = RenderSampleRate / 1000
		var loud []float64
		mean := 0.0
		for at := 1; at+step < len(audio); at += step {
			energy := 0.0
			for i := at; i < at+step; i++ {
				d := audio[i] - audio[i-1]
				energy += d * d
			}
			loud = append(loud, math.Sqrt(energy))
			mean += math.Sqrt(energy)
		}
		strongest := 0.0
		for rate := 10.0; rate <= 70; rate += 0.25 {
			var re, im float64
			for i, l := range loud {
				sin, cos := math.Sincos(2 * math.Pi * rate * float64(i*step) / RenderSampleRate)
				re, im = re+l*cos, im+l*sin
			}
			strongest = math.Max(strongest, 2*math.Hypot(re, im)/mean)
		}
		return strongest
	}
	for _, note := range []uint8{29, 41} {
		voice := pairPatch([6]pairOp{{coarse: 0, level: 99, env: held}, {coarse: 12, level: 99, env: held}}, 7).Encode()
		before := chopped(voice, note)
		fast := fastNoise(voice, note)
		if len(fast) == 0 {
			t.Fatalf("note %d: nothing faster", note)
		}
		for _, v := range [][]byte{fast[0], fast[len(fast)/2], fast[len(fast)-1]} {
			if after := chopped(v, note); after > before/2 {
				t.Errorf("note %d: still chopped at ratio %d, %.2f -> %.2f", note, v[15]>>1, before, after)
			}
		}
	}
	stable := pairPatch([6]pairOp{{coarse: 1, level: 70, env: held}, {coarse: 1, level: 99, env: held}}, 6).Encode()
	fast := pairPatch([6]pairOp{{coarse: 5, level: 99, env: held}, {coarse: 1, level: 99, env: held}}, 7).Encode()
	for name, voice := range map[string][]byte{"stable": stable, "fast": fast} {
		if len(fastNoise(voice, 41)) > 0 {
			t.Errorf("%s feedback would be changed", name)
		}
	}
}
