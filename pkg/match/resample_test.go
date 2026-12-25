package match

import (
	"math"
	"path/filepath"
	"testing"
)

func testTone(freq float64, rate, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = 0.5 * math.Sin(2*math.Pi*freq*float64(i)/float64(rate))
	}
	return out
}

// A resampled tone must equal the same tone generated directly at the output rate.
func TestResamplePreservesPitchAndDuration(t *testing.T) {
	for _, src := range []int{8000, 22050, 32000, 48000, 96000} {
		out := Resample(testTone(440, src, src), src, RenderSampleRate)
		if d := len(out) - RenderSampleRate; d < -1 || d > 1 {
			t.Errorf("%d Hz: 1s became %d samples, want %d", src, len(out), RenderSampleRate)
		}
		want := testTone(440, RenderSampleRate, len(out))
		worst := 0.0
		for i := 2000; i < len(out)-2000; i++ { // skip filter edges
			worst = math.Max(worst, math.Abs(out[i]-want[i]))
		}
		if worst > 1e-3 {
			t.Errorf("%d Hz: max error %.2g against a directly generated tone", src, worst)
		}
	}
}

func TestResampleRejectsAliases(t *testing.T) {
	// 30 kHz cannot exist at 44.1 kHz; without filtering it would fold to 14.1 kHz.
	out := Resample(testTone(30000, 96000, 96000), 96000, RenderSampleRate)
	if rms := CalcRMS(out[2000 : len(out)-2000]); rms > 1e-3 {
		t.Errorf("alias RMS %.2g, want near zero", rms)
	}
}

func TestLoadWavResamplesToRenderRate(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tone48k.wav")
	if err := SaveWav(path, testTone(440, 48000, 48000), 48000); err != nil {
		t.Fatal(err)
	}
	samples, rate, err := LoadWav(path)
	if err != nil {
		t.Fatal(err)
	}
	if rate != RenderSampleRate {
		t.Errorf("rate %d, want %d", rate, RenderSampleRate)
	}
	if d := len(samples) - RenderSampleRate; d < -1 || d > 1 {
		t.Errorf("1s of 48 kHz audio became %d samples", len(samples))
	}
}

func TestTrimLeadingSilence(t *testing.T) {
	tone := testTone(220, RenderSampleRate, RenderSampleRate/2)
	late := make([]float64, RenderSampleRate/2, RenderSampleRate)
	for i := range late {
		late[i] = 0.002 * math.Sin(float64(i*i)) // faint room noise, 47 dB below the tone
	}
	if got := len(TrimLeadingSilence(append(late, tone...), RenderSampleRate)) - len(tone); got < 0 || got > RenderSampleRate/100 {
		t.Errorf("0.5s of leading noise: %d extra samples kept, want at most 10ms", got)
	}
	if got := len(TrimLeadingSilence(tone, RenderSampleRate)); got != len(tone) {
		t.Errorf("sound starting at once lost %d samples", len(tone)-got)
	}
	short := append(make([]float64, RenderSampleRate*6/100), tone...)
	if got := len(TrimLeadingSilence(short, RenderSampleRate)) - len(tone); got < 0 || got > RenderSampleRate/100 {
		t.Errorf("60ms of leading silence: %d extra samples kept, want at most 10ms", got)
	}
	// A soft attack belongs to the sound: 80 ms from -40 dB up.
	soft := append([]float64(nil), tone...)
	for i := 0; i < RenderSampleRate*8/100; i++ {
		soft[i] *= math.Pow(10, 2*(float64(i)/(RenderSampleRate*0.08)-1))
	}
	if got := len(TrimLeadingSilence(append(make([]float64, RenderSampleRate/10), soft...), RenderSampleRate)) - len(soft); got < 0 || got > RenderSampleRate/100 {
		t.Errorf("soft attack after silence: %d extra samples kept, want 0-10ms", got)
	}
	silence := make([]float64, 4410)
	if got := len(TrimLeadingSilence(silence, RenderSampleRate)); got != len(silence) {
		t.Error("pure silence must be left alone")
	}
}
