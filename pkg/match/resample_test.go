package match

import (
	"bytes"
	"encoding/binary"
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

// DAWs export 24-bit and 32-bit float files, the latter often with an extensible header.
func TestDecodeWavFormats(t *testing.T) {
	want := testTone(440, RenderSampleRate, 4410)
	for name, f := range map[string]struct {
		format, bits uint16
		extensible   bool
	}{"16 bit": {1, 16, false}, "24 bit": {1, 24, false}, "24 bit extensible": {1, 24, true},
		"32 bit": {1, 32, false}, "float": {3, 32, false}, "float extensible": {3, 32, true}} {
		var data, file bytes.Buffer
		for _, v := range want {
			switch {
			case f.format == 3:
				binary.Write(&data, binary.LittleEndian, float32(v))
			case f.bits == 24:
				x := int32(v * 8388607)
				data.Write([]byte{byte(x), byte(x >> 8), byte(x >> 16)})
			case f.bits == 32:
				binary.Write(&data, binary.LittleEndian, int32(v*math.MaxInt32))
			default:
				binary.Write(&data, binary.LittleEndian, int16(v*32767))
			}
		}
		put := func(v any) { binary.Write(&file, binary.LittleEndian, v) }
		format, size := f.format, uint32(16)
		if f.extensible {
			format, size = 0xFFFE, 40
		}
		file.WriteString("RIFF")
		put(uint32(4 + 8 + 4 + 8 + int(size) + 8 + data.Len()))
		file.WriteString("WAVELIST") // a chunk in front of the format
		put([]uint32{4, 0})
		file.WriteString("fmt ")
		put(size)
		put([]uint16{format, 1})
		put([]uint32{RenderSampleRate, RenderSampleRate * uint32(f.bits) / 8})
		put([]uint16{f.bits / 8, f.bits})
		if f.extensible {
			put([]uint16{22, f.bits, 4, 0, f.format})
			file.WriteString("\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71")
		}
		file.WriteString("data")
		put(uint32(data.Len()))
		file.Write(data.Bytes())
		got, _, err := DecodeWavBytes(file.Bytes())
		if err != nil || len(got) != len(want) {
			t.Errorf("%s: %d samples, want %d (%v)", name, len(got), len(want), err)
			continue
		}
		for i := range want {
			if math.Abs(got[i]-want[i]) > 1e-3 {
				t.Errorf("%s: sample %d is %.3f, want %.3f", name, i, got[i], want[i])
				break
			}
		}
	}
	for _, junk := range []string{"", "RIFF", "RIFF\x04\x00\x00\x00WAVE", "RIFF\xff\xff\xff\xffWAVEjunk\xff\xff\xff\xff"} {
		if _, _, err := DecodeWavBytes([]byte(junk)); err == nil {
			t.Errorf("%q was accepted", junk)
		}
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
