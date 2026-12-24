package match

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/go-audio/audio"
	"github.com/go-audio/wav"
)

// DecodeWavBytes decodes WAV file bytes and returns mono float64 samples [-1, 1],
// resampled to RenderSampleRate so targets and renders share one time base.
func DecodeWavBytes(data []byte) ([]float64, int, error) {
	samples, sampleRate, err := decodeWav(bytes.NewReader(data))
	if err != nil {
		return nil, 0, fmt.Errorf("decode wav bytes: %w", err)
	}
	return samples, sampleRate, nil
}

// LoadWav reads a WAV file and returns mono float64 samples [-1, 1],
// resampled to RenderSampleRate so targets and renders share one time base.
func LoadWav(path string) ([]float64, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, fmt.Errorf("open wav: %w", err)
	}
	defer f.Close()

	samples, sampleRate, err := decodeWav(f)
	if err != nil {
		return nil, 0, fmt.Errorf("decode wav: %w", err)
	}
	return samples, sampleRate, nil
}

func decodeWav(r io.ReadSeeker) ([]float64, int, error) {
	dec := wav.NewDecoder(r)
	buf, err := dec.FullPCMBuffer()
	if err != nil {
		return nil, 0, err
	}

	sampleRate := buf.Format.SampleRate
	numChans := buf.Format.NumChannels

	mono := make([]float64, len(buf.Data)/numChans)
	bitDepth := dec.BitDepth
	maxVal := float64(int(1)<<(bitDepth-1) - 1)
	if bitDepth == 8 {
		maxVal = 127.0
	}

	for i := 0; i < len(mono); i++ {
		sum := 0.0
		for ch := 0; ch < numChans; ch++ {
			sample := buf.Data[i*numChans+ch]
			if bitDepth == 8 {
				sum += float64(sample-128) / 128.0
			} else {
				sum += float64(sample) / maxVal
			}
		}
		mono[i] = sum / float64(numChans)
	}

	return Resample(mono, sampleRate, RenderSampleRate), RenderSampleRate, nil
}

// SaveWav encodes float64 PCM samples [-1, 1] to a 16-bit mono WAV file.
func SaveWav(path string, samples []float64, sampleRate int) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create wav file: %w", err)
	}
	defer f.Close()

	enc := wav.NewEncoder(f, sampleRate, 16, 1, 1)

	intBuf := make([]int, len(samples))
	for i, s := range samples {
		v := s
		if v > 1.0 {
			v = 1.0
		}
		if v < -1.0 {
			v = -1.0
		}
		intBuf[i] = int(v * 32767.0)
	}

	buf := &audio.IntBuffer{
		Format: &audio.Format{
			NumChannels: 1,
			SampleRate:  sampleRate,
		},
		Data: intBuf,
	}

	if err := enc.Write(buf); err != nil {
		return fmt.Errorf("write wav: %w", err)
	}
	if err := enc.Close(); err != nil {
		return fmt.Errorf("close wav encoder: %w", err)
	}
	return nil
}

// TrimLeadingSilence drops everything before the sound starts. Candidates sound from their first
// sample, so a target that starts late would be compared against misaligned audio.
// A short lead-in stays, and sounds that start within 100 ms are left alone: cutting closer
// gave measurably worse matches.
func TrimLeadingSilence(samples []float64, sampleRate int) []float64 {
	// -34 dB below the loudest frame: above room noise, below a soft attack.
	const threshold = 0.02
	leadIn := sampleRate / 20 // 50 ms
	frame := sampleRate / 200 // 5 ms
	if frame < 1 || len(samples) < 2*frame {
		return samples
	}
	loudest := 0.0
	for i := 0; i+frame <= len(samples); i += frame {
		loudest = math.Max(loudest, CalcRMS(samples[i:i+frame]))
	}
	if loudest < 1e-5 {
		return samples
	}
	for i := 0; i+frame <= len(samples); i += frame {
		if CalcRMS(samples[i:i+frame]) >= threshold*loudest {
			if i <= 2*leadIn {
				return samples
			}
			return samples[i-leadIn:]
		}
	}
	return samples
}

// RemoveRumble returns samples without what lies below hearing (4th-order high-pass at 20 Hz).
// Recordings and patches with very slow operators can carry most of their energy there, which
// would otherwise dominate levels, spectra and pitch detection.
func RemoveRumble(samples []float64, sampleRate int) []float64 {
	out := make([]float64, len(samples))
	copy(out, samples)
	w := 2 * math.Pi * 20 / float64(sampleRate)
	sin, cos := math.Sincos(w)
	for _, q := range []float64{0.54120, 1.30656} { // Butterworth
		alpha := sin / (2 * q)
		a0 := 1 + alpha
		b0, b1 := (1+cos)/2/a0, -(1+cos)/a0
		a1, a2 := -2*cos/a0, (1-alpha)/a0
		var x1, x2, y1, y2 float64
		for i, x := range out {
			y := b0*x + b1*x1 + b0*x2 - a1*y1 - a2*y2
			x1, x2, y1, y2 = x, x1, y, y1
			out[i] = y
		}
	}
	return out
}

// NoteEnd finds where a target that is followed by silence stops sounding, and whether it was cut
// off at full level rather than fading out. It returns len(samples) if it sounds until the end.
func NoteEnd(samples []float64, sampleRate int) (end int, cutOff bool) {
	const (
		audible  = 0.01 // -40 dB below the loudest frame
		cutLevel = 0.1  // still this loud when it stops: cut off
	)
	frame := sampleRate / 100 // 10 ms
	var levels []float64
	loudest := 0.0
	for i := 0; i+frame <= len(samples); i += frame {
		level := CalcRMS(samples[i : i+frame])
		levels = append(levels, level)
		loudest = math.Max(loudest, level)
	}
	last := len(levels) - 1
	for last >= 0 && levels[last] <= audible*loudest {
		last--
	}
	// Under 50 ms of trailing silence is not worth a special case.
	if last < 0 || len(levels)-1-last < 5 {
		return len(samples), false
	}
	end = (last + 1) * frame
	// The last frame may be only partly filled, so look at the few before it too. A cut-off sound
	// shorter than 100 ms has too little left to compare and is treated as a short note.
	for i := max(0, last-2); i <= last; i++ {
		cutOff = cutOff || levels[i] > cutLevel*loudest
	}
	return end, cutOff && end >= sampleRate/10
}

// TrimOrPad trims or zero-pads samples to exactly targetLen.
func TrimOrPad(samples []float64, targetLen int) []float64 {
	out := make([]float64, targetLen)
	n := len(samples)
	if n > targetLen {
		n = targetLen
	}
	copy(out, samples[:n])
	return out
}

// CalcRMS computes the un-normalized root mean square energy of a signal.
func CalcRMS(samples []float64) float64 {
	if len(samples) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range samples {
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(samples)))
}

// NormalizeRMS scales samples so the RMS level is 0.1.
// This preserves relative dynamic range better than peak normalization
// for loud samples with sharp transients.
func NormalizeRMS(samples []float64) []float64 {
	return NormalizeRMSTo(0.1, samples)
}

// NormalizeRMSTo computes RMS and scales samples to the target RMS in a single pass.
// Returns the original slice unchanged if RMS is near zero.
func NormalizeRMSTo(targetRMS float64, samples []float64) []float64 {
	sum := 0.0
	for _, v := range samples {
		sum += v * v
	}
	rms := math.Sqrt(sum / float64(len(samples)))
	if rms < 1e-10 {
		return samples
	}
	out := make([]float64, len(samples))
	scale := targetRMS / rms
	for i, v := range samples {
		out[i] = v * scale
	}
	return out
}

// CalcRMSAndNormalize computes raw RMS and returns normalized samples in a single pass.
// This avoids iterating the samples twice when both raw RMS and normalized audio are needed.
func CalcRMSAndNormalize(targetRMS float64, samples []float64) (float64, []float64) {
	sum := 0.0
	for _, v := range samples {
		sum += v * v
	}
	rawRMS := math.Sqrt(sum / float64(len(samples)))
	if rawRMS < 1e-10 {
		return 0, samples
	}
	out := make([]float64, len(samples))
	scale := targetRMS / rawRMS
	for i, v := range samples {
		out[i] = v * scale
	}
	return rawRMS, out
}