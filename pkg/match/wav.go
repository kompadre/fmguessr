package match

import (
	"bytes"
	"encoding/binary"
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

// holdsFloats tells whether a WAV file's samples are floating point, which the decoder does not
// say for files with an extensible header. It leaves r at the start.
func holdsFloats(r io.ReadSeeker) (bool, error) {
	defer r.Seek(0, io.SeekStart)
	at := int64(12) // after RIFF, size, WAVE
	for {
		var chunk [8 + 26]byte
		if _, err := r.Seek(at, io.SeekStart); err != nil {
			return false, err
		}
		n, err := io.ReadFull(r, chunk[:])
		if n < 10 {
			return false, fmt.Errorf("no format chunk: %w", err)
		}
		size := int64(binary.LittleEndian.Uint32(chunk[4:]))
		if string(chunk[:4]) == "fmt " {
			format := binary.LittleEndian.Uint16(chunk[8:])
			if format == 0xFFFE && size >= 26 && n == len(chunk) { // extensible: the format is further in
				format = binary.LittleEndian.Uint16(chunk[8+24:])
			}
			return format == 3, nil
		}
		at += 8 + size + size%2
	}
}

// Resampling a file that claims to be far from these would take gigabytes.
const (
	minSampleRate = 4000
	maxSampleRate = 384000
)

func decodeWav(r io.ReadSeeker) ([]float64, int, error) {
	floats, err := holdsFloats(r)
	if err != nil {
		return nil, 0, err
	}
	dec := wav.NewDecoder(r)
	buf, err := dec.FullPCMBuffer()
	if err != nil {
		return nil, 0, err
	}

	sampleRate := buf.Format.SampleRate
	numChans := buf.Format.NumChannels
	if sampleRate < minSampleRate || sampleRate > maxSampleRate || numChans < 1 {
		return nil, 0, fmt.Errorf("%d channels at %d Hz", numChans, sampleRate)
	}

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
			if floats && bitDepth == 32 { // the decoder hands the bits over as an integer
				sum += float64(math.Float32frombits(uint32(sample)))
			} else if bitDepth == 8 {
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
// sample, so any silence left in front makes a sharp attack come too early, and a slow one that
// creeps up during the silence wins.
func TrimLeadingSilence(samples []float64, sampleRate int) []float64 {
	const (
		loud  = 0.02   // -34 dB below the loudest frame: surely the sound
		faint = 0.0056 // -45 dB: a soft attack, but not room noise
	)
	longest := sampleRate / 20 // of a soft attack, 50 ms
	frame := sampleRate / 200  // 5 ms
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
	start := 0
	for start+frame <= len(samples) && CalcRMS(samples[start:start+frame]) < loud*loudest {
		start += frame
	}
	for back := 0; back < longest && start > 0 && CalcRMS(samples[start-frame:start]) >= faint*loudest; back += frame {
		start -= frame
	}
	if start <= 2*frame {
		return samples
	}
	return samples[start:]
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