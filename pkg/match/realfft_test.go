package match

import (
	"math"
	"math/cmplx"
	"math/rand"
	"testing"

	"github.com/madelynnblue/go-dsp/fft"
)

func TestRealFFTMatchesLibrary(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for size := 4; size <= 8192; size *= 2 {
		frame := make([]float64, size)
		for i := range frame {
			frame[i] = rng.NormFloat64()
		}
		want := fft.FFTReal(frame)
		got := make([]float64, size/2+1)
		f := getRealFFT(size)
		f.magnitudes(frame, got)
		f.put()
		for k := range got {
			if math.Abs(got[k]-cmplx.Abs(want[k])) > 1e-9*float64(size) {
				t.Fatalf("size %d bin %d: got %g, want %g", size, k, got[k], cmplx.Abs(want[k]))
			}
		}
	}
}
