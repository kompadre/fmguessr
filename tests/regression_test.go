//go:build regression

package tests

import (
	"math"
	"testing"
	"time"

	"github.com/kompadre/fmguessr/pkg/match"
)

// TestRegressionEncodeDecodeRoundTrip verifies that Encode→Decode is lossless
// for a set of known parameter combinations. This guards against regressions
// in the 128-byte DX7 SysEx encoding.
func TestRegressionEncodeDecodeRoundTrip(t *testing.T) {
	cases := []struct {
		name  string
		patch func() *match.Candidate
	}{
		{"SineBase", match.SineBase},
		{"SquareBase", match.SquareBase},
		{"SawtoothBase", match.SawtoothBase},
		{"TriangleBase", match.TriangleBase},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			original := tc.patch()
			encoded := original.Encode()
			if len(encoded) != 128 {
				t.Fatalf("Encode produced %d bytes, expected 128", len(encoded))
			}

			decoded := match.DecodeVoicePatch(encoded)
			if decoded == nil {
				t.Fatal("DecodeVoicePatch returned nil")
			}

			// Verify algorithm preserved
			if decoded.Algorithm != original.Algorithm {
				t.Errorf("Algorithm: got %d, want %d", decoded.Algorithm, original.Algorithm)
			}
			// Verify feedback preserved
			if decoded.Feedback != original.Feedback {
				t.Errorf("Feedback: got %d, want %d", decoded.Feedback, original.Feedback)
			}
			// Verify operator parameters preserved
			for op := 0; op < 6; op++ {
				if decoded.Ops[op].OutputLevel != original.Ops[op].OutputLevel {
					t.Errorf("Op%d.OutputLevel: got %d, want %d", op, decoded.Ops[op].OutputLevel, original.Ops[op].OutputLevel)
				}
				if decoded.Ops[op].FreqCoarse != original.Ops[op].FreqCoarse {
					t.Errorf("Op%d.FreqCoarse: got %d, want %d", op, decoded.Ops[op].FreqCoarse, original.Ops[op].FreqCoarse)
				}
				if decoded.Ops[op].FreqFine != original.Ops[op].FreqFine {
					t.Errorf("Op%d.FreqFine: got %d, want %d", op, decoded.Ops[op].FreqFine, original.Ops[op].FreqFine)
				}
			}
		})
	}
}

// TestRegressionSpectralDistanceNonZero verifies that SpectralDistance between
// two different signals is non-zero and in a reasonable range.
// Note: SpectralDistance is intentionally asymmetric (RMS weighting relative to target).
func TestRegressionSpectralDistanceNonZero(t *testing.T) {
	a := match.RenderCandidate(match.SineBase(), 60, 500*time.Millisecond)
	b := match.RenderCandidate(match.SquareBase(), 60, 500*time.Millisecond)
	a = match.NormalizeRMS(match.TrimOrPad(a, 22050))
	b = match.NormalizeRMS(match.TrimOrPad(b, 22050))

	dAB := match.SpectralDistance(a, b)
	dBA := match.SpectralDistance(b, a)

	if dAB <= 0 {
		t.Errorf("SpectralDistance(a, b) should be > 0, got %.10f", dAB)
	}
	if dBA <= 0 {
		t.Errorf("SpectralDistance(b, a) should be > 0, got %.10f", dBA)
	}
	// Verify they are in the same ballpark (not wildly different)
	ratio := dAB / dBA
	if ratio > 2.0 || ratio < 0.5 {
		t.Errorf("SpectralDistance asymmetry too large: d(a,b)=%.6f d(b,a)=%.6f ratio=%.2f", dAB, dBA, ratio)
	}
}

// TestRegressionMelCosineDistanceSelfIsZero verifies that the mel cosine distance
// of a signal to itself is zero. Guards against normalization regressions.
func TestRegressionMelCosineDistanceSelfIsZero(t *testing.T) {
	audio := match.RenderCandidate(match.SineBase(), 60, 1*time.Second)
	normed := match.NormalizeRMS(match.TrimOrPad(audio, 44100))

	targetMel := match.ComputeTargetMel(normed, 44100)
	dist := match.MelCosineDistanceCached(targetMel, normed, 44100)

	if dist > 1e-6 {
		t.Errorf("MelCosineDistance(self) = %.10f, expected ~0", dist)
	}
}

// TestRegressionNormalizeRMSTarget verifies that NormalizeRMS produces
// the expected target RMS level (0.1). Guards against scaling regressions.
func TestRegressionNormalizeRMSTarget(t *testing.T) {
	audio := match.RenderCandidate(match.SineBase(), 60, 500*time.Millisecond)
	normed := match.NormalizeRMS(audio)
	rms := match.CalcRMS(normed)

	if math.Abs(rms-0.1) > 1e-6 {
		t.Errorf("NormalizeRMS target RMS: got %.10f, want 0.1", rms)
	}
}

// TestRegressionCalcRMSAndNormalizeConsistency verifies that CalcRMSAndNormalize
// produces the same result as separate CalcRMS + NormalizeRMS calls.
func TestRegressionCalcRMSAndNormalizeConsistency(t *testing.T) {
	audio := match.RenderCandidate(match.SineBase(), 60, 500*time.Millisecond)

	rawRMS := match.CalcRMS(audio)
	separate := match.NormalizeRMS(audio)

	combinedRMS, combined := match.CalcRMSAndNormalize(0.1, audio)

	if math.Abs(rawRMS-combinedRMS) > 1e-10 {
		t.Errorf("RMS mismatch: separate=%.10f combined=%.10f", rawRMS, combinedRMS)
	}
	for i := range separate {
		if math.Abs(separate[i]-combined[i]) > 1e-10 {
			t.Errorf("Sample %d mismatch: separate=%.10f combined=%.10f", i, separate[i], combined[i])
			break
		}
	}
}

// TestRegressionHannWindowCache verifies that the Hann window cache returns
// the same values as a fresh computation.
func TestRegressionHannWindowCache(t *testing.T) {
	// The getHannWindow function is unexported, so we test it indirectly
	// by computing mel spectrograms with the same parameters.
	audio := match.RenderCandidate(match.SineBase(), 60, 500*time.Millisecond)
	spec1 := match.ComputeMelSpectrogram(audio, 44100)
	spec2 := match.ComputeMelSpectrogram(audio, 44100)

	for i := 0; i < 128; i++ {
		for j := 0; j < 128; j++ {
			if math.Abs(spec1[i][j]-spec2[i][j]) > 1e-10 {
				t.Errorf("Mel spectrogram mismatch at [%d][%d]: %.10f vs %.10f", i, j, spec1[i][j], spec2[i][j])
				return
			}
		}
	}
}

