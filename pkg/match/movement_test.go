package match

import (
	"context"
	"math"
	"testing"
	"time"
)

// heldVoice is a steady two-pair sound without any movement.
func heldVoice() []byte {
	held := [8]uint8{99, 99, 99, 60, 99, 99, 99, 0}
	return pairPatch([6]pairOp{
		{coarse: 1, level: 70, env: held}, {coarse: 1, level: 99, env: held},
		{coarse: 3, level: 60, env: held}, {coarse: 2, level: 90, env: held},
	}, 0).Encode()
}

func renderVoice(voice []byte) []float64 {
	return RenderCandidate(DecodeVoicePatch(voice), 60, 2*time.Second)
}

func withLFO(voice []byte, speed, delay, pitch, amp, wave, sens uint8) []byte {
	v := append([]byte(nil), voice...)
	v[voiceLFOSpeed], v[voiceLFODelay], v[voicePitchMod], v[voiceAmpMod] = speed, delay, pitch, amp
	v[voiceLFOWave] = wave<<1 | sens<<4
	return v
}

func TestMeasuresVibrato(t *testing.T) {
	for _, c := range []struct{ speed, delay, depth, wave, sens uint8 }{
		{35, 0, 30, lfoSine, 1}, // about 14 cents
		{35, 0, 40, lfoTriangle, 3},
		{26, 30, 60, lfoSine, 3},
		{39, 48, 50, lfoTriangle, 4},
		{30, 0, 20, lfoSawUp, 4},
		{25, 40, 30, lfoSquare, 4},
	} {
		m := measureMovement(renderVoice(withLFO(heldVoice(), c.speed, c.delay, c.depth, 0, c.wave, c.sens)), 261.6)
		v, ok := findVibrato(m)
		want := vibratoCents(c.depth, c.sens)
		t.Logf("%+v = %.2f Hz %.1f cents: measured %+v, got %+v", c, lfoRate(c.speed), want, m.pitch, v)
		if !ok {
			t.Errorf("%+v: vibrato not found", c)
			continue
		}
		if math.Abs(lfoRate(v.speed)-lfoRate(c.speed)) > 0.2 || math.Abs(v.cents/want-1) > 0.15 || v.wave != c.wave {
			t.Errorf("%+v (%.1f cents): got %+v", c, want, v)
		}
	}
}

func TestSteadySoundsHaveNoVibrato(t *testing.T) {
	beating := heldVoice()
	beating[2*17+12], beating[3*17+12] = 14<<3, 14<<3 // detune one pair against the other
	beating[3*17+15] = 1 << 1
	glide := heldVoice()
	copy(glide[102:110], []byte{60, 99, 99, 99, 50, 50, 50, 70})
	for name, voice := range map[string][]byte{"steady": heldVoice(), "beating": beating, "glide": glide} {
		m := measureMovement(renderVoice(voice), 261.6)
		if v, ok := findVibrato(m); ok {
			t.Errorf("%s: found vibrato %+v", name, v)
		}
	}
}

// The step must give a patch without LFO the movement of the same patch with one.
func TestMovementRestoresLFO(t *testing.T) {
	tremolo := withLFO(heldVoice(), 30, 0, 0, 65, lfoSine, 0)
	for _, op := range []int{1, 3} {
		tremolo[op*17+13] |= 3
	}
	for name, voice := range map[string][]byte{
		"vibrato": withLFO(heldVoice(), 35, 20, 50, 0, lfoSine, 3),
		"tremolo": tremolo,
	} {
		eval := NewEvaluator(NormalizeRMS(renderVoice(voice)), 0, 60, 2*time.Second)
		still := DecodeVoicePatch(heldVoice())
		eval.FitnessBatch(context.Background(), []*Candidate{still})
		in := MatcherInput{Eval: eval, Cohort: &ResultsCohort{Best: *still}, Features: TargetFeatures{F0: 261.6}}
		got := (&Movement{}).Run(context.Background(), in).Cohort.Best
		t.Logf("%s: %.4f without, %.4f with movement", name, still.Fitness, got.Fitness)
		if got == EmptyCandidate || got.Fitness > still.Fitness/3 {
			t.Errorf("%s: %.4f without, %.4f with movement", name, still.Fitness, got.Fitness)
		}
	}
}
