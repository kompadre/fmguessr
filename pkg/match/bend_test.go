package match

import (
	"math"
	"testing"
	"time"
)

// bentVoice is a plain harmonic voice with a pitch envelope.
func bentVoice(env [8]byte) *Candidate {
	held := [8]uint8{99, 40, 30, 60, 99, 80, 0, 0}
	c := pairPatch([6]pairOp{{coarse: 1, level: 75, env: held}, {coarse: 1, level: 99, env: held}}, 0)
	return withPitchEnv(c, env)
}

func TestMeasuresPitchEnvelope(t *testing.T) {
	for _, env := range [][8]byte{
		{75, 99, 99, 99, 50, 50, 50, 82}, // a drum's drop
		{60, 99, 99, 99, 50, 50, 50, 30}, // rising into the note
		{98, 30, 98, 98, 80, 50, 50, 50}, // up, then slowly down
	} {
		const note = 45
		audio := RenderCandidate(bentVoice(env), note, 2*time.Second)
		f := ExtractFeatures(audio, RenderSampleRate)
		MeasureBend(audio, RenderSampleRate, &f)
		if f.Bend == [8]byte{} {
			t.Errorf("%v: no pitch envelope found", env)
			continue
		}
		want, got := pitchEnvCurve(env[:], 1000), pitchEnvCurve(f.Bend[:], 1000)
		off, size := 0.0, 0.0
		for ms := range want {
			off += math.Abs(want[ms]-got[ms]) / 1000
			size += math.Abs(want[ms]) / 1000
		}
		if off > 0.2*size+10 {
			t.Errorf("%v: found %v, %.0f cents off on average (envelope moves %.0f)", env, f.Bend, off, size)
		}
		if n, _ := ResolveNote(f, -1); n != note {
			t.Errorf("%v: settles on note %d, want %d", env, n, note)
		}
	}
}

func TestSteadyAndVibratoSoundsHaveNoBend(t *testing.T) {
	voice := bentVoice(steadyPitch).Encode()
	wobbling := append([]byte(nil), voice...)
	depth, sens := vibratoSettings(40)
	wobbling[voiceLFOSpeed], wobbling[voicePitchMod], wobbling[voiceLFOWave] = lfoSpeed(5.5), depth, lfoSine<<1|sens<<4
	for name, v := range map[string][]byte{"steady": voice, "vibrato": wobbling, "epiano": epiano} {
		audio := RenderCandidate(DecodeVoicePatch(v), 57, 2*time.Second)
		f := ExtractFeatures(audio, RenderSampleRate)
		before := f.F0
		MeasureBend(audio, RenderSampleRate, &f)
		if f.Bend != [8]byte{} || f.F0 != before {
			t.Errorf("%s: found a pitch envelope %v, F0 %.1f (was %.1f)", name, f.Bend, f.F0, before)
		}
	}
}

// The model must follow the engine: undoing a voice's own envelope leaves a steady pitch.
func TestUnbenderSteadiesPitch(t *testing.T) {
	env := [8]byte{85, 60, 70, 99, 60, 40, 50, 86}
	audio := RenderCandidate(bentVoice(env), 57, time.Second)
	u := newUnbender(env, len(audio))
	steady := u.audio(audio)
	for _, ms := range []int{30, 100, 200, 400, 800} {
		at := u.position(ms * RenderSampleRate / 1000)
		f0, _ := DetectPitchFrame(steady[at-1024:at+1024], RenderSampleRate)
		if cents := 1200 * math.Log2(f0/220); math.Abs(cents) > 12 {
			t.Errorf("after %d ms: %.1f Hz, %.0f cents from the key", ms, f0, cents)
		}
	}
}
