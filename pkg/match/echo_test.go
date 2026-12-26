package match

import (
	"math"
	"testing"
	"time"
)

// pluck is a sound that has mostly gone when the first repeat comes.
func pluck() []float64 {
	c := threePairPatch()
	for op := range c.Ops {
		o := &c.Ops[op]
		o.Rate1, o.Rate2, o.Rate3 = 99, 50, 45
		o.Level1, o.Level2, o.Level3 = 99, 70, 0
	}
	return NormalizeRMS(RenderCandidate(c, 57, 2*time.Second)[:2*RenderSampleRate])
}

func leftOver(want, got []float64) float64 {
	diff, all := 0.0, 0.0
	for i := range want {
		diff += (want[i] - got[i]) * (want[i] - got[i])
		all += want[i] * want[i]
	}
	return math.Sqrt(diff / all)
}

func TestEchoIsFoundAndTakenOff(t *testing.T) {
	dry := pluck()
	for _, want := range []Echo{
		{Time: 0.25, Level: 0.43, Feedback: 0.35},            // the defaults of our own delay
		{Time: 0.4, Level: 0.6, Feedback: 0.3, Cutoff: 4000}, // dull repeats
		{Time: 0.12, Level: 0.25, Feedback: 0, Cutoff: 0},    // a single slap
	} {
		wet := want.Add(dry, RenderSampleRate)
		got, ok := FindEcho(wet, RenderSampleRate)
		if !ok {
			t.Errorf("%+v not found", want)
			continue
		}
		left := leftOver(dry, got.Remove(wet, RenderSampleRate))
		t.Logf("%+v found as %+v, left over %.3f of %.3f", want, got, left, leftOver(dry, wet))
		if math.Abs(got.Time-want.Time) > 0.001 || math.Abs(got.Level-want.Level) > 0.05 || left > 0.1 {
			t.Errorf("%+v found as %+v, %.3f of the echo left over", want, got, left)
		}
	}
}

func TestEchoRemoveUndoesAdd(t *testing.T) {
	dry := pluck()
	e := Echo{Time: 0.2, Level: 0.5, Feedback: 0.6, Cutoff: 3000}
	if left := leftOver(dry, e.Remove(e.Add(dry, RenderSampleRate), RenderSampleRate)); left > 1e-9 {
		t.Errorf("%g is left over", left)
	}
}

func TestEchoIsNotHeardInOtherSounds(t *testing.T) {
	dry := pluck()
	loop := make([]float64, len(dry))
	for i := range loop {
		loop[i] = dry[i%(RenderSampleRate/5)] // the same stretch again and again
	}
	for name, sound := range map[string][]float64{"dry": dry, "loop": loop, "silence": make([]float64, len(dry)), "short": dry[:2000]} {
		if e, ok := FindEcho(sound, RenderSampleRate); ok {
			t.Errorf("%s: found %+v", name, e)
		}
		if out, _ := WithoutEcho(sound, RenderSampleRate); len(sound) > 0 && &out[0] != &sound[0] {
			t.Errorf("%s was changed", name)
		}
	}
}
