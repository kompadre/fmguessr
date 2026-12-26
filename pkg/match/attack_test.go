package match

import (
	"context"
	"testing"
	"time"
)

// A short bright click on top of the note must count, whether it is missing or a little late.
func TestAttackHearsClick(t *testing.T) {
	const note = 53
	clicking := threePairPatch()
	clicking.Ops[0].OutputLevel, clicking.Ops[0].FreqCoarse = 99, 11
	clicking.Ops[1].OutputLevel, clicking.Ops[1].FreqCoarse = 95, 14
	for op := 0; op < 2; op++ {
		o := &clicking.Ops[op]
		o.Rate1, o.Rate2, o.Level1, o.Level2, o.Level3 = 99, 70, 99, 0, 0
	}
	plain := clicking.Copy()
	plain.Ops[1].OutputLevel = 0

	eval := evaluatorFor(clicking, note, 2*time.Second)
	same, _ := eval.render(clicking)
	if d := eval.sound.attack.difference(same, 1); d > 1e-6 {
		t.Errorf("the same attack differs by %g", d)
	}
	late := append(make([]float64, attackHop), same...)
	missing, _ := eval.render(plain)
	lateBy, missingBy := eval.sound.attack.difference(late, 1), eval.sound.attack.difference(missing, 1)
	t.Logf("5 ms late %.3f, click missing %.3f; score %.3f", lateBy, missingBy, eval.Fitness(context.Background(), plain))
	if lateBy > 0.02 || missingBy < 0.2 {
		t.Errorf("5 ms late %.3f (want about 0), click missing %.3f (want at least 0.2)", lateBy, missingBy)
	}
}

// The last climb weighs the attack more, without changing how anything else is scored.
func TestForAttackWeighsAttackMore(t *testing.T) {
	const note = 53
	truth := threePairPatch()
	slow := truth.Copy()
	for op := range slow.Ops {
		slow.Ops[op].Rate1 = 45
	}
	eval := evaluatorFor(truth, note, 2*time.Second)
	ctx := context.Background()
	before := eval.Fitness(ctx, slow)
	sharp := eval.forAttack()
	norm, _ := eval.render(slow)
	want := (lastAttackWeight - attackWeight) * eval.sound.attack.difference(norm, 1)
	if got := sharp.Fitness(ctx, slow) - before; got < want*0.8 || got > want*1.2 {
		t.Errorf("the attack adds %.3f, want about %.3f", got, want)
	}
	if after := eval.Fitness(ctx, slow); after != before {
		t.Errorf("the score of the other evaluator changed from %.4f to %.4f", before, after)
	}
	if f := sharp.Fitness(ctx, truth); f > 1e-6 {
		t.Errorf("the target itself scores %g", f)
	}
}
