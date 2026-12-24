package match

import (
	"context"
	"hash/fnv"
	"math/rand"
	"strconv"
	"sync/atomic"
)

type renderMeterKey struct{}

// renderMeter counts the renders of one Run() and enforces its render budget.
type renderMeter struct {
	used   atomic.Int64
	max    int64 // 0 = unlimited
	cancel context.CancelFunc
}

// withRenderMeter attaches a render counter to ctx. Once maxRenders is reached, the returned
// context is cancelled at the next batch boundary. Unlike a wall-clock deadline, this always
// stops at the same point for the same seed.
func withRenderMeter(ctx context.Context, maxRenders int) (context.Context, *renderMeter) {
	ctx, cancel := context.WithCancel(ctx)
	m := &renderMeter{max: int64(maxRenders), cancel: cancel}
	return context.WithValue(ctx, renderMeterKey{}, m), m
}

// reserveRenders counts n renders, or returns false (and cancels the run) if the budget is spent.
// A batch that starts within budget always completes, so a run may overshoot by one batch.
func reserveRenders(ctx context.Context, n int) bool {
	m, ok := ctx.Value(renderMeterKey{}).(*renderMeter)
	if !ok {
		return true
	}
	if m.max > 0 && m.used.Load() >= m.max {
		m.cancel()
		return false
	}
	m.used.Add(int64(n))
	return true
}

// countRenders records n renders that must happen regardless of the budget.
func countRenders(ctx context.Context, n int) {
	if m, ok := ctx.Value(renderMeterKey{}).(*renderMeter); ok {
		m.used.Add(int64(n))
	}
}

// deriveSeed returns an independent seed for a named random stream, so that adding draws to one
// step does not change the numbers another step sees.
func deriveSeed(seed int64, stream string, idx int) int64 {
	h := fnv.New64a()
	h.Write([]byte(strconv.FormatInt(seed, 10) + "/" + stream + "/" + strconv.Itoa(idx)))
	return int64(h.Sum64())
}

func newStreamRNG(seed int64, stream string) *rand.Rand {
	return rand.New(rand.NewSource(deriveSeed(seed, stream, 0)))
}
