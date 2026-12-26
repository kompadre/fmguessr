package match

import "math"

// The DX7 LFO as our engine plays it (external/msfa-engine/src/lfo.cc, dx7note.cc).

const (
	lfoBlock = 64    // samples per LFO step
	lfoUnit  = 36557 // Lfo::init at 44.1 kHz
)

// Voice bytes of the LFO.
const (
	voiceLFOSpeed = 112
	voiceLFODelay = 113
	voicePitchMod = 114 // depth
	voiceAmpMod   = 115 // depth
	voiceLFOWave  = 116 // sync | wave<<1 | pitch sensitivity<<4
)

const (
	lfoTriangle = iota
	lfoSawDown
	lfoSawUp
	lfoSquare
	lfoSine
)

var pitchModSens = [8]float64{0, 10, 20, 33, 55, 92, 153, 255}

func lfoStep(speed uint8) uint32 {
	step := uint32(1)
	if speed > 0 {
		step = 165 * uint32(speed) >> 6
	}
	if step < 160 {
		return lfoUnit * step * 11
	}
	return lfoUnit * step * (11 + (step-160)>>4)
}

func lfoRate(speed uint8) float64 {
	return float64(lfoStep(speed)) / (1 << 32) * RenderSampleRate / lfoBlock
}

func lfoSpeed(rate float64) uint8 {
	best := uint8(0)
	for s := uint8(1); s < 100; s++ {
		if math.Abs(lfoRate(s)-rate) < math.Abs(lfoRate(best)-rate) {
			best = s
		}
	}
	return best
}

// vibratoCents is the peak pitch deviation of a depth and sensitivity setting.
func vibratoCents(depth, sens uint8) float64 {
	return 1200 * float64(165*int(depth)>>6) * pitchModSens[sens] / 65536
}

func vibratoSettings(cents float64) (depth, sens uint8) {
	off := math.Inf(1)
	for s := uint8(1); s < 8; s++ {
		for d := uint8(1); d < 100; d++ {
			if o := math.Abs(vibratoCents(d, s) - cents); o < off-1e-9 {
				depth, sens, off = d, s, o
			}
		}
	}
	return depth, sens
}

// lfoCurve plays the LFO, -1 to 1 and faded in by its delay, for n values of 10 ms.
func lfoCurve(speed, delay, wave uint8, sync bool, n int) []float64 {
	phase, step := uint32(0), lfoStep(speed)
	if sync {
		phase = 1<<31 - 1
	}
	fade, slow, fast := uint32(0), ^uint32(0), ^uint32(0) // before and during the fade-in
	if a := 99 - uint32(delay); a != 99 {
		a = (16 + a&15) << (1 + a>>4)
		slow, fast = lfoUnit*a, lfoUnit*max(0x80, a&0xff80)
	}
	sum, count := make([]float64, n), make([]float64, n)
	for block := 0; ; block++ {
		t := block * lfoBlock / moveHop
		if t >= n {
			break
		}
		phase += step
		p, x := float64(phase)/(1<<32), 0.0
		switch wave {
		case lfoTriangle:
			x = 1 - math.Abs(2*p-1)
		case lfoSawDown:
			x = 1 - math.Mod(p+0.5, 1)
		case lfoSawUp:
			x = math.Mod(p+0.5, 1)
		case lfoSquare:
			if p < 0.5 {
				x = 1
			}
		case lfoSine:
			x = 0.5 + 0.5*math.Sin(2*math.Pi*p)
		}
		inc := fast
		if fade < 1<<31 {
			inc = slow
		}
		gain := 1.0
		if next := fade + inc; next >= slow { // otherwise it has run over: fully faded in
			fade = next
			gain = math.Max(0, 2*float64(fade)/(1<<32)-1)
		}
		sum[t] += (2*x - 1) * gain
		count[t]++
	}
	for t := range sum {
		sum[t] /= math.Max(1, count[t])
	}
	return sum
}
