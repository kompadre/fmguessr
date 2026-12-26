package match

// The DX7 pitch envelope as our engine plays it (external/msfa-engine/src/pitchenv.cc).

// Voice bytes of the pitch envelope.
const (
	voicePitchRates  = 102
	voicePitchLevels = 106 // the last one is where it starts
)

const pitchEnvUnit = 1200.0 / 32 // cents per step of pitchEnvLevels

var pitchEnvRates = [100]uint8{
	1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 16, 16,
	17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 31, 33, 34, 36, 37, 38, 39, 41, 42, 44, 46,
	47, 49, 51, 53, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 79, 82, 85, 88, 91, 94, 98, 102,
	106, 110, 115, 120, 125, 130, 135, 141, 147, 153, 159, 165, 171, 178, 185, 193, 202, 211, 232, 243,
	254, 255,
}

var pitchEnvLevels = [100]int8{
	-128, -116, -104, -95, -85, -76, -68, -61, -56, -52, -49, -46, -43, -41, -39, -37, -35, -33, -32,
	-31, -30, -29, -28, -27, -26, -25, -24, -23, -22, -21, -20, -19, -18, -17, -16, -15, -14, -13, -12,
	-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
	16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 38, 40, 43, 46, 49,
	53, 58, 65, 73, 82, 92, 103, 115, 127,
}

// pitchEnvCurve plays a held note's pitch envelope (bytes 102-109 of a voice): cents, one value per ms.
func pitchEnvCurve(env []byte, n int) []float64 {
	const perMs = 1200.0 / 21.3 / 1000 // cents per rate unit
	goal := func(i int) float64 { return pitchEnvUnit * float64(pitchEnvLevels[min(99, env[4+i])]) }
	out := make([]float64, n)
	level, stage := goal(3), 0
	for t := range out {
		out[t] = level
		for left := 1.0; stage < 3 && left > 0; {
			step := perMs * float64(pitchEnvRates[min(99, env[stage])])
			if off := goal(stage) - level; off > step*left {
				level += step * left
				left = 0
			} else if off < -step*left {
				level -= step * left
				left = 0
			} else {
				level = goal(stage)
				left -= max(off, -off) / step
				stage++
			}
		}
	}
	return out
}
