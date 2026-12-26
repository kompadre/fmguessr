package match

import (
	"context"
	"fmt"
	"math"
	"sort"
)

// Isles climbs from several different starting points at once, because a climb rarely leaves the
// kind of sound it starts with. Each isle first climbs alone, protected from better ones. Then
// the worst drop out, and the others may take over operator pairs from any isle.
type Isles struct{}

func (s *Isles) Name() string { return "Isles" }

const twoPairsAlgorithm = 28 // DX7 algorithm 29: pairs 6+5 and 4+3, ops 2 and 1 alone

// isleRounds is how long the isles climb and how many of them, stage by stage.
// The last one alone gets the long climb that a finished patch needs.
var isleRounds = []struct{ isles, rounds int }{{8, 4}, {4, 8}, {2, 15}, {1, 40}}

type isle struct {
	kind string // where it started, and whose pairs it took over
	best *Candidate
	size float64 // of the changes, see climbOn
}

func (s *Isles) Run(ctx context.Context, in MatcherInput) MatcherResult {
	result := MatcherResult{}
	if in.Cohort.Best == EmptyCandidate || in.Cohort.Best.Fitness >= math.MaxFloat64 {
		// No step before this one had the time to find anything: start from a plain patch.
		start := DecodeVoicePatch(epiano)
		if start.Fitness = in.Eval.Fitness(ctx, start); start.Fitness >= math.MaxFloat64 {
			return result
		}
		in.Cohort = &ResultsCohort{Best: *start}
		result.Cohort.Best = *start
	}
	rng := newStreamRNG(in.Config.Seed, s.Name())
	settlers := isleStarts(ctx, in)
	var all []isle // the last state of every isle, also of those that dropped out
	for stage, plan := range isleRounds {
		if ctx.Err() != nil || len(settlers) == 0 {
			break
		}
		reportProgress(in.Config, 25+18*stage, "Running: Isles") // the stages take about equally long
		if stage > 0 {
			sortIsles(settlers)
			all = append(settlers, all...)
			settlers = append([]isle(nil), settlers[:min(len(settlers), plan.isles)]...)
			for i := range settlers {
				settlers[i] = tradePairs(ctx, in.Eval, settlers[i], all)
			}
		}
		eval := in.Eval
		if stage == len(isleRounds)-1 {
			// Slow noise finds the way to good patches, but it must not stay.
			in.Eval = in.Eval.forFinish()
			eval = in.Eval.forAttack()
			rescoreIsles(ctx, eval, settlers)
			for i := range settlers {
				settlers[i] = withFastNoise(ctx, eval, settlers[i])
			}
		}
		for i := range settlers {
			settlers[i].best, settlers[i].size = climbOn(ctx, eval, settlers[i].best, plan.rounds, settlers[i].size, rng)
		}
		if eval != in.Eval {
			rescoreIsles(ctx, in.Eval, settlers) // to compare with the others again
		}
		if in.Config.Verbose {
			for _, i := range settlers {
				fmt.Printf("  stage %d isle %-24s %.4f\n", stage+1, i.kind, i.best.Fitness)
			}
		}
	}
	if sortIsles(settlers); len(settlers) > 0 && settlers[0].best.Fitness < in.Cohort.Best.Fitness {
		result.Cohort.Best = *settlers[0].best
		result.Note = settlers[0].kind
	}
	// The best of the others are alternatives to choose from.
	others := append(append([]isle(nil), settlers...), all...)
	sortIsles(others)
	for _, i := range others {
		if in.Eval.fast && !in.Eval.clean && isChopped(i.best.Encode(), in.Eval.Note) {
			continue // it would win over the smooth version made from it
		}
		if n := &result.Cohort.FullN; *n < MaxCohortLen && i.best.Fitness < math.MaxFloat64 {
			result.Cohort.Full[*n] = *i.best
			*n++
		}
	}
	if in.Config.Verbose && len(settlers) > 0 {
		fmt.Printf("[%dms] Isles: %.6f from %s (was %.6f)\n", logMs(), settlers[0].best.Fitness, settlers[0].kind, in.Cohort.Best.Fitness)
	}
	return result
}

// rescoreIsles gives the isles the scores of another evaluator.
func rescoreIsles(ctx context.Context, eval *Evaluator, isles []isle) {
	for i := range isles {
		isles[i].best = isles[i].best.Copy() // the old one may be in use elsewhere
		isles[i].best.Fitness = eval.Fitness(ctx, isles[i].best)
	}
}

func sortIsles(isles []isle) {
	sort.SliceStable(isles, func(i, j int) bool { return isles[i].best.Fitness < isles[j].best.Fitness })
}

// isleStarts returns the best patch so far and the best variant of every other idea.
func isleStarts(ctx context.Context, in MatcherInput) []isle {
	eval, base := in.Eval, in.Cohort.Best.Encode()
	isles := []isle{{"best", in.Cohort.Best.Copy(), 1}}
	settle := func(kind string, voices [][]byte) {
		cands := make([]*Candidate, len(voices))
		for i, v := range voices {
			eval.fitFeedback(v)
			cands[i] = DecodeVoicePatch(v)
		}
		fits, _ := eval.FitnessBatch(ctx, cands)
		best := -1
		for i, f := range fits {
			if f < math.MaxFloat64 && (best < 0 || f < fits[best]) {
				best = i
			}
		}
		if best >= 0 {
			isles = append(isles, isle{kind, cands[best], 1})
		}
	}

	if base[110] == pairAlgorithm {
		settle("detuned copy", detunedCopies(base))
		settle("sawtooth", sawtooths(base))
		settle("burst", bursts(base, eval.Note))
		settle("lone sines", loneSines(base, eval.Note))
	}
	// Other sets of pairs, with the movement that was found for the best one.
	kinds := map[string]bool{pairTunings(base): true}
	for _, c := range in.State.PairSets {
		voice := c.Encode()
		if tunings := pairTunings(voice); !kinds[tunings] && len(isles) < isleRounds[0].isles-1 {
			kinds[tunings] = true
			copyMovement(voice, base)
			settle("other pairs", [][]byte{voice})
		}
	}
	if len(isles) < isleRounds[0].isles {
		var voices [][]byte
		for algo := uint8(0); algo < 32; algo++ {
			if c := in.State.KNNMap[algo]; c != nil {
				voices = append(voices, c.Encode())
			}
		}
		settle("codebook", voices)
	}
	return isles
}

// pairTunings tells pair sets apart by what they play, whatever the order.
func pairTunings(voice []byte) string {
	var pairs []string
	for p := 0; p < 6; p += 2 {
		if voice[(p+1)*17+14] > 0 {
			pairs = append(pairs, fmt.Sprint(voice[p*17+15]>>1, voice[(p+1)*17+15]>>1))
		}
	}
	sort.Strings(pairs)
	return fmt.Sprint(pairs)
}

// copyMovement takes over the pitch envelope and the LFO.
func copyMovement(voice, from []byte) {
	copy(voice[voicePitchRates:voicePitchRates+8], from[voicePitchRates:])
	copy(voice[voiceLFOSpeed:voiceLFOWave+1], from[voiceLFOSpeed:])
	for op := 0; op < 6; op++ {
		voice[op*17+13] = voice[op*17+13]&^3 | from[op*17+13]&3
	}
}

func voicePair(voice []byte, pair int) []byte { return voice[pair*2*17 : (pair*2+2)*17] }

func shiftLevel(level *byte, by int) { *level = byte(min(99, max(0, int(*level)+by))) }

// detunedCopies plays one pair twice, slightly apart, in place of another one: a chorus.
func detunedCopies(base []byte) [][]byte {
	var out [][]byte
	for from := 0; from < 3; from++ {
		for to := 0; to < 3; to++ {
			if from == to || voicePair(base, from)[17+14] == 0 {
				continue
			}
			for _, apart := range []struct{ fine, detune int }{{0, 3}, {0, 7}, {1, -7}, {1, 0}, {2, 0}} {
				for _, quieter := range []int{4, 8, 16} {
					v := append([]byte(nil), base...)
					copy(voicePair(v, to), voicePair(base, from))
					for op := 0; op < 2; op++ {
						o := voicePair(v, to)[op*17:]
						shiftLevel(&o[16], apart.fine)
						o[12] = o[12]&7 | byte(min(14, max(0, 7+apart.detune)))<<3
					}
					shiftLevel(&voicePair(v, from)[17+14], -4)
					shiftLevel(&voicePair(v, to)[17+14], -quieter)
					out = append(out, v)
				}
			}
		}
	}
	return out
}

// sawtooths puts a plain pair with strong feedback in the first place, which plays all overtones.
func sawtooths(base []byte) [][]byte {
	loudest := 0
	for p := 1; p < 3; p++ {
		if voicePair(base, p)[17+14] > voicePair(base, loudest)[17+14] {
			loudest = p
		}
	}
	var out [][]byte
	for _, coarse := range []byte{0, 1, 2} {
		for _, feedback := range []byte{3, 5, 7} {
			for _, level := range []byte{70, 78, 85, 92, 99} {
				for _, others := range []int{0, -12, -99} {
					v := append([]byte(nil), base...)
					copy(voicePair(v, 0), voicePair(base, loudest))
					for p := 0; p < 3; p++ {
						if p > 0 {
							shiftLevel(&voicePair(v, p)[17+14], others)
						}
					}
					mod, car := voicePair(v, 0)[:17], voicePair(v, 0)[17:]
					copy(mod, []byte{99, 50, 50, 60, 99, 95, 90, 0})
					mod[14], mod[15], mod[16] = level, coarse<<1, 0
					car[14], car[15], car[16] = 99, coarse<<1, 0
					v[111] = v[111]&^7 | feedback
					out = append(out, v)
				}
			}
		}
	}
	return out
}

// highestRatio is the highest tuning that does not fold back at half the sample rate.
func highestRatio(note uint8) float64 { return 0.45 * RenderSampleRate / noteHz(note) }

// bursts replaces a pair with a short bright one.
func bursts(base []byte, note uint8) [][]byte {
	var out [][]byte
	for p := 0; p < 3; p++ {
		for _, carrier := range []byte{1, 3, 7, 14} {
			for _, modulator := range []byte{1, 5, 11} {
				if float64(max(carrier, modulator)) > highestRatio(note) {
					continue
				}
				for _, level := range []byte{80, 95} {
					for _, decay := range []byte{75, 60} {
						v := append([]byte(nil), base...)
						burst := pairPatch([6]pairOp{
							{modulator, 90, [8]uint8{99, decay, 60, 60, 99, 0, 0, 0}},
							{carrier, level, [8]uint8{99, decay, 60, 60, 99, 0, 0, 0}},
						}, 0).Encode()
						copy(voicePair(v, p), voicePair(burst, 0))
						out = append(out, v)
					}
				}
			}
		}
	}
	return out
}

// loneSines gives up one pair for two short sines, tuned freely: what a body or a skin adds to a
// pluck or a stroke has nothing to do with the note.
func loneSines(base []byte, note uint8) [][]byte {
	var out [][]byte
	for drop := 0; drop < 3; drop++ {
		v := append([]byte(nil), base...)
		v[110] = twoPairsAlgorithm
		at := 0
		for p := 0; p < 3; p++ {
			if p != drop {
				copy(voicePair(v, at), voicePair(base, p))
				at++
			}
		}
		for _, hz := range []float64{70, 100, 145, 180, 220, 270, 330, 420, 550, 750, 1100, 1700} {
			for _, level := range []byte{82, 94} {
				for _, decay := range []byte{70, 55} {
					w := append([]byte(nil), v...)
					sines := pairPatch([6]pairOp{
						{0, level, [8]uint8{99, decay, 60, 60, 99, 0, 0, 0}},
						{0, level, [8]uint8{99, 65, 60, 60, 99, 0, 0, 0}},
					}, 0).Encode()
					copy(voicePair(w, 2), voicePair(sines, 0))
					tuneFixed(w[4*17:], hz)
					tuneFixed(w[5*17:], 50)
					out = append(out, w)
				}
			}
		}
	}
	return out
}

// tuneFixed sets an operator to a frequency that does not follow the note.
func tuneFixed(op []byte, hz float64) {
	power := math.Floor(math.Log10(hz))
	op[15] = byte(power)<<1 | 1
	op[16] = byte(math.Min(99, math.Round(100*(math.Log10(hz)-power))))
}

// withFastNoise replaces chopped noise by the smooth noise that fits best, even if that scores a
// little worse: the score cannot hear the difference.
func withFastNoise(ctx context.Context, eval *Evaluator, i isle) isle {
	var cands []*Candidate
	for _, v := range fastNoise(i.best.Encode(), eval.Note) {
		cands = append(cands, DecodeVoicePatch(v))
	}
	fits, _ := eval.FitnessBatch(ctx, cands)
	best := math.MaxFloat64
	for k, f := range fits {
		if f < best {
			best = f
			i = isle{i.kind + "+fast noise", cands[k], 1}
		}
	}
	return i
}

// tradePairs replaces one pair of an isle with one of any other isle, if that helps.
func tradePairs(ctx context.Context, eval *Evaluator, home isle, all []isle) isle {
	base := home.best.Encode()
	pairs := map[byte]int{pairAlgorithm: 3, twoPairsAlgorithm: 2}
	var cands []*Candidate
	var from []string
	for _, other := range all {
		theirs := other.best.Encode()
		if string(theirs) == string(base) {
			continue
		}
		for p := 0; p < pairs[theirs[110]]; p++ {
			for q := 0; q < pairs[base[110]]; q++ {
				v := append([]byte(nil), base...)
				copy(voicePair(v, q), voicePair(theirs, p))
				eval.fitFeedback(v)
				cands, from = append(cands, DecodeVoicePatch(v)), append(from, other.kind)
			}
		}
	}
	fits, _ := eval.FitnessBatch(ctx, cands)
	kind := home.kind
	for i, f := range fits {
		if f < home.best.Fitness {
			home.kind, home.best, home.size = kind+"+"+from[i], cands[i], 1
		}
	}
	return home
}
