package match

// Sound tags: classify each patch zero-shot with CLAP (LAION, Xenova/clap-htsat-unfused ONNX), so the
// patch picker can filter by instrument instead of hunting by ear.
//
// Pipeline per patch (cmd/index, -tags): render at three pitches — low, medium, high, defaults
// 36/60/84 = C2/C4/C6 — at 48 kHz (the CLAP feature extractor's rate, so nothing is ever resampled),
// run each render through the audio tower, cosine against the baked prompt embeddings
// (clap_prompts.go, generated from scripts/sound_tags/prompts.json by clap_reference.py), keep the
// prompts that pass floor+margin in each render, and require a tag to win in `votes` of the 3
// renders. The result is a SoundTag mask stored per entry in the DXCB v2 codebook.
//
// Why floor + margin + majority rather than a plain top-k or absolute threshold — measured on real
// material (scripts/sound_tags/clap_reference.py score): a decisive patch separates cleanly
// (coin.wav: synth +0.36 vs next +0.25), while ordinary FM patches cluster flat around +0.19..0.21
// with guitar/piano/bell within a thousandth of each other. So: an absolute floor (0.15) discards
// the choir/bass/strings tail that sits at +0.08..0.14 on everything, a margin (0.02) keeps only
// what is actually distinguishable from that render's best, and the majority vote across pitches
// drops register-dependent flukes (a piano's top notes leaning "bell" once).
//
// Feature extraction is a line-for-line port of transformers' ClapFeatureExtractor for OUR fixed
// path (truncation=rand_trunc, padding=repeatpad, input shorter than 10 s): tile the audio to 10 s
// (np.tile to >= 480000, then zero-pad the remainder), center-reflect STFT (Hann 1024, hop 480,
// power 2, float64), slaney mel bank (64 filters, 50..14000 Hz), 10*log10 with a 1e-10 floor, out as
// frame-major float32 [1001][64] — the model's input_features [1,1,1001,64]. testdata/clap/golden_*
// pins every step: they are produced by transformers' own code (clap_reference.py goldens), and
// TestClapMelGolden/TestClapAudioEmbedGolden fail if the port drifts.
//
// Determinism: the reference draws a *random* crop for input longer than 10 s; we truncate to the
// first 10 s instead — deliberate, because an index run must be reproducible.
//
// Concurrency: one ClapTagger owns one ONNX session and one pair of bound tensors, so a single
// tagger is NOT safe for concurrent use; ClapTaggerPool hands them out and is the unit of
// parallelism (cmd/index runs -tag-workers pools over entries).

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	ort "github.com/yalue/onnxruntime_go"
)

// ---- Tags ---------------------------------------------------------------------------

// SoundTag is a bitmask of instrument tags (the vocabulary prompts.json writes; kept stable: bits
// are persisted in the codebook, so a bit must never change meaning).
type SoundTag uint32

const (
	TagPercussion SoundTag = 1 << iota
	TagStrings
	TagPiano
	TagOrgan
	TagBrass
	TagWoodwind
	TagGuitar
	TagBass
	TagBell
	TagChoir
	TagSynth
	TagPad
)

// soundTagN is the COUNT of tags — deliberately outside the iota block, where the next value would
// be 1<<12 (a bit, not a number). Keeping tags in sync with prompts.json "_tags" is tested.
const soundTagN = 12

// SoundTagNames is the vocabulary in bit order (prompts.json "_tags" mirrors it).
var SoundTagNames = [soundTagN]string{
	"percussion", "strings", "piano", "organ", "brass", "woodwind",
	"guitar", "bass", "bell", "choir", "synth", "pad",
}

// String renders a mask as "bell+piano" in bit order ("none" when empty).
func (t SoundTag) String() string {
	out := ""
	sep := ""
	for i := 0; i < int(soundTagN); i++ {
		if t&(1<<i) != 0 {
			out += sep + SoundTagNames[i]
			sep = "+"
		}
	}
	if out == "" {
		return "none"
	}
	return out
}

// Aggregation defaults, calibrated as the package comment describes. cmd/index exposes them as flags.
const (
	TagFloorDefault  = 0.15 // below this a render says nothing (the flat tail on every patch)
	TagMarginDefault = 0.02 // a prompt counts only within this of its render's best
	TagVotesDefault  = 2    // renders (of 3) a tag must win
)

// keptTagsForRender is one render's vote: the tags of the prompts at or above (best - margin), and
// nothing when the best itself is below floor. scores and clapPromptTags are index-aligned.
func keptTagsForRender(scores []float64, floor, margin float64) SoundTag {
	var top float64 = math.Inf(-1)
	for _, s := range scores {
		if s > top {
			top = s
		}
	}
	if top < floor {
		return 0
	}
	var kept SoundTag
	limit := top - margin
	for i, s := range scores {
		if s >= limit {
			kept |= clapPromptTags[i]
		}
	}
	return kept
}

// tagMajority keeps the tags present in at least votes of the three renders.
func tagMajority(kept [3]SoundTag, votes int) SoundTag {
	if votes < 1 {
		votes = 1
	}
	if votes > len(kept) {
		votes = len(kept)
	}
	var out SoundTag
	for i := 0; i < int(soundTagN); i++ {
		bit := SoundTag(1 << i)
		n := 0
		for k := range kept {
			if kept[k]&bit != 0 {
				n++
			}
		}
		if n >= votes {
			out |= bit
		}
	}
	return out
}

// ---- Feature extraction (port of transformers ClapFeatureExtractor, our fixed path) -----

const (
	clapSR         = 48000         // CLAP's sampling rate; renders use it so nothing is resampled
	clapFFT        = 1024          // n_fft / fft_window_size
	clapHop        = 480           // hop_length
	clapMels       = 64            // feature_size
	clapFMin       = 50.0          // frequency_min
	clapFMax       = 14000.0       // frequency_max
	clapMaxSamples = 10 * clapSR   // max_length_s * sr: the fe tiles to this
	clapFrames     = 1001          // center-reflect frames: 1 + maxSamples/hop
	clapBins       = clapFFT/2 + 1 // onesided rfft bins (513)
)

var clapFE struct {
	sync.Once
	window []float64 // periodic Hann, 1024 (np.hanning(1025)[:-1] == 0.5*(1-cos(2*pi*n/1024)))
	mel    []float64 // [clapBins * clapMels], bin-major: mel[b*clapMels+m], slaney norm
	// Twiddles for the fixed 1024-point FFT: cos/sin of -2*pi*k/1024, k in [0,512).
	twCos []float64
	twSin []float64
}

// hertzToMel / melToHertz: librosa "slaney" scale, as transformers' audio_utils implements it.
func hertzToMel(f float64) float64 {
	const minLogHertz, minLogMel = 1000.0, 15.0
	logstep := 27.0 / math.Log(6.4)
	m := 3.0 * f / 200.0
	if f >= minLogHertz {
		m = minLogMel + math.Log(f/minLogHertz)*logstep
	}
	return m
}

func melToHertz(m float64) float64 {
	const minLogHertz, minLogMel = 1000.0, 15.0
	logstep := math.Log(6.4) / 27.0
	f := 200.0 * m / 3.0
	if m >= minLogMel {
		f = minLogHertz * math.Exp(logstep*(m-minLogMel))
	}
	return f
}

// linspace mirrors np.linspace (the last element is set to stop exactly).
func linspace(start, stop float64, n int) []float64 {
	out := make([]float64, n)
	step := (stop - start) / float64(n-1)
	for i := 0; i < n-1; i++ {
		out[i] = start + step*float64(i)
	}
	out[n-1] = stop
	return out
}

func clapInitFE() {
	clapFE.window = make([]float64, clapFFT)
	for i := range clapFE.window {
		clapFE.window[i] = 0.5 * (1 - math.Cos(2*math.Pi*float64(i)/float64(clapFFT)))
	}
	clapFE.twCos = make([]float64, clapFFT/2)
	clapFE.twSin = make([]float64, clapFFT/2)
	for k := range clapFE.twCos {
		a := -2 * math.Pi * float64(k) / float64(clapFFT)
		clapFE.twCos[k] = math.Cos(a)
		clapFE.twSin[k] = math.Sin(a)
	}

	// The slaney mel bank: filters = linspace over the mel range, triangles in Hz space, area-
	// normalized — ported from transformers audio_utils.mel_filter_bank(norm="slaney", mel_scale="slaney").
	melMin, melMax := hertzToMel(clapFMin), hertzToMel(clapFMax)
	melFreqs := linspace(melMin, melMax, clapMels+2)
	filterFreqs := make([]float64, len(melFreqs))
	for i, m := range melFreqs {
		filterFreqs[i] = melToHertz(m)
	}
	fftFreqs := linspace(0, clapSR/2, clapBins)

	mel := make([]float64, clapBins*clapMels)
	diff := make([]float64, len(filterFreqs)-1)
	for i := range diff {
		diff[i] = filterFreqs[i+1] - filterFreqs[i]
	}
	for b := 0; b < clapBins; b++ {
		for i := 0; i < clapMels; i++ {
			down := (fftFreqs[b] - filterFreqs[i]) / diff[i]
			up := (filterFreqs[i+2] - fftFreqs[b]) / diff[i+1]
			v := math.Max(0, math.Min(down, up))
			// slaney norm: 2 / (filter span in Hz) for constant energy per channel.
			v *= 2.0 / (filterFreqs[i+2] - filterFreqs[i])
			mel[b*clapMels+i] = v
		}
	}
	clapFE.mel = mel
}

// clapRepeatPad tiles the audio to >= clapMaxSamples and zero-pads the remainder (padding="repeatpad").
// Longer than 10 s: truncated, not randomly cropped — the index must be reproducible.
func clapRepeatPad(s []float64) ([]float64, error) {
	if len(s) == 0 {
		return nil, fmt.Errorf("clap: empty audio")
	}
	if len(s) > clapMaxSamples {
		return s[:clapMaxSamples], nil
	}
	out := make([]float64, clapMaxSamples)
	n := clapMaxSamples / len(s)
	for k := 0; k < n; k++ {
		copy(out[k*len(s):], s)
	}
	// The remainder is zero: np.tile(n) can still fall short of the target when len(s) does not
	// divide it, and np.pad(..., constant) then fills the tail with silence.
	return out, nil
}

// rfftMag2: unnormalized 1024-point real FFT (matching np.fft.rfft) into out[0..512] = |X|^2.
// re/im are scratch buffers of length 1024 (zeroed each call, as np's buffer is).
func rfftMag2(re, im []float64, out []float64) {
	n := len(re)
	// bit-reversal permutation
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j &^= bit
		}
		j |= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	// iterative butterflies, twiddles from the table (length n/2)
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		step := n / size
		for start := 0; start < n; start += size {
			for k, j := 0, start; k < half; k, j = k+1, j+1 {
				wr := clapFE.twCos[k*step]
				wi := clapFE.twSin[k*step]
				tr := re[j+half]*wr - im[j+half]*wi
				ti := re[j+half]*wi + im[j+half]*wr
				re[j+half] = re[j] - tr
				im[j+half] = im[j] - ti
				re[j] += tr
				im[j] += ti
			}
		}
	}
	for b := 0; b < len(out); b++ {
		out[b] = re[b]*re[b] + im[b]*im[b]
	}
}

// clapLogMel runs the ported feature extractor: audio -> frame-major float32 [1001][64], exactly
// what the ONNX input_features tensor is filled with. The output length is constant for ANY input
// (<= 10 s), which is what lets the tensor shape be fixed.
func clapLogMel(samples []float64) ([]float32, error) {
	clapFE.Once.Do(clapInitFE)
	tiled, err := clapRepeatPad(samples)
	if err != nil {
		return nil, err
	}
	if len(tiled) < 514 {
		return nil, fmt.Errorf("clap: %d samples too short to reflect-pad", len(tiled))
	}
	// center=True, pad_mode="reflect": left[i] = data[512-i]... i.e. data[L-i]; right[i] = data[len-2-i].
	padded := make([]float64, len(tiled)+2*(clapFFT/2))
	for i := 0; i < clapFFT/2; i++ {
		padded[i] = tiled[clapFFT/2-i]
	}
	copy(padded[clapFFT/2:], tiled)
	last := clapFFT / 2
	for i := 0; i < last; i++ {
		padded[clapFFT/2+len(tiled)+i] = tiled[len(tiled)-2-i]
	}

	frames := 1 + (len(padded)-clapFFT)/clapHop
	if frames != clapFrames {
		return nil, fmt.Errorf("clap: %d frames, want %d (audio longer than the port supports)", frames, clapFrames)
	}
	re := make([]float64, clapFFT)
	im := make([]float64, clapFFT)
	mag2 := make([]float64, clapBins)
	out := make([]float32, clapFrames*clapMels)

	for f := 0; f < frames; f++ {
		seg := padded[f*clapHop : f*clapHop+clapFFT]
		for i := 0; i < clapFFT; i++ {
			re[i] = seg[i] * clapFE.window[i]
			im[i] = 0
		}
		rfftMag2(re, im, mag2)
		for m := 0; m < clapMels; m++ {
			var sum float64
			for b := 0; b < clapBins; b++ {
				sum += clapFE.mel[b*clapMels+m] * mag2[b]
			}
			// np.maximum(mel_floor, ...) then power_to_db: 10*log10, floor 1e-10 = -100 dB.
			if sum < 1e-10 {
				sum = 1e-10
			}
			out[f*clapMels+m] = float32(10 * math.Log10(sum))
		}
	}
	return out, nil
}

// ---- The tagger ----------------------------------------------------------------------

// clapScorer turns one render into the cosine score of every baked prompt. The real implementation
// runs the ONNX audio tower; tests substitute scripted scores to exercise the voting without a model.
type clapScorer interface {
	scores(samples []float64) ([]float64, error)
}

// ClapTagger binds one ONNX audio-tower session and its fixed-shape tensors. Not safe for
// concurrent use — take one from a ClapTaggerPool instead of sharing one.
type ClapTagger struct {
	session     *ort.AdvancedSession
	inputTensor *ort.Tensor[float32] // [1,1,1001,64] input_features
	embedTensor *ort.Tensor[float32] // [1,512]       audio_embeds
}

// NewClapTagger loads the CLAP audio tower (Xenova/clap-htsat-unfused, any of the quantized
// variants — cmd/index defaults to the int8 one). The onnxruntime shared library is taken from the
// model's own directory (cmd/index runs from the repo root where lib/ sits; tests point at
// ../../clap_audio.onnx and reach ../../lib/ the same way).
func NewClapTagger(modelPath string) (*ClapTagger, error) {
	if _, err := os.Stat(modelPath); err != nil {
		return nil, fmt.Errorf("clap model %s: %w", modelPath, err)
	}
	libPath := filepath.Join(filepath.Dir(modelPath), "lib", "libonnxruntime.so")
	if _, err := os.Stat(libPath); err != nil {
		return nil, fmt.Errorf("onnxruntime library %s: %w", libPath, err)
	}
	ort.SetSharedLibraryPath(libPath)
	if !ort.IsInitialized() {
		if err := ort.InitializeEnvironment(); err != nil {
			return nil, fmt.Errorf("failed to init ONNX env: %w", err)
		}
	}
	inputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 1, clapFrames, clapMels))
	if err != nil {
		return nil, fmt.Errorf("failed to create CLAP input tensor: %w", err)
	}
	embedTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 512))
	if err != nil {
		return nil, fmt.Errorf("failed to create CLAP embed tensor: %w", err)
	}
	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"input_features"},
		[]string{"audio_embeds"},
		[]ort.Value{inputTensor}, []ort.Value{embedTensor}, nil,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to load CLAP audio tower: %w", err)
	}
	return &ClapTagger{session: session, inputTensor: inputTensor, embedTensor: embedTensor}, nil
}

// Embed returns the unit-length CLAP embedding of 48 kHz audio.
func (t *ClapTagger) Embed(samples []float64) ([]float32, error) {
	mel, err := clapLogMel(samples)
	if err != nil {
		return nil, err
	}
	data := t.inputTensor.GetData()
	if len(data) != len(mel) {
		return nil, fmt.Errorf("clap input is %d floats, model wants %d — the ONNX input shape is not [1,1,%d,%d]",
			len(mel), len(data), clapFrames, clapMels)
	}
	copy(data, mel)
	if err := t.session.Run(); err != nil {
		return nil, fmt.Errorf("clap inference: %w", err)
	}
	embed := slices.Clone(t.embedTensor.GetData())
	norm := 0.0
	for _, v := range embed {
		norm += float64(v) * float64(v)
	}
	if norm = math.Sqrt(norm); norm > 0 {
		for i := range embed {
			embed[i] = float32(float64(embed[i]) / norm)
		}
	}
	return embed, nil
}

// scores runs one render: feature extraction, one inference, cosine against every baked prompt.
func (t *ClapTagger) scores(samples []float64) ([]float64, error) {
	embed, err := t.Embed(samples)
	if err != nil {
		return nil, err
	}
	return cosineAll(embed), nil
}

// cosineAll: unit-normalize one embedding and dot it with every unit prompt (normalizing the baked
// prompts each call is 27*512 divides — negligible next to inference, and keeps the generated file
// untouched).
func cosineAll(embed []float32) []float64 {
	var en float64
	for _, v := range embed {
		en += float64(v) * float64(v)
	}
	en = math.Sqrt(en)
	if en == 0 {
		en = 1
	}
	out := make([]float64, len(clapPromptEmbeds))
	for j := range clapPromptEmbeds {
		var dot float64
		var pn float64
		for i := range embed {
			v := float64(clapPromptEmbeds[j][i])
			dot += v * float64(embed[i])
			pn += v * v
		}
		out[j] = dot / (en * math.Sqrt(pn))
	}
	return out
}

// ClapTaggerPool hands out taggers so cmd/index can classify entries in parallel (each session
// loads its own copy of the model: size = -tag-workers).
type ClapTaggerPool struct {
	scorers chan clapScorer
}

// NewClapTaggerPool builds size sessions (minimum 1) or fails on the first load error.
func NewClapTaggerPool(modelPath string, size int) (*ClapTaggerPool, error) {
	if size < 1 {
		size = 1
	}
	p := &ClapTaggerPool{scorers: make(chan clapScorer, size)}
	for i := 0; i < size; i++ {
		t, err := NewClapTagger(modelPath)
		if err != nil {
			return nil, err
		}
		p.scorers <- t
	}
	return p, nil
}

func newClapTaggerPoolFrom(scorers []clapScorer) *ClapTaggerPool {
	p := &ClapTaggerPool{scorers: make(chan clapScorer, len(scorers))}
	for _, s := range scorers {
		p.scorers <- s
	}
	return p
}

// PitchTagResult is one render's outcome, for -tags-verbose lines and debugging.
type PitchTagResult struct {
	Note      uint8
	TopPrompt string
	TopScore  float64
	Kept      SoundTag // what survived floor+margin at this pitch
}

// PatchTagResult is a whole patch: each pitch's view and the majority-voted mask.
type PatchTagResult struct {
	Mask    SoundTag
	Pitches [3]PitchTagResult
}

// TagCandidate renders the patch at the three pitches and votes. notes must be 3 pitches
// (low, medium, high), dur the render length (<= 10 s; cmd/index defaults to 3 s).
func (p *ClapTaggerPool) TagCandidate(c *Candidate, notes []uint8, dur time.Duration,
	floor, margin float64, votes int) (PatchTagResult, error) {
	var res PatchTagResult
	var kept [3]SoundTag
	if len(notes) != 3 {
		return res, fmt.Errorf("clap: want 3 tag pitches, got %d", len(notes))
	}
	for i, note := range notes {
		samples := RenderCandidateAt(c, note, dur, clapSR)
		s := <-p.scorers
		scores, err := s.scores(samples)
		p.scorers <- s
		if err != nil {
			return res, fmt.Errorf("tag %s pitch %d: %w", noteNameForLog(note), note, err)
		}
		if len(scores) != len(clapPromptTags) {
			return res, fmt.Errorf("clap: %d scores for %d prompts", len(scores), len(clapPromptTags))
		}
		kept[i] = keptTagsForRender(scores, floor, margin)
		best := 0
		for j := 1; j < len(scores); j++ {
			if scores[j] > scores[best] {
				best = j
			}
		}
		res.Pitches[i] = PitchTagResult{
			Note:      note,
			TopPrompt: clapPromptTexts[best],
			TopScore:  scores[best],
			Kept:      kept[i],
		}
	}
	res.Mask = tagMajority(kept, votes)
	return res, nil
}

// noteNameForLog is a tiny C-note label for log lines ("C2", "C#4").
func noteNameForLog(note uint8) string {
	names := [12]string{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}
	return fmt.Sprintf("%s%d", names[note%12], int(note)/12-1)
}
