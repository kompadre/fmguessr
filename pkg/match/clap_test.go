package match

// Tests for the zero-shot sound-tag step (clap.go) and the DXCB v2 codebook format it writes.
//
// Internal package (not match_test) because the seams are unexported: the feature-extraction port
// is checked against goldens produced by transformers' own code (scripts/sound_tags/clap_reference.py
// goldens), the voting is checked with a fake scorer (no model needed), and the ONNX path only runs
// when clap_audio.onnx is present — the way their other optional-fixture tests skip.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// syntheticClapSignal must mirror scripts/sound_tags/clap_reference.py:synthetic_48k exactly:
// three sines at 48 kHz for 3 s. math.Sin and numpy's sin differ in the last ULP at worst, which
// the golden tolerance absorbs.
func syntheticClapSignal() []float64 {
	const sr = 48000.0
	n := int(sr * 3)
	out := make([]float64, n)
	for i := range out {
		t := float64(i) / sr
		out[i] = 0.30*math.Sin(2*math.Pi*220.0*t) +
			0.20*math.Sin(2*math.Pi*523.25*t) +
			0.10*math.Sin(2*math.Pi*1174.66*t)
	}
	return out
}

func goldenPath(t *testing.T, name string) string {
	t.Helper()
	p := filepath.Join("..", "..", "testdata", "clap", name)
	if _, err := os.Stat(p); err != nil {
		t.Skipf("golden %s missing (regenerate: scripts/sound_tags/clap_reference.py goldens)", p)
	}
	return p
}

func TestClapPromptsMatchPromptsJSON(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "scripts", "sound_tags", "prompts.json"))
	if err != nil {
		t.Skipf("prompts.json missing: %v", err)
	}
	var doc struct {
		Tags    []string `json:"_tags"`
		Prompts []struct {
			Text string `json:"text"`
			Tag  string `json:"tag"`
		} `json:"prompts"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("prompts.json: %v", err)
	}
	if len(doc.Tags) != len(SoundTagNames) {
		t.Errorf("prompts.json _tags has %d tags, clap.go has %d", len(doc.Tags), len(SoundTagNames))
	}
	if len(clapPromptTexts) != len(doc.Prompts) || len(clapPromptTags) != len(doc.Prompts) ||
		len(clapPromptEmbeds) != len(doc.Prompts) {
		t.Fatalf("generated file has %d texts/%d tags/%d embeds, prompts.json has %d prompts",
			len(clapPromptTexts), len(clapPromptTags), len(clapPromptEmbeds), len(doc.Prompts))
	}
	// Tag name -> bit, through the name table: a renamed constant breaks here, which is the point.
	nameToBit := map[string]SoundTag{}
	for i, n := range SoundTagNames {
		nameToBit[n] = SoundTag(1 << i)
	}
	for i, p := range doc.Prompts {
		if clapPromptTexts[i] != p.Text {
			t.Errorf("prompt %d: generated %q, prompts.json %q (regenerate clap_prompts.go)", i, clapPromptTexts[i], p.Text)
		}
		want, ok := nameToBit[p.Tag]
		if !ok {
			t.Errorf("prompt %d: tag %q is not in SoundTagNames", i, p.Tag)
		} else if clapPromptTags[i] != want {
			t.Errorf("prompt %d (%q): generated tag %v, want %v", i, p.Text, clapPromptTags[i], want)
		}
	}
	// Every embedding must carry actual numbers.
	for i, e := range clapPromptEmbeds {
		var sum float64
		for _, v := range e {
			sum += float64(v) * float64(v)
		}
		if sum == 0 {
			t.Errorf("prompt %d has a zero embedding", i)
		}
	}
}

// scores27 makes a length-27 score vector (clapPromptTags' length) from overrides.
func scores27(overrides map[int]float64) []float64 {
	s := make([]float64, len(clapPromptTags))
	for i, v := range overrides {
		s[i] = v
	}
	return s
}

func TestKeptTagsForRender(t *testing.T) {
	const floor, margin = TagFloorDefault, TagMarginDefault

	// Nothing credible: the best score is under the floor (the flat tail every patch has).
	if got := keptTagsForRender(scores27(map[int]float64{0: 0.12}), floor, margin); got != 0 {
		t.Errorf("all-below-floor kept %v, want 0", got)
	}

	// Everything within margin of the best is kept; beyond it is not.
	got := keptTagsForRender(scores27(map[int]float64{
		0:  0.40, // "drum kit" -> percussion
		9:  0.39, // "organ" -> within 0.02 -> kept
		13: 0.37, // "flute" -> outside 0.02 -> dropped
	}), floor, margin)
	want := TagPercussion | TagOrgan
	if got != want {
		t.Errorf("margin filter kept %v, want %v", got, want)
	}

	// The boundary counts (scores >= best-margin).
	got = keptTagsForRender(scores27(map[int]float64{0: 0.40, 9: 0.38}), floor, margin)
	if got != want {
		t.Errorf("boundary kept %v, want %v (the limit is inclusive)", got, want)
	}
}

func TestTagMajority(t *testing.T) {
	a, b, c := TagPercussion|TagBell, TagPercussion, TagBell
	if got := tagMajority([3]SoundTag{a, b, c}, 2); got != TagPercussion|TagBell {
		t.Errorf("2-of-3: %v, want percussion+bell", got)
	}
	if got := tagMajority([3]SoundTag{a, b, c}, 3); got != 0 {
		t.Errorf("3-of-3 on split votes: %v, want 0", got)
	}
	if got := tagMajority([3]SoundTag{a, b, c}, 1); got != TagPercussion|TagBell {
		t.Errorf("1-of-3: %v, want percussion+bell", got)
	}
	if got := tagMajority([3]SoundTag{}, 2); got != 0 {
		t.Errorf("empty votes: %v, want 0", got)
	}
	if got := tagMajority([3]SoundTag{a, a, a}, 99); got != a {
		t.Errorf("votes beyond the render count clamp: %v, want %v (99 clamps to 3, all agree)", got, a)
	}
	if got := tagMajority([3]SoundTag{a}, 99); got != 0 {
		t.Errorf("one vote against a clamped 3 must stay empty: %v", got)
	}
}

func TestClapRepeatPad(t *testing.T) {
	in := make([]float64, 144000) // 3 s
	for i := range in {
		in[i] = float64(i%97) + 1
	}
	out, err := clapRepeatPad(in)
	if err != nil {
		t.Fatalf("repeatpad: %v", err)
	}
	if len(out) != clapMaxSamples {
		t.Fatalf("len %d, want %d", len(out), clapMaxSamples)
	}
	// tiled n = 480000/144000 = 3 times (432000), then zero-pad the last 48000.
	for i := range in {
		if out[i] != in[i] || out[i+len(in)] != in[i] {
			t.Fatalf("tile %d wrong", i)
		}
	}
	if out[432000] != 0 || out[clapMaxSamples-1] != 0 {
		t.Error("the remainder after tiling is not zero-padded")
	}

	long := make([]float64, clapMaxSamples+1000)
	got, err := clapRepeatPad(long)
	if err != nil || len(got) != clapMaxSamples {
		t.Errorf("over-long input: len %d err %v, want %d (truncate, deterministically)", len(got), err, clapMaxSamples)
	}
	if _, err := clapRepeatPad(nil); err == nil {
		t.Error("empty input must error")
	}
}

func TestClapLogMelGolden(t *testing.T) {
	meta := loadGoldenMeta(t)
	if got := meta.MelShape; len(got) != 4 || got[0] != 1 || got[1] != 1 || got[2] != 1001 || got[3] != 64 {
		t.Fatalf("golden mel shape %v, want [1 1 1001 64]", got)
	}
	raw, err := os.ReadFile(goldenPath(t, "golden_mel.f32"))
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, len(raw)/4)
	for i := range want {
		want[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}

	got, err := clapLogMel(syntheticClapSignal())
	if err != nil {
		t.Fatalf("clapLogMel: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("mel length %d, golden %d", len(got), len(want))
	}
	// Any input maps to the same shape — the ONNX tensor is fixed because of it.
	short, err := clapLogMel(syntheticClapSignal()[:24000]) // 0.5 s
	if err != nil || len(short) != len(want) {
		t.Errorf("0.5 s input: len %d err %v, want %d (repeatpad makes the shape constant)", len(short), err, len(want))
	}

	const tol = 1e-3 // dB: numpy and Go differ only in float64 rounding (both correctly-rounded sin)
	worst, worstAt := float64(0), 0
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > worst {
			worst, worstAt = d, i
		}
	}
	if worst > tol {
		t.Errorf("mel differs from the transformers golden: worst %g at [%d,%d] (frame %d, mel %d), tol %g",
			worst, worstAt/64, worstAt%64, worstAt/64, worstAt%64, tol)
	}
	for i, v := range got {
		if v < -100.0001 {
			t.Fatalf("value %g below the -100 dB floor at %d", v, i)
		}
	}
}

func TestClapAudioEmbedGolden(t *testing.T) {
	meta := loadGoldenMeta(t)
	modelPath := filepath.Join("..", "..", "clap_audio.onnx")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("clap_audio.onnx missing: %v", err)
	}
	if got, want := fileSHA256(modelPath), meta.AudioModelSHA256; got != want {
		t.Skipf("model sha %s != golden's %s (regenerate the goldens)", got[:12], want[:12])
	}
	raw, err := os.ReadFile(goldenPath(t, "golden_audio_embed.f32"))
	if err != nil {
		t.Fatal(err)
	}
	golden := make([]float32, len(raw)/4)
	for i := range golden {
		golden[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}

	tag, err := NewClapTagger(modelPath)
	if err != nil {
		t.Fatalf("NewClapTagger: %v", err)
	}
	gotScores, err := tag.scores(syntheticClapSignal())
	if err != nil {
		t.Fatalf("scores: %v", err)
	}
	wantScores := cosineAll(golden) // same prompts, the golden embedding
	if len(gotScores) != len(wantScores) {
		t.Fatalf("%d scores, want %d", len(gotScores), len(wantScores))
	}
	worst := 0.0
	for i := range wantScores {
		if d := math.Abs(gotScores[i] - wantScores[i]); d > worst {
			worst = d
		}
	}
	// Tolerance, not identity: the golden came from the int8 model through onnxruntime 1.28 and the
	// Go side runs it through the linked 1.21 — quantization buckets and kernels differ in the last
	// places, which shows up as centi-level cosine wobble. The feature extraction itself is pinned
	// tightly by TestClapLogMelGolden (1e-3 dB); this test catches wiring mistakes — wrong shape,
	// frame order, prompt misalignment — which move scores by tenths, not hundredths.
	if worst > 2e-2 {
		t.Errorf("live scores differ from the golden embedding's by up to %g (tol 0.02)", worst)
	}
}

// --- the voting through TagCandidate, with a scripted scorer (no model) -----------------

type fakeScorer struct {
	seq [][]float64
	n   int
}

func (f *fakeScorer) scores([]float64) ([]float64, error) {
	if f.n >= len(f.seq) {
		return nil, fmt.Errorf("fakeScorer: call %d beyond scripted %d", f.n, len(f.seq))
	}
	s := f.seq[f.n]
	f.n++
	return s, nil
}

func TestTagCandidateMajorityVote(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	cand := RandomCandidate(rng)

	// pitch 1: synth clearly; pitch 2: synth + bell within margin; pitch 3: bell + piano.
	script := [][]float64{
		scores27(map[int]float64{23: 0.40}),           // synth prompt
		scores27(map[int]float64{23: 0.35, 20: 0.34}), // synth + bell (bell within 0.02)
		scores27(map[int]float64{20: 0.35, 8: 0.34}),  // bell + piano
	}
	pool := newClapTaggerPoolFrom([]clapScorer{&fakeScorer{seq: script}})
	res, err := pool.TagCandidate(cand, []uint8{36, 60, 84}, 50*time.Millisecond,
		TagFloorDefault, TagMarginDefault, TagVotesDefault)
	if err != nil {
		t.Fatalf("TagCandidate: %v", err)
	}
	// synth: pitch1 ✓ pitch2 ✓ pitch3 ✗ -> 2 votes; bell: pitch2 ✓ pitch3 ✓ -> 2; piano: only pitch3 -> 1.
	want := TagSynth | TagBell
	if res.Mask != want {
		t.Errorf("mask %v, want %v (floor, margin, then 2-of-3)", res.Mask, want)
	}
	if res.Pitches[0].Note != 36 || res.Pitches[1].Note != 60 || res.Pitches[2].Note != 84 {
		t.Errorf("pitches recorded as %d/%d/%d, want 36/60/84",
			res.Pitches[0].Note, res.Pitches[1].Note, res.Pitches[2].Note)
	}
	if res.Pitches[0].TopPrompt != "a bright synthesizer" || res.Pitches[0].Kept != TagSynth {
		t.Errorf("pitch 36: top %q kept %v", res.Pitches[0].TopPrompt, res.Pitches[0].Kept)
	}
	if math.Abs(res.Pitches[0].TopScore-0.40) > 1e-9 {
		t.Errorf("pitch 36 top score %v, want 0.40", res.Pitches[0].TopScore)
	}
	if res.Pitches[2].Kept != TagBell|TagPiano {
		t.Errorf("pitch 84 kept %v, want bell+piano", res.Pitches[2].Kept)
	}
	if _, err := pool.TagCandidate(cand, []uint8{36, 60}, time.Millisecond, 0.15, 0.02, 2); err == nil {
		t.Error("two pitches must be rejected")
	}
}

// --- DXCB v2: tags in the file -----------------------------------------------------------

func mkEntry(t *testing.T, rng *rand.Rand, name string, tags SoundTag) CodebookEntry {
	t.Helper()
	return CodebookEntry{
		Name:      name,
		Candidate: RandomCandidate(rng),
		Fingerprint: func() (f Fingerprint) {
			for i := range f {
				f[i] = rng.Float64()
			}
			return
		}(),
		Tags: tags,
	}
}

func TestCodebookV2RoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	cb := &Codebook{Entries: []CodebookEntry{
		mkEntry(t, rng, "PERC_TEST", TagPercussion|TagBell),
		mkEntry(t, rng, "UNTAGGED", 0),
	}}
	path := filepath.Join(t.TempDir(), "cb.bin")
	if err := cb.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if binary.LittleEndian.Uint32(raw[4:8]) != codebookVersion {
		t.Errorf("version %d, want %d", binary.LittleEndian.Uint32(raw[4:8]), codebookVersion)
	}
	if len(raw) != 12+len(cb.Entries)*(16+128+256+4) {
		t.Errorf("file %d bytes, want %d (fixed v2 record size)", len(raw), 12+len(cb.Entries)*(16+128+256+4))
	}
	got, err := LoadCodebook(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(got.Entries) != 2 {
		t.Fatalf("%d entries, want 2", len(got.Entries))
	}
	if got.Entries[0].Tags != TagPercussion|TagBell || got.Entries[1].Tags != 0 {
		t.Errorf("tags %v / %v, want percussion+bell / 0", got.Entries[0].Tags, got.Entries[1].Tags)
	}
	if got.Entries[0].Name != "PERC_TEST" {
		t.Errorf("name %q", got.Entries[0].Name)
	}
	// NewIndices: new against an empty book, nothing new against one that holds them.
	if idx := (&Codebook{}).NewIndices(cb.Entries); len(idx) != 2 || idx[0] != 0 || idx[1] != 1 {
		t.Errorf("NewIndices on empty book: %v, want [0 1]", idx)
	}
	if idx := got.NewIndices(cb.Entries); len(idx) != 0 {
		t.Errorf("NewIndices against itself must find nothing new: %v", idx)
	}
}

// TestCodebookV1LoadsUntagged writes a v1 file by hand (what every codebook on disk today is) and
// proves the loader still reads it with Tags == 0, which is what --sync-tags then backfills.
func TestCodebookV1LoadsUntagged(t *testing.T) {
	rng := rand.New(rand.NewSource(13))
	patch := RandomCandidate(rng).Encode()

	var buf []byte
	hdr := make([]byte, 12)
	copy(hdr[0:4], "DXCB")
	binary.LittleEndian.PutUint32(hdr[4:8], 1)
	binary.LittleEndian.PutUint32(hdr[8:12], 1)
	buf = append(buf, hdr...)
	name := make([]byte, 16)
	copy(name, "OLD_PATCH")
	buf = append(buf, name...)
	buf = append(buf, patch...)
	buf = append(buf, make([]byte, 256)...) // fingerprint: all zeros

	path := filepath.Join(t.TempDir(), "v1.bin")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := LoadCodebook(path)
	if err != nil {
		t.Fatalf("v1 load: %v", err)
	}
	if len(got.Entries) != 1 || got.Entries[0].Name != "OLD_PATCH" || got.Entries[0].Tags != 0 {
		t.Errorf("v1 entry %+v, want OLD_PATCH with no tags", got.Entries)
	}

	// A version from the future is refused, not misread.
	binary.LittleEndian.PutUint32(buf[4:8], 99)
	path2 := filepath.Join(t.TempDir(), "v99.bin")
	if err := os.WriteFile(path2, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCodebook(path2); err == nil {
		t.Error("version 99 must be refused")
	}
}

// --- small helpers ---------------------------------------------------------------------

type goldenMeta struct {
	MelShape         []int  `json:"mel_shape"`
	AudioModelSHA256 string `json:"audio_model_sha256"`
}

func loadGoldenMeta(t *testing.T) goldenMeta {
	t.Helper()
	raw, err := os.ReadFile(goldenPath(t, "golden_meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m goldenMeta
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("golden_meta.json: %v", err)
	}
	return m
}

func fileSHA256(path string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
