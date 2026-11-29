package match

// Distinctness (nudge.go): the engine-discarded spare bits, the guarantees around them, and the
// tag-derived name suffix that is the fallback when no byte can move.
//
// The load-bearing claim of the whole feature is TestNudgeVoiceBytesRendersIdentically: two patch
// byte strings that differ must render to identical samples — because the bits we set are masked off
// before the synth ever sees them (external/msfa/patch.cc and dx7note.cc, cited in nudge.go).

import (
	"bytes"
	"encoding/binary"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestNudgeVoiceBytes(t *testing.T) {
	raw := make([]byte, 128) // all zero: every candidate byte must move
	if !NudgeVoiceBytes(raw) {
		t.Fatal("an all-zero voice must report a change")
	}
	// The preserved parts: the fields the unpacker actually reads.
	for op := 0; op < 6; op++ {
		if got, want := raw[op*17+11]&0x0F, byte(0); got != want {
			t.Errorf("op %d curve low nibble changed: %#x", op, got)
		}
	}
	if raw[116]&0x7F != 0 {
		t.Errorf("LFO sync byte's readable bits changed: %#x", raw[116])
	}
	// Nothing outside the candidate set was touched (EG bytes, levels, algorithm, name...).
	for _, i := range []int{0, 5, 14, 15, 16, 110, 111, 117, 118, 127} {
		if raw[i] != 0 {
			t.Errorf("byte %d changed but is not a candidate: %#x", i, raw[i])
		}
	}
	// Idempotent: a second pass changes nothing (this is what patchSignature relies on).
	again := append([]byte(nil), raw...)
	if NudgeVoiceBytes(again) {
		t.Error("second nudge reported a change — not idempotent")
	}
	if !bytes.Equal(again, raw) {
		t.Error("second nudge changed bytes — not idempotent")
	}
	// Deterministic: two copies of the same input nudge identically (library copies stay duplicates).
	a := bytes.Repeat([]byte{0x11}, 128)
	b := bytes.Repeat([]byte{0x11}, 128)
	NudgeVoiceBytes(a)
	NudgeVoiceBytes(b)
	if !bytes.Equal(a, b) {
		t.Error("identical inputs nudged differently")
	}
	// Out of range input is refused, not panicking.
	if NudgeVoiceBytes(make([]byte, 7)) {
		t.Error("a short buffer must be refused")
	}
}

// TestNudgeVoiceBytesRendersIdentically is the load-bearing claim: the nudged bytes must be
// inaudible, because fingerprints, timbre features and CLAP tags are computed from them and KNN
// must still match code written before the nudge existed.
func TestNudgeVoiceBytesRendersIdentically(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	raw := RandomCandidate(rng).Encode()

	nudged := append([]byte(nil), raw...)
	for _, c := range nudgeCandidates { // apply the pattern by hand: the post-state, by construction
		nudged[c.off] = (nudged[c.off] & c.keep) | c.set
	}
	if NudgeVoiceBytes(nudged) {
		t.Fatal("an already-nudged voice must report no change (idempotence on real bytes)")
	}

	orig := DecodeVoicePatch(raw)
	mod := DecodeVoicePatch(nudged)
	const dur = 100 * time.Millisecond
	r1 := RenderCandidate(orig, 60, dur)
	r2 := RenderCandidate(mod, 60, dur)
	if len(r1) != len(r2) {
		t.Fatalf("render lengths differ: %d vs %d", len(r1), len(r2))
	}
	for i := range r1 {
		if r1[i] != r2[i] {
			t.Fatalf("sample %d differs: %v vs %v — the nudge is NOT inaudible", i, r1[i], r2[i])
		}
	}
}

// TestPatchSignatureAcrossEras: an index written before the nudge and a nudged copy of the same
// voice must count as one patch (dedup and NewIndices normalize through NudgeVoiceBytes).
func TestPatchSignatureAcrossEras(t *testing.T) {
	rng := rand.New(rand.NewSource(43))
	raw := RandomCandidate(rng).Encode()

	legacy := CodebookEntry{Name: "LEGACY", Candidate: DecodeVoicePatch(raw)}
	nudged := append([]byte(nil), raw...)
	if !NudgeVoiceBytes(nudged) {
		t.Fatal("expected this voice to be nudged")
	}
	fresh := CodebookEntry{Name: "LEGACY", Candidate: DecodeVoicePatch(nudged)}

	if patchSignature(legacy) != patchSignature(fresh) {
		t.Error("legacy and nudged signatures differ: re-indexing a known library would duplicate it")
	}
	cb := &Codebook{}
	if n := cb.AddEntriesDeduplicated([]CodebookEntry{legacy}); n != 1 {
		t.Fatalf("added %d, want 1", n)
	}
	if n := cb.AddEntriesDeduplicated([]CodebookEntry{fresh}); n != 0 {
		t.Errorf("added %d duplicates, want 0", n)
	}
	if idx := cb.NewIndices([]CodebookEntry{fresh}); len(idx) != 0 {
		t.Errorf("NewIndices found a duplicate as new: %v", idx)
	}
}

func TestApplyTagSuffix(t *testing.T) {
	rng := rand.New(rand.NewSource(44))
	cand := DecodeVoicePatch(RandomCandidate(rng).Encode())

	// First tag in BIT ORDER decides (percussion is bit 0, piano is bit 3): DRM, not PNO.
	e := CodebookEntry{Name: "PIANO RX", Candidate: cand, Tags: TagPiano | TagPercussion}
	if !ApplyTagSuffix(&e) {
		t.Fatal("a tagged voice must take a suffix")
	}
	if e.Name != "PIANO-DRM" || cand.Name != "PIANO-DRM" {
		t.Errorf("names %q / %q, want PIANO-DRM / PIANO-DRM", e.Name, cand.Name)
	}
	// ...and in the voice's own bytes 118..128, space padded — Encode must carry it.
	got := strings.TrimRight(string(cand.Encode()[118:128]), " ") // 10 bytes, space padded
	if got != "PIANO-DRM" {
		t.Errorf("voice name bytes %q, want %q", got, "PIANO-DRM")
	}
	if ApplyTagSuffix(&e) {
		t.Error("a second suffix pass must be a no-op (idempotent)")
	}
	// A name too long keeps the suffix readable: base truncated to fit 10.
	e2 := CodebookEntry{Name: "VERYLONGNAME", Candidate: DecodeVoicePatch(RandomCandidate(rng).Encode()),
		Tags: TagStrings}
	if !ApplyTagSuffix(&e2) || e2.Name != "VERYLO-STR" {
		t.Errorf("truncated name %q, want VERYLO-STR", e2.Name)
	}
	// No tags: nothing to say.
	e3 := CodebookEntry{Name: "X", Candidate: cand}
	if ApplyTagSuffix(&e3) {
		t.Error("an untagged voice must not be suffixed")
	}
	_ = cand
}

// TestNeedsSuffixContract: byteNudged is only meaningful for entries this run ingested. A loaded
// legacy entry has byteNudged=false WITHOUT having been offered a nudge — if NeedsSuffix looked at
// that alone, any future suffix pass over a loaded codebook would rename every tagged entry.
func TestNeedsSuffixContract(t *testing.T) {
	rng := rand.New(rand.NewSource(45))
	cand := DecodeVoicePatch(RandomCandidate(rng).Encode())

	// Loaded from a codebook: ingested=false, byteNudged=false (zero values), tags backfilled.
	loaded := CodebookEntry{Name: "LEGACY", Candidate: cand, Tags: TagGuitar}
	if loaded.NeedsSuffix() {
		t.Error("a loaded entry must never be suffixed: byteNudged=false there means 'never offered a nudge'")
	}
	// Freshly ingested, bytes could not be nudged (already at pattern), tags to say: the real case.
	fresh := CodebookEntry{Name: "SAME", Candidate: cand, Tags: TagGuitar, ingested: true, byteNudged: false}
	if !fresh.NeedsSuffix() {
		t.Error("a fresh un-nudged tagged entry must take the suffix")
	}
	// Freshly ingested and byte-nudged: the bytes already differ from the original, no name change.
	nudged := CodebookEntry{Name: "NUD", Candidate: cand, Tags: TagGuitar, ingested: true, byteNudged: true}
	if nudged.NeedsSuffix() {
		t.Error("a byte-nudged entry must not also be renamed")
	}
	// Fresh but untagged: nothing to say.
	untagged := CodebookEntry{Name: "NOTAG", Candidate: cand, ingested: true}
	if untagged.NeedsSuffix() {
		t.Error("an untagged entry must not be suffixed")
	}
}

// TestSuffixReIndexDedups: suffixing happens after NewIndices but before AddEntriesDeduplicated,
// so two ingests of the same un-nudgeable voice must converge on identical bytes and dedup —
// re-indexing a bank must not grow duplicates of its suffixed patches.
func TestSuffixReIndexDedups(t *testing.T) {
	rng := rand.New(rand.NewSource(46))
	raw := RandomCandidate(rng).Encode()

	// Make the spare bits already sit at the nudge pattern: NudgeVoiceBytes will report false,
	// which is exactly the population that gets suffixed.
	for _, c := range nudgeCandidates {
		raw[c.off] = (raw[c.off] & c.keep) | c.set
	}

	ingest := func() CodebookEntry {
		e := CodebookEntry{
			Name:       "ATPATTERN",
			Candidate:  DecodeVoicePatch(append([]byte(nil), raw...)),
			Tags:       TagBass | TagPad,
			ingested:   true,
			byteNudged: NudgeVoiceBytes(append([]byte(nil), raw...)), // false by construction here
		}
		if e.NeedsSuffix() {
			ApplyTagSuffix(&e)
		}
		return e
	}

	first, second := ingest(), ingest()
	if !strings.HasSuffix(first.Name, "-BSS") {
		t.Fatalf("precondition: this voice must take the suffix, got name %q", first.Name)
	}
	if patchSignature(first) != patchSignature(second) {
		t.Fatalf("two ingests diverged: %q vs %q",
			first.Candidate.Encode()[118:128], second.Candidate.Encode()[118:128])
	}
	cb := &Codebook{}
	if n := cb.AddEntriesDeduplicated([]CodebookEntry{first}); n != 1 {
		t.Fatalf("first ingest added %d, want 1", n)
	}
	if n := cb.AddEntriesDeduplicated([]CodebookEntry{second}); n != 0 {
		t.Errorf("re-ingest added %d duplicates, want 0", n)
	}
}

// TestApplyTagSuffixRendersIdentically: the fallback renames bytes 118..127 of the voice. Those
// flow Encode() -> SetVoice -> UnpackPatch (patch[145..154]) but Dx7Note::init never reads past
// patch[143] — so renaming must be inaudible too, proven the same way as the byte nudge.
func TestApplyTagSuffixRendersIdentically(t *testing.T) {
	rng := rand.New(rand.NewSource(47))
	cand := DecodeVoicePatch(RandomCandidate(rng).Encode())

	e := CodebookEntry{Name: "SUFFIXAUD", Candidate: cand, Tags: TagStrings}
	if !ApplyTagSuffix(&e) {
		t.Fatal("expected a suffix")
	}
	orig := DecodeVoicePatch(RandomCandidate(rand.New(rand.NewSource(47))).Encode())
	const dur = 100 * time.Millisecond
	r1 := RenderCandidate(orig, 60, dur) // the pre-suffix voice (same seed -> same voice)
	r2 := RenderCandidate(e.Candidate, 60, dur)
	if len(r1) != len(r2) {
		t.Fatalf("render lengths differ: %d vs %d", len(r1), len(r2))
	}
	for i := range r1 {
		if r1[i] != r2[i] {
			t.Fatalf("sample %d differs: %v vs %v — renaming is NOT inaudible", i, r1[i], r2[i])
		}
	}
}

// TestApplyTagSuffixNoRawBase: a template-less candidate (RawBase == the all-zero NoRawBase
// sentinel) must NOT get name bytes written into RawBase — that would flip the sentinel and make
// Encode() switch from the epiano template to zeros (a sound change). Fields get renamed only.
func TestApplyTagSuffixNoRawBase(t *testing.T) {
	tmpl := &Candidate{RawBase: NoRawBase} // Encode() falls back to the epiano template
	before := string(tmpl.Encode())

	e := CodebookEntry{Name: "NOTEMPLATE", Candidate: tmpl, Tags: TagPiano}
	if !ApplyTagSuffix(&e) {
		t.Fatal("expected a rename even without a template")
	}
	if e.Name != "NOTEMP-PNO" { // keep = 10-1-3 = 6: NOTEMPLATE -> NOTEMP
		t.Errorf("entry name %q, want NOTEMP-PNO", e.Name)
	}
	if tmpl.RawBase != NoRawBase {
		t.Error("NoRawBase sentinel was dirtied: Encode() would silently change template")
	}
	if got := string(tmpl.Encode()); got != before {
		t.Error("Encode() output changed: template fallback path is no longer identical")
	}
	// A nil candidate must not panic; the entry name still lands.
	e2 := CodebookEntry{Name: "NILCAND", Tags: TagPiano}
	if !ApplyTagSuffix(&e2) || e2.Name != "NILCAN-PNO" {
		t.Errorf("nil-candidate rename failed: name=%q", e2.Name)
	}
}

// TestSaveNudgesLegacyBytes: cmd/index and IndexCandidateToCodebook both load an existing codebook
// and re-save it — a legacy v1 file holds byte-for-byte third-party copies, so the write boundary
// itself must normalize ("distinct before storing"). Proven on a hand-written legacy v1 file.
func TestSaveNudgesLegacyBytes(t *testing.T) {
	rng := rand.New(rand.NewSource(49))
	legacyPatch := RandomCandidate(rng).Encode() // un-nudged raw bytes, as a pre-nudge index wrote

	var buf []byte
	hdr := make([]byte, 12)
	copy(hdr[0:4], "DXCB")
	binary.LittleEndian.PutUint32(hdr[4:8], 1)
	binary.LittleEndian.PutUint32(hdr[8:12], 1)
	buf = append(buf, hdr...)
	nb := make([]byte, 16)
	copy(nb, "LEGACY")
	buf = append(buf, nb...)
	buf = append(buf, legacyPatch...)
	buf = append(buf, make([]byte, 256)...)

	dir := t.TempDir()
	path := filepath.Join(dir, "legacy.bin")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}

	cb, err := LoadCodebook(path)
	if err != nil {
		t.Fatalf("load legacy: %v", err)
	}
	// The load itself does not mutate: in-memory bytes still match the file.
	if got := cb.Entries[0].Candidate.Encode(); !bytes.Equal(got, legacyPatch) {
		t.Fatal("load must not rewrite bytes in memory")
	}
	if err := cb.Save(path); err != nil {
		t.Fatalf("save: %v", err)
	}
	stored, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	voice := stored[12+16 : 12+16+128]
	if bytes.Equal(voice, legacyPatch) {
		t.Fatal("Save persisted the legacy patch verbatim — the write boundary did not nudge")
	}
	if NudgeVoiceBytes(append([]byte(nil), voice...)) {
		t.Errorf("stored spare bits are not at the nudge pattern")
	}
	// Bytes OUTSIDE the candidate set are untouched by the boundary nudge: same sound, same everything else.
	for _, c := range nudgeCandidates {
		if legacyPatch[c.off]&c.keep != voice[c.off]&c.keep {
			t.Errorf("byte %d readable part changed: %#x -> %#x", c.off, legacyPatch[c.off], voice[c.off])
		}
	}
	// Idempotent: load -> save again must be byte-identical (no churn on every index run).
	if err := cb.Save(path); err != nil {
		t.Fatal(err)
	}
	again, _ := os.ReadFile(path)
	if !bytes.Equal(stored, again) {
		t.Error("second Save changed the file: not idempotent")
	}
	// And the dedup key is stable across the boundary: reload finds nothing new.
	reloaded, err := LoadCodebook(path)
	if err != nil {
		t.Fatal(err)
	}
	if idx := reloaded.NewIndices(cb.Entries); len(idx) != 0 {
		t.Errorf("after save-nudge, reloaded book sees %d new entries, want 0", len(idx))
	}
}

// TestBackfillAcrossCodebookEras: BackfillFromCodebook decides which voices the timbre codebook is
// missing. If it compared raw Encode() bytes, a DXCB written by one era (nudged at save) against a
// DXCT written by another (legacy bytes, or vice versa) would look like entirely different voices —
// one interrupted save later, every entry re-added as a duplicate with no way back. The signatures
// must normalize (nudge.go), so both directions add 0.
func TestBackfillAcrossCodebookEras(t *testing.T) {
	rng := rand.New(rand.NewSource(50))
	raw := RandomCandidate(rng).Encode()

	nudgedBytes := append([]byte(nil), raw...)
	if !NudgeVoiceBytes(nudgedBytes) {
		t.Skip("this voice's spare bits already sit at the pattern; pick another seed")
	}

	mkFP := func() CodebookEntry {
		return CodebookEntry{Name: "VOICE", Candidate: DecodeVoicePatch(append([]byte(nil), raw...)),
			Fingerprint: Fingerprint{}}
	}
	mkTP := func(bytes []byte) TimbreCodebookEntry {
		return TimbreCodebookEntry{Name: "VOICE", Candidate: DecodeVoicePatch(bytes)}
	}

	// cb holds the nudged era, tc the legacy era (e.g. DXCB re-saved, DXCT not).
	tc := &TimbreCodebook{Entries: []TimbreCodebookEntry{mkTP(raw)}}
	cb := &Codebook{Entries: []CodebookEntry{func() CodebookEntry {
		e := mkFP()
		e.Candidate = DecodeVoicePatch(nudgedBytes)
		return e
	}()}}
	if added := tc.BackfillFromCodebook(cb, 60, 10*time.Millisecond); added != 0 {
		t.Errorf("mixed eras (cb nudged / tc legacy): backfill re-added %d duplicates, want 0", added)
	}

	// And the reverse direction.
	tc2 := &TimbreCodebook{Entries: []TimbreCodebookEntry{mkTP(nudgedBytes)}}
	cb2 := &Codebook{Entries: []CodebookEntry{mkFP()}}
	if added := tc2.BackfillFromCodebook(cb2, 60, 10*time.Millisecond); added != 0 {
		t.Errorf("mixed eras (cb legacy / tc nudged): backfill re-added %d duplicates, want 0", added)
	}

	// A genuinely missing voice is still added (the render path stays live).
	tc3 := &TimbreCodebook{}
	cb3 := &Codebook{Entries: []CodebookEntry{mkFP()}}
	if added := tc3.BackfillFromCodebook(cb3, 60, 10*time.Millisecond); added != 1 {
		t.Errorf("missing voice: backfill added %d, want 1", added)
	}
}
