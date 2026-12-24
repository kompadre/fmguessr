package match

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/kompadre/fmguessr/external/msfa"
)

// CodebookEntry represents a pre-computed patch thumbnail in the index.
type CodebookEntry struct {
	Name        string
	Candidate   *Candidate
	Fingerprint Fingerprint
	Tags        SoundTag // instrument tags, zero-shot CLAP (clap.go); DXCB v2, 0 in v1 files
	byteNudged  bool     // NudgeVoiceBytes changed this voice at ingestion (nudge.go): cmd/index
	// uses it to decide the name-suffix fallback. Unexported on purpose — it
	// describes how the entry was ingested, not what is in the file.
	ingested bool // produced by IndexSysexBank in THIS run: byteNudged above is only
	// meaningful for such entries (a loaded legacy entry has byteNudged=false without
	// ever having been offered a nudge).
}

// Codebook holds a collection of pre-indexed DX7 patch thumbnails.
type Codebook struct {
	Entries []CodebookEntry
}

// NewIndices returns the positions of entries whose patch is not already in the codebook, so a
// tagging step can skip re-rendering duplicates when a known bank is indexed again (positions, not
// copies: the caller tags through them).
func (cb *Codebook) NewIndices(entries []CodebookEntry) []int {
	existing := make(map[string]bool, len(cb.Entries))
	for _, e := range cb.Entries {
		existing[patchSignature(e)] = true
	}
	out := make([]int, 0, len(entries))
	for i, e := range entries {
		if !existing[patchSignature(e)] {
			out = append(out, i)
		}
	}
	return out
}

// NeedsSuffix reports whether this freshly-ingested entry should take its tag-derived name suffix:
// it has tags to say, and its bytes could NOT be nudged (NudgeVoiceBytes returned false), so the
// name is what distinguishes it from the original. Only entries produced by IndexSysexBank in this
// run qualify: byteNudged is about how an entry WAS ingested, and entries loaded from an existing
// codebook carry false there without ever having been offered a nudge (ingested == false) — a
// suffix is decided once, at ingestion, never retroactively on a loaded file.
// ByteNudged reports whether NudgeVoiceBytes changed this entry's bytes at ingestion in THIS run.
// Only meaningful while ingested == false is not the case (see there); entries loaded from disk
// always report false without having been offered a nudge. cmd/index uses it over freshly indexed
// banks, which are ingested by construction, to report how many voices the distinctness nudge
// actually moved.
func (e CodebookEntry) ByteNudged() bool { return e.byteNudged }

func (e CodebookEntry) NeedsSuffix() bool {
	return e.ingested && e.Tags != 0 && !e.byteNudged
}

// codebookVersion is written in the header. v1 entries are name+patch+fingerprint; v2 appends a
// uint32 tag mask per entry. LoadCodebook reads both, refuses anything newer.
const codebookVersion uint32 = 2

// AddEntriesDeduplicated appends non-duplicate entries to the codebook.
// Returns the number of newly added entries.
func (cb *Codebook) AddEntriesDeduplicated(newEntries []CodebookEntry) int {
	existing := make(map[string]bool, len(cb.Entries))
	for _, entry := range cb.Entries {
		sig := patchSignature(entry)
		existing[sig] = true
	}

	added := 0
	for _, entry := range newEntries {
		sig := patchSignature(entry)
		if !existing[sig] {
			existing[sig] = true
			cb.Entries = append(cb.Entries, entry)
			added++
		}
	}

	return added
}

func patchSignature(entry CodebookEntry) string {
	b := entry.Candidate.Encode()
	NudgeVoiceBytes(b) // normalize: a codebook written before nudge.go existed holds un-nudged bytes,
	// and the same voice must still count as a duplicate (nudge.go is idempotent)
	return string(b)
}
func (cb *Codebook) SearchKNN(targetFp Fingerprint, k int) []*Candidate {
	if len(cb.Entries) == 0 {
		return nil
	}

	type matchResult struct {
		cand *Candidate
		dist float64
	}

	results := make([]matchResult, len(cb.Entries))
	for i, entry := range cb.Entries {
		results[i] = matchResult{
			cand: entry.Candidate,
			dist: targetFp.CosineDistance(entry.Fingerprint),
		}
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].dist < results[j].dist
	})

	if k > len(results) {
		k = len(results)
	}

	cands := make([]*Candidate, k)
	for i := 0; i < k; i++ {
		cands[i] = results[i].cand.Copy()
	}

	return cands
}

// Refreshed re-renders every stored patch and recomputes its fingerprint, for when the engine or
// the analysis changed. Names and tags are kept; patches that have become identical are merged.
func (cb *Codebook) Refreshed(noteNum uint8, dur time.Duration) *Codebook {
	entries := slices.Clone(cb.Entries)
	parallelFor(len(entries), func(i int) {
		entries[i].Fingerprint = ComputeFingerprint(RenderCandidate(entries[i].Candidate, noteNum, dur), RenderSampleRate)
	})
	fresh := &Codebook{}
	fresh.AddEntriesDeduplicated(entries)
	return fresh
}

// SearchKNNWithDistances finds the k closest entries by cosine distance and returns both candidates and distances.
func (cb *Codebook) SearchKNNWithDistances(targetFp Fingerprint, k int) ([]*Candidate, []float64) {
	if len(cb.Entries) == 0 {
		return nil, nil
	}

	type matchResult struct {
		cand *Candidate
		dist float64
	}

	results := make([]matchResult, len(cb.Entries))
	for i, entry := range cb.Entries {
		results[i] = matchResult{
			cand: entry.Candidate,
			dist: targetFp.CosineDistance(entry.Fingerprint),
		}
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].dist < results[j].dist
	})

	if k > len(results) {
		k = len(results)
	}

	cands := make([]*Candidate, k)
	dists := make([]float64, k)
	for i := 0; i < k; i++ {
		cands[i] = results[i].cand.Copy()
		dists[i] = results[i].dist
	}

	return cands, dists
}

// Save writes the codebook to a binary file.
func (cb *Codebook) Save(filePath string) error {
	f, err := os.Create(filePath)
	if err != nil {
		return err
	}
	defer f.Close()

	// Header: Magic "DXCB" + Version 2 (v1 had no per-entry Tags) + uint32 EntryCount
	header := make([]byte, 12)
	copy(header[0:4], []byte("DXCB"))
	binary.LittleEndian.PutUint32(header[4:8], codebookVersion)
	binary.LittleEndian.PutUint32(header[8:12], uint32(len(cb.Entries)))
	if _, err := f.Write(header); err != nil {
		return err
	}

	for _, entry := range cb.Entries {
		// Name (16 bytes padded)
		nameBytes := make([]byte, 16)
		copy(nameBytes, []byte(entry.Name))
		if _, err := f.Write(nameBytes); err != nil {
			return err
		}

		// Candidate 128-byte raw voice patch
		voicePatch := entry.Candidate.Encode()
		// Storage boundary (nudge.go): this file may be a re-save of entries LOADED from a legacy
		// codebook (cmd/index and IndexCandidateToCodebook both load then save), which were indexed
		// before the nudge existed and are byte-for-byte third-party copies. Normalize on the way
		// out so every write obeys "distinct before storing". Operates on this scratch slice only —
		// the in-memory Candidate is untouched, idempotent for already-nudged voices (so a saved
		// file re-saves byte-identical), and bit-identical in render (proven in nudge_test.go), so
		// the fingerprint written right below stays valid.
		NudgeVoiceBytes(voicePatch)
		if _, err := f.Write(voicePatch); err != nil {
			return err
		}

		// Fingerprint (32 x float64 = 256 bytes)
		fpBuf := make([]byte, FingerprintDim*8)
		for i, val := range entry.Fingerprint {
			binary.LittleEndian.PutUint64(fpBuf[i*8:(i+1)*8], mathFloat64bits(val))
		}
		if _, err := f.Write(fpBuf); err != nil {
			return err
		}

		// Tags (uint32 mask, v2 — one fixed-width field so the device can read it without a parser)
		tagBuf := make([]byte, 4)
		binary.LittleEndian.PutUint32(tagBuf, uint32(entry.Tags))
		if _, err := f.Write(tagBuf); err != nil {
			return err
		}
	}

	return nil
}

// LoadCodebookAny loads either a standard fingerprint codebook ("DXCB") or a timbre codebook ("DXCT").
func LoadCodebookAny(filePath string) (*Codebook, error) {
	cb, err := LoadCodebook(filePath)
	if err == nil {
		return cb, nil
	}

	tcb, errT := LoadTimbreCodebook(filePath)
	if errT == nil {
		cbAny := &Codebook{
			Entries: make([]CodebookEntry, len(tcb.Entries)),
		}
		for i, entry := range tcb.Entries {
			cbAny.Entries[i] = CodebookEntry{
				Name:      entry.Name,
				Candidate: entry.Candidate.Copy(),
			}
		}
		return cbAny, nil
	}

	return nil, fmt.Errorf("failed to load codebook (%v, %v)", err, errT)
}

// LoadCodebook reads a codebook from a binary file.
func LoadCodebook(filePath string) (*Codebook, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	header := make([]byte, 12)
	if _, err := io.ReadFull(f, header); err != nil {
		return nil, err
	}

	if string(header[0:4]) != "DXCB" {
		return nil, fmt.Errorf("invalid codebook magic: %s", header[0:4])
	}
	version := binary.LittleEndian.Uint32(header[4:8])
	if version != 1 && version != 2 {
		return nil, fmt.Errorf("unsupported codebook version %d (reads 1 and 2)", version)
	}

	count := binary.LittleEndian.Uint32(header[8:12])
	cb := &Codebook{Entries: make([]CodebookEntry, 0, count)}

	for i := uint32(0); i < count; i++ {
		nameBytes := make([]byte, 16)
		if _, err := io.ReadFull(f, nameBytes); err != nil {
			return nil, err
		}
		name := strings.Trim(string(nameBytes), " \t\r\n\x00")

		voicePatch := make([]byte, 128)
		if _, err := io.ReadFull(f, voicePatch); err != nil {
			return nil, err
		}

		neutralizeTranspose(voicePatch)
		cand := DecodeVoicePatch(voicePatch)

		fpBuf := make([]byte, FingerprintDim*8)
		if _, err := io.ReadFull(f, fpBuf); err != nil {
			return nil, err
		}

		var fp Fingerprint
		for j := 0; j < FingerprintDim; j++ {
			bits := binary.LittleEndian.Uint64(fpBuf[j*8 : (j+1)*8])
			fp[j] = mathFloat64frombits(bits)
		}

		entry := CodebookEntry{
			Name:        name,
			Candidate:   cand,
			Fingerprint: fp,
		}
		if version >= 2 { // v2: uint32 tag mask per entry; v1 entries load with no tags
			tagBuf := make([]byte, 4)
			if _, err := io.ReadFull(f, tagBuf); err != nil {
				return nil, err
			}
			entry.Tags = SoundTag(binary.LittleEndian.Uint32(tagBuf))
		}

		cb.Entries = append(cb.Entries, entry)
	}

	return cb, nil
}

// IndexSysexBank parses a 32-voice DX7 .syx file and computes fingerprints for each patch in parallel.
func IndexSysexBank(syxPath string, noteNum uint8, dur time.Duration) ([]CodebookEntry, error) {
	// First, load the patch once to get the names and bank data
	tempSynth := msfa.NewSynth(float64(RenderSampleRate))
	if err := tempSynth.LoadPatch(syxPath); err != nil {
		tempSynth.Free()
		return nil, err
	}

	bankData := make([]byte, 4096)
	tempSynth.GetBank(bankData)
	// Distinctness for a gathered library, before anything is computed from these bytes: nudge the
	// spare bits the engine discards (nudge.go). Deterministic, so identical library copies stay
	// identical to each other — and to the same voice already in an index built before the nudge,
	// because patchSignature() normalizes through the same function.
	nudged := make([]bool, 32)
	for i := 0; i < 32; i++ {
		neutralizeTranspose(bankData[i*128 : (i+1)*128])
		nudged[i] = NudgeVoiceBytes(bankData[i*128 : (i+1)*128])
	}
	names := make([]string, 32)
	for i := 0; i < 32; i++ {
		names[i] = tempSynth.Programs[i]
	}
	tempSynth.Free()

	entries := make([]CodebookEntry, 32)

	numWorkers := runtime.GOMAXPROCS(0)
	if numWorkers > 32 {
		numWorkers = 32
	}

	taskChan := make(chan int, 32)
	for i := 0; i < 32; i++ {
		taskChan <- i
	}
	close(taskChan)

	var wg sync.WaitGroup
	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()

			// Each worker needs its own synth instance
			workerSynth := msfa.NewSynth(float64(RenderSampleRate))
			defer workerSynth.Free()
			workerSynth.SetBank(bankData)

			for slot := range taskChan {
				name := strings.TrimSpace(names[slot])
				if name == "" {
					name = fmt.Sprintf("Patch_%d", slot+1)
				}

				// Render the patch audio
				workerSynth.ChangeProgram(0, uint8(slot))
				workerSynth.WriteMidi([]byte{0x90, noteNum, 100})

				sustainSamples := int(float64(RenderSampleRate) * dur.Seconds())
				pcm := make([]int16, sustainSamples)
				workerSynth.GetSamples(pcm)

				workerSynth.WriteMidi([]byte{0x80, noteNum, 0})
				drainSamples := RenderSampleRate / 4
				drain := make([]int16, drainSamples)
				workerSynth.GetSamples(drain)

				totalSamples := sustainSamples + drainSamples
				samples := make([]float64, totalSamples)
				for i := 0; i < sustainSamples; i++ {
					samples[i] = float64(pcm[i]) / 32768.0
				}
				for i := 0; i < drainSamples; i++ {
					samples[sustainSamples+i] = float64(drain[i]) / 32768.0
				}

				fp := ComputeFingerprint(samples, RenderSampleRate)

				// Decode slot patch bytes into Candidate struct
				rawPatch := bankData[slot*128 : (slot+1)*128]
				cand := DecodeVoicePatch(rawPatch)

				entries[slot] = CodebookEntry{
					Name:        name,
					Candidate:   cand,
					Fingerprint: fp,
					byteNudged:  nudged[slot],
					ingested:    true,
				}
			}
		}()
	}
	wg.Wait()

	return entries, nil
}

// DecodeVoicePatch unpacks a 128-byte DX7 raw voice patch into a Candidate struct.
func DecodeVoicePatch(patch []byte) *Candidate {
	c := &Candidate{
		Algorithm: patch[110] & 0x1F,
		Feedback:  patch[111] & 0x07,
		Fitness:   math.MaxFloat64,
		Scores:    nanScores(),
	}

	if len(patch) >= 128 {
		copy(c.RawBase[:], patch[:128])
		// Extract voice name from bytes 118-127
		name := string(patch[118:128])
		// Trim trailing spaces
		for len(name) > 0 && name[len(name)-1] == ' ' {
			name = name[:len(name)-1]
		}
		if len(name) > 0 {
			c.Name = name
		}
	}

	for op := 0; op < 6; op++ {
		base := op * 17
		c.Ops[op] = OpParams{
			Rate1:       patch[base+0],
			Rate2:       patch[base+1],
			Rate3:       patch[base+2],
			Rate4:       patch[base+3],
			Level1:      patch[base+4],
			Level2:      patch[base+5],
			Level3:      patch[base+6],
			Level4:      patch[base+7],
			OutputLevel: patch[base+14],
			Mode:        patch[base+15] & 1,
			FreqCoarse:  (patch[base+15] >> 1) & 0x1F,
			FreqFine:    patch[base+16],
		}
	}

	for i := 0; i < NumCandidateParams; i++ {
		c.Direction[i] = 1
		c.Velocity[i] = 1.0
	}

	return c
}

func mathFloat64bits(f float64) uint64 {
	return *(*uint64)(unsafe.Pointer(&f))
}

func mathFloat64frombits(b uint64) float64 {
	return *(*float64)(unsafe.Pointer(&b))
}

// IndexCandidateToCodebook renders candidate audio using gateDur key hold duration,
// extracts fingerprint & timbre window, and appends candidate to codebook files.
func IndexCandidateToCodebook(c *Candidate, name string, noteNum uint8, gateDur, duration time.Duration, codebookPath string) error {
	if codebookPath == "" {
		codebookPath = "dx7_codebook.bin"
	}
	if name == "" {
		name = "MATCH_GEN"
	}
	if gateDur <= 0 {
		gateDur = duration
	}

	// 1. Render candidate audio with key hold gate duration
	candAudio := RenderCandidateWithGate(c, noteNum, gateDur, duration)

	// 2. Index into standard fingerprint codebook
	fp := ComputeFingerprint(candAudio, RenderSampleRate)
	cbEntry := CodebookEntry{
		Name:        name,
		Candidate:   c.Copy(),
		Fingerprint: fp,
	}

	cb, err := LoadCodebook(codebookPath)
	if err != nil || cb == nil {
		cb = &Codebook{}
	}
	cb.AddEntriesDeduplicated([]CodebookEntry{cbEntry})
	if err := cb.Save(codebookPath); err != nil {
		return fmt.Errorf("save codebook: %w", err)
	}

	// 3. Index into timbre codebook
	timbrePath := codebookPath
	if len(codebookPath) > 4 && codebookPath[len(codebookPath)-4:] == ".bin" {
		timbrePath = codebookPath[:len(codebookPath)-4] + "_timbre.bin"
	} else {
		timbrePath = codebookPath + "_timbre.bin"
	}

	timbreSpec := ExtractTimbreWindow(candAudio, RenderSampleRate)
	tEntry := TimbreCodebookEntry{
		Name:       name,
		Candidate:  c.Copy(),
		TimbreSpec: timbreSpec,
	}

	tcb, err := LoadTimbreCodebook(timbrePath)
	if err != nil || tcb == nil {
		tcb = &TimbreCodebook{}
	}
	tcb.AddEntriesDeduplicated([]TimbreCodebookEntry{tEntry})
	if err := tcb.Save(timbrePath); err != nil {
		return fmt.Errorf("save timbre codebook: %w", err)
	}

	return nil
}
