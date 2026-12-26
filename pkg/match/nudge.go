package match

// Distinctness for a gathered library: before a patch from the outside world is stored, nudge a
// parameter the engine provably never reads, so our copy is not a byte-for-byte copy of someone
// else's. If no such byte exists for a patch, fall back to a suffix on the voice NAME built from
// the patch's CLAP tags (the name sits at bytes 118..128 of the voice and is never sounded).
//
// "Provably never reads" is not a guess — it comes from the engine's own unpacker, in two places:
//
//	external/msfa-engine/src/patch.cc UnpackPatch:
//	  bulk[op*17+11] -> & 3 (right curve) and (>>2)&3 (left curve): BITS 4..7 ARE MASKED OFF
//	dx7note.cc:180:
//	  pitchmodsens_ = pitchmodsenstab[patch[143] & 7]  where patch[143] = bulk[116]>>4: BIT 7 OF
//	  bulk[116] (the 4th bit of that field) IS MASKED OFF
//
// Both nudge classes therefore change bytes the synth discards before it ever makes a sound — the
// renders are bit-identical (TestNudgeVoiceBytesRendersIdentically proves it by rendering both
// sides), so fingerprints, timbre features and CLAP tags are unaffected, and KNN still matches code
// written before the nudge existed.
//
// Deliberately NOT nudged: the operator's coarse-frequency spare bits (bulk[op*17+15] bits 6..7 are
// masked by DecodeVoicePatch's (>>1)&0x1F — unused by the engine, BUT Candidate.Encode recomputes
// that byte from the parsed field, so the tweak would be erased before storage and could not be
// made idempotent). Any byte Encode() recomputes is off-limits for that reason.
//
// Requirements the two functions below keep: deterministic (identical input -> identical output, so
// identical library copies still dedup together), idempotent (applying twice changes nothing after
// the first time — patchSignature() normalizes through NudgeVoiceBytes, so legacy and new entries
// must converge on the same bytes), and never touching anything the engine reads.
//
// The name suffix is the fallback for a voice where every candidate byte is already at its nudge
// pattern. It only runs when CLAP produced tags (no tags, nothing to say), keeps the name readable
// (base truncated to fit 10 bytes), and is deterministic in the tag mask. tagCodes may be edited;
// only its length has to stay <= 4 (10 = base + '-' + code).

import "strings"

// nudgeCandidate: set the unused bits of raw[off] to a fixed pattern, preserving keep.
// Why each byte is safe is spelled out in the header comment; the engine evidence lives there,
// next to the citations, rather than in a field nothing reads.
type nudgeCandidate struct {
	off  int
	keep byte
	set  byte
}

// allNudgeCandidates returns the candidates for a 128-byte voice: the six operators' curve bytes
// (bits 4..7, UnpackPatch masks them off) and the LFO sync byte's bit 7 (dx7note masks it off).
func allNudgeCandidates() []nudgeCandidate {
	out := make([]nudgeCandidate, 0, 7)
	for op := 0; op < 6; op++ {
		out = append(out, nudgeCandidate{off: op*17 + 11, keep: 0x0F, set: 0x50})
	}
	out = append(out, nudgeCandidate{off: 116, keep: 0x7F, set: 0x80})
	return out
}

// nudgeCandidates is computed once: NudgeVoiceBytes runs inside patchSignature, once per dedup probe.
var nudgeCandidates = allNudgeCandidates()

// NudgeVoiceBytes nudges a 128-byte voice in place. Returns true if any byte changed (i.e. the
// voice was NOT already in nudged form — cmd/index uses that to decide the name-suffix fallback).
// The input must be a scratch copy: Encode()'s output or your own buffer, never shared state.
func NudgeVoiceBytes(raw []byte) bool {
	if len(raw) != 128 {
		return false
	}
	changed := false
	for _, c := range nudgeCandidates {
		b := raw[c.off]
		nb := (b & c.keep) | c.set // set unconditionally: OR would depend on the input's bits
		if nb != b {
			raw[c.off] = nb
			changed = true
		}
	}
	return changed
}

// tagCodes are the 3-letter name suffixes, in SoundTag bit order (first tag present wins).
// Edit them freely; keep each <= 4 characters (10 = base + '-' + code).
var tagCodes = [soundTagN]string{
	"DRM",  // percussion
	"STR",  // strings
	"PNO",  // piano
	"ORG",  // organ
	"BRS",  // brass
	"WIND", // woodwind
	"GTR",  // guitar
	"BSS",  // bass
	"BEL",  // bell
	"VOX",  // choir
	"SYN",  // synth
	"PAD",  // pad
}

// suffixFor returns the tag code for a mask (first present tag in bit order), or "".
func suffixFor(tags SoundTag) string {
	for i := 0; i < soundTagN; i++ {
		if tags&(1<<i) != 0 {
			return tagCodes[i]
		}
	}
	return ""
}

// ApplyTagSuffix appends "-CODE" (from the entry's tags) to the voice name, in the codebook entry
// AND in the voice's own name bytes (118..128), so the stored patch differs from the original too.
// Returns false when there is nothing to add (no tags, or the name already carries this suffix).
func ApplyTagSuffix(e *CodebookEntry) bool {
	code := suffixFor(e.Tags)
	if code == "" {
		return false
	}
	base := strings.TrimRight(e.Name, " ")
	if strings.HasSuffix(base, "-"+code) {
		return false // already suffixed (idempotent across re-runs)
	}
	keep := 10 - 1 - len(code)
	if keep < 1 {
		keep = 1
	}
	if len(base) > keep {
		base = base[:keep]
	}
	base = strings.TrimRight(base, " ") // truncation can land on a space
	full := base + "-" + code

	// No template: this candidate has no original voice bytes of its own (Encode borrows the
	// epiano template), so there is nothing to make distinct — and writing the name into RawBase
	// would flip the NoRawBase sentinel, silently swapping the template for zeros (a sound change).
	// Rename the fields only. Unreachable through NeedsSuffix (ingested voices are nudged, hence
	// never all-zero), but the function is exported.
	if e.Candidate == nil || e.Candidate.RawBase == NoRawBase {
		if e.Candidate != nil {
			e.Candidate.Name = full
		}
		e.Name = full
		return true
	}

	// Into the voice's own name bytes: 10 bytes, space padded, printable (extractName's contract).
	var name [10]byte
	for i := range name {
		name[i] = ' '
	}
	copy(name[:], full)
	copy(e.Candidate.RawBase[118:128], name[:])
	e.Candidate.Name = full
	e.Name = full
	return true
}

// ApplyTagSuffixTimbre is ApplyTagSuffix for the timbre codebook's entries, which carry the same
// voice and name (cmd/index tags the pair at the same index).
func ApplyTagSuffixTimbre(e *TimbreCodebookEntry, tags SoundTag) bool {
	fake := CodebookEntry{Name: e.Name, Candidate: e.Candidate, Tags: tags}
	if !ApplyTagSuffix(&fake) {
		return false
	}
	e.Name = fake.Name
	return true
}
