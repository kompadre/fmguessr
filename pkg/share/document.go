package share

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"strings"
	"unicode"
)

// The documents are the ones OpenPatches writes to disk (project-io.js).
const (
	projectDoc = "openpatches.project"
	patchDoc   = "openpatches.patch"

	maxName       = 80
	maxAuthor     = 24 // MAX_ALIAS in profile-store.js
	maxTag        = 32
	maxTags       = 12
	patchBytes    = 128
	maxSummarized = 16 // names listed in a summary
)

// Summary is what a card shows without loading the document.
type Summary struct {
	BPM      float64  `json:"bpm,omitempty"`
	Sections int      `json:"sections,omitempty"`
	Tracks   []string `json:"tracks,omitempty"` // those with a sound
}

// checkDocument makes sure a document is what it says and returns its kind,
// its summary, and the document as it may be shown to others: without the
// jobs, which name the recordings the user has imported.
func checkDocument(raw json.RawMessage) (kind string, summary, doc []byte, err error) {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(raw, &top); err != nil || top == nil {
		return "", nil, nil, errors.New("the document is not a JSON object")
	}
	var docKind string
	var version float64
	_ = json.Unmarshal(top["kind"], &docKind)
	if json.Unmarshal(top["schemaVersion"], &version) != nil || version < 1 {
		return "", nil, nil, errors.New("the document does not say which version it is")
	}
	switch docKind {
	case projectDoc:
		var project map[string]json.RawMessage
		if err := json.Unmarshal(top["project"], &project); err != nil || project == nil {
			return "", nil, nil, errors.New("the document has no project in it")
		}
		var known struct {
			BPM      float64
			Sections []json.RawMessage
			Tracks   []struct{ Name, Engine, VoiceData string }
		}
		if err := json.Unmarshal(top["project"], &known); err != nil {
			return "", nil, nil, errors.New("the project in the document is damaged")
		}
		sum := Summary{BPM: known.BPM, Sections: len(known.Sections)}
		for _, t := range known.Tracks {
			if (t.Engine != "" || t.VoiceData != "") && len(sum.Tracks) < maxSummarized {
				sum.Tracks = append(sum.Tracks, clean(t.Name, maxName))
			}
		}
		if len(sum.Tracks) == 0 {
			return "", nil, nil, errors.New("no track in the project has a sound yet")
		}
		delete(project, "jobs")
		if top["project"], err = json.Marshal(project); err != nil {
			return "", nil, nil, err
		}
		if summary, err = json.Marshal(sum); err != nil {
			return "", nil, nil, err
		}
		kind = KindProject
	case patchDoc:
		var patch struct {
			VoiceData string `json:"voice_data"`
		}
		_ = json.Unmarshal(top["patch"], &patch)
		if data, err := base64.StdEncoding.DecodeString(patch.VoiceData); err != nil || len(data) != patchBytes {
			return "", nil, nil, errors.New("the document has no DX7 patch in it")
		}
		kind, summary = KindPatch, []byte("{}")
	default:
		return "", nil, nil, errors.New("the document is neither a project nor a patch")
	}
	doc, err = json.Marshal(top)
	return kind, summary, doc, err
}

// clip cuts s to n characters.
func clip(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n])
	}
	return s
}

// clean makes one tidy line of what a user typed.
func clean(s string, n int) string {
	s = strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return ' '
		}
		// Control and formatting characters: the latter include those that
		// turn the direction of the text around them.
		if unicode.Is(unicode.C, r) {
			return -1
		}
		return r
	}, strings.ToValidUTF8(s, ""))
	return strings.TrimSpace(clip(strings.Join(strings.Fields(s), " "), n))
}

func cleanTags(tags []string) []string {
	out, seen := []string{}, map[string]bool{}
	for _, t := range tags {
		t = clean(t, maxTag)
		if key := strings.ToLower(t); t != "" && !seen[key] && len(out) < maxTags {
			seen[key] = true
			out = append(out, t)
		}
	}
	return out
}
