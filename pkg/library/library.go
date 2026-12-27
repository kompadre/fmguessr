// Package library lets one search the voices of the codebook by name. It
// knows nothing of the matcher, nor of who may ask.
package library

import (
	"cmp"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"log"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/kompadre/fmguessr/pkg/voice"
)

const (
	pageSize = 24
	maxPage  = 100
	maxQuery = 200
)

// Voice is a DX7 voice as in a bank, with its name and tags.
type Voice struct {
	Name string
	Tags []string
	Data [voice.Size]byte
}

// item looks like one of GET /api/shared, with the voice in it.
type item struct {
	ID        string   `json:"id"`
	Kind      string   `json:"kind"`
	Name      string   `json:"name"`
	Tags      []string `json:"tags"`
	VoiceData string   `json:"voice_data"`

	key    string
	search string
}

// Library is the voices in the order of their names. It never changes, so
// requests can share it.
type Library struct {
	items   []item
	blocked func() (map[string]bool, error)
}

// New makes a library that leaves out the voices whose keys (voice.Key)
// `blocked` returns. It is asked at every request.
func New(voices []Voice, blocked func() (map[string]bool, error)) *Library {
	l := &Library{items: make([]item, 0, len(voices)), blocked: blocked}
	for _, v := range voices {
		data := voice.Plain(v.Data)
		sum := sha256.Sum256(data[:])
		l.items = append(l.items, item{
			ID:        hex.EncodeToString(sum[:8]),
			Kind:      "patch",
			Name:      v.Name,
			Tags:      append([]string{}, v.Tags...), // [] rather than null
			VoiceData: base64.StdEncoding.EncodeToString(data[:]),
			key:       voice.Key(data),
			search:    strings.ToLower(v.Name + "\n" + strings.Join(v.Tags, "\n")),
		})
	}
	slices.SortStableFunc(l.items, func(a, b item) int {
		return cmp.Or(cmp.Compare(strings.ToLower(a.Name), strings.ToLower(b.Name)), cmp.Compare(a.ID, b.ID))
	})
	return l
}

func (l *Library) Len() int { return len(l.items) }

// find returns the voices in which every word of the text occurs, in the name
// or a tag, from an offset on, and whether there are more.
func (l *Library) find(text string, blocked map[string]bool, offset, limit int) (found []item, more bool) {
	words := strings.Fields(strings.ToLower(text))
	found = []item{}
	for _, it := range l.items {
		if blocked[it.key] || slices.ContainsFunc(words, func(w string) bool { return !strings.Contains(it.search, w) }) {
			continue
		}
		if offset > 0 {
			offset--
			continue
		}
		if len(found) == limit {
			return found, true
		}
		found = append(found, it)
	}
	return found, false
}

// ServeHTTP answers GET /api/codebook?q=…&limit=…&offset=….
func (l *Library) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	params := r.URL.Query()
	number := func(name string, fallback int) int {
		if n, err := strconv.Atoi(params.Get(name)); err == nil && n >= 0 {
			return n
		}
		return fallback
	}
	text := params.Get("q")
	text = text[:min(len(text), maxQuery)]
	blocked, err := l.blocked()
	if err != nil {
		log.Printf("library: %v", err)
		http.Error(w, `{"error":"The server could not do that"}`, http.StatusInternalServerError)
		return
	}
	items, more := l.find(text, blocked, number("offset", 0), max(1, min(number("limit", pageSize), maxPage)))
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "private, no-store")
	_ = json.NewEncoder(w).Encode(map[string]any{"items": items, "more": more})
}
