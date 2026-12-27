package share

import (
	"encoding/base64"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/kompadre/fmguessr/pkg/voice"
)

// sound is a voice with a setting and a name of its own, in base64.
func sound(setting byte, name string, transpose byte) string {
	var v [voice.Size]byte
	v[4], v[117] = setting, transpose
	copy(v[118:], name)
	return base64.StdEncoding.EncodeToString(v[:])
}

func patchOf(name, data string) object {
	return object{"name": name, "declare": true, "doc": object{"kind": patchDoc, "schemaVersion": 1, "patch": object{"name": name, "voice_data": data}}}
}

// operator runs `server moderate` on the site's database, which is in use.
func (s *site) operator(answer string, args ...string) (string, error) {
	s.t.Helper()
	var path string
	var n int
	var name string
	if err := s.store.db.QueryRow("PRAGMA database_list").Scan(&n, &name, &path); err != nil {
		s.t.Fatal(err)
	}
	var out strings.Builder
	err := Moderate(append([]string{"-db", path}, args...), func(text string) []Voice {
		return []Voice{{Name: "Found " + text, Key: "0123456789abcdef"}}
	}, strings.NewReader(answer), &out)
	return out.String(), err
}

func (s *site) operates(answer string, args ...string) string {
	s.t.Helper()
	out, err := s.operator(answer, args...)
	if err != nil {
		s.t.Fatalf("%v: %v\n%s", args, err, out)
	}
	return out
}

func TestTakeDown(t *testing.T) {
	s := newSite(t)
	_, ann := s.declared()
	_, bob := s.declared()
	id := s.must(201, "POST", "/api/shared", ann, patchOf("Bells", sound(1, "", 24)))["id"].(string)
	secret := patchOf("Diary", sound(2, "", 24))
	secret["private"] = true
	private := s.must(201, "POST", "/api/shared", ann, secret)["id"].(string)
	at := "/api/shared/" + id

	if out := s.operates("", "list", "bells"); !strings.Contains(out, id) || strings.Contains(out, "HIDDEN") {
		t.Error(out)
	}
	if out := s.operates("", "list"); strings.Contains(out, private) {
		t.Error("the operator is shown a private item: " + out)
	}
	s.operates("", "remove", id, "a", "claim\x1b[2J", "by", "X")
	for _, who := range []string{"", bob} {
		s.must(404, "GET", at, who, nil)
		if got := s.names("/api/shared", who); got != "" {
			t.Errorf("others still see %s", got)
		}
		if got := s.must(200, "GET", "/api/shared/tags", who, nil)["tags"].([]any); len(got) != 0 {
			t.Errorf("others still see tags: %v", got)
		}
	}
	mine := s.must(200, "GET", "/api/shared?q=bells", ann, nil)["items"].([]any)[0].(object)
	if mine["removed"] != "a claim[2J by X" {
		t.Errorf("the owner sees %v", mine)
	}
	s.must(200, "GET", at, ann, nil)
	if got := s.must(451, "PUT", at, ann, patchOf("Bells", sound(3, "", 24))); !strings.Contains(got["error"].(string), "a claim") {
		t.Errorf("a new version: %v", got)
	}

	s.operates("", "restore", id)
	s.must(200, "GET", at, "", nil)
	if got := s.must(200, "GET", "/api/shared", "", nil)["items"].([]any)[0].(object); got["removed"] != nil {
		t.Errorf("restored: %v", got)
	}
	s.operates("", "remove", id)
	s.must(204, "DELETE", at, ann, nil) // The owner may delete it

	for _, args := range [][]string{{"remove", private}, {"remove", "nonsense"}, {"remove", id}, {"remove"}, {"restore", private}, {"voices", private}, {"unblock", "x"}, {"dance", "x"}, {}} {
		if out, err := s.operator("", args...); err == nil {
			t.Errorf("%v worked: %s", args, out)
		}
	}
	if err := Moderate([]string{"-db", filepath.Join(t.TempDir(), "typo.db"), "list"}, nil, strings.NewReader(""), &strings.Builder{}); err == nil {
		t.Error("made a new database")
	}
}

func TestBlock(t *testing.T) {
	s := newSite(t)
	_, ann := s.declared()
	claimed, free := sound(1, "BELLS", 24), sound(2, "FREE", 24)
	post := func(status int, doc object) object {
		t.Helper()
		return s.must(status, "POST", "/api/shared", ann, doc)
	}
	song := object{"name": "Song", "doc": object{"kind": projectDoc, "schemaVersion": 1, "project": object{
		"name": "Song", "bpm": 120, "sections": []any{object{}},
		"tracks":  []any{object{"name": "Lead", "engine": "dx7", "voiceData": free, "parked": object{"dx7": object{"voiceData": sound(1, "HIDDEN", 12)}}}},
		"patches": object{"p1": object{"name": "Spare", "voice_data": free}},
	}}}
	bank := container("Bank", []any{object{"name": "Free", "voice_data": free}, object{"name": "Mine now", "voice_data": sound(1, "RENAMED", 24)}})
	lone := post(201, patchOf("Bells", claimed))["id"].(string)
	banked := post(201, bank)["id"].(string)
	post(201, song)
	other := post(201, patchOf("Free", free))["id"].(string)

	if out, err := s.operator("", "block", banked); err == nil || !strings.Contains(out, "Mine now") {
		t.Errorf("a container needs a number: %v %s", err, out)
	}
	if got := s.must(200, "GET", "/api/shared", "", nil)["items"].([]any); len(got) != 4 {
		t.Errorf("%d items", len(got))
	}
	// Not without a yes.
	if out := s.operates("", "block", banked+"/2", "claimed by X"); !strings.Contains(out, "Hide these 3") || !strings.Contains(out, "They stay") {
		t.Error(out)
	}
	if got := s.must(200, "GET", "/api/shared", "", nil)["items"].([]any); len(got) != 4 {
		t.Errorf("%d items", len(got))
	}
	// Under any name, anywhere in a document, but not in private.
	for name, doc := range map[string]object{"Bells": patchOf("Other name", sound(1, "OTHER", 0)), "bank": bank, "song": song} {
		if got := post(451, doc); !strings.Contains(got["error"].(string), "“") {
			t.Errorf("%s: %v", name, got)
		}
		doc["private"] = true
		post(201, doc)
		delete(doc, "private")
	}
	s.must(451, "PUT", "/api/shared/"+other, ann, patchOf("Free", claimed))
	post(201, patchOf("One knob", sound(3, "BELLS", 24)))
	s.must(200, "PUT", "/api/synced/abc", ann, object{"name": "Song", "base": "", "modified": 1, "doc": song["doc"]})

	key := regexp.MustCompile(`[0-9a-f]{16}`).FindString(s.operates("", "voices", lone))
	if out := s.operates("", "blocked"); !strings.Contains(out, key) || !strings.Contains(out, "claimed by X") {
		t.Error(out)
	}
	if out := s.operates("y\n", "block", key); !strings.Contains(out, "Hidden.") {
		t.Error(out)
	}
	if got := s.names("/api/shared", ""); got != "One knob,Free" && got != "Free,One knob" {
		t.Errorf("left: %s", got)
	}
	if _, err := s.operator("", "restore", lone); err == nil {
		t.Error("restored something that is blocked")
	}
	s.operates("", "unblock", key)
	s.operates("", "restore", lone)
	post(201, patchOf("Bells again", claimed))

	if out := s.operates("", "codebook", "piano"); !strings.Contains(out, "Found piano") {
		t.Error(out)
	}
	if out := s.operates("", "block", "0123456789abcdef"); !strings.Contains(out, "Nothing that is shared has it") {
		t.Error(out)
	}
	if blocked, err := s.store.Blocked(); err != nil || len(blocked) != 1 || !blocked["0123456789abcdef"] {
		t.Errorf("blocked: %v %v", blocked, err)
	}
}
