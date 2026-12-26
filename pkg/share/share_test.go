package share

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type site struct {
	t     *testing.T
	store *Store
	api   *API
	mux   *http.ServeMux
}

func newSite(t *testing.T) *site {
	t.Helper()
	store, err := Open(filepath.Join(t.TempDir(), "sub", "share.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.Close() })
	s := &site{t: t, store: store, api: NewAPI(store), mux: http.NewServeMux()}
	s.api.Register(s.mux)
	return s
}

// call sends a request and returns the status and the decoded answer.
func (s *site) call(method, path, token string, body any) (int, map[string]any) {
	s.t.Helper()
	var sent bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&sent).Encode(body); err != nil {
			s.t.Fatal(err)
		}
	}
	r := httptest.NewRequest(method, path, &sent)
	if token != "" {
		r.Header.Set("Authorization", "Bearer "+token)
	}
	w := httptest.NewRecorder()
	s.mux.ServeHTTP(w, r)
	var got map[string]any
	if w.Body.Len() > 0 {
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
			s.t.Fatalf("%s %s: %d, not JSON: %s", method, path, w.Code, w.Body)
		}
	}
	return w.Code, got
}

// must is call for a request that has to end with `status`.
func (s *site) must(status int, method, path, token string, body any) map[string]any {
	s.t.Helper()
	code, got := s.call(method, path, token, body)
	if code != status {
		s.t.Fatalf("%s %s: got %d %v, want %d", method, path, code, got, status)
	}
	return got
}

func (s *site) account() (code, token string) {
	s.t.Helper()
	got := s.must(201, "POST", "/api/account", "", nil)
	s.must(200, "GET", "/api/account", got["token"].(string), nil)
	return got["code"].(string), got["token"].(string)
}

// declared is an account that may publish.
func (s *site) declared() (code, token string) {
	s.t.Helper()
	code, token = s.account()
	id, err := s.store.Account(token)
	if err == nil {
		err = s.store.Declare(id)
	}
	if err != nil {
		s.t.Fatal(err)
	}
	return code, token
}

func (s *site) names(path, token string) string {
	s.t.Helper()
	var names []string
	for _, it := range s.must(200, "GET", path, token, nil)["items"].([]any) {
		names = append(names, it.(map[string]any)["name"].(string))
	}
	return strings.Join(names, ",")
}

type object = map[string]any

var voice = base64.StdEncoding.EncodeToString(make([]byte, 128))

func project(name string, tags ...string) object {
	return object{"name": name, "author": "Ann", "tags": tags, "doc": object{
		"kind": "openpatches.project", "schemaVersion": 3, "project": object{
			"name": name, "bpm": 120, "sections": []any{object{"name": "A"}, object{"name": "B"}},
			"tracks": []any{object{"name": "Bass", "voiceData": voice}, object{"name": "bare"}, object{"name": "Kit", "engine": "percussion"}},
			"jobs":   object{"job_1": object{"name": "my secret recording.wav"}},
		},
	}}
}

func patch(name string, tags ...string) object {
	return object{"name": name, "tags": tags, "doc": object{
		"kind": "openpatches.patch", "schemaVersion": 1, "patch": object{"name": name, "voice_data": voice},
	}}
}

func TestPublishFindFetchDelete(t *testing.T) {
	s := newSite(t)
	_, ann := s.declared()
	_, bob := s.declared()

	item := s.must(201, "POST", "/api/shared", ann, project("Night  Drive", "Synthwave", "slow"))
	if item["name"] != "Night Drive" || item["kind"] != "project" {
		t.Errorf("published as %v", item)
	}
	if got, _ := json.Marshal(item["summary"]); string(got) != `{"bpm":120,"sections":2,"tracks":["Bass","Kit"]}` {
		t.Errorf("summary: %s", got)
	}
	s.must(201, "POST", "/api/shared", bob, patch("Glass ÉTUDE", "bell", "SLOW"))
	s.must(201, "POST", "/api/shared", bob, patch("100% wood_", "marimba"))

	for path, want := range map[string]string{
		"/api/shared?q=night":            "Night Drive",
		"/api/shared?q=drive+synth":      "Night Drive", // name and tag
		"/api/shared?q=ann":              "Night Drive", // author
		"/api/shared?q=%C3%A9tude":       "Glass ÉTUDE", // any case, accents too
		"/api/shared?q=0%25":             "100% wood_",  // no wildcards
		"/api/shared?q=_":                "100% wood_",
		"/api/shared?q=drive+bell":       "",
		"/api/shared?tag=bell&tag=slow":  "Glass ÉTUDE",
		"/api/shared?tag=SYNTHWAVE":      "Night Drive",
		"/api/shared?tag=synth":          "", // whole tags only
		"/api/shared?kind=project":       "Night Drive",
		"/api/shared?q=%27%3BDROP+TABLE": "",
	} {
		if got := s.names(path, ""); got != want {
			t.Errorf("%s: got %q, want %q", path, got, want)
		}
	}
	if got := s.names("/api/shared?mine=1", ann); got != "Night Drive" {
		t.Errorf("Ann's own: %q", got)
	}
	s.must(401, "GET", "/api/shared?mine=1", "", nil)

	tags := s.must(200, "GET", "/api/shared/tags", "", nil)["tags"].([]any)
	if first := tags[0].(object); !strings.EqualFold(first["tag"].(string), "slow") || first["count"] != 2.0 {
		t.Errorf("most used tag: %v", first)
	}

	at := "/api/shared/" + item["id"].(string)
	doc := s.must(200, "GET", at, "", nil)
	if text := fmt.Sprint(doc); strings.Contains(text, "secret") || !strings.Contains(text, "Bass") {
		t.Errorf("document: %s", text)
	}

	// Only the owner changes or removes it.
	s.must(401, "DELETE", at, "", nil)
	s.must(404, "DELETE", at, bob, nil)
	s.must(404, "PUT", at, bob, project("Mine now"))
	s.must(404, "PUT", at, ann, patch("a patch over a project"))
	changed := s.must(200, "PUT", at, ann, project("Day Drive", "fast"))
	if changed["id"] != item["id"] || changed["created"] != item["created"] {
		t.Errorf("a new version changed more than it should: %v", changed)
	}
	if got := s.names("/api/shared?q=night", ""); got != "" {
		t.Errorf("found by its old name: %q", got)
	}
	if got := s.names("/api/shared?tag=fast", ""); got != "Day Drive" {
		t.Errorf("by its new tag: %q", got)
	}
	s.must(204, "DELETE", at, ann, nil)
	s.must(404, "GET", at, "", nil)
	var left int
	if err := s.store.db.QueryRow("SELECT (SELECT COUNT(*) FROM documents) + (SELECT COUNT(*) FROM shared_tags WHERE shared_id = ?)", item["id"]).Scan(&left); err != nil || left != 2 {
		t.Errorf("left behind: %d, %v", left, err)
	}
}

func TestRefusals(t *testing.T) {
	s := newSite(t)
	_, token := s.declared()
	s.must(401, "POST", "/api/shared", "", project("x"))
	s.must(401, "POST", "/api/shared", "made-up", project("x"))
	with := func(change func(doc object)) object {
		p := project("x")
		change(p["doc"].(object))
		return p
	}
	for name, body := range map[string]any{
		"no name":      project(" \n\u202e "),
		"no document":  object{"name": "x"},
		"null":         object{"name": "x", "doc": nil},
		"a list":       object{"name": "x", "doc": []int{1}},
		"another kind": with(func(d object) { d["kind"] = "page" }),
		"no version":   with(func(d object) { delete(d, "schemaVersion") }),
		"no project":   with(func(d object) { d["project"] = nil }),
		"odd tracks":   with(func(d object) { d["project"].(object)["tracks"] = "none" }),
		"silent":       with(func(d object) { d["project"].(object)["tracks"] = []any{object{"name": "bare"}} }),
		"short patch":  object{"name": "x", "doc": object{"kind": "openpatches.patch", "schemaVersion": 1, "patch": object{"voice_data": "AAAA"}}},
		"not JSON":     "x",
	} {
		if code, got := s.call("POST", "/api/shared", token, body); code != 400 || got["error"] == "" {
			t.Errorf("%s: %d %v", name, code, got)
		}
	}
	s.must(413, "POST", "/api/shared", token, object{"name": strings.Repeat("x", maxBody)})
	if got := s.names("/api/shared", ""); got != "" {
		t.Errorf("stored after all: %q", got)
	}
}

func TestLogin(t *testing.T) {
	s := newSite(t)
	code, first := s.declared()
	s.must(201, "POST", "/api/shared", first, patch("Bell"))

	// Another browser, typed sloppily.
	typed := "  " + strings.ToUpper(strings.ReplaceAll(code, " ", " - ")) + "."
	second := s.must(200, "POST", "/api/login", "", object{"code": typed})["token"].(string)
	if got := s.names("/api/shared?mine=1", second); got != "Bell" {
		t.Errorf("after logging in: %q", got)
	}
	s.must(204, "POST", "/api/logout", second, nil)
	s.must(401, "GET", "/api/shared?mine=1", second, nil)
	s.must(200, "GET", "/api/shared?mine=1", first, nil)

	s.must(400, "POST", "/api/login", "", object{"code": "abandon ability"})
	if got := s.must(400, "POST", "/api/login", "", object{"code": strings.Replace(code, " ", " zzz ", 1)}); !strings.Contains(got["error"].(string), "zzz") {
		t.Errorf("the wrong word is not named: %v", got)
	}
	s.must(401, "POST", "/api/login", "", object{"code": "zoo zoo zoo zoo zoo zoo"})
	for i := 0; ; i++ {
		status, _ := s.call("POST", "/api/login", "", object{"code": "zoo zoo zoo zoo zoo zoo"})
		if status == 429 {
			break
		}
		if i > 10 {
			t.Fatal("codes can be tried without end")
		}
	}

	// A session nobody uses for a year ends; one in use does not.
	now := time.Now()
	s.store.now = func() time.Time { return now }
	for range 3 {
		now = now.Add(300 * 24 * time.Hour)
		s.must(200, "GET", "/api/shared?mine=1", first, nil)
	}
	now = now.Add(366 * 24 * time.Hour)
	s.must(401, "GET", "/api/shared?mine=1", first, nil)
}

// The first thing shared needs the declaration, and it is remembered.
func TestDeclaration(t *testing.T) {
	s := newSite(t)
	_, token := s.account()
	s.must(403, "POST", "/api/shared", token, patch("Bell"))
	if got := s.must(200, "GET", "/api/account", token, nil); got["declared"] != false {
		t.Errorf("before: %v", got)
	}
	bad := project("x")
	bad["declare"], bad["doc"] = true, nil
	s.must(400, "POST", "/api/shared", token, bad)
	s.must(403, "POST", "/api/shared", token, patch("Bell")) // refused: nothing was declared

	first := patch("Bell")
	first["declare"] = true
	s.must(201, "POST", "/api/shared", token, first)
	s.must(201, "POST", "/api/shared", token, patch("Gong"))
	if got := s.must(200, "GET", "/api/account", token, nil); got["declared"] != true {
		t.Errorf("after: %v", got)
	}
	s.must(401, "GET", "/api/account", "", nil)
}

// Neither codes nor tokens may be readable in the files.
func TestNoSecretsOnDisk(t *testing.T) {
	s := newSite(t)
	code, token := s.account()
	var path string
	var seq int
	var name string
	if err := s.store.db.QueryRow("PRAGMA database_list").Scan(&seq, &name, &path); err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(path + "*")
	if err != nil || len(files) == 0 {
		t.Fatal(files, err)
	}
	found := false
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		found = found || bytes.Contains(data, []byte("code_hash"))
		if bytes.Contains(data, []byte(token)) || bytes.Contains(data, []byte(code)) {
			t.Errorf("%s holds a secret in the clear", f)
		}
	}
	if !found {
		t.Error("looked at the wrong files")
	}
}

func TestReopenKeepsEverything(t *testing.T) {
	path := filepath.Join(t.TempDir(), "share.db")
	store, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	code, _, err := store.CreateAccount()
	if err != nil {
		t.Fatal(err)
	}
	store.Close()
	if store, err = Open(path); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Login(code); err != nil {
		t.Error(err)
	}
	if _, err := store.db.Exec("PRAGMA user_version = 99"); err != nil {
		t.Fatal(err)
	}
	store.Close()
	if _, err := Open(path); err == nil {
		t.Error("opened a database of a newer server")
	}
}

func TestLimits(t *testing.T) {
	s := newSite(t)
	_, token := s.declared()
	id, err := s.store.Account(token)
	if err != nil {
		t.Fatal(err)
	}
	item := Item{Kind: KindPatch, Name: "p", Summary: []byte("{}")}
	for i := range maxPerAccount {
		if _, err := s.store.Publish(id, "", item, []byte("{}")); err != nil {
			t.Fatal(i, err)
		}
	}
	if _, err := s.store.Publish(id, "", item, []byte("{}")); !errors.Is(err, ErrFull) {
		t.Errorf("one more than allowed: %v", err)
	}

	page := s.must(200, "GET", "/api/shared", "", nil)
	if n := len(page["items"].([]any)); n != pageSize || page["more"] != true {
		t.Errorf("first page: %d items, more %v", n, page["more"])
	}
	last := s.must(200, "GET", "/api/shared?limit=100&offset=190", "", nil)
	if n := len(last["items"].([]any)); n != 10 || last["more"] != false {
		t.Errorf("last page: %d items, more %v", n, last["more"])
	}
}

func TestClientKey(t *testing.T) {
	for _, c := range []struct{ remote, via, want string }{
		{"203.0.113.5:1", "", "203.0.113.5"},
		{"203.0.113.5:1", "1.2.3.4", "203.0.113.5"}, // not our proxy: not believed
		{"172.18.0.3:1", "1.2.3.4, 198.51.100.7", "198.51.100.7"},
		{"172.18.0.3:1", "nonsense", "172.18.0.3"},
		{"[2001:db8:1:2:3::4]:1", "", "2001:db8:1:2::/64"},
	} {
		r := httptest.NewRequest("GET", "/", nil)
		r.RemoteAddr = c.remote
		if c.via != "" {
			r.Header.Set("X-Forwarded-For", c.via)
		}
		if got := clientKey(r); got != c.want {
			t.Errorf("%s via %q: got %s, want %s", c.remote, c.via, got, c.want)
		}
	}
}

func TestLimiter(t *testing.T) {
	now := time.Unix(0, 0)
	l := newLimiter(2, time.Minute)
	l.now = func() time.Time { return now }
	got := []bool{l.allow("a"), l.allow("a"), l.allow("a"), l.allow("b")}
	now = now.Add(31 * time.Second)
	got = append(got, l.allow("a"), l.allow("a"))
	if want := "[true true false true true false]"; fmt.Sprint(got) != want {
		t.Errorf("got %v, want %s", got, want)
	}
}

// Many at once: nothing is lost and nobody gets "database is locked".
func TestConcurrentUse(t *testing.T) {
	s := newSite(t)
	_, token := s.declared()
	id, err := s.store.Account(token)
	if err != nil {
		t.Fatal(err)
	}
	errs := make(chan error)
	for w := range 8 {
		go func() {
			var err error
			for i := range 10 {
				_, e := s.store.Publish(id, "", Item{Kind: KindPatch, Name: fmt.Sprint(w, i), Tags: []string{"t"}, Summary: []byte("{}")}, []byte("{}"))
				_, _, e2 := s.store.List(Query{Text: "1", Limit: 10})
				err = errors.Join(err, e, e2)
			}
			errs <- err
		}()
	}
	for range 8 {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
	if tags, err := s.store.Tags(1); err != nil || tags[0].Count != 80 {
		t.Errorf("stored %v, %v", tags, err)
	}
}
