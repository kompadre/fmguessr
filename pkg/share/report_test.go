package share

import (
	"strings"
	"testing"
	"time"

	"github.com/kompadre/fmguessr/pkg/limit"
)

func TestReport(t *testing.T) {
	s := newSite(t)
	s.store.Reserve("Kompadre")
	_, owner := s.declared()
	_, ann := s.declared()
	s.must(204, "PUT", "/api/account", owner, object{"alias": "kompadre"})
	at := "/api/report"
	open := func() any { return s.must(200, "GET", "/api/account", owner, nil)["reports"] }
	if n := open(); n != 0.0 {
		t.Errorf("%v reports at the start", n)
	}
	id := s.must(201, "POST", "/api/shared", ann, patchOf("Bells", sound(1, "", 24)))["id"].(string)

	code := s.must(201, "POST", at, "", object{"item": id, "text": "  This is mine.\r\n\r\n\r\n\r\nReally\x1b[2J\u202e it is.\n"})["code"].(string)
	if len(code) != 19 || strings.Count(code, "-") != 3 {
		t.Errorf("code %q", code)
	}
	s.must(201, "POST", at, ann, object{"text": "Hello"})
	if n := open(); n != 2.0 {
		t.Errorf("%v reports, want 2", n)
	}
	if got, there := s.must(200, "GET", "/api/account", ann, nil)["reports"]; there {
		t.Errorf("another account learns of %v reports", got)
	}

	s.must(400, "POST", at, "", object{"text": " \n "})
	s.must(400, "POST", at, "", object{"text": strings.Repeat("é", maxReport+1)})
	s.must(400, "POST", at, "", "nonsense")
	s.must(404, "POST", at, "", object{"text": "x", "item": "nonsense"})
	s.must(404, "POST", at+"/answer", "", object{"code": "nonsense"})
	s.must(404, "POST", at+"/answer", "", object{"code": ""})

	if out := s.operates("", "reports"); !strings.Contains(out, "This is mine. Really[2J it is.") || strings.Contains(out, "\x1b") {
		t.Error(out)
	}
	if out := s.operates("", "show", "1"); !strings.Contains(out, "This is mine.\n\nReally[2J it is.") || !strings.Contains(out, id) || strings.Contains(out, strings.ReplaceAll(code, "-", "")) {
		t.Error(out)
	}
	look := func(code string) object { return s.must(200, "POST", at+"/answer", "", object{"code": code}) }
	if got := look(code); got["answer"] != nil || got["closed"] != false || got["item"] != "Bells" {
		t.Errorf("before the answer: %v", got)
	}
	s.operates("", "answer", "1", "It is hidden now.\nSorry!")
	if got := look(" " + strings.ToLower(strings.ReplaceAll(code, "-", " "))); got["answer"] != "It is hidden now.\nSorry!" {
		t.Errorf("the answer: %v", got)
	}
	s.operates("", "close", "1")
	if n := open(); n != 1.0 {
		t.Errorf("%v reports, want 1", n)
	}
	for _, args := range [][]string{{"show", "9"}, {"answer", "9", "x"}, {"answer", "2"}, {"close", "1"}, {"close", "x"}} {
		if out, err := s.operator("", args...); err == nil {
			t.Errorf("%v worked: %s", args, out)
		}
	}

	// Closed ones go after a while, open ones stay.
	start := time.Now()
	for _, c := range []struct {
		later time.Duration
		left  int
	}{{keepClosed - time.Hour, 2}, {keepClosed + time.Hour, 1}} {
		s.store.now = func() time.Time { return start.Add(c.later) }
		if err := s.store.Tidy(); err != nil {
			t.Fatal(err)
		}
		if all, err := s.store.reports(); err != nil || len(all) != c.left {
			t.Errorf("after %v: %d reports, want %d (%v)", c.later, len(all), c.left, err)
		}
	}
	s.must(404, "POST", at+"/answer", "", object{"code": code})
}

func TestReportLimits(t *testing.T) {
	s := newSite(t)
	for i := range 6 {
		want := 201
		if i == 5 {
			want = 429
		}
		s.must(want, "POST", "/api/report", "", object{"text": "x"})
	}
	for range maxOpen - 5 {
		if _, err := s.store.Report("", "x"); err != nil {
			t.Fatal(err)
		}
	}
	s.api.reports = limit.New(5, time.Hour)
	s.must(503, "POST", "/api/report", "", object{"text": "x"})
	s.operates("", "close", "3")
	s.must(201, "POST", "/api/report", "", object{"text": "x"})
}
