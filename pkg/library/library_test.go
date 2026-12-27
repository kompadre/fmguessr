package library

import (
	"encoding/base64"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/kompadre/fmguessr/pkg/voice"
)

func named(name string, tags ...string) Voice {
	v := Voice{Name: name, Tags: tags}
	copy(v.Data[118:], name)
	return v
}

func nothing() (map[string]bool, error) { return nil, nil }

func ask(t *testing.T, l *Library, query string) (names string, more bool, first []byte) {
	t.Helper()
	w := httptest.NewRecorder()
	l.ServeHTTP(w, httptest.NewRequest("GET", "/api/codebook?"+query, nil))
	var got struct {
		Items []struct {
			Kind, Name string
			VoiceData  string `json:"voice_data"`
		}
		More bool
	}
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || w.Code != 200 {
		t.Fatalf("%s: %d, %v: %s", query, w.Code, err, w.Body)
	}
	for i, it := range got.Items {
		data, err := base64.StdEncoding.DecodeString(it.VoiceData)
		if err != nil || len(data) != 128 || it.Kind != "patch" {
			t.Errorf("%s: %d bytes, %v", it.Name, len(data), err)
		}
		if i == 0 {
			first = data
		}
		names += it.Name + ","
	}
	return names, got.More, first
}

func TestFind(t *testing.T) {
	l := New([]Voice{named("Tub Bells", "bell"), named("E.PIANO 1", "piano", "bell"), named("bass"), named("PIANO 2", "piano")}, nothing)
	for query, want := range map[string]string{
		"":                                   "bass,E.PIANO 1,PIANO 2,Tub Bells,",
		"q=piano":                            "E.PIANO 1,PIANO 2,",
		"q=PIANO+bell":                       "E.PIANO 1,", // A name and a tag
		"q=2+pia":                            "PIANO 2,",
		"q=organ":                            "",
		"limit=2":                            "bass,E.PIANO 1,",
		"limit=2&offset=2":                   "PIANO 2,Tub Bells,",
		"offset=99":                          "",
		"limit=0":                            "bass,",
		"limit=x&offset=-1":                  "bass,E.PIANO 1,PIANO 2,Tub Bells,",
		"q=%25":                              "",
		"q=" + strings.Repeat("%C3%A9", 150): "",
	} {
		if got, _, _ := ask(t, l, query); got != want {
			t.Errorf("%s: %s, want %s", query, got, want)
		}
	}
	if _, more, _ := ask(t, l, "limit=3"); !more {
		t.Error("there are more than three")
	}
	if _, more, _ := ask(t, l, "limit=4"); more {
		t.Error("there are no more than four")
	}
}

func TestVoicesAreValidForADX7(t *testing.T) {
	v := named("X")
	for i := range v.Data[:118] {
		v.Data[i] = 0xFF
	}
	_, _, data := ask(t, New([]Voice{v}, nothing), "")
	for i, b := range data {
		if b > 127 {
			t.Fatalf("byte %d is %d", i, b)
		}
	}
	if data[11] != 0x0F || data[10] != 0x7F {
		t.Errorf("curves %x, depth %x", data[11], data[10])
	}
}

func TestBlockedVoicesAreLeftOut(t *testing.T) {
	a, b := named("A"), named("B")
	a.Data[0] = 1
	renamed := named("C")
	renamed.Data[0] = 1
	blocked := map[string]bool{}
	l := New([]Voice{a, b, renamed}, func() (map[string]bool, error) { return blocked, nil })
	if got, _, _ := ask(t, l, ""); got != "A,B,C," {
		t.Error(got)
	}
	blocked[voice.Key(a.Data)] = true // while it runs
	if got, more, _ := ask(t, l, "limit=1"); got != "B," || more {
		t.Error(got, more)
	}
}
