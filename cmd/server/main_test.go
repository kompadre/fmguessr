package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/kompadre/fmguessr/pkg/exports"
	"github.com/kompadre/fmguessr/pkg/limit"
)

// testServer has no worker: what is queued stays there.
func testServer(t *testing.T) *Server {
	dir := t.TempDir()
	folder, err := exports.Open(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	return &Server{jobs: map[string]*Job{}, jobQueue: make(chan *Job, 5), cfg: ServerConfig{MaxQueue: 5}, exportDir: dir, exports: folder}
}

func wavFile(rate uint32) []byte {
	var b bytes.Buffer
	const n = 8000
	b.WriteString("RIFF")
	binary.Write(&b, binary.LittleEndian, uint32(36+2*n))
	b.WriteString("WAVEfmt ")
	binary.Write(&b, binary.LittleEndian, struct {
		Size             uint32
		Format, Channels uint16
		Rate, Bytes      uint32
		Block, Bits      uint16
	}{16, 1, 1, rate, 2 * rate, 2, 16})
	b.WriteString("data")
	binary.Write(&b, binary.LittleEndian, uint32(2*n))
	for i := range n {
		binary.Write(&b, binary.LittleEndian, int16(9000*math.Sin(float64(i)*0.06)))
	}
	return b.Bytes()
}

func upload(h http.HandlerFunc, from string, file []byte) *httptest.ResponseRecorder {
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	part, _ := form.CreateFormFile("file", "a.wav")
	part.Write(file)
	form.Close()
	r := httptest.NewRequest("POST", "/", &body)
	r.RemoteAddr = from
	r.Header.Set("Content-Type", form.FormDataContentType())
	w := httptest.NewRecorder()
	h(w, r)
	return w
}

func TestPlayHasALongestNote(t *testing.T) {
	s := testServer(t)
	for ms, want := range map[string]time.Duration{"0": 3 * time.Second, "1000": time.Second, "30000": maxPlay, "9000000000000": maxPlay} {
		body := `{"note": 60, "duration_ms": ` + ms + `, "voice_data": "` + base64.StdEncoding.EncodeToString(make([]byte, 128)) + `"}`
		w := httptest.NewRecorder()
		s.handlePlay(w, httptest.NewRequest("POST", "/api/play", strings.NewReader(body)))
		var got struct {
			WavURL string `json:"wav_url"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || w.Code != 200 {
			t.Fatalf("%s ms: %d %s", ms, w.Code, w.Body)
		}
		info, err := os.Stat(filepath.Join(s.exportDir, strings.TrimPrefix(got.WavURL, "/exports/")))
		if err != nil {
			t.Fatal(err)
		}
		if length := time.Duration(float64(info.Size()-44) / 2 / 44100 * float64(time.Second)); length < want || length > want+300*time.Millisecond /* the renderer adds a tail */ {
			t.Errorf("%s ms: a file of %v, want %v", ms, length, want)
		}
	}
}

func TestFalseSampleRates(t *testing.T) {
	s := testServer(t)
	for _, rate := range []uint32{0, 1, 50, 3999, 384001, 4_000_000_000} {
		if w := upload(s.handleProbe, "203.0.113.5:1", wavFile(rate)); w.Code != 400 {
			t.Errorf("probe at %d Hz: %d", rate, w.Code)
		}
		if w := upload(s.handleMatch, "203.0.113.5:1", wavFile(rate)); w.Code != 400 {
			t.Errorf("match at %d Hz: %d", rate, w.Code)
		}
	}
	if w := upload(s.handleProbe, "203.0.113.5:1", wavFile(8000)); w.Code != 200 {
		t.Errorf("probe at 8000 Hz: %d %s", w.Code, w.Body)
	}
}

func TestUnfinishedMatches(t *testing.T) {
	s := testServer(t)
	match := func(from string, want int) {
		t.Helper()
		if w := upload(s.handleMatch, from, wavFile(44100)); w.Code != want {
			t.Errorf("%s: %d %s, want %d", from, w.Code, w.Body, want)
		}
	}
	match("203.0.113.5:1", 202)
	match("203.0.113.5:2", 202)
	match("203.0.113.5:3", 429)
	match("198.51.100.7:1", 202) // Somebody else
	s.failJob(<-s.jobQueue, "x") // One is done
	match("203.0.113.5:4", 202)
	match("203.0.113.5:5", 429)
	for _, job := range s.jobs {
		if !job.unfinished() && (job.client != "" || job.audioSamples != nil) {
			t.Error("a finished job keeps the visitor or the sound")
		}
	}
}

func TestLimited(t *testing.T) {
	h := limited(limit.New(2, time.Hour), func(w http.ResponseWriter, r *http.Request) {})
	call := func(method, from string) int {
		r := httptest.NewRequest(method, "/", nil)
		r.RemoteAddr = "172.18.0.1:1" // The proxy
		r.Header.Set("X-Forwarded-For", from)
		w := httptest.NewRecorder()
		h(w, r)
		return w.Code
	}
	for i, c := range []struct {
		method, from string
		want         int
	}{{"POST", "203.0.113.5", 200}, {"GET", "203.0.113.5", 200}, {"POST", "203.0.113.5", 200}, {"POST", "203.0.113.5", 429}, {"POST", "198.51.100.7", 200}} {
		if got := call(c.method, c.from); got != c.want {
			t.Errorf("call %d: %d, want %d", i, got, c.want)
		}
	}
}

func TestExportsAreNotListed(t *testing.T) {
	s := testServer(t)
	dir, err := s.exports.Make("job_1_1")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "match_1.wav"), []byte("sound"), 0644); err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/exports/", s.handleExports)
	site := httptest.NewServer(mux)
	defer site.Close()
	for path, want := range map[string]int{
		"/exports/job_1_1/match_1.wav": 200,
		"/exports/":                    404,
		"/exports":                     404,
		"/exports//":                   404,
		"/exports/.":                   404,
		"/exports/index.html":          404,
		"/exports/job_1_1":             404,
		"/exports/job_1_1/":            404,
		"/exports/job_1_1%2f":          404,
		"/exports/job_1_1/index.html":  404,
	} {
		resp, err := http.Get(site.URL + path) // follows redirects
		if err != nil {
			t.Fatal(err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != want || want == 404 && strings.Contains(string(body), "job_1_1") {
			t.Errorf("%s: %d %s, want %d", path, resp.StatusCode, body, want)
		}
	}
}
