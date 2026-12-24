package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/kompadre/fmguessr/pkg/match"
)

const (
	targetDur = 2 * time.Second

	// Patches whose mel spectrograms are this close count as one family. At this distance the
	// codebook falls into about 1870 families, the largest with 15 members.
	familyDistance = 0.005
	familyNote     = 48

	patchesPerSplit = 20 // half clean, half rough
)

// Target is one sound to match.
type Target struct {
	ID    string `json:"id"`
	Split string `json:"split"` // dev, or test: locked, only for final claims
	Tier  string `json:"tier"`  // patch, rough, real
	Class string `json:"class"`
	WAV   string `json:"wav"`
	Note  int    `json:"note,omitempty"` // true note, for rendered targets
}

type realSound struct {
	Split string `json:"split"`
	Class string `json:"class"`
	Path  string `json:"path"`
}

// heldOut is one family kept out of the codebook, and the member used as a target.
type heldOut struct {
	Split   string   `json:"split"`
	Tier    string   `json:"tier"`
	Name    string   `json:"name"`
	Note    int      `json:"note"`
	Cents   float64  `json:"cents,omitempty"`
	Patch   string   `json:"patch"`   // hash of the target patch
	Members []string `json:"members"` // hashes of every patch in the family
}

func patchHash(c *match.Candidate) string {
	sum := sha256.Sum256(c.Encode())
	return hex.EncodeToString(sum[:8])
}

func prepare(args []string) error {
	fs := flag.NewFlagSet("prepare", flag.ExitOnError)
	codebook := fs.String("codebook", "dx7_codebook.bin", "full codebook")
	resplit := fs.Bool("resplit", false, "choose the held-out patches again (invalidates earlier results)")
	fs.Parse(args)

	cb, err := match.LoadCodebook(*codebook)
	if err != nil {
		return fmt.Errorf("load codebook: %w", err)
	}
	splitPath := filepath.Join(benchDir, "split.json")
	var held []heldOut
	if err := readJSON(splitPath, &held); *resplit || errors.Is(err, os.ErrNotExist) {
		held = chooseHeldOut(cb)
		if err := writeJSON(splitPath, held); err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(workDir, "targets"), 0755); err != nil {
		return err
	}

	excluded := make(map[string]bool)
	for _, h := range held {
		for _, m := range h.Members {
			excluded[m] = true
		}
	}
	byHash := make(map[string]*match.Candidate)
	reduced := &match.Codebook{}
	for _, e := range cb.Entries {
		h := patchHash(e.Candidate)
		byHash[h] = e.Candidate
		if !excluded[h] {
			reduced.Entries = append(reduced.Entries, e)
		}
	}
	timbre := &match.TimbreCodebook{}
	timbre.BackfillFromCodebook(reduced, familyNote, time.Second)
	if err := reduced.Save(filepath.Join(workDir, "codebook.bin")); err != nil {
		return fmt.Errorf("save codebook: %w", err)
	}
	if err := timbre.Save(filepath.Join(workDir, "codebook_timbre.bin")); err != nil {
		return fmt.Errorf("save timbre codebook: %w", err)
	}

	var targets []Target
	for i, h := range held {
		c, ok := byHash[h.Patch]
		if !ok {
			return fmt.Errorf("held-out patch %q is not in %s; rerun with -resplit", h.Name, *codebook)
		}
		audio := match.TrimOrPad(match.RenderCandidateWithGate(c, uint8(h.Note), targetDur*3/4, targetDur), int(targetDur.Seconds()*match.RenderSampleRate))
		if h.Tier == "rough" {
			audio = roughen(audio, h.Cents, rand.New(rand.NewSource(int64(i)+1)))
		}
		t := Target{ID: fmt.Sprintf("%s-%s-%s", h.Tier, h.Patch[:6], slug(h.Name)), Split: h.Split, Tier: h.Tier, Class: "patch", Note: h.Note}
		t.WAV = filepath.Join(workDir, "targets", t.ID+".wav")
		if err := match.SaveWav(t.WAV, audio, match.RenderSampleRate); err != nil {
			return fmt.Errorf("save target: %w", err)
		}
		targets = append(targets, t)
	}

	var real []realSound
	if err := readJSON(filepath.Join(benchDir, "real.json"), &real); err != nil {
		return err
	}
	for _, r := range real {
		base := strings.TrimSuffix(filepath.Base(r.Path), filepath.Ext(r.Path))
		t := Target{ID: "real-" + r.Class + "-" + slug(base), Split: r.Split, Tier: "real", Class: r.Class}
		t.WAV = filepath.Join(workDir, "targets", t.ID+".wav")
		out, err := exec.Command("ffmpeg", "-v", "error", "-y", "-nostdin", "-i", r.Path, "-t", "6", "-ac", "1", "-c:a", "pcm_s16le", t.WAV).CombinedOutput()
		if err != nil {
			return fmt.Errorf("convert %s: %w: %s", r.Path, err, out)
		}
		targets = append(targets, t)
	}
	if err := writeJSON(filepath.Join(workDir, "targets.json"), targets); err != nil {
		return err
	}
	fmt.Printf("Codebook without held-out families: %d of %d patches\n%d targets in %s\n",
		len(reduced.Entries), len(cb.Entries), len(targets), workDir)
	return nil
}

// chooseHeldOut groups the codebook into families by sound and picks some to keep out of it.
func chooseHeldOut(cb *match.Codebook) []heldOut {
	n := len(cb.Entries)
	mels := make([][]float64, n) // unit length; nil = silent
	parallel(n, func(i int) {
		audio := match.RenderCandidate(cb.Entries[i].Candidate, familyNote, 1500*time.Millisecond)
		if match.CalcRMS(audio) < 1e-3 {
			return
		}
		mel := match.ComputeTargetMel(match.NormalizeRMS(audio), match.RenderSampleRate)
		for k := range mel.Flat {
			mel.Flat[k] /= mel.Norm
		}
		mels[i] = mel.Flat
	})
	near := make([][]int, n)
	parallel(n, func(i int) {
		for j := i + 1; j < n && mels[i] != nil; j++ {
			if mels[j] == nil {
				continue
			}
			dot := 0.0
			for k, v := range mels[i] {
				dot += v * mels[j][k]
			}
			if 1-dot < familyDistance {
				near[i] = append(near[i], j)
			}
		}
	})
	root := make([]int, n)
	for i := range root {
		root[i] = i
	}
	find := func(x int) int {
		for root[x] != x {
			root[x] = root[root[x]]
			x = root[x]
		}
		return x
	}
	for i, js := range near {
		for _, j := range js {
			root[find(j)] = find(i)
		}
	}
	members := make(map[int][]int)
	for i := range root {
		members[find(i)] = append(members[find(i)], i)
	}

	rng := rand.New(rand.NewSource(2026))
	var held []heldOut
	taken := make(map[int]bool)
	for _, i := range rng.Perm(n) {
		if len(held) == 2*patchesPerSplit {
			break
		}
		if mels[i] == nil || taken[find(i)] {
			continue
		}
		note := 36 + rng.Intn(49)
		// Some patches are all but silent away from the middle of the keyboard.
		if match.CalcRMS(match.RenderCandidate(cb.Entries[i].Candidate, uint8(note), time.Second)) < 5e-3 {
			continue
		}
		taken[find(i)] = true
		h := heldOut{Split: "dev", Tier: "patch", Name: cb.Entries[i].Name, Note: note, Patch: patchHash(cb.Entries[i].Candidate)}
		if len(held) >= patchesPerSplit {
			h.Split = "test"
		}
		if len(held)%2 == 1 {
			h.Tier = "rough"
			h.Cents = math.Round(rng.Float64()*100 - 50)
		}
		for _, m := range members[find(i)] {
			h.Members = append(h.Members, patchHash(cb.Entries[m].Candidate))
		}
		held = append(held, h)
	}
	return held
}

// roughen makes a clean render sound like a recording: detuned, with a spectral tilt, a small
// room and background noise.
func roughen(audio []float64, cents float64, rng *rand.Rand) []float64 {
	audio = match.TrimOrPad(match.Retune(audio, cents), len(audio))

	// One-pole low-pass mixed in or out: up to about +-6 dB between lows and highs.
	tilt := rng.Float64()*2 - 1
	low, a := 0.0, 1-math.Exp(-2*math.Pi*1000/match.RenderSampleRate)
	for i, v := range audio {
		low += a * (v - low)
		audio[i] = low*(1+0.5*tilt) + (v-low)*(1-0.5*tilt)
	}

	// Room: sparse decaying echoes over 0.3 s, about 12 dB below the direct sound in total.
	const taps = 60
	dry := append([]float64(nil), audio...)
	for k := 0; k < taps; k++ {
		at := rng.Float64() * 0.3
		gain := rng.NormFloat64() * 0.25 / math.Sqrt(taps) * 2 * math.Exp(-at/0.1)
		for i := int(at*match.RenderSampleRate) + 200; i < len(audio); i++ {
			audio[i] += gain * dry[i-int(at*match.RenderSampleRate)-200]
		}
	}

	noise := match.CalcRMS(audio) * math.Pow(10, -35.0/20)
	for i := range audio {
		audio[i] += noise * rng.NormFloat64()
	}
	peak := 0.0
	for _, v := range audio {
		peak = math.Max(peak, math.Abs(v))
	}
	if peak > 0.99 {
		for i := range audio {
			audio[i] *= 0.99 / peak
		}
	}
	return audio
}

func slug(s string) string {
	s = strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '#':
			return r
		}
		return '_'
	}, s)
	if len(s) > 24 {
		s = s[:24]
	}
	return strings.Trim(s, "_")
}

func readJSON(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("parse %s: %w", path, err)
	}
	return nil
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0644)
}

func parallel(n int, fn func(i int)) {
	var wg sync.WaitGroup
	next := make(chan int)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				fn(i)
			}
		}()
	}
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	wg.Wait()
}
