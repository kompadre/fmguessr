package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/kompadre/fmguessr/pkg/match"
)

// Variant is one pipeline configuration. Settings that change results belong here, because the
// log identifies a configuration by the hash of this struct.
type Variant struct {
	Name        string   `json:"name"`
	Steps       []string `json:"steps,omitempty"` // nil = all default steps
	Renders     int      `json:"renders"`
	Generations int      `json:"generations"`
	Population  int      `json:"population"`
	Codebook    string   `json:"codebook"` // content hashes
	Model       string   `json:"model"`
}

// Row is one line of the log: a pipeline step, or the exported result (Step "final").
type Row struct {
	Target  string   `json:"target"`
	Split   string   `json:"split"`
	Tier    string   `json:"tier"`
	Class   string   `json:"class"`
	Seed    int64    `json:"seed"`
	Variant string   `json:"variant"`
	Config  string   `json:"config"`
	Commit  string   `json:"commit"`
	Note    int      `json:"note"`
	Step    string   `json:"step"`
	Renders int      `json:"renders"`
	Millis  int64    `json:"ms"`
	Before  *float64 `json:"before,omitempty"` // search fitness; absent = nothing found yet
	After   *float64 `json:"after,omitempty"`
	Gate    float64  `json:"gate,omitempty"`    // seconds until the key is let go; absent = held
	Verdict *Verdict `json:"verdict,omitempty"` // absent if the step did not change the best patch
	Patch   string   `json:"patch,omitempty"`   // best patch so far, base64
	Info    string   `json:"info,omitempty"`    // what the step says about its result
	Error   string   `json:"error,omitempty"`
}

const finalStep = "final"

func run(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	out := fs.String("o", filepath.Join(benchDir, "results.jsonl"), "log to append to; finished runs in it are skipped")
	split := fs.String("split", "dev", "dev, or test: the locked set, only for final claims")
	smoke := fs.Bool("smoke", false, "only every fourth target")
	only := fs.String("targets", "", "comma-separated parts of target names: run only those")
	variants := fs.String("variants", "full,codebook", "comma-separated: full, codebook, random, no-<step>, only-<step>+<step>")
	seeds := fs.Int("seeds", 3, "runs per target and variant")
	renders := fs.Int("renders", 8000, "render budget per match")
	generations := fs.Int("generations", 200, "GA generations")
	population := fs.Int("population", 128, "GA population")
	clapModel := fs.String("clap-model", "clap_audio.onnx", "CLAP audio tower for the similarity judge (empty = skip)")
	fs.Parse(args)

	var targets []Target
	if err := readJSON(filepath.Join(workDir, "targets.json"), &targets); err != nil {
		return fmt.Errorf("%w (run \"bench prepare\" first)", err)
	}
	targets = slices.DeleteFunc(targets, func(t Target) bool { return t.Split != *split })
	if len(targets) == 0 {
		return fmt.Errorf("no targets in split %q", *split)
	}
	if *only != "" {
		targets = slices.DeleteFunc(targets, func(t Target) bool {
			return !slices.ContainsFunc(strings.Split(*only, ","), func(part string) bool { return strings.Contains(t.ID, part) })
		})
		if len(targets) == 0 {
			return fmt.Errorf("no target matches %q", *only)
		}
	}
	if *smoke {
		// Tiers alternate in the list; group them so that each one is sampled.
		slices.SortStableFunc(targets, func(a, b Target) int { return strings.Compare(a.Tier, b.Tier) })
		var some []Target
		for i := 0; i < len(targets); i += 4 {
			some = append(some, targets[i])
		}
		targets = some
	}

	codebook := filepath.Join(workDir, "codebook.bin")
	model := filepath.Join(workDir, "model_probe.onnx")
	base := Variant{Renders: *renders, Generations: *generations, Population: *population}
	var err error
	if base.Codebook, err = fileHash(codebook); err != nil {
		return err
	}
	if base.Model, err = fileHash(model); err != nil {
		return fmt.Errorf("%w (run bench/train_predictor.sh first)", err)
	}
	var configs []Variant
	for _, name := range strings.Split(*variants, ",") {
		v, err := parseVariant(name, base)
		if err != nil {
			return err
		}
		configs = append(configs, v)
	}

	j := &judge{}
	if *clapModel != "" {
		if j.clap, err = match.NewClapTagger(*clapModel); err != nil {
			return fmt.Errorf("load CLAP judge: %w", err)
		}
	}
	done, err := finishedRuns(*out)
	if err != nil {
		return err
	}
	log, err := os.OpenFile(*out, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	defer log.Close()

	commit := gitCommit()
	total, n := len(targets)*len(configs)**seeds, 0
	// Seeds outermost, so an interrupted run still covers every target and variant evenly.
	for seed := int64(1); seed <= int64(*seeds); seed++ {
		for _, t := range targets {
			p, err := loadTarget(t.WAV, t.Note)
			if err != nil {
				return fmt.Errorf("load %s: %w", t.ID, err)
			}
			for _, v := range configs {
				n++
				if done[runKey(t.ID, seed, configHash(v))] {
					continue
				}
				base := Row{Target: t.ID, Split: t.Split, Tier: t.Tier, Class: t.Class, Seed: seed,
					Variant: v.Name, Config: configHash(v), Commit: commit, Note: p.note}
				rows, err := runOne(base, p, v, j, codebook, model)
				if err != nil {
					return fmt.Errorf("%s: %w", t.ID, err)
				}
				// All rows of a run in one write: an interrupted run leaves nothing behind.
				var lines []byte
				for _, r := range rows {
					line, err := json.Marshal(r)
					if err != nil {
						return fmt.Errorf("encode %s: %w", t.ID, err)
					}
					lines = append(append(lines, line...), '\n')
				}
				if _, err := log.Write(lines); err != nil {
					return err
				}
				final := rows[len(rows)-1]
				fmt.Printf("[%d/%d] %-42s %-12s seed %d  %5d renders %5.1fs  fitness %.4f  spectrum %.3f\n",
					n, total, t.ID, v.Name, seed, final.Renders, float64(final.Millis)/1000, *final.After, final.Verdict.Spectrum)
			}
		}
	}
	return nil
}

func runOne(base Row, p *prepared, v Variant, j *judge, codebook, model string) ([]Row, error) {
	cfg := match.DefaultConfig()
	cfg.RenderDur = targetDur
	cfg.MIDINote = uint8(p.note)
	cfg.NoteFreq = 440 * math.Pow(2, float64(p.note-69)/12)
	cfg.DetuneCents = p.cents
	cfg.CodebookPath, cfg.ModelPath = codebook, model
	cfg.GA.Generations, cfg.GA.Population = v.Generations, v.Population
	cfg.MaxRenders, cfg.Seed, cfg.Steps = v.Renders, base.Seed, v.Steps

	var steps []match.StepReport
	cfg.OnStep = func(s match.StepReport) { steps = append(steps, s) }
	start := time.Now()
	result := match.Run(p.audio, p.features, cfg)
	elapsed := time.Since(start)
	if result.Best == nil {
		return nil, errors.New("no result")
	}

	// Judging happens after the clock has stopped.
	var rows []Row
	lastPatch := ""
	for _, s := range steps {
		r := base
		r.Step, r.Renders, r.Millis = s.Name, s.Renders, s.Elapsed.Milliseconds()
		r.Before, r.After, r.Gate = finite(s.Before), finite(s.After), s.Gate.Seconds()
		r.Info = s.Note
		if s.Err != nil {
			r.Error = s.Err.Error()
		}
		if r.After != nil {
			patch := base64.StdEncoding.EncodeToString(s.Best.Encode())
			if patch != lastPatch {
				verdict, err := j.verdict(p, &s.Best, s.Gate)
				if err != nil {
					return nil, err
				}
				r.Verdict, r.Patch, lastPatch = &verdict, patch, patch
			}
		}
		rows = append(rows, r)
	}
	verdict, err := j.verdict(p, result.Best, result.Gate)
	if err != nil {
		return nil, err
	}
	r := base
	r.Step, r.Renders, r.Millis = finalStep, result.Renders, elapsed.Milliseconds()
	r.After, r.Verdict, r.Gate = &result.BestDist, &verdict, result.Gate.Seconds()
	r.Patch = base64.StdEncoding.EncodeToString(result.Best.Encode())
	return append(rows, r), nil
}

var defaultSteps = []string{"CodebookSearch", "PairSearch", "Movement", "Isles"}

// otherSteps are off by default and run only in "only-" variants. The default was once
// only-CodebookSearch+PairSearch+Movement+NNPredict+NNRefine+GAStep+HillClimbStep.
var otherSteps = []string{"NNPredict", "NNRefine", "GAStep", "HillClimbStep"}

func parseVariant(name string, v Variant) (Variant, error) {
	v.Name = name
	switch {
	case name == "full":
		v.Steps = defaultSteps
		return v, nil
	case name == "random":
		v.Steps = []string{"RandomSearch"}
		return v, nil
	case name == "codebook":
		v.Steps = []string{"CodebookSearch"}
		return v, nil
	case strings.HasPrefix(name, "no-"):
		drop := strings.Split(strings.TrimPrefix(name, "no-"), "+")
		for _, s := range drop {
			if !slices.Contains(defaultSteps, s) {
				return v, fmt.Errorf("variant %q: no step %q (have %s)", name, s, strings.Join(defaultSteps, ", "))
			}
		}
		for _, s := range defaultSteps {
			if !slices.Contains(drop, s) {
				v.Steps = append(v.Steps, s)
			}
		}
		return v, nil
	case strings.HasPrefix(name, "only-"):
		v.Steps = strings.Split(strings.TrimPrefix(name, "only-"), "+")
		for _, s := range v.Steps {
			if known := append(slices.Clone(defaultSteps), otherSteps...); !slices.Contains(known, s) {
				return v, fmt.Errorf("variant %q: no step %q (have %s)", name, s, strings.Join(known, ", "))
			}
		}
		return v, nil
	}
	return v, fmt.Errorf("unknown variant %q", name)
}

// configHash identifies everything that shapes a result except target, seed and code.
func configHash(v Variant) string {
	v.Name = ""
	data, _ := json.Marshal(v)
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:6])
}

func runKey(target string, seed int64, config string) string {
	return fmt.Sprintf("%s|%d|%s", target, seed, config)
}

func finishedRuns(path string) (map[string]bool, error) {
	done := make(map[string]bool)
	rows, err := readRows(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	for _, r := range rows {
		if r.Step == finalStep {
			done[runKey(r.Target, r.Seed, r.Config)] = true
		}
	}
	return done, nil
}

func readRows(path string) ([]Row, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []Row
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for line := 1; sc.Scan(); line++ {
		var r Row
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return nil, fmt.Errorf("%s line %d: %w", path, line, err)
		}
		rows = append(rows, r)
	}
	return rows, sc.Err()
}

func finite(v float64) *float64 {
	if v >= math.MaxFloat64 || math.IsNaN(v) {
		return nil
	}
	return &v
}

func fileHash(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:6]), nil
}

func gitCommit() string {
	out, err := exec.Command("git", "rev-parse", "--short", "HEAD").Output()
	if err != nil {
		return "unknown"
	}
	commit := strings.TrimSpace(string(out))
	if dirty, _ := exec.Command("git", "status", "--porcelain", "-uno").Output(); len(dirty) > 0 {
		commit += "-dirty"
	}
	return commit
}
