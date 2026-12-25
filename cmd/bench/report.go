package main

import (
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"text/tabwriter"
)

// measures are the columns of the report. All are lower-is-better.
var measures = []struct {
	name string
	get  func(Row) *float64
}{
	{"fitness", func(r Row) *float64 { return r.After }},
	{"spectrum", func(r Row) *float64 { return &r.Verdict.Spectrum }},
	{"envelope", func(r Row) *float64 { return &r.Verdict.Envelope }},
	{"attack", func(r Row) *float64 { return &r.Verdict.Attack }},
	{"pitch", func(r Row) *float64 { return r.Verdict.PitchCents }},
	{"clap", func(r Row) *float64 { return r.Verdict.Clap }},
}

func report(args []string) error {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	in := fs.String("i", filepath.Join(benchDir, "results.jsonl"), "log to read")
	baseline := fs.String("baseline", "full", "variant the others are compared with")
	byClass := fs.Bool("by-class", false, "split the real sounds by class")
	fs.Parse(args)

	rows, err := readRows(*in)
	if err != nil {
		return err
	}
	if len(rows) == 0 {
		return errors.New("log is empty")
	}

	// Results are only comparable for the same code, budget, codebook and model.
	configs, commits := make(map[string]string), make(map[string]bool)
	var variants, groups []string
	byGroup := make(map[string][]Row)
	for _, r := range rows {
		if c, ok := configs[r.Variant]; ok && c != r.Config {
			return fmt.Errorf("variant %q was run with two configurations (%s and %s); use a separate log for each", r.Variant, c, r.Config)
		} else if !ok {
			configs[r.Variant] = r.Config
			variants = append(variants, r.Variant)
		}
		commits[r.Commit] = true
		g := r.Split + " / " + r.Tier
		if *byClass && r.Tier == "real" {
			g += " / " + r.Class
		}
		if byGroup[g] == nil {
			groups = append(groups, g)
		}
		byGroup[g] = append(byGroup[g], r)
	}
	if len(commits) > 1 {
		fmt.Printf("Warning: this log mixes %d code versions.\n", len(commits))
	}
	sort.Strings(groups)
	for _, g := range groups {
		reportGroup(g, byGroup[g], variants, *baseline)
	}
	return nil
}

func reportGroup(name string, rows []Row, variants []string, baseline string) {
	finals := make(map[string][]Row)
	targets := make(map[string]bool)
	for _, r := range rows {
		if r.Step == finalStep {
			finals[r.Variant] = append(finals[r.Variant], r)
			targets[r.Target] = true
		}
	}
	fmt.Printf("\n== %s: %d targets ==\n", name, len(targets))
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprint(w, "median\truns\trenders\tseconds")
	for _, m := range measures {
		fmt.Fprintf(w, "\t%s", m.name)
	}
	fmt.Fprintln(w)
	for _, v := range variants {
		if len(finals[v]) == 0 {
			continue
		}
		var renders, secs []float64
		for _, r := range finals[v] {
			renders = append(renders, float64(r.Renders))
			secs = append(secs, float64(r.Millis)/1000)
		}
		fmt.Fprintf(w, "%s\t%d\t%.0f\t%.1f", v, len(finals[v]), median(renders), median(secs))
		for _, m := range measures {
			fmt.Fprintf(w, "\t%s", num(median(slicesOf(perTarget(finals[v], m.get)))))
		}
		fmt.Fprintln(w)
	}
	w.Flush()

	if len(finals[baseline]) > 0 && len(finals) > 1 {
		fmt.Printf("\nmean change against %q, with 95%% interval (negative = better; * = interval excludes 0)\n", baseline)
		w = tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
		for _, v := range variants {
			if v == baseline || len(finals[v]) == 0 {
				continue
			}
			fmt.Fprint(w, v)
			for _, m := range measures {
				diffs := pairedDiffs(perTarget(finals[baseline], m.get), perTarget(finals[v], m.get))
				if len(diffs) == 0 {
					continue
				}
				lo, hi := bootstrap(diffs)
				star := ""
				if lo > 0 || hi < 0 {
					star = "*"
				}
				fmt.Fprintf(w, "\t%s %s [%s, %s]%s", m.name, num(mean(diffs)), num(lo), num(hi), star)
			}
			fmt.Fprintln(w)
		}
		w.Flush()
	}

	fmt.Println("\nsteps")
	w = tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "variant\tstep\trenders\tseconds\timproved\tfitness gain\tspectrum gain\tfailed")
	for _, v := range variants {
		reportSteps(w, v, rows)
	}
	w.Flush()
}

// reportSteps shows how often each step improved the best patch, and by how much when it did.
func reportSteps(w *tabwriter.Writer, variant string, rows []Row) {
	type tally struct {
		runs, improved, failed int
		renders, secs          float64
		fitness, spectrum      []float64
	}
	var order []string
	steps := make(map[string]*tally)
	var last *Verdict // verdict on the best patch so far in the current run
	run := ""
	for _, r := range rows {
		if r.Variant != variant || r.Step == finalStep {
			continue
		}
		if key := runKey(r.Target, r.Seed, r.Config); key != run {
			run, last = key, nil
		}
		t := steps[r.Step]
		if t == nil {
			t = &tally{}
			steps[r.Step] = t
			order = append(order, r.Step)
		}
		t.runs++
		t.renders += float64(r.Renders)
		t.secs += float64(r.Millis) / 1000
		if r.Error != "" {
			t.failed++
		}
		if r.Verdict != nil {
			t.improved++
			if r.Before != nil && last != nil {
				t.fitness = append(t.fitness, *r.Before-*r.After)
				t.spectrum = append(t.spectrum, last.Spectrum-r.Verdict.Spectrum)
			}
			last = r.Verdict
		}
	}
	for _, s := range order {
		t := steps[s]
		n := float64(t.runs)
		fmt.Fprintf(w, "%s\t%s\t%.0f\t%.1f\t%d/%d\t%s\t%s\t%d\n", variant, s, t.renders/n, t.secs/n,
			t.improved, t.runs, num(median(t.fitness)), num(median(t.spectrum)), t.failed)
	}
}

// perTarget averages a measure over the seeds of each target. Runs of one target are not
// independent evidence, so targets are what gets compared and resampled.
func perTarget(rows []Row, get func(Row) *float64) map[string]float64 {
	values := make(map[string][]float64)
	for _, r := range rows {
		if v := get(r); v != nil {
			values[r.Target] = append(values[r.Target], *v)
		}
	}
	out := make(map[string]float64, len(values))
	for t, v := range values {
		out[t] = mean(v)
	}
	return out
}

func pairedDiffs(base, other map[string]float64) []float64 {
	var names []string
	for t := range base {
		if _, ok := other[t]; ok {
			names = append(names, t)
		}
	}
	sort.Strings(names)
	diffs := make([]float64, len(names))
	for i, t := range names {
		diffs[i] = other[t] - base[t]
	}
	return diffs
}

// bootstrap returns the 95% interval of the mean, resampling targets.
func bootstrap(diffs []float64) (lo, hi float64) {
	const rounds = 10000
	rng := rand.New(rand.NewSource(1))
	means := make([]float64, rounds)
	for i := range means {
		sum := 0.0
		for range diffs {
			sum += diffs[rng.Intn(len(diffs))]
		}
		means[i] = sum / float64(len(diffs))
	}
	sort.Float64s(means)
	return means[rounds*25/1000], means[rounds*975/1000]
}

func slicesOf(m map[string]float64) []float64 {
	var out []float64
	for _, v := range m {
		out = append(out, v)
	}
	return out
}

func mean(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	v = slices.Clone(v)
	sort.Float64s(v)
	return (v[(len(v)-1)/2] + v[len(v)/2]) / 2
}

func num(v float64) string {
	if math.IsNaN(v) {
		return "-"
	}
	if math.Abs(v) >= 10 {
		return fmt.Sprintf("%.1f", v)
	}
	return fmt.Sprintf("%.4f", v)
}
