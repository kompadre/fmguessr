package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/kompadre/fmguessr/pkg/match"
)

func main() {
	outPath := flag.String("o", "dx7_codebook.bin", "output codebook binary file")
	overwrite := flag.Bool("overwrite", false, "overwrite existing codebook instead of appending")
	renderDur := flag.Duration("d", 1*time.Second, "audio render duration per patch")
	noteNum := flag.Int("note", 48, "MIDI note number to render (default 48 = C3)")
	syncTimbre := flag.Bool("sync-timbre", false, "backfill timbre codebook from fingerprint codebook entries (no .syx files needed)")
	syncTimbrePath := flag.String("sync-timbre-path", "", "override timbre codebook path (default: auto-derived from -o as *_timbre.bin)")
	tags := flag.Bool("tags", true, "tag new patches with zero-shot instrument tags (needs -clap-model; -tags=false to skip)")
	clapModel := flag.String("clap-model", "clap_audio.onnx", "CLAP audio tower ONNX (Xenova/clap-htsat-unfused)")
	tagNotes := flag.String("tag-notes", "36,60,84", "the three pitches to render for tagging: low, medium, high")
	tagDur := flag.Duration("tag-dur", 3*time.Second, "tagging render length per pitch (max 10s; CLAP pads to 10s by tiling)")
	tagFloor := flag.Float64("tag-floor", match.TagFloorDefault, "a render counts nothing below this cosine")
	tagMargin := flag.Float64("tag-margin", match.TagMarginDefault, "a prompt counts only within this of its render's best")
	tagVotes := flag.Int("tag-votes", match.TagVotesDefault, "renders (of 3) a tag must win to be kept")
	tagWorkers := flag.Int("tag-workers", 4, "parallel CLAP sessions (each loads the model once)")
	tagsVerbose := flag.Bool("tags-verbose", false, "print a per-patch tagging line")
	refresh := flag.Bool("refresh", false, "recompute both codebooks from the stored patches after an engine or analysis change (no .syx files needed)")
	syncTags := flag.Bool("sync-tags", false, "backfill tags for codebook entries that have none (no .syx files needed)")

	drop := flag.String("drop", "", "take patches out of both codebooks by their keys, separated by commas (server moderate codebook NAME shows them)")

	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: %s [flags] <syx_file_or_directory...>\n\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "Build or update an audio fingerprint codebook index from DX7 .syx bank files.\n\n")
		fmt.Fprintf(os.Stderr, "Examples:\n")
		fmt.Fprintf(os.Stderr, "  %s banks/*.syx                                   Index .syx files\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "  %s --sync-timbre                                  Backfill timbre from existing DXCB\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "  %s --sync-tags                                    Backfill instrument tags (clap_audio.onnx)\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "  %s --sync-timbre --sync-timbre-path=custom.bin    Backfill to custom path\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "\nFlags:\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	if flag.NArg() < 1 && !*syncTimbre && !*syncTags && !*refresh && *drop == "" {
		flag.Usage()
		os.Exit(1)
	}

	var syxFiles []string
	for _, arg := range flag.Args() {
		info, err := os.Stat(arg)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Warning: cannot access %s: %v\n", arg, err)
			continue
		}
		if info.IsDir() {
			err := filepath.Walk(arg, func(path string, info os.FileInfo, err error) error {
				if err == nil && !info.IsDir() && filepath.Ext(path) == ".syx" {
					syxFiles = append(syxFiles, path)
				}
				return nil
			})
			if err != nil {
				fmt.Fprintf(os.Stderr, "Error scanning directory %s: %v\n", arg, err)
			}
		} else if filepath.Ext(arg) == ".syx" {
			syxFiles = append(syxFiles, arg)
		}
	}

	if *drop != "" && (len(syxFiles) > 0 || *overwrite || *syncTimbre || *syncTags || *refresh) {
		fmt.Fprintln(os.Stderr, "-drop goes alone")
		os.Exit(1)
	}
	if len(syxFiles) == 0 && !*syncTimbre && !*syncTags && !*refresh && *drop == "" {
		fmt.Fprintf(os.Stderr, "No .syx files found.\n")
		os.Exit(1)
	}

	// Determine timbre codebook path: --sync-timbre-path overrides auto-derived
	timbrePath := *outPath
	if len(*outPath) > 4 && (*outPath)[len(*outPath)-4:] == ".bin" {
		timbrePath = (*outPath)[:len(*outPath)-4] + "_timbre.bin"
	} else {
		timbrePath = *outPath + "_timbre.bin"
	}
	if *syncTimbre && *syncTimbrePath != "" {
		timbrePath = *syncTimbrePath
	}

	if *drop != "" {
		if err := dropPatches(*outPath, timbrePath, strings.Split(*drop, ",")); err != nil {
			fmt.Fprintf(os.Stderr, "Nothing dropped: %v\n", err)
			os.Exit(1)
		}
		return
	}

	codebook := &match.Codebook{}
	timbreCodebook := &match.TimbreCodebook{}

	if !*overwrite {
		if loaded, err := match.LoadCodebook(*outPath); err == nil {
			codebook = loaded
			fmt.Printf("Loaded existing codebook %s (%d existing patches)\n", *outPath, len(codebook.Entries))
		}
		if loadedT, err := match.LoadTimbreCodebook(timbrePath); err == nil {
			timbreCodebook = loadedT
			fmt.Printf("Loaded existing timbre codebook %s (%d existing patches)\n", timbrePath, len(timbreCodebook.Entries))
		}
	}

	if *refresh {
		if len(codebook.Entries) == 0 {
			fmt.Fprintf(os.Stderr, "Nothing to refresh: %s has no patches.\n", *outPath)
			os.Exit(1)
		}
		before := len(codebook.Entries)
		codebook = codebook.Refreshed(uint8(*noteNum), *renderDur)
		timbreCodebook = &match.TimbreCodebook{}
		timbreCodebook.BackfillFromCodebook(codebook, uint8(*noteNum), *renderDur)
		fmt.Printf("Refreshed %d patches (%d duplicates merged)\n", len(codebook.Entries), before-len(codebook.Entries))
	}

	// --- instrument tags: three pitches per patch through CLAP, majority vote (pkg/match/clap.go) ---
	tagNotes3, err := parseTagNotes(*tagNotes)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	var tagPool *match.ClapTaggerPool
	if *tags || *syncTags {
		if p, err := match.NewClapTaggerPool(*clapModel, *tagWorkers); err == nil {
			tagPool = p
		} else {
			fmt.Fprintf(os.Stderr,
				"Warning: instrument tags skipped: %v\n"+
					"  curl -L -o %s https://huggingface.co/Xenova/clap-htsat-unfused/resolve/main/onnx/audio_model_quantized.onnx\n"+
					"  (or pass -tags=false to silence this)\n", err, *clapModel)
		}
	}

	fmt.Printf("Indexing %d .syx file(s) into %s and %s...\n", len(syxFiles), *outPath, timbrePath)

	startTime := time.Now()
	addedTotal := 0
	skippedTotal := 0
	nudgedTotal := 0 // fresh voice slots whose spare bits the distinctness nudge moved
	freshTotal := 0
	suffixTotal := 0 // of those, voices renamed with a CLAP-derived suffix instead

	for i, file := range syxFiles {
		fmt.Printf("[%d/%d] Indexing %s...\n", i+1, len(syxFiles), file)
		entries, err := match.IndexSysexBank(file, uint8(*noteNum), *renderDur)
		if err != nil {
			fmt.Fprintf(os.Stderr, "  Error indexing fingerprint codebook for %s: %v\n", file, err)
			continue
		}
		tEntries, err := match.IndexSysexBankTimbre(file, uint8(*noteNum), *renderDur)
		if err != nil {
			fmt.Fprintf(os.Stderr, "  Error indexing timbre codebook for %s: %v\n", file, err)
			continue
		}

		if tagPool != nil {
			// Only patches the codebook has not seen: re-indexing a known bank must not pay for
			// three renders per duplicate.
			if err := tagEntries(tagPool, entries, codebook.NewIndices(entries), tagNotes3[:],
				*tagDur, *tagFloor, *tagMargin, *tagVotes, *tagWorkers, *tagsVerbose); err != nil {
				fmt.Fprintf(os.Stderr, "  Tagging error on %s: %v\n", file, err)
			}

			// Distinctness fallback (nudge.go): a voice whose spare bits were already at their nudge
			// pattern could not be nudged byte-wise, so it gets a CLAP-derived name suffix instead —
			// which lands in the voice's own name bytes too, so the stored patch differs as well.
			for i := range entries {
				if !entries[i].NeedsSuffix() || i >= len(tEntries) {
					continue // nothing to say, or the bytes already differ from the original
				}
				before := entries[i].Name
				if match.ApplyTagSuffix(&entries[i]) {
					match.ApplyTagSuffixTimbre(&tEntries[i], entries[i].Tags)
					suffixTotal++
					if *tagsVerbose {
						fmt.Printf("  suffix %s -> %s\n", before, entries[i].Name)
					}
				}
			}
		}

		for i := range entries {
			freshTotal++
			if entries[i].ByteNudged() {
				nudgedTotal++
			}
		}

		added := codebook.AddEntriesDeduplicated(entries)
		timbreCodebook.AddEntriesDeduplicated(tEntries)

		skipped := len(entries) - added
		addedTotal += added
		skippedTotal += skipped
		if skipped > 0 {
			fmt.Printf("  -> Added %d new patches (%d duplicates skipped)\n", added, skipped)
		} else {
			fmt.Printf("  -> Added %d new patches\n", added)
		}
	}

	// Backfill timbre codebook from fingerprint codebook entries
	if *syncTimbre && len(codebook.Entries) > 0 {
		fmt.Printf("Syncing timbre codebook from %d fingerprint entries -> %s...\n", len(codebook.Entries), timbrePath)
		startBackfill := time.Now()
		added := timbreCodebook.BackfillFromCodebook(codebook, uint8(*noteNum), *renderDur)
		elapsed := time.Since(startBackfill)
		fmt.Printf("  -> Added %d new timbre entries (%d already existed) in %v\n",
			added, len(codebook.Entries)-added, elapsed)
	}

	// Backfill tags for entries that have none — including v1 files, which load with Tags == 0.
	if *syncTags && tagPool != nil && len(codebook.Entries) > 0 {
		var missing []int
		for i, e := range codebook.Entries {
			if e.Tags == 0 {
				missing = append(missing, i)
			}
		}
		if len(missing) > 0 {
			fmt.Printf("Tagging %d untagged entries...\n", len(missing))
			startTags := time.Now()
			if err := tagEntries(tagPool, codebook.Entries, missing, tagNotes3[:],
				*tagDur, *tagFloor, *tagMargin, *tagVotes, *tagWorkers, *tagsVerbose); err != nil {
				fmt.Fprintf(os.Stderr, "  Tagging error: %v\n", err)
			}
			fmt.Printf("  -> tagged in %v\n", time.Since(startTags))
		} else {
			fmt.Println("All entries already tagged.")
		}
	}

	if err := codebook.Save(*outPath); err != nil {
		fmt.Fprintf(os.Stderr, "Error saving codebook: %v\n", err)
		os.Exit(1)
	}

	if err := timbreCodebook.Save(timbrePath); err != nil {
		fmt.Fprintf(os.Stderr, "Error saving timbre codebook: %v\n", err)
		os.Exit(1)
	}

	elapsed := time.Since(startTime)
	fmt.Printf("\nDone in %v: added %d new patches (%d duplicates skipped).\n  Fingerprint Index: %d patches -> %s\n  Timbre Index:      %d patches -> %s\n",
		elapsed, addedTotal, skippedTotal, len(codebook.Entries), *outPath, len(timbreCodebook.Entries), timbrePath)

	// The distinctness nudge (pkg/match/nudge.go): how many fresh voices had spare bits moved
	// before storage. The remainder already sat at the nudge pattern — those are the population
	// that takes the CLAP-derived name suffix instead (NeedsSuffix above).
	if freshTotal > 0 {
		fmt.Printf("  Nudge: %d/%d fresh voices byte-changed, %d renamed by tag suffix instead\n",
			nudgedTotal, freshTotal, suffixTotal)
	}

	// Where the instrument tags landed, over the whole index (loaded entries included).
	hist := make(map[match.SoundTag]int)
	untagged := 0
	for _, e := range codebook.Entries {
		if e.Tags == 0 {
			untagged++
			continue
		}
		for j := 0; j < len(match.SoundTagNames); j++ {
			if e.Tags&(1<<j) != 0 {
				hist[match.SoundTag(1<<j)]++
			}
		}
	}
	sep := ""
	shown := 0
	fmt.Print("  Tags:")
	for j, name := range match.SoundTagNames {
		if c := hist[match.SoundTag(1<<j)]; c > 0 {
			fmt.Printf("%s %s %d", sep, name, c)
			sep = ","
			shown++
		}
	}
	if shown == 0 {
		fmt.Printf(" none")
	}
	fmt.Printf(" (%d untagged of %d)\n", untagged, len(codebook.Entries))
}

// dropPatches takes the patches with these keys (voice.Key) out of both
// codebooks. Indexing their bank again would bring them back.
func dropPatches(path, timbrePath string, keys []string) error {
	codebook, err := match.LoadCodebook(path)
	if err != nil {
		return fmt.Errorf("load %s: %w", path, err)
	}
	timbre, err := match.LoadTimbreCodebook(timbrePath)
	if err != nil {
		return fmt.Errorf("load %s: %w", timbrePath, err)
	}
	names := codebook.Drop(keys)
	timbreNames := timbre.Drop(keys)
	if len(names)+len(timbreNames) == 0 {
		return errors.New("no patch has such a key")
	}
	if err := codebook.Save(path); err != nil {
		return fmt.Errorf("save %s: %w", path, err)
	}
	if err := timbre.Save(timbrePath); err != nil {
		return fmt.Errorf("save %s: %w", timbrePath, err)
	}
	fmt.Printf("Dropped %q from %s (%d left)\nDropped %q from %s (%d left)\n",
		names, path, len(codebook.Entries), timbreNames, timbrePath, len(timbre.Entries))
	return nil
}

// parseTagNotes parses -tag-notes "low,medium,high" into three MIDI notes.
func parseTagNotes(s string) ([3]uint8, error) {
	var out [3]uint8
	parts := strings.Split(s, ",")
	if len(parts) != 3 {
		return out, fmt.Errorf("-tag-notes wants three pitches (low,medium,high), got %q", s)
	}
	for i, p := range parts {
		p = strings.TrimSpace(p)
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 || n > 127 {
			return out, fmt.Errorf("-tag-notes: %q is not a MIDI note 0..127", p)
		}
		out[i] = uint8(n)
	}
	return out, nil
}

// tagEntries classifies entries[idxs] in place, workers at a time (the pool hands out one CLAP
// session per in-flight call; more goroutines than sessions would just queue on the semaphore).
// results/errs are indexed by position in idxs so the verbose lines print in order afterwards.
func tagEntries(pool *match.ClapTaggerPool, entries []match.CodebookEntry, idxs []int,
	notes []uint8, dur time.Duration, floor, margin float64, votes, workers int, verbose bool) error {
	if len(idxs) == 0 {
		return nil
	}
	if workers > len(idxs) {
		workers = len(idxs)
	}
	if workers < 1 {
		workers = 1
	}
	results := make([]match.PatchTagResult, len(idxs))
	errs := make([]error, len(idxs))
	posCh := make(chan int, len(idxs))
	for p := range idxs {
		posCh <- p
	}
	close(posCh)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range posCh {
				i := idxs[p]
				res, err := pool.TagCandidate(entries[i].Candidate, notes, dur, floor, margin, votes)
				errs[p] = err
				if err == nil {
					entries[i].Tags = res.Mask
					results[p] = res
				}
			}
		}()
	}
	wg.Wait()

	if verbose {
		for p, idx := range idxs {
			if errs[p] != nil {
				continue
			}
			res := results[p]
			line := fmt.Sprintf("  tags %s: mask=%s |", entries[idx].Name, res.Mask)
			for _, pt := range res.Pitches {
				line += fmt.Sprintf(" %d: %s %+.2f kept %s;", pt.Note, pt.TopPrompt, pt.TopScore, pt.Kept)
			}
			fmt.Println(line)
		}
	}
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
