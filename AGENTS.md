# AGENTS.md

## Rules
- Read enough context before editing. Don't creep offsets line-by-line.
- If Edit fails twice, stop and explain the issue.
- Verify with `go build ./...`, `go vet ./...`, `go test` — not manual inspection.
- When the user says a bug is recurring or similar to a past fix, offer a regression test first. Tag with `//go:build regression`.
- Commit on task completion, once the user has verified the fix is correct.
- Never call `LoadCodebook()` or `LoadTimbreCodebook()` directly — use `loadCodebooksOnce()` in `matcher.go`.
- Wrap errors: `fmt.Errorf("context: %w", err)`.
- Match existing code style in each file. Don't introduce conventions that conflict with neighbors.
- Use `pianoDockWrapper` (module-scoped in app.js) to access `_voiceBank`, `_pianoroll`, `_showLog` — NOT `document.getElementById('piano-dock')` which returns the outer container, not the inner wrapper.
- VoiceBank assigns colors by slot index (PATCH_COLORS[8]). Pianoroll receives color via `setActivePatch(id, data, color, channel)` — always pass `entry.color` from voicebank.
- VoiceBank channel = array index. Entries have no `channel` property. Slot IS the channel.
- Verify JS changes with `node --check html/app.js`, `node --check html/components/*.js`, `node --check html/synth/*.js`.
- WASM build: `make -f Makefile.msfa` in `html/synth/wasm/` (uses `zig c++ -target wasm32-wasi`). Do NOT use emscripten.
- Never export `malloc`/`free` from WASM. Use static pre-allocated buffers (`get_patch_buffer()`, `load_voice_from_buffer()`).
- AudioManager is a singleton — `initAudio()` runs once. Never re-call `addModule()` after initial setup.
- Shutdown is disabled for testing — `shutdownAll()`, `setPianorollStop()`, `extendIdle()` are no-ops.
- Score candidates only through the shared `Evaluator` (`in.Eval`): `FitnessBatch` for search, `ScoreViews` for final ranking. Pass `ctx` through from the enclosing function; it carries cancellation and the render budget.
- Codebook, classifier and built-in patches must have neutral transpose (`neutralizeTranspose`): the native engine applies it. After changing the engine, the pitch detector or the fingerprint, run `./index -refresh -tags=false`.
- Take randomness from `Config.Seed` via `newStreamRNG`/`deriveSeed`, never from the clock, and never let map iteration order affect results. Same seed must give a byte-identical bank.

## Git & Version Control Rules

- **NEVER alter Git history.** Under no circumstances should you run `git rebase`, `git commit --amend`, `git reset`, `git cherry-pick`, or perform any commit squashing/history modifications.
- **Append-only commits:** All changes must strictly be committed as NEW, additive commits on top of the current branch.
- **No speculative or broken commits:** Only commit when the code is verified, working, and builds/runs without errors.
- **Clear commit messages:** Write short, descriptive commit messages summarizing the actual functional changes made.

## Commands

```bash
make                    # Build all binaries
make test               # Unit + E2E tests
make test-smoke         # Fast e2e smoke tests (no external fixtures)
make test-regression    # Regression tests (requires -tags regression)
go test -v ./pkg/match/...           # Unit tests only
go test -v -tags regression ./tests/...  # Regression tests only
go test -race ./pkg/match/...        # Race detector
```

### Benchmark

```bash
go build -o bench/work/bench ./cmd/bench
bench/work/bench prepare        # targets + codebook without the held-out patches (bench/split.json)
bench/train_predictor.sh        # NN predictor trained without them
bench/work/bench run -smoke     # 10 targets; without -smoke: all 40 dev targets
bench/work/bench report
```

- Judge changes by the report's `spectrum`, `envelope`, `attack`, `pitch` and `clap` columns, not by `fitness`: the search optimises fitness, so it always improves.
- `-split test` is locked: only for final claims, never for tuning.
- Never use the benchmark's codebook or model for real matches, or the full ones in the benchmark.

## Architecture

`fmguessr` matches DX7 FM patches to target audio: it takes the target apart into operator pairs and improves the patch by climbing from several starting points.

### Matcher Pipeline

`Run()` in `matcher.go` executes a pipeline of `Matcher` steps. Each step receives a `MatcherInput` (target audio, features, config, cohort snapshot, shared state) and returns a `MatcherResult` (partial `ResultsCohort`, `EarlyReturn` flag, `Err`). After each step, `Reconcile()` merges results into the shared cohort. Steps can request early return (e.g., classifier high-confidence, exact codebook match).

```go
type Matcher interface {
    Name() string
    Run(ctx context.Context, in MatcherInput) MatcherResult
}
```

**Pipeline steps** (in order, each in its own `matcher_*.go` file):
1. `CodebookSearch` — dual codebook KNN (fingerprint + timbre), populates `State.KNNMap`, `State.SeenBefore`, `State.BestMatch`
2. `PairSearch` — takes the target apart into up to three carrier+modulator pairs (algorithm 5) and fits their envelopes (`pairs.go`), with the target's pitch envelope undone (`bend.go`), then renders the best ones and corrects their loudness curves by the difference (`pairs_correct.go`). Does this with the key held and with it let go at up to three moments that `findReleases` (`release.go`) suggests; the best one decides, and the step returns a new `Evaluator` with that `Gate` for the rest of the run
3. `Movement` — puts the target's pitch envelope on the best patch, measures vibrato and tremolo on the target (`movement.go`), fits the LFO by simulating it (`lfo.go`) and puts it on the best patch, moves the pitch on key release if that helps by 5% or more, tremolo on the carriers, on any set of modulators or on everything; kept only if the score improves
4. `Isles` (`isles.go`) — climbs (`groupClimb`) from up to eight different starting points: the best patch, a detuned copy of a pair, a sawtooth, a short burst, two lone sines (algorithm 29), other pair sets from `State.PairSets`, the codebook. The worst drop out (8 → 4 → 2 → 1) and the others may take over operator pairs from any isle; the last one gets the long climb

These four are `defaultSteps`. With the same number of renders they beat the older steps below on 37 of 40 benchmark sounds, so those run only when `Config.Steps` names them:

- `NNPredict` — MLP probe predictor, populates `State.NNCandidates`
- `NNRefine` — LiveOptimizer + DiffOptimizer on best NN, populates `State.LiveOpt`
- `BeamSearch` — constructive beam search, populates `State.BeamResult`
- `CSPOAStep` — progressive operator attachment
- `ClassifierStep` — ONNX CNN classifier, can early-return on high confidence
- `GAStep` — 32-island niche GA → global convergence (uses KNNMap + NNCandidates + BeamResult + LiveOpt for seeding)
- `HillClimbStep` — `groupClimb` on the best patch so far, 40 rounds

**Key types** (`matcher_types.go`):
- `ResultsCohort` — Best + Timbral[5] + Full[5] (fixed-size arrays, zero-allocation)
- `MatcherState` — shared mutable state between steps (NNCandidates, KNNMap, BeamResult, LiveOpt, SeenBefore, BestMatch, etc.)
- `Reconcile(other ResultsCohort)` — sorted insert with dedup by `Encode()`

### Candidate Layout

- `RawBase [128]byte` — fixed-size DX7 patch template. `NoRawBase` (all zeros) = no template.
- `Scores [NumScoreTypes]float64` — one per view: `ScoreTimbre` (static spectrum), `ScoreTemporal` (movement over time). Filled by `Evaluator.ScoreViews`; `math.NaN()` = not scored.
- `EmptyCandidate` — zero-value sentinel for uninitialized cohort slots.
- `nanScores()` — returns a Scores array initialized to NaN.
- `Fitness = math.MaxFloat64` means unevaluated.
- `Encode()` overlays tuned params onto `RawBase` (or `epiano` default), preserving LFO/PitchEnv/Scaling.

### Key constraints

- `RenderCandidate` creates a fresh MSFA synth per call. `Evaluator.FitnessBatch` uses `GOMAXPROCS` workers and stops at batch boundaries once `Config.MaxRenders` is spent.
- `microMutate`/`envelopeMutate` must receive `rng` (constant seed kills diversity).
- The `Evaluator` (with the cached target mel) is local to `Run()`, passed via `MatcherInput.Eval` — never global.
- Render duration capped at 3.0s. Target WAV truncated on load.
- REST API: single-worker queue, 5 jobs max and 2 unfinished ones per visitor, 2 MB upload limit.
- Probe endpoint: truncates WAV to 2s window centered on energy peak, extracts F0 from peak frame via `DetectPitchFrame`. No codebook matching (handled by CodebookSearch step). Returns timing fields (`read_ms`, `decode_ms`, `probe_ms`) and `peak_f0_hz`.
- NEVER write match results into the codebook, not even behind a flag: it holds vetted patches only. `cmd/index` is the only writer. `TestMatchingNeverChangesCodebook` guards this.

**The engine** is its own repository, `msfa-engine`, shared with openpatches and pinned here as the submodule `external/msfa-engine`. `pkg/msfa` is the Go side; it holds symlinks to the engine's sources, because Go would not notice changes outside the package folder.
- Change the engine in `msfa-engine`, where its tests are, never in the submodule. Then `git -C external/msfa-engine fetch && git -C external/msfa-engine checkout <commit>`, and commit the new pin here.
- A new source file in the engine needs a symlink in `pkg/msfa`.
- `InitGlobal` turns patch transpose on; openpatches keeps it off for the sake of saved projects. There is no release limit here, only in the browser.
- If renders change, the codebook has to be refreshed (`./index -refresh -tags=false`).

**MSFA DX7 synth architecture (multitimbral):**
- 16 MIDI channels, 32 patch slots, 16 polyphonic voices, 16 LFOs.
- Fixed channel→slot mapping: channel N always reads from slot N. Set at init via `ProgramChange(ch, ch)`.
- `SetVoice(slot, data)` → `memcpy` into `patch_data_[slot*128]` + `UnpackPatch` into `unpacked_patch_[slot]` + LFO reset. Channel uses new patch immediately on next note-on.
- `ProgramChange(p, ch)` → sets `current_patch_[ch] = p`, unpacks `patch_data_[p*128]`, resets LFO.
- Default patch: silent INIT (all output levels 0). All 32 slots initialized with it.
- Note-on reads `unpacked_patch_[cmd_ch]` where `cmd_ch = MIDI_status & 0x0f`.
- VoiceBank → synth via `sendVoiceSnapshot(entries)`: worklet receives `voice-snapshot` message, loops `loadPatch(data, slot)` per entry. No ProgramChange needed.
- Preview: offline render on main thread (`offlineWasm`) + sample injection into worklet (`play-samples` message). Uses slot 0 / channel 0.
- Pianoroll playback: `playNoteOnChannel(channel, midi)` via worklet `send_midi(0x90 | ch, ...)`. Channel = VoiceBank array index.

**Distance metrics:**
- Everything below 20 Hz is inaudible and removed (`RemoveRumble`) from both target and candidate before scoring, pitch detection and judging.
- Pitch: our own detector (`pitch.go`), 15-4500 Hz; pretrained models (CREPE, SwiftF0) cover only about 31-2100 Hz. Sounds above C7 get a key two octaves lower.
- Pitch drops and rises: call `MeasureBend` (`bend.go`) right after `ExtractFeatures` and before `ResolveNote`. It finds the DX7 pitch envelope the target follows (`Features.Bend`) and makes F0 the pitch the sound settles on. Not part of `ExtractFeatures`, which also makes the codebook fingerprints.
- Delay effects: call `WithoutEcho` (`echo.go`) before anything is measured on a target. It finds a delay by the spike it leaves in the flattened autocorrelation, measures it by what leaves no spike behind, and takes it off, so the match works on the dry sound. The settings go back to the user next to the patch (`echo` in the job's JSON). Letting the score find the delay after the match does not work: the patch has imitated it by then. Loops and wobbling (tape) delays are left alone.
- Search score: `soundTarget.distance` (`sound_distance.go`) — band spectra over time as the ear gets them (A-weighting at 70% depth, square-root compression, 60 dB range) at the best matching level, plus the loudness error over time, plus a little for the wrong flutter (`flutter.go`: how strongly low, middle and high regions move in loudness and how fast, whatever the timing), plus 0.3 × the difference of the attacks (`attack.go`: the first 100 ms once more, in 12 ms slices and wide bands, up to 10 ms early or late). The last climb of `Isles` weighs the attack with 2 instead (`Evaluator.forAttack`): with that weight from the start, the search settles for sounds with a worse spectrum and loudness curve. Scores of the two evaluators don't compare, hence `rescoreIsles`. `Evaluator` adds a small penalty for being too quiet. 0 = identical, around 1 = nothing in common.
- Feedback (`feedback.go`): strong feedback on op 6 turns chaotic and puts tones between the overtones (a hum or cricket chirp). If the target is clean (`isNoisy` is false, `Evaluator.clean`), `PairSearch`, `Isles` and `HillClimbStep` keep it below the measured limit with `steadyFeedback`; noisy targets need it as their noise source. The other steps don't follow the rule yet.
- Chopped noise: the noise of strong feedback only sounds during part of each cycle of op 6, so below 200 Hz (`slowestNoise`) it is heard as clicking, which the score cannot hear. The search may use it on the way; before its last climb `Isles` replaces it with the smooth noise that fits best (`withFastNoise`) and drops chopped alternatives. From there on `Evaluator.fast` keeps it out.
- Key held longer than in the target: nobody has heard what the envelopes do then, so `finalize` flattens every stage that has not been reached (`tameHold` in `hold.go`), without changing a sample of what was matched.
- Key release: `Evaluator.Gate` is when the key goes up, `Evaluator.End` when the target falls silent; `hearsRelease` = something still sounds in between. Only then may the search change release rates (R4) and the last level (L4) of modulators. L4 of a carrier must stay 0, or the note never ends. Play results with `Result.Gate`. The weights in `release.go` were trained on codebook patches, so retrain them when changing its bands or windows.

**GA convergence:**
- Absolute threshold (0.001), 5-gen patience, min 20 global gens.
- Settle phase: 5 quiet generations to confirm convergence (no injection).
- Line search: batched into single `FitnessBatch` call.
- Top-32 export: diverse assembly from island bests + NN + GA.

**Caching:**
- Mel filterbank: `getMelFilterbank()` via `sync.Once`.
- Hann windows: `getHannWindow()` via `sync.Map`.
- Elite signatures: `ResultsCohort.Reconcile` dedup by `Encode()`.

**Frontend (Vanilla JS, no framework):**
- `html/app.js`: main orchestrator (~600 lines). Wires file input, menu bar, canvas, toolbar. PlayNote/playPatch with multi-channel support.
- `html/components/canvas.js`: Canvas — patches + PatchContainers on night-sky. Drag-to-reposition, snap-into-container, resize containers. State derived from linked Job.
- `html/components/toolbar.js`: Bottom toolbar — Keyboard | Piano Roll | Edit | Log tabs. Replaces old piano-dock.js.
- `html/components/edit-panel.js`: Morph / Params / Random editing. Extracted from old app.js.
- `html/components/job.js`: Job class — steering object for WAV import lifecycle. Owns: probe → match → poll → complete/fail. Renders probe form inside its container.
- `html/components/patch-model.js`: Unified data model + stores (localStorage). `patchStore`, `canvasStore`, `jobStore`.
- `html/components/patch-row.js`: Unified patch row rendering with star drag handle, mini spectrogram, assign/edit/remove buttons.
- `html/components/patch.js`: Waveform helpers only — `decodeWavSamples`, `drawMiniWaveform`, `wavSampleCache`.
- `html/components/voicebank.js`: Voice palette (8 slots). Persists to localStorage. Each entry has static channel assignment (0-7).
- `html/components/pianoroll.js`: Sequencer. Notes store per-note `voiceData` and `channel`. Error counter stops after 3 failures.
- `html/synth/audio-manager.js`: Singleton AudioContext + AudioWorklet. `acquire()` creates once, `initAudio()` loads modules once. Multi-channel: `loadVoice()`, `playNoteOnChannel()`. No malloc/free — uses static WASM buffers.
- `html/synth/dx7-synth.js`: Batch waveform rendering only (main thread WASM). No realtime synth code.
- `html/synth/dx7-processor.js`: AudioWorkletProcessor wrapping MSFA DX7 engine. Handles `voice-snapshot`, `midi`, `patch`, `play-samples`, `channel-volume` messages.
- WASM: `html/synth/wasm/msfa.wasm` (zig c++ build). Binary fetched on main thread, passed to AudioWorklet via `processorOptions`. Static buffers: `get_patch_buffer()`, `load_voice_from_buffer()`. Voice stealing with 64-sample fade-out.

**Shared projects (`pkg/share`, on with `-db <file>`):** what OpenPatches users publish, and their accounts, in one SQLite file. Knows nothing of the matcher. Endpoints are described in openpatches' `API.md`.
- An account is a code of six random words; only its hash is stored. Never store or log a code, a token, an address or anything else about a person, apart from the name and colour they chose for others to see.
- Nothing is published before the account has declared to be responsible for what it shares (`Declare`; `Publish` checks it).
- Private items exist for their owner only: every query that reads `shared` for a request goes through the condition `visible`. A new version never changes who sees an item.
- Synced projects (`sync.go`) are apart from the shared items. An upload names the version it was made from; any other current version refuses it (409), so nothing is overwritten unseen.
- Every kind has a size limit (`maxDoc`), every account another one (`maxAccountBytes`), and `maxBody` ends the reading of a request.
- `checkDocument` decides what is accepted and removes what must not be public (`jobs` name the user's recordings).
- `GET /api/codebook?q=&limit=&offset=` (`pkg/library`) searches the codebook's voices by name and tag; the items look like those of `/api/shared`, with `voice_data` in them. Only the account whose name begins with `-codebook-for` (default `Kompadre`) gets in. Anybody can choose any name, so `Store.Reserve` keeps that one for the first account to take it.
- Taking things down (`moderate.go`) is for whoever can log in to the machine: `server moderate -db FILE` lists the commands, and works while the server runs (`docker exec -it openpatches ./server moderate -db shared/openpatches.db list`). There is deliberately no request for it. `remove` hides an item from all but its owner (column `removed`, in `visible`), `block` refuses a sound: `voice.Key`, the exact settings without name, transpose and unused bits. Private and synced documents are not checked.
- Reports (`report.go`): anyone may write to the operator, with no account and without being asked for an address; a code, stored as a hash, opens the answer. `server moderate reports`, `show`, `answer` and `close` handle them. Requests only ever tell how many are open, and only to the account with the reserved name. Closed ones are deleted after 90 days (`Tidy`); the site's privacy text promises that.
- The matcher knows nothing of blocked voices, on purpose. If somebody complains that it serves their patch: `./index -drop KEY` takes it out of both codebooks (`server moderate codebook NAME` shows the key), then deploy them, and `block` the key.
- Change the tables by a new entry in `steps`, never by editing `schema`: there is live data.

**Server security:**
- `safeSyxPath()` validates resolved paths stay within export directory (blocks path traversal).
- Job ID validated against `^job_\d{1,10}_\d{1,6}$` before filesystem access.
- CORS: localhost origins get `*`, non-localhost get reflected origin.
- `/exports/` serves files and never lists a directory, which would show everybody's results.
- Limits per visitor (`pkg/limit`): a new endpoint that computes or writes goes through `limited` in `main()`. The address is only ever kept in memory. Behind a proxy it is the last one in `X-Forwarded-For`, so there must be one proxy, not two in a row.
- What a request asks for has to have a limit of its own, too: `maxPlay` for a note, `minSampleRate` and `maxSampleRate` for a WAV (it is resampled, so a file that claims 50 Hz takes gigabytes).
- Whatever goes into the export directory goes through `pkg/exports` (`Make`, then `Done`). It keeps to `-exports-mb` (1024) by removing the oldest (matches only for another match), and removes everything after 1h, also what is left from before a restart. Only directories named `job_*`, `play_*`, `morph_*` and `export_*` are ever removed.

**Deploy:** `make deploy` stages to `deploy/app/`. Docker via `deploy/Dockerfile` + `deploy/docker-compose.yml`.

**Training:** `scripts/Makefile` uses configurable `PYTHON ?= python3`. Override with `make PYTHON=/path/to/python3.11`.

**Audio tour:** `LONGREAD.txt` contains a spoken-word architecture tour suitable for TTS.
