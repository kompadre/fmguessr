#!/bin/sh
# Trains the NN predictor on the benchmark's reduced codebook, so that it has never seen the
# held-out patches. Run from the repo root after "bench prepare".
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$(pwd)/${PYTHON:-scripts/.venv/bin/python}
W=bench/work/train
go build -o "$W/generate" ./cmd/generate
rm -f "$W"/note_*.npz
for note in $(seq 36 3 84); do
	rm -rf "$W/renders"
	"$W/generate" --codebook bench/work/codebook.bin --outdir "$W/renders" --variants 1 --note "$note" | tail -1
	"$PY" scripts/predictor/generate_dataset.py --skip-render --tmpdir "$W/renders" --output "$W/note_$note.npz" | grep -E 'saved|WARN'
done
rm -rf "$W/renders"
cd "$W"
"$PY" - <<'PYEOF'
import glob
import numpy as np
parts = [np.load(f) for f in sorted(glob.glob("note_*.npz"))]
np.savez("dataset.npz", **{k: np.concatenate([p[k] for p in parts]) for k in ("timbre_specs", "probe_labels", "dx7_labels")})
PYEOF
"$PY" ../../../scripts/predictor/train_model.py --dataset dataset.npz --output ../model_probe.onnx --epochs 100
