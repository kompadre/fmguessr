# scripts/Makefile — Training pipelines for fmguessr ML models
#
# Usage:
#   make predictor       — Full MLP predictor pipeline (generate + train + export)
#   make classifier      — Full patch classifier pipeline (render + train + export)
#   make all             — Train all models
#
#   make predictor-dataset — Generate predictor training dataset only
#   make predictor-train   — Train predictor only
#   make clean-all         — Remove all renders, datasets, and models

.PHONY: all clean-all \
	predictor predictor-dataset predictor-train predictor-export \
	classifier classifier-render classifier-train

CODEBOOK ?= dx7_codebook.bin
PYTHON ?= ./scripts/.venv/bin/python

# ──────────────────────────────────────────────
# MLP Predictor (timbre → DX7 parameters)
# ──────────────────────────────────────────────

predictor: predictor-dataset predictor-train predictor-export

predictor-dataset:
	@echo "=== Generating predictor dataset ==="
	$(PYTHON) scripts/predictor/generate_dataset.py \
		--codebook $(CODEBOOK) \
		--output scripts/predictor/dataset.npz

predictor-train:
	@echo "=== Training MLP predictor ==="
	$(PYTHON) scripts/predictor/train_model.py \
		--dataset scripts/predictor/dataset.npz \
		--output scripts/predictor/model_best.pth

predictor-export:
	@echo "=== Exporting predictor to ONNX ==="
	$(PYTHON) scripts/predictor/reexport.py

# ──────────────────────────────────────────────
# Patch Classifier (CNN, mel spectrogram)
# ──────────────────────────────────────────────

classifier: classifier-render classifier-train

classifier-render:
	@echo "=== Rendering classifier dataset ==="
	./classifier --codebook $(CODEBOOK) \
		--output scripts/classifier/dataset_cls.bin \
		--dur 3s

classifier-train:
	@echo "=== Training patch classifier ==="
	$(PYTHON) scripts/classifier/train_classifier.py \
		--dataset scripts/classifier/dataset_cls.bin \
		--output scripts/classifier/patch_classifier.onnx

# ──────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────

predictor-test:
	$(PYTHON) scripts/predictor/g0.py --dataset scripts/predictor/dataset.npz

predictor-check:
	$(PYTHON) scripts/predictor/quickcheck.py

all: predictor classifier

clean-predictor:
	rm -rf scripts/predictor/renders scripts/predictor/dataset.npz scripts/predictor/model_best.pth scripts/predictor/model.onnx scripts/predictor/model_best.onnx

clean-classifier:
	rm -rf scripts/classifier/dataset_cls.bin scripts/classifier/patch_classifier.onnx

clean-all: clean-predictor clean-classifier
