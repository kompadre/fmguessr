#!/usr/bin/env python3
"""Reference tool for the CLAP sound-tag step (run with scripts/.venv/bin/python):

    python scripts/sound_tags/clap_reference.py goldens      # testdata/clap/*: mel + audio embed of a synthetic 48k signal
    python scripts/sound_tags/clap_reference.py prompts      # pkg/match/clap_prompts.go from prompts.json (text tower)
    python scripts/sound_tags/clap_reference.py score w.wav  # cosine of a wav against every prompt (eyeball sanity)

Models: Xenova/clap-htsat-unfused ONNX (audio tower = clap_audio.onnx, text tower = clap_text.onnx at the
repo root — both gitignored by /*.onnx), processor files in assets/clap/. The device never sees this
script: it runs the audio tower from Go (pkg/match/clap.go) with the *baked* text embeddings, and
these goldens are what pins the Go feature extraction to transformers' own implementation.

`score` linearly resamples any wav to 48 kHz — that is validation convenience only: the real pipeline
renders at 48 kHz natively (RenderCandidateAt), so production audio never needs resampling.
"""
import argparse
import hashlib
import json
import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "clap"
GOLDEN = ROOT / "testdata" / "clap"
AUDIO_ONNX = ROOT / "clap_audio.onnx"
TEXT_ONNX = ROOT / "clap_text.onnx"
PROMPTS_JSON = Path(__file__).with_name("prompts.json")
GO_OUT = ROOT / "pkg" / "match" / "clap_prompts.go"

SR = 48000
DUR_S = 3.0
TEXT_LEN = 77


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(ASSETS))


def synthetic_48k() -> np.ndarray:
    """The golden signal: three sines at 48 kHz, float64. Go generates the same formula; the
    tests compare with tolerances (numpy and math.Sin differ in the last ULP, nothing more)."""
    t = np.arange(int(SR * DUR_S), dtype=np.float64) / SR
    return (0.30 * np.sin(2 * np.pi * 220.0 * t) +
            0.20 * np.sin(2 * np.pi * 523.25 * t) +
            0.10 * np.sin(2 * np.pi * 1174.66 * t))


def read_wav_mono(path: Path, target_sr: int) -> np.ndarray:
    """PCM16/32 wav -> mono float64 at target_sr (linear resample: validation convenience only)."""
    with wave.open(str(path), "rb") as w:
        width, n, ch, sr = w.getsampwidth(), w.getnframes(), w.getnchannels(), w.getframerate()
        raw = w.readframes(n)
    if width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise SystemExit(f"unsupported sample width {width} in {path}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if sr != target_sr:
        n_out = int(math.floor(len(a) * target_sr / sr))
        a = np.interp(np.arange(n_out) * sr / target_sr, np.arange(len(a)), a)
    return a


def audio_embed(proc, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """waveform -> fe -> audio_model.onnx -> (input_features, audio_embeds[512])."""
    import onnxruntime as ort
    out = proc.feature_extractor(audio, sampling_rate=SR, return_tensors="np")
    feat = np.ascontiguousarray(out["input_features"], dtype=np.float32)
    sess = ort.InferenceSession(str(AUDIO_ONNX), providers=["CPUExecutionProvider"])
    (embed,) = sess.run(None, {"input_features": feat})
    return feat, np.asarray(embed, dtype=np.float32).reshape(-1)


def text_embeds(proc, texts: list[str]) -> np.ndarray:
    """prompts -> tokenizer (pad to TEXT_LEN) -> text_model.onnx -> [N,512]."""
    import onnxruntime as ort
    tok = proc.tokenizer(texts, padding="max_length", max_length=TEXT_LEN,
                         truncation=True, return_tensors="np")
    ids = np.ascontiguousarray(tok["input_ids"], dtype=np.int64)
    sess = ort.InferenceSession(str(TEXT_ONNX), providers=["CPUExecutionProvider"])
    (embed,) = sess.run(None, {"input_ids": ids})
    return np.asarray(embed, dtype=np.float32).reshape(len(texts), -1)


def cmd_goldens(_) -> int:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    proc = load_processor()
    audio = synthetic_48k()
    feat, embed = audio_embed(proc, audio)

    (GOLDEN / "golden_mel.f32").write_bytes(feat.tobytes())
    (GOLDEN / "golden_audio_embed.f32").write_bytes(embed.astype("<f4").tobytes())
    meta = {
        "signal": "0.30*sin(2*pi*220*t) + 0.20*sin(2*pi*523.25*t) + 0.10*sin(2*pi*1174.66*t)",
        "sr": SR, "seconds": DUR_S,
        "mel_shape": list(feat.shape), "mel_dtype": "float32-le",
        "embed_shape": list(embed.shape),
        "audio_model": AUDIO_ONNX.name, "audio_model_sha256": sha256(AUDIO_ONNX),
        "note": "generated by scripts/sound_tags/clap_reference.py goldens",
    }
    (GOLDEN / "golden_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"mel {feat.shape} range [{feat.min():.3f}, {feat.max():.3f}]")
    print(f"audio_embed {embed.shape} l2={np.linalg.norm(embed):.4f}")
    print(f"wrote {GOLDEN}/golden_mel.f32, golden_audio_embed.f32, golden_meta.json")
    return 0


def load_prompts() -> dict:
    data = json.loads(PROMPTS_JSON.read_text())
    return data["_tags"], data["prompts"]


def cmd_prompts(_) -> int:
    tags, prompts = load_prompts()
    proc = load_processor()
    texts = [p["text"] for p in prompts]
    embeds = text_embeds(proc, texts)

    def gof32(v: float) -> str:
        return "float32(" + repr(float(np.float32(v))) + ")"

    lines = []
    lines.append("// Code generated by scripts/sound_tags/clap_reference.py prompts — DO NOT EDIT.")
    lines.append("//")
    lines.append("// Text embeddings of scripts/sound_tags/prompts.json through Xenova/clap-htsat-unfused's")
    lines.append("// text tower, once, on the host: the device has no tokenizer and no text model, only")
    lines.append("// these vectors and the audio tower. Regenerate after editing prompts.json.")
    lines.append("")
    lines.append("package match")
    lines.append("")
    lines.append("// clapPromptTexts and clapPromptTags pair every prompt with its tag; clapPromptEmbeds is")
    lines.append("// the text tower's output for it (512 dims, cosine space shared with the audio tower).")
    lines.append("var clapPromptTexts = []string{")
    for t in texts:
        lines.append("\t%s," % json.dumps(t))
    lines.append("}")
    lines.append("")
    tag_names = ", ".join("Tag" + t.capitalize() for t in [p["tag"] for p in prompts])
    lines.append("var clapPromptTags = []SoundTag{%s}" % tag_names)
    lines.append("")
    lines.append("var clapPromptEmbeds = [][512]float32{")
    for e in embeds:
        body = ", ".join(gof32(v) for v in e.tolist())
        lines.append("\t{%s}," % body)
    lines.append("}")
    GO_OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {GO_OUT} ({len(prompts)} prompts, {GO_OUT.stat().st_size} bytes)")
    return 0


def cmd_score(args) -> int:
    tags, prompts = load_prompts()
    proc = load_processor()
    audio = read_wav_mono(Path(args.wav), SR)
    _, a = audio_embed(proc, audio)
    t = text_embeds(proc, [p["text"] for p in prompts])
    a = a / (np.linalg.norm(a) + 1e-12)
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    scores = t @ a
    order = np.argsort(-scores)[: args.top]
    print(f"{args.wav}: {len(audio)/SR:.2f}s @48k")
    for i in order:
        print(f"  {scores[i]:+.4f}  {prompts[i]['text']:<28} -> {prompts[i]['tag']}")
    by_tag = {}
    for i, p in enumerate(prompts):
        by_tag[p["tag"]] = max(by_tag.get(p["tag"], -1.0), float(scores[i]))
    print("  per-tag max:", " ".join(f"{k}={v:+.3f}" for k, v in sorted(by_tag.items(), key=lambda kv: -kv[1])))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("goldens", help="write testdata/clap goldens for the Go tests")
    sub.add_parser("prompts", help="regenerate pkg/match/clap_prompts.go from prompts.json")
    sc = sub.add_parser("score", help="cosine of a wav against every prompt")
    sc.add_argument("wav")
    sc.add_argument("--top", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "goldens":
        return cmd_goldens(args)
    if args.cmd == "prompts":
        return cmd_prompts(args)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
