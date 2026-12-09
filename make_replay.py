"""Build a replay set so fine-tuning doesn't make the model worse at ordinary speech.

Streams real read speech from LibriSpeech train-clean-100 (a different split from
the dev-clean dummy set evaluate.py scores on), keeps clips up to 30 s, and labels
them with the *base* model's own transcripts. Training on these is self-distillation:
it anchors the model's existing behavior on long, real, jargon-free audio, including
its casing and punctuation style.
"""
import io
import json
import os
import sys

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr import ASR, BASE

OUT = os.environ.get("DATA_DIR", "/workspace/data")
N = int(os.environ.get("N_REPLAY", 600))
MAX_SEC = float(os.environ.get("MAX_SEC", 30))  # set e.g. 8 to collect short clips
NAME = os.environ.get("REPLAY_NAME", "replay")

os.makedirs(f"{OUT}/{NAME}", exist_ok=True)
ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))
asr = ASR(BASE)

rows = []
for x in ds:
    wav, sr = sf.read(io.BytesIO(x["audio"]["bytes"]), dtype="float32")
    if sr != 16000 or len(wav) > MAX_SEC * sr:
        continue
    text = asr(wav)
    if not text:
        continue
    path = f"{OUT}/{NAME}/{len(rows):05d}.wav"
    sf.write(path, wav, sr)
    rows.append({"audio": path, "text": text, "seconds": round(len(wav) / sr, 1)})
    if len(rows) % 100 == 0:
        print("replay", len(rows), flush=True)
    if len(rows) >= N:
        break

with open(f"{OUT}/{NAME}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("seconds: mean %.1f max %.1f" % (np.mean([r["seconds"] for r in rows]), max(r["seconds"] for r in rows)))
print("REPLAY_DONE")
