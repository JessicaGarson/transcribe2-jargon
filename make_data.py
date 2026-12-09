"""Synthesize a jargon-heavy speech dataset with Kokoro TTS.

Train: 32 templates x 12 voices. Test: 8 held-out templates x 3 held-out voices.
Writes 16 kHz mono WAVs + train.jsonl / test.jsonl to OUT.
"""
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from kokoro import KPipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jargon import TEST_TEMPLATES, TEST_VOICES, TRAIN_TEMPLATES, TRAIN_VOICES, fill

OUT = os.environ.get("DATA_DIR", "/workspace/data")
N_TRAIN = int(os.environ.get("N_TRAIN", 1500))
N_TEST = int(os.environ.get("N_TEST", 120))

pipes = {"a": KPipeline(lang_code="a"), "b": KPipeline(lang_code="b")}


def tts(text, voice, speed):
    chunks = [a for _, _, a in pipes[voice[0]](text, voice=voice, speed=speed) if a is not None]
    wav = torch.cat([torch.as_tensor(c) for c in chunks]).float()
    return AF.resample(wav, 24000, 16000).numpy()


def add_noise(wav, rng):
    snr_db = rng.uniform(15, 35)
    p = float(np.mean(wav ** 2)) + 1e-9
    noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, np.sqrt(p / 10 ** (snr_db / 10)), wav.shape)
    return (wav + noise).astype(np.float32)


def build(split, templates, voices, n, seed, noisy):
    rng = random.Random(seed)
    os.makedirs(f"{OUT}/{split}", exist_ok=True)
    rows, seen = [], set()
    while len(rows) < n:
        label, spoken, terms = fill(rng.choice(templates), rng)
        voice = rng.choice(voices)
        if (label, voice) in seen:
            continue
        seen.add((label, voice))
        try:
            wav = tts(spoken, voice, rng.uniform(0.85, 1.15))
        except Exception as e:  # unknown voice etc.
            print("skip", voice, e)
            voices = [v for v in voices if v != voice]
            continue
        if noisy and rng.random() < 0.5:
            wav = add_noise(wav, rng)
        path = f"{OUT}/{split}/{len(rows):05d}.wav"
        sf.write(path, wav, 16000)
        rows.append({"audio": path, "text": label, "spoken": spoken, "terms": terms, "voice": voice})
        if len(rows) % 100 == 0:
            print(split, len(rows), flush=True)
    with open(f"{OUT}/{split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


build("test", TEST_TEMPLATES, TEST_VOICES, N_TEST, seed=1, noisy=False)
build("train", TRAIN_TEMPLATES, TRAIN_VOICES, N_TRAIN, seed=0, noisy=True)
print("DATA_DONE")
