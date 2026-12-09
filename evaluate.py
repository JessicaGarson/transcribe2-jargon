"""Score base vs fine-tuned Nano on (1) the held-out jargon test set and
(2) LibriSpeech samples, to check general English didn't regress."""
import io
import json
import os
import sys

import jiwer
import soundfile as sf
from datasets import Audio, load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr import ASR, BASE, FINETUNED
from jargon import normalize, terms_hit

DATA = os.environ.get("DATA_DIR", "/workspace/data")
test = [json.loads(l) for l in open(f"{DATA}/test.jsonl")]
libri = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
libri = libri.cast_column("audio", Audio(decode=False))  # decode with soundfile, no torchcodec needed
libri = [(sf.read(io.BytesIO(x["audio"]["bytes"]), dtype="float32")[0], x["text"]) for x in libri]

results, samples = {}, []
for name, mid in [("base", BASE), ("finetuned", FINETUNED)]:
    asr = ASR(mid)
    hyps = [asr(r["audio"]) for r in test]
    hit = sum(terms_hit(r["terms"], h) for r, h in zip(test, hyps))
    total = sum(len(r["terms"]) for r in test)
    lib_hyps = [asr(wav) for wav, _ in libri]
    results[name] = {
        "jargon_wer": jiwer.wer([normalize(r["text"]) for r in test], [normalize(h) for h in hyps]),
        "term_accuracy": hit / total,
        "librispeech_wer": jiwer.wer([normalize(t) for _, t in libri], [normalize(h) for h in lib_hyps]),
    }
    print(name, results[name], flush=True)
    for i, h in enumerate(hyps):
        if name == "base":
            samples.append({**test[i], "base": h})
        else:
            samples[i]["finetuned"] = h
    del asr

json.dump({"metrics": results, "samples": samples}, open(f"{DATA}/eval.json", "w"), indent=1)
print("EVAL_DONE")
