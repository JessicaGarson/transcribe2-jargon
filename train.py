"""Full fine-tune of Cohere Transcribe 2 Nano on the synthetic jargon set.

Uses the transformers training recipe for cohere_asr_v2: transcript goes in the
assistant turn, processor(output_labels=True) builds labels, model returns .loss.
"""
import glob
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, get_cosine_schedule_with_warmup

BASE = os.environ.get("BASE", "CohereLabs/cohere-transcribe-2.0-nano")
DATA = os.environ.get("DATA_DIR", "/workspace/data")
OUT = os.environ.get("OUT_DIR", "/workspace/outputs/nano-jargon")
EPOCHS = float(os.environ.get("EPOCHS", 2))
LR = float(os.environ.get("LR", 1e-5))
ACCUM = int(os.environ.get("ACCUM", 8))

torch.manual_seed(0)
processor = AutoProcessor.from_pretrained(BASE)
model = AutoModelForSpeechSeq2Seq.from_pretrained(BASE, dtype=torch.float32, use_kernels=False).cuda()
model.train()

rows = [json.loads(l) for l in open(f"{DATA}/train.jsonl")]
for path in sorted(glob.glob(f"{DATA}/replay*.jsonl")):  # real-speech replay sets from make_replay.py
    replay = [json.loads(l) for l in open(path)]
    print(f"mixing in {len(replay)} replay clips from {os.path.basename(path)}", flush=True)
    rows += replay
steps = math.ceil(len(rows) * EPOCHS / ACCUM)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)


def encode(row):
    conv = [
        {"role": "user", "content": [
            {"type": "audio", "path": row["audio"]},
            {"type": "text", "language": "en", "transcript_mode": "verbatim"},
        ]},
        {"role": "assistant", "content": row["text"]},
    ]
    inputs = processor.apply_chat_template(conv, tokenize=True, return_dict=True,
                                           processor_kwargs={"output_labels": True})
    return inputs.to("cuda", dtype=torch.float32)


print(f"{len(rows)} clips, {steps} optimizer steps, lr {LR}", flush=True)
rng, step, micro, t0, running = random.Random(0), 0, 0, time.time(), 0.0
order = []
while step < steps:
    if not order:
        order = rows[:]
        rng.shuffle(order)
    inputs = encode(order.pop())
    inputs.pop("audio_chunk_index", None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**inputs).loss / ACCUM
    loss.backward()
    running += loss.item()
    micro += 1
    if micro % ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{steps} loss {running:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{time.time() - t0:.0f}s", flush=True)
        running = 0.0

model.to(torch.bfloat16).save_pretrained(OUT)
processor.save_pretrained(OUT)
print("TRAIN_DONE", OUT, flush=True)
