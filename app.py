"""Gradio demo: same audio, two models. Which one spells the GPU jargon right?"""
import html
import json
import os
import re
import sys

import gradio as gr
import torch
import torchaudio.functional as AF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr import ASR, BASE, FINETUNED
from jargon import ALL_TERMS, terms_hit

DATA = os.environ.get("DATA_DIR", "/workspace/data")
base, ft = ASR(BASE), ASR(FINETUNED)
ev = json.load(open(f"{DATA}/eval.json"))
m = ev["metrics"]

GREEN, RED, PURPLE = "#16a34a", "#dc2626", "#7c3aed"
TERM_RE = re.compile("|".join(re.escape(t) for t in ALL_TERMS), re.IGNORECASE)

# Three held-out clips where the gap is biggest, one per sentence pattern, shortest first.
picked, seen = [], set()
for s in sorted(ev["samples"], key=lambda s: (terms_hit(s["terms"], s["base"]) - terms_hit(s["terms"], s["finetuned"]),
                                              len(s["text"]))):
    pattern = " ".join(s["text"].split()[:2])
    if terms_hit(s["terms"], s["finetuned"]) == len(s["terms"]) and terms_hit(s["terms"], s["base"]) < len(s["terms"]) \
            and pattern not in seen:
        picked.append(s); seen.add(pattern)
    if len(picked) == 3:
        break


def card(title, subtitle, text, terms=None):
    """One big transcript card. Correct jargon in green; score line at the bottom."""
    if not text.strip():
        body = "<em style='opacity:.6'>(no transcript)</em>"
    else:
        out, last = [], 0
        for mt in TERM_RE.finditer(text):
            out.append(html.escape(text[last:mt.start()]))
            ok = terms is None or terms_hit(terms, mt.group())
            c = PURPLE if terms is None else (GREEN if ok else "inherit")
            out.append(f"<b style='color:{c}'>{html.escape(mt.group())}</b>")
            last = mt.end()
        out.append(html.escape(text[last:]))
        body = "".join(out)
    score = ""
    if terms:
        n = terms_hit(terms, text)
        c = GREEN if n == len(terms) else RED
        mark = "✓" if n == len(terms) else "✗"
        score = (f"<div style='margin-top:18px;font-size:22px;font-weight:500;color:{c}'>"
                 f"{mark} {n} of {len(terms)} terms right</div>")
    return (f"<div style='border:2px solid #e5e7eb;border-radius:16px;padding:22px;min-height:190px'>"
            f"<div style='font-size:18px;font-weight:500'>{title}</div>"
            f"<div style='font-size:14px;opacity:.6;margin-bottom:14px'>{subtitle}</div>"
            f"<div style='font-size:24px;line-height:1.5'>{body}</div>{score}</div>")


BEFORE = ("Before", "Cohere Transcribe 2 Nano, as released")
AFTER = ("After", "Same model, fine-tuned on Runpod")
EMPTY = card(*BEFORE, ""), card(*AFTER, "")


def show(i):
    s = picked[i]
    said = (f"<div style='font-size:20px;margin:8px 0'>They said: "
            f"<b>“{html.escape(s['text'])}”</b></div>")
    return (s["audio"], said,
            card(*BEFORE, base(s["audio"]), s["terms"]),
            card(*AFTER, ft(s["audio"]), s["terms"]))


def from_mic(audio):
    if audio is None:
        return "<div style='font-size:20px'>Record something first.</div>", *EMPTY
    sr, wav = audio
    wav = torch.as_tensor(wav).float()
    wav = wav / 32768.0 if wav.abs().max() > 1.0 else wav
    wav = wav.mean(-1) if wav.ndim == 2 else wav
    a = AF.resample(wav, sr, 16000).numpy() if sr != 16000 else wav.numpy()
    return ("<div style='font-size:20px;margin:8px 0'>Your recording. Jargon each model wrote is in purple.</div>",
            card(*BEFORE, base(a)), card(*AFTER, ft(a)))


# Runpod brand type: ABC Diatype is licensed and not available as a web font here, so use the
# brand.json fallback stack (Inter, Helvetica, Arial). Only Medium (500) and Regular (400) are approved.
FONT = [gr.themes.GoogleFont("Inter"), "Helvetica", "Arial", "sans-serif"]
CSS = (".pick button {font-size:17px !important; min-height:64px !important; white-space:normal !important;"
       " font-weight:400 !important}"
       " b, strong, h1, h2, h3, h4, label, button {font-weight:500 !important}")

with gr.Blocks(title="Same audio. Two models.") as demo:
    gr.HTML(
        "<div style='text-align:center;margin:10px 0 4px'>"
        "<div style='font-size:40px;font-weight:500'>Same audio. Two models.</div>"
        "<div style='font-size:20px;opacity:.8;margin-top:6px'>Which one spells the GPU jargon right?</div>"
        f"<div style='font-size:20px;margin-top:14px'>Jargon spelled right: "
        f"<b>{m['base']['term_accuracy']:.0%}</b> → <b style='color:{GREEN}'>{m['finetuned']['term_accuracy']:.0%}</b>"
        " after a 12-minute fine-tune on one GPU</div></div>")

    gr.Markdown("### Pick a sentence")
    with gr.Row(elem_classes="pick"):
        buttons = [gr.Button(s["text"]) for s in picked]
    said = gr.HTML()
    clip = gr.Audio(show_label=False, interactive=False, autoplay=True)
    with gr.Row(equal_height=True):
        out_before = gr.HTML(EMPTY[0])
        out_after = gr.HTML(EMPTY[1])

    with gr.Accordion("🎤 Try your own voice", open=False):
        gr.Markdown("Say a sentence with GPU or ML jargon, at least 4 seconds long. Example: "
                    "*“We fine-tuned Qwen with QLoRA on an H100 and served it with vLLM on Runpod.”*")
        mic = gr.Audio(sources=["microphone"], type="numpy", show_label=False)
        go = gr.Button("Transcribe", variant="primary")

    with gr.Accordion("How this was measured", open=False):
        gr.Markdown(
            f"- **Test set:** 120 held-out clips whose voices and sentences never appeared in training (synthetic TTS speech).\n"
            f"- **Word error rate on jargon sentences:** {m['base']['jargon_wer']:.1%} → {m['finetuned']['jargon_wer']:.1%}.\n"
            f"- **Trade-off on everyday speech** (73 real LibriSpeech clips): {m['base']['librispeech_wer']:.1%} → "
            f"{m['finetuned']['librispeech_wer']:.1%}. Very short phrases (under ~4 s) sometimes come back empty.\n"
            "- **Training:** full fine-tune of the 450M-parameter Nano model on one A40, "
            "with real speech mixed in so it keeps working on everyday audio.")

    for i, b in enumerate(buttons):
        b.click(lambda i=i: show(i), None, [clip, said, out_before, out_after])
    go.click(from_mic, mic, [said, out_before, out_after])

demo.launch(server_name="0.0.0.0", server_port=7860, allowed_paths=[DATA], css=CSS,
            theme=gr.themes.Soft(primary_hue="violet", font=FONT,
                                  font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"]))
