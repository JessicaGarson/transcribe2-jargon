"""Gradio demo: base vs jargon-fine-tuned Cohere Transcribe 2 Nano, side by side."""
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

GOOD, BAD, NEUTRAL = "#16a34a", "#dc2626", "#7c3aed"
TERM_RE = re.compile("|".join(re.escape(t) for t in ALL_TERMS), re.IGNORECASE)

# Examples: held-out clips where the fine-tune fixes at least one term, one per template.
picked, seen = [], set()
for s in sorted(ev["samples"], key=lambda s: terms_hit(s["terms"], s["base"]) - terms_hit(s["terms"], s["finetuned"])):
    pattern = " ".join(s["text"].split()[:3])  # one example per sentence template
    if terms_hit(s["terms"], s["finetuned"]) > terms_hit(s["terms"], s["base"]) and pattern not in seen:
        picked.append(s); seen.add(pattern)
    if len(picked) == 6:
        break
EXAMPLES = {s["text"]: s for s in picked}


def mark(text, color):
    return (f"<span style='background:{color}22;color:{color};font-weight:600;"
            f"padding:0 4px;border-radius:4px'>{html.escape(text)}</span>")


def render(hyp, ref_terms=None):
    """Transcript with jargon highlighted. With reference terms: green = right, red = missed."""
    if not hyp.strip():
        return "<div style='opacity:.6;font-size:1.2em'><em>(empty transcript)</em></div>"
    out, last = [], 0
    for mt in TERM_RE.finditer(hyp):
        out.append(html.escape(hyp[last:mt.start()]))
        color = NEUTRAL if ref_terms is None else (GOOD if terms_hit(ref_terms, mt.group()) else NEUTRAL)
        out.append(mark(mt.group(), color))
        last = mt.end()
    out.append(html.escape(hyp[last:]))
    body = f"<div style='font-size:1.3em;line-height:1.7'>{''.join(out)}</div>"
    if ref_terms:
        hit = [t for t in ref_terms if terms_hit([t], hyp)]
        miss = [t for t in ref_terms if t not in hit]
        score = f"<b>{len(hit)} of {len(ref_terms)}</b> jargon terms spelled right"
        if miss:
            score += " · missed: " + ", ".join(mark(t, BAD) for t in miss)
        body += f"<div style='margin-top:.6em;font-size:1.05em'>{score}</div>"
    return body


def to_16k(audio):
    sr, wav = audio
    wav = torch.as_tensor(wav).float()
    if wav.abs().max() > 1.0:
        wav = wav / 32768.0
    if wav.ndim == 2:
        wav = wav.mean(-1)
    return AF.resample(wav, sr, 16000).numpy() if sr != 16000 else wav.numpy()


def run_example(sentence):
    s = EXAMPLES[sentence]
    said = f"<div style='font-size:1.3em'>“{html.escape(s['text'])}”</div>"
    return s["audio"], said, render(base(s["audio"]), s["terms"]), render(ft(s["audio"]), s["terms"])


def run_mic(audio):
    if audio is None:
        return "<em>Record something first.</em>", "", ""
    a = to_16k(audio)
    return "<em>Your recording. Jargon the models recognized is highlighted.</em>", render(base(a)), render(ft(a))


def stat(label, before, after, good=True):
    color = GOOD if good else "#b45309"
    return (f"<div style='flex:1;padding:14px 18px;border:1px solid #e5e7eb;border-radius:12px'>"
            f"<div style='font-size:.95em;opacity:.75'>{label}</div>"
            f"<div style='font-size:1.9em;font-weight:700'>{before} → <span style='color:{color}'>{after}</span></div></div>")


STATS = ("<div style='display:flex;gap:12px;flex-wrap:wrap'>"
         + stat("Jargon terms spelled right", f"{m['base']['term_accuracy']:.0%}", f"{m['finetuned']['term_accuracy']:.1%}")
         + stat("Word errors on jargon sentences", f"{m['base']['jargon_wer']:.1%}", f"{m['finetuned']['jargon_wer']:.1%}")
         + stat("Word errors on everyday speech (trade-off)", f"{m['base']['librispeech_wer']:.1%}",
                f"{m['finetuned']['librispeech_wer']:.1%}", good=False)
         + "</div><div style='opacity:.65;margin-top:6px;font-size:.9em'>Measured on held-out test clips: "
           "120 synthetic jargon sentences with voices and wording never seen in training, plus 73 real LibriSpeech clips.</div>")

with gr.Blocks(title="Teaching a speech model GPU jargon") as demo:
    gr.Markdown(
        "# Teaching a speech model GPU jargon\n"
        "**Cohere Transcribe 2 Nano** (450M parameters) usually writes *Run Pod*, *flash attention* and *Llama CPP*. "
        "We fine-tuned it on one A40 on Runpod so it writes **Runpod**, **FlashAttention** and **llama.cpp**. "
        "Below, the same audio goes through both models.")
    gr.HTML(STATS)

    with gr.Tabs():
        with gr.Tab("1 · Pick an example"):
            choice = gr.Radio(list(EXAMPLES), label="Choose a sentence to hear and transcribe", value=None)
            clip = gr.Audio(label="Audio (synthetic voice the model never trained on)", interactive=False)
        with gr.Tab("2 · Try your own voice"):
            gr.Markdown("Record **4 seconds or more**, e.g. *“We fine-tuned Qwen with QLoRA on a single H100, "
                        "then served it with vLLM on Runpod.”* Very short phrases can come back empty from the fine-tuned model.")
            mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Your recording")
            go = gr.Button("Transcribe with both models", variant="primary")

    said = gr.HTML()
    with gr.Row(equal_height=True):
        with gr.Column():
            gr.Markdown("### Before: base model")
            out_base = gr.HTML()
        with gr.Column():
            gr.Markdown("### After: fine-tuned on Runpod")
            out_ft = gr.HTML()

    choice.change(run_example, choice, [clip, said, out_base, out_ft])
    go.click(run_mic, mic, [said, out_base, out_ft])

demo.launch(server_name="0.0.0.0", server_port=7860, allowed_paths=[DATA],
            theme=gr.themes.Soft(primary_hue="violet"))
