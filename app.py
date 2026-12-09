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
from jargon import ALL_TERMS

DATA = os.environ.get("DATA_DIR", "/workspace/data")
base, ft = ASR(BASE), ASR(FINETUNED)
ev = json.load(open(f"{DATA}/eval.json"))
m = ev["metrics"]

TERM_RE = re.compile("|".join(re.escape(t) for t in ALL_TERMS), re.IGNORECASE)


def highlight(text):
    if not text.strip():
        return "<div style='opacity:.6'><em>(empty transcript)</em></div>"
    out, last = [], 0
    for mt in TERM_RE.finditer(text):
        out.append(html.escape(text[last:mt.start()]))
        out.append(f"<mark style='background:#7c3aed33;color:inherit;padding:0 3px;border-radius:4px'>"
                   f"{html.escape(mt.group())}</mark>")
        last = mt.end()
    out.append(html.escape(text[last:]))
    return f"<div style='font-size:1.15em;line-height:1.6'>{''.join(out)}</div>"


def to_16k(audio):
    if isinstance(audio, str):
        return audio
    sr, wav = audio
    wav = torch.as_tensor(wav).float()
    if wav.abs().max() > 1.0:
        wav = wav / 32768.0
    if wav.ndim == 2:
        wav = wav.mean(-1)
    return AF.resample(wav, sr, 16000).numpy() if sr != 16000 else wav.numpy()


def run(audio):
    if audio is None:
        return "", ""
    a = to_16k(audio)
    return highlight(base(a)), highlight(ft(a))


examples = [[s["audio"]] for s in ev["samples"] if s["base"] != s["finetuned"]][:8]

READ_ALOUD = """Try reading one of these into the mic:
- *We fine-tuned Qwen with QLoRA on a single H100, then served it with vLLM on Runpod.*
- *Quantize DeepSeek to FP8 and check TTFT on the L40S.*
- *FlashBoot and the KV cache made SGLang way faster on our B200 pods.*"""

with gr.Blocks(title="Transcribe 2 Nano: jargon fine-tune", theme=gr.themes.Soft(primary_hue="violet")) as demo:
    gr.Markdown(
        "# Cohere Transcribe 2 Nano, fine-tuned for GPU and ML jargon\n"
        "Same 450M model, before and after a full fine-tune on Runpod. Jargon terms are highlighted.\n\n"
        f"| Held-out test set | Base | Fine-tuned |\n|---|---|---|\n"
        f"| Jargon term accuracy | {m['base']['term_accuracy']:.0%} | **{m['finetuned']['term_accuracy']:.0%}** |\n"
        f"| WER on jargon sentences | {m['base']['jargon_wer']:.1%} | **{m['finetuned']['jargon_wer']:.1%}** |\n"
        f"| WER on LibriSpeech (regression check) | {m['base']['librispeech_wer']:.1%} | {m['finetuned']['librispeech_wer']:.1%} |"
    )
    with gr.Row():
        audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak or upload audio")
        gr.Markdown(READ_ALOUD)
    btn = gr.Button("Transcribe with both", variant="primary")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Base Nano")
            out_base = gr.HTML()
        with gr.Column():
            gr.Markdown("### Fine-tuned Nano")
            out_ft = gr.HTML()
    btn.click(run, audio, [out_base, out_ft])
    gr.Examples(examples, inputs=audio, outputs=[out_base, out_ft], fn=lambda p: run(p),
                label="Held-out clips (voices and sentences never seen in training)")

demo.launch(server_name="0.0.0.0", server_port=7860, allowed_paths=[DATA])
