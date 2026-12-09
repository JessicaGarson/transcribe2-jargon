# Cohere Transcribe 2 Nano: GPU and ML jargon fine-tune on Runpod

This project fully fine-tunes [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), a 450M-parameter model released 2026-12-07 under Apache 2.0. The goal is to write GPU and ML terms the way the industry spells them: Runpod, vLLM, llama.cpp, FlashAttention, TensorRT-LLM, GPT-OSS, and so on. A Gradio app compares the base and fine-tuned models side by side.

## Files

| File | What it does |
|---|---|
| `jargon.py` | The vocabulary, with written labels and how each term is spoken. It also holds the sentence templates, the train/test split of voices and templates, and the scoring helpers. |
| `make_replay.py` | Streams real LibriSpeech train-clean-100 clips and labels them with the base model (self-distillation replay). `MAX_SEC` and `REPLAY_NAME` env vars build the short-clip set. |
| `make_data.py` | Synthesizes training and test speech with Kokoro TTS (`hexgrad/Kokoro-82M`). Train: 1,500 clips from 32 templates and 12 voices, half of them with added noise. Test: 120 clips from 8 templates and 3 voices that training never sees. |
| `train.py` | Full fine-tune, no LoRA. It follows the transformers `cohere_asr_v2` training recipe (transcript in the assistant turn, `output_labels=True`). Defaults: AdamW, lr 1e-5, 2 epochs, effective batch size 8, bf16 autocast (v3 used `EPOCHS=1 LR=5e-6`). Mixes in every `replay*.jsonl`. |
| `evaluate.py` | Compares base and fine-tuned models on term accuracy and WER for the held-out jargon set. It also checks WER on LibriSpeech to confirm general English didn't get worse. |
| `asr.py` | A small inference wrapper. |
| `app.py` | Gradio demo on port 7860: microphone or upload, both models side by side, jargon highlighted. |

## Run it on a Runpod pod

Pod: the `runpod-torch-v280` template on one A40 (Secure Cloud, $0.59/hr), with port `7860/http` exposed.

```bash
apt-get update && apt-get install -y espeak-ng ffmpeg
pip install --break-system-packages "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" \
    kokoro soundfile jiwer gradio accelerate datasets
export HF_HOME=/workspace/hf-cache
cd /workspace/app
python3 make_data.py      # ~5 min
python3 make_replay.py                                             # 600 replay clips
REPLAY_NAME=replay_short MAX_SEC=8 N_REPLAY=400 python3 make_replay.py   # short clips
EPOCHS=1 LR=5e-6 python3 train.py   # v3 settings, ~12 min
python3 evaluate.py       # writes /workspace/data/eval.json
python3 app.py            # https://<pod-id>-7860.proxy.runpod.net
```

## Gotchas found along the way (transformers main, Dec 2026)

- **Transcripts get cut off at 20 tokens.** The model repo has no `generation_config.json`, so `generate()` uses the default `max_length=20`. Pass `max_new_tokens`.
- **Kernel trust error.** transformers main tries to load Hub kernels (`kernels-community/activation`), and loading fails with a trust error. Pass `use_kernels=False` to `from_pretrained`.
- **Hugging Face 429s.** Hugging Face rate-limited requests on launch week. Once the model is cached, set `HF_HUB_OFFLINE=1`.
- **Training clips must be 30 seconds or shorter.** The processor rejects longer audio in training mode.
- **`datasets` audio decoding needs `torchcodec`.** `evaluate.py` sidesteps this by casting to `Audio(decode=False)` and reading the bytes with soundfile.

## Results

All runs: one A40, full fine-tune starting from the base model each time. The test set uses 120 held-out synthetic clips, with voices and sentence templates never seen in training. The general-English check uses the 73-clip LibriSpeech dev-clean sample `hf-internal-testing/librispeech_asr_dummy`.

| Run | Training data | Jargon terms right | Jargon WER | LibriSpeech WER | Blank outputs (of 73) |
|---|---|---|---|---|---|
| Base Nano | n/a | 59% | 20.4% | 3.7% | 0 |
| v1 | 1,500 TTS jargon clips, 2 epochs, lr 1e-5 | 100% | 1.3% | 19.0% | several, including a 30 s clip |
| v2 | v1 data + 600 LibriSpeech replay clips (mean 13 s), 1 epoch, lr 5e-6 | 97% | 3.1% | 31.0% | 7 + 1 repetition loop |
| **v3** | v2 data + 400 short replay clips (≤ 8 s), 1 epoch, lr 5e-6 | **97.5%** | **2.6%** | **7.8%** | **4** |

What went wrong with only synthetic data: the model learned that "audio = one short jargon sentence". On real speech it then stopped early, returned nothing, or looped. Replay clips fix most of that. They're real LibriSpeech audio labeled with the **base model's own transcripts**, so the model keeps its existing behavior and punctuation style. Short replay clips mattered most, because the failures were on short real utterances.

The remaining gap in v3: 4 of 73 real clips under 4 seconds ("The twenties", "Kaliko hesitated") come back empty. Excluding those, v3 is on par with base. Padding short audio with silence does **not** help; it makes the model drop leading words. The next things to try are more short real speech in the replay mix, or fewer and gentler jargon steps.

## Caveat

The training audio is all synthetic, from Kokoro TTS. The test set uses held-out voices and sentences, but real recorded speech is the real test. Try the microphone in the demo.
