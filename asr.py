import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

BASE = "CohereLabs/cohere-transcribe-2.0-nano"
FINETUNED = "/workspace/outputs/nano-jargon"


class ASR:
    def __init__(self, model_id):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()

    @torch.inference_mode()
    def __call__(self, audio, language="en"):
        """audio: file path, URL, or 16 kHz mono float numpy array."""
        inputs = self.processor.apply_transcription_request(audio, language=language).to(
            self.model.device, dtype=self.model.dtype)
        # The repo has no generation_config.json, so generate() would stop at 20 tokens.
        out = self.model.generate(**inputs, max_new_tokens=256)
        return self.processor.decode(out, skip_special_tokens=True,
                                     audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
