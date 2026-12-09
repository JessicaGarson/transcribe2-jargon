"""GPU / ML jargon vocabulary: (written form used as the label, spoken form fed to TTS)."""
import random
import re

VOCAB = {
    "GPU": [("H100", "H one hundred"), ("H200", "H two hundred"), ("B200", "B two hundred"),
            ("A100", "A one hundred"), ("A40", "A forty"), ("L40S", "L forty S"),
            ("RTX 4090", "R T X forty ninety"), ("RTX 5090", "R T X fifty ninety"),
            ("MI300X", "M I three hundred X"), ("GB200", "G B two hundred")],
    "SERVE": [("vLLM", "V L L M"), ("SGLang", "S G Lang"), ("TensorRT-LLM", "Tensor R T L L M"),
              ("llama.cpp", "llama C P P"), ("Ollama", "Oh llama"), ("Triton", "Triton")],
    "TRAIN": [("PyTorch", "Pie torch"), ("Axolotl", "Axe oh lot ul"), ("Unsloth", "Un sloth"),
              ("DeepSpeed", "Deep speed"), ("FlashAttention", "Flash attention"), ("NCCL", "nickel")],
    "MODEL": [("Qwen", "Chwen"), ("DeepSeek", "Deep seek"), ("Llama", "Llama"), ("Mistral", "Mistral"),
              ("Gemma", "Jemma"), ("GPT-OSS", "G P T O S S"), ("Kimi", "Kimmy")],
    "TECH": [("LoRA", "Lora"), ("QLoRA", "Q Lora"), ("DPO", "D P O"), ("GRPO", "G R P O"),
             ("RLHF", "R L H F"), ("FSDP", "F S D P")],
    "FMT": [("bf16", "B F sixteen"), ("FP8", "F P eight"), ("FP4", "F P four"), ("GGUF", "G G U F"),
            ("AWQ", "A W Q"), ("GPTQ", "G P T Q")],
    "INFRA": [("FlashBoot", "Flash boot"), ("ComfyUI", "Comfy U I"), ("NVLink", "N V link"),
              ("InfiniBand", "Infini band"), ("CUDA", "Cooda"), ("ROCm", "Rock M"), ("KV cache", "K V cache")],
}

# "Runpod" is always spoken as "Run pod"; it appears literally in many templates.
FIXED = [("Runpod", "Run pod"), ("TTFT", "T T F T")]

TRAIN_TEMPLATES = [
    "We fine-tuned {MODEL} with {TECH} on a single {GPU}.",
    "Spin up a {GPU} pod on Runpod and install {SERVE}.",
    "The {MODEL} checkpoint is quantized to {FMT} so it fits on an {GPU}.",
    "Our training script uses {TRAIN} and {TECH} adapters.",
    "Deploy the model with {SERVE} on a Runpod serverless endpoint.",
    "{INFRA} cut our cold start time in half.",
    "Switch the precision to {FMT} and rerun the benchmark on the {GPU}.",
    "Is {SERVE} faster than {SERVE2} for {MODEL}?",
    "I merged the {TECH} weights back into {MODEL} before exporting to {FMT}.",
    "The cluster uses {INFRA} between every {GPU} node.",
    "Run {TRAIN} with {TECH} and log the loss every ten steps.",
    "Runpod has {GPU} and {GPU2} capacity in that region.",
    "We measured TTFT for {MODEL} on {SERVE}.",
    "Can I run {MODEL} in {FMT} with {SERVE2}?",
    "Install {TRAIN} first, then point it at the {MODEL} weights.",
    "After {TECH} training, the adapter is only a few hundred megabytes.",
    "The {INFRA} setting on Runpod is enabled by default.",
    "Compare {GPU} and {GPU2} throughput with {SERVE}.",
    "{MODEL} was trained with {TECH} after supervised fine-tuning.",
    "Load the {FMT} file into {SERVE} and set the context length.",
    "My {TRAIN} job crashed with an out of memory error on the {GPU}.",
    "Use {TECH} if you only have one {GPU}.",
    "We serve {MODEL} with {SERVE} and cache prompts in the {INFRA}.",
    "The {GPU} pods on Runpod come with {INFRA} preinstalled.",
    "Try {TRAIN} for faster {TECH} fine-tuning.",
    "Export {MODEL} to {FMT} for local inference with {SERVE}.",
    "Benchmark TTFT on an {GPU} running {SERVE}.",
    "Swap the base model for {MODEL} and keep the {TECH} config.",
    "A {GPU} has enough memory for {MODEL} in {FMT}.",
    "The {INFRA} build failed, so we pinned the image on Runpod.",
    "Ask Runpod support about {GPU} availability.",
    "{SERVE} supports {FMT} weights for {MODEL}.",
]

# Held-out templates: never seen during training.
TEST_TEMPLATES = [
    "Last night I trained {MODEL} using {TECH} on a {GPU} from Runpod.",
    "Does {SERVE} work with {FMT} checkpoints yet?",
    "Please move the {TRAIN} run to the {GPU2} pod.",
    "Our demo streams {MODEL} through {SERVE} with {INFRA}.",
    "The team picked {TECH} over full fine-tuning to save money.",
    "Runpod quoted us a price for eight {GPU} cards with {INFRA}.",
    "Convert the {MODEL} weights to {FMT} before uploading them.",
    "If {SERVE} is slow, check TTFT and the {GPU} utilization.",
]

TRAIN_VOICES = ["af_heart", "af_bella", "af_sarah", "af_sky", "am_adam", "am_michael",
                "am_puck", "am_echo", "af_kore", "am_eric", "am_liam", "bf_emma"]
TEST_VOICES = ["af_nova", "am_onyx", "bm_george"]

# Every written jargon term, for term-accuracy scoring and highlighting in the demo.
ALL_TERMS = sorted({w for items in VOCAB.values() for w, _ in items} | {w for w, _ in FIXED},
                   key=len, reverse=True)


def fill(template, rng):
    """Return (label_text, spoken_text, terms_used)."""
    label, spoken, terms = template, template, []
    for slot in re.findall(r"\{(\w+?)\}", template):
        cat = slot.rstrip("2")
        w, s = rng.choice(VOCAB[cat])
        label = label.replace("{%s}" % slot, w, 1)
        spoken = spoken.replace("{%s}" % slot, s, 1)
        terms.append(w)
    for w, s in FIXED:
        if w in label:
            spoken = spoken.replace(w, s)
            terms.append(w)
    return label, spoken, terms


def terms_hit(terms, hyp):
    """How many reference jargon terms appear in the hypothesis with the right spelling.

    Case-insensitive (BF16 == bf16, VLLM == vLLM), but spacing and punctuation must
    match: "Run Pod" != "Runpod", "flash attention" != "FlashAttention", "Llama CPP" != "llama.cpp".
    """
    h = hyp.lower()
    return sum(bool(re.search(r"(?<![\w.-])" + re.escape(t.lower()) + r"(?![\w-])", h)) for t in terms)


def normalize(s):
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^\w\s.]", " ", s)
    s = re.sub(r"(?<!\w)\.|\.(?!\w)", " ", s)
    return " ".join(s.split())


if __name__ == "__main__":
    rng = random.Random(0)
    for t in TRAIN_TEMPLATES[:3] + TEST_TEMPLATES[:2]:
        print(fill(t, rng))
