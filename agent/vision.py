"""Vision extraction: read each corpus image ONCE, at index time.

Two of the ten sample questions are answerable only from images (a pin
diagram, an asset label), and the brief is explicit that some graded
answers appear ONLY as text printed inside an image. The design pays
the vision cost inside --index (charged to the generous startup
budget): the VLM transcribes each image, the transcription becomes a
searchable passage sourced to the image file, and per-question work
stays text-only inside its 30 s budget.

Backend: the production torch backend with a vision-language model
(LLM_MODEL pointing at a VL checkpoint, e.g. Qwen2.5-VL). Any failure
per image is raised to the indexer, which records the file as skipped
and keeps walking — a failed transcription must not kill the corpus.
The local CPU backend (llama_cpp, text-only) supplies no extractor:
images are recorded vision_pending and their questions abstain, which
the sample report shows honestly rather than papering over.
"""
from __future__ import annotations

import os
from pathlib import Path

VISION_PROMPT = (
    "Transcribe ALL text visible in this image exactly — every label, "
    "name, number, code and value, including text inside diagrams and "
    "tables. Keep identifiers exactly as printed (for example pin "
    "names like THERM_ALERT# and their assignments like B14). After "
    "the transcription, add one line beginning 'VALUES:' listing each "
    "name=value pair the image states."
)


class TorchVisionExtractor:
    """Loads the VL model once (during --index) and transcribes images."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVL
        except ImportError:  # older transformers naming
            from transformers import AutoModelForVision2Seq as AutoVL

        model_id = os.environ.get(
            "LLM_MODEL", "/models/qwen2.5-vl-7b-instruct")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoVL.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available()
            else torch.float32,
            device_map="auto",
        )
        self.model.eval()
        print(f"[vision] model {model_id} loaded", flush=True)

    def __call__(self, path: Path) -> str:
        from PIL import Image

        image = Image.open(path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": VISION_PROMPT},
            ],
        }]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt",
            padding=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=512,
                                      do_sample=False)
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(gen, skip_special_tokens=True)


class OllamaVisionExtractor:
    """Local-eval vision via Ollama's native chat API (the server
    behind the ``http`` backend). Lets the vision path be MEASURED on
    a local GPU box (e.g. a quantized Qwen2.5-VL on a GTX 1080) with
    the exact production flow — transcribe once at index time, answer
    from text. The production container uses TorchVisionExtractor;
    scores measured with this extractor are labeled with the Ollama
    model that produced them, never presented as the container's."""

    def __init__(self) -> None:
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        self.root = base[:-3] if base.endswith("/v1") else base
        self.model = os.environ.get(
            "LLM_VISION_MODEL",
            os.environ.get("LLM_MODEL", "qwen2.5vl:7b"))

    def __call__(self, path: Path) -> str:
        import base64

        import requests

        img = base64.b64encode(Path(path).read_bytes()).decode()
        resp = requests.post(
            f"{self.root}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": VISION_PROMPT,
                              "images": [img]}],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=600,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def make_vision_extractor():
    """Return a callable extractor, or None when the configured backend
    has no vision capability (recorded honestly at index time)."""
    backend = os.environ.get("LLM_BACKEND", "torch")
    if os.environ.get("LLM_VISION", "1") == "0":
        return None
    if backend == "torch":
        return TorchVisionExtractor()
    if backend == "http":
        return OllamaVisionExtractor()
    return None
