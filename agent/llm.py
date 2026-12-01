"""Pluggable LLM backends. The agent logic never changes between them.
All backends decode GREEDILY (temperature 0) — the Table's build law for
this project: one deterministic pass, no sampling luck inside a 24 s
budget.

- ``torch`` (PRODUCTION / ROCm container, the primary path): transformers
  on the base image's OWN ROCm PyTorch, in-process, model loaded once and
  resident. This is deliberately not vLLM: vLLM's stock wheels risk
  dragging a CUDA torch over the mandated base image's ROCm torch (the
  official briefs' documented trap). If vLLM is ever adopted, it must
  first be proven inside the exact mandated base image.
- ``http``: any OpenAI-compatible endpoint (the vLLM stretch path, or an
  external server during development).
- ``llama_cpp`` (local CPU fallback): a small GGUF model in-process via
  llama.cpp, so the pipeline can be sample-tested without a GPU. NOT the
  submission configuration — the League contract requires real GPU use.

Selected with env vars:
  LLM_BACKEND=torch|http|llama_cpp     (default: torch)
  LLM_MODEL=/models/qwen3-4b-instruct-2507   (torch: local path or HF id)
  LLM_BASE_URL=http://localhost:8000/v1      (http backend)
  LLM_GGUF_PATH=models/qwen2.5-3b-instruct-q4_k_m.gguf  (llama_cpp)
"""
from __future__ import annotations

import os

import requests


class LLMError(RuntimeError):
    pass


class TorchLLM:
    """In-process transformers on the ambient PyTorch (ROCm in the
    container). Loads once; the instance is shared for the process life.

    Match 3 divergence from the Match 4 original: the ship checkpoint
    is a vision-language model (Qwen2.5-VL), whose config does not map
    to AutoModelForCausalLM. The loader therefore inspects the config:
    a checkpoint with a vision tower loads through the image-text
    class + AutoProcessor (text-only chat works through the same
    processor); a plain text checkpoint keeps the original CausalLM
    path. One model serves both the answering and (via vision.py) the
    index-time image transcription."""

    def __init__(self) -> None:
        import torch
        from transformers import AutoConfig

        model_id = os.environ.get(
            "LLM_MODEL", "/models/qwen2.5-vl-7b-instruct")
        self.torch = torch
        self.vl = False
        print(f"[llm] torch {torch.__version__} hip={torch.version.hip} "
              f"gpu_available={torch.cuda.is_available()}", flush=True)
        if not torch.cuda.is_available():
            print("[llm] WARNING: no GPU visible — CPU inference. This "
                  "does NOT meet the League contract (GPU use is gated).",
                  flush=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() \
            else torch.float32
        cfg = AutoConfig.from_pretrained(model_id)
        arch = (getattr(cfg, "architectures", None) or [""])[0]
        if hasattr(cfg, "vision_config") or "Vision" in arch \
                or "ImageText" in arch:
            from transformers import AutoProcessor
            try:
                from transformers import AutoModelForImageTextToText \
                    as AutoVL
            except ImportError:  # older transformers naming
                from transformers import AutoModelForVision2Seq as AutoVL
            self.vl = True
            self.tok = AutoProcessor.from_pretrained(model_id)
            self.model = AutoVL.from_pretrained(
                model_id, torch_dtype=dtype, device_map="auto")
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, device_map="auto")
        self.model.eval()
        print(f"[llm] model {model_id} loaded on {self.model.device} "
              f"(vl={self.vl})", flush=True)

    def chat(self, messages: list[dict], max_tokens: int = 400) -> str:
        torch = self.torch
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if self.vl:
            inputs = self.tok(text=[prompt], return_tensors="pt",
                              padding=True).to(self.model.device)
        else:
            inputs = self.tok(prompt, return_tensors="pt").to(
                self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,  # greedy — build law
                pad_token_id=getattr(self.tok, "eos_token_id", None)
                or self.tok.tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        decode = getattr(self.tok, "decode", None) \
            or self.tok.tokenizer.decode
        return decode(gen, skip_special_tokens=True)


class HttpLLM:
    def __init__(self) -> None:
        self.base = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
        self.model = os.environ.get("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
        self.key = os.environ.get("LLM_API_KEY", "not-needed")

    def chat(self, messages: list[dict], max_tokens: int = 400) -> str:
        try:
            resp = requests.post(
                f"{self.base}/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,  # greedy — build law
                    "max_tokens": max_tokens,
                },
                headers={"Authorization": f"Bearer {self.key}"},
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"HTTP LLM call failed: {exc!r}") from exc


class LlamaCppLLM:
    def __init__(self) -> None:
        from llama_cpp import Llama  # imported lazily; heavy

        path = os.environ.get(
            "LLM_GGUF_PATH", "models/qwen2.5-3b-instruct-q4_k_m.gguf"
        )
        if not os.path.exists(path):
            raise LLMError(f"GGUF model not found at {path}")
        self.llm = Llama(
            model_path=path,
            n_ctx=int(os.environ.get("LLM_N_CTX", "8192")),
            n_threads=int(os.environ.get("LLM_N_THREADS", "4")),
            verbose=False,
        )

    def chat(self, messages: list[dict], max_tokens: int = 400) -> str:
        out = self.llm.create_chat_completion(
            messages=messages, temperature=0.0, max_tokens=max_tokens
        )
        return out["choices"][0]["message"]["content"]


def make_llm() -> TorchLLM | HttpLLM | LlamaCppLLM:
    backend = os.environ.get("LLM_BACKEND", "torch")
    if backend == "torch":
        return TorchLLM()
    if backend == "http":
        return HttpLLM()
    if backend == "llama_cpp":
        return LlamaCppLLM()
    raise LLMError(f"Unknown LLM_BACKEND {backend!r}")
