"""Thin vLLM wrapper for Qwen3-VL. Generation is batched and greedy, so outputs are reproducible."""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image


def image_to_data_url(path: str | Path, max_side: int = 1024) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class VLM:
    def __init__(self, model: str, max_model_len: int = 8192, seed: int = 0):
        from vllm import LLM, SamplingParams  # imported lazily: only available in the vLLM image

        from .config import REVISIONS

        self.llm = LLM(
            model=model,
            revision=REVISIONS.get(model),
            tokenizer_revision=REVISIONS.get(model),
            max_model_len=max_model_len,
            limit_mm_per_prompt={"image": 1, "video": 0},
            gpu_memory_utilization=0.90,
            enforce_eager=True,          # skip CUDA-graph capture: faster start-up for a few hundred prompts
            seed=seed,
        )
        self.SamplingParams = SamplingParams

    def generate(self, image_paths: list[str], prompts: list[str], max_tokens: int = 512) -> list[str]:
        assert len(image_paths) == len(prompts)
        convs = [[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(p)}},
                {"type": "text", "text": t},
            ],
        }] for p, t in zip(image_paths, prompts)]
        params = self.SamplingParams(temperature=0.0, max_tokens=max_tokens, repetition_penalty=1.05)
        outs = self.llm.chat(convs, params, use_tqdm=True)
        return [o.outputs[0].text for o in outs]

    def close(self) -> None:
        """Stop vLLM's background engine process. Otherwise it can keep the Modal call from finishing."""
        import gc

        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception as e:  # best effort: internal API differs between vLLM versions
            print(f"[vlm] engine shutdown skipped: {type(e).__name__}")
        del self.llm
        gc.collect()
