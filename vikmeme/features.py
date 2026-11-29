"""Frozen-encoder feature extraction. It runs once, and the results are cached as .pt files.

Image (BLIP-2, Salesforce/blip2-itm-vit-g):
  blip2_vit      pooled ViT-g output, 1408-d. This is v_i in the MemeBLIP2 paper (Sec. 3.2).
  blip2_qformer  Q-Former query outputs, mean over 32 queries, 768-d (ablation).
Text:
  blip2_text     Q-Former text encoder [CLS], 768-d. This is u_i in the MemeBLIP2 paper (English
                 bert-base-uncased tokenizer: lowercases and STRIPS Vietnamese diacritics).
  visobert_*     uitnlp/visobert (Vietnamese social-media XLM-R), masked mean pooling, 768-d.
                 Used for the OCR text, each knowledge-note variant, and the raw evidence text.

Image + text (CLIP, openai/clip-vit-large-patch14, the MemeCLIP backbone; same weights as the
official repo's `clip.load("ViT-L/14")`, loaded through transformers):
  clip_image     image embedding WITH CLIP's visual projection, 768-d (what MemeCLIP's collator gives).
  clip_text      text transformer output at the EOT token, WITHOUT the text projection, 768-d.
  clip_prompts   2 x 1024 cosine-classifier initial weights, ids ("harmless", "harmful"):
                 normalize(normalize(encode_text("a photo of a {Benign,Harmful} Meme.")) @ visual.proj.T)

The ITM checkpoint is used instead of blip2-opt-2.7b because the OPT checkpoint's Q-Former has
no text embeddings, so it cannot encode text. The frozen ViT-g is shared by the BLIP-2 checkpoints.
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .config import REVISIONS

BLIP2_ID = "Salesforce/blip2-itm-vit-g"
VISOBERT_ID = "uitnlp/visobert"
CLIP_ID = "openai/clip-vit-large-patch14"
# MemeCLIP's class names for the 'hate' task (configs.py), in label order (harmless=0, harmful=1).
CLIP_CLASS_PROMPTS = ("a photo of a Benign Meme.", "a photo of a Harmful Meme.")


def save_features(path: str | Path, ids: list[str], feats: torch.Tensor) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": list(ids), "feats": feats.float().cpu()}, path)


def load_features(path: str | Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)  # no pickle code execution
    return {i: obj["feats"][k] for k, i in enumerate(obj["ids"])}


@torch.no_grad()
def blip2_features(image_paths: list[str], texts: list[str], device: str = "cuda", bs: int = 32):
    from transformers import Blip2ForImageTextRetrieval, Blip2Processor

    rev = REVISIONS[BLIP2_ID]
    proc = Blip2Processor.from_pretrained(BLIP2_ID, revision=rev)
    model = Blip2ForImageTextRetrieval.from_pretrained(BLIP2_ID, revision=rev, torch_dtype=torch.float16).to(device).eval()

    vit, qf, txt = [], [], []
    for s in range(0, len(image_paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in image_paths[s : s + bs]]
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device, torch.float16)
        vout = model.vision_model(pixel_values=pix)
        image_embeds = vout.last_hidden_state
        vit.append(vout.pooler_output.float().cpu())

        att = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=device)
        q = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
        qout = model.qformer(query_embeds=q, encoder_hidden_states=image_embeds,
                             encoder_attention_mask=att, return_dict=True)
        qf.append(qout.last_hidden_state.mean(dim=1).float().cpu())

        tok = proc.tokenizer(texts[s : s + bs], padding=True, truncation=True, max_length=64,
                             return_tensors="pt").to(device)
        temb = model.embeddings(input_ids=tok["input_ids"])
        tout = model.qformer(query_embeds=temb, query_length=0, attention_mask=tok["attention_mask"],
                             return_dict=True)
        txt.append(tout.last_hidden_state[:, 0, :].float().cpu())

    del model
    torch.cuda.empty_cache()
    return {"blip2_vit": torch.cat(vit), "blip2_qformer": torch.cat(qf), "blip2_text": torch.cat(txt)}


@torch.no_grad()
def clip_features(image_paths: list[str], texts: list[str], device: str = "cuda", bs: int = 64):
    from transformers import CLIPModel, CLIPProcessor

    rev = REVISIONS[CLIP_ID]
    proc = CLIPProcessor.from_pretrained(CLIP_ID, revision=rev)
    model = CLIPModel.from_pretrained(CLIP_ID, revision=rev).to(device).eval()   # fp32, like the repo

    img, txt = [], []
    for s in range(0, len(image_paths), bs):
        imgs = [Image.open(p).convert("RGB") for p in image_paths[s : s + bs]]
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        img.append(model.get_image_features(pixel_values=pix).float().cpu())
        tok = proc.tokenizer(texts[s : s + bs], padding="max_length", truncation=True, max_length=77,
                             return_tensors="pt").to(device)
        # pooler_output = final-LN hidden state at the EOT token, before text_projection.
        txt.append(model.text_model(**tok).pooler_output.float().cpu())

    tok = proc.tokenizer(list(CLIP_CLASS_PROMPTS), padding=True, return_tensors="pt").to(device)
    tf = torch.nn.functional.normalize(model.get_text_features(**tok), dim=-1)
    # visual_projection.weight is (768, 1024) = the repo's visual.proj.t()
    prompts = torch.nn.functional.normalize(tf @ model.visual_projection.weight, dim=-1).float().cpu()

    del model
    torch.cuda.empty_cache()
    return {"clip_image": torch.cat(img), "clip_text": torch.cat(txt)}, prompts


class ViSoBERT:
    def __init__(self, device: str = "cuda"):
        from transformers import AutoModel, AutoTokenizer

        rev = REVISIONS[VISOBERT_ID]
        self.tok = AutoTokenizer.from_pretrained(VISOBERT_ID, revision=rev)
        self.model = AutoModel.from_pretrained(VISOBERT_ID, revision=rev).to(device).eval()
        self.device = device

    @torch.no_grad()
    def encode(self, texts: list[str], max_length: int = 256, bs: int = 64) -> torch.Tensor:
        out = []
        for s in range(0, len(texts), bs):
            batch = [t if t.strip() else "." for t in texts[s : s + bs]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length,
                           return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu())
        return torch.cat(out)
