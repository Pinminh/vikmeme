"""The experiment grid. Each entry names the cached features it uses and the head settings.

Feature names map to files in <run>/features/<name>.pt (see features stage in modal_app.py):
  blip2_vit, blip2_qformer, blip2_text, visobert_ocr,
  visobert_note_<variant>  (variant in config.ALL_NOTE_VARIANTS),
  visobert_evidence_full   (raw retrieved evidence, no VLM note)
  clip_image, clip_text    frozen CLIP ViT-L/14 features (MemeCLIP backbone)

Two backbones share the same plug-in knowledge module (model.KnowledgeInjector):
  memeblip2  the E* rows (unchanged, so results already on the Volume stay valid)
  memeclip   the memeclip_* rows. They mirror the E* ladder, but keep CLIP's own text encoder
             for the OCR text and MemeCLIP's published training recipe (train.default_train_config).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    name: str
    description: str
    image_feat: str = "blip2_vit"
    text_feat: str = "visobert_ocr"
    know_feat: str | None = None
    fusion: str = "none"
    multitask: bool = True
    class_weight: bool = True
    backbone: str = "memeblip2"


def _clip(name, description, **kw) -> "Experiment":
    return Experiment(name, description, image_feat="clip_image", text_feat="clip_text", backbone="memeclip", **kw)


EXPERIMENTS: dict[str, Experiment] = {e.name: e for e in [
    # --- baselines -------------------------------------------------------------------------
    Experiment("E1_memeblip2", "MemeBLIP2 reimplementation (BLIP-2 text encoder, binary only)",
               text_feat="blip2_text", multitask=False, class_weight=False),
    Experiment("E2_visobert", "+ Vietnamese text encoder (ViSoBERT), binary only",
               multitask=False, class_weight=False),
    Experiment("E3_visobert_mt", "+ class weights + type/target auxiliary heads"),
    # --- knowledge injection ---------------------------------------------------------------
    Experiment("E4_note_noret", "+ VLM note written WITHOUT retrieval (VLM's own knowledge)",
               know_feat="visobert_note_noret", fusion="gate"),
    Experiment("E5_evidence_only", "+ retrieved evidence encoded directly (no VLM note)",
               know_feat="visobert_evidence_full", fusion="gate"),
    Experiment("E6_full", "FULL: retrieval-grounded VLM note + gated fusion + multi-task",
               know_feat="visobert_note_full", fusion="gate"),
    # --- source ablations (full minus one source) ------------------------------------------
    Experiment("E7a_minus_slang", "full - ViLexNorm slang", know_feat="visobert_note_minus_slang", fusion="gate"),
    Experiment("E7b_minus_toxic", "full - ViHOS/ViHSD lexicon", know_feat="visobert_note_minus_toxic", fusion="gate"),
    Experiment("E7c_minus_wiki", "full - Wikipedia", know_feat="visobert_note_minus_wiki", fusion="gate"),
    Experiment("E7d_minus_web", "full - Serper web search", know_feat="visobert_note_minus_web", fusion="gate"),
    # --- design ablations ------------------------------------------------------------------
    Experiment("E8_concat", "full, concat fusion instead of gate", know_feat="visobert_note_full", fusion="concat"),
    Experiment("E9_no_mt", "full, binary head only", know_feat="visobert_note_full", fusion="gate", multitask=False),
    Experiment("E10_qformer_img", "full, Q-Former image features instead of ViT-g",
               image_feat="blip2_qformer", know_feat="visobert_note_full", fusion="gate"),
    # --- content-aware gate (normalised input + meme-note agreement), see model.py --------------
    Experiment("blip2_full_xgate", "FULL with the content-aware gate (MemeBLIP2)",
               know_feat="visobert_note_full", fusion="xgate"),
    # --- MemeCLIP backbone + the same knowledge module ----------------------------------------
    _clip("memeclip", "MemeCLIP reimplementation (CLIP text encoder, binary only)",
          multitask=False, class_weight=False),
    _clip("memeclip_mt", "MemeCLIP + class weights + type/target auxiliary heads"),
    _clip("memeclip_note_noret", "MemeCLIP + VLM note written WITHOUT retrieval",
          know_feat="visobert_note_noret", fusion="gate"),
    _clip("memeclip_evidence_only", "MemeCLIP + retrieved evidence encoded directly (no VLM note)",
          know_feat="visobert_evidence_full", fusion="gate"),
    _clip("memeclip_full", "MemeCLIP FULL: retrieval-grounded VLM note + gated fusion + multi-task",
          know_feat="visobert_note_full", fusion="gate"),
    _clip("memeclip_minus_slang", "MemeCLIP full - ViLexNorm slang", know_feat="visobert_note_minus_slang", fusion="gate"),
    _clip("memeclip_minus_toxic", "MemeCLIP full - ViHOS/ViHSD lexicon", know_feat="visobert_note_minus_toxic", fusion="gate"),
    _clip("memeclip_minus_wiki", "MemeCLIP full - Wikipedia", know_feat="visobert_note_minus_wiki", fusion="gate"),
    _clip("memeclip_minus_web", "MemeCLIP full - Serper web search", know_feat="visobert_note_minus_web", fusion="gate"),
    _clip("memeclip_concat", "MemeCLIP full, concat fusion instead of gate", know_feat="visobert_note_full", fusion="concat"),
    _clip("memeclip_no_mt", "MemeCLIP full, binary head only", know_feat="visobert_note_full", fusion="gate",
          multitask=False),
    _clip("memeclip_full_xgate", "MemeCLIP FULL with the content-aware gate",
          know_feat="visobert_note_full", fusion="xgate"),
]}


def required_features(names) -> set[str]:
    feats = set()
    for n in names:
        e = EXPERIMENTS[n]
        feats |= {e.image_feat, e.text_feat} | ({e.know_feat} if e.know_feat else set())
        if e.backbone == "memeclip":
            feats.add("clip_prompts")      # cosine-classifier initial weights (2 rows, not per meme)
    return feats
