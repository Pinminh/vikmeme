"""Paths and run-level settings shared by every stage.

Two run profiles exist:
  * "smoke": a handful of memes, a small VLM, 1 epoch. It proves the pipeline runs end to end.
  * "full":  all 535 memes, Qwen3-VL-8B-Instruct, the full experiment grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath

VOL_ROOT = PurePosixPath("/vol")
DATA_DIR = VOL_ROOT / "data"          # train.json, dev.json, test.json, images/
HF_HOME = VOL_ROOT / "hf"             # Hugging Face model cache
KB_DIR = VOL_ROOT / "kb"              # slang.json, toxic.json (built once, shared by runs)
CACHE_DIR = VOL_ROOT / "cache"        # cached Wikipedia / Serper responses (shared by runs)
RUNS_DIR = VOL_ROOT / "runs"

SPLITS = ("train", "dev", "test")

# Exact upstream revisions (pinned 2026-11-27), so every run downloads byte-identical models and data.
# To upgrade one, change its hash here and re-run the affected stages with --force.
REVISIONS = {
    "Salesforce/blip2-itm-vit-g": "520bf73fd0ef6ccce791cd3f06908040aef2d8cc",
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "uitnlp/visobert": "80164d176be1df83c1c6ded102ae222efa10d6fb",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
}
KB_SOURCES = {
    "vilexnorm": "https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/1070c6b9b00830fad278f48d9797df9ae1c942ac/data/{split}.csv",
    "vihos": "https://huggingface.co/datasets/phusroyal/ViHOS/resolve/d465cb3b2a3f23fb0fb4a95687d80d2f6a0ccf2b/{path}",
    "vihsd": "https://huggingface.co/datasets/visolex/ViHSD/resolve/eb9ed6e03f5316436c11bdcace4c55e0e4e75623/ViHSD.csv",
}

# Knowledge-note variants. Each one is one VLM pass over every meme.
#   noret      : the VLM writes the note from the image + OCR only (no retrieved evidence)
#   full       : all evidence sources
#   minus_<s>  : all sources except <s>  (source ablation)
EVIDENCE_SOURCES = ("slang", "toxic", "wiki", "web")
ALL_NOTE_VARIANTS = ("noret", "full") + tuple(f"minus_{s}" for s in EVIDENCE_SOURCES)


@dataclass
class RunConfig:
    name: str
    vlm_model: str
    max_memes_per_split: int | None      # None = all memes
    note_variants: tuple[str, ...]
    max_search_queries: int              # Serper queries per meme
    max_wiki_entities: int               # Wikipedia lookups per meme
    seeds: tuple[int, ...]               # default training seeds; override with --seeds
    lrs: tuple[float, ...]               # default learning rate(s); override with --lr
    epochs: int
    experiments: tuple[str, ...] = field(default=())  # empty = all experiments in experiments.py

    @property
    def run_dir(self) -> PurePosixPath:
        return RUNS_DIR / self.name

    @property
    def knowledge_dir(self) -> PurePosixPath:
        return self.run_dir / "knowledge"

    @property
    def features_dir(self) -> PurePosixPath:
        return self.run_dir / "features"

    @property
    def results_dir(self) -> PurePosixPath:
        return self.run_dir / "results"


RUNS: dict[str, RunConfig] = {
    "smoke": RunConfig(
        name="smoke",
        vlm_model="Qwen/Qwen3-VL-2B-Instruct",
        max_memes_per_split=8,
        note_variants=("noret", "full"),
        max_search_queries=1,
        max_wiki_entities=1,
        seeds=(0,),
        lrs=(1e-4,),
        epochs=1,
        experiments=("E1_memeblip2", "E5_evidence_only", "E6_full", "memeclip", "memeclip_full"),
    ),
    "full": RunConfig(
        name="full",
        # Same checkpoint as the team's Qwen3-VL prompting baseline, so the comparison is fair.
        vlm_model="Qwen/Qwen3-VL-8B-Instruct",
        max_memes_per_split=None,
        note_variants=ALL_NOTE_VARIANTS,
        max_search_queries=3,
        max_wiki_entities=3,
        # One seed and one lr by default. The experimenter adds seeds explicitly (--seeds 0,1,2).
        seeds=(0,),
        lrs=(1e-4,),
        epochs=30,
    ),
}


def get_run(name: str) -> RunConfig:
    if name not in RUNS:
        raise KeyError(f"Unknown run '{name}'. Choose one of: {sorted(RUNS)}")
    return RUNS[name]
