"""ViK-MemeBLIP2 pipeline on Modal.

Usage (see README.md for the full guide):
    modal run modal_app.py --stage test                      # unit tests, in a CPU container
    modal run modal_app.py --stage upload --data-dir <path/to/sample-data>
    modal run modal_app.py --stage all --run smoke
    modal run modal_app.py --stage all --run full
    modal run modal_app.py --stage train --run full --only E6_full,E1_memeblip2

Stages, in order: kb -> entities -> retrieve -> notes -> features -> train -> report
(`all` runs every stage in order. `upload` is separate and only needed once per Modal account.)
Every stage skips work that is already on the Volume. Pass --force to redo it.

GPU types can be overridden with environment variables when launching:
    VIKMEME_VLM_GPU   (default H100)  used by the entities and notes stages (Qwen3-VL via vLLM)
    VIKMEME_FEAT_GPU  (default H100)  used by the features stage (BLIP-2 + ViSoBERT)

Training uses one seed and one lr by default. Add more explicitly: --seeds 0,1,2  --lr 5e-5,1e-4
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import modal

HERE = Path(__file__).parent
VOLUME_NAME = os.environ.get("VIKMEME_VOLUME", "vikmeme")
VLM_GPU = os.environ.get("VIKMEME_VLM_GPU", "H100")
FEAT_GPU = os.environ.get("VIKMEME_FEAT_GPU", "H100")

app = modal.App("vikmeme")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
VOLS = {"/vol": vol}
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}

# Images: versions are pinned so the teammate's run matches the smoke test.
light_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("requests==2.32.3", "pandas==2.2.3", "numpy==2.1.3")
    .env(ENV)
    .add_local_python_source("vikmeme")
)
vlm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.11.0", "transformers==4.57.1", "pillow==11.3.0", "requests==2.32.3")
    .env(ENV)
    .add_local_python_source("vikmeme")
)
_torch_base = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0", "transformers==4.57.1", "sentencepiece==0.2.0", "protobuf==5.29.3",
        "scikit-learn==1.5.2", "numpy==2.1.3", "pillow==11.3.0", "requests==2.32.3",
    )
    .env(ENV)
)
torch_image = _torch_base.add_local_python_source("vikmeme")
# Unit tests run in the cloud, so the local machine never needs torch.
test_image = (
    _torch_base.uv_pip_install("pytest==8.3.4")
    .add_local_python_source("vikmeme")
    .add_local_dir(HERE / "tests", "/root/tests")
    .add_local_file(HERE / "pyproject.toml", "/root/pyproject.toml")
)

# SERPER_API_KEY comes from a .env file. The search starts in this folder and walks upward.
serper_secret = modal.Secret.from_dotenv(__file__)


# ============================================================================ helpers
def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _stale(output, *inputs) -> bool:
    """True if `output` is missing or older than any existing input (so the stage must be redone)."""
    out = Path(output)
    if not out.exists():
        return True
    t = out.stat().st_mtime
    return any(Path(i).exists() and Path(i).stat().st_mtime > t for i in inputs)


def _memes(run):
    """Every meme of the run, from all splits, as (sample, image_path) pairs."""
    from vikmeme.config import DATA_DIR
    from vikmeme.data import load_all

    data = load_all(DATA_DIR, run.max_memes_per_split)
    return [(s, str(DATA_DIR / "images" / s["image"])) for split in ("train", "dev", "test") for s in data[split]]


# ============================================================================ stages
@app.function(image=light_image, volumes=VOLS, timeout=3600)
def build_kb(force: bool = False) -> dict:
    """Build the slang map (ViLexNorm) and the toxic lexicon (ViHOS + ViHSD). Shared by all runs."""
    import io

    import pandas as pd
    import requests

    from vikmeme.config import DATA_DIR, KB_DIR, KB_SOURCES
    from vikmeme.data import load_all, ocr_text
    from vikmeme.lexicon import build_slang_map, build_toxic_lexicon, match_terms

    slang_p, toxic_p = Path(KB_DIR) / "slang.json", Path(KB_DIR) / "toxic.json"
    if slang_p.exists() and toxic_p.exists() and not force:
        print("KB already built; use --force to rebuild")
        return json.loads((Path(KB_DIR) / "meta.json").read_text(encoding="utf-8"))

    def csv(url):
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return pd.read_csv(io.StringIO(r.content.decode("utf-8")))

    lexnorm = pd.concat([csv(KB_SOURCES["vilexnorm"].format(split=s)) for s in ("train", "dev", "test")])
    lexnorm = lexnorm.dropna(subset=["original", "normalized"])
    slang = build_slang_map(list(zip(lexnorm["original"].astype(str), lexnorm["normalized"].astype(str))))

    vihos = pd.concat([csv(KB_SOURCES["vihos"].format(path=p)) for p in
                       ("train_span_extraction/train.csv", "train_span_extraction/dev.csv", "test/test.csv")])
    vihos = vihos.dropna(subset=["content"])
    vihos_rows = [(str(c), json.loads(s) if isinstance(s, str) else [])
                  for c, s in zip(vihos["content"], vihos["index_spans"])]
    vihsd = csv(KB_SOURCES["vihsd"]).dropna(subset=["free_text", "label_id"])
    vihsd_rows = [(str(t), int(l)) for t, l in zip(vihsd["free_text"], vihsd["label_id"])]
    toxic = build_toxic_lexicon(vihos_rows, vihsd_rows)

    Path(KB_DIR).mkdir(parents=True, exist_ok=True)
    slang_p.write_text(json.dumps(slang, ensure_ascii=False, indent=1), encoding="utf-8")
    toxic_p.write_text(json.dumps(toxic, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    memes = [s for split in load_all(DATA_DIR).values() for s in split]
    hits_s = Counter(t for s in memes for t in match_terms(ocr_text(s), slang))
    hits_t = Counter(t for s in memes for t in match_terms(ocr_text(s), toxic))
    meta = {"n_slang": len(slang), "n_toxic": len(toxic), "vilexnorm_pairs": len(lexnorm),
            "vihos_rows": len(vihos_rows), "vihsd_rows": len(vihsd_rows),
            "memes_with_slang": sum(bool(match_terms(ocr_text(s), slang)) for s in memes),
            "memes_with_toxic": sum(bool(match_terms(ocr_text(s), toxic)) for s in memes),
            "n_memes": len(memes),
            "top_slang_hits": [f"{t}->{slang[t]['standard']} ({n})" for t, n in hits_s.most_common(25)],
            "top_toxic_hits": [f"{t} ({n})" for t, n in hits_t.most_common(25)]}
    (Path(KB_DIR) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    vol.commit()
    print(meta)
    return meta


@app.function(image=vlm_image, gpu=VLM_GPU, volumes=VOLS, timeout=3 * 3600)
def vlm_entities(run_name: str, force: bool = False) -> dict:
    """VLM step 1: list the entities and search queries needed to understand each meme (label-blind)."""
    from vikmeme.config import get_run
    from vikmeme.data import ocr_text
    from vikmeme.notes import parse_entities
    from vikmeme.prompts import entity_prompt
    from vikmeme.vlm import VLM

    run = get_run(run_name)
    out_p = Path(run.knowledge_dir) / "entities.jsonl"
    if out_p.exists() and not force:
        print(f"{out_p} exists; use --force to redo")
        return {"skipped": True}
    memes = _memes(run)
    vlm = VLM(run.vlm_model)
    raw = vlm.generate([p for _, p in memes], [entity_prompt(ocr_text(s)) for s, _ in memes], max_tokens=400)
    vlm.close()
    rows = [{"image": s["image"], **parse_entities(r), "raw": r} for (s, _), r in zip(memes, raw)]
    _write_jsonl(out_p, rows)
    vol.commit()
    ok = sum(r["parse_ok"] for r in rows)
    print(f"entities: {len(rows)} memes, JSON parsed for {ok}")
    return {"n": len(rows), "parse_ok": ok}


@app.function(image=light_image, volumes=VOLS, secrets=[serper_secret], timeout=3 * 3600)
def retrieve(run_name: str, force: bool = False) -> dict:
    """Look each meme up in the lexicons, Vietnamese Wikipedia and Serper web search."""
    import time

    from vikmeme.config import CACHE_DIR, KB_DIR, get_run
    from vikmeme.data import ocr_text
    from vikmeme.retrieval import RETRIES, SerperClient, WikiClient, gather_evidence_parallel, wiki_names

    run = get_run(run_name)
    out_p = Path(run.knowledge_dir) / "evidence.jsonl"
    ent_p = Path(run.knowledge_dir) / "entities.jsonl"
    if not ent_p.exists():
        raise FileNotFoundError(f"{ent_p} missing - run the entities stage first")
    if not force and not _stale(out_p, ent_p, Path(KB_DIR) / "slang.json", Path(KB_DIR) / "toxic.json"):
        print(f"{out_p} is up to date; use --force to redo")
        return {"skipped": True}
    slang = json.loads((Path(KB_DIR) / "slang.json").read_text(encoding="utf-8"))
    toxic = json.loads((Path(KB_DIR) / "toxic.json").read_text(encoding="utf-8"))
    ents = {r["image"]: r for r in _read_jsonl(ent_p)}
    wiki = WikiClient(CACHE_DIR)
    serper = SerperClient(os.environ.get("SERPER_API_KEY", ""), CACHE_DIR)

    memes = _memes(run)
    t0 = time.monotonic()
    # Wikipedia: every entity name in a few batched requests (20 titles each), before the per-meme pass.
    names = [n for s, _ in memes for n in wiki_names(ents.get(s["image"], {}), run.max_wiki_entities)]
    wiki.prefetch(names)
    print(f"  wikipedia: {len(set(n.lower() for n in names))} names, {wiki.n_requests} requests, "
          f"{wiki.n_failed} failed titles, {time.monotonic() - t0:.0f}s")
    vol.commit()

    def progress(done):
        print(f"  {done}/{len(memes)} memes, {serper.n_calls} new Serper calls, {wiki.n_failed} wiki failures, "
              f"{RETRIES['n']} rate-limit retries, {time.monotonic() - t0:.0f}s")
        vol.commit()  # persist the cache in case the run is interrupted

    evs = gather_evidence_parallel([(ocr_text(s), ents.get(s["image"], {})) for s, _ in memes],
                                   slang, toxic, wiki, serper, run.max_wiki_entities,
                                   run.max_search_queries, workers=16, on_progress=progress)
    rows = [{"image": s["image"], **ev} for (s, _), ev in zip(memes, evs)]
    _write_jsonl(out_p, rows)
    vol.commit()
    stats = {"n": len(rows), "serper_calls": serper.n_calls, "serper_failed": serper.n_failed,
             "wiki_failed": wiki.n_failed, "seconds": round(time.monotonic() - t0),
             **{f"with_{src}": sum(bool(r[src]) for r in rows) for src in ("slang", "toxic", "wiki", "web")}}
    print(stats)
    return stats


@app.function(image=vlm_image, gpu=VLM_GPU, volumes=VOLS, timeout=4 * 3600)
def vlm_notes(run_name: str, force: bool = False) -> dict:
    """VLM step 2: write a label-blind Vietnamese context note for each note variant."""
    from vikmeme.config import EVIDENCE_SOURCES, get_run
    from vikmeme.data import ocr_text
    from vikmeme.notes import sanitize_note
    from vikmeme.prompts import note_prompt
    from vikmeme.retrieval import format_evidence
    from vikmeme.vlm import VLM

    run = get_run(run_name)
    ev_p = Path(run.knowledge_dir) / "evidence.jsonl"
    if not ev_p.exists():
        raise FileNotFoundError(f"{ev_p} missing - run the retrieve stage first")
    todo = [v for v in run.note_variants
            if force or _stale(Path(run.knowledge_dir) / f"notes_{v}.jsonl", ev_p)]
    if not todo:
        print("all note variants exist; use --force to redo")
        return {"skipped": True}
    memes = _memes(run)
    evidence = {r["image"]: r for r in _read_jsonl(ev_p)}
    vlm = VLM(run.vlm_model)
    # All variants go to vLLM as ONE batch, which keeps the GPU saturated (much faster than one
    # batch per variant).
    all_imgs, all_prompts = [], []
    for variant in todo:
        if variant == "noret":
            ev_texts = [None] * len(memes)
        else:
            sources = EVIDENCE_SOURCES if variant == "full" else tuple(
                s for s in EVIDENCE_SOURCES if s != variant.removeprefix("minus_"))
            ev_texts = [format_evidence(evidence.get(s["image"], {}), sources) for s, _ in memes]
        all_prompts += [note_prompt(ocr_text(s), e) for (s, _), e in zip(memes, ev_texts)]
        all_imgs += [p for _, p in memes]
    all_raw = vlm.generate(all_imgs, all_prompts, max_tokens=400)
    stats = {}
    for k, variant in enumerate(todo):
        raw = all_raw[k * len(memes):(k + 1) * len(memes)]
        rows = []
        for (s, _), r in zip(memes, raw):
            note, removed = sanitize_note(r)
            rows.append({"image": s["image"], "note": note, "n_removed_sentences": removed, "raw": r})
        _write_jsonl(Path(run.knowledge_dir) / f"notes_{variant}.jsonl", rows)
        vol.commit()
        stats[variant] = {"n": len(rows), "notes_with_removed_verdicts": sum(r["n_removed_sentences"] > 0 for r in rows)}
        print(variant, stats[variant])
    vlm.close()
    return stats


@app.function(image=torch_image, gpu=FEAT_GPU, volumes=VOLS, timeout=2 * 3600)
def features(run_name: str, force: bool = False) -> dict:
    """Encode images, OCR text, notes and evidence with the frozen encoders. Cached as .pt files."""
    from vikmeme.config import EVIDENCE_SOURCES, get_run
    from vikmeme.data import ocr_text
    from vikmeme.features import ViSoBERT, blip2_features, clip_features, save_features
    from vikmeme.retrieval import format_evidence

    run = get_run(run_name)
    fdir = Path(run.features_dir)
    memes = _memes(run)
    ids = [s["image"] for s, _ in memes]
    done = []

    if force or not (fdir / "blip2_vit.pt").exists():
        # BLIP-2's tokenizer is English, so OCR lines are joined with spaces, as for a caption.
        feats = blip2_features([p for _, p in memes], [ocr_text(s).replace("\n", " ") for s, _ in memes])
        for name, t in feats.items():
            save_features(fdir / f"{name}.pt", ids, t)
            done.append(name)

    if force or not (fdir / "clip_prompts.pt").exists():
        # MemeCLIP backbone. CLIP's tokenizer is English too; OCR lines are joined with spaces.
        feats, prompts = clip_features([p for _, p in memes], [ocr_text(s).replace("\n", " ") for s, _ in memes])
        for name, t in feats.items():
            save_features(fdir / f"{name}.pt", ids, t)
            done.append(name)
        save_features(fdir / "clip_prompts.pt", ["harmless", "harmful"], prompts)
        done.append("clip_prompts")

    texts: dict[str, list[str]] = {}
    if force or not (fdir / "visobert_ocr.pt").exists():
        texts["visobert_ocr"] = [ocr_text(s) for s, _ in memes]
    ev_p = Path(run.knowledge_dir) / "evidence.jsonl"
    if ev_p.exists() and (force or _stale(fdir / "visobert_evidence_full.pt", ev_p)):
        ev = {r["image"]: r for r in _read_jsonl(ev_p)}
        texts["visobert_evidence_full"] = [format_evidence(ev.get(i, {}), EVIDENCE_SOURCES) or "." for i in ids]
    for v in run.note_variants:
        np_ = Path(run.knowledge_dir) / f"notes_{v}.jsonl"
        name = f"visobert_note_{v}"
        if np_.exists() and (force or _stale(fdir / f"{name}.pt", np_)):
            notes = {r["image"]: r["note"] for r in _read_jsonl(np_)}
            texts[name] = [notes[i] for i in ids]
    if texts:
        enc = ViSoBERT()
        for name, tx in texts.items():
            save_features(fdir / f"{name}.pt", ids, enc.encode(tx, max_length=256 if name == "visobert_ocr" else 512))
            done.append(name)
    vol.commit()
    print("encoded:", done or "nothing new")
    return {"encoded": done}


def _load_experiment_data(run, exp_name: str) -> dict:
    from vikmeme.config import DATA_DIR
    from vikmeme.data import load_all
    from vikmeme.experiments import EXPERIMENTS, required_features
    from vikmeme.features import load_features
    import torch

    from vikmeme.train import build_tensors

    feats = {}
    for name in required_features([exp_name]):
        p = Path(run.features_dir) / f"{name}.pt"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run the earlier stages first (see README)")
        feats[name] = load_features(p)
    splits = load_all(DATA_DIR, run.max_memes_per_split)
    data = {k: build_tensors(v, feats, EXPERIMENTS[exp_name]) for k, v in splits.items()}
    if "clip_prompts" in feats:       # MemeCLIP: cosine classifier starts from CLIP prompt embeddings
        data["prompt_weight"] = torch.stack([feats["clip_prompts"][c] for c in ("harmless", "harmful")])
    return data


@app.function(image=torch_image, volumes=VOLS, cpu=4, memory=8192, timeout=3600)
def train_experiment(run_name: str, exp_name: str, force: bool = False,
                     overrides_json: str = "", out_name: str = "", seeds: tuple = (), lrs: tuple = ()) -> dict:
    """Train one experiment for each requested seed and lr (defaults: the run's `seeds` and `lrs`).

    `overrides_json` holds hand-chosen settings (see docs/TUNING.md). They are saved under `out_name`
    (e.g. "E6_full__small_head"), so every settings set gets its own row in the report. An "lr" key in
    the overrides fixes the lr. CPU is enough because the features are cached.
    """
    from dataclasses import replace

    from vikmeme.config import get_run
    from vikmeme.experiments import EXPERIMENTS, required_features
    from vikmeme.train import default_train_config, split_overrides, train_one

    run = get_run(run_name)
    exp = EXPERIMENTS[exp_name]
    feat_paths = [Path(run.features_dir) / f"{n}.pt" for n in required_features([exp_name])]
    overrides = json.loads(overrides_json) if overrides_json else {}
    train_kw, head_kw = split_overrides(overrides)       # raises on unknown setting names
    out_name = out_name or exp_name
    out_dir = Path(run.results_dir) / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # A name always means ONE settings set: refuse to mix results of different settings under it.
    for old in out_dir.glob("seed*.json"):
        prev = json.loads(old.read_text(encoding="utf-8")).get("overrides", {})
        if prev != overrides:
            if not force:
                raise ValueError(f"'{out_name}' already holds results for settings {prev}, not {overrides}. "
                                 "Pick a new --name, or pass --force to replace them.")
            old.unlink()   # --force: drop the results of the old settings
    data = _load_experiment_data(run, exp_name)

    base = replace(default_train_config(exp.backbone, run.epochs), **train_kw)
    lrs = [base.lr] if "lr" in train_kw else list(lrs or run.lrs)
    n_new = 0
    for seed in (seeds or run.seeds):
        for lr in lrs:
            p = out_dir / f"seed{seed}_lr{lr:g}.json"
            if not force and not _stale(p, *feat_paths):   # done already (redone automatically if features changed)
                continue
            res = train_one(exp, data, seed=seed, tc=replace(base, lr=lr), head_overrides=head_kw)
            res["experiment"] = out_name
            res["base_experiment"] = exp_name
            res["overrides"] = overrides
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
            # Only DEV numbers are printed here: choose settings on dev; test is in the report.
            print(f"{out_name} seed={seed} lr={lr:g}: best_epoch={res['best_epoch']} "
                  f"dev_auroc={res['dev']['auroc']:.3f} dev_f1w@thr={res['dev_at_dev_threshold']['f1_w']:.3f}")
            n_new += 1
    vol.commit()
    return {"experiment": out_name, "new_runs": n_new}


@app.function(image=torch_image, volumes=VOLS, timeout=600)
def make_report(run_name: str) -> str:
    from vikmeme.config import get_run
    from vikmeme.report import load_results, summarize, write_tables

    from vikmeme.experiments import required_features

    run = get_run(run_name)
    results = load_results(run.results_dir)
    if not results:
        raise RuntimeError(f"no results under {run.results_dir}; run the train stage first")
    # Warn about rows trained on features that have since been recomputed.
    stale = set()
    for p in Path(run.results_dir).glob("*/seed*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        feats = [Path(run.features_dir) / f"{n}.pt" for n in required_features([r.get("base_experiment", r["experiment"])])]
        if _stale(p, *feats):
            stale.add(r["experiment"])
    md = write_tables(summarize(results), run.results_dir)
    if stale:
        md = ("> **WARNING - stale rows:** " + ", ".join(sorted(stale)) + " were trained on features that have "
              "since changed. Re-run `--stage train` for them (same --params/--name) before using them.\n\n" + md)
        (Path(run.results_dir) / "summary.md").write_text(md, encoding="utf-8")
    vol.commit()
    return md


@app.function(image=test_image, cpu=2, timeout=900)
def run_tests() -> int:
    """Offline unit tests (no GPU, network or Volume), run in a CPU container."""
    import subprocess

    return subprocess.run(["python", "-m", "pytest", "-q", "/root/tests"], cwd="/root").returncode


# ============================================================================ CLI
STAGES =("kb", "entities", "retrieve", "notes", "features", "train", "report")


def _upload(data_dir: str) -> None:
    src = Path(data_dir).expanduser().resolve()
    for f in ("train.json", "dev.json", "test.json"):
        if not (src / f).exists():
            raise SystemExit(f"{src / f} not found. --data-dir must contain train/dev/test.json and images/")
    if not (src / "images").is_dir():
        raise SystemExit(f"{src / 'images'} not found")
    with vol.batch_upload(force=True) as batch:
        for f in ("train.json", "dev.json", "test.json"):
            batch.put_file(src / f, f"/data/{f}")
        batch.put_directory(src / "images", "/data/images")
    print(f"Uploaded {src} to volume '{VOLUME_NAME}' at /data")


# Knowledge + features of a run, in pipeline order. Import uploads them in this order, one group at a
# time, so each output is newer than its inputs and no stage is considered stale afterwards.
_SHARE_GROUPS = (("kb", "/kb", ("slang.json", "toxic.json")),
                 ("knowledge", "/runs/{run}/knowledge", ("entities.jsonl",)),
                 ("knowledge", "/runs/{run}/knowledge", ("evidence.jsonl",)),
                 ("knowledge", "/runs/{run}/knowledge", ("notes_*.jsonl",)),
                 ("features", "/runs/{run}/features", ("*.pt",)))


def _export(run: str, out_dir: str) -> None:
    """Download a run's lexicons, entities, evidence, notes and features from the Volume."""
    import fnmatch

    dst = Path(out_dir or f"artifacts/{run}").expanduser().resolve()
    n = 0
    for sub, remote, patterns in _SHARE_GROUPS:
        remote = remote.format(run=run)
        try:
            entries = [e.path for e in vol.listdir(remote)]
        except Exception:
            entries = []
        for path in entries:
            name = path.rsplit("/", 1)[-1]
            if not any(fnmatch.fnmatch(name, p) for p in patterns):
                continue
            (dst / sub).mkdir(parents=True, exist_ok=True)
            with open(dst / sub / name, "wb") as f:
                for chunk in vol.read_file(path):
                    f.write(chunk)
            n += 1
            print(f"  {remote}/{name}")
    if n == 0:
        raise SystemExit(f"nothing to export for run '{run}' - run the pipeline first")
    print(f"Exported {n} files to {dst}. Share this folder (zip) with your teammate; "
          f"they load it with: modal run modal_app.py --stage import --run {run} --data-dir <folder>")


def _import(run: str, src_dir: str) -> None:
    """Upload an exported folder to this account's Volume, so the pipeline starts at `train`."""
    import time

    src = Path(src_dir).expanduser().resolve()
    if not (src / "knowledge").is_dir():
        raise SystemExit(f"{src} does not look like an export folder (no knowledge/ subfolder)")
    for sub, remote, patterns in _SHARE_GROUPS:
        files = sorted({f for p in patterns for f in (src / sub).glob(p)}) if (src / sub).is_dir() else []
        if not files:
            continue
        with vol.batch_upload(force=True) as batch:
            for f in files:
                batch.put_file(f, f"{remote.format(run=run)}/{f.name}")
        print(f"  uploaded {len(files)} file(s) to {remote.format(run=run)}")
        time.sleep(1.5)  # strictly increasing modification times, group by group
    print(f"Imported {src} into volume '{VOLUME_NAME}'. Next: modal run modal_app.py --stage train,report --run {run}")


def _parse_params(text: str) -> dict:
    """'d=512,p_pre=0.6,class_weight=sqrt' -> {'d': 512, 'p_pre': 0.6, 'class_weight': 'sqrt'}."""
    out = {}
    for item in filter(None, (x.strip() for x in text.split(","))):
        if "=" not in item:
            raise SystemExit(f"--params: expected key=value, got '{item}'")
        k, v = (x.strip() for x in item.split("=", 1))
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


@app.local_entrypoint()
def main(stage: str = "all", run: str = "smoke", data_dir: str = "", only: str = "", force: bool = False,
         seeds: str = "", lr: str = "", params: str = "", name: str = ""):
    """Train-stage options (see docs/TUNING.md):
      --seeds 0,1,2                seeds to train (default: the run's, i.e. seed 0)
      --lr 5e-5,1e-4               learning rate(s) (default: the run's, i.e. 1e-4)
      --params "d=512,p_pre=0.6"   hand-chosen settings; needs --name
      --name small_head            label for this settings set; results go to <experiment>__<name>
    """
    from vikmeme.config import get_run
    from vikmeme.experiments import EXPERIMENTS

    try:
        seed_list = tuple(int(x) for x in seeds.split(",") if x.strip())
        lr_list = tuple(float(x) for x in lr.split(",") if x.strip())
    except ValueError:
        raise SystemExit("--seeds takes integers like 0,1,2 and --lr takes numbers like 5e-5,1e-4")

    overrides = _parse_params(params)
    if overrides and not name:
        raise SystemExit("--params needs a --name for this settings set, e.g. --name small_head")
    if name and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise SystemExit("--name may only use letters, digits, '_' and '-' (max 40 characters)")
    if (overrides or name) and "train" not in [s.strip() for s in stage.split(",")]:
        raise SystemExit("--params/--name only apply to the train stage")
    if stage == "export":   # --data-dir = destination folder (default artifacts/<run>)
        _export(run, data_dir)
        return
    if stage == "import":   # --data-dir = a folder produced by `export`
        if not data_dir:
            raise SystemExit("--data-dir is required for --stage import")
        _import(run, data_dir)
        return
    if stage == "test":
        code = run_tests.remote()
        if code != 0:
            raise SystemExit(f"unit tests failed (exit code {code})")
        print("unit tests passed")
        return
    if stage == "upload":
        if not data_dir:
            raise SystemExit("--data-dir is required for --stage upload")
        _upload(data_dir)
        return

    cfg = get_run(run)
    stages = STAGES if stage == "all" else tuple(s.strip() for s in stage.split(","))
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage '{s}'. Choose from: test, upload, export, import, all,{', '.join(STAGES)}")

    for s in stages:
        print(f"\n===== stage: {s} (run={run}) =====")
        if s == "kb":
            print(build_kb.remote(force))
        elif s == "entities":
            print(vlm_entities.remote(run, force))
        elif s == "retrieve":
            print(retrieve.remote(run, force))
        elif s == "notes":
            print(vlm_notes.remote(run, force))
        elif s == "features":
            print(features.remote(run, force))
        elif s == "train":
            exps = [e.strip() for e in only.split(",") if e.strip()] or list(cfg.experiments) or list(EXPERIMENTS)
            unknown = [e for e in exps if e not in EXPERIMENTS]
            if unknown:
                raise SystemExit(f"unknown experiments {unknown}. Known: {list(EXPERIMENTS)}")
            print(f"seeds={list(seed_list or cfg.seeds)} lr={list(lr_list or cfg.lrs)} "
                  f"settings={overrides or 'defaults'}" + (f" name={name}" if name else ""))
            jobs = [(run, e, force, json.dumps(overrides), f"{e}__{name}" if name else "", seed_list, lr_list)
                    for e in exps]
            for r in train_experiment.starmap(jobs):
                print(r)
        elif s == "report":
            md = make_report.remote(run)
            print(md)
            local = HERE / "results" / run
            local.mkdir(parents=True, exist_ok=True)
            (local / "summary.md").write_text(md, encoding="utf-8")
            print(f"\nSaved {local / 'summary.md'}  (full JSONs: modal volume get {VOLUME_NAME} /runs/{run}/results)")
