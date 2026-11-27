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
    VIKMEME_VLM_GPU   (default L40S)  used by the entities and notes stages (Qwen3-VL via vLLM)
    VIKMEME_FEAT_GPU  (default L4)    used by the features stage (BLIP-2 + ViSoBERT)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).parent
VOLUME_NAME = os.environ.get("VIKMEME_VOLUME", "vikmeme")
VLM_GPU = os.environ.get("VIKMEME_VLM_GPU", "L40S")
FEAT_GPU = os.environ.get("VIKMEME_FEAT_GPU", "L4")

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
    from vikmeme.config import CACHE_DIR, KB_DIR, get_run
    from vikmeme.data import ocr_text
    from vikmeme.retrieval import SerperClient, WikiClient, gather_evidence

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

    rows = []
    for k, (s, _) in enumerate(_memes(run)):
        ev = gather_evidence(ocr_text(s), ents.get(s["image"], {}), slang, toxic, wiki, serper,
                             run.max_wiki_entities, run.max_search_queries)
        rows.append({"image": s["image"], **ev})
        if (k + 1) % 50 == 0:
            print(f"  {k + 1} memes, {serper.n_calls} new Serper calls")
            vol.commit()  # persist the cache in case the run is interrupted
    _write_jsonl(out_p, rows)
    vol.commit()
    stats = {"n": len(rows), "serper_calls": serper.n_calls, "serper_failed": serper.n_failed,
             "wiki_failed": wiki.n_failed,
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
    stats = {}
    for variant in todo:
        if variant == "noret":
            ev_texts = [None] * len(memes)
        else:
            sources = EVIDENCE_SOURCES if variant == "full" else tuple(
                s for s in EVIDENCE_SOURCES if s != variant.removeprefix("minus_"))
            ev_texts = [format_evidence(evidence.get(s["image"], {}), sources) for s, _ in memes]
        prompts = [note_prompt(ocr_text(s), e) for (s, _), e in zip(memes, ev_texts)]
        raw = vlm.generate([p for _, p in memes], prompts, max_tokens=400)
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
    from vikmeme.features import ViSoBERT, blip2_features, save_features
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
    from vikmeme.train import build_tensors

    feats = {}
    for name in required_features([exp_name]):
        p = Path(run.features_dir) / f"{name}.pt"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run the earlier stages first (see README)")
        feats[name] = load_features(p)
    splits = load_all(DATA_DIR, run.max_memes_per_split)
    return {k: build_tensors(v, feats, EXPERIMENTS[exp_name]) for k, v in splits.items()}


@app.function(image=torch_image, volumes=VOLS, cpu=4, memory=8192, timeout=3 * 3600)
def train_experiment(run_name: str, exp_name: str, force: bool = False,
                     overrides_json: str = "", out_name: str = "") -> dict:
    """Train one experiment for every seed (and every lr of the run, unless `overrides` fixes lr).

    With `overrides_json` (a tuned config from the sweep stage), the results are saved under
    `out_name` (e.g. "E6_full_tuned"). CPU is enough because the features are cached.
    """
    from dataclasses import replace

    from vikmeme.config import get_run
    from vikmeme.experiments import EXPERIMENTS, required_features
    from vikmeme.train import TrainConfig, split_overrides, train_one

    run = get_run(run_name)
    exp = EXPERIMENTS[exp_name]
    feat_paths = [Path(run.features_dir) / f"{n}.pt" for n in required_features([exp_name])]
    overrides = json.loads(overrides_json) if overrides_json else {}
    train_kw, head_kw = split_overrides(overrides)
    out_name = out_name or exp_name
    out_dir = Path(run.results_dir) / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _load_experiment_data(run, exp_name)

    base = replace(TrainConfig(epochs=run.epochs), **train_kw)
    lrs = [base.lr] if "lr" in train_kw else list(run.lrs)
    n_new = 0
    for seed in run.seeds:
        for lr in lrs:
            p = out_dir / f"seed{seed}_lr{lr:g}.json"
            if not force and not _stale(p, *feat_paths):   # redo automatically if features changed
                continue
            res = train_one(exp, data, seed=seed, tc=replace(base, lr=lr), head_overrides=head_kw)
            res["experiment"] = out_name
            res["base_experiment"] = exp_name
            res["overrides"] = overrides
            p.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
            print(f"{out_name} seed={seed} lr={lr:g}: best_epoch={res['best_epoch']} "
                  f"dev_auroc={res['dev']['auroc']:.3f} test_f1w={res['test']['f1_w']:.3f} "
                  f"test_f1w@thr={res['test_at_dev_threshold']['f1_w']:.3f}")
            n_new += 1
    vol.commit()
    return {"experiment": out_name, "new_runs": n_new}


@app.function(image=torch_image, volumes=VOLS, cpu=2, memory=4096, timeout=3600)
def sweep_trial(run_name: str, exp_name: str, trial_id: int, params_json: str, force: bool = False) -> dict:
    """One random-search trial: train with `params` on every sweep seed and score on DEV only."""
    from dataclasses import replace

    from vikmeme.config import get_run
    from vikmeme.experiments import EXPERIMENTS, required_features
    from vikmeme.train import TrainConfig, split_overrides, train_one
    from vikmeme.tuning import trial_score

    run = get_run(run_name)
    out_p = Path(run.results_dir) / "sweeps" / exp_name / f"trial_{trial_id:03d}.json"
    params = json.loads(params_json)
    feat_paths = [Path(run.features_dir) / f"{n}.pt" for n in required_features([exp_name])]
    if not force and not _stale(out_p, *feat_paths):
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        if prev["params"] == params:
            return prev
    train_kw, head_kw = split_overrides(params)
    data = _load_experiment_data(run, exp_name)
    tc = replace(TrainConfig(epochs=run.epochs), **train_kw)
    seed_results = []
    for seed in run.sweep_seeds:
        r = train_one(EXPERIMENTS[exp_name], data, seed=seed, tc=tc, head_overrides=head_kw)
        # Keep only DEV numbers: the sweep must never look at test.
        seed_results.append({k: r[k] for k in ("seed", "best_epoch", "dev", "dev_threshold", "dev_at_dev_threshold")})
    f1, auroc = trial_score(seed_results)
    out = {"trial": trial_id, "experiment": exp_name, "params": params, "score_dev_f1w_tuned": f1,
           "score_dev_auroc": auroc, "seeds": seed_results}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    vol.commit()
    return out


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
              "since changed. Re-run `--stage train` (and `--stage sweep` for *_tuned rows) before using them.\n\n" + md)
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


def _sweep(run: str, cfg, exp_names: list[str], trials: int, sweep_seed: int, force: bool) -> None:
    """Random search on DEV for each experiment, then a final multi-seed run of the best config."""
    from vikmeme.experiments import EXPERIMENTS
    from vikmeme.tuning import sample_trials

    for exp_name in exp_names:
        exp = EXPERIMENTS[exp_name]
        n = trials or cfg.sweep_trials
        cands = sample_trials(n, sweep_seed, has_knowledge=exp.know_feat is not None,
                              multitask=exp.multitask, fusion=exp.fusion)
        print(f"\n--- sweep {exp_name}: {n} trials x {len(cfg.sweep_seeds)} seeds (objective: dev weighted F1 @ dev threshold)")
        results = list(sweep_trial.starmap([(run, exp_name, i, json.dumps(t), force) for i, t in enumerate(cands)],
                                           order_outputs=False))
        results.sort(key=lambda r: (r["score_dev_f1w_tuned"], r["score_dev_auroc"]), reverse=True)
        print(f"{'rank':>4} {'trial':>5} {'devF1w@thr':>10} {'devAUROC':>8}  params")
        for k, r in enumerate(results[:10]):
            print(f"{k + 1:>4} {r['trial']:>5} {r['score_dev_f1w_tuned']:>10.4f} {r['score_dev_auroc']:>8.4f}  {r['params']}")
        default = next(r for r in results if r["trial"] == 0)
        print(f"default config (trial 0): devF1w@thr={default['score_dev_f1w_tuned']:.4f}")

        local = HERE / "results" / run
        local.mkdir(parents=True, exist_ok=True)
        ranked = [{"rank": k + 1, "trial": r["trial"], "score_dev_f1w_tuned": r["score_dev_f1w_tuned"],
                   "score_dev_auroc": r["score_dev_auroc"], "params": r["params"]} for k, r in enumerate(results)]
        (local / f"sweep_{exp_name}.json").write_text(json.dumps(ranked, indent=1), encoding="utf-8")
        print(f"ranking saved to {local / f'sweep_{exp_name}.json'}")

        best = results[0]["params"]
        print(f"final run of the best config on all seeds {cfg.seeds} -> {exp_name}_tuned")
        print(train_experiment.remote(run, exp_name, force, json.dumps(best), f"{exp_name}_tuned"))


@app.local_entrypoint()
def main(stage: str = "all", run: str = "smoke", data_dir: str = "", only: str = "", force: bool = False,
         trials: int = 0, sweep_seed: int = 0):
    from vikmeme.config import get_run
    from vikmeme.experiments import EXPERIMENTS

    if stage == "sweep":
        cfg = get_run(run)
        exps = [e.strip() for e in only.split(",") if e.strip()] or ["E6_full"]
        unknown = [e for e in exps if e not in EXPERIMENTS]
        if unknown:
            raise SystemExit(f"unknown experiments {unknown}. Known: {list(EXPERIMENTS)}")
        _sweep(run, cfg, exps, trials, sweep_seed, force)
        print("\nNow run:  modal run modal_app.py --stage report --run", run)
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
            raise SystemExit(f"unknown stage '{s}'. Choose from: test, upload, all, sweep, {', '.join(STAGES)}")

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
            for r in train_experiment.starmap([(run, e, force) for e in exps]):
                print(r)
        elif s == "report":
            md = make_report.remote(run)
            print(md)
            local = HERE / "results" / run
            local.mkdir(parents=True, exist_ok=True)
            (local / "summary.md").write_text(md, encoding="utf-8")
            print(f"\nSaved {local / 'summary.md'}  (full JSONs: modal volume get {VOLUME_NAME} /runs/{run}/results)")
