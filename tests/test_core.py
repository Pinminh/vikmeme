"""Offline unit tests (no GPU, no network). Run them in a Modal CPU container:  modal run modal_app.py --stage test"""
import json
import math

import numpy as np
import pytest
import torch

from vikmeme.data import IGNORE, TYPE_GROUPS, binary_label, subsample, target_label, type_label
from vikmeme.experiments import EXPERIMENTS, required_features
from vikmeme.lexicon import build_slang_map, build_toxic_lexicon, match_terms, spans_from_indices, tokenize
from vikmeme.metrics import best_threshold, binary_metrics, multiclass_metrics
from vikmeme.model import HeadConfig, ViKMemeBLIP2, multitask_loss
from vikmeme.notes import parse_entities, sanitize_note
from vikmeme.prompts import entity_prompt, note_prompt
from vikmeme.report import summarize, write_tables
from vikmeme.retrieval import _Cached, _Throttle, format_evidence, gather_evidence, gather_evidence_parallel
from vikmeme.train import TrainConfig, build_tensors, split_overrides, train_one


# ------------------------------------------------------------------ data
def _s(i, label="harmless", type_=None, target=None):
    return {"image": f"{i}.jpg", "text": ["dòng 1", "dòng 2"], "label": label, "type": type_, "target": target}


def test_labels_and_grouping():
    assert binary_label(_s(0)) == 0 and binary_label(_s(1, "harmful")) == 1
    assert type_label(_s(0)) == IGNORE and target_label(_s(0)) == IGNORE
    assert TYPE_GROUPS[type_label(_s(1, "harmful", "religous-offense", "community"))] == "discrimination"
    assert TYPE_GROUPS[type_label(_s(1, "harmful", "others", "society"))] == "general-offense"
    assert TYPE_GROUPS[type_label(_s(1, "harmful", "self-harm", "society"))] == "violence-selfharm"


def test_subsample_is_balanced_and_ordered():
    samples = [_s(i, "harmful" if i % 3 == 0 else "harmless") for i in range(30)]
    sub = subsample(samples, 8)
    assert len(sub) == 8 and sum(s["label"] == "harmful" for s in sub) == 4
    assert [s["image"] for s in sub] == sorted([s["image"] for s in sub], key=lambda x: int(x.split(".")[0]))


# ------------------------------------------------------------------ lexicons
def test_tokenize_nfc_and_punct():
    decomposed = "Không"           # "Không" with a combining circumflex
    assert tokenize(f"{decomposed}, ĐƯỢC!!") == ["không", "được"]


def test_slang_map_from_aligned_pairs():
    pairs = [("t ko bik", "tôi không biết"), ("ko dc đâu", "không được đâu"), ("m ko đi à", "mày không đi à"),
             ("dc r", "được rồi")]
    m = build_slang_map(pairs, min_count=2)
    assert m["ko"]["standard"] == "không"
    assert m["dc"]["standard"] == "được"
    assert "t" not in m  # seen once only
    # "nay" is normalised once ("nay" -> "này") but kept unchanged 3 times: a real word, not slang.
    pairs2 = pairs + [("nay đi", "này đi"), ("nay đi", "này đi"), ("hôm nay", "hôm nay")] * 1 + [("nay mai", "nay mai")] * 3
    assert "nay" not in build_slang_map(pairs2, min_count=2)


def test_toxic_lexicon_and_matching():
    text = "đồ ngu vãi"
    vihos = [(text, list(range(0, 6)))] * 3                       # "đồ ngu" annotated 3 times
    vihsd = [("thằng óc chó", 2)] * 10 + [("con chó dễ thương", 0)] * 10
    lex = build_toxic_lexicon(vihos, vihsd, vihsd_min_toxic_count=5)
    assert "đồ ngu" in lex and "ViHOS" in lex["đồ ngu"]["sources"]
    assert "óc chó" in lex and "chó" not in lex                   # "chó" alone is not toxic-specific
    assert match_terms("Mày là ĐỒ NGU à", lex) == ["đồ ngu"]
    # A word that is often inside toxic spans but mostly used innocently must not be flagged.
    vihos2 = [("cho tao xin", [0, 1, 2])] * 3 + [("cho em hỏi", [])] * 10
    assert "cho" not in build_toxic_lexicon(vihos2, [], vihsd_min_toxic_count=5)
    # A pronoun annotated inside many spans but mostly clean in ViHSD fails the cross-check.
    vihos3 = [("mày ngu", [0, 1, 2])] * 5
    vihsd3 = [("mày đi đâu", 0)] * 30 + [("mày ngu", 2)] * 3
    lex3 = build_toxic_lexicon(vihos3, vihsd3, vihsd_min_toxic_count=50)
    assert "mày" not in lex3
    assert "t" not in build_toxic_lexicon([("t ngu", [0])] * 5, [])          # single characters dropped


def test_spans_from_indices():
    assert spans_from_indices("abc def", [0, 1, 4, 5, 6]) == ["ab", "def"]
    assert spans_from_indices("abc", []) == []


# ------------------------------------------------------------------ retrieval / prompts / notes
class _FakeWiki:
    def lookup(self, name):
        return {"title": name, "extract": f"{name} là ..."}


class _FakeSerper:
    def search(self, q):
        return [{"title": "t", "snippet": f"kết quả cho {q}"}]


def test_gather_and_format_evidence():
    ents = {"entities": [{"name": "Hà Nội", "kind": "place"}, {"name": "drake", "kind": "meme_template"}],
            "search_queries": ["q1", "q2", "q3", "q4"]}
    ev = gather_evidence("ko biết", ents, {"ko": {"standard": "không"}}, {}, _FakeWiki(), _FakeSerper(), 3, 2)
    assert [w["entity"] for w in ev["wiki"]] == ["Hà Nội"]       # meme templates are not looked up on Wikipedia
    assert len(ev["web"]) == 2
    full = format_evidence(ev, ("slang", "toxic", "wiki", "web"))
    assert "\"ko\" = \"không\"" in full and "Wikipedia" in full and "q1" in full
    no_web = format_evidence(ev, ("slang", "toxic", "wiki"))
    assert "q1" not in no_web


def test_prompts_are_label_blind():
    for p in (entity_prompt("abc"), note_prompt("abc", None), note_prompt("abc", "ev")):
        assert "harmful" not in p.lower() and "abc" in p
    assert "KHÔNG nhận xét" in note_prompt("abc", "ev") and "KHÔNG nhận xét" in note_prompt("abc", None)
    assert "ev" in note_prompt("abc", "ev") and "Thông tin tra cứu" not in note_prompt("abc", None)
    json.loads(entity_prompt("x").split("\n")[-2])  # the JSON example in the prompt must be valid JSON


def test_sanitize_note_removes_verdicts():
    note, n = sanitize_note("<think>x</think>Bò đỏ là tiếng lóng chỉ ... Meme này độc hại. Mẫu meme Drake.")
    assert n == 1 and "độc hại" not in note and "Bò đỏ" in note and "Drake" in note
    assert sanitize_note("Meme này vô hại.")[0] == "Không có bối cảnh đặc biệt."


def test_parse_entities_tolerant():
    raw = 'Đây là kết quả:\n```json\n{"entities": [{"name": "Sơn Tùng", "kind": "person"}, 5], "search_queries": ["a", ""]}\n```'
    out = parse_entities(raw)
    assert out["parse_ok"] and out["entities"] == [{"name": "Sơn Tùng", "kind": "person"}] and out["search_queries"] == ["a"]
    assert parse_entities("no json")["parse_ok"] is False


# ------------------------------------------------------------------ model / metrics / training
@pytest.mark.parametrize("fusion,d_know,mt", [("none", None, False), ("gate", 768, True), ("xgate", 768, True),
                                               ("concat", 768, True)])
def test_model_forward_and_loss(fusion, d_know, mt):
    m = ViKMemeBLIP2(HeadConfig(d_img=1408, d_txt=768, d_know=d_know, fusion=fusion, multitask=mt))
    b = 6
    out = m(torch.randn(b, 1408), torch.randn(b, 768), torch.randn(b, 768) if d_know else None)
    assert out["bin"].shape == (b, 2)
    if mt:
        assert out["type"].shape == (b, 5) and out["target"].shape == (b, 5)
    if fusion in ("gate", "xgate"):
        assert out["gate"].shape == (b,) and (out["gate"] < 0.2).all()   # gate starts mostly closed
    y_type = torch.tensor([0, IGNORE, 1, IGNORE, 2, IGNORE])
    loss, parts = multitask_loss(out, torch.tensor([1, 0, 1, 0, 1, 0]), y_type, y_type)
    loss.backward()
    assert torch.isfinite(loss) and ("type" in parts) == mt


def test_model_rejects_inconsistent_config():
    with pytest.raises(ValueError):
        ViKMemeBLIP2(HeadConfig(d_img=8, d_txt=8, d_know=None, fusion="gate"))


def test_metrics():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert m["acc"] == 0.75 and m["auroc"] == 1.0
    assert math.isnan(binary_metrics([0, 0], [0.1, 0.2])["auroc"])
    # Saturated probabilities tie; the logit margin keeps the ranking.
    assert binary_metrics([0, 1, 1], [1.0, 1.0, 1.0])["auroc"] == 0.5
    assert binary_metrics([0, 1, 1], [1.0, 1.0, 1.0], score=[40, 50, 60])["auroc"] == 1.0
    mc = multiclass_metrics([0, IGNORE, 1], [0, 3, 1])
    assert mc["n"] == 2 and mc["acc"] == 1.0


def _fake_split(n, seed):
    g = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(n):
        harmful = i % 3 == 0
        samples.append(_s(f"{seed}_{i}", "harmful" if harmful else "harmless",
                          "sexual" if harmful else None, "community" if harmful else None))
    feats = {
        "blip2_vit": {s["image"]: torch.randn(1408, generator=g) for s in samples},
        "visobert_ocr": {s["image"]: torch.randn(768, generator=g) + (2.0 if s["label"] == "harmful" else 0)
                         for s in samples},
        "visobert_note_full": {s["image"]: torch.randn(768, generator=g) for s in samples},
        "blip2_text": {s["image"]: torch.randn(768, generator=g) for s in samples},
        "clip_image": {s["image"]: torch.randn(768, generator=g) for s in samples},
        "clip_text": {s["image"]: torch.randn(768, generator=g) + (2.0 if s["label"] == "harmful" else 0)
                      for s in samples},
    }
    return samples, feats


def test_end_to_end_training_and_report(tmp_path):
    splits, feats = {}, {}
    for k, (name, n) in enumerate((("train", 60), ("dev", 21), ("test", 21))):
        splits[name], f = _fake_split(n, k)
        for key, table in f.items():
            feats.setdefault(key, {}).update(table)
    for exp_name in ("E1_memeblip2", "E6_full"):
        exp = EXPERIMENTS[exp_name]
        data = {k: build_tensors(v, feats, exp) for k, v in splits.items()}
        for seed in (0, 1):
            res = train_one(exp, data, seed=seed, tc=TrainConfig(lr=1e-3, epochs=3, batch_size=16))
            d = tmp_path / exp_name
            d.mkdir(exist_ok=True)
            (d / f"seed{seed}.json").write_text(json.dumps(res, default=float))
            assert len(res["test_predictions"]) == 21
    from vikmeme.report import load_results
    rows = summarize(load_results(tmp_path))
    assert [r["experiment"] for r in rows] == ["E1_memeblip2", "E6_full"]
    md = write_tables(rows, tmp_path)
    assert "E6_full" in md and (tmp_path / "summary.csv").exists()
    # The fake signal lives only in visobert_ocr (E1 reads blip2_text = noise), so E6 must learn it
    # despite its noise knowledge stream.
    assert rows[1]["auroc"][0] > 0.7


def test_training_is_deterministic():
    splits, feats = {}, {}
    for k, (name, n) in enumerate((("train", 30), ("dev", 12), ("test", 12))):
        splits[name], f = _fake_split(n, k)
        for key, table in f.items():
            feats.setdefault(key, {}).update(table)
    exp = EXPERIMENTS["E6_full"]
    data = {k: build_tensors(v, feats, exp) for k, v in splits.items()}
    tc = TrainConfig(lr=1e-3, epochs=2)
    hp = {"p_know_drop": 0.3, "d": 256}
    a = train_one(exp, data, seed=3, tc=tc, head_overrides=hp)
    b = train_one(exp, data, seed=3, tc=tc, head_overrides=hp)
    assert a["test_predictions"] == b["test_predictions"]


def test_experiment_registry_consistent():
    from vikmeme.config import ALL_NOTE_VARIANTS, RUNS
    valid = {"blip2_vit", "blip2_qformer", "blip2_text", "visobert_ocr", "visobert_evidence_full",
             "clip_image", "clip_text", "clip_prompts"} | {
        f"visobert_note_{v}" for v in ALL_NOTE_VARIANTS}
    assert required_features(EXPERIMENTS) <= valid
    for run in RUNS.values():
        assert set(run.experiments) <= set(EXPERIMENTS)
        needed = {f.removeprefix("visobert_note_") for f in required_features(run.experiments or EXPERIMENTS)
                  if f.startswith("visobert_note_")}
        assert needed <= set(run.note_variants), f"run {run.name} lacks note variants {needed - set(run.note_variants)}"


# ------------------------------------------------------------------ tuning
def test_best_threshold_prefers_dev_optimum():
    y = [0, 0, 0, 1, 1]
    prob = [0.1, 0.2, 0.3, 0.35, 0.4]          # every harmful meme is below 0.5
    t = best_threshold(y, prob)
    assert 0.3 < t <= 0.35 and binary_metrics(y, prob, t)["f1_w"] == 1.0
    assert best_threshold([0, 1], [0.1, 0.9]) == 0.5     # ties broken towards 0.5


def test_custom_settings_are_validated():
    train_kw, head_kw = split_overrides({"lr": 3e-4, "epochs": 20, "d": 512, "p_pre": 0.6,
                                         "class_weight": "sqrt", "gate_lr_mult": 10.0})
    assert set(train_kw) == {"lr", "epochs", "class_weight", "gate_lr_mult"} and set(head_kw) == {"d", "p_pre"}
    with pytest.raises(KeyError):
        split_overrides({"not_a_param": 1})
    with pytest.raises(KeyError):
        split_overrides({"fusion": "concat"})      # architecture choices are experiments, not settings


def test_custom_settings_train_and_report(tmp_path):
    splits, feats = {}, {}
    for k, (name, n) in enumerate((("train", 30), ("dev", 12), ("test", 12))):
        splits[name], f = _fake_split(n, k)
        for key, table in f.items():
            feats.setdefault(key, {}).update(table)
    exp = EXPERIMENTS["E6_full"]
    data = {k: build_tensors(v, feats, exp) for k, v in splits.items()}
    from dataclasses import replace

    from vikmeme.report import load_results
    settings = {"d": 64, "p_pre": 0.6, "class_weight": "sqrt", "epochs": 2}
    for row, over in (("E6_full", {}), ("E6_full__small", settings)):
        train_kw, head_kw = split_overrides({"epochs": 2, **over})
        r = train_one(exp, data, seed=0, tc=replace(TrainConfig(), **train_kw), head_overrides=head_kw)
        assert 0.05 <= r["dev_threshold"] <= 0.95
        r.update(experiment=row, base_experiment="E6_full", overrides=over)
        (tmp_path / row).mkdir()
        (tmp_path / row / "seed0_lr0.0001.json").write_text(json.dumps(r, default=float))
    assert r["head_config"]["d"] == 64 and r["class_weight_mode"] == "sqrt"
    rows = summarize(load_results(tmp_path))
    assert [x["experiment"] for x in rows] == ["E6_full", "E6_full__small"]
    assert "[settings: small]" in rows[1]["description"]
    md = write_tables(rows, tmp_path)
    assert "Table 0 - DEV" in md and '"p_pre": 0.6' in md


def test_knowledge_dropout_only_in_training():
    m = ViKMemeBLIP2(HeadConfig(d_img=16, d_txt=16, d_know=16, fusion="gate", p_know_drop=1.0, d=32))
    x = torch.randn(4, 16)
    m.eval()
    a = m(x, x, x)["bin"]
    b = m(x, x, torch.zeros(4, 16))["bin"]
    assert not torch.allclose(a, b)        # eval: knowledge is used


def test_gate_learns_with_lr_multiplier():
    splits, feats = {}, {}
    for k, (name, n) in enumerate((("train", 60), ("dev", 21), ("test", 21))):
        splits[name], f = _fake_split(n, k)
        for key, table in f.items():
            feats.setdefault(key, {}).update(table)
    exp = EXPERIMENTS["E6_full"]
    data = {k: build_tensors(v, feats, exp) for k, v in splits.items()}
    gates = {}
    for mult in (1.0, 30.0):
        r = train_one(exp, data, seed=0, tc=TrainConfig(lr=3e-4, epochs=30, gate_lr_mult=mult))
        gates[mult] = np.mean([p["gate"] for p in r["test_predictions"]])
    init = 1 / (1 + math.exp(2.0))
    moved_1, moved_30 = abs(gates[1.0] - init), abs(gates[30.0] - init)
    assert moved_1 < 0.005                          # without the multiplier the gate barely moves
    assert moved_30 > 5 * moved_1 and moved_30 > 0.005   # with it, the gate is actually trained


def test_parallel_evidence_keeps_order_and_matches_serial():
    items = [(f"ko biết {i}", {"entities": [{"name": f"N{i}", "kind": "person"}], "search_queries": [f"q{i}"]})
             for i in range(20)]
    slang = {"ko": {"standard": "không"}}
    par = gather_evidence_parallel(items, slang, {}, _FakeWiki(), _FakeSerper(), 3, 3, workers=8)
    ser = [gather_evidence(o, e, slang, {}, _FakeWiki(), _FakeSerper(), 3, 3) for o, e in items]
    assert par == ser


def test_cache_roundtrip_and_throttle(tmp_path):
    import time
    c = _Cached(tmp_path, "x")
    assert c.get("k") is None
    c.put("k", {"a": "ă"})
    assert c.get("k") == {"a": "ă"}
    c._path("bad").write_text("{not json")
    assert c.get("bad") is None                      # a half-written file is treated as a miss
    t, start = _Throttle(0.05), time.monotonic()
    for _ in range(5):
        t.wait()
    assert time.monotonic() - start >= 0.19          # 5 requests, at least 4 intervals apart


def test_wiki_batched_title_lookup(tmp_path):
    """Exact-title lookup: redirects followed, title-case fallback, disambiguation and missing pages skipped."""
    from vikmeme.retrieval import WikiClient

    class _Resp:
        status_code = 200
        headers = {}

        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    calls = []

    class _Session:
        headers = {}

        def get(self, url, params, timeout):
            titles = params["titles"].split("|")
            calls.append(titles)
            return _Resp({"query": {
                "normalized": [{"from": "sơn tùng", "to": "Sơn tùng"}],
                "redirects": [{"from": "Sơn Tùng", "to": "Sơn Tùng M-TP"}],
                "pages": [
                    {"title": "Sơn Tùng M-TP", "extract": "Ca sĩ Việt Nam."},
                    {"title": "Sơn tùng", "missing": True},
                    {"title": "Hà Nội", "extract": "Thủ đô.", "pageprops": {"disambiguation": ""}},
                    {"title": "Không Có", "missing": True},
                ]}})

    w = WikiClient(tmp_path, min_interval=0.0)
    w.s = _Session()
    w.prefetch(["sơn tùng", "Hà Nội", "Không Có", "sơn tùng"])
    assert len(calls) == 1                                   # one batched request for all names
    assert w.lookup("Sơn Tùng")["title"] == "Sơn Tùng M-TP"  # via title-case + redirect, served from cache
    assert w.lookup("hà nội") is None                         # disambiguation page skipped
    assert w.lookup("Không Có") is None                       # missing page = cached miss
    assert len(calls) == 1


# ------------------------------------------------------------------ MemeCLIP backbone + plug-in
def _fake_data(exp_name, sizes=(60, 21, 21)):
    splits, feats = {}, {}
    for k, (name, n) in enumerate(zip(("train", "dev", "test"), sizes)):
        splits[name], f = _fake_split(n, k)
        for key, table in f.items():
            feats.setdefault(key, {}).update(table)
    data = {k: build_tensors(v, feats, EXPERIMENTS[exp_name]) for k, v in splits.items()}
    data["prompt_weight"] = torch.nn.functional.normalize(torch.randn(2, 1024), dim=-1)
    return data


@pytest.mark.parametrize("fusion,d_know,mt", [("none", None, False), ("gate", 768, True), ("concat", 768, True)])
def test_memeclip_forward(fusion, d_know, mt):
    from vikmeme.model import MemeCLIPHead
    w = torch.nn.functional.normalize(torch.randn(2, 1024), dim=-1)
    m = MemeCLIPHead(HeadConfig(d_img=768, d_txt=768, d_know=d_know, fusion=fusion, multitask=mt), w)
    assert torch.allclose(m.head_bin.weight, w)            # cosine classifier starts from CLIP prompts
    b = 5
    out = m(torch.randn(b, 768), torch.randn(b, 768), torch.randn(b, 768) if d_know else None)
    assert out["bin"].shape == (b, 2) and out["bin"].abs().max() <= 30.0 + 1e-4   # scale-30 cosine logits
    assert ("type" in out) == mt
    if fusion == "gate":
        assert (out["gate"] < 0.2).all()
    with pytest.raises(ValueError):
        MemeCLIPHead(HeadConfig(d_img=768, d_txt=768), torch.randn(2, 512))


def test_plugin_module_is_identical_on_both_backbones():
    from vikmeme.model import KnowledgeInjector, MemeCLIPHead
    cfg = HeadConfig(d_img=768, d_txt=768, d_know=768, fusion="gate", multitask=True)
    a, b = ViKMemeBLIP2(replace_cfg(cfg, d_img=1408)), MemeCLIPHead(cfg)
    assert isinstance(a.inject, KnowledgeInjector) and isinstance(b.inject, KnowledgeInjector)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(a.inject) == n(b.inject)                      # same size: d = 1024 on both backbones


def replace_cfg(cfg, **kw):
    from dataclasses import replace
    return replace(cfg, **kw)


def test_memeclip_training_recipe_and_learning():
    from vikmeme.train import default_train_config
    tc = default_train_config("memeclip", 30)
    assert (tc.epochs, tc.batch_size, tc.lr, tc.schedule, tc.grad_clip) == (10, 16, 1e-4, "constant", None)
    assert default_train_config("memeclip", 1).epochs == 1 and default_train_config("memeblip2", 30).epochs == 30
    for name in ("memeclip", "memeclip_full"):
        exp = EXPERIMENTS[name]
        assert exp.backbone == "memeclip" and "clip_prompts" in required_features([name])
        data = _fake_data(name, sizes=(40, 1, 1))
        data["dev"] = data["test"] = data["train"]        # can the head fit its training set?
        res = train_one(exp, data, seed=0, tc=replace_cfg(tc, lr=1e-3, epochs=40))
        assert res["backbone"] == "memeclip" and len(res["test_predictions"]) == 40
        assert res["test"]["auroc"] > 0.9
    assert "type" in res["test"] and "gate" in res["test_predictions"][0]


def test_memeclip_rows_mirror_memeblip2_rows():
    pairs = {"E1_memeblip2": "memeclip", "E3_visobert_mt": "memeclip_mt", "E4_note_noret": "memeclip_note_noret",
             "E5_evidence_only": "memeclip_evidence_only", "E6_full": "memeclip_full",
             "E7a_minus_slang": "memeclip_minus_slang", "E7b_minus_toxic": "memeclip_minus_toxic",
             "E7c_minus_wiki": "memeclip_minus_wiki", "E7d_minus_web": "memeclip_minus_web",
             "E8_concat": "memeclip_concat", "E9_no_mt": "memeclip_no_mt"}
    for b, c in pairs.items():
        eb, ec = EXPERIMENTS[b], EXPERIMENTS[c]
        assert (eb.know_feat, eb.fusion, eb.multitask, eb.class_weight) == (ec.know_feat, ec.fusion, ec.multitask,
                                                                            ec.class_weight), c


def test_xgate_is_meme_dependent_after_training():
    """The content-aware gate must differ across memes; the old gate's tiny inputs keep it uniform."""
    data = _fake_data("E6_full")
    spread = {}
    for name in ("E6_full", "blip2_full_xgate"):
        r = train_one(EXPERIMENTS[name], data, seed=0, tc=TrainConfig(lr=3e-4, epochs=20))
        spread[name] = np.std([p["gate"] for p in r["test_predictions"]])
    assert spread["blip2_full_xgate"] > 5 * spread["E6_full"]
