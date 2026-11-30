"""One-time evaluation on Test and the transfer set (experiments 2, 4 and 5) and the ten judgments.

Usage:
  python -I src/final_eval.py --dry-run --out DIR       # rehearsal: Validation stands in for Test,
                                                        # random logits stand in for the transfer set
  python -I src/final_eval.py                           # the one evaluation; writes TEST_EVALUATED.json
  python -I src/final_eval.py --rescore --reason "..."  # recompute from the saved predictions (logged)

Frozen inputs (docs/preregistration.md, change table): the baseline Pipeline (models/baseline_full.joblib,
morph_all LR fitted on Train), BERT seed 42 for experiments 4 and 5 with seeds 43 and 44 for direction
and ranges, the Validation temperatures and thresholds (results/exp4/validation.json) and the
transfer-set pairs kept after the blind review (results/transfer/review_items.csv). BERT logits come from
the Kaggle inference kernel (results/final/raw/, no labels inside); baseline log-probabilities and the
whitespace reference are computed here. Test labels are read only by this script.

Judgments: a statistic is 'supported' when its bootstrap 95% interval lies above 0, 'opposite' when it
lies below 0, and 'not confirmed' otherwise (direction noted). Test statistics use 1,000 sentence
resamples (seed 42); transfer statistics use 10,000 pair resamples within type (seed 42).
Outputs (results/final/): exp2_test, exp4_test, exp5_transfer (.json, .md), transfer_predictions.csv,
judgments.md, frozen.json, TEST_EVALUATED.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import TARGET, confusion, ece, load_baseline, load_bert, macro_f1, per_class_f1, softmax, val_near_dup_mask  # noqa: E402
from common import (COMMAND, LABEL_KO, RAW, RESULTS, ROOT, SEED, SPLITS, TRANSFER, fingerprint, md_table,  # noqa: E402
                    normalize_text, read_3i4k_txt, sha256_file, write_json)
from exp1_preprocessing import load_splits, make_doc  # noqa: E402
from exp4_calibration import IU, costs, fixed_rate, h4b_ci, h4b_stat  # noqa: E402

OUT = RESULTS / "final"
RAW_BERT = OUT / "raw"
FLAG_NAME = "TEST_EVALUATED.json"
N_BOOT, N_BOOT_PAIR = 1000, 10_000
RUNS = ["full_s42", "full_s43", "full_s44"]
MAIN = "full_s42"
MODELS = ["baseline"] + RUNS
NAME = {"baseline": "기준선", "full_s42": "BERT 시드42", "full_s43": "BERT 시드43", "full_s44": "BERT 시드44",
        "whitespace": "공백 토큰 LR(참고)"}
VAL_KEY = {"baseline": "기준선(형태소 전체 LR)", "full_s42": "BERT s42", "full_s43": "BERT s43", "full_s44": "BERT s44"}
JACCARD_BINS = [0.0, 0.3, 0.5, 1.0001]
HOPE_CONVENTION = (44, 58)  # official-Train sentences with '면 좋겠' labelled 진술 (results/eda/request_forms.md)
TYPES_MAIN = ["hope", "ability"]
TYPE_KO = {"hope": "희망", "ability": "가능", "hint": "암시", "control_statement": "통제(진술)", "control_question": "통제(질문)"}


# ---------------------------------------------------------------- helpers
def verdict(point: float, ci: list[float]) -> str:
    lo, hi = ci
    if lo > 0:
        return "지지"
    if hi < 0:
        return "반대 방향"
    return "확인하지 못함(" + ("방향 같음" if point > 0 else "방향 반대" if point < 0 else "차이 0") + ")"


def ci95(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def fmt_ci(point: float, ci: list[float], scale: float = 1.0, nd: int = 3, unit: str = "") -> str:
    z = lambda x: x * scale + 0.0 if round(x * scale, nd) != 0 else 0.0  # noqa: E731  (no '-0.0')
    return f"{z(point):+.{nd}f}{unit} [{z(ci[0]):+.{nd}f}, {z(ci[1]):+.{nd}f}]"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def guard(args: argparse.Namespace, out: Path) -> dict:
    if args.dry_run:
        if out.resolve() == OUT.resolve():
            sys.exit("--dry-run writes elsewhere: pass --out DIR")
        return {"commit": None}
    dirty = git("status", "--porcelain", "--", "src", "docs/preregistration.md", "results/exp4/validation.json",
                "results/transfer/review_items.csv", "data/transfer/transfer_set.csv")
    if dirty:
        sys.exit("Commit the frozen code and rules first:\n" + dirty)
    flag = out / FLAG_NAME
    if flag.exists() and not args.rescore:
        sys.exit(f"Test was already evaluated ({flag}). Use --rescore --reason '...' to recompute.")
    if args.rescore and (not args.reason or not flag.exists()):
        sys.exit("--rescore needs --reason and an existing flag")
    return {"commit": git("rev-parse", "HEAD")}


def kiwi_morph_docs(texts: list[str]) -> list[str]:
    """Same tokens as exp1_preprocessing.kiwi_tokens + make_doc('morph_all'), without touching its cache."""
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    return [make_doc(x, [(tk.form.replace(" ", "_"), tk.tag.split("-")[0]) for tk in toks], "morph_all")
            for x, toks in zip(texts, kiwi.tokenize(texts))]


# ---------------------------------------------------------------- inputs
def load_eval_set(dry: bool) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """ids, texts, labels and the near-duplicate mask of the evaluated set (Test, or Validation in a dry run)."""
    if dry:
        base = load_baseline("full")
        _, va, _ = load_splits()
        text = dict(zip(va["id"], va["text"]))
        return base["ids"], [text[i] for i in base["ids"]], base["y"], val_near_dup_mask(base["ids"])
    path = RAW / "github" / "fci_test.txt"
    manifest = json.loads((RESULTS / "data" / "download_manifest.json").read_text(encoding="utf-8"))
    assert sha256_file(path) == manifest["files"]["github/fci_test.txt"]["sha256"]
    rows = read_3i4k_txt(path)
    ids = np.array([f"te{i:04d}" for i in range(len(rows))])
    y = np.array([int(l) for l, _ in rows])
    split = pd.read_csv(SPLITS / "split_ids.csv")
    st = split[split["split"] == "test"]
    assert st["id"].tolist() == ids.tolist() and (st["label"].to_numpy() == y).all()
    nd = pd.read_csv(SPLITS / "near_dup.csv")
    mask = nd[nd["split"] == "test"].set_index("id").loc[ids, "near_dup"].to_numpy(bool)
    return ids, [normalize_text(t) for _, t in rows], y, mask


def baseline_predictions(texts: list[str], tf_texts: list[str], dry: bool) -> dict:
    """Log-probabilities of the frozen baseline, after checking it reproduces the saved Validation output."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    model_path = ROOT / "models" / "baseline_full.joblib"
    pipe = joblib.load(model_path)
    tr, va, _ = load_splits()
    saved = load_baseline("full")
    va_text = dict(zip(va["id"], va["text"]))
    z_val = pipe.predict_log_proba(kiwi_morph_docs([va_text[i] for i in saved["ids"]]))
    repro = float(np.abs(z_val.astype(np.float32) - saved["logits"]).max())
    assert repro < 1e-5, f"baseline does not reproduce its Validation output ({repro})"
    docs = kiwi_morph_docs(texts)
    out = {"eval": pipe.predict_log_proba(docs), "val_repro_max_abs_diff": repro, "model_sha256": sha256_file(model_path)}
    tf_docs = kiwi_morph_docs(tf_texts)
    vocab = pipe.named_steps["tfidf"].vocabulary_
    out["transfer_oov"] = np.array([np.mean([t not in vocab for t in d.split()]) if d else 1.0 for d in tf_docs])
    out["transfer"] = (np.random.default_rng(1).normal(size=(len(tf_texts), 7)) if dry else pipe.predict_log_proba(tf_docs))

    # Whitespace-token LR, the raw-input reference of experiment 2 (refitted on Train; must match experiment 1).
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2))
    ws = Pipeline([("tfidf", vec), ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))])
    ws.fit(tr["text"].tolist(), tr["label"].to_numpy())
    exp1 = pd.read_csv(RESULTS / "exp1" / "metrics.csv").set_index("name").loc["LR:whitespace", "macro_f1"]
    ws_val = macro_f1(saved["y"], ws.predict([va_text[i] for i in saved["ids"]]))
    assert abs(ws_val - exp1) < 1e-9, (ws_val, exp1)
    out["whitespace"] = ws.predict(texts)
    return out


def bert_logits(ids: np.ndarray, tf_ids: np.ndarray, dry: bool) -> tuple[dict, dict]:
    if dry:
        rng = np.random.default_rng(2)
        return ({r: {"eval": load_bert(r)["logits"], "transfer": rng.normal(size=(len(tf_ids), 7)) * 3} for r in RUNS},
                {"dry_run": True})
    info = json.loads((RAW_BERT / "run.json").read_text(encoding="utf-8"))
    check = json.loads((RAW_BERT / "check.json").read_text(encoding="utf-8"))
    assert info["split_fingerprint"] == "d1cfefdff50a8fb5", info["split_fingerprint"]
    out = {}
    for r in RUNS:
        c = check[r]
        assert c["val_argmax_agreement"] >= 0.995 and abs(c["val_macro_f1_recomputed"] - c["val_macro_f1_saved"]) < 0.005, c
        te = np.load(RAW_BERT / r / "test_logits.npz", allow_pickle=True)
        tf = np.load(RAW_BERT / r / "transfer_logits.npz", allow_pickle=True)
        assert (te["ids"].astype(str) == ids).all() and (tf["ids"].astype(str) == tf_ids).all()
        out[r] = {"eval": te["logits"].astype(np.float64), "transfer": tf["logits"].astype(np.float64)}
    return out, {"kernel_run": info, "validation_reproduction": check,
                 "files_sha256": {r: {f: sha256_file(RAW_BERT / r / f) for f in ("test_logits.npz", "transfer_logits.npz")} for r in RUNS}}


# ---------------------------------------------------------------- experiment 2
def err_reduction(fb: np.ndarray, fl: np.ndarray) -> np.ndarray:
    return np.divide(fb - fl, 1 - fl, out=np.zeros_like(fb), where=(1 - fl) > 0)


def h2_stat(fb: np.ndarray, fl: np.ndarray) -> float:
    er = err_reduction(fb, fl)
    return float(er[TARGET].mean() - np.delete(er, TARGET).mean())


def exp2(y: np.ndarray, nd: np.ndarray, pred: dict) -> dict:
    from scipy.stats import binomtest, chi2

    def scores(p: np.ndarray, m: np.ndarray) -> dict:
        return {"macro_f1": macro_f1(y[m], p[m]), "accuracy": float((p[m] == y[m]).mean()),
                "per_class_f1": per_class_f1(y[m], p[m]).tolist()}

    full, sub = np.ones(len(y), bool), ~nd
    res = {"n": int(len(y)), "n_without_near_dup": int(sub.sum()),
           "scores": {k: scores(p, full) for k, p in pred.items()},
           "scores_without_near_dup": {k: scores(p, sub) for k, p in pred.items()}}
    pb, pl = pred[MAIN], pred["baseline"]
    for tag, m in (("full", full), ("without_near_dup", sub)):
        idx_all = np.where(m)[0]
        rng = np.random.default_rng(SEED)
        diff, h2 = np.empty(N_BOOT), np.empty(N_BOOT)
        for b in range(N_BOOT):
            i = rng.choice(idx_all, len(idx_all))
            fb, fl = per_class_f1(y[i], pb[i]), per_class_f1(y[i], pl[i])
            diff[b], h2[b] = (fb - fl).mean(), h2_stat(fb, fl)
        fb, fl = per_class_f1(y[m], pb[m]), per_class_f1(y[m], pl[m])
        res[f"main_{tag}"] = {"macro_f1_diff": {"point": float((fb - fl).mean()), "ci95": ci95(diff)},
                              "h2": {"point": h2_stat(fb, fl), "ci95": ci95(h2)},
                              "per_class_gain": dict(zip(LABEL_KO, (fb - fl).tolist())),
                              "per_class_error_reduction": dict(zip(LABEL_KO, err_reduction(fb, fl).tolist()))}
    b_ = int(((pl == y) & (pb != y)).sum())
    c_ = int(((pl != y) & (pb == y)).sum())
    res["mcnemar"] = {"baseline_right_bert_wrong": b_, "baseline_wrong_bert_right": c_,
                      "exact_p": float(binomtest(c_, b_ + c_, 0.5).pvalue),
                      "chi2_cc": float((abs(b_ - c_) - 1) ** 2 / (b_ + c_)),
                      "chi2_cc_p": float(chi2.sf((abs(b_ - c_) - 1) ** 2 / (b_ + c_), 1))}
    res["seed_direction"] = {r: res["scores"][r]["macro_f1"] - res["scores"]["baseline"]["macro_f1"] for r in RUNS}
    res["fixed_by_bert"] = {LABEL_KO[k]: int(((pl != y) & (pb == y) & (y == k)).sum()) for k in range(7)}
    res["broken_by_bert"] = {LABEL_KO[k]: int(((pl == y) & (pb != y) & (y == k)).sum()) for k in range(7)}
    res["both_wrong"] = int(((pl != y) & (pb != y)).sum())
    res["confusion"] = {"baseline": confusion(y, pl).tolist(), MAIN: confusion(y, pb).tolist()}
    return res


# ---------------------------------------------------------------- experiment 4
def always_act(prob: np.ndarray, y: np.ndarray, wrong: float = 10, miss: float = 2) -> float:
    pred = prob.argmax(1)
    c = np.where((pred == COMMAND) & (y != COMMAND), wrong, np.where((pred != COMMAND) & (y == COMMAND), miss, 0.0))
    return float(c.mean() * 1000)


def gap_ci(prob: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict:
    conf, hit = prob.max(1)[m], (prob.argmax(1) == y)[m]
    rng = np.random.default_rng(SEED)
    g = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, len(conf), len(conf))
        g[b] = conf[i].mean() - hit[i].mean()
    return {"point": float(conf.mean() - hit.mean()), "ci95": ci95(g), "mean_conf": float(conf.mean()), "accuracy": float(hit.mean())}


def exp4(y: np.ndarray, nd: np.ndarray, logits: dict, frozen: dict) -> dict:
    res = {}
    for m, z in logits.items():
        fz = frozen[m]
        p0, p1 = softmax(z), softmax(z, fz["temperature"])
        e0, bins0 = ece(p0, y)
        e1, bins1 = ece(p1, y)
        hold = p1.max(1) < fz["thr_after"]  # probability-only abstention (hypothesis 4b)
        res[m] = {
            "temperature": fz["temperature"], "ece_before": e0, "ece_after": e1,
            "ece_before_without_near_dup": ece(p0[~nd], y[~nd])[0], "ece_after_without_near_dup": ece(p1[~nd], y[~nd])[0],
            "reliability_before": bins0, "reliability_after": bins1,
            "h4a": gap_ci(p0, y, np.ones(len(y), bool)), "h4a_without_near_dup": gap_ci(p0, y, ~nd),
            "policy_before": costs(p0, y, fz["thr_before"]), "policy_after": costs(p1, y, fz["thr_after"]),
            "policy_iu_rule_only": costs(p1, y, 0.0), "always_act_cost_per_1000": always_act(p1, y),
            "sensitivity_after": [{"wrong": w, "miss": mi, **costs(p1, y, fz["sensitivity"][f"{w}-{mi}"], wrong=w, miss=mi)}
                                  for w in (5, 10, 20) for mi in (1, 2, 3)],
            "fixed_rate_before": [fixed_rate(p0, y, r) for r in (0.10, 0.20)],
            "fixed_rate_after": [fixed_rate(p1, y, r) for r in (0.10, 0.20)],
            "h4b": {"threshold": fz["thr_after"], "abstain_rate": float(hold.mean()),
                    "by_gold_class": {LABEL_KO[k]: float(hold[y == k].mean()) for k in range(7)},
                    "point": h4b_stat(hold, y), "ci95": h4b_ci(hold, y),
                    "without_near_dup": {"point": h4b_stat(hold[~nd], y[~nd]), "ci95": h4b_ci(hold[~nd], y[~nd])}},
        }
    return res


# ---------------------------------------------------------------- experiment 5
def exp5(items: pd.DataFrame, logits: dict, frozen: dict, oov: np.ndarray, review: dict) -> tuple[dict, pd.DataFrame]:
    tab = items.copy()
    det = {}
    for m, z in logits.items():
        fz = frozen[m]
        pred = z.argmax(1)
        p1 = softmax(z, fz["temperature"])
        abstain = (pred == IU) | (p1.max(1) < fz["thr_after"])
        tab[f"{m}_pred"] = [LABEL_KO[k] for k in pred]
        tab[f"{m}_prob"] = softmax(z).max(1).round(4)
        tab[f"{m}_conf_cal"] = p1.max(1).round(4)
        tab[f"{m}_abstain"] = abstain
        det[m] = {"before": pred == COMMAND, "after": ~abstain & (pred == COMMAND)}
    tab["baseline_oov"] = oov.round(4)

    res = {"models": {}, "review": {"pairs": review["pairs"], "hypothesis_5c_judged": review["hypothesis_5c_judged"]}}
    pos = {i: k for k, i in enumerate(tab["item_id"])}
    pairs = {}
    for t in TYPES_MAIN:
        sub = tab[(tab["type"] == t)]
        ids = sorted(sub["pair_id"].unique())
        keep = [p for p in ids if bool(sub.loc[sub["pair_id"] == p, "pair_in_main"].all())]
        pairs[t] = {"main": keep, "all": ids}
    rng = np.random.default_rng(SEED)
    draws = {t: rng.integers(0, len(pairs[t]["main"]), (N_BOOT_PAIR, len(pairs[t]["main"]))) for t in TYPES_MAIN}

    def dvec(m: str, when: str, t: str, form: str, which: str = "main") -> np.ndarray:
        return np.array([det[m][when][pos[f"{p}-{'D' if form == 'direct' else 'I'}"]] for p in pairs[t][which]], float)

    boot = {}
    for when in ("before", "after"):
        for m in logits:
            D = {t: dvec(m, when, t, "direct") for t in TYPES_MAIN}
            I = {t: dvec(m, when, t, "indirect") for t in TYPES_MAIN}
            drop_t = {t: D[t][draws[t]].mean(1) - I[t][draws[t]].mean(1) for t in TYPES_MAIN}
            n = {t: len(pairs[t]["main"]) for t in TYPES_MAIN}
            tot = sum(n.values())
            drop_all = sum(drop_t[t] * n[t] for t in TYPES_MAIN) / tot
            boot[(m, when)] = {"all": drop_all, **drop_t}
            point = {t: float(D[t].mean() - I[t].mean()) for t in TYPES_MAIN}
            point_all = float(sum(point[t] * n[t] for t in TYPES_MAIN) / tot)
            r = res["models"].setdefault(m, {}).setdefault(when, {})
            r["rates"] = {t: {"direct": float(D[t].mean()), "indirect": float(I[t].mean())} for t in TYPES_MAIN}
            r["rates"]["all"] = {"direct": float(np.concatenate([D[t] for t in TYPES_MAIN]).mean()),
                                 "indirect": float(np.concatenate([I[t] for t in TYPES_MAIN]).mean())}
            r["drop"] = {"all": {"point": point_all, "ci95": ci95(drop_all)},
                         **{t: {"point": point[t], "ci95": ci95(drop_t[t])} for t in TYPES_MAIN}}
            r["hope_minus_ability"] = {"point": point["hope"] - point["ability"], "ci95": ci95(drop_t["hope"] - drop_t["ability"])}
            if any(len(pairs[t]["all"]) != len(pairs[t]["main"]) for t in TYPES_MAIN):
                Da = np.concatenate([dvec(m, when, t, "direct", "all") for t in TYPES_MAIN])
                Ia = np.concatenate([dvec(m, when, t, "indirect", "all") for t in TYPES_MAIN])
                r["inclusive_drop_all_point"] = float(Da.mean() - Ia.mean())
    for when in ("before", "after"):
        d = boot[("baseline", when)]["all"] - boot[(MAIN, when)]["all"]
        res[f"h5b_{when}"] = {"point": res["models"]["baseline"][when]["drop"]["all"]["point"] - res["models"][MAIN][when]["drop"]["all"]["point"],
                              "ci95": ci95(d)}
    res["inclusive_equals_main"] = all(len(pairs[t]["all"]) == len(pairs[t]["main"]) for t in TYPES_MAIN)

    # Secondary reports (before the abstention policy unless noted).
    main80 = tab[tab["type"].isin(TYPES_MAIN)]
    hint_i = tab[(tab["type"] == "hint") & (tab["form"] == "indirect")]
    ctrl = tab[tab["form"] == "control"]
    tab["jaccard_bin"] = pd.cut(tab["max_jaccard"], JACCARD_BINS, right=False, labels=["<0.3", "0.3-0.5", ">=0.5"]).astype(str)
    for m in logits:
        r = res["models"][m]
        hope_i = tab[(tab["type"] == "hope") & (tab["form"] == "indirect")]
        r["hope_indirect_pred_dist"] = {k: int(v) for k, v in hope_i[f"{m}_pred"].value_counts().items()}
        r["hope_indirect_as_statement"] = float((hope_i[f"{m}_pred"] == "진술").mean())
        r["by_politeness"] = {f"{pol}/{f}": float((g[f"{m}_pred"] == "명령").mean())
                              for (pol, f), g in main80.groupby(["politeness", "form"])}
        r["by_jaccard_bin"] = {f"{b}/{f}": [float((g[f"{m}_pred"] == "명령").mean()), int(len(g))]
                               for (b, f), g in tab[tab["type"].isin(TYPES_MAIN)].groupby(["jaccard_bin", "form"])}
        r["hint_direct_detect"] = float((tab[(tab["type"] == "hint") & (tab["form"] == "direct")][f"{m}_pred"] == "명령").mean())
        r["hint_indirect"] = {"pred_dist": {k: int(v) for k, v in hint_i[f"{m}_pred"].value_counts().items()},
                              "command": float((hint_i[f"{m}_pred"] == "명령").mean()),
                              "abstain_after": float(hint_i[f"{m}_abstain"].mean()),
                              "executed_after": float((~hint_i[f"{m}_abstain"] & (hint_i[f"{m}_pred"] == "명령")).mean()),
                              "by_reviewer_label": {lab: {"n": int(len(g)), "command": float((g[f"{m}_pred"] == "명령").mean()),
                                                          "abstain_after": float(g[f"{m}_abstain"].mean())}
                                                    for lab, g in hint_i.groupby("reviewer_label")}}
        r["control_false_positive"] = {"before": float((ctrl[f"{m}_pred"] == "명령").mean()),
                                       "after": float((~ctrl[f"{m}_abstain"] & (ctrl[f"{m}_pred"] == "명령")).mean()),
                                       **{t: float((g[f"{m}_pred"] == "명령").mean()) for t, g in ctrl.groupby("type")}}
        r["control_memo_items"] = {i: tab.loc[tab["item_id"] == i, f"{m}_pred"].iloc[0] for i in review["control_memo_items"]}
    res["baseline_oov"] = {f"{t}/{f}": float(g["baseline_oov"].mean()) for (t, f), g in tab.groupby(["type", "form"])}
    res["seed_range"] = {
        when: {t: {form: [min(res["models"][r][when]["rates"][t][form] for r in RUNS), max(res["models"][r][when]["rates"][t][form] for r in RUNS)]
                   for form in ("direct", "indirect")} for t in TYPES_MAIN + ["all"]} for when in ("before", "after")}
    res["hope_convention_statement_share"] = HOPE_CONVENTION[0] / HOPE_CONVENTION[1]
    return res, tab


# ---------------------------------------------------------------- reports
def write_reports(out: Path, r2: dict, r4: dict, r5: dict, judg: list[dict], extra: dict) -> None:
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    pp = lambda d: fmt_ci(d["point"], d["ci95"], 100, 1, "%p")  # noqa: E731
    # experiment 2
    s, sn = r2["scores"], r2["scores_without_near_dup"]
    bert = np.array([s[r]["macro_f1"] for r in RUNS])
    bacc = np.array([s[r]["accuracy"] for r in RUNS])
    rows = [[NAME["whitespace"], f"{s['whitespace']['macro_f1']:.3f}", f"{s['whitespace']['accuracy']:.3f}", f"{sn['whitespace']['macro_f1']:.3f}"],
            [NAME["baseline"] + "(형태소 전체 LR)", f"{s['baseline']['macro_f1']:.3f}", f"{s['baseline']['accuracy']:.3f}", f"{sn['baseline']['macro_f1']:.3f}"]]
    rows += [[NAME[r], f"{s[r]['macro_f1']:.3f}", f"{s[r]['accuracy']:.3f}", f"{sn[r]['macro_f1']:.3f}"] for r in RUNS]
    rows.append(["BERT 세 시드 평균 ± 표준편차", f"{bert.mean():.3f} ± {bert.std(ddof=1):.3f}", f"{bacc.mean():.3f} ± {bacc.std(ddof=1):.3f}",
                 f"{np.mean([sn[r]['macro_f1'] for r in RUNS]):.3f}"])
    mf, mn, mc = r2["main_full"], r2["main_without_near_dup"], r2["mcnemar"]
    pc = [[NAME[k]] + [f"{v:.2f}" for v in s[k]["per_class_f1"]] for k in ("baseline", MAIN)]
    md2 = [f"# 실험 2 (Test): 기준선과 klue/bert-base", "", extra["banner"], "",
           md_table(["모델", "macro-F1", "accuracy", f"macro-F1(근접 중복 뺀 {r2['n_without_near_dup']:,}문장)"], rows), "",
           f"- 주 비교(시드 42 BERT − 기준선, macro-F1): 전체 {fmt_ci(mf['macro_f1_diff']['point'], mf['macro_f1_diff']['ci95'])}, "
           f"근접 중복 제외 {fmt_ci(mn['macro_f1_diff']['point'], mn['macro_f1_diff']['ci95'])} (Test 문장 부트스트랩 {N_BOOT:,}회).",
           f"- McNemar(보조): 기준선만 맞힘 {mc['baseline_right_bert_wrong']:,}, BERT만 맞힘 {mc['baseline_wrong_bert_right']:,}, 정확 이항 p = {mc['exact_p']:.2g}.",
           "- 시드 43·44도 기준선보다 " + ", ".join(f"{NAME[r]} {r2['seed_direction'][r]:+.3f}" for r in RUNS) + "로 방향이 같다."
           if all(v > 0 for v in r2["seed_direction"].values()) else
           "- 시드별 차이: " + ", ".join(f"{NAME[r]} {r2['seed_direction'][r]:+.3f}" for r in RUNS) + ".",
           "- 참고: 3i4K로 미세조정한 공개 모델(bespin-global/klue-roberta-small-3i4k-intent-classification)의 모델 카드 보고치는 "
           "같은 크기 평가에서 정확도 0.90, macro-F1 0.83이다. 모델과 학습 설정이 달라 범위 확인용으로만 쓴다.", "",
           "## 클래스별 F1과 가설 2", "", md_table(["모델"] + LABEL_KO, pc), "",
           md_table(["", *LABEL_KO], [["F1 개선 폭", *[f"{v:+.3f}" for v in mf["per_class_gain"].values()]],
                                      ["오류 감소율", *[f"{v:+.2f}" for v in mf["per_class_error_reduction"].values()]]]), "",
           f"가설 2 통계량(수사의문·수사명령·억양 의존의 오류 감소율 평균 − 나머지 네 클래스 평균): 전체 {fmt_ci(mf['h2']['point'], mf['h2']['ci95'])}, "
           f"근접 중복 제외 {fmt_ci(mn['h2']['point'], mn['h2']['ci95'])}.", "",
           md_table(["", *LABEL_KO], [["BERT가 고친 문장", *r2["fixed_by_bert"].values()], ["BERT가 틀리게 바꾼 문장", *r2["broken_by_bert"].values()]]), "",
           f"둘 다 틀린 문장: {r2['both_wrong']:,}.", ""]
    (out / "exp2_test.md").write_text("\n".join(md2) + "\n", encoding="utf-8")

    # experiment 4
    rows4, sens, fr = [], [], []
    for m in MODELS:
        x = r4[m]
        pa, pb = x["policy_after"], x["policy_before"]
        rows4.append([NAME[m], f"{x['temperature']:.2f}", f"{x['ece_before']:.3f}", f"{x['ece_after']:.3f}",
                      f"{x['h4a']['mean_conf']:.3f} / {x['h4a']['accuracy']:.3f}", fmt_ci(x["h4a"]["point"], x["h4a"]["ci95"]),
                      f"{pa['threshold']:.2f}", pct(pa["abstain_rate"]), f"{pa['cost_per_1000']:.0f}", f"{pb['cost_per_1000']:.0f}",
                      f"{x['policy_iu_rule_only']['cost_per_1000']:.0f}", f"{x['always_act_cost_per_1000']:.0f}",
                      pct(pa["question_misrouted_rate"])])
        sens.append([NAME[m]] + [f"{c['cost_per_1000']:.0f} ({c['threshold']:.2f})" for c in x["sensitivity_after"]])
        for when in ("before", "after"):
            for f_ in x[f"fixed_rate_{when}"]:
                fr.append([NAME[m], "보정 전" if when == "before" else "보정 뒤", pct(f_["rate"]), f"{f_['accuracy_answered']:.3f}",
                           fmt_ci(f_["h4b_target_minus_rest"], f_["h4b_ci95"], 100, 1, "%p")])
    hb = [[NAME[m], f"{r4[m]['h4b']['threshold']:.2f}", pct(r4[m]["h4b"]["abstain_rate"])]
          + [pct(r4[m]["h4b"]["by_gold_class"][c]) for c in LABEL_KO]
          + [fmt_ci(r4[m]["h4b"]["point"], r4[m]["h4b"]["ci95"], 100, 1, "%p")] for m in MODELS]
    md4 = ["# 실험 4 (Test): 확신도, 보류, 기대 비용", "", extra["banner"], "",
           "온도와 임계값은 Validation에서 정한 값을 그대로 썼다(`frozen.json`). 비용은 명령 여부에만 매겼다(잘못된 실행 10, 놓친 명령 2, 되묻기 1). "
           "1,000발화당 비용에 5초를 곱하면 추가 소요 시간이다. '억양 의존 규칙만'은 확률 임계값 없이 억양 의존 예측만 되묻는 정책, "
           "'보류 없음'은 명령 예측을 모두 실행하는 정책이다.", "",
           md_table(["모델", "온도", "ECE 보정 전", "ECE 보정 뒤", "평균 확신도 / 정확도", "확신도 − 정확도 (가설 4a)", "임계값",
                     "보류율", "비용(보정 뒤)", "비용(보정 전)", "비용(억양 의존 규칙만)", "비용(보류 없음)", "답변 누락"], rows4), "",
           "## 확률로만 생긴 보류의 분포 (가설 4b, 보정 뒤 임계값)", "",
           md_table(["모델", "임계값", "보류율"] + LABEL_KO + ["억양 의존·수사 − 나머지"], hb), "",
           "## 보류율 고정 (확률만으로 보류)", "",
           md_table(["모델", "확률", "보류율", "답한 문장의 정확도", "억양 의존·수사 − 나머지"], fr), "",
           "## 비용 민감도 (보정 뒤, 괄호는 Validation에서 고른 임계값)", "",
           md_table(["모델"] + [f"잘못된 실행 {w}·누락 {mi}" for w in (5, 10, 20) for mi in (1, 2, 3)], sens), ""]
    (out / "exp4_test.md").write_text("\n".join(md4) + "\n", encoding="utf-8")

    # experiment 5
    rows5 = []
    for m in MODELS:
        for when in ("before", "after"):
            x = r5["models"][m][when]
            rows5.append([NAME[m], "적용 전" if when == "before" else "적용 뒤"]
                         + [f"{pct(x['rates'][t]['direct'])} → {pct(x['rates'][t]['indirect'])}" for t in TYPES_MAIN + ["all"]]
                         + [pp(x["drop"]["all"]), pp(x["hope_minus_ability"])])
    sec = []
    for m in MODELS:
        x = r5["models"][m]
        hi = x["hint_indirect"]
        sec.append([NAME[m], pct(x["hope_indirect_as_statement"]), pct(x["hint_direct_detect"]), pct(hi["command"]),
                    pct(hi["abstain_after"]),
                    " / ".join(f"{lab} {pct(v['command'])}" for lab, v in hi["by_reviewer_label"].items()),
                    pct(x["control_false_positive"]["before"]), pct(x["control_false_positive"]["after"])])
    pol = [[NAME[m]] + [pct(r5["models"][m]["by_politeness"].get(k, float("nan"))) for k in ("해요체/direct", "해요체/indirect", "반말/direct", "반말/indirect")]
           for m in MODELS]
    jb = [[NAME[m]] + [f"{pct(r5['models'][m]['by_jaccard_bin'].get(f'{b}/{f}', [float('nan'), 0])[0])} ({r5['models'][m]['by_jaccard_bin'].get(f'{b}/{f}', [0, 0])[1]})"
                       for b in ("<0.3", "0.3-0.5", ">=0.5") for f in ("direct", "indirect")] for m in MODELS]
    oov = [[TYPE_KO[t], f"{r5['baseline_oov'].get(t + '/direct', float('nan')):.3f}", f"{r5['baseline_oov'].get(t + '/indirect', float('nan')):.3f}"]
           for t in ("hope", "ability", "hint")]
    rv = r5["review"]
    md5 = ["# 실험 5 (전이 세트): 직접 표현에서 간접 표현으로", "", extra["banner"], "",
           f"탐지는 '명령'으로 분류된 문장이다. 보류 정책 적용 뒤는 명령으로 실행된 문장만 탐지로 센다. 하락 폭은 '직접 탐지율 − 간접 탐지율'이고, "
           f"구간은 유형 안에서 쌍을 복원 추출한 부트스트랩({N_BOOT_PAIR:,}회, seed {SEED})이다. 검수 불일치로 주 분석에서 뺀 쌍: "
           + ", ".join(f"{TYPE_KO[p['type']]} {p['excluded']}" for p in rv["pairs"]) + " (암시는 처음부터 주 분석 밖).", "",
           md_table(["모델", "보류 정책", "희망 직접 → 간접", "가능 직접 → 간접", "40쌍 직접 → 간접", "하락 폭 (40쌍)", "희망 − 가능 하락 폭"], rows5), "",
           f"- 가설 5b(기준선 하락 폭 − BERT 시드 42 하락 폭): 적용 전 {pp(r5['h5b_before'])}, 적용 뒤 {pp(r5['h5b_after'])}.",
           "- BERT 세 시드의 탐지율 범위(적용 전): " + ", ".join(
               f"{TYPE_KO.get(t, '40쌍')} 직접 {pct(r5['seed_range']['before'][t]['direct'][0])}~{pct(r5['seed_range']['before'][t]['direct'][1])}, "
               f"간접 {pct(r5['seed_range']['before'][t]['indirect'][0])}~{pct(r5['seed_range']['before'][t]['indirect'][1])}" for t in TYPES_MAIN) + ".",
           "- 주 분석과 포함 분석은 " + ("같다(뺀 쌍이 없음)." if r5["inclusive_equals_main"] else "다르다(json 참고)."), "",
           "## 보조 지표 (보류 정책 적용 전, 암시 보류율만 적용 뒤)", "",
           f"희망 간접 문장이 진술로 분류된 비율은 학습 데이터 관례('면 좋겠' 58문장 가운데 진술 {r5['hope_convention_statement_share']:.0%})와 함께 읽는다.", "",
           md_table(["모델", "희망 간접 → 진술", "암시 직접 탐지", "암시 간접 → 명령", "암시 간접 보류(적용 뒤)",
                     "암시 간접 → 명령 (검수자 라벨별)", "통제 오탐(적용 전)", "통제 오탐(적용 뒤)"], sec), "",
           "### 높임별 탐지율 (희망·가능)", "", md_table(["모델", "해요체 직접", "해요체 간접", "반말 직접", "반말 간접"], pol), "",
           "### 학습 문장과의 거리(최근접 자카드)별 탐지율 (희망·가능, 괄호는 문장 수)", "",
           md_table(["모델"] + [f"{b} {'직접' if f == 'direct' else '간접'}" for b in ("<0.3", "0.3-0.5", ">=0.5") for f in ("direct", "indirect")], jb), "",
           "### 기준선의 미등록 형태소 비율 (보조)", "", md_table(["유형", "직접", "간접"], oov), "",
           "### 검수자가 메모를 단 통제 진술의 예측", "",
           md_table(["문장 ID"] + [NAME[m] for m in MODELS], [[i] + [r5["models"][m]["control_memo_items"][i] for m in MODELS]
                                                              for i in rv_items(r5)]), ""]
    (out / "exp5_transfer.md").write_text("\n".join(md5) + "\n", encoding="utf-8")

    jr = [[j["id"], j["claim"], j["model"], j["data"], j["stat"], j["verdict"], j.get("note", "")] for j in judg]
    mdj = ["# 가설 판정 (열 개)", "", extra["banner"], "",
           "구간이 가설 방향으로 0을 벗어나면 '지지', 0을 포함하면 '확인하지 못함', 반대 방향으로 벗어나면 '반대 방향'이다. "
           "판정이 열 개라 하나쯤은 우연히 구간이 0을 벗어날 수 있으며, 다중 비교 보정은 하지 않았다.", "",
           md_table(["가설", "주장", "모델", "데이터", "통계량 [95% 구간]", "판정", "비고"], jr), ""]
    (out / "judgments.md").write_text("\n".join(mdj) + "\n", encoding="utf-8")


def rv_items(r5: dict) -> list[str]:
    return list(next(iter(r5["models"].values()))["control_memo_items"])


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--reason", default="")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out
    run = guard(args, out)
    out.mkdir(parents=True, exist_ok=True)

    ids, texts, y, nd = load_eval_set(args.dry_run)
    items = (pd.read_csv(TRANSFER / "transfer_set.csv")
             .merge(pd.read_csv(RESULTS / "transfer" / "review_items.csv")[["item_id", "pair_in_main"]], on="item_id")
             .merge(pd.read_csv(TRANSFER / "transfer_nearest.csv")[["item_id", "max_jaccard", "nearest_label"]], on="item_id")
             .merge(pd.read_csv(TRANSFER / "reviewer_labels.csv", keep_default_na=False)[["item_id", "reviewer_label"]], on="item_id"))
    assert len(items) == 160
    review = json.loads((RESULTS / "transfer" / "review_agreement.json").read_text(encoding="utf-8"))

    v = json.loads((RESULTS / "exp4" / "validation.json").read_text(encoding="utf-8"))["models"]
    frozen = {m: {"temperature": v[VAL_KEY[m]]["temperature"], "thr_before": v[VAL_KEY[m]]["policy_before"]["threshold"],
                  "thr_after": v[VAL_KEY[m]]["policy_after"]["threshold"],
                  "sensitivity": {f"{s['wrong']}-{s['miss']}": s["threshold"] for s in v[VAL_KEY[m]]["sensitivity_after"]}}
              for m in MODELS}

    base = baseline_predictions(texts, items["text"].tolist(), args.dry_run)
    bert, bert_info = bert_logits(ids, items["item_id"].to_numpy(), args.dry_run)
    logits_eval = {"baseline": base["eval"], **{r: bert[r]["eval"] for r in RUNS}}
    logits_tf = {"baseline": base["transfer"], **{r: bert[r]["transfer"] for r in RUNS}}
    pred_eval = {"whitespace": base["whitespace"], **{m: z.argmax(1) for m, z in logits_eval.items()}}

    r2 = exp2(y, nd, pred_eval)
    r4 = exp4(y, nd, logits_eval, frozen)
    r5, tab = exp5(items, logits_tf, frozen, base["transfer_oov"], review)

    # The ten judgments.
    e1 = json.loads((RESULTS / "exp1" / "posthoc.json").read_text(encoding="utf-8"))["hypothesis_1_intervals"]
    e3 = json.loads((RESULTS / "exp3" / "run.json").read_text(encoding="utf-8"))["hypothesis_3"]
    h3_lo = min(e3["gap_1_minus_10"]["ci95"][0], e3["gap_10_minus_100"]["ci95"][0])
    sub = lambda d: verdict(d["point"], d["ci95"])  # noqa: E731
    judg = [
        {"id": "1a", "claim": "명사만이 다섯 조건 가운데 가장 낮다", "model": "LR", "data": "Validation",
         "stat": fmt_ci(e1["a_lowest_other_minus_nouns"]["point"], e1["a_lowest_other_minus_nouns"]["ci95"]), "verdict": sub(e1["a_lowest_other_minus_nouns"]),
         "note": "다음으로 낮은 조건 − 명사만"},
        {"id": "1b", "claim": "어미·조사만이 명사만보다 높다", "model": "LR", "data": "Validation",
         "stat": fmt_ci(e1["b_function_minus_nouns"]["point"], e1["b_function_minus_nouns"]["ci95"]), "verdict": sub(e1["b_function_minus_nouns"])},
        {"id": "2", "claim": "BERT의 오류 감소율은 수사의문·수사명령·억양 의존에서 더 크다", "model": "BERT 시드42 vs 기준선", "data": "Test",
         "stat": fmt_ci(r2["main_full"]["h2"]["point"], r2["main_full"]["h2"]["ci95"]), "verdict": sub(r2["main_full"]["h2"]),
         "note": f"근접 중복 제외: {sub(r2['main_without_near_dup']['h2'])}"},
        {"id": "3", "claim": "Train이 작을수록 BERT − 기준선 차이가 크다", "model": "BERT vs 기준선", "data": "Validation 뒤 절반",
         "stat": f"1%−10% {fmt_ci(e3['gap_1_minus_10']['point'], e3['gap_1_minus_10']['ci95'])}; 10%−100% {fmt_ci(e3['gap_10_minus_100']['point'], e3['gap_10_minus_100']['ci95'])}",
         "verdict": e3["verdict"], "note": "두 구간 모두 0보다 커야 지지" if h3_lo > 0 else ""},
    ]
    for m in ("baseline", MAIN):
        judg.append({"id": "4a", "claim": "보정 전 평균 확신도가 정확도보다 높다(과확신)", "model": NAME[m], "data": "Test",
                     "stat": fmt_ci(r4[m]["h4a"]["point"], r4[m]["h4a"]["ci95"]), "verdict": sub(r4[m]["h4a"]),
                     "note": f"근접 중복 제외: {sub(r4[m]['h4a_without_near_dup'])}"})
    judg += [
        {"id": "4b", "claim": "확률 보류가 억양 의존·수사 표현에 몰린다", "model": NAME[MAIN], "data": "Test",
         "stat": fmt_ci(r4[MAIN]["h4b"]["point"], r4[MAIN]["h4b"]["ci95"], 100, 1, "%p"), "verdict": sub(r4[MAIN]["h4b"]),
         "note": f"근접 중복 제외: {sub(r4[MAIN]['h4b']['without_near_dup'])}; 기준선 {fmt_ci(r4['baseline']['h4b']['point'], r4['baseline']['h4b']['ci95'], 100, 1, '%p')}"},
        {"id": "5a", "claim": "간접 표현의 탐지율이 직접 표현보다 낮다", "model": NAME[MAIN], "data": "전이 세트 40쌍",
         "stat": fmt_ci(r5["models"][MAIN]["before"]["drop"]["all"]["point"], r5["models"][MAIN]["before"]["drop"]["all"]["ci95"], 100, 1, "%p"),
         "verdict": sub(r5["models"][MAIN]["before"]["drop"]["all"]),
         "note": f"기준선 {fmt_ci(r5['models']['baseline']['before']['drop']['all']['point'], r5['models']['baseline']['before']['drop']['all']['ci95'], 100, 1, '%p')}"},
        {"id": "5b", "claim": "하락 폭은 기준선이 BERT보다 크다", "model": "기준선 − BERT 시드42", "data": "전이 세트 40쌍",
         "stat": fmt_ci(r5["h5b_before"]["point"], r5["h5b_before"]["ci95"], 100, 1, "%p"), "verdict": sub(r5["h5b_before"])},
        {"id": "5c", "claim": "하락 폭은 희망 유형이 가능 유형보다 크다", "model": NAME[MAIN], "data": "전이 세트 희망 20·가능 20쌍",
         "stat": fmt_ci(r5["models"][MAIN]["before"]["hope_minus_ability"]["point"], r5["models"][MAIN]["before"]["hope_minus_ability"]["ci95"], 100, 1, "%p"),
         "verdict": sub(r5["models"][MAIN]["before"]["hope_minus_ability"]) if r5["review"]["hypothesis_5c_judged"] else "판정하지 않음(15쌍 미만)",
         "note": f"기준선 {fmt_ci(r5['models']['baseline']['before']['hope_minus_ability']['point'], r5['models']['baseline']['before']['hope_minus_ability']['ci95'], 100, 1, '%p')}"},
    ]

    result_fp = fingerprint({"exp2": {k: round(v_["macro_f1"], 6) for k, v_ in r2["scores"].items()},
                             "exp4": {m: [round(r4[m]["ece_after"], 6), round(r4[m]["policy_after"]["cost_per_1000"], 4)] for m in MODELS},
                             "exp5": {m: round(r5["models"][m]["before"]["drop"]["all"]["point"], 6) for m in MODELS},
                             "judgments": [j["verdict"] for j in judg]})
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    banner = ("**리허설(dry run)**: Validation을 Test 대신 넣고 전이 세트에는 무작위 로짓을 넣은 점검용 출력이다. 결과로 쓰지 않는다."
              if args.dry_run else f"Test·전이 세트 1회 평가 (코드 커밋 `{run['commit'][:7]}`, 결과 지문 `{result_fp}`). "
              "온도·임계값·모델은 Validation에서 정해 동결했다.")
    write_json(out / "frozen.json", {"models": {"baseline": "morph_all LR (models/baseline_full.joblib)", **{r: f"klue/bert-base {r}" for r in RUNS}},
                                     "main_bert": MAIN, "validation_parameters": frozen, "jaccard_bins": JACCARD_BINS,
                                     "n_boot": N_BOOT, "n_boot_pair": N_BOOT_PAIR, "seed": SEED})
    write_json(out / "exp2_test.json", {**r2, "evaluated_set": "Validation (dry run)" if args.dry_run else "Test"})
    write_json(out / "exp4_test.json", r4)
    write_json(out / "exp5_transfer.json", r5)
    tab.drop(columns=["jaccard_bin"]).to_csv(out / "transfer_predictions.csv", index=False)
    write_reports(out, r2, r4, r5, judg, {"banner": banner})
    write_json(out / "judgments.json", judg)

    if not args.dry_run:
        flag_path = out / FLAG_NAME
        inputs = {"test_file_sha256": sha256_file(RAW / "github" / "fci_test.txt"), "baseline_model_sha256": base["model_sha256"],
                  "baseline_val_repro_max_abs_diff": base["val_repro_max_abs_diff"], "bert": bert_info}
        if args.rescore:
            flag = json.loads(flag_path.read_text(encoding="utf-8"))
            flag["rescored"].append({"at": stamp, "commit": run["commit"], "reason": args.reason, "result_fingerprint": result_fp,
                                     "same_as_first": result_fp == flag["result_fingerprint"]})
        else:
            flag = {"evaluated_at": stamp, "commit": run["commit"], "result_fingerprint": result_fp, "inputs": inputs, "rescored": []}
        write_json(flag_path, flag)
    print((out / "judgments.md").read_text(encoding="utf-8"))
    print("result fingerprint", result_fp)


if __name__ == "__main__":
    main()
