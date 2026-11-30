"""Baseline fits shared by experiments 2-4 (CPU).

Usage:  python -I src/baseline_runs.py

The baseline is the condition experiment 1 selected: Kiwi morphemes (all tags),
TF-IDF over token 1-2-grams and logistic regression (C=1.0) in one Pipeline,
fitted on Train only. This script fits it on full Train (deterministic, so one fit)
and on the fixed 1% / 10% subsamples of each seed (data/splits/subsamples.csv),
then saves Validation log-probabilities for every fit. The Test split is not read.

Outputs: results/baseline/runs/<run>/{metrics.json, val_logprob.npz}, results/baseline/run.json,
models/baseline_full.joblib (git-ignored; reused for the one-time Test evaluation and the demo).
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, LABELS, RESULTS, ROOT, SEED, SEEDS, SPLITS, fingerprint, write_json  # noqa: E402
from exp1_preprocessing import kiwi_tokens, load_splits, make_doc  # noqa: E402

OUT = RESULTS / "baseline"
COND = "morph_all"


def make_pipeline() -> Pipeline:
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2))
    return Pipeline([("tfidf", vec), ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))])


def main() -> None:
    t0 = time.time()
    tr, va, split_fp = load_splits()
    toks = kiwi_tokens(tr["id"].tolist() + va["id"].tolist(), tr["text"].tolist() + va["text"].tolist())
    doc = {i: make_doc(t, toks[i], COND) for i, t in zip(pd.concat([tr["id"], va["id"]]), pd.concat([tr["text"], va["text"]]))}
    subs = pd.read_csv(SPLITS / "subsamples.csv")
    sub_fp = fingerprint(sorted(map(tuple, subs[["seed", "frac", "id"]].values.tolist())))
    label_of = dict(zip(tr["id"], tr["label"]))
    d_va, y_va = [doc[i] for i in va["id"]], va["label"].to_numpy()

    runs = [("full", tr["id"].tolist(), None)]
    for frac, tag in ((0.10, "p10"), (0.01, "p01")):
        for s in SEEDS:
            runs.append((f"{tag}_s{s}", subs[(subs.seed == s) & np.isclose(subs.frac, frac)]["id"].tolist(), s))

    summary = {}
    for name, ids, seed in runs:
        t_run = time.time()
        pipe = make_pipeline()
        pipe.fit([doc[i] for i in ids], [label_of[i] for i in ids])
        classes = pipe.named_steps["clf"].classes_
        assert list(classes) == LABELS, classes  # every subsample keeps all seven labels
        logprob = pipe.predict_log_proba(d_va)
        pred = logprob.argmax(1)
        m = {"run": name, "seed": seed, "n_train": len(ids), "val_macro_f1": float(f1_score(y_va, pred, average="macro")),
             "val_accuracy": float(accuracy_score(y_va, pred)),
             "val_per_class_f1": dict(zip(LABEL_KO, f1_score(y_va, pred, average=None, labels=LABELS).tolist())),
             "val_confusion": confusion_matrix(y_va, pred, labels=LABELS).tolist(),
             "vocab": len(pipe.named_steps["tfidf"].vocabulary_), "seconds": round(time.time() - t_run, 1)}
        rd = OUT / "runs" / name
        rd.mkdir(parents=True, exist_ok=True)
        write_json(rd / "metrics.json", m)
        np.savez_compressed(rd / "val_logprob.npz", ids=va["id"].to_numpy(), labels=y_va, logprob=logprob.astype(np.float32))
        if name == "full":
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump(pipe, ROOT / "models" / "baseline_full.joblib", compress=3)
        summary[name] = {k: m[k] for k in ("seed", "n_train", "val_macro_f1", "val_accuracy", "vocab", "seconds")}
        print(f"{name:8s} n={len(ids):>6,}  macro-F1 {m['val_macro_f1']:.4f}  acc {m['val_accuracy']:.4f}  {m['seconds']}s", flush=True)

    exp1 = pd.read_csv(RESULTS / "exp1" / "metrics.csv").set_index("name").loc[f"LR:{COND}", "macro_f1"]
    assert abs(summary["full"]["val_macro_f1"] - exp1) < 1e-9, (summary["full"], exp1)
    write_json(OUT / "run.json", {
        "condition": COND, "split_fingerprint": split_fp, "subsample_fingerprint": sub_fp, "runs": summary,
        "matches_exp1_selected": True,
        "result_fingerprint": fingerprint({"split": split_fp, "subsample": sub_fp,
                                           "runs": {k: round(v["val_macro_f1"], 6) for k, v in summary.items()}}),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
        "seconds_total": round(time.time() - t0, 1),
    })


if __name__ == "__main__":
    main()
