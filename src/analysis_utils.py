"""Loaders and metrics shared by the Validation-stage analyses of experiments 2-4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SPLITS  # noqa: E402

BERT_RAW = RESULTS / "exp2" / "raw"
BASE_RAW = RESULTS / "baseline" / "runs"
K = 7
TARGET = [4, 5, 6]  # rhetorical question, rhetorical command, intonation-dependent (hypothesis 2)


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def per_class_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(per_class_f1(y, p).mean())


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    zt = z / t
    zt = zt - zt.max(1, keepdims=True)
    logp = zt - np.log(np.exp(zt).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(lambda t: nll(z, y, t), bounds=(0.05, 10.0), method="bounded", options={"xatol": 1e-4})
    return float(res.x)


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list[dict]]:
    """Expected calibration error over max-probability bins (equal width)."""
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    rows, total = [], 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n:
            acc, c = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            total += n / len(y) * abs(acc - c)
            rows.append({"bin": b, "lo": round(lo, 4), "hi": round(hi, 4), "n": n, "accuracy": acc, "confidence": c})
    return float(total), rows


def load_bert(run: str) -> dict:
    d = np.load(BERT_RAW / "runs" / run / "val_logits.npz", allow_pickle=True)
    out = {"ids": d["ids"].astype(str), "y": d["labels"].astype(int), "logits": d["logits"].astype(np.float64)}
    ep = BERT_RAW / "runs" / run / "val_pred_epochs.npz"
    if ep.exists():
        out["epoch_preds"] = np.load(ep, allow_pickle=True)["preds"].astype(int)
    out["metrics"] = json.loads((BERT_RAW / "runs" / run / "metrics.json").read_text(encoding="utf-8"))
    return out


def load_baseline(run: str) -> dict:
    d = np.load(BASE_RAW / run / "val_logprob.npz", allow_pickle=True)
    return {"ids": d["ids"].astype(str), "y": d["labels"].astype(int), "logits": d["logprob"].astype(np.float64)}


def val_near_dup_mask(ids: np.ndarray) -> np.ndarray:
    nd = pd.read_csv(SPLITS / "near_dup.csv")
    flagged = set(nd[(nd["split"] == "val") & nd["near_dup"]]["id"])
    return np.array([i in flagged for i in ids])


def bert_runs(prefix: str) -> list[str]:
    root = BERT_RAW / "runs"
    return sorted(p.name for p in root.glob(f"{prefix}_s*")) if root.exists() else []
