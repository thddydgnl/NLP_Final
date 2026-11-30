"""Experiments 2 and 3 (BERT side): fine-tune klue/bert-base on Train, select by Validation macro-F1.

Runs on a CUDA GPU (Kaggle T4 kernel; see kaggle/README.md). Locally:
    python -I src/exp2_bert.py [--mode all|smoke] [--out DIR]

Settings follow docs/preregistration.md (section 4 and the change table):
AdamW (lr 2e-5, weight decay 0.01), constant learning rate as in the week-11 loop,
batch 32, gradient-norm clipping 1.0, dynamic padding, fp16 autocast, and the
epoch with the highest Validation macro-F1 is kept (ties go to the earlier epoch).
max_length is the smallest multiple of 8 that truncates at most 0.1% of Train.

Runs: full Train with seeds 42/43/44 (3 epochs, checkpoints saved), and the fixed
10% (3 epochs) and 1% subsamples from data/splits/subsamples.csv. The 1% runs use
30 epochs (updates matched to 10%) and, as a side comparison, 3 epochs.
Only the official Train file is read. The official Test file is never downloaded
here; Test is scored once, later, after every choice is frozen.

Outputs (DIR): max_length.json, run.json, runs/<run>/{history.json, metrics.json,
val_logits.npz (best epoch), val_pred_epochs.npz (argmax of every epoch, for
selection on one half of Validation)}, ckpt/<run>/ (model + tokenizer, full-Train runs only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MODE = "all"  # "smoke" pushes a tiny end-to-end check before the real run

MODEL = "klue/bert-base"
MODEL_REVISION = "77c8b3d707df785034b4e50f2da5d37be5f0f546"
TRAIN_URL = ("https://raw.githubusercontent.com/warnikchow/3i4k/cfa90c15f808becafca2d8ef8649b8b71f6bbe71/"
             "data/train_val_test/fci_train_val.txt")
TRAIN_SHA256 = "646f450b84992c6df806ea72aa35374db7ec30d7739920b86dfa878e73b69079"
LR, WEIGHT_DECAY, BATCH, EVAL_BATCH, CLIP = 2e-5, 0.01, 32, 128, 1.0
MAX_TRUNC_SHARE = 0.001
SEEDS = [42, 43, 44]
ON_KAGGLE = Path("/kaggle/input").exists()


def find_input(name: str) -> Path:
    """Repo path locally; anywhere under /kaggle/input on Kaggle."""
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(name))
        if not hits:
            raise FileNotFoundError(name)
        return hits[0]
    root = Path(__file__).resolve().parents[1]
    return {"split_ids_kaggle.csv": root / "data/splits/split_ids.csv",
            "subsamples.csv": root / "data/splits/subsamples.csv"}[name]


if ON_KAGGLE:
    sys.path.insert(0, str(find_input("common.py").parent))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, fingerprint, normalize_text, read_3i4k_txt  # noqa: E402


def train_file() -> Path:
    local = Path(__file__).resolve().parents[1] / "data/raw/github/fci_train_val.txt"
    path = local if local.exists() else Path("/tmp/fci_train_val.txt")
    if not path.exists():
        urllib.request.urlretrieve(TRAIN_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TRAIN_SHA256:
        raise RuntimeError(f"official Train file hash mismatch: {digest}")
    return path


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    texts = {f"tr{i:05d}": normalize_text(t) for i, (_, t) in enumerate(read_3i4k_txt(train_file()))}
    ids = pd.read_csv(find_input("split_ids_kaggle.csv"))
    # Fingerprint over every (id, split) pair, Test ids included, so it equals the local split fingerprint.
    # The Kaggle copy carries no Test labels (set to -1) and no sentence text at all.
    split_fp = fingerprint(sorted(map(tuple, ids[["id", "split"]].values.tolist())))
    ids = ids[ids["split"].isin(["train", "val"])].copy()
    ids["text"] = ids["id"].map(texts)
    assert ids["text"].notna().all()
    tr = ids[ids["split"] == "train"].reset_index(drop=True)
    va = ids[ids["split"] == "val"].reset_index(drop=True)
    subs = pd.read_csv(find_input("subsamples.csv"))
    return tr, va, subs, split_fp


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_max_length(lengths: np.ndarray) -> dict:
    m = 8
    while np.mean(lengths > m) > MAX_TRUNC_SHARE:
        m += 8
    pct = {f"p{q}": float(np.percentile(lengths, q)) for q in (50, 90, 95, 99, 99.9)}
    return {"max_length": m, "truncated_share": float(np.mean(lengths > m)), "truncated_n": int(np.sum(lengths > m)),
            "n_train": int(len(lengths)), "mean": float(lengths.mean()), "max": int(lengths.max()), **pct}


def main() -> None:
    import torch
    import transformers
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=MODE, choices=["all", "smoke"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else (Path("/kaggle/working/exp2_bert") if ON_KAGGLE
                                           else Path(__file__).resolve().parents[1] / "results/exp2/raw")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    t_start = time.time()

    tr, va, subs, split_fp = load_data()
    sub_fp = fingerprint(sorted(map(tuple, subs[["seed", "frac", "id"]].values.tolist())))
    if args.mode == "smoke":
        tr = tr.sample(600, random_state=0).reset_index(drop=True)
        va = va.sample(300, random_state=0).reset_index(drop=True)
        runs = [("full_s42", None, 42, 1), ("p01_s42", tr["id"].sample(64, random_state=0).tolist(), 42, 2)]
    else:
        runs = [(f"full_s{s}", None, s, 3) for s in SEEDS]
        for frac, tag, epochs in ((0.10, "p10", 3), (0.01, "p01", 30), (0.01, "p01e3", 3)):
            for s in SEEDS:
                runs.append((f"{tag}_s{s}", subs[(subs.seed == s) & (np.isclose(subs.frac, frac))]["id"].tolist(), s, epochs))
    print(f"mode={args.mode} device={device} train={len(tr)} val={len(va)} runs={[r[0] for r in runs]}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    raw_len = np.array([len(x) for x in tok(tr["text"].tolist(), truncation=False)["input_ids"]])
    ml = pick_max_length(raw_len)
    (out / "max_length.json").write_text(json.dumps(ml, indent=2), encoding="utf-8")
    max_len = ml["max_length"]
    print("max_length", ml, flush=True)

    def encode(df: pd.DataFrame) -> list[dict]:
        enc = tok(df["text"].tolist(), truncation=True, max_length=max_len)
        return [{"input_ids": enc["input_ids"][i], "token_type_ids": enc["token_type_ids"][i], "label": int(l)}
                for i, l in enumerate(df["label"])]

    enc_tr = dict(zip(tr["id"], encode(tr)))
    enc_va = encode(va)
    y_va = va["label"].to_numpy()

    def collate(batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        tt = torch.zeros((len(batch), n), dtype=torch.long)
        am = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            tt[i, :k] = torch.tensor(b["token_type_ids"])
            am[i, :k] = 1
        return {"input_ids": ids, "token_type_ids": tt, "attention_mask": am,
                "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long)}

    def predict(model) -> np.ndarray:
        model.eval()
        loader = torch.utils.data.DataLoader(enc_va, batch_size=EVAL_BATCH, shuffle=False, collate_fn=collate)
        chunks = []
        with torch.no_grad():
            for b in loader:
                b = {k: v.to(device) for k, v in b.items() if k != "labels"}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    chunks.append(model(**b).logits.float().cpu().numpy())
        return np.concatenate(chunks)

    summary = {}
    for name, sub_ids, seed, epochs in runs:
        t_run = time.time()
        data = list(enc_tr.values()) if sub_ids is None else [enc_tr[i] for i in sub_ids]
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=MODEL_REVISION, num_labels=7).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        loader = torch.utils.data.DataLoader(data, batch_size=BATCH, shuffle=True, collate_fn=collate,
                                             generator=torch.Generator().manual_seed(seed))
        history, best, epoch_preds = [], {"macro_f1": -1.0}, []
        steps = 0
        for epoch in range(1, epochs + 1):
            model.train()
            t_ep, losses = time.time(), []
            for b in loader:
                b = {k: v.to(device) for k, v in b.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = model(**b).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                steps += 1
            logits = predict(model)
            pred = logits.argmax(1)
            epoch_preds.append(pred.astype(np.int8))
            f1 = float(f1_score(y_va, pred, average="macro", labels=list(range(7))))
            rec = {"epoch": epoch, "steps": steps, "train_loss": float(np.mean(losses)), "val_macro_f1": f1,
                   "val_accuracy": float(accuracy_score(y_va, pred)), "seconds": round(time.time() - t_ep, 1)}
            history.append(rec)
            print(name, rec, flush=True)
            if f1 > best["macro_f1"]:  # strict: ties keep the earlier epoch
                best = {"macro_f1": f1, "epoch": epoch, "logits": logits}
                if sub_ids is None:
                    model.save_pretrained(out / "ckpt" / name)
                    tok.save_pretrained(out / "ckpt" / name)
        pred = best["logits"].argmax(1)
        metrics = {"run": name, "seed": seed, "n_train": len(data), "epochs": epochs, "steps": steps,
                   "best_epoch": best["epoch"], "val_macro_f1": best["macro_f1"],
                   "val_accuracy": float(accuracy_score(y_va, pred)),
                   "val_per_class_f1": dict(zip(LABEL_KO, f1_score(y_va, pred, average=None, labels=list(range(7))).tolist())),
                   "val_confusion": confusion_matrix(y_va, pred, labels=list(range(7))).tolist(),
                   "seconds": round(time.time() - t_run, 1)}
        rd = out / "runs" / name
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (rd / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(rd / "val_logits.npz", ids=va["id"].to_numpy(), labels=y_va, logits=best["logits"].astype(np.float32))
        np.savez_compressed(rd / "val_pred_epochs.npz", ids=va["id"].to_numpy(), labels=y_va, preds=np.stack(epoch_preds))
        summary[name] = {k: metrics[k] for k in ("seed", "n_train", "epochs", "best_epoch", "val_macro_f1", "val_accuracy", "seconds")}
        print("DONE", name, summary[name], flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    run_info = {
        "mode": args.mode, "model": MODEL, "model_revision": MODEL_REVISION,
        "settings": {"lr": LR, "weight_decay": WEIGHT_DECAY, "scheduler": "none (constant)", "batch": BATCH, "clip": CLIP,
                     "fp16_autocast": device.type == "cuda", "max_length": max_len},
        "split_fingerprint": split_fp, "subsample_fingerprint": sub_fp, "n_train": len(tr), "n_val": len(va),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "gpu": gpu},
        "runs": summary,
        "result_fingerprint": fingerprint({"split": split_fp, "subsample": sub_fp, "max_length": max_len,
                                           "runs": {k: round(v["val_macro_f1"], 6) for k, v in summary.items()}}),
        "seconds_total": round(time.time() - t_start, 1),
    }
    (out / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(run_info, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
