"""One-time inference: logits of the frozen BERT checkpoints on Validation, Test and the transfer set.

Runs on the Kaggle T4 kernel songyonghwi/nlp-final-test-infer (kaggle/README.md) with two inputs:
  - the private dataset songyonghwi/nlp-final-inputs: split ids (Test labels set to -1), common.py and
    transfer_texts.csv (item ids and sentences only, no gold labels);
  - the output of the training kernel songyonghwi/nlp-final-exp2-bert: ckpt/full_s42..44,
    runs/full_s*/val_logits.npz and max_length.json.
The official Test file is downloaded from the pinned commit of the authors' repository and its SHA-256
checked; its label column is dropped on reading, so nothing here can score Test. Scoring happens once,
locally, in src/final_eval.py. Validation logits are recomputed with the same batches as in training and
compared with the saved ones (reproduction check; fp16 on GPU may differ in the last digits).

Outputs (/kaggle/working/final_infer/): <run>/{val,test,transfer}_logits.npz (ids, logits),
check.json (Validation reproduction per run), run.json (inputs, versions, fingerprints).
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_URL = ("https://raw.githubusercontent.com/warnikchow/3i4k/cfa90c15f808becafca2d8ef8649b8b71f6bbe71/"
             "data/train_val_test/fci_train_val.txt")
TRAIN_SHA256 = "646f450b84992c6df806ea72aa35374db7ec30d7739920b86dfa878e73b69079"
TEST_URL = ("https://raw.githubusercontent.com/warnikchow/3i4k/cfa90c15f808becafca2d8ef8649b8b71f6bbe71/"
            "data/train_val_test/fci_test.txt")
TEST_SHA256 = "d74c5b376c7d231bd4d5a94de855e47b6e70c96abeeaaf75cffbdb8506a87ff2"
RUNS = ["full_s42", "full_s43", "full_s44"]
EVAL_BATCH = 128  # same as the training kernel, so Validation batches match
INPUT = Path("/kaggle/input")
ON_KAGGLE = INPUT.exists()


def one(paths: list[Path], what: str) -> Path:
    if len(paths) != 1:
        raise FileNotFoundError(f"{what}: expected one match, found {[str(p) for p in paths]}")
    return paths[0]


if ON_KAGGLE:
    sys.path.insert(0, str(one(sorted(INPUT.rglob("common.py")), "common.py").parent))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fingerprint, normalize_text, read_3i4k_txt  # noqa: E402


def fetch(url: str, sha: str, name: str) -> Path:
    path = Path("/tmp") / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha:
        raise RuntimeError(f"{name} hash mismatch: {digest}")
    return path


def main() -> None:
    import torch
    import transformers
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    out = Path("/kaggle/working/final_infer")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False

    ids = pd.read_csv(one(sorted(INPUT.rglob("split_ids_kaggle.csv")), "split ids"))
    assert (ids.loc[ids["split"] == "test", "label"] == -1).all()
    split_fp = fingerprint(sorted(map(tuple, ids[["id", "split"]].values.tolist())))
    train_text = {f"tr{i:05d}": normalize_text(t) for i, (_, t) in enumerate(read_3i4k_txt(fetch(TRAIN_URL, TRAIN_SHA256, "fci_train_val.txt")))}
    # Labels of the official Test file are dropped right here.
    test_text = [normalize_text(t) for _, t in read_3i4k_txt(fetch(TEST_URL, TEST_SHA256, "fci_test.txt"))]
    test_ids = [f"te{i:04d}" for i in range(len(test_text))]
    assert test_ids == ids.loc[ids["split"] == "test", "id"].tolist()
    tf = pd.read_csv(one(sorted(INPUT.rglob("transfer_texts.csv")), "transfer texts"))
    assert list(tf.columns) == ["item_id", "text"] and len(tf) == 160
    tf_text = [normalize_text(t) for t in tf["text"]]
    val_label = dict(zip(ids["id"], ids["label"]))

    ml_path = one([p for p in INPUT.rglob("max_length.json") if (p.parent / "ckpt").exists()], "max_length.json")
    max_len = json.loads(ml_path.read_text())["max_length"]
    train_out = ml_path.parent
    print(f"device={device} max_length={max_len} training output={train_out}", flush=True)

    check, files = {}, {}
    for run in RUNS:
        ckpt = train_out / "ckpt" / run
        saved = np.load(train_out / "runs" / run / "val_logits.npz", allow_pickle=True)
        val_ids = saved["ids"].astype(str)
        tok = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device).eval()

        def logits(texts: list[str]) -> np.ndarray:
            chunks = []
            with torch.no_grad():
                for s in range(0, len(texts), EVAL_BATCH):
                    enc = tok(texts[s:s + EVAL_BATCH], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                    enc = {k: v.to(device) for k, v in enc.items()}
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        chunks.append(model(**enc).logits.float().cpu().numpy())
            return np.concatenate(chunks)

        z_val = logits([train_text[i] for i in val_ids])
        z_test = logits(test_text)
        z_tf = logits(tf_text)
        rd = out / run
        rd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rd / "val_logits.npz", ids=val_ids, logits=z_val.astype(np.float32))
        np.savez_compressed(rd / "test_logits.npz", ids=np.array(test_ids), logits=z_test.astype(np.float32))
        np.savez_compressed(rd / "transfer_logits.npz", ids=tf["item_id"].to_numpy(), logits=z_tf.astype(np.float32))
        y_val = np.array([val_label[i] for i in val_ids])
        f1_new = float(f1_score(y_val, z_val.argmax(1), average="macro", labels=list(range(7))))
        f1_old = float(f1_score(y_val, saved["logits"].argmax(1), average="macro", labels=list(range(7))))
        check[run] = {"val_max_abs_logit_diff": float(np.abs(z_val - saved["logits"]).max()),
                      "val_argmax_agreement": float((z_val.argmax(1) == saved["logits"].argmax(1)).mean()),
                      "val_macro_f1_recomputed": f1_new, "val_macro_f1_saved": f1_old}
        files[run] = {f: hashlib.sha256((rd / f).read_bytes()).hexdigest() for f in
                      ("val_logits.npz", "test_logits.npz", "transfer_logits.npz")}
        print(run, check[run], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out / "check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    info = {"runs": RUNS, "max_length": max_len, "eval_batch": EVAL_BATCH, "fp16_autocast": device.type == "cuda",
            "split_fingerprint": split_fp, "test_sha256": TEST_SHA256, "n_test": len(test_ids), "n_transfer": len(tf),
            "transfer_text_fingerprint": fingerprint(list(zip(tf["item_id"], tf_text))), "output_sha256": files,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "numpy": np.__version__,
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "seconds_total": round(time.time() - t0, 1)}
    (out / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
