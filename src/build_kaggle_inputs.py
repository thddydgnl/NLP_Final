"""Stage the files the Kaggle GPU kernels need.

Usage:  python -I src/build_kaggle_inputs.py [--mode all|smoke]

kaggle/inputs/  (private Kaggle dataset 'nlp-final-inputs')
    split_ids_kaggle.csv  id, split, label for every row; Test labels are replaced by -1
    subsamples.csv        fixed 1% / 10% Train subsamples (src/make_subsamples.py)
    common.py             shared helpers
    transfer_texts.csv    transfer-set item ids and sentences only (no gold labels), for the final inference
kaggle/exp2_bert/exp2_bert.py              copy of src/exp2_bert.py with MODE set (training)
kaggle/test_infer/final_infer_bert.py      copy of src/final_infer_bert.py (one-time inference)

No 3i4K sentence is staged: the kernels download the official files themselves and check
their SHA-256. The training kernel never downloads the official Test file.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SPLITS, TRANSFER  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "smoke"])
    args = ap.parse_args()

    inp = ROOT / "kaggle" / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(SPLITS / "split_ids.csv")
    ids.loc[ids["split"] == "test", "label"] = -1
    ids.to_csv(inp / "split_ids_kaggle.csv", index=False)
    shutil.copy(SPLITS / "subsamples.csv", inp / "subsamples.csv")
    shutil.copy(ROOT / "src" / "common.py", inp / "common.py")
    pd.read_csv(TRANSFER / "transfer_set.csv")[["item_id", "text"]].to_csv(inp / "transfer_texts.csv", index=False)

    src = (ROOT / "src" / "exp2_bert.py").read_text(encoding="utf-8")
    assert 'MODE = "all"' in src
    (ROOT / "kaggle" / "exp2_bert" / "exp2_bert.py").write_text(src.replace('MODE = "all"', f'MODE = "{args.mode}"'),
                                                                encoding="utf-8")
    infer = ROOT / "kaggle" / "test_infer"
    infer.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "src" / "final_infer_bert.py", infer / "final_infer_bert.py")
    print(f"staged inputs ({len(ids):,} id rows, Test labels hidden, 160 transfer sentences without labels), "
          f"exp2_bert.py with MODE={args.mode}, final_infer_bert.py")


if __name__ == "__main__":
    main()
