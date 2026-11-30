"""Fix the 1% and 10% Train subsamples for experiment 3.

Usage:  python -I src/make_subsamples.py

Each seed (42, 43, 44) draws its own label-stratified subsample from Train
(train_test_split, random_state=seed). The baseline and BERT read the same
file, so both models see exactly the same sentences.
Writes data/splits/subsamples.csv (seed, frac, id) and results/data/subsamples.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEEDS, SPLITS, fingerprint, write_json  # noqa: E402

FRACS = [0.01, 0.10]


def main() -> None:
    ids = pd.read_csv(SPLITS / "split_ids.csv")
    tr = ids[ids["split"] == "train"].reset_index(drop=True)
    rows = []
    for seed in SEEDS:
        for frac in FRACS:
            sub, _ = train_test_split(tr, train_size=frac, stratify=tr["label"], random_state=seed)
            rows += [{"seed": seed, "frac": frac, "id": i} for i in sorted(sub["id"])]
    out = pd.DataFrame(rows)
    out.to_csv(SPLITS / "subsamples.csv", index=False)

    counts = out.groupby(["seed", "frac"]).size().to_dict()
    label_of = dict(zip(tr["id"], tr["label"]))
    by_label = {f"{s}/{f}": out[(out.seed == s) & (out.frac == f)]["id"].map(label_of).value_counts().sort_index().to_dict()
                for s, f in counts}
    info = {
        "fractions": FRACS, "seeds": SEEDS, "n_train": len(tr),
        "sizes": {f"{s}/{f}": n for (s, f), n in counts.items()},
        "label_counts": by_label,
        "subsample_fingerprint": fingerprint(sorted(map(tuple, out[["seed", "frac", "id"]].values.tolist()))),
    }
    write_json(RESULTS / "data" / "subsamples.json", info)
    for k, v in info["sizes"].items():
        print(f"seed/frac {k}: {v} sentences  labels {by_label[k]}")
    print("subsample fingerprint", info["subsample_fingerprint"])


if __name__ == "__main__":
    main()
