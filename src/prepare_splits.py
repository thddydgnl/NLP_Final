"""Clean the official Train file, split it into Train/Validation, and audit near-duplicates.

Usage:  python -I src/prepare_splits.py

Rules (docs/preregistration.md, section 2):
- normalize every sentence (NFC, trim, collapse whitespace);
- official Train only: drop empty sentences, keep one copy of exact duplicates
  with the same label, drop every copy of a sentence that carries different labels;
- official Test: normalize only, never drop;
- stratified 85/15 split of the cleaned official Train, random_state=42;
- near-duplicate = character 3-gram Jaccard >= 0.8 with any training sentence.

Outputs (sentence text is never written; ids refer to line order in the original files):
  data/splits/split_ids.csv      id, split, label
  data/splits/dropped_ids.csv    id, reason
  data/splits/near_dup.csv       id, split, max_jaccard, nearest_id, near_dup
  results/data/split_summary.json / .md
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LABEL_KO, LABELS, RAW, RESULTS, SEED, SPLITS, fingerprint, md_table,  # noqa: E402
                    normalize_text, read_3i4k_txt, write_json)

NEAR_DUP = 0.8
CHUNK = 512


def char3(s: str) -> list[str]:
    """Set of character 3-grams (the whole string if shorter than 3 characters)."""
    return sorted({s[i:i + 3] for i in range(len(s) - 2)}) if len(s) >= 3 else [s]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = read_3i4k_txt(RAW / "github" / "fci_train_val.txt")
    te = read_3i4k_txt(RAW / "github" / "fci_test.txt")
    train = pd.DataFrame({"id": [f"tr{i:05d}" for i in range(len(tr))],
                          "label": [l for l, _ in tr], "text": [normalize_text(t) for _, t in tr]})
    test = pd.DataFrame({"id": [f"te{i:04d}" for i in range(len(te))],
                         "label": [l for l, _ in te], "text": [normalize_text(t) for _, t in te]})
    return train, test


def clean(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dropped = []
    empty = train["text"].eq("")
    dropped += [(i, "empty") for i in train.loc[empty, "id"]]
    train = train[~empty]

    labels_by_text = train.groupby("text")["label"].agg(lambda s: set(s))
    conflicting = set(labels_by_text[labels_by_text.map(len) > 1].index)
    is_conf = train["text"].isin(conflicting)
    dropped += [(i, "conflicting_labels") for i in train.loc[is_conf, "id"]]
    train = train[~is_conf]

    dup = train.duplicated(subset=["text", "label"], keep="first")
    dropped += [(i, "exact_duplicate") for i in train.loc[dup, "id"]]
    train = train[~dup]
    return train.reset_index(drop=True), pd.DataFrame(dropped, columns=["id", "reason"])


def max_jaccard(queries: list[str], refs: list[str], ref_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """For each query, the highest char-3-gram Jaccard similarity to any reference sentence."""
    vec = CountVectorizer(analyzer=char3, binary=True, dtype=np.int32)
    R = vec.fit_transform(refs).tocsr()
    RT = R.T.tocsc()
    ref_size = np.asarray(R.sum(axis=1)).ravel()
    Q = vec.transform(queries).tocsr()
    q_size = np.array([len(char3(q)) for q in queries])
    best = np.zeros(len(queries))
    best_idx = np.full(len(queries), -1)
    for start in range(0, len(queries), CHUNK):
        P = sparse.csr_matrix(Q[start:start + CHUNK] @ RT)
        if P.nnz == 0:
            continue
        rows = np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))
        inter = P.data.astype(float)
        jac = inter / (q_size[start + rows] + ref_size[P.indices] - inter)
        order = np.lexsort((-jac, rows))           # per row, highest Jaccard first
        first = np.unique(rows[order], return_index=True)[1]
        pick = order[first]
        best[start + rows[pick]] = jac[pick]
        best_idx[start + rows[pick]] = P.indices[pick]
    nearest = [ref_ids[i] if i >= 0 else "" for i in best_idx]
    return best, nearest


def main() -> None:
    train_all, test = load()
    n_raw = len(train_all)
    cleaned, dropped = clean(train_all)

    tr_idx, va_idx = train_test_split(np.arange(len(cleaned)), test_size=0.15,
                                      stratify=cleaned["label"], random_state=SEED)
    tr = cleaned.iloc[np.sort(tr_idx)]
    va = cleaned.iloc[np.sort(va_idx)]

    split_ids = pd.concat([
        tr[["id", "label"]].assign(split="train"),
        va[["id", "label"]].assign(split="val"),
        test[["id", "label"]].assign(split="test"),
    ])[["id", "split", "label"]]
    SPLITS.mkdir(parents=True, exist_ok=True)
    split_ids.to_csv(SPLITS / "split_ids.csv", index=False)
    dropped.to_csv(SPLITS / "dropped_ids.csv", index=False)

    # Near-duplicates: Validation vs Train; Test vs Train and vs Validation (the stricter of the two).
    va_j, va_n = max_jaccard(va["text"].tolist(), tr["text"].tolist(), tr["id"].tolist())
    te_j_tr, te_n_tr = max_jaccard(test["text"].tolist(), tr["text"].tolist(), tr["id"].tolist())
    te_j_va, te_n_va = max_jaccard(test["text"].tolist(), va["text"].tolist(), va["id"].tolist())
    te_j = np.maximum(te_j_tr, te_j_va)
    te_n = [a if x >= y else b for a, b, x, y in zip(te_n_tr, te_n_va, te_j_tr, te_j_va)]
    nd = pd.concat([
        pd.DataFrame({"id": va["id"].values, "split": "val", "max_jaccard": va_j.round(4), "nearest_id": va_n}),
        pd.DataFrame({"id": test["id"].values, "split": "test", "max_jaccard": te_j.round(4), "nearest_id": te_n}),
    ])
    nd["near_dup"] = nd["max_jaccard"] >= NEAR_DUP
    nd.to_csv(SPLITS / "near_dup.csv", index=False)

    counts = {name: Counter(df["label"]) for name, df in (("train", tr), ("val", va), ("test", test))}
    reasons = Counter(dropped["reason"])
    summary = {
        "official_train_rows": n_raw,
        "dropped": dict(reasons),
        "cleaned_official_train_rows": len(cleaned),
        "sizes": {"train": len(tr), "val": len(va), "test": len(test)},
        "label_counts": {s: {LABEL_KO[k]: c[k] for k in LABELS} for s, c in counts.items()},
        "near_dup_threshold": NEAR_DUP,
        "near_dup": {
            "val_rate": round(float((va_j >= NEAR_DUP).mean()), 4), "val_n": int((va_j >= NEAR_DUP).sum()),
            "val_exact": int((va_j >= 0.9999).sum()),
            "test_rate": round(float((te_j >= NEAR_DUP).mean()), 4), "test_n": int((te_j >= NEAR_DUP).sum()),
            "test_exact": int((te_j >= 0.9999).sum()),
        },
        "split_fingerprint": fingerprint(sorted(map(tuple, split_ids[["id", "split"]].values.tolist()))),
    }
    write_json(RESULTS / "data" / "split_summary.json", summary)

    rows = []
    for k in LABELS:
        rows.append([LABEL_KO[k]] + [f"{counts[s][k]:,} ({counts[s][k] / summary['sizes'][s]:.1%})" for s in ("train", "val", "test")])
    rows.append(["합계"] + [f"{summary['sizes'][s]:,}" for s in ("train", "val", "test")])
    n = summary["near_dup"]
    md = [
        "# 정제와 분할", "",
        f"공식 Train {n_raw:,}문장에서 {sum(reasons.values()):,}문장을 지워 {len(cleaned):,}문장을 남겼다. "
        f"사유별로 완전 중복 {reasons.get('exact_duplicate', 0):,}, 라벨 충돌 {reasons.get('conflicting_labels', 0):,}, 빈 문장 {reasons.get('empty', 0):,}이다. "
        "이를 라벨 층화로 85:15로 나눴고, 공식 Test는 정규화만 했다.", "",
        md_table(["의도", "Train", "Validation", "Test"], rows), "",
        "## 근접 중복 (문자 3-gram 자카드 0.8 이상)", "",
        f"- Validation: {n['val_n']:,}문장 ({n['val_rate']:.1%}), 그중 완전히 같은 문장 {n['val_exact']:,}",
        f"- Test (Train·Validation과 비교): {n['test_n']:,}문장 ({n['test_rate']:.1%}), 그중 완전히 같은 문장 {n['test_exact']:,}", "",
        "Test 점수는 전체와 근접 중복을 뺀 부분집합 두 가지로 보고한다.", "",
        f"분할 지문: `{summary['split_fingerprint']}`",
    ]
    (RESULTS / "data" / "split_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
