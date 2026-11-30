"""Check the downloaded 3i4K files against each other and against published counts.

Usage:  python -I src/verify_data.py

Writes results/data/verification.json and results/data/verification.md.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, LABELS, RAW, RESULTS, md_table, normalize_text, read_3i4k_txt, write_json  # noqa: E402

# Published counts used in the proposal (Cho et al. 2018, Table 2) and the
# per-class test counts reported on the public fine-tuned model card.
EXPECTED_TOTAL = {0: 6009, 1: 18300, 2: 17869, 3: 12968, 4: 1745, 5: 1087, 6: 3277}
EXPECTED_TEST = {0: 600, 1: 1830, 2: 1786, 3: 1296, 4: 174, 5: 108, 6: 327}
EXPECTED_SPLIT = {"train": 55134, "test": 6121}

PUNCT = re.compile(r"[.?!,~…·;:\"'()\[\]]")


def main() -> None:
    gh = {s: read_3i4k_txt(RAW / "github" / f) for s, f in (("train", "fci_train_val.txt"), ("test", "fci_test.txt"))}
    hf = {s: pd.read_parquet(RAW / "hf" / f"{s}.parquet") for s in ("train", "test")}

    report: dict = {"hf_columns": list(hf["train"].columns)}
    text_col = "text" if "text" in hf["train"].columns else hf["train"].columns[-1]
    label_col = "label" if "label" in hf["train"].columns else hf["train"].columns[0]

    rows_md = []
    for split in ("train", "test"):
        g = gh[split]
        h = list(zip(hf[split][label_col].astype(int), hf[split][text_col].astype(str)))
        same_order = sum(1 for a, b in zip(g, h) if a[0] == b[0] and normalize_text(a[1]) == normalize_text(b[1]))
        multiset_equal = Counter((l, normalize_text(t)) for l, t in g) == Counter((l, normalize_text(t)) for l, t in h)
        report[split] = {
            "github_rows": len(g),
            "hf_rows": len(h),
            "rows_identical_in_order": same_order,
            "multiset_equal": multiset_equal,
            "expected_rows": EXPECTED_SPLIT[split],
            "label_counts": {LABEL_KO[k]: v for k, v in sorted(Counter(l for l, _ in g).items())},
            "rows_with_punctuation": sum(1 for _, t in g if PUNCT.search(t)),
            "rows_changed_by_normalization": sum(1 for _, t in g if normalize_text(t) != t),
            "empty_rows": sum(1 for _, t in g if not normalize_text(t)),
        }

    tr = Counter(l for l, _ in gh["train"])
    te = Counter(l for l, _ in gh["test"])
    all_ok = True
    for k in LABELS:
        tot = tr[k] + te[k]
        ok = tot == EXPECTED_TOTAL[k] and te[k] == EXPECTED_TEST[k]
        all_ok &= ok
        rows_md.append([LABEL_KO[k], f"{tr[k]:,}", f"{te[k]:,}", f"{tot:,}", f"{EXPECTED_TOTAL[k]:,}",
                        f"{EXPECTED_TEST[k]:,}", "일치" if ok else "불일치"])
    n_tr, n_te = sum(tr.values()), sum(te.values())
    rows_md.append(["합계", f"{n_tr:,}", f"{n_te:,}", f"{n_tr + n_te:,}", f"{sum(EXPECTED_TOTAL.values()):,}",
                    f"{sum(EXPECTED_TEST.values()):,}", ""])
    report["all_counts_match_published"] = all_ok
    write_json(RESULTS / "data" / "verification.json", report)

    md = ["# 3i4K 내려받기 검증", "",
          "원저자 저장소 파일과 Hugging Face 사본을 대조하고, 논문·공개 모델 카드의 문장 수와 비교했다.", "",
          md_table(["의도", "공식 Train", "공식 Test", "합계", "논문 합계", "카드 Test", "판정"], rows_md), ""]
    for split in ("train", "test"):
        r = report[split]
        md.append(f"- {split}: 원본 {r['github_rows']:,}행, HF {r['hf_rows']:,}행, 같은 순서로 일치 {r['rows_identical_in_order']:,}행, "
                  f"(라벨, 문장) 묶음 동일 {r['multiset_equal']}, 구두점 포함 {r['rows_with_punctuation']:,}행, "
                  f"정규화로 바뀌는 행 {r['rows_changed_by_normalization']:,}, 빈 문장 {r['empty_rows']:,}")
    (RESULTS / "data" / "verification.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
