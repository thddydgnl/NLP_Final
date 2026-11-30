"""Exploratory analysis of 3i4K.

Usage:  python -I src/eda.py

Content analyses (lengths, final endings) use the official Train file only,
so nothing about the Test sentences informs later choices. Test is touched
only for data-quality audits (exact overlap with Train, PII patterns).
Writes results/eda/eda.json and results/eda/eda.md.
"""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LABEL_KO, LABELS, RAW, RESULTS, display_form, md_table, normalize_text,  # noqa: E402
                    read_3i4k_txt, write_json)

PII = {
    "phone": re.compile(r"\b0\d{1,2}[- ]?\d{3,4}[- ]?\d{4}\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"https?://\S+|www\.\S+"),
}


def norm_entropy(counts: Counter) -> float:
    n = sum(counts.values())
    if n == 0 or len(counts) < 2:
        return 0.0
    h = -sum((c / n) * math.log(c / n) for c in counts.values() if c)
    return h / math.log(len(LABELS))


def main() -> None:
    from kiwipiepy import Kiwi

    train = read_3i4k_txt(RAW / "github" / "fci_train_val.txt")
    test = read_3i4k_txt(RAW / "github" / "fci_test.txt")
    out: dict = {}

    # 1) What normalization changes (official Train).
    kinds = Counter()
    for _, t in train:
        n = normalize_text(t)
        if n == t:
            continue
        if unicodedata.normalize("NFC", t) != t:
            kinds["NFC 변환"] += 1
        if t != t.strip():
            kinds["앞뒤 공백"] += 1
        if re.search(r"\s{2,}", t.strip()) or re.search(r"[^\S ]", t.strip()):
            kinds["문장 안 연속 공백·특수 공백"] += 1
    out["normalization_changes"] = dict(kinds)

    tr = [(l, normalize_text(t)) for l, t in train]
    te = [(l, normalize_text(t)) for l, t in test]

    # 2) Lengths per class (official Train).
    length_rows = []
    out["length"] = {}
    for k in LABELS:
        chars = np.array([len(t) for l, t in tr if l == k])
        words = np.array([len(t.split()) for l, t in tr if l == k])
        out["length"][LABEL_KO[k]] = {
            "n": int(len(chars)), "chars_mean": round(float(chars.mean()), 1), "chars_median": float(np.median(chars)),
            "eojeol_mean": round(float(words.mean()), 2), "eojeol_median": float(np.median(words)),
            "eojeol_p95": float(np.percentile(words, 95)),
        }
        s = out["length"][LABEL_KO[k]]
        length_rows.append([LABEL_KO[k], f"{s['n']:,}", s["chars_mean"], s["chars_median"], s["eojeol_mean"], s["eojeol_median"], s["eojeol_p95"]])
    all_words = np.array([len(t.split()) for _, t in tr])
    out["eojeol_overall"] = {"mean": round(float(all_words.mean()), 2), "p50": float(np.percentile(all_words, 50)),
                             "p95": float(np.percentile(all_words, 95)), "p99": float(np.percentile(all_words, 99)),
                             "max": int(all_words.max())}

    # 3) Duplicates and label conflicts inside the official Train; overlap with Test.
    by_text = defaultdict(list)
    for l, t in tr:
        by_text[t].append(l)
    dup_rows = sum(len(v) - 1 for v in by_text.values() if len(v) > 1 and len(set(v)) == 1)
    conflict_texts = {t: v for t, v in by_text.items() if len(set(v)) > 1}
    test_texts = Counter(t for _, t in te)
    overlap = [t for t in test_texts if t in by_text]
    overlap_rows = sum(test_texts[t] for t in overlap)
    overlap_label_agree = sum(1 for l, t in te if t in by_text and l in by_text[t])
    out["duplicates"] = {
        "train_exact_duplicate_rows_same_label": dup_rows,
        "train_conflicting_texts": len(conflict_texts),
        "train_conflicting_rows": sum(len(v) for v in conflict_texts.values()),
        "test_rows_with_exact_train_match": overlap_rows,
        "test_rows_with_exact_train_match_same_label": overlap_label_agree,
    }
    out["conflict_examples"] = [{"text": t, "labels": [LABEL_KO[x] for x in v]} for t, v in list(conflict_texts.items())[:8]]

    # 4) PII patterns (Train and Test).
    out["pii_matches"] = {name: sum(1 for _, t in tr + te if p.search(t)) for name, p in PII.items()}

    # 5) Sentence-final endings vs intent (official Train only).
    # Without punctuation Kiwi often tags the sentence-final ending as a connective ending (EC),
    # e.g. '몇 도니' -> 니/EC, so the last ending is taken whatever its tag (EF or EC).
    kiwi = Kiwi()
    ending_by_label: dict[str, Counter] = defaultdict(Counter)
    no_end = Counter()
    final_ec = Counter()
    n_by_label = Counter(l for l, _ in tr)
    texts = [t for _, t in tr]
    for (l, _), toks in zip(tr, kiwi.tokenize(texts)):
        ends = [tk for tk in toks if tk.tag in ("EF", "EC")]
        if ends:
            ending_by_label[ends[-1].form][l] += 1
            final_ec[l] += ends[-1].tag == "EC"
        else:
            no_end[l] += 1
    out["no_ending_share"] = {LABEL_KO[k]: round(no_end[k] / max(1, n_by_label[k]), 3) for k in LABELS}
    out["final_ending_tagged_ec_share"] = {LABEL_KO[k]: round(final_ec[k] / max(1, n_by_label[k]), 3) for k in LABELS}
    out["final_ending_tagged_ec_share_overall"] = round(sum(final_ec.values()) / len(tr), 3)
    top = sorted(ending_by_label.items(), key=lambda kv: -sum(kv[1].values()))[:15]
    ending_rows, out["top_endings"] = [], []
    for form, cnt in top:
        n = sum(cnt.values())
        major, mc = cnt.most_common(1)[0]
        dist = ", ".join(f"{LABEL_KO[k]} {cnt[k] / n:.0%}" for k, _ in cnt.most_common(3))
        h = norm_entropy(cnt)
        out["top_endings"].append({"ending": form, "n": n, "majority": LABEL_KO[major], "majority_share": round(mc / n, 3),
                                   "norm_entropy": round(h, 3), "top3": dist})
        ending_rows.append([f"-{display_form(form)}", f"{n:,}", f"{mc / n:.0%} ({LABEL_KO[major]})", f"{h:.2f}", dist])
    covered = sum(sum(c.values()) for _, c in top)
    out["top15_endings_cover_share"] = round(covered / len(tr), 3)

    write_json(RESULTS / "eda" / "eda.json", out)

    d = out["duplicates"]
    md = [
        "# 탐색적 분석 (3i4K)", "",
        "길이와 어미 분석은 공식 Train(55,134문장)만 사용했다. Test는 문장 텍스트를 중복·개인정보 점검에만 썼다.", "",
        "## 정규화로 바뀌는 문장", "",
        "공식 Train에서 정규화로 바뀐 문장: " + ", ".join(f"{k} {v:,}" for k, v in kinds.items()) + ".", "",
        "## 의도별 길이 (공식 Train)", "",
        md_table(["의도", "문장 수", "글자 평균", "글자 중앙값", "어절 평균", "어절 중앙값", "어절 95백분위"], length_rows), "",
        f"전체 어절 수: 평균 {out['eojeol_overall']['mean']}, 중앙값 {out['eojeol_overall']['p50']:.0f}, "
        f"95백분위 {out['eojeol_overall']['p95']:.0f}, 99백분위 {out['eojeol_overall']['p99']:.0f}, 최대 {out['eojeol_overall']['max']}.", "",
        "## 중복과 라벨 충돌", "",
        f"- 공식 Train 안의 완전 중복(같은 문장, 같은 라벨): {d['train_exact_duplicate_rows_same_label']:,}행",
        f"- 같은 문장에 다른 라벨: {d['train_conflicting_texts']:,}개 문장, {d['train_conflicting_rows']:,}행",
        f"- 공식 Test 가운데 공식 Train과 똑같은 문장: {d['test_rows_with_exact_train_match']:,}행 "
        f"(그중 라벨도 같은 행 {d['test_rows_with_exact_train_match_same_label']:,})", "",
        "## 개인정보 패턴", "",
        "전체 61,255문장에서 정규식에 걸린 문장: " + ", ".join(f"{k} {v}" for k, v in out["pii_matches"].items()) + ".", "",
        "## 문장 끝 어미와 의도 (공식 Train, 상위 15개)", "",
        "문장의 마지막 어미별 의도 분포다. 구두점이 없는 문장에서는 Kiwi가 문장 끝 어미를 연결어미(EC)로 분석하는 경우가 많아"
        f"(공식 Train의 {out['final_ending_tagged_ec_share_overall']:.0%}), 태그와 관계없이 마지막 어미(EF·EC)를 썼다. "
        "정규화 엔트로피는 0이면 한 의도에만, 1이면 일곱 의도에 고르게 나타난다는 뜻이다.", "",
        md_table(["문장 끝 어미", "문장 수", "최다 의도 비율", "정규화 엔트로피", "상위 3개 의도"], ending_rows), "",
        f"상위 15개 어미가 공식 Train의 {out['top15_endings_cover_share']:.0%}를 덮는다. "
        "마지막 어미가 EC로 분석된 비율: " + ", ".join(f"{k} {v:.0%}" for k, v in out["final_ending_tagged_ec_share"].items()) + ". "
        "어미가 하나도 없는 문장의 비율: " + ", ".join(f"{k} {v:.0%}" for k, v in out["no_ending_share"].items()) + ".",
    ]
    (RESULTS / "eda" / "eda.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
