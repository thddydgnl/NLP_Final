"""Validate the hand-written transfer set and render a review document.

Usage:  python -I src/check_transfer_set.py [data/transfer/transfer_set_draft.csv]

Checks the design rules in docs/preregistration.md (section 7) and the
proposal: 60 direct/indirect pairs (hope, ability, hint x 20), 40 controls,
politeness balanced 10/10 inside every group, same politeness inside a pair,
eojeol-count difference <= 2 inside a pair, no punctuation, no duplicate
sentences, no exact overlap with 3i4K, and consistent gold labels.
Writes docs/transfer_set_review.md and exits with status 1 if a rule fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, ROOT, TRANSFER, md_table, normalize_text, read_3i4k_txt  # noqa: E402

TYPE_KO = {"hope": "희망·선호 평서문", "ability": "가능·의향 의문문", "hint": "암시",
           "control_statement": "통제: 진술", "control_question": "통제: 정보 질문"}
EXPECTED_GOLD = {("hope", "direct"): "명령", ("hope", "indirect"): "명령",
                 ("ability", "direct"): "명령", ("ability", "indirect"): "명령",
                 ("hint", "direct"): "명령", ("hint", "indirect"): "문맥 의존",
                 ("control_statement", "control"): "진술", ("control_question", "control"): "질문"}
PUNCT = re.compile(r"[.?!,~…;:\"'()]")


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else TRANSFER / "transfer_set_draft.csv"
    df = pd.read_csv(path, dtype=str).fillna("")
    df["text"] = df["text"].map(normalize_text)
    df["eojeol"] = df["text"].str.split().map(len)
    problems: list[str] = []

    if len(df) != 160:
        problems.append(f"문장 수가 160이 아니라 {len(df)}")
    for t in ("hope", "ability", "hint"):
        sub = df[df["type"] == t]
        pairs = sub.groupby("pair_id")
        if pairs.ngroups != 20:
            problems.append(f"{TYPE_KO[t]} 쌍 수 {pairs.ngroups} (20이어야 함)")
        for pid, g in pairs:
            if sorted(g["form"]) != ["direct", "indirect"]:
                problems.append(f"{pid}: 직접·간접 한 문장씩이 아님")
            if g["politeness"].nunique() != 1:
                problems.append(f"{pid}: 쌍 안에서 높임이 다름")
            diff = abs(int(g["eojeol"].max()) - int(g["eojeol"].min()))
            if diff > 2:
                problems.append(f"{pid}: 어절 수 차이 {diff} (2 이하여야 함)")
        pol = sub[sub["form"] == "direct"]["politeness"].value_counts().to_dict()
        if pol.get("해요체", 0) != 10 or pol.get("반말", 0) != 10:
            problems.append(f"{TYPE_KO[t]} 높임 균형 {pol} (10/10이어야 함)")
    for t in ("control_statement", "control_question"):
        sub = df[df["type"] == t]
        pol = sub["politeness"].value_counts().to_dict()
        if len(sub) != 20 or pol.get("해요체", 0) != 10 or pol.get("반말", 0) != 10:
            problems.append(f"{TYPE_KO[t]}: {len(sub)}문장, 높임 {pol} (20문장, 10/10이어야 함)")
    for _, r in df.iterrows():
        if EXPECTED_GOLD.get((r["type"], r["form"])) != r["gold_intent"]:
            problems.append(f"{r['item_id']}: 정답 라벨 '{r['gold_intent']}'이 설계와 다름")
        if PUNCT.search(r["text"]):
            problems.append(f"{r['item_id']}: 구두점 포함")
    dups = df[df["text"].duplicated(keep=False)]
    if len(dups):
        problems.append("중복 문장: " + ", ".join(dups["item_id"]))

    corpus = {normalize_text(t) for f in ("fci_train_val.txt", "fci_test.txt") for _, t in read_3i4k_txt(RAW / "github" / f)}
    overlap = df[df["text"].isin(corpus)]["item_id"].tolist()
    if overlap:
        problems.append("3i4K에 똑같은 문장이 있음: " + ", ".join(overlap))

    lines = [
        "# 전이 평가 세트 검토용 문서", "",
        f"원본: `{path.relative_to(ROOT)}`. 초안은 Claude가 작성했고, 최종 문장과 라벨은 작성자가 확정한다.", "",
        "## 자동 점검 결과", "",
        ("모든 규칙을 통과했다." if not problems else "\n".join(f"- {p}" for p in problems)), "",
        "점검한 규칙: 직접·간접 60쌍(희망·가능·암시 각 20쌍)과 통제 40문장, 유형마다 해요체 10·반말 10, "
        "쌍 안의 높임 일치, 쌍 안의 어절 수 차이 2 이하, 구두점 없음, 중복 없음, 3i4K와 똑같은 문장 없음, 설계와 맞는 정답 라벨.", "",
        "## 라벨 기준", "",
        "- 직접 표현과 희망·가능 간접 표현은 '명령'(요청)이다. 3i4K 주석 지침도 '~해 줄 수 있니' 같은 의문형 부탁과 "
        "청자의 행동을 일으키는 소망 표현을 요구로 분류한다.",
        "- 암시는 문맥 없이 요청인지 정할 수 없어 '문맥 의존'으로 두고 주 분석에서 뺀다. 3i4K 지침은 요구를 짐작할 수 있는 "
        "감정·상황 서술을 일단 '서술'로 분류하도록 권하므로, 지침 기준 라벨(guideline_intent)은 '진술'이다.",
        "- 통제 문장은 요청이 아닌 진술과 의문사가 있는 정보 질문이다. 같은 생활 기기 어휘를 써서 내용어만으로는 요청과 구분되지 않게 했다.", "",
    ]
    for t in ("hope", "ability", "hint"):
        sub = df[df["type"] == t]
        rows = []
        for pid, g in sub.groupby("pair_id"):
            d = g[g["form"] == "direct"].iloc[0]
            i = g[g["form"] == "indirect"].iloc[0]
            rows.append([pid, d["politeness"], d["text"], i["text"], f"{d['eojeol']} / {i['eojeol']}"])
        lines += [f"## {TYPE_KO[t]} (20쌍)", "", md_table(["쌍", "높임", "직접 표현", "간접 표현", "어절 수"], rows), ""]
    for t in ("control_statement", "control_question"):
        sub = df[df["type"] == t]
        rows = [[r["item_id"], r["politeness"], r["text"], r["gold_intent"]] for _, r in sub.iterrows()]
        lines += [f"## {TYPE_KO[t]} (20문장)", "", md_table(["번호", "높임", "문장", "정답"], rows), ""]
    lines += [
        "## 확인해 주실 것", "",
        "1. 문장이 실제로 할 법한 말인지. 어색한 문장은 번호와 고칠 문장을 알려 주세요.",
        "2. 정답 라벨이 맞는지. 특히 희망 표현(A)과 암시(C)가 의도대로 읽히는지.",
        "3. 바꾸면 쌍의 높임과 어절 수 규칙을 지켜야 합니다. 고친 뒤 이 스크립트를 다시 돌리면 자동 점검됩니다.",
    ]
    out = ROOT / "docs" / "transfer_set_review.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(df)}문장, 문제 {len(problems)}건 -> {out.relative_to(ROOT)}")
    for p in problems:
        print(" -", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
