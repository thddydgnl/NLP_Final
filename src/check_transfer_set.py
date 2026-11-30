"""Validate the hand-written transfer set and render its documentation page.

Usage:  python -I src/check_transfer_set.py [data/transfer/transfer_set.csv]

Checks the design rules in docs/preregistration.md (section 7 and the change log):
- 60 direct/indirect pairs (hope, ability, hint x 20) and 40 controls;
- politeness balanced 10/10 inside every group, same politeness inside a pair;
- eojeol-count difference <= 2 inside a pair;
- hope/ability pairs differ only in the request frame: the indirect sentence
  starts with the direct sentence minus its final '주세요'/'줘';
- auxiliary 주- written attached to the verb (the 3i4K convention: 91% of Kiwi 주/VX
  tokens in official Train, see src/eda_request_forms.py);
- no punctuation, no duplicates, gold labels consistent with the design;
- no exact overlap with 3i4K and no near-duplicate of an official-Train
  sentence (character 3-gram Jaccard >= 0.8, the project's near-dup rule).
Writes docs/transfer_set.md and data/transfer/transfer_nearest.csv, and exits
with status 1 if a rule fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, RAW, ROOT, TRANSFER, md_table, normalize_text, read_3i4k_txt  # noqa: E402
from prepare_splits import NEAR_DUP, max_jaccard  # noqa: E402

TYPE_KO = {"hope": "희망 평서문", "ability": "가능·의향 의문문", "hint": "암시",
           "control_statement": "통제: 진술", "control_question": "통제: 정보 질문"}
EXPECTED_GOLD = {("hope", "direct"): "명령", ("hope", "indirect"): "명령",
                 ("ability", "direct"): "명령", ("ability", "indirect"): "명령",
                 ("hint", "direct"): "명령", ("hint", "indirect"): "문맥 의존",
                 ("control_statement", "control"): "진술", ("control_question", "control"): "질문"}
PUNCT = re.compile(r"[.?!,~…;:\"'()]")
SPACED_AUX = re.compile(r" (주세요|줘|줄래|줄 수|주시|주면|주실|주겠)")
DIRECT_END = re.compile(r"(주세요|줘)$")


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else TRANSFER / "transfer_set.csv"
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
                continue
            if g["politeness"].nunique() != 1:
                problems.append(f"{pid}: 쌍 안에서 높임이 다름")
            diff = abs(int(g["eojeol"].max()) - int(g["eojeol"].min()))
            if diff > 2:
                problems.append(f"{pid}: 어절 수 차이 {diff} (2 이하여야 함)")
            d = g[g["form"] == "direct"]["text"].iloc[0]
            i = g[g["form"] == "indirect"]["text"].iloc[0]
            if not DIRECT_END.search(d):
                problems.append(f"{pid}: 직접 문장이 '주세요/줘'로 끝나지 않음")
            elif t in ("hope", "ability"):
                stem = DIRECT_END.sub("", d)
                frame = i[len(stem):]
                # '주-' may fuse with the next ending: 주면, 줄래, 줄 수 (주+ㄹ), 주실 (주+시+ㄹ).
                if not (i.startswith(stem) and frame[:1] in ("주", "줄")):
                    problems.append(f"{pid}: 간접 문장이 직접 문장과 요청 틀 말고도 다름")
                if t == "hope" and not re.search(r"주(시)?면 좋겠어(요)?$", i):
                    problems.append(f"{pid}: 희망 문장이 '-어 주(시)면 좋겠어(요)' 틀이 아님")
                # Honorific -시- shows up as 시 or fused 실 (주실 수, 주실래).
                if g["politeness"].iloc[0] == "해요체" and not re.match(r"주(시|실)", frame):
                    problems.append(f"{pid}: 해요체 간접 문장에 주체높임 '-시-'가 없음")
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
        if SPACED_AUX.search(r["text"]):
            problems.append(f"{r['item_id']}: 보조용언 '주-'를 띄어 씀 (3i4K 관례는 붙여 씀)")
    dups = df[df["text"].duplicated(keep=False)]
    if len(dups):
        problems.append("중복 문장: " + ", ".join(dups["item_id"]))

    train = read_3i4k_txt(RAW / "github" / "fci_train_val.txt")
    test = read_3i4k_txt(RAW / "github" / "fci_test.txt")
    corpus = {normalize_text(t) for _, t in train + test}
    overlap = df[df["text"].isin(corpus)]["item_id"].tolist()
    if overlap:
        problems.append("3i4K에 똑같은 문장이 있음: " + ", ".join(overlap))

    # Distance to the training data: highest char-3-gram Jaccard to any official-Train sentence.
    tr_text = [normalize_text(t) for _, t in train]
    tr_ids = [f"tr{i:05d}" for i in range(len(train))]
    tr_lab = {f"tr{i:05d}": l for i, (l, _) in enumerate(train)}
    best, nearest = max_jaccard(df["text"].tolist(), tr_text, tr_ids)
    df["max_jaccard"] = best.round(3)
    df["nearest_id"] = nearest
    df["nearest_label"] = [LABEL_KO[tr_lab[n]] if n else "" for n in nearest]
    near = df[df["max_jaccard"] >= NEAR_DUP]
    if len(near):
        problems.append("공식 Train과 근접 중복(자카드 0.8 이상): "
                        + ", ".join(f"{r.item_id}({r.max_jaccard})" for r in near.itertuples()))
    df[["item_id", "max_jaccard", "nearest_id", "nearest_label"]].to_csv(TRANSFER / "transfer_nearest.csv", index=False)

    dist_rows = []
    for (t, f), g in df.groupby(["type", "form"], sort=False):
        dist_rows.append([TYPE_KO[t], {"direct": "직접", "indirect": "간접", "control": "통제"}[f], len(g),
                          f"{g['max_jaccard'].mean():.3f}", f"{g['max_jaccard'].max():.3f}"])

    lines = [
        "# 전이 평가 세트", "",
        f"원본: `{path.relative_to(ROOT)}`. 초안은 생성형 AI(Claude)가 작성했고, 작성자가 문장과 라벨을 검토해 확정한다. "
        "검수자 1명이 라벨 정의 안내문만 읽고 순서를 섞은 문장에 독립적으로 라벨을 붙인다(`src/make_reviewer_sheet.py`). "
        "검수자에게는 정답이 없는 시트만 주고 저장소 권한은 주지 않는다. "
        "개정 내역은 [transfer_set_changes.md](transfer_set_changes.md)에, 검수 결과(일치도와 불일치 문장)는 "
        "[review_agreement.md](../results/transfer/review_agreement.md)에 있다.", "",
        "## 자동 점검 결과", "",
        ("모든 규칙을 통과했다." if not problems else "\n".join(f"- {p}" for p in problems)), "",
        "점검한 규칙: 직접·간접 60쌍(희망·가능·암시 각 20쌍)과 통제 40문장, 유형마다 해요체 10·반말 10, "
        "쌍 안의 높임 일치, 쌍 안의 어절 수 차이 2 이하, 희망·가능 쌍은 요청 틀(주세요/줘 ↔ 주시면 좋겠어요/주면 좋겠어, 주실 수 있어요/줄래 등)만 다름, "
        "해요체 간접 문장의 주체높임 '-시-', 보조용언 '주-' 붙여 쓰기(3i4K 관례), 구두점 없음, 중복 없음, "
        "3i4K와 똑같은 문장 없음, 공식 Train과 근접 중복(문자 3-gram 자카드 0.8 이상) 없음, 설계와 맞는 정답 라벨.", "",
        "## 학습 문장과의 거리", "",
        "문장마다 공식 Train에서 가장 가까운 문장과의 문자 3-gram 자카드 유사도다(`data/transfer/transfer_nearest.csv`).", "",
        md_table(["유형", "형태", "문장 수", "평균", "최댓값"], dist_rows), "",
        "## 라벨 기준", "",
        "- 정답은 4분류(요청, 질문, 진술, 문맥 의존)로 매기고, 요청 여부는 '요청' 대 나머지로 계산한다. 요청은 3i4K의 명령에 해당한다. "
        "직접 표현과 희망·가능 간접 표현은 요청이다. 3i4K 주석 지침은 '~해줄 수 있겠니' 같은 의문형 부탁을 "
        "요구에 포함하되 질문과의 경계는 주석자 재량에 맡기고, 청자의 행동을 일으키는 소망 표현은 요구에 넣을 수 있다고 본다.",
        "- 3i4K 공식 Train에서 '면 좋겠'이 든 58문장은 진술 44, 수사명령 5, 명령 4, 억양 의존 3, 질문 2이고, 그중 보조용언 '주다'가 든 문장은 6개다. "
        "'줄 수 있'이 든 1,038문장은 명령 812, 질문 220, 진술 4, 억양 의존 2다(집계와 정의: `results/eda/request_forms.md`). "
        "희망 유형은 학습 데이터에 드문 표현이다.",
        "- 암시는 문맥 없이 요청인지 정할 수 없어 '문맥 의존'으로 두고 주 분석에서 뺀다. 3i4K 지침은 요구를 짐작할 수 있는 "
        "감정 표현 서술도 일단 '서술'로 분류하도록 권하므로, 지침 기준 라벨(guideline_intent)은 '진술'이다. "
        "암시 간접 문장 20개 가운데 12개는 '-네(요)'로 끝나며, 공식 Train에서 마지막 어미가 '-네'인 문장의 90%, '-네요'인 문장의 98%가 진술이다.",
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
    out = ROOT / "docs" / "transfer_set.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(df)}문장, 문제 {len(problems)}건 -> {out.relative_to(ROOT)}")
    for p in problems:
        print(" -", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
