"""Post-hoc experiment 1 (exploratory; after the one-time evaluation, Test is not read): variants of the
transfer set's hope/ability sentences without the cues the pairs kept constant.

Usage:  python -I src/posthoc_cue_variants.py

From the 80 hope/ability sentences (40 pairs) it removes the adverb '좀' (a separate eojeol) and/or the
benefactive auxiliary '주-' (Kiwi VX '주' with the linking ending '-어/-아/-여' before it), re-forming
the verb with Kiwi.join so that the rest of the sentence is unchanged:
  orig     the sentence as evaluated
  no_jom   '좀' removed (the 40 sentences that have it)
  no_ju    '주-' removed (all 80)
  no_both  both removed (40)
Kiwi reads '돌려줘' in one sentence as the main verb '돌려주다'; that variant is written by hand (JU_OVERRIDES).
The intended reading of a variant follows its pair's design (request); variants are not reviewed by a
second annotator. Removing '주-' also turns some endings into the casual '-ㄹ래' or '-ㄹ 수 있어(요)',
whose reading depends on intonation; such variants are flagged (ending_flag) and reported separately.
Checks: no punctuation, no duplicate sentences, sentences identical to an official-Train sentence, and
the nearest official-Train char-3-gram Jaccard per variant. Near-duplicates (>= 0.8) are kept in the file
and flagged; the analysis (src/posthoc_cue_eval.py) leaves out their pairs in that condition.
Outputs: data/transfer/posthoc_cue_variants.csv, results/posthoc/cue_variants.md (all sentences, for review)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_transfer_set import max_jaccard  # noqa: E402
from common import LABEL_KO, RAW, RESULTS, TRANSFER, md_table, normalize_text, read_3i4k_txt  # noqa: E402

OUT = RESULTS / "posthoc"
NEAR_DUP = 0.8
JU_OVERRIDES = {"로봇청소기 좀 돌려줘": "로봇청소기 좀 돌려"}
CONDITIONS = ["orig", "no_jom", "no_ju", "no_both"]
TYPE_KO = {"hope": "희망", "ability": "가능"}
FORM_KO = {"direct": "직접", "indirect": "간접"}


def remove_jom(s: str) -> str:
    words = s.split(" ")
    assert words.count("좀") == 1, s
    return " ".join(w for w in words if w != "좀")


def drop_ju(s: str, kiwi) -> str:
    if s in JU_OVERRIDES:
        return JU_OVERRIDES[s]
    toks = kiwi.tokenize(s)
    vx = [k for k, tk in enumerate(toks) if tk.form == "주" and tk.tag == "VX"]
    assert len(vx) == 1, (s, [(tk.form, tk.tag) for tk in toks])
    i = vx[0]
    drop = {i} | ({i - 1} if i > 0 and toks[i - 1].tag == "EC" and toks[i - 1].form in ("어", "아", "여") else set())
    ws = s.rfind(" ", 0, toks[i].start) + 1
    we = s.find(" ", toks[i].start)
    we = len(s) if we < 0 else we
    morphs = [(tk.form, tk.tag) for k, tk in enumerate(toks) if ws <= tk.start < we and k not in drop]
    return s[:ws] + kiwi.join(morphs) + s[we:]


def ending_flag(s: str) -> str:
    """Endings whose reading (request, question, statement) depends on intonation once '주-' is gone:
    the casual '-ㄹ래' (I will / will you) and '-ㄹ 수 있어(요)' (I can / can you). Interrogative endings
    such as '-나요', '-을까요' and '-시겠어요' are not flagged."""
    if s.endswith("래"):
        return "-ㄹ래"
    if re.search(r"수 있어(요)?$", s):
        return "-ㄹ 수 있어(요)"
    return ""


def main() -> None:
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    items = pd.read_csv(TRANSFER / "transfer_set.csv")
    items = items[items["type"].isin(TYPE_KO)].reset_index(drop=True)
    rows = []
    for r in items.itertuples():
        has_jom = "좀" in r.text.split(" ")
        texts = {"orig": r.text, "no_ju": drop_ju(r.text, kiwi)}
        if has_jom:
            texts["no_jom"] = remove_jom(r.text)
            texts["no_both"] = remove_jom(texts["no_ju"])
        for c in CONDITIONS:
            if c in texts:
                rows.append({"variant_id": f"{r.item_id}:{c}", "item_id": r.item_id, "pair_id": r.pair_id, "type": r.type,
                             "form": r.form, "politeness": r.politeness, "condition": c, "has_jom": has_jom,
                             "text": texts[c]})
    df = pd.DataFrame(rows)
    df["ending_flag"] = [ending_flag(t) if c in ("no_ju", "no_both") else "" for t, c in zip(df["text"], df["condition"])]

    problems = []
    if df["text"].str.contains(r"[.,!?~…]").any():
        problems.append("구두점이 든 문장")
    dup = df[df["text"].duplicated(keep=False)]
    if len(dup):
        problems.append("중복 문장: " + ", ".join(dup["variant_id"]))
    train = read_3i4k_txt(RAW / "github" / "fci_train_val.txt")
    tr_text = [normalize_text(t) for _, t in train]
    same = df[df["text"].isin(set(tr_text))]
    if len(same):
        problems.append("공식 Train과 똑같은 문장: " + ", ".join(same["variant_id"]))
    best, nearest = max_jaccard(df["text"].tolist(), tr_text, [f"tr{i:05d}" for i in range(len(train))])
    lab = {f"tr{i:05d}": LABEL_KO[l] for i, (l, _) in enumerate(train)}
    df["max_jaccard"] = best.round(3)
    df["nearest_label"] = [lab[n] if n else "" for n in nearest]
    df["near_dup"] = df["max_jaccard"] >= NEAR_DUP

    TRANSFER.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRANSFER / "posthoc_cue_variants.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    counts = df.groupby(["type", "form", "condition"]).size().unstack("condition").reindex(columns=CONDITIONS).fillna(0).astype(int)
    md = ["# 사후 실험 1: 단서를 뺀 변형 문장 (검토용)", "",
          "전이 세트 희망·가능 80문장에서 '좀'과 보조용언 '주-'를 뺀 변형이다(`src/posthoc_cue_variants.py`). Test 결과를 본 뒤 만든 탐색용 문장이며, "
          "의도는 원래 쌍의 설계(요청)를 따르고 따로 검수하지 않았다. '주-'를 빼서 끝이 '-ㄹ래', '-ㄹ 수 있-'이 된 문장은 억양에 따라 읽기가 갈릴 수 있어 표시했다.", "",
          "## 점검", "", ("모든 점검을 통과했다." if not problems else "\n".join(f"- {p}" for p in problems)), "",
          f"공식 Train과의 최근접 문자 3-gram 자카드가 {NEAR_DUP} 이상인 변형: {int(df['near_dup'].sum())}개"
          + (" (" + ", ".join(f"{v} {j}" for v, j in df.loc[df['near_dup'], ['variant_id', 'max_jaccard']].values) + ")" if df["near_dup"].any() else "") + ".", "",
          md_table(["유형", "형태"] + CONDITIONS, [[TYPE_KO[t], FORM_KO[f]] + list(v) for (t, f), v in counts.iterrows()]), "",
          "## 전체 문장", "",
          md_table(["문장 ID", "원래 문장", "좀 없음", "주- 없음", "둘 다 없음", "표시"],
                   [[i, g.set_index("condition")["text"].get("orig", ""), g.set_index("condition")["text"].get("no_jom", ""),
                     g.set_index("condition")["text"].get("no_ju", ""), g.set_index("condition")["text"].get("no_both", ""),
                     " ".join(sorted(set(g["ending_flag"]) - {""}))] for i, g in df.groupby("item_id", sort=False)]), ""]
    (OUT / "cue_variants.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(df)} rows ({(df['condition'] != 'orig').sum()} variants), problems {len(problems)}")
    for p in problems:
        print(" -", p)


if __name__ == "__main__":
    main()
