"""Error analysis sample (Validation): 200 misclassified sentences per model, typed by rule.

Usage:  python -I src/error_sample.py

Models: the baseline (morph_all LR) and BERT seed 42. For each model the misclassified
Validation sentences are allocated to gold classes in proportion to their error counts
(largest remainder; a class with fewer errors than its share gives all of them), then
sampled with seed 42. Types, one per sentence, by priority (docs/preregistration.md change log):
  1 label suspect  - the author's call against the annotation guideline (left blank here)
  2 intonation     - gold or prediction is intonation-dependent
  3 rhetorical     - gold or prediction is rhetorical question / command
  4 fragment       - gold or prediction is fragment
  5 same ending    - among Train sentences (the 43,867 the models learned from) with the same
                     last ending (Kiwi EF or EC), both the gold and the predicted intent hold >= 10%
  otherwise 'other'. The share of sentences with at most two eojeol is reported per type.
Outputs: results/error_analysis/<model>_sample.csv (ids, labels, types; no sentence text),
results/error_analysis/summary.md, and outside the repository the author's sheet
기말/검수/오류분석_검토시트.xlsx (with sentences) for the label-suspect call.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import bert_runs, load_baseline, load_bert, softmax  # noqa: E402
from common import LABEL_KO, RAW, RESULTS, ROOT, SEED, SPLITS, display_form, md_table, normalize_text, read_3i4k_txt  # noqa: E402

OUT = RESULTS / "error_analysis"
SHEET = ROOT.parent / "검수" / "오류분석_검토시트.xlsx"
N_SAMPLE = 200
TYPES = ["① 라벨 의심", "② 억양 의존", "③ 수사 표현", "④ 조각", "⑤ 어미가 같은데 의도가 다름", "기타"]


def last_endings(texts: list[str]) -> list[str | None]:
    from kiwipiepy import Kiwi

    out = []
    for toks in Kiwi().tokenize(texts):
        ends = [tk for tk in toks if tk.tag in ("EF", "EC")]
        out.append(ends[-1].form if ends else None)
    return out


def allocate(counts: dict[int, int], total: int) -> dict[int, int]:
    """Largest-remainder allocation capped by each class's error count."""
    alloc = {k: 0 for k in counts}
    remaining, pool = total, dict(counts)
    while remaining > 0 and any(pool.values()):
        s = sum(pool.values())
        quota = {k: remaining * v / s for k, v in pool.items() if v > 0}
        base = {k: min(int(q), pool[k]) for k, q in quota.items()}
        left = remaining - sum(base.values())
        for k in sorted(quota, key=lambda k: -(quota[k] - int(quota[k])))[:max(0, left)]:
            if base[k] < pool[k]:
                base[k] += 1
        for k, v in base.items():
            alloc[k] += v
            pool[k] -= v
        remaining = total - sum(alloc.values())
        if sum(base.values()) == 0:
            break
    return alloc


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    official = [(l, normalize_text(t)) for l, t in read_3i4k_txt(RAW / "github" / "fci_train_val.txt")]
    texts_by_id = {f"tr{i:05d}": t for i, (_, t) in enumerate(official)}
    split = pd.read_csv(SPLITS / "split_ids.csv")
    train = split[split["split"] == "train"]
    end_train = last_endings([texts_by_id[i] for i in train["id"]])
    share: dict[str, Counter] = defaultdict(Counter)
    for l, e in zip(train["label"], end_train):
        share[e][int(l)] += 1

    base = load_baseline("full")
    ids, y = base["ids"], base["y"]
    models = {"baseline": softmax(base["logits"])}
    if "full_s42" in bert_runs("full"):
        models["bert_s42"] = softmax(load_bert("full_s42")["logits"])
    val_text = [texts_by_id[i] for i in ids]
    val_end = last_endings(val_text)
    eojeol = np.array([len(t.split()) for t in val_text])

    def auto_type(i: int, g: int, p: int) -> str:
        if 6 in (g, p):
            return TYPES[1]
        if g in (4, 5) or p in (4, 5):
            return TYPES[2]
        if 0 in (g, p):
            return TYPES[3]
        c = share.get(val_end[i])
        if c and sum(c.values()) and c[g] / sum(c.values()) >= 0.10 and c[p] / sum(c.values()) >= 0.10:
            return TYPES[4]
        return TYPES[5]

    rng = np.random.default_rng(SEED)
    sheets, summary_rows = [], []
    for name, prob in models.items():
        pred = prob.argmax(1)
        wrong = np.where(pred != y)[0]
        counts = {k: int((y[wrong] == k).sum()) for k in range(7)}
        alloc = allocate(counts, N_SAMPLE)
        picked = []
        for k in range(7):
            pool = wrong[y[wrong] == k]
            if alloc[k]:
                picked += sorted(rng.choice(pool, size=alloc[k], replace=False).tolist())
        df = pd.DataFrame({
            "id": ids[picked], "gold": [LABEL_KO[y[i]] for i in picked], "pred": [LABEL_KO[pred[i]] for i in picked],
            "prob_pred": [round(float(prob[i].max()), 3) for i in picked], "prob_gold": [round(float(prob[i][y[i]]), 3) for i in picked],
            "eojeol": eojeol[picked], "last_ending": [display_form(val_end[i]) if val_end[i] else "" for i in picked],
            "auto_type": [auto_type(i, y[i], pred[i]) for i in picked], "label_suspect": "", "guideline_clause": "",
        })
        df.to_csv(OUT / f"{name}_sample.csv", index=False)
        tc = df["auto_type"].value_counts()
        short = df.assign(short=df["eojeol"] <= 2).groupby("auto_type")["short"].mean()
        summary_rows.append([name, f"{len(wrong):,}", ", ".join(f"{LABEL_KO[k]} {alloc[k]}" for k in range(7))]
                            + [f"{int(tc.get(t, 0))} ({short.get(t, 0):.0%})" for t in TYPES[1:]])
        sheets.append((name, df.assign(text=[val_text[i] for i in picked])))

    md = ["# 오류 분석 표본 (Validation)", "",
          f"모델마다 오분류를 정답 클래스별 건수에 비례해 {N_SAMPLE}문장으로 나눠 뽑았다(seed {SEED}). 유형은 규칙으로 붙인 자동 유형이고, "
          "'① 라벨 의심'은 작성자가 주석 지침과 대조해 정한다(검토 시트는 저장소 밖에 둔다). 문장 원문은 저장소에 올리지 않는다. "
          "유형별 칸의 괄호는 어절 2개 이하 문장의 비율이다.", "",
          md_table(["모델", "오분류 수", "정답 클래스별 표본 수"] + TYPES[1:], summary_rows)]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    write_sheet(sheets)


def write_sheet(sheets: list[tuple[str, pd.DataFrame]]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    fill = PatternFill("solid", fgColor="FFF2CC")
    wb = Workbook()
    guide = wb.active
    guide.title = "안내"
    lines = ["오류 분석 검토 시트 (작성자용)", "",
             "각 행은 모델이 Validation에서 틀린 문장이다. 노란 칸만 채운다.",
             "라벨 의심: 3i4K 주석 지침으로 보면 정답 라벨이 틀렸다고 보이면 '예'. 예이면 근거가 된 지침 조항을 적는다.",
             "자동 유형은 규칙으로 붙인 값이다. 라벨 의심이 '예'이면 최종 유형은 '① 라벨 의심'이 된다.",
             "이 파일에는 3i4K 문장이 들어 있으므로 저장소에 올리지 않는다."]
    for r, t in enumerate(lines, 1):
        guide.cell(r, 1, t).font = bold if r == 1 else font
    guide.column_dimensions["A"].width = 110
    for name, df in sheets:
        ws = wb.create_sheet("기준선" if name == "baseline" else "BERT 시드42")
        head = ["번호", "문장", "정답", "예측", "예측 확률", "자동 유형", "라벨 의심", "근거 지침 조항", "메모", "id"]
        for c, h in enumerate(head, 1):
            ws.cell(1, c, h).font = bold
        for r, row in enumerate(df.itertuples(index=False), 2):
            vals = [r - 1, row.text, row.gold, row.pred, row.prob_pred, row.auto_type, "", "", "", row.id]
            for c, v in enumerate(vals, 1):
                cell = ws.cell(r, c, v)
                cell.font = font
                if c in (7, 8, 9):
                    cell.fill = fill
                cell.alignment = Alignment(vertical="top", wrap_text=c == 2)
        dv = DataValidation(type="list", formula1='"예,아니오"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"G2:G{len(df) + 1}")
        for col, w in zip("ABCDEFGHIJ", (6, 48, 9, 9, 9, 22, 10, 22, 22, 10)):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "B2"
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SHEET)
    print("sheet ->", SHEET)


if __name__ == "__main__":
    main()
