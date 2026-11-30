"""Error analysis: import the author's label-suspect calls and finalize the error types (Validation).

Usage:
  python -I src/error_review.py --import <completed sheet>   # once: copies the calls, no sentence text
  python -I src/error_review.py                              # recompute from results/error_analysis/label_suspect.csv

The completed sheet (기말/검수/, it holds 3i4K sentences) stays outside the repository. For each sampled
error (src/error_sample.py) the author marked '라벨 의심' (예/아니오) against the 3i4K annotation guideline.
A '예' row names the guideline clause and starts its memo with '→ <label>[ 또는 <label>] [확신 상|중|하]'.
Only these structured fields are copied, because the memos quote 3i4K sentences. A '아니오' memo that
starts with '경계' (borderline) is kept as a flag.

Final type = '① 라벨 의심' if the call is '예', otherwise the rule-based type.
The sample was allocated to gold classes in proportion to the error counts, so the label-suspect share is
also given with weights N_class / n_class and a stratified bootstrap 95% interval (1,000, seed 42).
Sentences sampled for both models are used to check that the calls are consistent.
Outputs: results/error_analysis/label_suspect.csv, results/error_analysis/final.{json,md}
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import load_baseline, load_bert  # noqa: E402
from common import LABEL_KO, RESULTS, SEED, fingerprint, md_table, write_json  # noqa: E402

OUT = RESULTS / "error_analysis"
CALLS = OUT / "label_suspect.csv"
SHEETS = {"기준선": "baseline", "BERT 시드42": "bert_s42"}
MODEL_KO = {"baseline": "기준선", "bert_s42": "BERT(시드 42)"}
TYPES = ["① 라벨 의심", "② 억양 의존", "③ 수사 표현", "④ 조각", "⑤ 어미가 같은데 의도가 다름", "기타"]
SUGGEST = re.compile(r"^\s*→\s*(?P<labels>[^\[]+?)\s*\[확신\s*(?P<conf>[상중하])\]")
SECTION = re.compile(r"^(?:절차 \d+·)?(?P<sec>[A-Z]+) 절")
SECTION_KO = {"C": "요구(C)", "IU": "억양 의존(IU)", "FR": "조각(FR)", "Q": "질문(Q)", "S": "서술(S)",
              "RQ": "수사의문(RQ)", "RC": "수사명령(RC)"}
N_BOOT = 1000


def import_sheet(path: Path) -> pd.DataFrame:
    from openpyxl import load_workbook

    wb = load_workbook(path)
    rows = []
    for sheet, model in SHEETS.items():
        ws = wb[sheet]
        assert [ws.cell(1, c).value for c in (1, 3, 4, 6, 7, 8, 9, 10)] == \
            ["번호", "정답", "예측", "자동 유형", "라벨 의심", "근거 지침 조항", "메모", "id"], sheet
        sample = pd.read_csv(OUT / f"{model}_sample.csv")
        assert ws.max_row == len(sample) + 1, (sheet, ws.max_row)
        for k, s in enumerate(sample.itertuples(), start=2):
            v = {c: ws.cell(k, c).value for c in (3, 4, 6, 7, 8, 9, 10)}
            assert (v[10], v[3], v[4], v[6]) == (s.id, s.gold, s.pred, s.auto_type), (sheet, k)
            call, clause, memo = v[7], (v[8] or "").strip(), (v[9] or "").strip()
            assert call in ("예", "아니오"), (sheet, k, call)
            rec = {"model": model, "id": s.id, "label_suspect": int(call == "예"), "guideline_clause": "",
                   "clause_section": "", "suggested_label": "", "confidence": "",
                   "borderline": int(call == "아니오" and memo.startswith("경계")),
                   "meaning_unclear": int(memo.startswith("의미가 불분명"))}
            if call == "예":
                m, sec = SUGGEST.match(memo), SECTION.match(clause)
                assert clause and m and sec, (sheet, k)
                labels = [x.strip() for x in m.group("labels").split("또는")]
                assert all(x in LABEL_KO for x in labels), (sheet, k, labels)
                rec.update(guideline_clause=clause, clause_section=sec.group("sec"),
                           suggested_label="|".join(labels), confidence=m.group("conf"))
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(CALLS, index=False)
    print(f"{len(out)} calls -> {CALLS.relative_to(RESULTS.parent)}")
    return out


def error_counts() -> dict[str, np.ndarray]:
    base, bert = load_baseline("full"), load_bert("full_s42")
    assert (base["ids"] == bert["ids"]).all() and (base["y"] == bert["y"]).all()
    y = base["y"]
    out = {}
    for model, logits in (("baseline", base["logits"]), ("bert_s42", bert["logits"])):
        pred = logits.argmax(1)
        out[model] = np.bincount(y[pred != y], minlength=7)
    return out


def weighted_share(df: pd.DataFrame, n_err: np.ndarray) -> float:
    rate = df.groupby("gold_k")["label_suspect"].mean()
    return float(sum(n_err[k] * rate[k] for k in rate.index) / n_err[rate.index].sum())


def strat_boot(df: pd.DataFrame, n_err: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    groups = [g["label_suspect"].to_numpy() for _, g in df.groupby("gold_k")]
    ks = [k for k, _ in df.groupby("gold_k")]
    w = n_err[ks] / n_err[ks].sum()
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        out[b] = sum(wk * g[rng.integers(0, len(g), len(g))].mean() for wk, g in zip(w, groups))
    return out


def top_pairs(by_first: dict, k: int = 5) -> str:
    flat = sorted(((g, s, c) for s, col in by_first.items() for g, c in col.items()), key=lambda x: (-x[2], x[0], x[1]))
    return ", ".join(f"{g} → {s} {c}" for g, s, c in flat[:k])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="sheet", type=Path, help="completed review sheet (outside the repo)")
    args = ap.parse_args()
    calls = import_sheet(args.sheet) if args.sheet else pd.read_csv(CALLS, keep_default_na=False)

    n_err = error_counts()
    rng = np.random.default_rng(SEED)
    res, frames, boots = {"models": {}}, {}, {}
    for model in SHEETS.values():
        s = pd.read_csv(OUT / f"{model}_sample.csv").drop(columns=["label_suspect", "guideline_clause"])
        d = s.merge(calls[calls["model"] == model], on="id", how="left", validate="one_to_one")
        assert d["label_suspect"].notna().all()
        d["gold_k"] = d["gold"].map(LABEL_KO.index)
        d["final_type"] = np.where(d["label_suspect"] == 1, TYPES[0], d["auto_type"])
        frames[model] = d
        sus = d[d["label_suspect"] == 1]
        boots[model] = strat_boot(d, n_err[model], rng)
        pred_in = [p in str(sl).split("|") for p, sl in zip(sus["pred"], sus["suggested_label"])]
        first = sus["suggested_label"].astype(str).str.split("|").str[0]
        res["models"][model] = {
            "n_errors": int(n_err[model].sum()), "n_sample": len(d),
            "final_types": {t: int((d["final_type"] == t).sum()) for t in TYPES},
            "short_share_by_type": {t: float((d.loc[d["final_type"] == t, "eojeol"] <= 2).mean()) if (d["final_type"] == t).any() else None for t in TYPES},
            "label_suspect": {"count": int(len(sus)), "share_sample": float(len(sus) / len(d)),
                              "share_weighted": weighted_share(d, n_err[model]),
                              "ci95_weighted": [float(np.percentile(boots[model], 2.5)), float(np.percentile(boots[model], 97.5))]},
            "label_suspect_by_gold": {LABEL_KO[k]: [int(g["label_suspect"].sum()), len(g)] for k, g in d.groupby("gold_k")},
            "auto_type_of_suspects": {t: int((sus["auto_type"] == t).sum()) for t in TYPES[1:]},
            "suggestion_includes_prediction": int(sum(pred_in)),
            "suggestion_first_by_gold": {c: {g: int(v) for g, v in col.items() if v}
                                         for c, col in pd.crosstab(sus["gold"], first).to_dict().items()},
            "confidence": {k: int(v) for k, v in sus["confidence"].value_counts().items()},
            "clause_section": {k: int(v) for k, v in sus["clause_section"].value_counts().items()},
            "borderline_no": int(d["borderline"].sum()), "meaning_unclear": int(d["meaning_unclear"].sum()),
        }
    a, b = frames["baseline"], frames["bert_s42"]
    both = a.merge(b, on="id", suffixes=("_b", "_t"))
    res["overlap"] = {"n": len(both), "same_call": int((both["label_suspect_b"] == both["label_suspect_t"]).sum()),
                      "both_suspect": int(((both["label_suspect_b"] == 1) & (both["label_suspect_t"] == 1)).sum())}
    diff = boots["bert_s42"] - boots["baseline"]
    mb, mt = res["models"]["baseline"]["label_suspect"], res["models"]["bert_s42"]["label_suspect"]
    res["bert_minus_baseline_weighted"] = {"point": mt["share_weighted"] - mb["share_weighted"],
                                           "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    res["calls_fingerprint"] = fingerprint(calls[["model", "id", "label_suspect", "suggested_label"]].values.tolist())
    write_json(OUT / "final.json", res)

    M = res["models"]
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    rows = []
    for t in TYPES:
        row = [t]
        for m in SHEETS.values():
            c, sh = M[m]["final_types"][t], M[m]["short_share_by_type"][t]
            row.append(f"{c} ({sh:.0%})" if sh is not None else "0")
        rows.append(row)
    sus_rows = [[MODEL_KO[m], f"{M[m]['n_errors']:,}", M[m]["label_suspect"]["count"], pct(M[m]["label_suspect"]["share_sample"]),
                 f"{pct(M[m]['label_suspect']['share_weighted'])} [{pct(M[m]['label_suspect']['ci95_weighted'][0])}, {pct(M[m]['label_suspect']['ci95_weighted'][1])}]",
                 f"{M[m]['suggestion_includes_prediction']} / {M[m]['label_suspect']['count']}"] for m in SHEETS.values()]
    gold_rows = [[k] + [f"{M[m]['label_suspect_by_gold'].get(k, [0, 0])[0]} / {M[m]['label_suspect_by_gold'].get(k, [0, 0])[1]}" for m in SHEETS.values()]
                 for k in LABEL_KO]
    secs = sorted({s for m in SHEETS.values() for s in M[m]["clause_section"]}, key=lambda s: -sum(M[m]["clause_section"].get(s, 0) for m in SHEETS.values()))
    sec_rows = [[SECTION_KO.get(s, s)] + [M[m]["clause_section"].get(s, 0) for m in SHEETS.values()] for s in secs]
    d_ = res["bert_minus_baseline_weighted"]
    ov = res["overlap"]
    md = [
        "# 오류 분석 결과 (Validation)", "",
        "오류 표본(`summary.md`, 모델마다 200문장)에 작성자가 3i4K 주석 지침과 대조해 '라벨 의심'을 판단했다. '예'이면 근거 조항과 "
        "지침상 맞다고 보는 라벨(확신 상·중·하)을 적었다. 판단은 `label_suspect.csv`로 옮겼고, 3i4K 문장을 인용한 메모 원문은 저장소에 올리지 않았다. "
        "최종 유형은 라벨 의심이 '예'이면 ①, 아니면 규칙으로 붙인 자동 유형이다.", "",
        "## 최종 유형", "",
        "괄호는 그 유형 안에서 어절 2개 이하 문장의 비율이다.", "",
        md_table(["유형"] + [MODEL_KO[m] for m in SHEETS.values()], rows), "",
        "## 라벨 의심의 비율", "",
        md_table(["모델", "Validation 오분류", "라벨 의심(표본 200)", "표본 비율", "오분류 전체 추정 [95% 구간]", "지침상 라벨에 모델 예측이 포함"], sus_rows), "",
        f"- 추정은 정답 클래스별 오분류 수로 가중하고, 클래스 안에서 복원 추출한 부트스트랩({N_BOOT:,}회, seed {SEED})으로 구간을 냈다.",
        f"- BERT − 기준선: {d_['point'] * 100:+.1f}%p [{d_['ci95'][0] * 100:+.1f}, {d_['ci95'][1] * 100:+.1f}]. BERT가 남긴 오류일수록 라벨 의심의 비율이 높다.",
        f"- 두 모델의 표본에 함께 뽑힌 문장 {ov['n']}개 가운데 {ov['same_call']}개에서 작성자의 판단이 같았다(둘 다 라벨 의심 {ov['both_suspect']}개).",
        "- 라벨 의심은 작성자 1명의 판단이고, 3i4K 라벨을 고친 것이 아니다. 점수 계산은 원래 라벨로 한다.", "",
        "## 정답 클래스별 라벨 의심 (라벨 의심 / 표본)", "",
        md_table(["정답 클래스"] + [MODEL_KO[m] for m in SHEETS.values()], gold_rows), "",
        "## 3i4K 라벨과 지침상 라벨 (라벨 의심 문장, 많은 순 5개)", "",
        "지침상 라벨이 둘이면 앞의 것으로 셌다.", "",
        md_table(["모델", "3i4K 라벨 → 지침상 라벨 (문장 수)"],
                 [[MODEL_KO[m], top_pairs(M[m]["suggestion_first_by_gold"])] for m in SHEETS.values()]), "",
        "## 근거 조항", "",
        md_table(["지침 절"] + [MODEL_KO[m] for m in SHEETS.values()], sec_rows), "",
        "라벨 의심이 아닌 문장 가운데 작성자가 '경계' 사례로 메모한 문장은 "
        + ", ".join(f"{MODEL_KO[m]} {M[m]['borderline_no']}개" for m in SHEETS.values()) + "다.", "",
    ]
    (OUT / "final.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
