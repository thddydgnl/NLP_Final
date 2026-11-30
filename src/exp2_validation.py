"""Experiment 2, Validation stage: baseline vs klue/bert-base before the one-time Test evaluation.

Usage:  python -I src/exp2_validation.py

Reports Validation macro-F1, accuracy and per-class F1 (BERT: mean and SD over seeds
42/43/44), the paired bootstrap interval of the seed-42 difference, the per-class
gains used by hypothesis 2 (judged later on Test), which sentences BERT fixes or
breaks, and the same scores without the 253 Validation near-duplicates.
The whitespace-token baseline is listed as the raw-input reference.
Outputs: results/exp2/validation.json, results/exp2/validation_summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import TARGET, bert_runs, confusion, load_baseline, load_bert, macro_f1, per_class_f1, val_near_dup_mask  # noqa: E402
from common import LABEL_KO, RESULTS, SEED, fingerprint, md_table, write_json  # noqa: E402

OUT = RESULTS / "exp2"
N_BOOT = 1000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_baseline("full")
    ids, y = base["ids"], base["y"]
    p_base = base["logits"].argmax(1)
    exp1 = pd.read_csv(RESULTS / "exp1" / "val_predictions.csv").set_index("id").loc[ids]
    p_ws = exp1["pred_LR:whitespace"].to_numpy()
    runs = bert_runs("full")
    p_bert = {}
    for r in runs:
        b = load_bert(r)
        assert (b["ids"] == ids).all()
        p_bert[r] = b["logits"].argmax(1)
    nd = val_near_dup_mask(ids)

    def scores(p: np.ndarray, mask=None) -> dict:
        m = np.ones(len(y), bool) if mask is None else mask
        return {"macro_f1": macro_f1(y[m], p[m]), "accuracy": float((p[m] == y[m]).mean()),
                "per_class_f1": per_class_f1(y[m], p[m]).tolist()}

    res = {"baseline": scores(p_base), "whitespace_reference": scores(p_ws),
           "bert": {r: scores(p) for r, p in p_bert.items()},
           "without_near_dup": {"n": int((~nd).sum()), "baseline": scores(p_base, ~nd),
                                "bert": {r: scores(p, ~nd) for r, p in p_bert.items()}}}
    def err_reduction(fb: np.ndarray, fl: np.ndarray) -> np.ndarray:
        """Share of the baseline's F1 shortfall that BERT removes, per class (hypothesis 2)."""
        return np.divide(fb - fl, 1 - fl, out=np.zeros_like(fb), where=(1 - fl) > 0)

    if "full_s42" in p_bert:
        pb = p_bert["full_s42"]
        rng = np.random.default_rng(SEED)
        diff, h2 = np.empty(N_BOOT), np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            fb, fl = np.array(per_class_f1(y[idx], pb[idx])), np.array(per_class_f1(y[idx], p_base[idx]))
            diff[b] = (fb - fl).mean()
            er = err_reduction(fb, fl)
            h2[b] = er[TARGET].mean() - np.delete(er, TARGET).mean()
        fb, fl = np.array(res["bert"]["full_s42"]["per_class_f1"]), np.array(res["baseline"]["per_class_f1"])
        gain, er = fb - fl, err_reduction(fb, fl)
        fixed = (p_base != y) & (pb == y)
        broke = (p_base == y) & (pb != y)
        res["seed42_vs_baseline"] = {
            "macro_f1_diff": {"point": float(gain.mean()), "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]},
            "per_class_gain": dict(zip(LABEL_KO, gain.tolist())),
            "per_class_error_reduction": dict(zip(LABEL_KO, er.tolist())),
            "h2_statistic_validation": {"definition": "mean error reduction (3 target classes) - mean (other 4)",
                                        "point": float(er[TARGET].mean() - np.delete(er, TARGET).mean()),
                                        "ci95": [float(np.percentile(h2, 2.5)), float(np.percentile(h2, 97.5))]},
            "fixed_by_bert": {LABEL_KO[k]: int(fixed[y == k].sum()) for k in range(7)},
            "broken_by_bert": {LABEL_KO[k]: int(broke[y == k].sum()) for k in range(7)},
            "both_wrong": int(((p_base != y) & (pb != y)).sum()),
            "confusion_bert": confusion(y, pb).tolist(), "confusion_baseline": confusion(y, p_base).tolist(),
        }
    res["fingerprint"] = fingerprint({"baseline": round(res["baseline"]["macro_f1"], 6),
                                      "bert": {r: round(v["macro_f1"], 6) for r, v in res["bert"].items()}})
    write_json(OUT / "validation.json", res)

    bert_f = np.array([v["macro_f1"] for v in res["bert"].values()]) if runs else np.array([])
    rows = [["공백 토큰 LR (원문 입력 참고)", f"{res['whitespace_reference']['macro_f1']:.3f}", f"{res['whitespace_reference']['accuracy']:.3f}"],
            ["기준선: 형태소 전체 LR", f"{res['baseline']['macro_f1']:.3f}", f"{res['baseline']['accuracy']:.3f}"]]
    if runs:
        acc = np.array([v["accuracy"] for v in res["bert"].values()])
        rows.append([f"klue/bert-base (시드 {len(runs)}개)", f"{bert_f.mean():.3f} ± {bert_f.std(ddof=1):.3f}",
                     f"{acc.mean():.3f} ± {acc.std(ddof=1):.3f}"])
    pc = [["기준선"] + [f"{v:.2f}" for v in res["baseline"]["per_class_f1"]]]
    pc += [[f"BERT {r[-3:]}"] + [f"{v:.2f}" for v in s["per_class_f1"]] for r, s in res["bert"].items()]
    md = ["# 실험 2 (Validation 단계): 기준선과 klue/bert-base", "",
          "Test를 쓰기 전의 Validation 비교다. 주 비교(Test macro-F1과 짝 부트스트랩)와 가설 2 판정은 모든 선택을 동결한 뒤 Test에서 한다. "
          "두 모델은 토큰화·표현·사전학습이 함께 다른 묶음 요인이다.", "",
          md_table(["모델", "macro-F1", "accuracy"], rows), "",
          "## 클래스별 F1", "", md_table(["모델"] + LABEL_KO, pc), ""]
    if "seed42_vs_baseline" in res:
        s = res["seed42_vs_baseline"]
        md += [f"시드 42 BERT − 기준선: macro-F1 {s['macro_f1_diff']['point']:+.3f} "
               f"[{s['macro_f1_diff']['ci95'][0]:+.3f}, {s['macro_f1_diff']['ci95'][1]:+.3f}] (Validation 문장 부트스트랩 1,000회). "
               f"가설 2의 통계량(수사의문·수사명령·억양 의존의 오류 감소율 평균 − 나머지 네 클래스 평균, 오류 감소율 = (F1_BERT − F1_기준선) / (1 − F1_기준선))은 Validation에서 "
               f"{s['h2_statistic_validation']['point']:+.3f} [{s['h2_statistic_validation']['ci95'][0]:+.3f}, {s['h2_statistic_validation']['ci95'][1]:+.3f}]이다(판정은 Test).", "",
               md_table(["", *LABEL_KO], [["F1 개선 폭", *[f"{v:+.3f}" for v in s["per_class_gain"].values()]],
                                          ["오류 감소율", *[f"{v:+.2f}" for v in s["per_class_error_reduction"].values()]]]), "",
               md_table(["", *LABEL_KO], [["BERT가 고친 문장", *s["fixed_by_bert"].values()], ["BERT가 틀리게 바꾼 문장", *s["broken_by_bert"].values()]]), "",
               f"둘 다 틀린 문장: {s['both_wrong']:,}.", ""]
    w = res["without_near_dup"]
    md += [f"근접 중복 253문장을 뺀 Validation {w['n']:,}문장: 기준선 {w['baseline']['macro_f1']:.3f}"
           + (", BERT " + ", ".join(f"{r[-3:]} {v['macro_f1']:.3f}" for r, v in w["bert"].items()) if runs else "") + "."]
    (OUT / "validation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
