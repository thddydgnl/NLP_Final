"""Error analysis (Validation, preregistered): which baseline errors does BERT fix?

Usage:  python -I src/error_compare.py

The baseline's Validation errors are split into those BERT seed 42 gets right ('fixed') and those both
models get wrong ('both wrong'); the sentences BERT breaks are reported for reference. For each group:
  - the rule-based type of the baseline's error (src/error_sample.py rules: intonation, rhetorical,
    fragment, same ending, other; '① label suspect' needs the author's call and is only known for samples);
  - the author's label-suspect calls inside the baseline's 200-sentence sample (results/error_analysis/
    label_suspect.csv), split the same way;
  - unknown morphemes for the baseline (share of unigram tokens outside the TF-IDF vocabulary) and length;
  - the training stability check that decides the conditional warm-up comparison (history.json).
Test is not used. Outputs: results/error_analysis/compare.{json,md}
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import BERT_RAW, load_baseline, load_bert  # noqa: E402
from common import LABEL_KO, RAW, RESULTS, ROOT, SPLITS, md_table, normalize_text, read_3i4k_txt, write_json  # noqa: E402
from error_sample import TYPES, last_endings  # noqa: E402
from final_eval import kiwi_morph_docs  # noqa: E402

OUT = RESULTS / "error_analysis"
GROUPS = {"fixed": "BERT가 고친 기준선 오류", "both_wrong": "둘 다 틀린 문장", "broken": "BERT가 새로 틀린 문장"}


def main() -> None:
    official = [(l, normalize_text(t)) for l, t in read_3i4k_txt(RAW / "github" / "fci_train_val.txt")]
    texts_by_id = {f"tr{i:05d}": t for i, (_, t) in enumerate(official)}
    split = pd.read_csv(SPLITS / "split_ids.csv")
    train = split[split["split"] == "train"]
    share: dict[str, Counter] = defaultdict(Counter)
    for l, e in zip(train["label"], last_endings([texts_by_id[i] for i in train["id"]])):
        share[e][int(l)] += 1

    base, bert = load_baseline("full"), load_bert("full_s42")
    assert (base["ids"] == bert["ids"]).all()
    ids, y = base["ids"], base["y"]
    pb, pt = base["logits"].argmax(1), bert["logits"].argmax(1)
    val_text = [texts_by_id[i] for i in ids]
    val_end = last_endings(val_text)
    eojeol = np.array([len(t.split()) for t in val_text])

    def auto_type(i: int, g: int, p: int) -> str:  # same rules as src/error_sample.py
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

    vocab = joblib.load(ROOT / "models" / "baseline_full.joblib").named_steps["tfidf"].vocabulary_
    docs = kiwi_morph_docs(val_text)
    oov = np.array([np.mean([t not in vocab for t in d.split()]) if d else 1.0 for d in docs])

    groups = {"fixed": (pb != y) & (pt == y), "both_wrong": (pb != y) & (pt != y), "broken": (pb == y) & (pt != y)}
    res = {"n_val": int(len(y)), "baseline_errors": int((pb != y).sum()), "bert_errors": int((pt != y).sum()), "groups": {}}
    for g, m in groups.items():
        idx = np.where(m)[0]
        # the baseline's error type for fixed / both wrong; BERT's for the sentences it breaks
        pred = pt if g == "broken" else pb
        types = Counter(auto_type(i, int(y[i]), int(pred[i])) for i in idx)
        res["groups"][g] = {"n": int(len(idx)),
                            "by_gold": {LABEL_KO[k]: int((y[idx] == k).sum()) for k in range(7)},
                            "types": {t: int(types.get(t, 0)) for t in TYPES[1:]},
                            "oov_mean": float(oov[idx].mean()), "has_oov": float((oov[idx] > 0).mean()),
                            "eojeol_mean": float(eojeol[idx].mean()), "short_share": float((eojeol[idx] <= 2).mean())}
    right = pb == y
    res["baseline_right"] = {"n": int(right.sum()), "oov_mean": float(oov[right].mean()), "has_oov": float((oov[right] > 0).mean())}
    res["baseline_wrong"] = {"n": int((~right).sum()), "oov_mean": float(oov[~right].mean()), "has_oov": float((oov[~right] > 0).mean())}
    fixed_rate = {LABEL_KO[k]: [int(groups["fixed"][y == k].sum()), int((pb != y)[y == k].sum())] for k in range(7)}
    res["fixed_share_by_gold"] = fixed_rate

    # label-suspect calls inside the baseline's sample, split by whether BERT is right
    calls = pd.read_csv(OUT / "label_suspect.csv", keep_default_na=False)
    calls = calls[calls["model"] == "baseline"].set_index("id")
    pos = {i: k for k, i in enumerate(ids)}
    ls = {}
    for g in ("fixed", "both_wrong"):
        sel = [i for i in calls.index if groups[g][pos[i]]]
        ls[g] = {"n": len(sel), "suspect": int(calls.loc[sel, "label_suspect"].astype(int).sum())}
    res["label_suspect_in_baseline_sample"] = ls

    hist = {r: json.loads((BERT_RAW / "runs" / r / "history.json").read_text(encoding="utf-8")) for r in ("full_s42", "full_s43", "full_s44")}
    res["training_stability"] = {r: [{"epoch": e["epoch"], "train_loss": e["train_loss"], "val_macro_f1": e["val_macro_f1"]} for e in h]
                                 for r, h in hist.items()}
    monotone = all(all(b["val_macro_f1"] > a["val_macro_f1"] and b["train_loss"] < a["train_loss"] for a, b in zip(h, h[1:])) for h in hist.values())
    res["warmup_comparison_needed"] = not monotone
    write_json(OUT / "compare.json", res)

    G = res["groups"]
    rows = [[t] + [f"{G[g]['types'][t]} ({G[g]['types'][t] / G[g]['n']:.0%})" for g in GROUPS] for t in TYPES[1:]]
    rows.append(["합계"] + [f"{G[g]['n']:,}" for g in GROUPS])
    gold_rows = [[k, f"{v[0]} / {v[1]}", f"{v[0] / v[1]:.0%}" if v[1] else ""] for k, v in fixed_rate.items()]
    o = [["기준선이 맞힌 문장", f"{res['baseline_right']['n']:,}", f"{res['baseline_right']['oov_mean']:.2%}", f"{res['baseline_right']['has_oov']:.1%}", ""]]
    o += [[GROUPS[g], f"{G[g]['n']:,}", f"{G[g]['oov_mean']:.2%}", f"{G[g]['has_oov']:.1%}", f"{G[g]['eojeol_mean']:.1f}"] for g in GROUPS]
    st = [[r, *[f"{e['train_loss']:.3f} / {e['val_macro_f1']:.3f}" for e in h]] for r, h in res["training_stability"].items()]
    md = ["# 오류 분석: BERT가 고친 기준선 오류와 둘 다 틀린 문장 (Validation)", "",
          f"Validation {res['n_val']:,}문장에서 기준선은 {res['baseline_errors']:,}문장, BERT(시드 42)는 {res['bert_errors']:,}문장을 틀렸다. "
          "기준선 오류를 BERT가 맞힌 것(고침)과 둘 다 틀린 것으로 나누고, BERT가 새로 틀린 문장도 함께 적었다. 유형은 `src/error_sample.py`의 규칙(① 라벨 의심 제외)으로 붙였고, "
          "고침·둘 다 틀림은 기준선의 예측, 새로 틀림은 BERT의 예측으로 판정했다.", "",
          "## 유형 분포", "", md_table(["유형"] + list(GROUPS.values()), rows), "",
          "## 정답 클래스별로 BERT가 고친 비율 (고친 문장 / 기준선 오류)", "", md_table(["정답 클래스", "고침 / 기준선 오류", "비율"], gold_rows), "",
          "## 라벨 의심 (기준선 오류 표본 200문장 안에서)", "",
          f"- BERT가 고친 문장: {ls['fixed']['suspect']} / {ls['fixed']['n']}",
          f"- 둘 다 틀린 문장: {ls['both_wrong']['suspect']} / {ls['both_wrong']['n']}", "",
          "## 기준선의 미등록 형태소", "", "형태소 1-gram 가운데 기준선 TF-IDF 어휘에 없는 비율이다.", "",
          md_table(["문장 묶음", "문장 수", "미등록 형태소 비율(평균)", "미등록 형태소가 하나라도 있는 문장", "어절 수 평균"], o), "",
          "## 학습 안정성 (warm-up 비교 여부)", "", "에포크별 '학습 손실 / Validation macro-F1'이다.", "",
          md_table(["실행", "1 에포크", "2 에포크", "3 에포크"], st), "",
          ("세 시드 모두 손실이 줄고 Validation 점수가 에포크마다 올라 불안정하지 않으므로, 기획서에서 조건부로 둔 warm-up 10% 사후 비교는 하지 않았다. "
           "세 시드 모두 마지막 에포크가 가장 높아, 에포크를 늘리면 더 오를 여지가 있다." if not res["warmup_comparison_needed"]
           else "에포크별 점수가 단조롭지 않아 warm-up 10% 사후 비교가 필요하다."), ""]
    (OUT / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
