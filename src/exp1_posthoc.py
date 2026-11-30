"""Experiment 1, post-hoc comparisons (added after experiment 1; Validation only, never used for selection).

Usage:  python -I src/exp1_posthoc.py

1. 'Endings/particles removed': all Kiwi morphemes minus tags starting with E or J.
   Research question 1 is answered by this condition against 'all morphemes'. The
   pre-registered 'content words' condition also drops auxiliaries (VX), affixes (XS*),
   copulas (VC*), determiners (MM) and others, so its gap mixes two factors; the
   remaining part of that gap is reported as well.
2. Multinomial naive Bayes with alpha chosen on Validation (alpha = 1.0 never predicts
   fragment or rhetorical command). Chosen and scored on the same Validation, so optimistic.
Same Pipeline (TF-IDF over token 1-2-grams) as experiment 1; paired bootstrap 1,000 (seed 42).
Outputs: results/exp1/posthoc.json, results/exp1/posthoc.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, RESULTS, SEED, md_table, write_json  # noqa: E402
from exp1_preprocessing import kiwi_tokens, load_splits, macro_f1_from_counts, make_doc  # noqa: E402

OUT = RESULTS / "exp1"
N_BOOT = 1000
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def vec() -> TfidfVectorizer:
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2))


def main() -> None:
    tr, va, _ = load_splits()
    toks = kiwi_tokens(tr["id"].tolist() + va["id"].tolist(), tr["text"].tolist() + va["text"].tolist())
    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()

    def docs(cond: str, frame) -> list[str]:
        if cond == "no_endings_particles":
            return [" ".join(f"{f}/{t}" for f, t in toks[i] if t[:1] not in ("E", "J")) for i in frame["id"]]
        return [make_doc(t, toks[i], cond) for i, t in zip(frame["id"], frame["text"])]

    preds = {}
    for cond in ("morph_all", "no_endings_particles", "content"):
        pipe = Pipeline([("tfidf", vec()), ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))])
        pipe.fit(docs(cond, tr), y_tr)
        preds[cond] = pipe.predict(docs(cond, va))
    f1 = {k: macro_f1_from_counts(y_va, p) for k, p in preds.items()}

    rng = np.random.default_rng(SEED)
    d_ej, d_rest = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y_va), len(y_va))
        m = {k: macro_f1_from_counts(y_va[idx], p[idx]) for k, p in preds.items()}
        d_ej[b] = m["no_endings_particles"] - m["morph_all"]
        d_rest[b] = m["content"] - m["no_endings_particles"]
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731

    d_all, d_tr = docs("morph_all", va), docs("morph_all", tr)
    nb = []
    for a in ALPHAS:
        pipe = Pipeline([("tfidf", vec()), ("clf", MultinomialNB(alpha=a))])
        pipe.fit(d_tr, y_tr)
        p = pipe.predict(d_all)
        nb.append({"alpha": a, "macro_f1": macro_f1_from_counts(y_va, p), "predicted_per_class": np.bincount(p, minlength=7).tolist()})
    best = max(nb, key=lambda r: r["macro_f1"])

    res = {"stage": "post-hoc (after experiment 1), Validation only",
           "macro_f1": f1,
           "endings_particles_removed_minus_all": {"point": f1["no_endings_particles"] - f1["morph_all"], "ci95": ci(d_ej)},
           "content_minus_endings_particles_removed": {"point": f1["content"] - f1["no_endings_particles"], "ci95": ci(d_rest)},
           "naive_bayes_alpha": nb, "naive_bayes_best_alpha": best["alpha"]}
    write_json(OUT / "posthoc.json", res)
    e, r = res["endings_particles_removed_minus_all"], res["content_minus_endings_particles_removed"]
    md = ["# 실험 1 사후 비교 (Validation, 기준선 선택에 쓰지 않음)", "",
          "실험 1을 마친 뒤 기획서 검증에서 나온 지적으로 더한 비교다. 사전 등록한 '내용어만' 조건은 어미·조사와 함께 "
          "보조용언(VX), 접사(XS), 지정사(VC), 관형사(MM) 등도 빼므로, 어미·조사(E·J 태그)만 뺀 조건을 따로 돌렸다.", "",
          md_table(["조건", "macro-F1"], [["형태소 전체(기준선)", f"{f1['morph_all']:.3f}"],
                                          ["어미·조사 제외(E·J 태그만 뺌)", f"{f1['no_endings_particles']:.3f}"],
                                          ["내용어만(사전 등록)", f"{f1['content']:.3f}"]]), "",
          f"- 어미·조사를 뺀 효과: {e['point']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] (연구 질문 1의 답)",
          f"- 그 밖의 품사(VX·XS·VC·MM 등)를 더 뺀 효과: {r['point']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]", "",
          "## 나이브 베이즈의 alpha (형태소 전체)", "",
          "Validation으로 고르고 Validation에서 잰 값이라 낙관적이다. 분류기 비교는 사전 등록한 기본 설정(alpha=1.0)끼리의 결과로 쓴다.", "",
          md_table(["alpha", "macro-F1", "클래스별 예측 수 (" + ", ".join(LABEL_KO) + ")"],
                   [[r_["alpha"], f"{r_['macro_f1']:.3f}", ", ".join(map(str, r_["predicted_per_class"]))] for r_ in nb]), ""]
    (OUT / "posthoc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
