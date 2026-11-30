"""Experiment 1: which token composition works for Korean speech-intent classification?

Usage:  python -I src/exp1_preprocessing.py

Five token compositions (docs/preregistration.md, section 3) share one
scikit-learn Pipeline: TF-IDF over token 1-2-grams + logistic regression
(C=1.0), fitted on Train only and scored on Validation only. Multinomial NB on the
same inputs and a character 2-4-gram model are reported for reference and
are never used for selection. The Test split is not touched.

Outputs in results/exp1/: metrics.csv, per_class_f1.csv, confusion_matrices.json,
bootstrap.json, val_predictions.csv, top_features.md, summary.md, run.json
"""
from __future__ import annotations

import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, LABEL_KO, LABELS, RAW, RESULTS, SEED, SPLITS, display_form, fingerprint,  # noqa: E402
                    md_table, normalize_text, read_3i4k_txt, write_json)

OUT = RESULTS / "exp1"
CACHE = DATA / "cache" / "kiwi_tokens.parquet"
CONDITIONS = [("whitespace", "공백 토큰"), ("morph_all", "형태소 전체"), ("nouns", "명사만"),
              ("content", "내용어만"), ("function", "어미·조사만")]
NOUN_TAGS = {"NNG", "NNP", "NNB", "NR", "NP"}
CONTENT_TAGS = NOUN_TAGS | {"VV", "VA", "MAG", "MAJ"}
N_BOOT = 1000


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    texts = {f"tr{i:05d}": normalize_text(t) for i, (_, t) in enumerate(read_3i4k_txt(RAW / "github" / "fci_train_val.txt"))}
    ids = pd.read_csv(SPLITS / "split_ids.csv")
    tr = ids[ids["split"] == "train"].copy()
    va = ids[ids["split"] == "val"].copy()
    for df in (tr, va):
        df["text"] = df["id"].map(texts)
    split_fp = fingerprint(sorted(map(tuple, ids[["id", "split"]].values.tolist())))
    return tr.reset_index(drop=True), va.reset_index(drop=True), split_fp


def kiwi_tokens(ids: list[str], texts: list[str]) -> dict[str, list[tuple[str, str]]]:
    """(form, base tag) per sentence, cached because Kiwi output is deterministic for a pinned version."""
    import kiwipiepy
    from kiwipiepy import Kiwi

    cache = CACHE.with_name(f"kiwi_tokens_{kiwipiepy.__version__}.parquet")
    if cache.exists():
        c = pd.read_parquet(cache)
        m = dict(zip(c["id"], c["tokens"]))
        if all(i in m for i in ids):
            return {i: [tuple(x.rsplit("/", 1)) for x in m[i].split(" ") if x] for i in ids}
    kiwi = Kiwi()
    out = {}
    for i, toks in zip(ids, kiwi.tokenize(texts)):
        out[i] = [(tk.form.replace(" ", "_"), tk.tag.split("-")[0]) for tk in toks]
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": list(out), "tokens": [" ".join(f"{f}/{t}" for f, t in v) for v in out.values()]}).to_parquet(cache)
    return out


def make_doc(text: str, toks: list[tuple[str, str]], cond: str) -> str:
    if cond == "whitespace":
        return text
    if cond == "morph_all":
        keep = toks
    elif cond == "nouns":
        keep = [t for t in toks if t[1] in NOUN_TAGS]
    elif cond == "content":
        keep = [t for t in toks if t[1] in CONTENT_TAGS]
    elif cond == "function":
        keep = [t for t in toks if t[1][:1] in ("E", "J")]
    else:
        raise ValueError(cond)
    return " ".join(f"{f}/{t}" for f, t in keep)


def macro_f1_from_counts(y: np.ndarray, p: np.ndarray, k: int = 7) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def main() -> None:
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va, split_fp = load_splits()
    toks = kiwi_tokens(tr["id"].tolist() + va["id"].tolist(), tr["text"].tolist() + va["text"].tolist())

    y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
    models: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}
    lr_coef: dict[str, tuple] = {}

    def run(name: str, kind: str, cond_ko: str, vec: TfidfVectorizer, docs_tr, docs_va, empty_va=None) -> None:
        t0 = time.time()
        if kind == "LR":
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
        else:
            clf = MultinomialNB(alpha=1.0)
        # Vectorizer and classifier live in one Pipeline fitted on Train only (no leakage into Validation).
        pipe = Pipeline([("tfidf", vec), ("clf", clf)])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            pipe.fit(docs_tr, y_tr)
        p = pipe.predict(docs_va)
        preds[name] = p
        models[name] = {
            "condition": cond_ko, "model": kind, "macro_f1": f1_score(y_va, p, average="macro"),
            "accuracy": accuracy_score(y_va, p), "vocab": len(vec.vocabulary_),
            "empty_val_share": empty_va, "seconds": round(time.time() - t0, 1),
            "converged": not any(issubclass(x.category, ConvergenceWarning) for x in w),
            "n_iter": int(np.max(clf.n_iter_)) if hasattr(clf, "n_iter_") else None,
            "per_class_f1": f1_score(y_va, p, average=None, labels=LABELS).tolist(),
            "confusion": confusion_matrix(y_va, p, labels=LABELS).tolist(),
        }
        if kind == "LR":
            lr_coef[name] = (clf.coef_, vec.get_feature_names_out())
        print(f"{name:22s} macro-F1 {models[name]['macro_f1']:.4f}  acc {models[name]['accuracy']:.4f}  "
              f"vocab {models[name]['vocab']:>7,}  {models[name]['seconds']}s", flush=True)

    for cond, cond_ko in CONDITIONS:
        d_tr = [make_doc(t, toks[i], cond) for i, t in zip(tr["id"], tr["text"])]
        d_va = [make_doc(t, toks[i], cond) for i, t in zip(va["id"], va["text"])]
        empty = round(float(np.mean([d == "" for d in d_va])), 4)
        for kind in ("LR", "NB"):
            vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2))
            run(f"{kind}:{cond}", kind, cond_ko, vec, d_tr, d_va, empty)
    run("LR:char_2_4", "LR", "참고: 문자 2~4-gram",
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False), tr["text"].tolist(), va["text"].tolist(), 0.0)

    # Pre-registered selection: highest Validation macro-F1 among the five LR conditions,
    # ties at three decimals go to the condition listed first.
    lr_names = [f"LR:{c}" for c, _ in CONDITIONS]
    best = max(lr_names, key=lambda n: (round(models[n]["macro_f1"], 3), -lr_names.index(n)))

    # Paired bootstrap over Validation sentences.
    rng = np.random.default_rng(SEED)
    names = list(models)
    boot = {n: np.empty(N_BOOT) for n in names}
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y_va), len(y_va))
        for n in names:
            boot[n][b] = macro_f1_from_counts(y_va[idx], preds[n][idx])
    ci = {n: [float(np.percentile(boot[n], 2.5)), float(np.percentile(boot[n], 97.5))] for n in names}
    diff_ci = {n: [float(np.percentile(boot[n] - boot[best], 2.5)), float(np.percentile(boot[n] - boot[best], 97.5))]
               for n in names if n != best}
    write_json(OUT / "bootstrap.json", {"n_boot": N_BOOT, "seed": SEED, "selected": best, "macro_f1_ci95": ci,
                                        "diff_vs_selected_ci95": diff_ci})

    f1 = {n: models[n]["macro_f1"] for n in lr_names}
    h1 = {"nouns_lowest": min(f1, key=f1.get) == "LR:nouns", "function_above_nouns": f1["LR:function"] > f1["LR:nouns"]}
    h1["supported"] = h1["nouns_lowest"] and h1["function_above_nouns"]

    pd.DataFrame([{"name": n, **{k: v for k, v in m.items() if k not in ("per_class_f1", "confusion")},
                   "ci95_low": ci[n][0], "ci95_high": ci[n][1]} for n, m in models.items()]).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame([{"name": n, **{LABEL_KO[k]: models[n]["per_class_f1"][k] for k in LABELS}} for n in models]).to_csv(
        OUT / "per_class_f1.csv", index=False)
    write_json(OUT / "confusion_matrices.json", {"labels": LABEL_KO, "rows_true_cols_pred": {n: models[n]["confusion"] for n in models}})
    pd.DataFrame({"id": va["id"], "label": y_va, **{f"pred_{n}": preds[n] for n in models}}).to_csv(OUT / "val_predictions.csv", index=False)

    # Strongest features per class for the selected condition and the endings/particles-only condition.
    feat_lines = ["# 실험 1: 클래스별 가중치 상위 특징", "",
                  "로지스틱 회귀 계수가 가장 큰 특징 8개다. 특징은 '형태/품사', 2-gram은 공백으로 이은 두 토큰이다.", ""]
    for n in dict.fromkeys([best, "LR:function"]):
        coef, fn = lr_coef[n]
        rows = [[LABEL_KO[k], ", ".join(f"`{display_form(fn[j])}`" for j in np.argsort(-coef[k])[:8])] for k in LABELS]
        feat_lines += [f"## {models[n]['condition']} ({n})", "", md_table(["의도", "상위 특징"], rows), ""]
    (OUT / "top_features.md").write_text("\n".join(feat_lines), encoding="utf-8")

    versions = {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                "pandas": pd.__version__}
    try:
        import kiwipiepy
        versions["kiwipiepy"] = kiwipiepy.__version__
    except ImportError:
        pass
    result_fp = fingerprint({"split": split_fp, "selected": best,
                             "macro_f1": {n: round(m["macro_f1"], 6) for n, m in models.items()}})
    write_json(OUT / "run.json", {"versions": versions, "split_fingerprint": split_fp, "result_fingerprint": result_fp,
                                  "selected": best, "hypothesis_1": h1, "n_train": len(tr), "n_val": len(va),
                                  "seconds_total": round(time.time() - t_start, 1)})

    # Summary for the report.
    rows = []
    for c, c_ko in CONDITIONS:
        lr, nb = models[f"LR:{c}"], models[f"NB:{c}"]
        mark = " (선택)" if f"LR:{c}" == best else ""
        d = diff_ci.get(f"LR:{c}")
        rows.append([c_ko + mark, f"{lr['macro_f1']:.3f} [{ci[f'LR:{c}'][0]:.3f}, {ci[f'LR:{c}'][1]:.3f}]",
                     "기준" if d is None else f"{lr['macro_f1'] - models[best]['macro_f1']:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]",
                     f"{lr['accuracy']:.3f}", f"{nb['macro_f1']:.3f}", f"{lr['empty_val_share']:.1%}", f"{lr['vocab']:,}"])
    ref = models["LR:char_2_4"]
    pc_rows = [[models[n]["condition"]] + [f"{models[n]['per_class_f1'][k]:.2f}" for k in LABELS] for n in lr_names + ["LR:char_2_4"]]
    b = models[best]
    md = [
        "# 실험 1: 전처리(토큰 구성) 비교", "",
        f"Validation macro-F1이 가장 높은 조건은 **{b['condition']}**({b['macro_f1']:.3f})이며, 사전 등록한 규칙에 따라 이후 실험의 기준선으로 쓴다. "
        f"가설 1(명사만이 가장 낮고, 어미·조사만이 명사만보다 높다)은 {'지지된다' if h1['supported'] else '지지되지 않는다'}.", "",
        f"Train {len(tr):,}문장으로 학습하고 Validation {len(va):,}문장으로 평가했다. Test는 쓰지 않았다. "
        "괄호는 Validation 문장을 1,000번 복원 추출한 부트스트랩 95% 구간이다.", "",
        md_table(["토큰 구성", "로지스틱 회귀 macro-F1", "선택 조건과의 차이", "accuracy", "나이브 베이즈 macro-F1", "토큰 없는 문장", "어휘 수"], rows), "",
        f"참고 조건(문자 2~4-gram, 같은 로지스틱 회귀): macro-F1 {ref['macro_f1']:.3f} [{ci['LR:char_2_4'][0]:.3f}, {ci['LR:char_2_4'][1]:.3f}]. "
        "토큰 단위와 n-gram 범위가 함께 바뀌므로 선택에는 쓰지 않았다.", "",
        "## 클래스별 F1 (로지스틱 회귀)", "",
        md_table(["토큰 구성"] + LABEL_KO, pc_rows), "",
        f"결과 지문 `{result_fp}` · 분할 지문 `{split_fp}` · "
        + ", ".join(f"{k} {v}" for k, v in versions.items()),
    ]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
