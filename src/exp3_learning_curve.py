"""Experiment 3: does BERT's advantage over the baseline grow as Train shrinks? (Validation only)

Usage:  python -I src/exp3_learning_curve.py

Validation is split once into two label-stratified halves (seed 42). BERT picks its
epoch on half A and is scored on half B; the baseline (no epochs) is scored on half B.
Main conditions: 1% (30 epochs, updates matched to 10%), 10% and 100% (3 epochs).
Side condition: 1% with 3 epochs, to separate data size from the number of epochs.
Hypothesis 3: with seed-averaged macro-F1, gap(f) = BERT - baseline; bootstrap half-B
sentences 1,000 times (seed 42); supported if gap(1%) - gap(10%) and gap(10%) - gap(100%)
both have 95% intervals above 0.
Outputs: results/exp3/{val_halves.csv, learning_curve.csv, run.json, summary.md}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import bert_runs, load_baseline, load_bert, macro_f1  # noqa: E402
from common import RESULTS, SEED, SEEDS, fingerprint, md_table, write_json  # noqa: E402

OUT = RESULTS / "exp3"
N_BOOT = 1000
CONDS = [("1%", "p01", "p01_s{}"), ("10%", "p10", "p10_s{}"), ("100%", "full", "full")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base_full = load_baseline("full")
    ids, y = base_full["ids"], base_full["y"]
    a_idx, b_idx = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=SEED)
    a_idx, b_idx = np.sort(a_idx), np.sort(b_idx)
    pd.DataFrame({"id": ids, "half": np.where(np.isin(np.arange(len(y)), a_idx), "A_select", "B_score")}).to_csv(
        OUT / "val_halves.csv", index=False)
    yb = y[b_idx]

    def bert_pred(run: str) -> tuple[np.ndarray, int]:
        r = load_bert(run)
        assert (r["ids"] == ids).all()
        ep = r["epoch_preds"]
        f_a = [macro_f1(y[a_idx], ep[e][a_idx]) for e in range(len(ep))]
        e_best = int(np.argmax(f_a))  # first maximum = earlier epoch
        return ep[e_best][b_idx], e_best + 1

    preds: dict[str, dict[str, list[np.ndarray]]] = {}
    rows, epochs_used = [], {}
    for label, tag, base_pat in CONDS + [("1% (3 에포크)", "p01e3", "p01_s{}")]:
        b_runs = [f"{tag}_s{s}" for s in SEEDS] if tag != "full" else [f"full_s{s}" for s in SEEDS]
        b_runs = [r for r in b_runs if r in bert_runs(tag)]
        bp = []
        for r in b_runs:
            p, e = bert_pred(r)
            bp.append(p)
            epochs_used[r] = e
        lp = [load_baseline(base_pat.format(s))["logits"].argmax(1)[b_idx] for s in SEEDS] if tag != "full" \
            else [base_full["logits"].argmax(1)[b_idx]] * len(SEEDS)
        preds[label] = {"bert": bp, "base": lp}
        fb = [macro_f1(yb, p) for p in bp]
        fl = [macro_f1(yb, p) for p in lp]
        rows.append({"condition": label, "baseline_mean": float(np.mean(fl)), "baseline_sd": float(np.std(fl, ddof=1)) if tag != "full" else 0.0,
                     "bert_mean": float(np.mean(fb)) if fb else None, "bert_sd": float(np.std(fb, ddof=1)) if len(fb) > 1 else None,
                     "gap": float(np.mean(fb) - np.mean(fl)) if fb else None, "n_bert_runs": len(fb)})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "learning_curve.csv", index=False)

    h3 = None
    if all(len(preds[c]["bert"]) == len(SEEDS) for c, *_ in CONDS):
        rng = np.random.default_rng(SEED)
        d1, d2 = np.empty(N_BOOT), np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, len(yb), len(yb))
            gap = {}
            for c, *_ in CONDS:
                gb = np.mean([macro_f1(yb[idx], p[idx]) for p in preds[c]["bert"]])
                gl = np.mean([macro_f1(yb[idx], p[idx]) for p in preds[c]["base"]])
                gap[c] = gb - gl
            d1[b], d2[b] = gap["1%"] - gap["10%"], gap["10%"] - gap["100%"]
        g = {r["condition"]: r["gap"] for r in rows}
        ci1 = [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]
        ci2 = [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]
        point_ok = g["1%"] > g["10%"] > g["100%"]
        supported = ci1[0] > 0 and ci2[0] > 0
        h3 = {"gap_1_minus_10": {"point": g["1%"] - g["10%"], "ci95": ci1},
              "gap_10_minus_100": {"point": g["10%"] - g["100%"], "ci95": ci2},
              "verdict": "지지" if supported else ("방향은 같으나 확인하지 못함" if point_ok else "지지하지 못함")}

    write_json(OUT / "run.json", {"halves_fingerprint": fingerprint(sorted(map(int, a_idx))), "n_half_b": int(len(b_idx)),
                                  "epochs_selected_on_half_a": epochs_used, "curve": rows, "hypothesis_3": h3})
    tbl = [[r["condition"], f"{r['baseline_mean']:.3f} ± {r['baseline_sd']:.3f}",
            "-" if r["bert_mean"] is None else f"{r['bert_mean']:.3f} ± {r['bert_sd']:.3f}",
            "-" if r["gap"] is None else f"{r['gap']:+.3f}"] for r in rows]
    md = ["# 실험 3: 학습량", "",
          "Validation을 라벨 층화로 반씩 나눠, BERT는 앞 절반으로 에포크를 고르고 뒤 절반에서 쟀다. 기준선도 뒤 절반에서 쟀다. "
          "값은 시드 3개의 macro-F1 평균 ± 표준편차다(기준선 100%는 결정적이라 한 번).", "",
          md_table(["학습량", "기준선", "BERT", "차이(BERT − 기준선)"], tbl), ""]
    if h3:
        md += [f"가설 3: 1%와 10%의 차이 {h3['gap_1_minus_10']['point']:+.3f} [{h3['gap_1_minus_10']['ci95'][0]:+.3f}, {h3['gap_1_minus_10']['ci95'][1]:+.3f}], "
               f"10%와 100%의 차이 {h3['gap_10_minus_100']['point']:+.3f} [{h3['gap_10_minus_100']['ci95'][0]:+.3f}, {h3['gap_10_minus_100']['ci95'][1]:+.3f}] "
               f"→ **{h3['verdict']}**.", ""]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
