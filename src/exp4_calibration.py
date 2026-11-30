"""Experiment 4, Validation stage: temperature, calibration error, abstention and expected cost.

Usage:  python -I src/exp4_calibration.py

Models: the baseline (morph_all LR, log-probabilities as logits) and BERT seed 42
(seeds 43 and 44 for direction). Everything here is fitted and measured on
Validation; the final ECE, abstention and cost numbers come from the one-time Test
evaluation. Post-temperature values on Validation are in-sample (reference only).

Policy: ask back (abstain) when the prediction is intonation-dependent or the top
probability is below a threshold chosen on Validation (0.00-0.99, step 0.01, lowest
expected cost; ties go to the lower threshold, i.e. fewer questions back). The
intonation-dependent rule is used for cost only; hypothesis 4b and the fixed 10%/20%
abstention analysis hold back sentences by top probability alone.
Cost, command-or-not only: wrong execution 10, missed command 2, ask back 1, else 0.
Sensitivity: wrong execution 5/10/20 x missed command 1/2/3.
Outputs: results/exp4/validation.json, results/exp4/validation_summary.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import (bert_runs, ece, fit_temperature, load_baseline, load_bert, nll,  # noqa: E402
                            softmax, val_near_dup_mask)
from common import COMMAND, LABEL_KO, RESULTS, SEED, fingerprint, md_table, write_json  # noqa: E402

OUT = RESULTS / "exp4"
IU, QUESTION = 6, 2
GRID = np.round(np.arange(0, 1.0, 0.01), 2)
N_BOOT = 1000


def costs(prob: np.ndarray, y: np.ndarray, thr: float, wrong: float = 10, miss: float = 2, ask: float = 1) -> dict:
    pred, conf = prob.argmax(1), prob.max(1)
    abstain = (pred == IU) | (conf < thr)
    gold_cmd = y == COMMAND
    exec_ = ~abstain & (pred == COMMAND)
    c = np.where(abstain, ask, np.where(exec_ & ~gold_cmd, wrong, np.where(~exec_ & gold_cmd, miss, 0.0)))
    q = y == QUESTION
    return {"threshold": float(thr), "cost_per_utt": float(c.mean()), "cost_per_1000": float(c.mean() * 1000),
            "seconds_per_1000": float(c.mean() * 1000 * 5), "abstain_rate": float(abstain.mean()),
            "wrong_exec_rate": float((exec_ & ~gold_cmd).mean()), "missed_cmd_rate": float((~exec_ & ~abstain & gold_cmd).mean()),
            "question_misrouted_rate": float((q & ~abstain & (pred != QUESTION)).sum() / max(1, q.sum())),
            "accuracy_answered": float((pred[~abstain] == y[~abstain]).mean()) if (~abstain).any() else None}


def best_threshold(prob: np.ndarray, y: np.ndarray, **kw) -> dict:
    res = [costs(prob, y, t, **kw) for t in GRID]
    i = int(np.argmin([r["cost_per_utt"] for r in res]))  # first minimum = lowest threshold
    return res[i]


def h4b_stat(abstain: np.ndarray, y: np.ndarray) -> float:
    target = np.isin(y, [4, 5, 6])
    return float(abstain[target].mean() - abstain[~target].mean())


def h4b_ci(abstain: np.ndarray, y: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    s = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        s[b] = h4b_stat(abstain[idx], y[idx])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def fixed_rate(prob: np.ndarray, y: np.ndarray, rate: float) -> dict:
    """Hold back the `rate` least confident sentences by top probability alone.

    The rule that sends predicted intonation-dependent sentences to a question back is
    left out here, so hypothesis 4b tests the probabilities themselves.
    """
    pred, conf = prob.argmax(1), prob.max(1)
    abstain = np.zeros(len(y), bool)
    abstain[np.argsort(conf, kind="stable")[:int(round(rate * len(y)))]] = True
    by_class = {LABEL_KO[k]: float(abstain[y == k].mean()) for k in range(7)}
    return {"rate": rate, "abstain_rate": float(abstain.mean()), "by_gold_class": by_class,
            "h4b_target_minus_rest": h4b_stat(abstain, y), "h4b_ci95": h4b_ci(abstain, y),
            "accuracy_answered": float((pred[~abstain] == y[~abstain]).mean())}


def analyse(name: str, z: np.ndarray, y: np.ndarray) -> dict:
    t = fit_temperature(z, y)
    p0, p1 = softmax(z), softmax(z, t)
    e0, bins0 = ece(p0, y)
    e1, bins1 = ece(p1, y)
    out = {"model": name, "temperature": t, "nll_before": nll(z, y, 1.0), "nll_after": nll(z, y, t),
           "ece_before": e0, "ece_after_in_sample": e1, "reliability_before": bins0, "reliability_after": bins1,
           "mean_conf_before": float(p0.max(1).mean()), "accuracy": float((p0.argmax(1) == y).mean()),
           "policy_before": best_threshold(p0, y), "policy_after": best_threshold(p1, y),
           "fixed_rate_before": [fixed_rate(p0, y, r) for r in (0.10, 0.20)],
           "fixed_rate_after": [fixed_rate(p1, y, r) for r in (0.10, 0.20)],
           "sensitivity_after": [{"wrong": w, "miss": m, **best_threshold(p1, y, wrong=w, miss=m)}
                                 for w in (5, 10, 20) for m in (1, 2, 3)]}
    rng = np.random.default_rng(SEED)
    gap = np.empty(N_BOOT)
    conf0, hit0 = p0.max(1), (p0.argmax(1) == y)
    for b in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        gap[b] = conf0[idx].mean() - hit0[idx].mean()
    out["overconfidence_gap"] = {"point": float(conf0.mean() - hit0.mean()),
                                 "ci95": [float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))]}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    base = load_baseline("full")
    models["기준선(형태소 전체 LR)"] = analyse("baseline", base["logits"], base["y"])
    for run in bert_runs("full"):
        b = load_bert(run)
        assert (b["ids"] == base["ids"]).all()
        models[f"BERT {run.replace('full_', '')}"] = analyse(run, b["logits"], b["y"])
    nd = val_near_dup_mask(base["ids"])
    write_json(OUT / "validation.json", {"stage": "validation", "n_val": int(len(base["y"])), "n_val_near_dup": int(nd.sum()),
                                         "models": models,
                                         "fingerprint": fingerprint({k: [round(v["temperature"], 4), round(v["policy_after"]["threshold"], 2)]
                                                                     for k, v in models.items()})})

    rows = []
    for k, m in models.items():
        pa, pb = m["policy_before"], m["policy_after"]
        rows.append([k, f"{m['temperature']:.2f}", f"{m['ece_before']:.3f}", f"{m['ece_after_in_sample']:.3f}",
                     f"{m['mean_conf_before']:.3f} / {m['accuracy']:.3f}",
                     f"{pb['threshold']:.2f}", f"{pb['abstain_rate']:.1%}", f"{pb['cost_per_1000']:.0f}",
                     f"{pa['cost_per_1000']:.0f}"])
    fr_rows = []
    for k, m in models.items():
        for fr in m["fixed_rate_after"]:
            fr_rows.append([k, f"{fr['rate']:.0%}"] + [f"{fr['by_gold_class'][c]:.1%}" for c in LABEL_KO]
                           + [f"{fr['h4b_target_minus_rest']:+.1%} [{fr['h4b_ci95'][0]:+.1%}, {fr['h4b_ci95'][1]:+.1%}]",
                              f"{fr['accuracy_answered']:.3f}"])
    oc_rows = [[k, f"{m['overconfidence_gap']['point']:+.3f} [{m['overconfidence_gap']['ci95'][0]:+.3f}, "
                   f"{m['overconfidence_gap']['ci95'][1]:+.3f}]"] for k, m in models.items()]
    md = [
        "# 실험 4 (Validation 단계): 확신도, 보류, 기대 비용", "",
        "모든 값은 Validation에서 잰 것이다. 온도와 임계값은 Validation에서 정했으므로 보정 뒤 값은 맞춘 데이터에서 잰 참고치이고, "
        "최종 수치는 모든 선택을 동결한 뒤 Test에서 한 번 낸다.", "",
        md_table(["모델", "온도", "ECE 보정 전", "ECE 보정 뒤(참고)", "평균 확신도 / 정확도(보정 전)", "임계값(보정 뒤)",
                  "보류율", "1,000발화당 비용(보정 뒤)", "1,000발화당 비용(보정 전)"], rows), "",
        "비용은 명령 여부에만 매겼다(잘못된 실행 10, 놓친 명령 2, 되묻기 1). 1,000발화당 비용에 5초를 곱하면 추가 소요 시간이다.", "",
        "## 과확신 (가설 4a, 모델마다 따로)", "",
        "보정 전 평균 확신도 − 정확도, 괄호는 Validation 문장 부트스트랩 95% 구간이다. 양수면 과확신, 음수면 과소확신이다.", "",
        md_table(["모델", "평균 확신도 − 정확도"], oc_rows), "",
        "## 보류율을 고정했을 때 정답 클래스별 보류율 (보정 뒤, 확률만으로 보류)", "",
        "억양 의존 예측을 되묻기로 보내는 규칙은 빼고, 최대 확률이 낮은 순서로만 보류했다(가설 4b). "
        "마지막에서 둘째 열은 '정답이 억양 의존·수사 표현인 문장의 보류율 − 나머지 문장의 보류율'과 부트스트랩 95% 구간이다.", "",
        md_table(["모델", "보류율"] + LABEL_KO + ["억양 의존·수사 − 나머지", "답한 문장의 정확도"], fr_rows), "",
    ]
    (OUT / "validation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
