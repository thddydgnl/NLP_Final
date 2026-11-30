"""Post-hoc reference for experiment 4's cost sensitivity: the 'never ask' cost under every cost setting.

Usage:  python -I src/posthoc_cost_reference.py

The one-time evaluation reported the 'never ask' cost (execute every command prediction) only for the
main setting (wrong execution 10, missed command 2). This script derives it for every setting of the
sensitivity grid from the Test confusion matrices that the one-time evaluation already saved
(results/final/exp2_test.json). Test labels and predictions are not read again; nothing is chosen.
Outputs: results/posthoc/cost_reference.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COMMAND, RESULTS, md_table, write_json  # noqa: E402

MODELS = {"baseline": "기준선", "full_s42": "BERT 시드42"}


def main() -> None:
    e2 = json.loads((RESULTS / "final" / "exp2_test.json").read_text(encoding="utf-8"))
    e4 = json.loads((RESULTS / "final" / "exp4_test.json").read_text(encoding="utf-8"))
    res = {}
    for m in MODELS:
        cm = np.array(e2["confusion"][m])
        n = int(cm.sum())
        wrong_exec = int(cm[:, COMMAND].sum() - cm[COMMAND, COMMAND])
        missed = int(cm[COMMAND, :].sum() - cm[COMMAND, COMMAND])
        rows = []
        for s in e4[m]["sensitivity_after"]:
            never = (s["wrong"] * wrong_exec + s["miss"] * missed) / n * 1000
            rows.append({"wrong": s["wrong"], "miss": s["miss"], "threshold": s["threshold"], "abstain_rate": s["abstain_rate"],
                         "policy_per_1000": s["cost_per_1000"], "never_ask_per_1000": never, "policy_minus_never": s["cost_per_1000"] - never})
        assert abs(rows[4]["never_ask_per_1000"] - e4[m]["always_act_cost_per_1000"]) < 1e-6  # (10, 2) matches the evaluation
        res[m] = {"n": n, "wrong_exec_if_never_ask": wrong_exec, "missed_if_never_ask": missed, "grid": rows}
    write_json(RESULTS / "posthoc" / "cost_reference.json", res)
    table = []
    for i in range(9):
        b, t = res["baseline"]["grid"][i], res["full_s42"]["grid"][i]
        table.append([f"{b['wrong']} · {b['miss']}", f"{b['policy_per_1000']:.0f}", f"{b['never_ask_per_1000']:.0f}",
                      f"{t['policy_per_1000']:.0f}", f"{t['never_ask_per_1000']:.0f}", f"{t['threshold']:.2f} ({t['abstain_rate']:.0%})"])
    md = ["# 비용 민감도의 '보류 없음' 참고치 (사후, Test 재접근 없음)", "",
          "1회 평가가 저장한 Test 혼동행렬에서, 명령 예측을 모두 실행하는 정책(보류 없음)의 1,000발화당 비용을 비용 설정마다 계산했다. "
          f"보류 없음의 잘못된 실행은 기준선 {res['baseline']['wrong_exec_if_never_ask']}건, BERT {res['full_s42']['wrong_exec_if_never_ask']}건, "
          f"놓친 명령은 {res['baseline']['missed_if_never_ask']}건, {res['full_s42']['missed_if_never_ask']}건이다(Test {res['baseline']['n']:,}문장).", "",
          md_table(["잘못된 실행 · 놓침 비용", "기준선 정책", "기준선 보류 없음", "BERT 정책", "BERT 보류 없음", "BERT 임계값 (보류율)"], table), "",
          "정책 비용은 Validation에서 그 비용 설정으로 고른 임계값을 Test에 적용한 값이다(`results/final/exp4_test.json`).", ""]
    (RESULTS / "posthoc" / "cost_reference.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
