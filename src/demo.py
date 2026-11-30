"""Demo: classify sentences with the frozen models and show what the front-end judge would do.

Usage:
  python -I src/demo.py "거실 불 좀 꺼줄 수 있어" "방이 너무 춥네요"
  python -I src/demo.py            # interactive: one sentence per line, an empty line quits

For each sentence: the prediction of the baseline and of BERT seed 42, the calibrated top probability
(temperatures and thresholds frozen in results/final/frozen.json) and the action of the policy:
command -> execute, question -> answer, intonation-dependent or calibrated probability below the
threshold -> ask back, anything else -> no action.
Needs models/baseline_full.joblib and models/bert/exp2_bert/ckpt/full_s42 (kaggle/README.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import softmax  # noqa: E402
from common import COMMAND, LABEL_KO, RESULTS, ROOT, md_table, normalize_text  # noqa: E402

IU, QUESTION = 6, 2
CKPT = ROOT / "models" / "bert" / "exp2_bert" / "ckpt" / "full_s42"
ACTION = {"execute": "실행", "answer": "답변", "ask": "되묻기", "none": "무행동"}


class Judge:
    def __init__(self) -> None:
        import joblib
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        frozen = json.loads((RESULTS / "final" / "frozen.json").read_text(encoding="utf-8"))["validation_parameters"]
        self.params = {"baseline": frozen["baseline"], "bert": frozen["full_s42"]}
        self.pipe = joblib.load(ROOT / "models" / "baseline_full.joblib")
        self.tok = AutoTokenizer.from_pretrained(CKPT)
        self.model = AutoModelForSequenceClassification.from_pretrained(CKPT).eval()

    def logits(self, texts: list[str]) -> dict[str, np.ndarray]:
        import torch
        from final_eval import kiwi_morph_docs

        out = {"baseline": self.pipe.predict_log_proba(kiwi_morph_docs(texts))}
        with torch.no_grad():
            enc = self.tok(texts, truncation=True, max_length=40, padding=True, return_tensors="pt")
            out["bert"] = self.model(**enc).logits.float().numpy().astype(np.float64)
        return out

    def judge(self, texts: list[str]) -> list[dict]:
        texts = [normalize_text(t) for t in texts]
        rows = [{"text": t} for t in texts]
        for name, z in self.logits(texts).items():
            p = self.params[name]
            prob = softmax(z, p["temperature"])
            for r, pr in zip(rows, prob):
                k = int(pr.argmax())
                action = ("ask" if k == IU or pr.max() < p["thr_after"] else
                          "execute" if k == COMMAND else "answer" if k == QUESTION else "none")
                r[name] = {"intent": LABEL_KO[k], "confidence": float(pr.max()), "action": action}
        return rows


def show(rows: list[dict]) -> str:
    return md_table(["문장", "기준선: 의도(보정 확률)", "기준선 동작", "BERT: 의도(보정 확률)", "BERT 동작"],
                    [[r["text"], f"{r['baseline']['intent']} ({r['baseline']['confidence']:.2f})", ACTION[r["baseline"]["action"]],
                      f"{r['bert']['intent']} ({r['bert']['confidence']:.2f})", ACTION[r["bert"]["action"]]] for r in rows])


def main() -> None:
    judge = Judge()
    if len(sys.argv) > 1:
        print(show(judge.judge(sys.argv[1:])))
        return
    print("문장을 한 줄에 하나씩 입력하세요. 빈 줄이면 끝납니다.")
    for line in sys.stdin:
        if not line.strip():
            break
        print(show(judge.judge([line.strip()])))


if __name__ == "__main__":
    main()
