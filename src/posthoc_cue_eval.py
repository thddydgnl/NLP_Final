"""Post-hoc experiment 1 (exploratory; Test is not read) and the preregistered inference cost.

Usage:  python -I src/posthoc_cue_eval.py [--skip-timing]

Which cue makes the models read the transfer set's hope/ability requests as commands? The variants without
'좀' and/or the benefactive auxiliary '주-' come from src/posthoc_cue_variants.py.
Models: the frozen baseline (models/baseline_full.joblib) and the BERT checkpoints full_s42/43/44
(models/bert/exp2_bert/ckpt/, from the training kernel's private output), run locally on CPU in fp32.
The local predictions for the 160 transfer sentences are first compared with the Kaggle (T4, fp16) ones.
Analyses (no judgments; docs/preregistration.md, change table):
  - per condition x type x form: share classified as command, mean command probability, predicted labels
    (BERT seeds 43 and 44 as ranges);
  - change from the original sentences (same sentences; 10,000 sentence resamples within the cell) and the
    'direct - indirect' drop per condition (10,000 pair resamples within type), seed 42; a pair holding a
    near-duplicate variant is left out of that condition;
  - flagged endings ('-ㄹ래', '-ㄹ 수 있어(요)') separately;
  - Train cue statistics: command share of Train sentences with and without '주-' (Kiwi VX), '좀' (MAG),
    '면 좋겠' and '수 있'.
Inference cost (experiment 4, preregistered): 1,000 Validation sentences drawn with seed 42, batch size 1,
after 50 other warm-up sentences; baseline = Kiwi analysis to probabilities, BERT = tokenization to logits;
CPU fp32 with default torch threads. Model size = parameters and file size (MB); the baseline also lists the
Kiwi model files it needs.
Outputs: results/posthoc/cue_ablation.{json,md}, results/posthoc/cue_predictions.csv,
         results/exp4/inference_cost.{json,md}
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_utils import softmax  # noqa: E402
from exp4_calibration import IU  # noqa: E402
from common import COMMAND, LABEL_KO, RESULTS, ROOT, SEED, TRANSFER, fingerprint, md_table, write_json  # noqa: E402
from exp1_preprocessing import kiwi_tokens, load_splits, make_doc  # noqa: E402
from final_eval import kiwi_morph_docs  # noqa: E402

OUT = RESULTS / "posthoc"
CKPT = ROOT / "models" / "bert" / "exp2_bert" / "ckpt"
BASE_MODEL = ROOT / "models" / "baseline_full.joblib"
RUNS = ["full_s42", "full_s43", "full_s44"]
MAIN = "full_s42"
MODELS = ["baseline"] + RUNS
NAME = {"baseline": "기준선", "full_s42": "BERT 시드42", "full_s43": "BERT 시드43", "full_s44": "BERT 시드44"}
CONDS = ["orig", "no_jom", "no_ju", "no_both"]
COND_KO = {"orig": "원래 문장", "no_jom": "'좀' 없음", "no_ju": "'주-' 없음", "no_both": "둘 다 없음"}
TYPE_KO = {"hope": "희망", "ability": "가능"}
FORM_KO = {"direct": "직접", "indirect": "간접"}
N_BOOT = 10_000
MAX_LEN = 40


def ci95(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def pp(point: float, ci: list[float]) -> str:
    z = lambda x: 0.0 if round(x * 100, 1) == 0 else x * 100  # noqa: E731
    return f"{z(point):+.1f}%p [{z(ci[0]):+.1f}, {z(ci[1]):+.1f}]"


def bert_logits(run: str, texts: list[str], batch: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT / run)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT / run).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            enc = tok(texts[s:s + batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            out.append(model(**enc).logits.float().numpy())
    return np.concatenate(out)


def predict_all(texts: list[str]) -> dict[str, np.ndarray]:
    """Logits of every model for the given sentences (the baseline's log-probabilities serve as logits)."""
    import joblib

    logits = {"baseline": joblib.load(BASE_MODEL).predict_log_proba(kiwi_morph_docs(texts))}
    for r in RUNS:
        logits[r] = bert_logits(r, texts).astype(np.float64)
    return logits


def kaggle_check(items: pd.DataFrame) -> dict:
    texts = items["text"].tolist()
    out = {}
    for r in RUNS:
        z_local = bert_logits(r, texts).astype(np.float64)
        z_kaggle = np.load(RESULTS / "final" / "raw" / r / "transfer_logits.npz", allow_pickle=True)
        assert (z_kaggle["ids"].astype(str) == items["item_id"].to_numpy()).all()
        zk = z_kaggle["logits"].astype(np.float64)
        out[r] = {"argmax_agreement": float((z_local.argmax(1) == zk.argmax(1)).mean()),
                  "max_abs_logit_diff": float(np.abs(z_local - zk).max())}
        assert out[r]["argmax_agreement"] >= 0.98, out[r]
    return out


def train_cues() -> list[dict]:
    tr, va, _ = load_splits()
    toks = kiwi_tokens(tr["id"].tolist() + va["id"].tolist(), tr["text"].tolist() + va["text"].tolist())
    y = tr["label"].to_numpy()
    ju = np.array([any(f == "주" and t == "VX" for f, t in toks[i]) for i in tr["id"]])
    jom = np.array([any(f == "좀" and t == "MAG" for f, t in toks[i]) for i in tr["id"]])
    hope = tr["text"].str.contains("면 좋겠").to_numpy()
    able = tr["text"].str.contains("수 있").to_numpy()
    rows = []
    for name, m in (("'주-'(VX) 있음", ju), ("'주-' 없음", ~ju), ("'좀'(MAG) 있음", jom), ("'좀' 없음", ~jom),
                    ("'주-'와 '좀' 모두 있음", ju & jom), ("'면 좋겠' + '주-'", hope & ju), ("'면 좋겠', '주-' 없음", hope & ~ju),
                    ("'수 있' + '주-'", able & ju), ("'수 있', '주-' 없음", able & ~ju)):
        n = int(m.sum())
        dist = np.bincount(y[m], minlength=7) if n else np.zeros(7, int)
        rows.append({"cue": name, "n": n, "command_share": float(dist[COMMAND] / n) if n else None,
                     "top": ", ".join(f"{LABEL_KO[k]} {dist[k] / n:.0%}" for k in np.argsort(-dist)[:3] if dist[k]) if n else ""})
    return rows


def analyse(df: pd.DataFrame) -> dict:
    """df: one row per variant with '<model>_cmd' (bool) and '<model>_pcmd' columns."""
    rng = np.random.default_rng(SEED)
    res = {"cells": {}, "change_from_orig": {}, "drop": {}, "flagged": {}}
    use = df[~df["excluded"]]
    for m in MODELS:
        cells = {}
        for (t, f, c), g in use.groupby(["type", "form", "condition"]):
            cells[f"{t}/{f}/{c}"] = {"n": int(len(g)), "command": float(g[f"{m}_cmd"].mean()), "p_command": float(g[f"{m}_pcmd"].mean()),
                                     "pred_dist": {k: int(v) for k, v in g[f"{m}_pred"].value_counts().items()}}
        res["cells"][m] = cells
    # change from the original sentence (same items)
    orig = use[use["condition"] == "orig"].set_index("item_id")
    for m in MODELS:
        ch = {}
        for (t, f, c), g in use[use["condition"] != "orig"].groupby(["type", "form", "condition"]):
            a = g.set_index("item_id")[f"{m}_cmd"].astype(float)
            b = orig.loc[a.index, f"{m}_cmd"].astype(float)
            d = (a - b).to_numpy()
            idx = rng.integers(0, len(d), (N_BOOT, len(d)))
            pa = g.set_index("item_id")[f"{m}_pcmd"] - orig.loc[a.index, f"{m}_pcmd"]
            ch[f"{t}/{f}/{c}"] = {"n": int(len(d)), "point": float(d.mean()), "ci95": ci95(d[idx].mean(1)), "p_command_change": float(pa.mean())}
        res["change_from_orig"][m] = ch
    # 'direct - indirect' drop per condition, pairs resampled within type
    for m in MODELS:
        dr = {}
        for c in CONDS:
            sub = use[use["condition"] == c]
            per_type = {}
            for t in TYPE_KO:
                s = sub[sub["type"] == t].pivot(index="pair_id", columns="form", values=f"{m}_cmd").dropna()
                if s.empty:
                    continue
                dd = (s["direct"].astype(float) - s["indirect"].astype(float)).to_numpy()
                draws = rng.integers(0, len(dd), (N_BOOT, len(dd)))
                per_type[t] = {"pairs": int(len(dd)), "direct": float(s["direct"].mean()), "indirect": float(s["indirect"].mean()),
                               "point": float(dd.mean()), "ci95": ci95(dd[draws].mean(1)), "_boot": dd[draws].mean(1)}
            if len(per_type) == 2:
                n = {t: per_type[t]["pairs"] for t in TYPE_KO}
                tot = sum(n.values())
                both = sum(per_type[t]["_boot"] * n[t] for t in TYPE_KO) / tot
                per_type["all"] = {"pairs": tot, "point": float(sum(per_type[t]["point"] * n[t] for t in TYPE_KO) / tot), "ci95": ci95(both)}
                hm = per_type["hope"]["_boot"] - per_type["ability"]["_boot"]
                per_type["hope_minus_ability"] = {"point": per_type["hope"]["point"] - per_type["ability"]["point"], "ci95": ci95(hm)}
            for v in per_type.values():
                v.pop("_boot", None)
            dr[c] = per_type
        res["drop"][m] = dr
    # flagged endings among the ability-indirect variants without '주-'
    for m in MODELS:
        g = use[(use["type"] == "ability") & (use["form"] == "indirect") & (use["condition"] == "no_ju")]
        res["flagged"][m] = {lab or "표시 없음": {"n": int(len(x)), "command": float(x[f"{m}_cmd"].mean()),
                                              "pred_dist": {k: int(v) for k, v in x[f"{m}_pred"].value_counts().items()}}
                             for lab, x in g.groupby("ending_flag")}

    # Added after seeing the planned results (not in the logged plan; own generator so the planned
    # numbers above are unchanged): '좀' when '주-' is already gone (no_ju -> no_both, same sentences),
    # and what the frozen abstention policy does with each variant (execute / ask back / miss).
    rng2 = np.random.default_rng(SEED)
    nj = use[use["condition"] == "no_ju"].set_index("item_id")
    res["extra_jom_given_no_ju"], res["extra_policy"] = {}, {}
    for m in MODELS:
        ch = {}
        for (t, f), g in use[use["condition"] == "no_both"].groupby(["type", "form"]):
            a = g.set_index("item_id")[f"{m}_cmd"].astype(float)
            b = nj.loc[a.index, f"{m}_cmd"].astype(float)
            d = (a - b).to_numpy()
            idx = rng2.integers(0, len(d), (N_BOOT, len(d)))
            ch[f"{t}/{f}"] = {"n": int(len(d)), "no_ju": float(b.mean()), "no_both": float(a.mean()),
                              "point": float(d.mean()), "ci95": ci95(d[idx].mean(1))}
        res["extra_jom_given_no_ju"][m] = ch
        res["extra_policy"][m] = {f"{t}/{f}/{c}": {k: float((g[f"{m}_policy"] == k).mean()) for k in ("execute", "ask", "miss")}
                                  for (t, f, c), g in use.groupby(["type", "form", "condition"])}
    return res


def timing(n: int = 1000, warm: int = 50, repeats: int = 3) -> dict:
    import joblib
    import torch
    from kiwipiepy import Kiwi
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _, va, _ = load_splits()
    order = np.random.default_rng(SEED).permutation(len(va))
    sample = va["text"].iloc[order[:n]].tolist()
    warmup = va["text"].iloc[order[n:n + warm]].tolist()
    kiwi, pipe = Kiwi(), joblib.load(BASE_MODEL)

    def base_one(s: str) -> None:
        toks = [(tk.form.replace(" ", "_"), tk.tag.split("-")[0]) for tk in kiwi.tokenize(s)]
        pipe.predict_proba([make_doc(s, toks, "morph_all")])

    tok = AutoTokenizer.from_pretrained(CKPT / MAIN)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT / MAIN).eval()

    def bert_one(s: str) -> None:
        with torch.no_grad():
            model(**tok(s, truncation=True, max_length=MAX_LEN, return_tensors="pt")).logits.numpy()

    out = {}
    for name, fn in (("baseline", base_one), (MAIN, bert_one)):
        for s in warmup:
            fn(s)
        passes = []
        for _ in range(repeats):  # same sentences each pass; the pass with the median mean is reported
            ts = []
            for s in sample:
                t0 = time.perf_counter()
                fn(s)
                ts.append((time.perf_counter() - t0) * 1000)
            passes.append(np.array(ts))
        means = [float(p.mean()) for p in passes]
        ts = passes[int(np.argsort(means)[len(means) // 2])]
        out[name] = {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
                     "sentences_per_second": float(1000 / ts.mean()), "pass_means_ms": means}
    import kiwipiepy_model

    kiwi_dir = Path(kiwipiepy_model.__file__).parent
    vocab = len(pipe.named_steps["tfidf"].vocabulary_)
    out["size"] = {
        "baseline": {"parameters": int(pipe.named_steps["clf"].coef_.size + pipe.named_steps["clf"].intercept_.size),
                     "tfidf_vocabulary": vocab, "file_mb": BASE_MODEL.stat().st_size / 2**20,
                     "kiwi_model_mb": sum(p.stat().st_size for p in kiwi_dir.rglob("*") if p.is_file()) / 2**20},
        MAIN: {"parameters": int(sum(p.numel() for p in model.parameters())),
               "file_mb": (CKPT / MAIN / "model.safetensors").stat().st_size / 2**20}}
    try:  # CPU model name on macOS; falls back to the architecture elsewhere
        import subprocess

        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        cpu = platform.processor() or platform.machine()
    out["environment"] = {"cpu": cpu, "machine": platform.machine(),
                          "python": platform.python_version(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                          "n": n, "warmup": warm, "repeats": repeats, "seed": SEED}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    items = pd.read_csv(TRANSFER / "transfer_set.csv")
    check = kaggle_check(items)
    df = pd.read_csv(TRANSFER / "posthoc_cue_variants.csv", keep_default_na=False)
    df["near_dup"] = df["near_dup"].astype(str) == "True"
    bad = df[df["near_dup"]].groupby("condition")["pair_id"].apply(set).to_dict()
    df["excluded"] = [p in bad.get(c, set()) for p, c in zip(df["pair_id"], df["condition"])]
    frozen = json.loads((RESULTS / "final" / "frozen.json").read_text(encoding="utf-8"))["validation_parameters"]
    for m, z in predict_all(df["text"].tolist()).items():
        p = softmax(z)
        pred = p.argmax(1)
        df[f"{m}_pred"] = [LABEL_KO[k] for k in pred]
        df[f"{m}_pcmd"] = p[:, COMMAND].round(4)
        df[f"{m}_cmd"] = pred == COMMAND
        # frozen abstention policy of experiment 4 (Validation temperature and threshold, cost 10/2/1)
        ask = (pred == IU) | (softmax(z, frozen[m]["temperature"]).max(1) < frozen[m]["thr_after"])
        df[f"{m}_policy"] = np.where(ask, "ask", np.where(pred == COMMAND, "execute", "miss"))
    orig_rows = df[df["condition"] == "orig"].set_index("item_id")
    fin = pd.read_csv(RESULTS / "final" / "transfer_predictions.csv").set_index("item_id")
    same_as_final = {m: float((orig_rows[f"{m}_pred"] == fin.loc[orig_rows.index, f"{m}_pred"]).mean()) for m in MODELS}

    res = analyse(df)
    res["kaggle_check"] = check
    res["orig_matches_final_predictions"] = same_as_final
    res["excluded"] = {c: sorted(v) for c, v in bad.items()}
    res["train_cues"] = train_cues()
    res["fingerprint"] = fingerprint({m: {k: round(v["command"], 6) for k, v in res["cells"][m].items()} for m in MODELS})
    write_json(OUT / "cue_ablation.json", res)
    df.to_csv(OUT / "cue_predictions.csv", index=False)

    # report
    cell = lambda m, t, f, c: res["cells"][m].get(f"{t}/{f}/{c}")  # noqa: E731
    rows = []
    for m in ("baseline", MAIN):
        for t in TYPE_KO:
            for f in FORM_KO:
                r = [NAME[m], TYPE_KO[t], FORM_KO[f]]
                for c in CONDS:
                    x = cell(m, t, f, c)
                    r.append(f"{x['command']:.0%} ({x['p_command']:.2f}, n={x['n']})" if x else "")
                rows.append(r)
    seed_rows = []
    for t in TYPE_KO:
        for f in FORM_KO:
            r = [TYPE_KO[t], FORM_KO[f]]
            for c in CONDS:
                vals = [cell(m, t, f, c)["command"] for m in RUNS if cell(m, t, f, c)]
                r.append(f"{min(vals):.0%}~{max(vals):.0%}" if vals else "")
            seed_rows.append(r)
    pred_rows = []
    for m in ("baseline", MAIN):
        for t in TYPE_KO:
            for f in FORM_KO:
                x = cell(m, t, f, "no_ju")
                pred_rows.append([NAME[m], TYPE_KO[t], FORM_KO[f], ", ".join(f"{k} {v}" for k, v in x["pred_dist"].items())])
    ch_rows = []
    for m in ("baseline", MAIN):
        for t in TYPE_KO:
            for f in FORM_KO:
                r = [NAME[m], TYPE_KO[t], FORM_KO[f]]
                for c in CONDS[1:]:
                    x = res["change_from_orig"][m].get(f"{t}/{f}/{c}")
                    r.append(pp(x["point"], x["ci95"]) if x else "")
                ch_rows.append(r)
    drop_rows = []
    for m in ("baseline", MAIN):
        for c in CONDS:
            d = res["drop"][m][c]
            drop_rows.append([NAME[m], COND_KO[c]]
                             + [f"{d[t]['direct']:.0%} → {d[t]['indirect']:.0%} ({d[t]['pairs']}쌍)" for t in TYPE_KO]
                             + [pp(d["all"]["point"], d["all"]["ci95"]), pp(d["hope_minus_ability"]["point"], d["hope_minus_ability"]["ci95"])])
    fl_rows = [[NAME[m], lab, v["n"], f"{v['command']:.0%}", ", ".join(f"{k} {n}" for k, n in v["pred_dist"].items())]
               for m in ("baseline", MAIN) for lab, v in res["flagged"][m].items()]
    cue_rows = [[r["cue"], f"{r['n']:,}", f"{r['command_share']:.0%}" if r["command_share"] is not None else "", r["top"]] for r in res["train_cues"]]
    jom_rows = [[NAME[m], TYPE_KO[t], FORM_KO[f], v["n"], f"{v['no_ju']:.0%} → {v['no_both']:.0%}", pp(v["point"], v["ci95"])]
                for m in ("baseline", MAIN) for key, v in res["extra_jom_given_no_ju"][m].items() for t, f in [key.split("/")]]
    pol_rows = []
    for m in ("baseline", MAIN):
        for t in TYPE_KO:
            r = [NAME[m], TYPE_KO[t]]
            for c in CONDS:
                x = res["extra_policy"][m].get(f"{t}/indirect/{c}")
                r.append(f"{x['execute']:.0%} / {x['ask']:.0%} / {x['miss']:.0%}" if x else "")
            pol_rows.append(r)
    md = [
        "# 사후 실험 1: 무엇이 간접 요청을 '명령'으로 만들었나 (탐색)", "",
        "Test·전이 세트 1회 평가 뒤에 한 탐색 실험이다. 가설 판정에 쓰지 않고 Test는 읽지 않는다. 전이 세트에서 희망·가능 간접 요청 40쌍이 모두 탐지됐으므로(천장), "
        "쌍 안에서 같게 둔 '좀'과 보조용언 '주-'를 뺀 변형 문장([목록](cue_variants.md))으로 두 모델의 명령 판단이 어떻게 바뀌는지 봤다. "
        "변형 문장의 의도는 원래 쌍의 설계(요청)를 따르며 따로 검수하지 않았다. 학습 데이터와 똑같거나 근접 중복인 변형이 든 쌍은 그 조건에서 뺐다"
        + (" (" + "; ".join(f"{COND_KO[c]}: {', '.join(v)}" for c, v in res["excluded"].items()) + ")" if res["excluded"] else "") + ".", "",
        f"로컬 CPU(fp32)로 다시 추론한 원래 160문장의 예측은 Kaggle(T4, fp16) 예측과 "
        + ", ".join(f"{NAME[r]} {v['argmax_agreement']:.0%} 일치(로짓 최대 차이 {v['max_abs_logit_diff']:.3f})" for r, v in check.items()) + "다.", "",
        "## 조건별 명령 분류율", "",
        "칸은 '명령으로 분류된 비율 (평균 명령 확률, 문장 수)'이다.", "",
        md_table(["모델", "유형", "형태"] + [COND_KO[c] for c in CONDS], rows), "",
        "BERT 세 시드의 명령 분류율 범위:", "",
        md_table(["유형", "형태"] + [COND_KO[c] for c in CONDS], seed_rows), "",
        "## 원래 문장 대비 변화 (같은 문장, 95% 구간)", "",
        md_table(["모델", "유형", "형태"] + [COND_KO[c] for c in CONDS[1:]], ch_rows), "",
        "## 조건별 '직접 − 간접' 하락 폭 (가설 5와 같은 통계량, 탐색)", "",
        md_table(["모델", "조건", "희망 직접 → 간접", "가능 직접 → 간접", "하락 폭 (희망·가능)", "희망 − 가능"], drop_rows), "",
        "'좀' 없음·둘 다 없음은 원래 '좀'이 있던 쌍(희망 12, 가능 8)만 들어간다.", "",
        "## '주-'를 뺐을 때의 예측 분포", "",
        md_table(["모델", "유형", "형태", "예측 (문장 수)"], pred_rows), "",
        "### 끝이 억양에 따라 갈리는 문장 (가능 간접, '주-' 없음)", "",
        md_table(["모델", "끝 표시", "문장 수", "명령 비율", "예측"], fl_rows), "",
        "## 학습 데이터(Train 43,867문장)의 단서별 명령 비율", "",
        md_table(["단서", "문장 수", "명령 비율", "많은 라벨 셋"], cue_rows), "",
        "## 추가 분석 (결과를 본 뒤 더함, 계획 밖)", "",
        "### '주-'가 없을 때 '좀'의 효과 (같은 문장의 '주-' 없음 → 둘 다 없음)", "",
        md_table(["모델", "유형", "형태", "문장 수", "명령 비율", "변화 [95% 구간]"], jom_rows), "",
        "### 보류 정책을 적용하면 (간접 문장, 실행 / 되묻기 / 놓침)", "",
        "실험 4에서 Validation으로 정해 동결한 정책(억양 의존 예측이거나 보정 확률이 임계값보다 낮으면 되묻기)을 그대로 적용했다.", "",
        md_table(["모델", "유형"] + [COND_KO[c] for c in CONDS], pol_rows), "",
    ]
    (OUT / "cue_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    if not args.skip_timing:
        t = timing()
        write_json(RESULTS / "exp4" / "inference_cost.json", t)
        b, m_ = t["baseline"], t[MAIN]
        sz = t["size"]
        env = t["environment"]
        md2 = ["# 실험 4 보충: 추론 비용 (CPU)", "",
               f"작성자 노트북({env['cpu']}, CPU, torch {env['torch']}, 스레드 {env['torch_threads']}개)에서 Validation {env['n']:,}문장(seed {env['seed']})을 "
               f"배치 크기 1로 한 문장씩 처리했다. 다른 {env['warmup']}문장으로 워밍업한 뒤 같은 문장을 {env['repeats']}번 재고, 평균이 가운데인 회차를 표에 적었다. "
               "기준선은 Kiwi 형태소 분석부터 확률까지, BERT는 토큰화부터 로짓까지다. 회차별 평균은 "
               f"기준선 {', '.join(f'{x:.2f}' for x in b['pass_means_ms'])}ms, BERT {', '.join(f'{x:.2f}' for x in m_['pass_means_ms'])}ms다. "
               "노트북의 다른 작업에 따라 실행마다 수십 % 달라질 수 있으므로 자릿수와 두 모델의 배율로 읽는다.", "",
               md_table(["모델", "평균(ms)", "중앙값(ms)", "95백분위(ms)", "초당 문장 수", "파라미터 수", "파일 크기(MB)"],
                        [["기준선(형태소 전체 LR)", f"{b['mean_ms']:.2f}", f"{b['median_ms']:.2f}", f"{b['p95_ms']:.2f}", f"{b['sentences_per_second']:.0f}",
                          f"{sz['baseline']['parameters']:,}", f"{sz['baseline']['file_mb']:.1f} (+ Kiwi 모델 {sz['baseline']['kiwi_model_mb']:.0f})"],
                         ["klue/bert-base (시드 42)", f"{m_['mean_ms']:.2f}", f"{m_['median_ms']:.2f}", f"{m_['p95_ms']:.2f}", f"{m_['sentences_per_second']:.0f}",
                          f"{sz[MAIN]['parameters']:,}", f"{sz[MAIN]['file_mb']:.0f}"]]), "",
               f"기준선의 파라미터 수는 로지스틱 회귀의 가중치(어휘 {sz['baseline']['tfidf_vocabulary']:,}개 × 7클래스 + 절편)다. "
               f"BERT는 기준선보다 문장당 {m_['mean_ms'] / b['mean_ms']:.1f}배 느리다.", ""]
        (RESULTS / "exp4" / "inference_cost.md").write_text("\n".join(md2) + "\n", encoding="utf-8")
        print("\n".join(md2))


if __name__ == "__main__":
    main()
