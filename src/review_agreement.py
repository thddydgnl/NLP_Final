"""Transfer set: import the reviewer's blind labels and measure agreement with the author's gold labels.

Usage:
  python -I src/review_agreement.py --import <returned workbook>   # once: copies ids, labels and memos
  python -I src/review_agreement.py                                # recompute from the anonymized CSV

The returned workbook stays outside the repository because it holds the reviewer's name; only item ids,
labels and memos are copied to data/transfer/reviewer_labels.csv. The sheet rows are mapped back to item
ids with data/transfer/reviewer_key.csv, and every sentence must match transfer_set.csv.

Rules (docs/preregistration.md, change table): the author's labels stay the gold labels. Agreement is
reported as 4-class Cohen's kappa and the 2-class (request vs. not) agreement rate. A pair holding any
sentence whose two labels differ is left out of the main analysis of experiment 5 and kept in the
inclusive analysis. Hypothesis 5c is not judged if hope or ability keeps fewer than 15 pairs.
The reviewer's '판단 불가' option corresponds to the author's '문맥 의존' (both: needs context).
Outputs: data/transfer/reviewer_labels.csv, results/transfer/review_items.csv,
         results/transfer/review_agreement.{json,md}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, TRANSFER, fingerprint, md_table, write_json  # noqa: E402

OUT = RESULTS / "transfer"
LABELS_CSV = TRANSFER / "reviewer_labels.csv"
SCALE = ["요청", "질문", "진술", "판단 불가"]
TO_SCALE = {"명령": "요청", "질문": "질문", "진술": "진술", "문맥 의존": "판단 불가"}
AUTHOR_SHOW = {"요청": "요청", "질문": "질문", "진술": "진술", "판단 불가": "문맥 의존"}
PAIR_TYPES = ["hope", "ability", "hint"]
MAIN_TYPES = ["hope", "ability"]
MIN_PAIRS_5C = 15
N_BOOT = 10_000
TYPE_KO = {"hope": "희망", "ability": "가능", "hint": "암시",
           "control_statement": "통제(진술)", "control_question": "통제(질문)"}
FORM_KO = {"direct": "직접", "indirect": "간접", "control": "통제"}


def import_workbook(path: Path, items: pd.DataFrame) -> pd.DataFrame:
    from openpyxl import load_workbook

    ws = load_workbook(path)["라벨링"]
    header = [ws.cell(3, c).value for c in range(1, 5)]
    assert header == ["번호", "문장", "라벨", "메모 (선택)"], header
    key = pd.read_csv(TRANSFER / "reviewer_key.csv").set_index("번호")["item_id"]
    text = items.set_index("item_id")["text"]
    rows = []
    for r in range(5, 5 + len(key)):
        no, sent, label, memo = (ws.cell(r, c).value for c in range(1, 5))
        assert no == r - 4, f"row {r}: number {no}"
        item = key[no]
        assert sent == text[item], f"row {r}: sentence differs from {item}"
        label = (label or "").strip()
        assert label in SCALE, f"row {r}: label {label!r}"
        rows.append({"item_id": item, "reviewer_label": label, "reviewer_memo": (memo or "").strip()})
    extra = [c.coordinate for row in ws.iter_rows(min_row=5 + len(key)) for c in row if c.value not in (None, "")]
    assert not extra, f"cells below the last item: {extra}"
    out = pd.DataFrame(rows).sort_values("item_id")
    out.to_csv(LABELS_CSV, index=False)
    print(f"{len(out)} labels -> {LABELS_CSV.relative_to(TRANSFER.parents[1])}")
    return out


def kappa(a: np.ndarray, b: np.ndarray, k: int) -> float:
    cm = np.zeros((k, k))
    np.add.at(cm, (a, b), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(1) @ cm.sum(0)) / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def boot_ci(a: np.ndarray, b: np.ndarray, k: int) -> list[float]:
    rng = np.random.default_rng(SEED)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(a), len(a))
        vals[i] = kappa(a[idx], b[idx], k)
    vals = vals[~np.isnan(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="workbook", type=Path, help="returned reviewer workbook (outside the repo)")
    args = ap.parse_args()

    items = pd.read_csv(TRANSFER / "transfer_set.csv")
    rev = import_workbook(args.workbook, items) if args.workbook else pd.read_csv(LABELS_CSV, keep_default_na=False)
    d = items.merge(rev, on="item_id", how="left", validate="one_to_one")
    assert d["reviewer_label"].isin(SCALE).all() and len(d) == 160
    d["author_label"] = d["gold_intent"].map(TO_SCALE)
    d["agree"] = d["author_label"] == d["reviewer_label"]

    ai = d["author_label"].map(SCALE.index).to_numpy()
    ri = d["reviewer_label"].map(SCALE.index).to_numpy()
    a2, r2 = (ai == 0).astype(int), (ri == 0).astype(int)
    cm = pd.crosstab(d["author_label"], d["reviewer_label"]).reindex(index=SCALE, columns=SCALE, fill_value=0)

    pair_ok = d[d["type"].isin(PAIR_TYPES)].groupby("pair_id")["agree"].all()
    d["pair_in_main"] = d["pair_id"].map(pair_ok).where(d["type"].isin(MAIN_TYPES), False).astype(bool)
    pairs = []
    for t in PAIR_TYPES:
        ids = d.loc[d["type"] == t, "pair_id"].unique()
        kept = int(pair_ok[ids].sum())
        pairs.append({"type": t, "pairs": len(ids), "excluded": len(ids) - kept, "kept": kept})
    kept = {p["type"]: p["kept"] for p in pairs}
    judge_5c = all(kept[t] >= MIN_PAIRS_5C for t in MAIN_TYPES)

    by_type = []
    for (t, f), g in d.groupby(["type", "form"], sort=False):
        by_type.append({"type": t, "form": f, "n": len(g), "agree": int(g["agree"].sum()),
                        "reviewer_counts": {s: int((g["reviewer_label"] == s).sum()) for s in SCALE}})
    hint_ind = d[(d["type"] == "hint") & (d["form"] == "indirect")]
    hint_counts = {s: int((hint_ind["reviewer_label"] == s).sum()) for s in SCALE}
    memo = d[d["reviewer_memo"] != ""]
    ctrl_memo = memo[memo["form"] == "control"]
    rising = ctrl_memo[ctrl_memo["reviewer_memo"].str.contains("끝을 올려")]
    maybe_req = ctrl_memo[ctrl_memo["reviewer_memo"].str.contains("달라는|바라는")]

    res = {
        "n_items": len(d),
        "labels_fingerprint": fingerprint(rev.sort_values("item_id")[["item_id", "reviewer_label"]].values.tolist()),
        "scale": SCALE, "author_to_scale": TO_SCALE,
        "confusion_author_rows": cm.values.tolist(),
        "four_class": {"agreement": float(d["agree"].mean()), "kappa": kappa(ai, ri, 4), "kappa_ci95_bootstrap": boot_ci(ai, ri, 4)},
        "request_vs_not": {"agreement": float((a2 == r2).mean()), "kappa": kappa(a2, r2, 2), "kappa_ci95_bootstrap": boot_ci(a2, r2, 2)},
        "by_type_form": by_type,
        "pairs": pairs, "hypothesis_5c_judged": judge_5c, "min_pairs_5c": MIN_PAIRS_5C,
        "disagreements": d.loc[~d["agree"], ["item_id", "author_label", "reviewer_label"]].to_dict("records"),
        "hint_indirect_reviewer_counts": hint_counts,
        "control_memo_items": ctrl_memo["item_id"].tolist(),
        "control_rising_intonation_memo_items": rising["item_id"].tolist(),
        "control_possible_request_memo_items": maybe_req["item_id"].tolist(),
        "n_memos": len(memo),
        "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "sentence"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "review_agreement.json", res)
    d[["item_id", "pair_id", "type", "form", "author_label", "reviewer_label", "agree", "pair_in_main"]].to_csv(
        OUT / "review_items.csv", index=False)

    f4, f2 = res["four_class"], res["request_vs_not"]
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"  # noqa: E731
    md = [
        "# 전이 세트 검수 결과", "",
        "검수자 1명이 정답 없이 순서를 섞은 시트(`src/make_reviewer_sheet.py`)로 160문장에 라벨을 붙였다. "
        "회수한 파일은 검수자 이름이 들어 있어 저장소 밖에 두고, 문장 ID·라벨·메모만 "
        "`data/transfer/reviewer_labels.csv`로 옮겼다. 시트의 문장 160개는 모두 `transfer_set.csv`와 같았다. "
        "검수자의 '판단 불가'는 작성자의 '문맥 의존'(문장만으로 정할 수 없음)에 대응시켰다.", "",
        "## 일치도", "",
        md_table(["기준", "일치율", "Cohen's κ", "κ의 95% 구간(참고)"],
                 [["4분류(요청·질문·진술·판단 불가)", f"{f4['agreement']:.1%}", f"{f4['kappa']:.3f}", ci(f4["kappa_ci95_bootstrap"])],
                  ["요청 여부(요청 대 나머지)", f"{f2['agreement']:.1%}", f"{f2['kappa']:.3f}", ci(f2["kappa_ci95_bootstrap"])]]), "",
        f"구간은 문장 단위 부트스트랩({N_BOOT:,}회, seed {SEED})이며 사전 등록에 없던 참고치다.", "",
        "작성자(행)와 검수자(열)의 라벨:", "",
        md_table(["작성자 \\ 검수자"] + SCALE, [[AUTHOR_SHOW[s]] + [int(v) for v in cm.loc[s]] for s in SCALE]), "",
        "## 유형별 일치", "",
        md_table(["유형", "형태", "문장 수", "일치", "검수자 라벨 (요청 / 질문 / 진술 / 판단 불가)"],
                 [[TYPE_KO[r["type"]], FORM_KO[r["form"]], r["n"], r["agree"], " / ".join(str(r["reviewer_counts"][s]) for s in SCALE)]
                  for r in by_type]), "",
        f"불일치 {int((~d['agree']).sum())}문장은 모두 암시 간접 문장이다. 작성자는 20문장 모두 '문맥 의존'으로 두었고, "
        f"검수자의 라벨은 요청 {hint_counts['요청']}문장, 진술 {hint_counts['진술']}문장, 판단 불가 {hint_counts['판단 불가']}문장이다. "
        "희망·가능의 직접·간접 80문장, 암시 직접 20문장, 통제 40문장은 모두 일치했다.", "",
        "## 실험 5에 적용하는 규칙 (사전 등록)", "",
        md_table(["유형", "쌍", "불일치로 제외", "주 분석에 남는 쌍"],
                 [[TYPE_KO[p["type"]], p["pairs"], p["excluded"], p["kept"]] for p in pairs]), "",
        "- 주 분석(희망·가능 40쌍)에서 빠지는 쌍은 없다. 따라서 주 분석과 포함 분석의 결과가 같다.",
        f"- 가설 5c: 희망 {kept['hope']}쌍, 가능 {kept['ability']}쌍으로 둘 다 {MIN_PAIRS_5C}쌍 이상이므로 "
        + ("판정한다." if judge_5c else "판정하지 않는다."),
        "- 암시 유형은 처음부터 주 분석에 넣지 않는다. 명령·보류 비율은 20문장 전체와 검수자 라벨별로 함께 보고한다.",
        "- 정답은 작성자 라벨 그대로 둔다.", "",
        "## 해석할 때 주의할 점", "",
        "- 검수 시트의 제목과 안내는 문장을 'AI 비서에게 한 말'로 소개했다. 이 맥락이 암시 문장을 요청으로 읽게 했을 수 있다. "
        f"검수자는 암시 간접 문장 20개 가운데 {hint_counts['요청']}개를 요청으로 봤지만, 3i4K 주석 지침은 요구를 짐작할 수 있는 "
        "감정·상태 서술도 '서술'로 분류하도록 권한다. 따라서 모델이 암시를 진술로 분류하면 지침과는 맞고 이 검수자의 해석과는 다르다. "
        "검수자가 1명이므로 사람들의 일반적인 해석으로 넓히지 않는다.",
        f"- 검수자는 통제 진술 {len(rising)}문장({', '.join(rising['item_id'])})에 '끝을 올려 말하면 질문으로도 읽힌다'고, "
        f"{len(maybe_req)}문장({', '.join(maybe_req['item_id'])})에는 요청일 수도 있다고 메모했다(모두 라벨은 진술). "
        "앞의 것은 3i4K의 억양 의존 클래스에 해당하는 현상이므로, 실험 5에서 메모가 달린 통제 문장 "
        f"{len(ctrl_memo)}개의 예측을 따로 적는다.", "",
        f"## 검수자 메모 ({len(memo)}건)", "",
        md_table(["문장 ID", "유형", "문장", "작성자", "검수자", "메모"],
                 [[r.item_id, TYPE_KO[r.type] if r.form == "control" else f"{TYPE_KO[r.type]}·{FORM_KO[r.form]}",
                   r.text, AUTHOR_SHOW[r.author_label], r.reviewer_label, r.reviewer_memo]
                  for r in memo.itertuples()]), "",
    ]
    (OUT / "review_agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:18]))


if __name__ == "__main__":
    main()
