"""Counts behind the transfer-set design (official Train only, label counts in full).

Usage:  python -I src/eda_request_forms.py

Every count below has its exact definition printed next to it, so the numbers
quoted in the proposal and docs/transfer_set*.md can be reproduced.
  1. hope frame     : sentences matching the regex '면 좋겠'; with auxiliary 주다:
                      '(줬|주었|주셨|주시|주)(으)?면 좋겠'
  2. ability frame  : sentences containing the string '줄 수 있'; and sentences ending in '줄래(요)'
  3. auxiliary 주-  : Kiwi tokens 주/VX; 'spaced' when the character before the token is a space
  4. -네(요)        : sentences whose last ending (EF or EC, Kiwi) is 네 or 네요
  5. polite endings : sentences ending in 요, 니다, 니까 or 시오 (해요체·하십시오체)
Writes results/eda/request_forms.json and results/eda/request_forms.md.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL_KO, RAW, RESULTS, md_table, normalize_text, read_3i4k_txt, write_json  # noqa: E402

HOPE = r"면 좋겠"
HOPE_JUDA = r"(줬|주었|주셨|주시|주)(으)?면 좋겠"
ABILITY = r"줄 수 있"
ABILITY_RAE = r"줄래(요)?$"
POLITE_END = r"(요|니다|니까|시오)$"


def dist(labels) -> dict:
    c = Counter(labels)
    return {LABEL_KO[k]: v for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


def fmt(d: dict) -> str:
    return ", ".join(f"{k} {v:,}" for k, v in d.items())


def main() -> None:
    from kiwipiepy import Kiwi

    rows = [(l, normalize_text(t)) for l, t in read_3i4k_txt(RAW / "github" / "fci_train_val.txt")]
    n = len(rows)
    out: dict = {"n_official_train": n}

    for key, pat in (("hope", HOPE), ("hope_with_juda", HOPE_JUDA), ("ability", ABILITY), ("ability_rae", ABILITY_RAE)):
        hit = [l for l, t in rows if re.search(pat, t)]
        out[key] = {"regex": pat, "n": len(hit), "labels": dist(hit)}

    polite = [l for l, t in rows if re.search(POLITE_END, t)]
    out["polite_endings"] = {"regex": POLITE_END, "n": len(polite), "share": round(len(polite) / n, 4), "labels": dist(polite)}

    kiwi = Kiwi()
    attached = spaced = 0
    sent_att = sent_sp = 0
    ne = {"네": [], "네요": []}
    for (l, t), toks in zip(rows, kiwi.tokenize([t for _, t in rows])):
        a = s = 0
        for tk in toks:
            if tk.form == "주" and tk.tag == "VX":
                if tk.start > 0 and t[tk.start - 1] == " ":
                    s += 1
                else:
                    a += 1
        attached, spaced = attached + a, spaced + s
        sent_att += a > 0
        sent_sp += s > 0
        ends = [tk for tk in toks if tk.tag in ("EF", "EC")]
        if ends and ends[-1].form in ne:
            ne[ends[-1].form].append(l)
    out["aux_ju"] = {"definition": "Kiwi 주/VX; spaced if preceded by a space", "tokens_attached": attached,
                     "tokens_spaced": spaced, "attached_share": round(attached / (attached + spaced), 4),
                     "sentences_with_attached": sent_att, "sentences_with_spaced": sent_sp}
    out["ne_endings"] = {f: {"n": len(v), "statement_share": round(sum(x == 1 for x in v) / len(v), 4), "labels": dist(v)}
                         for f, v in ne.items()}
    write_json(RESULTS / "eda" / "request_forms.json", out)

    rows_md = [
        ["희망 '-면 좋겠-'", f"`{HOPE}`", f"{out['hope']['n']:,}", fmt(out["hope"]["labels"])],
        ["그중 보조용언 '주다'", f"`{HOPE_JUDA}`", f"{out['hope_with_juda']['n']:,}", fmt(out["hope_with_juda"]["labels"])],
        ["가능 '줄 수 있'", f"`{ABILITY}`", f"{out['ability']['n']:,}", fmt(out["ability"]["labels"])],
        ["가능 '줄래(요)'로 끝남", f"`{ABILITY_RAE}`", f"{out['ability_rae']['n']:,}", fmt(out["ability_rae"]["labels"])],
        ["해요체·하십시오체 끝", f"`{POLITE_END}`", f"{out['polite_endings']['n']:,} ({out['polite_endings']['share']:.1%})",
         fmt(out["polite_endings"]["labels"])],
    ] + [[f"마지막 어미 '-{f}'", "Kiwi EF·EC 가운데 마지막", f"{v['n']:,}", fmt(v["labels"])] for f, v in out["ne_endings"].items()]
    a = out["aux_ju"]
    md = [
        "# 요청 표현 집계 (공식 Train)", "",
        f"공식 Train {n:,}문장에서 셌다. 정의는 표의 정규식과 같고, 클래스별 문장 수를 모두 적는다.", "",
        md_table(["표현", "정의", "문장 수", "클래스별 문장 수"], rows_md), "",
        f"보조용언 '주-'(Kiwi 태그 VX): 붙여 쓴 토큰 {a['tokens_attached']:,}, 띄어 쓴 토큰 {a['tokens_spaced']:,} "
        f"(붙여 씀 {a['attached_share']:.1%}). 붙여 쓴 '주-'가 있는 문장 {a['sentences_with_attached']:,}, "
        f"띄어 쓴 '주-'가 있는 문장 {a['sentences_with_spaced']:,}.", "",
        "'-네', '-네요'로 끝나는 문장 가운데 진술의 비율: "
        + ", ".join(f"-{f} {v['statement_share']:.1%}" for f, v in out["ne_endings"].items()) + ".",
    ]
    (RESULTS / "eda" / "request_forms.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
