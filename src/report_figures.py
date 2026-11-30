"""Draw the two report figures from saved result files. No model is run and Test is not read.

Figure 1: reliability diagrams before and after temperature scaling (results/final/exp4_test.json).
Figure 2: command-classification rates in post-hoc experiment 1 (results/posthoc/cue_ablation.json).

Writes PNG (for the document) and SVG (for the printed report) to results/figures/.
Run: python -I src/report_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"

MODELS = ("baseline", "full_s42")
NAME = {"baseline": "기준선", "full_s42": "BERT 시드 42"}
# categorical slots 1 and 2 of a validated colour-blind-safe palette (light surface)
COLOR = {"baseline": "#2a78d6", "full_s42": "#eb6834"}
INK, MUTED, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e1", "#9a9893"
MIN_BIN = 20  # reliability bins with fewer sentences are too noisy to plot

plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo",
    "font.size": 9.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "svg.fonttype": "none",
})


def _style(ax) -> None:
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, stem: str) -> None:
    for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def reliability() -> None:
    d = json.loads((RESULTS / "final" / "exp4_test.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, m in zip(axes, MODELS):
        ax.plot([0.25, 1.0], [0.25, 1.0], color=REF, lw=0.8, ls=(0, (3, 3)), zorder=1)
        for key, ls, face, label in (("reliability_before", (0, (4, 2)), "white", "보정 전"),
                                     ("reliability_after", "-", COLOR[m], "보정 뒤")):
            bins = [b for b in d[m][key] if b["n"] >= MIN_BIN]
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], color=COLOR[m], lw=1.6, ls=ls,
                    marker="o", ms=4.5, mfc=face, mec=COLOR[m], mew=1.2, label=label, zorder=3)
        ax.set_title(f"{NAME[m]} (ECE {d[m]['ece_before']:.3f} → {d[m]['ece_after']:.3f})", loc="left",
                     fontsize=10, color=INK)
        ax.set_xlim(0.25, 1.0)
        ax.set_ylim(0.25, 1.0)
        ax.set_xlabel("평균 확신도(구간별)")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("정확도")
    axes[0].text(0.98, 0.29, "대각선 위: 과소확신\n대각선 아래: 과확신", ha="right", va="bottom", fontsize=8.5,
                 color=MUTED, transform=axes[0].transData)
    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig1_reliability")


def cue_ablation() -> None:
    cells = json.loads((RESULTS / "posthoc" / "cue_ablation.json").read_text(encoding="utf-8"))["cells"]
    conds = ("orig", "no_jom", "no_ju", "no_both")
    labels = ("원래 문장", "'좀' 없음", "'주-' 없음", "둘 다 없음")
    shift = {"baseline": -0.06, "full_s42": 0.06}  # dodge so overlapping 100% points stay visible
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, kind, title in zip(axes, ("hope", "ability"), ("희망 표현", "가능 표현")):
        for m in MODELS:
            for form, ls, face, form_ko in (("direct", (0, (4, 2)), "white", "직접"), ("indirect", "-", COLOR[m], "간접")):
                y = [100 * cells[m][f"{kind}/{form}/{c}"]["command"] for c in conds]
                x = [i + shift[m] for i in range(len(conds))]
                ax.plot(x, y, color=COLOR[m], lw=1.6, ls=ls, marker="o", ms=4.5, mfc=face, mec=COLOR[m], mew=1.2,
                        label=f"{NAME[m]} {form_ko}", zorder=3)
                if form == "indirect":  # direct label: the indirect value after removing both cues
                    ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points",
                                va="center", fontsize=9, color=INK,
                                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
        n = [cells["baseline"][f"{kind}/indirect/{c}"]["n"] for c in conds]
        ax.set_xticks(range(len(conds)), [f"{lab}\n({k}문장)" for lab, k in zip(labels, n)])
        ax.set_xlim(-0.4, len(conds) - 0.4)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        _style(ax)
    axes[0].set_ylabel("명령으로 분류한 비율(%)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_cue_ablation")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reliability()
    cue_ablation()
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
