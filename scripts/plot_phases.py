"""README figure: micro-averaged F1, precision and recall of each phase.

Reads the scores printed at the top of outputs/<phase>/FINAL_REPORT.md, so the figure always
matches the committed reports:  python scripts/plot_phases.py  ->  docs/phases.png
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PHASES = [("baseline", "Baseline\n(one prompt)"), ("iter1", "Iteration 1\nextractor + verifier"),
          ("iter2", "Iteration 2\none agent + tools"), ("iter3", "Iteration 3\n6 specialized checkers"),
          ("final", "Final\nensemble of 1 + 3")]
PAT = re.compile(r"Micro-avg F1: ([0-9.]+)\s+·\s+Precision: (\d+)%\s+·\s+Recall: (\d+)%")
INK, MUTED, GRID, GRAY, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#9a9893", "#2a78d6"


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    f1, p, r = [], [], []
    for key, _ in PHASES:
        m = PAT.search(open(os.path.join(root, "outputs", key, "FINAL_REPORT.md")).read())
        f1.append(float(m.group(1)))
        p.append(int(m.group(2)) / 100)
        r.append(int(m.group(3)) / 100)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = range(len(PHASES))
    colors = [BLUE if k == "final" else GRAY for k, _ in PHASES]
    ax.bar(x, f1, width=0.6, color=colors, edgecolor="white", linewidth=2)
    ax.scatter(x, p, marker="^", s=50, color=INK, zorder=3, label="precision")
    ax.scatter(x, r, marker="v", s=50, color=MUTED, zorder=3, label="recall")
    for i, v in enumerate(f1):
        ax.text(i, v / 2, f"F1\n{v:.3f}", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    ax.set_xticks(list(x), [lab for _, lab in PHASES], fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score vs hand-verified findings", color=MUTED)
    ax.set_title("Micro-averaged F1 over 9 audited repositories (15 hand-verified findings); bars = F1",
                 fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.join(root, "docs"), exist_ok=True)
    fig.savefig(os.path.join(root, "docs", "phases.png"), dpi=160)
    print("F1:", f1)


if __name__ == "__main__":
    main()
