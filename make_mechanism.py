"""Draw the three-positive, eight-point PR integration example."""

import matplotlib

from analysis_paths import analysis_paths

matplotlib.use("Agg")
import matplotlib.pyplot as plt

inputs, outputs = analysis_paths()
D = outputs / "figures"
D.mkdir(parents=True, exist_ok=True)
D.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
blue = "#236480"
orange = "#ba4b2c"
gray = "#b9bec2"
f, (a, b) = plt.subplots(
    1,
    2,
    figsize=(7, 2.35),
    gridspec_kw={"width_ratios": [1.12, 1]},
    layout="constrained",
)
a.set_xlim(0.4, 8.6)
a.set_ylim(-0.8, 1.55)
a.axis("off")
a.set_title("(a) Points ordered by decreasing score", loc="left", fontsize=10, pad=8)
for k in range(1, 9):
    a.scatter(k, 0.65, s=160, color=blue if k <= 3 else gray, marker="o", zorder=3)
    a.text(
        k,
        0.65,
        "A" if k <= 3 else "N",
        color="white" if k <= 3 else "#333333",
        ha="center",
        va="center",
        fontsize=8,
    )
    a.text(k, 1.02, str(k), ha="center", fontsize=9)
    if k in [1, 8]:
        a.annotate(
            "",
            xy=(k, 0.43),
            xytext=(k, -0.04),
            arrowprops={"arrowstyle": "->", "color": orange, "lw": 1.5},
        )
a.text(
    4.5,
    -0.29,
    "Sampled prediction counts: 1 and 8",
    ha="center",
    color=orange,
    fontsize=9,
)
a.plot([1, 1, 3, 3], [1.25, 1.35, 1.35, 1.25], color=blue)
a.text(2, 1.43, "Active ranks", ha="center", color=blue, fontsize=9)
a.text(4.5, -0.65, "A = anomaly     N = normal", ha="center", fontsize=9)
b.set_title(
    "(b) Precision used for each recall increment", loc="left", fontsize=10, pad=8
)
b.fill_between([1 / 3, 1], [3 / 8, 3 / 8], [1, 1], color=orange, alpha=0.13)
b.plot([0, 1], [1, 1], color=blue, lw=2, label="Exact: area 1")
b.plot(
    [0, 1 / 3, 1 / 3, 1],
    [1, 1, 3 / 8, 3 / 8],
    color=orange,
    lw=1.8,
    ls="--",
    label="Sampled: area 7/12",
)
b.scatter([1 / 3, 2 / 3, 1], [1, 1, 1], color=blue, s=20, zorder=5)
b.scatter([1 / 3, 1], [1, 3 / 8], facecolors="none", edgecolors=orange, s=55, zorder=6)
b.text(0.66, 0.68, "Missed area", color=orange, ha="center", fontsize=9)
b.set(xlim=(0, 1.02), ylim=(0, 1.12), xlabel="Recall", ylabel="Precision")
b.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
b.set_yticks([0, 3 / 8, 1], ["0", "3/8", "1"])
b.legend(loc="lower left", frameon=False, fontsize=8)
f.savefig(D / "mechanism.pdf")
f.savefig(D / "mechanism.png", dpi=180)
plt.close(f)
