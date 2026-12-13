"""Draw the three camera-ready figures from the repository's compact records."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#165c7a"
ORANGE = "#ad4221"


def _save(fig, destination, name):
    fig.savefig(destination / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(destination / (name + ".png"), dpi=176)
    plt.close(fig)


def _mechanism(destination):
    fig = plt.figure(figsize=(6.88, 2.13))
    a, b = fig.add_axes([0.004, 0.012, 0.473, 0.965]), fig.add_axes(
        [0.588, 0.245, 0.393, 0.582]
    )
    fig.text(0.012, 0.909, "(a) Points ordered by decreasing score", fontsize=10)
    fig.text(0.51, 0.909, "(b) Precision at each gain in recall", fontsize=10)
    a.set_xlim(0.42, 8.58)
    a.set_ylim(-0.9, 1.93)
    a.axis("off")
    for k in range(1, 9):
        a.scatter(k, 0.53, s=209, color=BLUE if k <= 3 else "#d1d6da", zorder=3)
        a.text(
            k,
            0.53,
            "A" if k <= 3 else "N",
            color="white" if k <= 3 else "#202c38",
            ha="center",
            va="center",
            fontsize=9.4,
        )
        a.text(k, 1.0, str(k), ha="center", va="center", fontsize=9.2)
        if k in (1, 8):
            a.annotate(
                "",
                xy=(k, 0.355),
                xytext=(k, -0.225),
                arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.45},
            )
    a.text(
        4.5, -0.34, "Sampled at ranks 1 and 8", ha="center", color=ORANGE, fontsize=9.35
    )
    a.plot([1, 1, 3, 3], [1.16, 1.245, 1.245, 1.16], color=BLUE, lw=1.25)
    a.text(2, 1.33, "One event", ha="center", color=BLUE, fontsize=9.25)
    a.text(4.5, -0.75, "A = anomaly     N = normal", ha="center", fontsize=9.35)
    b.fill_between([1 / 3, 1], [3 / 8, 3 / 8], [1, 1], color=ORANGE, alpha=0.135)
    b.plot([0, 1], [1, 1], color=BLUE, lw=2.1, label="Exact area = 1")
    b.plot(
        [0, 1 / 3, 1 / 3, 1],
        [1, 1, 3 / 8, 3 / 8],
        color=ORANGE,
        lw=1.55,
        ls="--",
        label="Sampled area = 7/12",
    )
    b.scatter([1 / 3, 2 / 3, 1], [1, 1, 1], color=BLUE, s=19, zorder=5)
    b.scatter(
        [1 / 3, 1], [1, 3 / 8], facecolors="none", edgecolors=ORANGE, s=52, zorder=6
    )
    b.text(
        0.665,
        0.685,
        "Missed area",
        color=ORANGE,
        ha="center",
        va="center",
        fontsize=9.6,
    )
    b.set(xlim=(0, 1.036), ylim=(0, 1.10), xlabel="Recall", ylabel="Precision")
    b.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
    b.set_yticks([0, 3 / 8, 1], ["0", "3/8", "1"])
    b.legend(
        loc="lower left",
        borderaxespad=0.08,
        labelspacing=0.19,
        borderpad=0.17,
        frameon=False,
        fontsize=9.2,
    )
    _save(fig, destination, "mechanism")


def _failure(cached, destination):
    data = pd.DataFrame(json.loads((cached / "append_control.json").read_text()))
    assert np.allclose(data.exact, 1)
    assert data.groupby("n").k250.std().max() < 1e-12
    v = data[data.buffer == 0].sort_values("n")
    fig, a = plt.subplots(figsize=(3.29, 2.03))
    fig.subplots_adjust(left=0.19, right=0.89, bottom=0.285, top=0.958)
    a.plot(v.n, v.exact, "-o", color=BLUE, label="Every distinct score", lw=1.6, ms=5)
    a.plot(v.n, v.k250, "--s", color=ORANGE, label="250 uniform ranks", lw=1.5, ms=4.7)
    a.set_xscale("log")
    a.set_xticks(v.n, ["1,000", "10,000", "100,000"])
    a.minorticks_off()
    a.set_ylim(0, 1.10)
    a.set_xlabel("Number of observations")
    a.set_ylabel("VUS-PR")
    a.legend(
        loc="lower left",
        borderaxespad=0.11,
        frameon=False,
        handlelength=1.5,
        fontsize=9.2,
    )
    a.grid(axis="y", alpha=0.18)
    _save(fig, destination, "failure")


def _errors(cached, destination):
    d = pd.read_csv(cached / "cohort_completed.csv")
    assert len(d) == 1400 and d.file.nunique() == 350
    io = d[(d.file.str.startswith("260_")) & (d.model == "Sub_PCA")].iloc[0]
    yh = d[d.file.str.startswith("723_")].set_index("model")
    assert yh.exact_pr.idxmax() == "LOF" and yh.k250_pr.idxmax() == "Sub_HBOS"
    fig = plt.figure(figsize=(6.88, 2.48))
    a = fig.add_axes([0.104, 0.207, 0.334, 0.629])
    b = fig.add_axes([0.537, 0.207, 0.445, 0.629])
    fig.text(0.005, 0.926, "(a) Four detectors on 350 series", fontsize=10)
    fig.text(0.514, 0.926, "(b) Which detector wins on YAHOO 723?", fontsize=10)
    a.plot([0, 1], [0, 1], color="#60717e", lw=0.85)
    a.scatter(
        d.exact_pr,
        d.k250_pr,
        s=8.3,
        alpha=0.34,
        color=BLUE,
        edgecolors="none",
        rasterized=False,
    )
    a.scatter([io.exact_pr], [io.k250_pr], s=31, color=ORANGE, zorder=5)
    a.annotate(
        "IOPS 260\nSub-PCA",
        (io.exact_pr, io.k250_pr),
        xytext=(0.49, 0.057),
        arrowprops={"arrowstyle": "-", "color": ORANGE},
        fontsize=9.2,
    )
    a.set(
        xlim=(-0.025, 1.025),
        ylim=(-0.025, 1.025),
        xlabel="Exact VUS-PR",
        ylabel="Sampled VUS-PR",
    )
    for axis in (a.xaxis, a.yaxis):
        axis.set_ticks([0, 0.25, 0.50, 0.75, 1])
        axis.set_ticklabels(["0", ".25", ".50", ".75", "1"])
    b.set_xlim(-0.76, 1.76)
    b.set_ylim(0.636, 1.045)
    b.axis("off")
    for x, label in [(0, "250 ranks"), (1, "All scores")]:
        b.plot([x, x], [0.650, 1.031], color="#a3acb4", lw=0.8, zorder=0)
        b.text(x, 0.60, label, ha="center", va="top", fontsize=9.65)
    for m, label, color, style in [
        ("Sub_HBOS", "Sub-HBOS", ORANGE, "--s"),
        ("LOF", "LOF", BLUE, "-o"),
    ]:
        l, r = yh.loc[m, ["k250_pr", "exact_pr"]]
        b.plot([0, 1], [l, r], style, ms=5.4, lw=1.8, color=color, zorder=2)
        for x, y, align in [(-0.073, l, "right"), (1.073, r, "left")]:
            b.text(
                x,
                y,
                f"{label}\n{y:.3f}",
                color=color,
                ha=align,
                va="center",
                fontsize=9.45,
            )
    _save(fig, destination, "errors")


def draw_figures(cached, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(
        {
            "font.size": 9.6,
            "axes.titlesize": 10.1,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#58636e",
            "text.color": "#202c38",
            "axes.labelcolor": "#202c38",
            "axes.linewidth": 0.75,
        }
    ):
        _mechanism(destination)
        _failure(cached, destination)
        _errors(cached, destination)
