"""Static figures (matplotlib). Palette: validated reference categorical order;
single-hue sequential ramp for the heatmap; recessive grid and axes."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f2", "#257de0", "#0b3d7a"])

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130,
})


def heatmap(r, path):
    Ev = np.array(r["evasion"])
    fig, ax = plt.subplots(figsize=(1.1 * len(r["defenders"]) + 2.8, 0.45 * len(r["attacks"]) + 1.8))
    im = ax.imshow(Ev, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(r["defenders"])), r["defenders"], rotation=30, ha="right")
    ax.set_yticks(range(len(r["attacks"])), r["attacks"])
    for i in range(Ev.shape[0]):
        for j in range(Ev.shape[1]):
            ax.text(j, i, f"{Ev[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if Ev[i, j] > 0.55 else TEXT)
    ax.set_title("Evasion rate: share of malicious flows classified benign")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def equilibrium(r, path):
    dn = r["defenders"]
    worst = np.array(r["nash"]["worst_case_pure"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    labels = dn + ["Nash mixed strategy"]
    vals = np.r_[worst, r["nash"]["value"]]
    colors = [SERIES[0]] * len(dn) + [SERIES[1]]
    y = np.arange(len(labels))[::-1]
    a1.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals):
        a1.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    a1.set_yticks(y, labels)
    a1.set_xlabel("worst-case defender loss (evasion + w·FPR), lower is better")
    a1.set_title("Pure defences vs randomised (Nash) deployment")
    a1.grid(axis="y", visible=False)
    x = np.arange(len(dn))
    w = 0.38
    a2.bar(x - w / 2, r["nash"]["defender"], w, color=SERIES[1], label="Nash (zero-sum)")
    a2.bar(x + w / 2, r["stackelberg"]["defender"], w, color=SERIES[2], label="Strong Stackelberg")
    a2.set_xticks(x, dn, rotation=30, ha="right")
    a2.set_ylabel("deployment probability")
    a2.set_title("Equilibrium defender strategies")
    a2.legend(frameon=False)
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sweep(r, path):
    eps = r["sweep"]["eps"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (name, ys) in enumerate(r["sweep"]["curves"].items()):
        ax.plot(eps, ys, color=SERIES[i], lw=2, marker="o", ms=5, label=name)
    ax.set_xlabel("L∞ budget ε (fraction of feature range, mutable features only)")
    ax.set_ylabel("evasion rate")
    ax.set_ylim(0, 1)
    ax.set_title("Robustness curves under constrained attacks")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def double_oracle(r, path):
    log = r["double_oracle"]["log"]
    it = np.arange(len(log["attacker_br"]))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(len(log["values"])), log["values"], color=SERIES[0], lw=2, marker="o", ms=5,
            label="restricted-game value")
    ax.plot(it, log["attacker_br"], color=SERIES[1], lw=2, marker="o", ms=5,
            label="attacker best response (upper bound)")
    ax.plot(it, log["defender_br"], color=SERIES[2], lw=2, marker="o", ms=5,
            label="defender best response (lower bound)")
    ax.set_xlabel("double-oracle iteration")
    ax.set_ylabel("defender loss")
    ax.set_xticks(np.arange(len(log["values"])))
    ax.set_title("Double oracle convergence")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fpr_sweep(r, path):
    sw = r["fpr_weight_sweep"]
    w = [e["w"] for e in sw]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(w, [e["best_pure_value"] for e in sw], color=SERIES[0], lw=2, marker="o", ms=5,
            label="best single defence (worst case)")
    ax.plot(w, [e["nash_value"] for e in sw], color=SERIES[1], lw=2, marker="o", ms=5,
            label="Nash randomised deployment")
    for e in sw:
        ax.annotate(e["best_pure"], (e["w"], e["best_pure_value"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7, color=TEXT2)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("w: cost of a false alarm relative to a missed attack")
    ax.set_ylabel("defender worst-case loss")
    ax.set_title("Equilibrium value vs alert-fatigue cost")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all(r, outdir: Path):
    outdir = Path(outdir)
    heatmap(r, outdir / "evasion_heatmap.png")
    equilibrium(r, outdir / "equilibrium.png")
    sweep(r, outdir / "eps_sweep.png")
    double_oracle(r, outdir / "double_oracle.png")
    fpr_sweep(r, outdir / "fpr_weight_sweep.png")
