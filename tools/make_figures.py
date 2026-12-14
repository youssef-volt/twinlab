"""Rebuild every figure in the README from the committed results and the twin itself."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twinlab import bench, detect, model as m, telemetry, twin as tw  # noqa: E402

RES = os.path.join(ROOT, "results")
TEAL, AMBER, VIOLET, RED, SLATE = "#0b7285", "#e8590c", "#6741d9", "#c92a2a", "#57606a"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#b6bfc9", "axes.labelcolor": "#0d1117", "axes.titlecolor": "#0d1117",
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6eaee",
    "axes.axisbelow": True,
})


def fig_cycle():
    """One healthy cycle: what the twin produces, and what the model expects."""
    frames = tw.Twin(sensors=tw.Sensors(seed=3)).run(14.0)
    t = np.array([f["t"] for f in frames])
    i1 = np.array([f["i"][0] for f in frames])
    i2 = np.array([f["i"][1] for f in frames])
    m1 = np.array([f["i_model"][0] for f in frames])
    m2 = np.array([f["i_model"][1] for f in frames])
    tool = np.array([f["tool"] for f in frames])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    ax.plot(t, i1, color=TEAL, lw=1.5, label="joint 1 measured")
    ax.plot(t, m1, color=TEAL, lw=1.0, ls="--", alpha=0.8, label="joint 1, twin model")
    ax.plot(t, i2, color=AMBER, lw=1.5, label="joint 2 measured")
    ax.plot(t, m2, color=AMBER, lw=1.0, ls="--", alpha=0.8, label="joint 2, twin model")
    for f in frames:
        if f["cycle_s"] and f["phase"] == "wait":
            ax.axvline(f["t"], color="#d6dde4", lw=0.8)
    ax.set_xlabel("cell time (s)")
    ax.set_ylabel("motor current (A)")
    ax.set_title("three cycles of the same cell", loc="left", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")

    ax = axes[1]
    ax.plot(tool[:, 0], tool[:, 1], color=VIOLET, lw=1.2, alpha=0.9)
    ax.axhline(0.0, color="#b6bfc9", lw=1.0)
    ax.axvline(m.PICK_X, color=TEAL, ls=":", lw=1.2)
    ax.axvline(m.BIN_X, color=AMBER, ls=":", lw=1.2)
    ax.text(m.PICK_X, 0.02, " pick window", color=TEAL, fontsize=8, va="bottom")
    ax.text(m.BIN_X, 0.02, " bin", color=AMBER, fontsize=8, va="bottom")
    ax.set_xlabel("x along the belt (m)")
    ax.set_ylabel("z above the belt (m)")
    ax.set_title("the tool path the twin produces", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "cycle.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote results/cycle.png")


def fig_detection():
    """Detection: delay per family and severity, and the delay against false-alarm tradeoff."""
    with open(os.path.join(RES, "detection.json")) as fh:
        rep = json.load(fh)
    with open(os.path.join(RES, "curve.json")) as fh:
        curve = json.load(fh)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.0, 1.0]})

    ax = axes[0]
    families = []
    for c in rep["cases"]:
        if c["family"] not in families:
            families.append(c["family"])
    width = 0.26
    for k, severity in enumerate(("mild", "moderate", "severe")):
        vals = []
        for fam in families:
            row = next(c for c in rep["cases"] if c["family"] == fam and c["severity"] == severity)
            vals.append(np.nan if row["median_delay_s"] is None else row["median_delay_s"])
        xs = np.arange(len(families)) + (k - 1) * width
        ax.bar(xs, vals, width=width, label=severity, color=(TEAL, AMBER, VIOLET)[k])
        for x, v in zip(xs, vals):
            if np.isnan(v):
                ax.text(x, 0.12, "miss", rotation=90, ha="center", fontsize=7, color=RED)
    ax.set_xticks(np.arange(len(families)))
    ax.set_xticklabels([f.replace(" ", "\n") for f in families], fontsize=8)
    ax.set_ylabel("median detection delay (s)")
    ax.set_title("20 seeds per case, threshold calibrated on healthy runs only",
                 loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False, title="severity", title_fontsize=8)

    ax = axes[1]
    th = [r["threshold"] for r in curve["rows"]]
    caught = [100 * r["detection_rate"] for r in curve["rows"]]
    far = [r["false_alarms_per_min"] for r in curve["rows"]]
    ax.plot(th, caught, "o-", color=TEAL, lw=2.0, label="cases caught (%)")
    ax.set_xlabel("alarm threshold")
    ax.set_ylabel("cases caught (%)", color=TEAL)
    ax.tick_params(axis="y", colors=TEAL)
    ax.set_ylim(50, 105)
    ax2 = ax.twinx()
    ax2.plot(th, [max(v, 0.01) for v in far], "s--", color=RED, lw=1.6,
             label="false alarms per minute")
    ax2.set_ylabel("false alarms per minute (log)", color=RED)
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", colors=RED)
    ax.axvline(curve["shipped_threshold"], color=SLATE, ls=":", lw=1.3)
    ax.text(curve["shipped_threshold"] + 0.1, 56, "shipped %.1f" % curve["shipped_threshold"],
            color=SLATE, fontsize=8)
    ax.set_title("the same detector as a tradeoff", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "detection.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote results/detection.png")


def fig_isolation():
    """Confusion matrix of the isolation step on held-out seeds."""
    with open(os.path.join(RES, "isolation.json")) as fh:
        rep = json.load(fh)
    labels = [c for c in rep["classes"] if c != "unnamed"]
    classes = labels + (["unnamed"] if any(rep["matrix"][a].get("unnamed") for a in labels) else [])
    rows = [[rep["matrix"][a].get(b, 0) for b in classes] for a in labels]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    grid = np.array(rows, dtype=float)
    im = ax.imshow(grid, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(classes)):
            ax.text(j, i, "%d" % grid[i, j], ha="center", va="center", fontsize=9,
                    color="white" if grid[i, j] > grid.max() * 0.6 else "#0d1117")
    ax.set_xlabel("predicted family")
    ax.set_ylabel("true family")
    ax.set_title("isolation: %d held-out runs, accuracy %.0f%%"
                 % (rep["test_runs"], 100 * rep["accuracy"]), loc="left", fontweight="bold",
                 fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="runs")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "isolation.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote results/isolation.png")


if __name__ == "__main__":
    fig_cycle()
    fig_detection()
    fig_isolation()
