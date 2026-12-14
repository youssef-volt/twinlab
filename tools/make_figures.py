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
    """The detector on one labelled case, and the measured delay for every fault family."""
    with open(os.path.join(RES, "detection.json")) as fh:
        rep = json.load(fh)
    base = detect.Baseline(mean=rep["baseline"]["mean"], std=rep["baseline"]["std"],
                           threshold=rep["baseline"]["threshold"])
    case = bench.Case("bearing friction", "moderate", {"bearing": 1.25})
    frames = tw.Twin(fault=case.fault(rep["settings"]["fault_start_s"]),
                     sensors=tw.Sensors(seed=101)).run(rep["settings"]["duration_s"])
    stat = detect.statistic(detect.features(frames), base)
    t = np.arange(len(stat)) / tw.SENSOR_HZ
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    ax.plot(t, stat, color=VIOLET, lw=1.6)
    ax.axhline(base.threshold, color=RED, ls="--", lw=1.2)
    ax.axvline(rep["settings"]["fault_start_s"], color=AMBER, ls=":", lw=1.4)
    ax.text(rep["settings"]["fault_start_s"] + 0.4, base.threshold * 6.0, "fault injected",
            color=AMBER, fontsize=8)
    ax.text(0.4, base.threshold + 2.0, "threshold %.1f" % base.threshold, color=RED, fontsize=8)
    ax.set_xlabel("cell time (s)")
    ax.set_ylabel("diagnostic statistic")
    ax.set_title("bearing friction, 25% more Coulomb torque", loc="left", fontweight="bold")

    ax = axes[1]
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
        ax.bar(xs, vals, width=width, label=severity,
               color=(TEAL, AMBER, VIOLET)[k])
        for x, v in zip(xs, vals):
            if np.isnan(v):
                ax.text(x, 0.25, "miss", rotation=90, ha="center", fontsize=7, color=RED)
    ax.set_xticks(np.arange(len(families)))
    ax.set_xticklabels([f.replace(" ", "\n") for f in families], fontsize=8)
    ax.set_ylabel("median detection delay (s)")
    ax.set_title("measured on 3 seeds per case", loc="left", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, title="severity", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "detection.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote results/detection.png")


if __name__ == "__main__":
    fig_cycle()
    fig_detection()
