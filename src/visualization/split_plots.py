"""Figures for the geographic partitioning."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .data_diagnostics import savefig

PART_COLORS = {"train": "#4c78a8", "val": "#f58518", "test": "#e45756", "unassigned": "#dddddd"}


def plot_dependence(dep: pd.DataFrame, stem, block_m: float, gap_m: float) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, scope in zip(axs, ["crops_vector", "all_classes"]):
        d = dep[dep.scope == scope]
        for sid, g in d.groupby("instance"):
            ax.plot(g.lag_m, g.p_same, marker="o", ms=3, lw=1, label=sid)
        ax.axhline(d.baseline_random.mean(), color="k", ls=":", lw=1, label="random pairs")
        ax.axvline(gap_m, color="grey", ls="--", lw=1)
        ax.axvline(block_m, color="grey", ls="-.", lw=1)
        ax.text(gap_m, 0.02, " partition gap", rotation=90, va="bottom", fontsize=8, color="grey")
        ax.text(block_m, 0.02, " block size", rotation=90, va="bottom", fontsize=8, color="grey")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Distance between labelled pixels (m)")
        ax.set_ylabel("P(same class)")
        ax.set_title({"crops_vector": "Crop classes (1-4)", "all_classes": "All classes"}[scope])
    axs[1].legend(fontsize=7, loc="upper right")
    savefig(fig, stem)


def plot_split_map(blocks, aoi, stem) -> None:
    fig, ax = plt.subplots(figsize=(7, 11), layout="constrained")
    for p, c in PART_COLORS.items():
        sub = blocks[blocks.partition == p]
        if len(sub):
            sub.plot(ax=ax, color=c, edgecolor="white", linewidth=0.3)
    aoi.boundary.plot(ax=ax, color="k", linewidth=1)
    n = blocks.partition.value_counts()
    ax.legend(handles=[Patch(color=c, label=f"{p} ({n.get(p, 0)} blocks)") for p, c in PART_COLORS.items()],
              loc="lower left", fontsize=9)
    ax.set_title("Geographic partitions (5 km blocks) and working AOI")
    ax.set_xticks([]), ax.set_yticks([])
    savefig(fig, stem)


def plot_split_shares(st: pd.DataFrame, stem, fractions: dict) -> None:
    piv = st.pivot_table(index=["instance", "class"], columns="partition", values="pixels", aggfunc="sum").fillna(0)
    share = piv.div(piv.sum(1).replace(0, np.nan), axis=0)[["train", "val", "test"]]
    insts = st.instance.unique().tolist()
    classes = st.drop_duplicates("class_code").sort_values("class_code")["class"].tolist()
    fig, axs = plt.subplots(1, len(insts), figsize=(3.2 * len(insts), 4.5), sharey=True, layout="constrained")
    for ax, sid in zip(np.atleast_1d(axs), insts):
        s = share.loc[sid].reindex(classes)
        left = np.zeros(len(s))
        for p in ["train", "val", "test"]:
            ax.barh(range(len(s)), s[p].fillna(0), left=left, color=PART_COLORS[p], label=p)
            left += s[p].fillna(0).to_numpy()
        for x in np.cumsum([fractions["train"], fractions["val"]]):
            ax.axvline(x, color="k", lw=0.6, ls=":")
        ax.set_yticks(range(len(s)), classes)
        ax.set_xlim(0, 1)
        ax.set_title(sid, fontsize=10)
        ax.set_xlabel("pixel share")
    np.atleast_1d(axs)[-1].legend(fontsize=8, loc="lower right")
    savefig(fig, stem)
