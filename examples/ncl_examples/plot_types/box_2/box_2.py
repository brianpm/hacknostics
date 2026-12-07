# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # box_2: box colours and line thickness
#
# Python version of NCL's [`box_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/box_2.ncl)
# (gallery page: [Box Plots](https://www.ncl.ucar.edu/Applications/box.shtml)).
#
# **Concepts illustrated**
# - Colouring each box separately (`boxColors`) and setting the line thickness (`gsLineThicknessF`)
# - Narrow boxes (`boxWidth = 0.25`)
#
# Same made-up box statistics as [`box_1`](../box_1/box_1.ipynb): five numbers per box, which `Axes.bxp` draws.
# Tiers (tabular): numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
stat_names = ["whislo", "q1", "med", "q3", "whishi"]      # names `Axes.bxp` expects
labels = ["Control", "-2Xna", "2Xna"]
x = np.array([-3.0, -1.0, 1.0])
yval = np.array([[-3.0, -1.0, 1.5, 4.2, 6.0],
                 [-1.0, 0.0, 1.0, 2.5, 4.0],
                 [-1.5, 0.0, 0.75, 2.0, 6.5]])

stats_np = [dict(zip(stat_names, row), label=lab) for row, lab in zip(yval, labels)]                        # numpy
df_pd = pd.DataFrame(yval, index=pd.Index(labels, name="case"), columns=stat_names)                         # pandas
stats_pd = [{**row, "label": lab} for lab, row in df_pd.to_dict("index").items()]
df_pl = pl.DataFrame({"case": labels, **{s: yval[:, i] for i, s in enumerate(stat_names)}})                 # polars
stats_pl = df_pl.rename({"case": "label"}).to_dicts()
assert stats_np == stats_pd == stats_pl
print("numpy, pandas, polars give the same box statistics")

# %% [markdown]
# ## Plot 1: NCL look
# Blue, red and green boxes, thick lines. NCL's box width is in x units (0.25), and `Axes.bxp` takes `widths=` in the same units.

# %%
cols = ["blue", "red", "green"]
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    for st, xi, c in zip(stats_np, x, cols):
        ax.bxp([st], positions=[xi], widths=0.25, showfliers=False, showcaps=False,
               boxprops=dict(color=c, lw=2.5), whiskerprops=dict(color=c, lw=2.5, ls="--"), medianprops=dict(color=c, lw=2.5))
    ax.set_xlim(-5, 3)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Tailored Box Plot")
    ax.set_box_aspect(1)
    fig.savefig(FIG / "box_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour only when it carries information.** Here the colours repeat what the x labels already say, so one hue is used
#   and the *difference* between experiments (Control vs. the other two) gets the accent colour.
# - Filled boxes with a thick median; caps on whiskers; no frame.

# %%
fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
for i, st in enumerate(stats_np):
    c = "#999999" if i == 0 else "#0072B2"
    ax.bxp([st], positions=[i + 1], widths=0.5, patch_artist=True, showfliers=False,
           boxprops=dict(facecolor=c, alpha=0.35, edgecolor=c), whiskerprops=dict(color=c),
           capprops=dict(color=c), medianprops=dict(color=c, lw=2.5))
ax.set_xticks([1, 2, 3], labels)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_title("Distribution by experiment (control in grey)", loc="left", fontweight="bold")
fig.savefig(FIG / "box_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `boxColors` / `gsLineThicknessF` → `boxprops`/`whiskerprops`/`medianprops` dicts. Per-box colours need one `bxp` call per box (or `patch_artist=True` and colouring `b["boxes"][i]` afterwards).
