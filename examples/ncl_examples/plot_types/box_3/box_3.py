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
# # box_3: box plot with polymarkers
#
# Python version of NCL's [`box_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/box_3.ncl)
# (gallery page: [Box Plots](https://www.ncl.ucar.edu/Applications/box.shtml)).
#
# **Concepts illustrated**
# - Adding markers on top of a box plot (`gsn_add_polymarker`)
# - Wide boxes (`boxWidth = 1.2`)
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
# NCL marker index 3 is an asterisk and 1 a dot; the markers sit at each box's upper whisker (nudged by ±0.25) and
# below it (by 4, 2 and 1).

# %%
cols = ["blue", "red", "green"]
top = yval[:, 4]
mk_top = np.array([top[0], top[1] + 0.25, top[2] - 0.25])
mk_low = np.array([top[0] - 4, top[1] - 2, top[2] - 1])
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    for st, xi, c in zip(stats_np, x, cols):
        ax.bxp([st], positions=[xi], widths=1.2, showfliers=False, showcaps=False,
               boxprops=dict(color=c, lw=2.5), whiskerprops=dict(color=c, lw=2.5, ls="--"), medianprops=dict(color=c, lw=2.5))
    ax.plot(x, mk_top, "*", color="red", ms=14, mew=1.5)
    ax.plot(x, mk_low, "o", color="navy", ms=12)
    ax.set_xlim(-5, 3)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Box Plot with Polymarkers")
    fig.savefig(FIG / "box_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Say what the markers mean.** NCL's markers are arbitrary demonstration offsets; a real use is the mean
#   (a diamond, often differs from the median) or outliers. The better plot shows an invented 'mean' marker and a legend.
# - Thin, light boxes so that the marker is the strongest mark.

# %%
mean = np.array([1.4, 1.4, 1.0])          # made up, for illustration only
fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
for i, st in enumerate(stats_np):
    ax.bxp([st], positions=[i + 1], widths=0.5, patch_artist=True, showfliers=False,
           boxprops=dict(facecolor="#cfe3f3", edgecolor="#1f4e79"), whiskerprops=dict(color="#1f4e79"),
           capprops=dict(color="#1f4e79"), medianprops=dict(color="#1f4e79", lw=2.5))
ax.plot([1, 2, 3], mean, "D", color="#D55E00", ms=7, label="mean (made-up)")
ax.legend(frameon=False, loc="upper right")
ax.set_xticks([1, 2, 3], labels)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_title("Box plot with an extra marker", loc="left", fontweight="bold")
fig.savefig(FIG / "box_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_add_polymarker` → `ax.plot(x, y, marker)` (a line plot with no line); marker sizes are in points, not NCL's NDC fractions, so sizes here are chosen by eye.
