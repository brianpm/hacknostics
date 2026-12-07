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
# # xy_24: fill between curves
#
# Python version of NCL's [`xy_24.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_24.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Filling between successive curves with a list of colours (`gsnXYFillColors`)
# - Filling above/below colours for each pair of curves (`gsnXYAboveFillColors`, `gsnXYBelowFillColors`), with "transparent" to skip a pair
#
# All data are made-up functions of `x`. Tiers: numpy → pandas → polars (the curves as a table).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
x = np.arange(500)
theta = 0.031415926535898 * x
s = np.sqrt(np.abs(theta))

y1 = np.stack([np.sin(theta), 2 + np.sin(2 * s), 4 + np.sin(3 * s), 6 + np.sin(10 * s)])
y2 = np.stack([np.sin((i + 1) * s) for i in range(6)])
y2[2:4] += 2
y2[4:6] += 4

df_pd = pd.DataFrame(y2.T, columns=[f"Y{i+1}" for i in range(6)])
df_pl = pl.DataFrame({f"Y{i+1}": y2[i] for i in range(6)})
np.testing.assert_array_equal(df_pd.to_numpy(), df_pl.to_numpy())
print(y1.shape, y2.shape)

# %% [markdown]
# ## Plot 1: NCL look
# Frame 1: the gaps between curves 1-2, 2-3, 3-4 are red, blue, orange. Frame 2: each of the five gaps between consecutive curves
# has an "above" and a "below" colour (above = where the first curve of the pair is the upper one; this is read from the
# resource names and the `xy_17` result, not from NCL's source). "transparent" means no fill.

# %%
def fill_pairs(ax, y, above, below):
    for i in range(len(y) - 1):
        for col, where in ((above[i], y[i] >= y[i + 1]), (below[i], y[i] <= y[i + 1])):
            if col != "transparent":
                ax.fill_between(x, y[i], y[i + 1], where=where, color=col, interpolate=True, lw=0)

with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, col in enumerate(["red", "blue", "orange"]):
        ax.fill_between(x, y1[i], y1[i + 1], color=col, lw=0)
    for row in y1:
        ax.plot(x, row, color="black", lw=1)
    ncl_titles(ax, main="gsnXYFillColors = red,blue,orange")
    fig.savefig(FIG / "xy_24_ncl_a.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    fill_pairs(ax, y2, ["purple", "transparent", "brown", "transparent", "gray"], ["orange", "transparent", "coral", "transparent", "dimgray"])
    for i, row in enumerate(y2):
        ax.plot(x, row, color="black", lw=1)
        ax.annotate(f"Y{i+1}", (x[-1], row[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, annotation_clip=False)
    ncl_titles(ax, main="Using gsnXYAboveFillColors/gsnXYBelowFillColors")
    fig.savefig(FIG / "xy_24_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Fewer, quieter colours.** The fills only separate the bands; one hue with alternating tints does that, and the lines
#   can go entirely or stay thin.
# - **Label the curves directly.**

# %%
tints = ["#deebf7", "#9ecae1", "#deebf7"]
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for i, c in enumerate(tints):
    ax.fill_between(x, y1[i], y1[i + 1], color=c, lw=0)
for i, row in enumerate(y1):
    ax.plot(x, row, color="#08519c", lw=1)
    ax.annotate(f"curve {i+1}", (x[-1], row[-1]), xytext=(4, 0), textcoords="offset points", fontsize=9, color="#08519c", annotation_clip=False)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.set_title("Fills between successive curves", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_24_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnXYFillColors` → a loop of `fill_between(y[i], y[i+1])`. Pass `interpolate=True` with `where=` so the colour switches at the crossing.
# - NCL's `gsn_csm_y(wks, y, res)` with a 2-D `y` draws one curve per row against the index; here the x array is explicit.
