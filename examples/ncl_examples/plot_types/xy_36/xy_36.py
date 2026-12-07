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
# # xy_36: X reference lines
#
# Python version of NCL's [`xy_36.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_36.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Several vertical reference lines at once (`gsnXRefLine`), with their own thicknesses, colours and dash patterns
#
# Four made-up curves of x against y (y runs 0..100). Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
y = np.linspace(0, 100, 101)
x = np.stack([np.sin(3.14159 * (y + .5) / 50), 3 + np.cos(3.14159 * y / 50),
              6 + np.sin(3.14159 * y / 50), 9 + np.cos(3.14159 * (y - .5) / 50)])
df_pd = pd.DataFrame(x.T, columns=["c1", "c2", "c3", "c4"]).assign(y=y)
df_pl = pl.DataFrame({"y": y, **{f"c{i+1}": x[i] for i in range(4)}})
np.testing.assert_array_equal(df_pd[["c1", "c2", "c3", "c4"]].to_numpy(), df_pl.select("c1", "c2", "c3", "c4").to_numpy())
refs = [0., 3., 6., 9.]

# %% [markdown]
# ## Plot 1: NCL look
# Three frames: reference lines of different thickness, then colours, then dash patterns. NCL dash pattern numbers 2, 8, 12, 14 are
# approximated by matplotlib dashes.

# %%
widths = [3, 5, 7, 10]
colors = ["blue", "sienna", "forestgreen", "hotpink"]
dashes = [(0, (2, 2)), (0, (6, 3)), (0, (8, 2, 2, 2)), (0, (1, 3))]

def frame(title, name, col=False, dash=False):
    fig, ax = plt.subplots(figsize=(7, 7))
    for i, r in enumerate(refs):
        ax.axvline(r, color=colors[i] if col else "black", lw=widths[i] * 0.6, ls=dashes[i] if dash else "-", zorder=0)
    for row in x:
        ax.plot(row, y, color="black", lw=2.5)
    ncl_titles(ax, main=title)
    fig.savefig(FIG / f"{name}.png")

with ncl_style():
    frame("multiple ref line thicknesses", "xy_36_ncl_a")
    frame("multiple ref line colors", "xy_36_ncl_b", col=True)
    frame("multiple ref line dash patterns", "xy_36_ncl_c", col=True, dash=True)

# %% [markdown]
# ## Plot 2: a better version
# - **Reference lines are context.** One thin, light grey line style for all of them; thickness, colour and dash encode
#   nothing about the data and compete with the curves.
# - The curves are the only coloured marks, and each is labelled at the top.

# %%
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
for r in refs:
    ax.axvline(r, color="0.8", lw=0.8, zorder=0)
cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
for i, (row, c) in enumerate(zip(x, cols)):
    ax.plot(row, y, color=c, lw=1.8)
    ax.annotate(f"c{i+1}", (row[-1], y[-1]), xytext=(0, 4), textcoords="offset points", color=c, ha="center")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="x", ylabel="y", ylim=(0, 106))
fig.savefig(FIG / "xy_36_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnXRefLine` with vector `Thicknesses`/`Colors`/`DashPatterns` → a loop of `ax.axvline(..., zorder=0)`.
# - NCL line thickness is a multiplier (1 = default); matplotlib's is in points, so values are scaled by 0.6 here.
