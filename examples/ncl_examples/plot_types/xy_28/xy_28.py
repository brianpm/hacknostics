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
# # xy_28: a hodograph
#
# Python version of NCL's [`xy_28.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_28.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Reading free-format numbers from a text file (`asciiread(fin, -1, "float")`)
# - Plotting wind components against each other (a hodograph), with a text label on each point
#
# `wind_hourly.txt` holds 25 hourly U values followed by 25 V values, written across several lines.
# Tiers (tabular): numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import fetch
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
path = fetch("wind_hourly.txt")

# %% [markdown]
# ## Tiers
# The file is "free format": the numbers are not one-per-line, so a table reader would see ragged rows. Each library
# reads the whole thing as one stream of floats, which is what `asciiread(..., -1, ...)` does.

# %%
a_np = np.fromfile(path, sep=" ")                                   # numpy: any whitespace separates
tokens = Path(path).read_text().split()
a_pd = pd.Series(tokens, dtype="string").astype(float).to_numpy()
a_pl = pl.Series(tokens).cast(pl.Float64).to_numpy()
np.testing.assert_array_equal(a_np, a_pd)
np.testing.assert_array_equal(a_np, a_pl)
u, v = a_np[:25], a_np[25:50]
print(len(a_np), "values ->", len(u), "hours of u and v")

# %% [markdown]
# ## Plot 1: NCL look
# Markers joined by lines, hour numbers beside each point (the last, which closes the loop, is not labelled).

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(u, v, "-o", color="black", ms=6, lw=1)
    for h in range(24):
        ax.annotate(str(h), (u[h], v[h]), xytext=(4, -4), textcoords="offset points", fontsize=10, va="top")
    ax.set(xlabel="U-Wind", ylabel="V-Wind")
    ncl_titles(ax, main="Hodograph plot")
    fig.savefig(FIG / "xy_28_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Equal aspect.** A hodograph is a picture of a vector, so one m/s must be the same length on both axes; NCL's
#   plot stretches them.
# - **Colour is time.** A sequential colour map gives the hour without 24 numbers; arrows show the direction of travel,
#   and only a few hours are labelled.
# - **Rings of constant speed** (and axes through zero) make wind speed and direction readable at a glance.

# %%
fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
r = np.hypot(u, v).max()
for rr in np.arange(1, np.ceil(r) + 1):
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="0.88", lw=0.8))
ax.axhline(0, color="0.8", lw=0.8)
ax.axvline(0, color="0.8", lw=0.8)
sc = ax.scatter(u, v, c=np.arange(25), cmap="viridis", s=28, zorder=3)
for i in range(24):
    ax.annotate("", (u[i + 1], v[i + 1]), (u[i], v[i]), arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8), zorder=2)
for h in (0, 6, 12, 18):
    ax.annotate(f"{h:02d}h", (u[h], v[h]), xytext=(5, 5), textcoords="offset points", fontsize=9)
ax.set_aspect("equal")
ax.set(xlim=(u.min() - 1.5, u.max() + 1.5), ylim=(v.min() - 1.5, v.max() + 1.5), xlabel="U (m/s)", ylabel="V (m/s)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.colorbar(sc, ax=ax, label="hour", shrink=0.7)
ax.set_title("Hodograph of hourly wind", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_28_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `asciiread(f, -1, "float")` → `np.fromfile(f, sep=" ")` (it treats newlines as separators too). The units of U and V are not
#   stated in the file; the plot says m/s as an assumption.
# - `gsn_add_text` for each point → `ax.annotate` in a loop.
