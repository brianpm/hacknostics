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
# # overlay_15: XY plots overlaid: the base plot's axes win
#
# Python version of NCL's [`overlay_15.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_15.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying XY plots with `overlay`: the curves of plots 1 and 2 are drawn in plot 3's coordinate system
# - Using `setvalues` to change the titles of an existing plot
# - Generating dummy data using `random_uniform`
#
# **The data are synthetic.** NCL's `random_uniform` cannot be reproduced, so a seeded numpy generator stands in.
# The figures look alike in kind, but the numbers are not NCL's.
# Three curves of 12, 15 and 18 integers on different x ranges. NCL draws them separately, then overlays 1 and 2 on 3.
# Tiers (tabular, 1-D): numpy → xarray → pandas → polars.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_style import ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

rng = np.random.default_rng(15)
x1, x2, x3 = np.linspace(3, 75, 12), np.linspace(1, 70, 15), np.linspace(2, 60, 18)
y1 = np.trunc(rng.uniform(-7, 12, 12)).astype(int)        # toint truncates toward zero
y2 = np.trunc(rng.uniform(-10, 10, 15)).astype(int)
y3 = np.trunc(rng.uniform(-5, 8, 18)).astype(int)
curves = {"red": (x1, y1), "green4": (x2, y2), "blue4": (x3, y3)}

# %% [markdown]
# ## Tiers
# An overlaid plot takes the base plot's axis ranges (NCL's default ranges are the data extremes). How many points of the red and green curves
# fall outside the blue curve's x and y range, and are clipped?

# %%
xlo, xhi, ylo, yhi = x3.min(), x3.max(), y3.min(), y3.max()
def outside_np(x, y):
    return int(((x < xlo) | (x > xhi) | (y < ylo) | (y > yhi)).sum())
def outside_xr(x, y):
    d = xr.Dataset({"y": ("i", y)}, coords={"x": ("i", x)})
    return int((~((d.x >= xlo) & (d.x <= xhi) & (d.y >= ylo) & (d.y <= yhi))).sum())
def outside_pd(x, y):
    d = pd.DataFrame({"x": x, "y": y})
    return int((~(d.x.between(xlo, xhi) & d.y.between(ylo, yhi))).sum())
def outside_pl(x, y):
    d = pl.DataFrame({"x": x, "y": y})
    return d.filter(~(pl.col("x").is_between(xlo, xhi) & pl.col("y").is_between(ylo, yhi))).height
for k in ("red", "green4"):
    n = [f(*curves[k]) for f in (outside_np, outside_xr, outside_pd, outside_pl)]
    assert len(set(n)) == 1, n
    print(f"{k}: {n[0]} of {len(curves[k][0])} points outside the base plot's range")

# %% [markdown]
# ## Plot 1: NCL look
# Four frames in NCL: each curve alone, then the overlay. Here the four are panels of one figure. The overlay inherits plot 3's ranges, so
# the red and green curves run off the frame.

# %%
from matplotlib.colors import to_hex
C = {"red": "red", "green4": "#008b00", "blue4": "#00008b"}
with ncl_style():
    fig, axs = plt.subplots(4, 1, figsize=(8, 13))
    for ax, k in zip(axs[:3], curves):
        x, y = curves[k]
        ax.plot(x, y, color=C[k], lw=3)
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(y.min(), y.max())
        ncl_titles(ax, main=f"{k} curve only")
    axs[1].set(xlabel="X axis for plot2", ylabel="Y axis for plot2")
    axs[2].set(xlabel="X axis for plot3", ylabel="Y axis for plot3")
    ax = axs[3]
    for k in ("blue4", "red", "green4"):
        ax.plot(*curves[k], color=C[k], lw=3)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set(xlabel="X axis inherited from third plot", ylabel="Y axis inherited from third plot")
    ncl_titles(ax, main="red, green4 curves overlaid on blue4 curve")
    fig.tight_layout()
    fig.savefig(FIG / "overlay_15_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Axes that fit all three curves.** Matplotlib autoscales to everything on the axes, so nothing is clipped (NCL's overlay hides the points counted above).
# - **Markers at the data points**: the curves are 12 to 18 integers, and the lines between them are not data.
# - A legend in place of titles that name colours.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
for (k, (x, y)), col, lab in zip(curves.items(), ["#d95f02", "#1b9e77", "#7570b3"], ["curve 1", "curve 2", "curve 3"]):
    ax.plot(x, y, "-o", color=col, lw=1.6, ms=4, label=f"{lab} ({len(x)} points)")
ax.axhline(0, color="0.6", lw=0.8)
ax.set(xlabel="x", ylabel="y")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
ax.set_title("Three curves on shared axes", loc="left", fontweight="bold", pad=24)
fig.savefig(FIG / "overlay_15_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(plot3, plot1)` → plotting into the same axes. NCL keeps the base plot's `tr*` ranges; matplotlib rescales unless the limits are set, which is the usual intent.
# - `setvalues plot3 ... end setvalues` (changing titles after creation) → `ax.set(title=..., xlabel=...)` at any time before saving.
# - `toint(random_uniform(...))` truncates toward zero → `np.trunc`.
