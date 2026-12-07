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
# # overlay_16: XY plots overlaid, with the axes expanded to fit all curves
#
# Python version of NCL's [`overlay_16.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_16.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying XY plots and using `setvalues` to change the base plot's titles *and* its axis limits (`trXMinF`, …) so that nothing is clipped
# - Drawing vertical grid lines (`tmXMajorGrid`, `tmXMinorGrid`)
# - Curves with both lines and markers (`xyMarkLineMode = "MarkLines"`); per-curve ranges in coloured sub-titles
#
# **The data are synthetic.** NCL's `generate_2d_array` cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` makes a smooth
# field of highs and lows with the same arguments (number of extrema, data range, seed, shape). The pictures look alike in kind, but the
# numbers are not NCL's.
# The follow-up to `overlay_15`: same three curves, but the base plot's axes are widened before the overlay. Tiers (tabular, 1-D): numpy → xarray → pandas → polars.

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

rng = np.random.default_rng(15)                            # the same draws as overlay_15
x1, x2, x3 = np.linspace(3, 75, 12), np.linspace(1, 70, 15), np.linspace(2, 60, 18)
y1 = np.trunc(rng.uniform(-7, 12, 12)).astype(int)
y2 = np.trunc(rng.uniform(-10, 10, 15)).astype(int)
y3 = np.trunc(rng.uniform(-5, 8, 18)).astype(int)
curves = {"red": (x1, y1), "green4": (x2, y2), "blue4": (x3, y3)}

# %% [markdown]
# ## Tiers
# The range of each curve (NCL prints them as sub-titles) and the combined range that the base plot is widened to.

# %%
rng_np = {k: (x.min(), x.max(), y.min(), y.max()) for k, (x, y) in curves.items()}
long = pd.concat([pd.DataFrame({"curve": k, "x": x, "y": y}) for k, (x, y) in curves.items()])
rng_pd = long.groupby("curve").agg(x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max"))
rng_pl = pl.from_pandas(long).group_by("curve").agg(pl.col("x").min().alias("x0"), pl.col("x").max().alias("x1"),
                                                     pl.col("y").min().alias("y0"), pl.col("y").max().alias("y1")).sort("curve")
ds = xr.Dataset.from_dataframe(long.reset_index(drop=True))
rng_xr = {k: (float(g.x.min()), float(g.x.max()), int(g.y.min()), int(g.y.max())) for k, g in ds.groupby("curve")}
for k in curves:
    assert tuple(rng_pd.loc[k]) == rng_np[k] == rng_xr[k] == tuple(rng_pl.filter(pl.col("curve") == k).row(0)[1:])
allr = (min(r[0] for r in rng_np.values()) - 1, max(r[1] for r in rng_np.values()) + 1,
        min(r[2] for r in rng_np.values()) - 1, max(r[3] for r in rng_np.values()) + 1)
print(rng_pd, "\nexpanded axes:", allr)

# %% [markdown]
# ## Plot 1: NCL look
# The final frame only (the three single-curve frames are as in `overlay_15`, plus markers and grid lines).

# %%
C = {"red": "red", "green4": "#008b00", "blue4": "#00008b"}
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in ("blue4", "red", "green4"):
        ax.plot(*curves[k], "-o", color=C[k], lw=3, ms=6)
    ax.set_xlim(*allr[:2]); ax.set_ylim(*allr[2:])
    ax.xaxis.set_minor_locator(plt.MultipleLocator(2))
    ax.grid(axis="x", which="both", color="gray", lw=1)
    for k, loc in zip(curves, ("left", "center", "right")):
        r = rng_np[k]
        ax.set_title(f" x: {r[0]:g} to {r[1]:g}\n y: {r[2]} to {r[3]}", loc=loc, color=C[k], fontsize=10)
    ax.set(xlabel="X axis expanded to cover all curves", ylabel="Y axis expanded to cover all curves")
    fig.suptitle("red, green4 curves overlaid on blue4 curve", fontsize=16, y=0.99)
    fig.savefig(FIG / "overlay_16_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Small multiples on shared axes.** Three jagged curves that cross 20 times are hard to follow on one axes; one curve per row,
#   with the same x and y ranges, can be compared by position, and each row's grey background shows the other two.
# - Horizontal zero line instead of vertical grid lines (y crosses zero often; x has no special values).

# %%
fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True, layout="constrained")
pal = dict(zip(curves, ["#d95f02", "#1b9e77", "#7570b3"]))
for ax, k in zip(axs, curves):
    for j in curves:
        if j != k:
            ax.plot(*curves[j], color="0.85", lw=1, zorder=1)
    ax.plot(*curves[k], "-o", color=pal[k], lw=1.8, ms=4, zorder=2)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.text(0.01, 0.92, f"curve {list(curves).index(k) + 1}", transform=ax.transAxes, color=pal[k], fontweight="bold", va="top")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[-1].set_xlabel("x"); axs[1].set_ylabel("y")
axs[0].set_xlim(allr[:2])
fig.suptitle("Three curves, one per row, on shared axes", x=0.02, ha="left", fontweight="bold")
fig.savefig(FIG / "overlay_16_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `setvalues plot3 "trXMinF" : ... end setvalues` (changing the base plot's limits after creation) → `ax.set_xlim` at any time.
#   Matplotlib autoscales to every curve anyway, so this step is only needed when matching NCL's one-unit margins.
# - `tmXMajorGrid`/`tmXMinorGrid` → `ax.grid(axis="x", which="both")` with a minor locator.
# - Coloured `gsnLeftString`/`gsnCenterString`/`gsnRightString` → `ax.set_title(loc=..., color=...)`; `~C~` (new line) → `\n`.
