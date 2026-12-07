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
# # overlay_7: three curves overlaid, with a legend as an annotation
#
# Python version of NCL's [`overlay_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_7.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying three XY plots with `overlay` (the first plot's axes are kept)
# - A legend made with `gsn_create_legend` and attached in the lower right with `gsn_add_annotation`
# - Fixing the Y range to the data range of the whole field (`trYMinF = min(u)`)
#
# January 300 hPa zonal wind (`uv300.nc`) against latitude at three longitudes: 82°E, 69°W and 0°. The third curve skips its first
# five latitudes (`lat(5:)`). Tiers (1-D): xarray → numpy → pandas → polars.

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

from hackn.data import open_dataset

ds = open_dataset("uv300.nc")
u = ds["U"].isel(time=0)
LONS = [82.0, -69.0, 0.0]
colors = ["red", "green", "blue"]

# %% [markdown]
# ## Tiers
# NCL's `{lon}` coordinate subscript picks the nearest grid longitude. The question asked of each curve: where is the jet (latitude of the
# maximum westerly) and how strong is it?

# %%
cols_xr = [u.sel(lon=L, method="nearest") for L in LONS]                                   # xarray
idx = [int(np.abs(u.lon.values - L).argmin()) for L in LONS]
cols_np = [u.values[:, i] for i in idx]                                                    # numpy
lat = u.lat.values
df = u.to_dataframe().reset_index()                                                        # pandas: long table
picked = u.lon.values[idx]
cols_pd = [df[df.lon == p].sort_values("lat")["U"].to_numpy() for p in picked]
pdl = pl.from_pandas(df)                                                                   # polars
cols_pl = [pdl.filter(pl.col("lon") == p).sort("lat")["U"].to_numpy() for p in picked]
for a, b, c, d in zip(cols_xr, cols_np, cols_pd, cols_pl):
    np.testing.assert_array_equal(a.values, b)
    np.testing.assert_array_equal(b, c)
    np.testing.assert_array_equal(b, d)
for L, p, c in zip(LONS, picked, cols_np):
    print(f"lon={L:g} (grid {p:.2f}): jet max {c.max():.1f} m/s at {lat[c.argmax()]:.1f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for k, (c, col) in enumerate(zip(cols_np, colors)):
        s = slice(5, None) if k == 2 else slice(None)
        ax.plot(lat[s], c[s], color=col, lw=2)
    ax.set_xlim(lat.min(), lat.max())
    ax.set_ylim(float(u.min()), float(u.max()))
    leg = ax.legend([plt.Line2D([], [], color=c, lw=1) for c in colors], [f"lon={L:g}" for L in LONS], loc="lower right",
                    frameon=True, fancybox=False, edgecolor="black", fontsize=11, handlelength=2.5)
    leg.get_frame().set_linewidth(2)
    ncl_titles(ax, left="Zonal Wind", right="m/s")
    fig.savefig(FIG / "overlay_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Labels at the line ends** instead of a boxed legend, so the eye does not shuttle between legend and curves; the labels give the longitudes in degrees east and west.
# - **The Y range fits these three curves**, not the extremes of the whole field (NCL's `min(u)`/`max(u)` leave a third of the frame empty).
# - **A zero line and degree-labelled latitudes.** Westerlies and easterlies split at zero; the x axis reads 60°S…60°N.
# - Colour-blind-safe colours.

# %%
from hackn.ncl_style import lat_formatter
names = {82.0: "82°E", -69.0: "69°W", 0.0: "0°"}
pal = ["#d95f02", "#1b9e77", "#7570b3"]
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.axhline(0, color="0.5", lw=0.8)
for k, (L, c, col) in enumerate(zip(LONS, cols_np, pal)):
    s = slice(5, None) if k == 2 else slice(None)
    ax.plot(lat[s], c[s], color=col, lw=2)
    j = int(c.argmax())
    ax.annotate(names[L], (lat[j], c[j]), xytext=(6, 4), textcoords="offset points", color=col, fontweight="bold", fontsize=10)
ax.set_xlim(-90, 90)
ax.set_xticks(range(-90, 91, 30))
ax.xaxis.set_major_formatter(lat_formatter())
ax.set_ylabel("Zonal wind (m/s)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("January 300 hPa zonal wind at three longitudes", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Three `gsn_csm_xy` plots + `overlay` → three `ax.plot` calls on one axes.
# - `gsn_create_legend` + `gsn_add_annotation(amJust="BottomRight", amParallelPosF=0.5, amOrthogonalPosF=0.5)` → `ax.legend(loc="lower right")`.
# - `u(0,:,{-69})` → `u.sel(lon=-69, method="nearest")`; the grid has no -69 exactly (the nearest is -70.31), nor 82 (81.56).
