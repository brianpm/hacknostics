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
# # binning_2: bin scattered observations onto a lat/lon grid
#
# Python version of NCL's [`binning_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/binning_2.ncl)
# (gallery page: [Binning data](https://www.ncl.ucar.edu/Applications/binning.shtml)).
#
# **Concepts illustrated**
# - Create an array that spans the desired area
# - Read data (here, create bogus data)
# - Loop over data and count instances of occurrence
# - Plot the data
#
# 10,000 made-up observations (latitude, longitude, value) are counted and averaged on a 2° x 2° grid.
# Tiers (tabular points): numpy → pandas → polars, then the grid is wrapped in an xarray `Dataset` for plotting.
# UXarray is not used: the *input* is a list of points, not a field on a grid. (If the target were an unstructured mesh,
# UXarray's face-lookup methods would play the role of the `floor` below.)

# %%
from pathlib import Path

import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from matplotlib.colors import BoundaryNorm

from hackn.ncl_style import ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")  # cartopy gridlines/shapely noise
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## The grid and the made-up data
# NCL's `random_normal` generator is not available, so the numbers here differ from the NCL gallery picture
# (same distributions: lat ~ N(23,10), lon ~ N(-90,10), value ~ N(75,20); outliers are clipped to the edge).

# %%
latS, latN, lonW, lonE, dlat, dlon = 0, 70, -120, 0, 2.0, 2.0
nlat = int((latN - latS) / dlat) + 1      # 36
mlon = int((lonE - lonW) / dlon) + 1      # 61
lat = np.linspace(latS, latN, nlat)
lon = np.linspace(lonW, lonE, mlon)

rng = np.random.default_rng(0)
npts = 10_000
clat = np.clip(rng.normal(23, 10, npts), latS, latN)
clon = np.clip(rng.normal(-90, 10, npts), lonW, lonE)
cval = rng.normal(75, 20, npts)

# %% [markdown]
# ## Tier 1: numpy
# NCL loops over the points and does `count(jl,il) += 1`. In numpy, compute all the indices at once
# and let `np.bincount` do the adding. (`np.add.at` is the direct equivalent of the loop but is slower.)

# %%
jl = ((clat - latS) / dlat).astype(int)
il = ((clon - lonW) / dlon).astype(int)
flat = jl * mlon + il
cnt_np = np.bincount(flat, minlength=nlat * mlon).reshape(nlat, mlon).astype(float)
sum_np = np.bincount(flat, weights=cval, minlength=nlat * mlon).reshape(nlat, mlon)

# %% [markdown]
# ## Tier 2: pandas
# `groupby` on the two bin indices, then put the result into the grid. This is the natural tool when the
# points live in a table anyway.

# %%
df = pd.DataFrame({"lat": clat, "lon": clon, "val": cval})
df["jl"] = np.floor((df["lat"] - latS) / dlat).astype(int)
df["il"] = np.floor((df["lon"] - lonW) / dlon).astype(int)
g = df.groupby(["jl", "il"])["val"].agg(["count", "sum"])
cnt_pd = np.zeros((nlat, mlon)); sum_pd = np.zeros((nlat, mlon))
cnt_pd[g.index.get_level_values(0), g.index.get_level_values(1)] = g["count"]
sum_pd[g.index.get_level_values(0), g.index.get_level_values(1)] = g["sum"]

# %% [markdown]
# ## Tier 3: polars
# The same with expressions; `group_by(...).agg(...)` returns one row per occupied cell.

# %%
dfl = pl.DataFrame({"lat": clat, "lon": clon, "val": cval}).with_columns(
    ((pl.col("lat") - latS) / dlat).floor().cast(pl.Int64).alias("jl"),
    ((pl.col("lon") - lonW) / dlon).floor().cast(pl.Int64).alias("il"))
gl = dfl.group_by("jl", "il").agg(pl.col("val").count().alias("n"), pl.col("val").sum().alias("s"))
cnt_pl = np.zeros((nlat, mlon)); sum_pl = np.zeros((nlat, mlon))
cnt_pl[gl["jl"].to_numpy(), gl["il"].to_numpy()] = gl["n"].to_numpy()
sum_pl[gl["jl"].to_numpy(), gl["il"].to_numpy()] = gl["s"].to_numpy()

# %%
np.testing.assert_array_equal(cnt_np, cnt_pd)
np.testing.assert_array_equal(cnt_np, cnt_pl)
np.testing.assert_allclose(sum_np, sum_pd)
np.testing.assert_allclose(sum_np, sum_pl)
assert cnt_np.sum() == npts
print("counts identical across tiers; max count =", int(cnt_np.max()), "cells occupied =", int((cnt_np > 0).sum()))

# %% [markdown]
# ## Wrap in xarray
# Empty cells become NaN (NCL: `where(count.eq.0, count@_FillValue, count)`) so that they are not averaged or drawn.

# %%
count = xr.DataArray(np.where(cnt_np == 0, np.nan, cnt_np), dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
                     name="count", attrs={"long_name": "Occurrence Count"})
valavg = (sum_np / count).rename("valavg").assign_attrs(long_name="Average")
freq = (count / npts * 100).rename("freq").assign_attrs(long_name="Frequency (%)")
for c in (count, valavg, freq):
    c["lat"].attrs["units"], c["lon"].attrs["units"] = "degrees_north", "degrees_east"
print({v.name: (float(v.min()), float(v.max())) for v in (count, freq, valavg)})

# %% [markdown]
# ## Plot 1: NCL look
# Three panels (count, frequency, average) in a 3 x 1 layout with a vertical labelbar each, the
# `BlAqGrYeOrRe` colour table, raster fill (one rectangle per cell), grey land, dashed grid lines every 5° x 10°.
# NCL draws each cell *centred* on its coordinate; the data were binned with `floor`, so the cell is really
# `[lat, lat+2)`. The NCL-like figure keeps NCL's centring, and the better version below fixes it.

# %%
def map_panel(ax, da, levels, title, label_every=1, cell="centred"):
    ax.set_extent([lonW, lonE, latS, latN], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=0)
    ax.coastlines(lw=0.5, zorder=3)
    shift = 0 if cell == "centred" else dlon / 2
    norm = BoundaryNorm(levels, cmaps.BlAqGrYeOrRe.N, extend="both")
    pm = ax.pcolormesh(da["lon"] - dlon / 2 + shift, da["lat"] - dlat / 2 + shift, da,
                       cmap=cmaps.BlAqGrYeOrRe, norm=norm, transform=ccrs.PlateCarree(), zorder=1, shading="nearest")
    gl = ax.gridlines(draw_labels=True, xlocs=np.arange(-120, 1, 30), ylocs=np.arange(0, 71, 30),
                      linestyle=(0, (2, 3)), color="0.3", lw=0.6, zorder=4)
    gl.top_labels = gl.right_labels = False
    ncl_titles(ax, center=title)
    return pm, levels[1::label_every]

with ncl_style():
    fig = plt.figure(figsize=(6, 10))
    specs = [(count, np.arange(1, int(cnt_np.max()) + 2, 1), "Occurrence Count", 8),
             (freq, np.round(np.arange(0.05, float(freq.max()) + 0.06, 0.05), 2), "Frequency (%)", 2),
             (valavg, np.arange(30, 135, 5), "Average", 2)]
    for k, (da, lv, title, every) in enumerate(specs):
        ax = fig.add_subplot(3, 1, k + 1, projection=ccrs.PlateCarree(central_longitude=-60))
        pm, ticks = map_panel(ax, da, lv, title, every)
        cb = fig.colorbar(pm, ax=ax, orientation="vertical", shrink=0.8, pad=0.06, aspect=18, ticks=ticks)
        cb.ax.tick_params(length=2)
    fig.savefig(FIG / "binning_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Two panels, not three.** Frequency is just count / 10,000 x 100: the picture is identical to the count
#   panel with different numbers on the colourbar. Showing it twice spends space on nothing. The count colourbar
#   carries both (divide by 100 to get percent).
# - **Don't average a handful of points.** A mean of one or two observations is mostly noise (look at the
#   scattered high/low cells at the edge of the NCL panel). Cells with fewer than 5 observations are left blank
#   in the average panel.
# - **Perceptually uniform colour, and one hue per quantity.** `rainbow`-style tables (`BlAqGrYeOrRe`) create
#   false boundaries; viridis for counts and a diverging map for the average, centred on the mean of the made-up
#   distribution (75).
# - **Cells drawn where they are.** Cell `[lat, lat+2)` is drawn from `lat` to `lat+2`.
# - Less ink: no dashed grid; coastlines only; gridline labels remain.

# %%
fig, axs = plt.subplots(2, 1, figsize=(7, 8), subplot_kw=dict(projection=ccrs.PlateCarree(central_longitude=-60)),
                        layout="constrained")
# cells are drawn from their lower-left corner, as the floor-binning defines them
edges_lon = np.append(lon, lon[-1] + dlon)
edges_lat = np.append(lat, lat[-1] + dlat)

def mesh(ax, da, cmap, label, **kw):
    ax.set_extent([lonW, lonE, latS, latN], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
    pm = ax.pcolormesh(edges_lon, edges_lat, da.values, cmap=cmap, transform=ccrs.PlateCarree(), **kw)
    ax.coastlines(lw=0.4, color="0.3")
    gl = ax.gridlines(draw_labels=True, linewidth=0, xlocs=np.arange(-120, 1, 30), ylocs=np.arange(0, 71, 30))
    gl.top_labels = gl.right_labels = False
    cb = fig.colorbar(pm, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label(label)
    cb.outline.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)

mesh(axs[0], count, "viridis_r", "Observations per 2° x 2° cell")
axs[0].set_title("Where the observations are", loc="left", fontweight="bold")
mesh(axs[1], valavg.where(count >= 5), "RdBu_r", "Mean value (cells with ≥ 5 observations)", vmin=45, vmax=105)
axs[1].set_title("Mean value per cell", loc="left", fontweight="bold")
fig.savefig(FIG / "binning_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The NCL loop `do n=0,npts-1 ... count(jl,il) = count(jl,il)+1` becomes `np.bincount`, a `groupby` (pandas) or a
#   `group_by` (polars). They are exact and far faster than a Python loop.
# - NCL `toint` truncates toward zero, which equals `floor` here because all offsets are ≥ 0. With negative offsets
#   use `np.floor`.
# - `gsn_panel(wks, plot, (/3,1/), resP)` ↔ three subplots; `cnFillMode = "RasterFill"` ↔ `pcolormesh`.
# - A good NCL habit to keep: set empty cells to missing (NaN) before averaging or plotting.
