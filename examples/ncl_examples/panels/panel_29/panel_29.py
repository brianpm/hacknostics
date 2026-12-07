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
# # panel_29: Alaska maps for six climate models and three periods, with two labelbars
#
# Python version of NCL's [`panel_29.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_29.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Zooming in on Alaska on a cylindrical equidistant map, masking out the ocean
# - Using two different colour maps in one panel (`cnFillPalette`): one for the two future periods, one for the reference period
# - Drawing two labelbars: a horizontal one for the future columns and a vertical one for the reference column
#
# `txxETCCDI` (monthly maximum of daily maximum temperature, degrees C) for JJA from six models, for 2040-2070, 2070-2100 and the reference period 1970-2000.
# These files (18 small ones) are not on the NCL website; they come from D. Shea's `NCL_WKSHOP/ALASKA/Bennett` directory. The models have different grids (from 7 x 12 to 21 x 23 points), which is why the
# tiers below compute the domain mean per file. The script's labels are `MODEL_1` to `MODEL_6`; the files are named, so those names are used here. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

MODELS = ["CCSM4", "CNRM-CM5", "CanESM2", "IPSL-CM5A-LR", "MPI-ESM-LR", "MRI-CGCM3"]     # the order `ls` gives in the NCL script
from hackn.data import fetch


def climdex(period, model):
    key = {"A": "AK_climdex_JJA_2040_2070_txxETCCDI_mon_%s_rcp85_ann.nc", "B": "AK_climdex_JJA_2070_2100_txxETCCDI_mon_%s_rcp85_ann.nc",
           "H": "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_%s_historical_r1i1p1_185001-200512.nc"}[period] % model
    ds = xr.open_dataset(fetch(key), decode_times=False)
    return ds["txxETCCDI"].isel(time=0)


data = {(p, m): climdex(p, m) for p in "ABH" for m in MODELS}
print({m: data[("A", m)].shape for m in MODELS})

# %% [markdown]
# ## Tiers
# The area-weighted mean of each map. The grids differ between models, so each file is handled on its own grid; UXarray builds a structured grid from the file's latitudes and longitudes and uses the true cell areas.

# %%
rows = []
for m in MODELS:
    for p in "ABH":
        r = area_mean_tiers(data[(p, m)])
        np.testing.assert_allclose(r[1], r[2], rtol=1e-9)
        assert abs(r[0] - r[1]) < 0.05 * max(1.0, abs(r[1])) + 0.2, (m, p, r)
        rows.append((m, p) + tuple(round(v, 2) for v in r[:2]))
for row in rows[:6]:
    print(row)

# %% [markdown]
# ## Plot 1: NCL look
# Six rows (models) by three columns (2040-2070, 2070-2100, 1970-2000). The first two columns use `WhiteYellowOrangeRed` with levels 0 to 12 by 1; the third uses `amwg256` with 0 to 26 by 1.
# Ocean is masked (drawn white over the data) as in NCL (`mpFillColors = (/-1,0,-1,-1/)`), and state/province boundaries are drawn. The tick labels are off, as in the script.

# %%
LON0, LON1, LAT0, LAT1 = 191.0 - 360, 218.9 - 360, 55.0, 71.5
lev_f, lev_h = np.arange(0, 12.1, 1), np.arange(0, 26.1, 1)
cols_f = ncl_palette(np.asarray(cmaps.WhiteYellowOrangeRed.colors), len(lev_f) + 1)
cols_h = ncl_palette(np.asarray(cmaps.amwg256.colors), len(lev_h) + 1)


def ak(ax, a, lev, cols):
    lon = a["lon"].values - 360
    cf = ax.contourf(lon, a["lat"].values, a.values, levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_extent([LON0, LON1, LAT0, LAT1], PC)
    ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    ax.add_feature(cfeature.STATES, lw=0.3, edgecolor="0.3", zorder=3)
    ax.add_feature(cfeature.BORDERS, lw=0.3, zorder=3)
    return cf


with ncl_style():
    fig, axs = plt.subplots(6, 3, figsize=(8.5, 12), subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.04, right=0.82, top=0.93, bottom=0.07, hspace=0.35, wspace=0.05))
    for r, m in enumerate(MODELS):
        for c, (p, lev, cols, tag) in enumerate((("A", lev_f, cols_f, "Future A"), ("B", lev_f, cols_f, "Future B"), ("H", lev_h, cols_h, "Base Period"))):
            cf = ak(axs[r, c], data[(p, m)], lev, cols)
            ncl_titles(axs[r, c], left=("Reference: " if p == "H" else "") + m, right=tag)
            axs[r, c].title.set_fontsize(7)
            for t in axs[r, c].texts + [axs[r, c]._left_title, axs[r, c]._right_title]:
                t.set_fontsize(7)
        if r == 0:
            cf_f, cf_h = axs[0, 0].collections[0], cf
    cax = fig.add_axes([0.12, 0.025, 0.4, 0.015])
    cb = fig.colorbar(cf_f, cax=cax, orientation="horizontal", ticks=lev_f, format="%g", drawedges=True)
    cb.ax.tick_params(length=0, labelsize=7)
    cax2 = fig.add_axes([0.88, 0.25, 0.025, 0.5])
    cb2 = fig.colorbar(cf_h, cax=cax2, orientation="vertical", ticks=lev_h[::2], format="%g", drawedges=True)
    cb2.ax.tick_params(length=0, labelsize=7)
    fig.suptitle("Land Only: Tmax: 2 Colorbars", fontsize=13)
    fig.savefig(FIG / "panel_29_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Column headers and row labels once**, instead of the model name written on every map; the figure is easier to scan across a row (one model, three periods) or down a column (one period, six models).
# - **A sequential palette with a perceptual ordering** (`YlOrRd` for the two future columns on one scale, `viridis` for the reference), each with a labelled colour bar in degrees C.
# - **Land masked with a grey ocean**, not white, so the coastline stays visible.

# %%
fig, axs = plt.subplots(6, 3, figsize=(8, 11), subplot_kw=dict(projection=PC), layout="constrained")
for r, m in enumerate(MODELS):
    for c, (p, cmap, vmax) in enumerate((("A", "YlOrRd", 12), ("B", "YlOrRd", 12), ("H", "viridis", 26))):
        a = data[(p, m)]
        pm = axs[r, c].pcolormesh(a["lon"].values - 360, a["lat"].values, a.values, cmap=cmap, vmin=0, vmax=vmax, transform=PC, shading="nearest")
        axs[r, c].set_extent([LON0, LON1, LAT0, LAT1], PC)
        axs[r, c].add_feature(cfeature.OCEAN, facecolor="0.88", zorder=2)
        axs[r, c].add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
        if r == 0:
            axs[r, c].set_title(("2040-2070", "2070-2100", "1970-2000 (reference)")[c], fontsize=9)
        if c == 0:
            axs[r, c].text(-0.06, 0.5, m, transform=axs[r, c].transAxes, rotation=90, va="center", ha="right", fontsize=8)
        if c == 0 and r == 0:
            pm_f = pm
        if c == 2 and r == 0:
            pm_h = pm
fig.colorbar(pm_f, ax=axs[:, :2], orientation="horizontal", shrink=0.6, pad=0.02, label="Future periods: TXx (°C)")
fig.colorbar(pm_h, ax=axs[:, 2], orientation="horizontal", shrink=0.9, pad=0.02, label="Reference: TXx (°C)")
fig.suptitle("Alaska, JJA monthly maximum of daily maximum temperature", fontweight="bold")
fig.savefig(FIG / "panel_29_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `systemfunc("ls ...")` to find the files → the model names listed explicitly; `ls` order is alphabetical (`CCSM4, CNRM-CM5, CanESM2, ...`).
# - `mpFillColors = (/-1,0,-1,-1/)` with `mpFillDrawOrder = "PostDraw"` masks the ocean → `OCEAN` feature drawn on top of the data (`zorder=2`).
# - `mpOutlineBoundarySets = "USStates"` → `cfeature.STATES`; the national borders are also drawn here.
# - `getvalues plt@contour "cnFillColors" "lbLabelStrings"` to build the labelbars → `fig.colorbar` from any plot with the same levels.
# - Longitudes in the files run 191 to 219; they are shifted by 360 for a plain `PlateCarree` axes.
