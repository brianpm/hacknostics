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
# # panel_10: a Hovmoeller plot with the zonal average attached on the right
#
# Python version of NCL's [`panel_10.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_10.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing a Hovmoeller (longitude-time) plot
# - Attaching plots along the Y axis (`gsn_attach_plots`): panelling plots that have different sizes but share an axis
# - Using a blue-white-red colour table
#
# Time-filtered velocity potential at 200 hPa (`CHI`, scaled by 1e6) from `chi200_ud_smooth.nc`, longitudes 100E to 220E, with the time-mean over all longitudes at the right.
# This is a time-longitude section, not a horizontal grid, so there is no UXarray tier. Tiers: xarray → numpy.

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

ds = open_dataset("chi200_ud_smooth.nc", decode_times=False)
chi = ds["CHI"] / 1.0e6
chi.attrs.update(ds["CHI"].attrs)
print(chi.dims, chi.shape)

# %% [markdown]
# ## Tiers
# The attached plot shows `dim_avg(chi)`, the mean over longitude *for every time* (all 128 longitudes, not just the 100-220 window of the main plot). Missing values (the first few times are all missing, an artefact of the time filter) are skipped, as `dim_avg` does.

# %%
x_xr = chi.mean("lon")
x_np = np.nanmean(chi.values.astype("float64"), axis=1)           # NCL's dim_avg skips missing values
np.testing.assert_allclose(x_xr.values, x_np, rtol=1e-3, atol=1e-6)
sub = chi.sel(lon=slice(100, 220))
print("window", sub.shape, " zonal-average range", float(x_xr.min()), float(x_xr.max()))

# %% [markdown]
# ## Plot 1: NCL look
# Filled contours -10 to 10 by 2 with `BlWhRe`. `gsn_csm_hov` puts longitude on x and time on y. The right-hand plot shares the y axis, as `gsn_attach_plots` makes it.

# %%
lev = np.arange(-10, 10.1, 2)
cols = ncl_palette(np.asarray(cmaps.BlWhRe.colors), len(lev) + 1)
t = chi["time"].values
with ncl_style():
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(8, 7.5), sharey=True, gridspec_kw=dict(width_ratios=[1, 0.2], wspace=0.0, left=0.1, right=0.95, bottom=0.2, top=0.9))
    cf = ax.contourf(sub["lon"], t, sub.values, levels=lev, colors=cols, extend="both")
    ax.set_title("Pacific Region", fontsize=13, pad=14)
    ax.set_xticks([100, 140, 180, 220])
    ax.set_xticklabels(["100E", "140E", "180", ""])
    axr.plot(x_xr.values, t, color="black", lw=1)
    axr.set_xlim(float(x_xr.min()), float(x_xr.max()))
    axr.set_ylim(float(t.min()), float(t.max()))
    axr.tick_params(labelleft=False, left=False, labelsize=7)
    axr.set_title("Zonal Ave", fontsize=9)
    cax = fig.add_axes([0.15, 0.08, 0.7, 0.03])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev, format="%g", drawedges=True)
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "panel_10_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **`sharey` and a 5:1 `width_ratios` grid** do the attachment; the colour bar and the line plot sit in one layout that adapts to the window.
# - **Dated axis and units.** The y axis is the time index of the file (it has no calendar); the labelled colour bar says what the numbers are (velocity potential, 1e6 m² s⁻¹ assumed from the NCL script's scaling; the file does not say).
# - A zero line on the average makes the sign easier to read.

# %%
fig, (ax, axr) = plt.subplots(1, 2, figsize=(8, 6.5), sharey=True, gridspec_kw=dict(width_ratios=[5, 1]), layout="constrained")
pm = ax.contourf(sub["lon"], t, sub.values, levels=lev, cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -10, 10), extend="both")
ax.set_xlabel("Longitude (degrees east)")
ax.set_ylabel("Time index")
ax.set_title("Pacific region: time-filtered velocity potential (200 hPa)", loc="left", fontsize=10)
axr.plot(x_xr.values, t, color="black")
axr.axvline(0, color="0.5", lw=0.8)
axr.set_title("mean over all longitudes", fontsize=8)
axr.tick_params(labelleft=False)
fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.8, label="CHI / 1e6 (units not given in file)", extend="both")
fig.savefig(FIG / "panel_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_attach_plots(base, (/plot/), hres, xyres)` aligns the two plots along the Y axis and removes the gap; `plt.subplots(1, 2, sharey=True, wspace=0)` is the same.
# - `gsn_csm_hov` is a contour plot with longitude on x and time on y; `contourf(lon, time, data)`.
# - `dim_avg` of a (time, lon) array averages over the rightmost dimension (longitude) → `.mean("lon")`.
