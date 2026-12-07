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
# # panel_9: an NH polar map and a time series on one page, placed with viewport resources
#
# Python version of NCL's [`panel_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_9.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing an XY plot and a polar/contour plot on the same page using viewport resources
# - Using a blue-white-red colour map; picking fill colours by index (`cnFillColors`)
# - Filling the area above and below a reference line in an XY plot (`gsnAboveYRefLineColor`, `gsnBelowYRefLineColor`)
# - Overlaying a smoothed curve (`wgt_runave`)
#
# The winter (DJF) North Atlantic Oscillation: its spatial pattern (`nao_djf`) and its principal-component time series (`nao_pc_djf`, 1920 to 2014) from `nao.obs.nc`.
# Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("nao.obs.nc", decode_times=False)
pattern, pc = ds["nao_djf"], ds["nao_pc_djf"]
print(pattern.shape, pc.shape, float(pattern.min()), float(pattern.max()))

# %% [markdown]
# ## Tiers
# Two pieces of analysis: the area-weighted mean of the pattern north of 30N (the part that is mapped), and the 7-point weighted running mean (weights 1, 3, 5, 6, 5, 3, 1, normalised, wrapped cyclically at the ends as `wgt_runave(..., 0)` does).
# The running mean is done with xarray's `rolling(...).construct` and with a numpy convolution.

# %%
m_ux, m_xr, m_np = area_mean_tiers(pattern.sel(lat=slice(30, 90)))
np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
print(f"mean pattern north of 30N: UXarray {m_ux:.3f}  xarray {m_xr:.3f}  numpy {m_np:.3f}")
wts = np.array([1.0, 3, 5, 6, 5, 3, 1])
wts /= wts.sum()
x = pc.values.astype("float64")
pad = len(wts) // 2
smooth_np = np.convolve(np.r_[x[-pad:], x, x[:pad]], wts[::-1], mode="valid")           # cyclic ends
w_da = xr.DataArray(wts, dims="k")
ext = xr.DataArray(np.r_[x[-pad:], x, x[:pad]], dims="t")
smooth_xr = ext.rolling(t=len(wts)).construct("k").dropna("t").dot(w_da).values
np.testing.assert_allclose(smooth_xr, smooth_np, rtol=1e-12)
assert smooth_np.shape == x.shape
time = pc["time"].values

# %% [markdown]
# ## Plot 1: NCL look
# The 18 fill colours are chosen by index from `BlWhRe` exactly as the script lists them (100, 90, 75, ... 36); NCL colour indices start after the two reserved background and foreground entries, so
# index `i` is taken as `cmaps.BlWhRe[i - 2]`. That offset is an assumption. The listed order runs from index 100 (the red end) at the lowest level to 36 at the highest.

# %%
idx = [100, 90, 75, 71, 68, 65, 62, 60, 57, 55, 52, 52, 49, 47, 44, 42, 39, 36]
pal = np.asarray(cmaps.BlWhRe.colors)[[i - 2 for i in idx]]
lev = np.arange(-5, 3.01, 0.5)
with ncl_style():
    fig = plt.figure(figsize=(8, 8.5))
    ax = fig.add_axes([0.2, 0.40, 0.6, 0.5], projection=ccrs.NorthPolarStereo())
    lon, lat, v = cyclic(pattern)
    ax.set_extent([-180, 180, 30, 90], PC)
    th = np.linspace(0, 2 * np.pi, 100)
    ax.set_boundary(mpath.Path(np.c_[np.sin(th), np.cos(th)] * 0.5 + 0.5), transform=ax.transAxes)
    cf = ax.contourf(lon, lat, v, levels=lev, colors=pal, extend="both", transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.8, pad=0.05, ticks=lev[::2], format="%g")
    ax.set_title("North Atlantic Oscillation (DJF)", fontsize=13, pad=14)
    ax2 = fig.add_axes([0.15, 0.12, 0.7, 0.18])
    ax2.fill_between(time, 0, pc.values, where=pc.values >= 0, color="red", interpolate=True)
    ax2.fill_between(time, 0, pc.values, where=pc.values <= 0, color="blue", interpolate=True)
    ax2.plot(time, pc.values, color="black", lw=1)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlim(1919, 2015)
    ax2.set_ylim(-4, 3)
    ax2.tick_params(top=True, right=True, labelsize=8)
    ax2.plot(time, smooth_np, color="black", lw=4)
    fig.savefig(FIG / "panel_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Both panels use the same sign convention.** In NCL's colour list the lowest levels are red and the highest are blue, which is the reverse of the red/blue convention used in the time series just below. Here positive is red in both.
# - **Smoothing drawn as a line over bars.** Yearly values are bars (red above zero, blue below), the 7-point weighted mean is a thick line, and a legend says what it is.

# %%
fig = plt.figure(figsize=(8, 8.5), layout="constrained")
gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1])
ax = fig.add_subplot(gs[0], projection=ccrs.NorthPolarStereo())
ax.set_extent([-180, 180, 30, 90], PC)
ax.set_boundary(mpath.Path(np.c_[np.sin(th), np.cos(th)] * 0.5 + 0.5), transform=ax.transAxes)
pm = ax.contourf(lon, lat, v, levels=np.arange(-5, 3.01, 0.5), cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -5, 3), extend="both", transform=PC)
ax.add_feature(cfeature.COASTLINE, lw=0.5)
ax.gridlines(lw=0.4, color="0.5", ls=":")
fig.colorbar(pm, ax=ax, shrink=0.7, label="NAO pattern (regression, units of the data)")
ax.set_title("North Atlantic Oscillation, winter (DJF)", loc="left", fontweight="bold")
ax2 = fig.add_subplot(gs[1])
ax2.bar(time, pc.values, color=np.where(pc.values >= 0, "#d6604d", "#4393c3"), width=0.85)
ax2.plot(time, smooth_np, color="black", lw=2.5, label="7-point weighted running mean")
ax2.axhline(0, color="0.3", lw=0.8)
ax2.set_xlim(1919, 2015)
ax2.set_ylabel("NAO index (PC1)")
ax2.legend(frameon=False, loc="lower left")
fig.savefig(FIG / "panel_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `vpXF, vpYF, vpWidthF, vpHeightF` → `fig.add_axes([left, bottom, w, h])`; `GridSpec` with `height_ratios` in the better plot.
# - `gsnAboveYRefLineColor` / `gsnBelowYRefLineColor` with `gsnYRefLine = 0` → two `fill_between` calls with `where=`.
# - `wgt_runave_Wrap(x, wgts, 0)` → normalised weights, cyclic padding, `np.convolve`; xarray `rolling().construct()` agrees.
# - `cnFillColors` by index → fancy indexing into the `cmaps` array; the index offset of 2 is an assumption (see above).
