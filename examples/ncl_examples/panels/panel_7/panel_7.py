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
# # panel_7: three stacked maps with shaded contours, axes trimmed so they sit close together
#
# Python version of NCL's [`panel_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_7.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling three plots vertically on a page
# - Removing tickmarks and labels from paneled plots so they can be drawn closer together
# - Shading ranges of a contour plot with fill patterns (`gsn_contour_shade`)
#
# July 300 hPa zonal wind from `uv300.nc` (time index 1). Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("uv300.nc", decode_times=False)
u = ds["U"].isel(time=1)

LEVELS = np.arange(-10, 36, 5)
HATCH_LOW, HATCH_HIGH = "////", "...."     # NCL fill patterns 3 and 17, approximated


def shaded_map(ax, a, low=None, high=None, ticks="all"):
    """Line contours of `a` (every 5 from -10 to 35) and hatching where a < low and/or a > high (gsn_contour_shade)."""
    geo(ax)
    cs = ax.contour(*cyclic(a), levels=LEVELS, colors="black", linewidths=0.6, negative_linestyles="dashed", transform=PC)
    ax.clabel(cs, fmt="%g", fontsize=6)
    lon, lat, v = cyclic(a)
    if low is not None:
        ax.contourf(lon, lat, v, levels=[-1e9, low], colors="none", hatches=[HATCH_LOW], transform=PC)
    if high is not None:
        ax.contourf(lon, lat, v, levels=[high, 1e9], colors="none", hatches=[HATCH_HIGH], transform=PC)
    ncl_titles(ax, left=a.attrs["long_name"], right=a.attrs["units"])

# %% [markdown]
# ## Tiers
# `gsn_contour_shade` marks regions by threshold, so the data question is how much of the globe each region covers: the area-weighted
# fraction of cells with U < 0 and with U > 30 m/s. UXarray uses true face areas; xarray and numpy use cos(latitude) weights.

# %%
uu = to_ux(u)
f_ux = [float((uu < t).astype("float64").weighted_mean()) if s < 0 else float((uu > t).astype("float64").weighted_mean()) for s, t in ((-1, 0.0), (1, 30.0))]
w = np.cos(np.deg2rad(u.lat.astype("float64")))
f_xr = [float((u < 0).weighted(w).mean()), float((u > 30).weighted(w).mean())]
wn = np.cos(np.deg2rad(u.lat.values.astype("float64")))
f_np = [float(((u.values < 0).mean(axis=1) * wn).sum() / wn.sum()), float(((u.values > 30).mean(axis=1) * wn).sum() / wn.sum())]
np.testing.assert_allclose(f_xr, f_np, rtol=1e-6)
np.testing.assert_allclose(f_ux, f_xr, atol=2e-3)       # cos(lat) weights vs true spherical-cell areas
print(f"fraction U<0: {f_xr[0]:.3f}   fraction U>30: {f_xr[1]:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# Three copies of the same line-contour map. Top: hatch below -0.01 and above 30. Middle: hatch below 0. Bottom: hatch above 30.
# Only the bottom map keeps its longitude labels, so the three can be placed closer together. NCL's pattern fills (3 and 17) are approximated by matplotlib hatches.

# %%
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(6.5, 10), subplot_kw=dict(projection=PC), gridspec_kw=dict(hspace=0.08, bottom=0.08, top=0.93))
    for ax, (lo, hi) in zip(axs, ((-0.01, 30.0), (0.0, None), (None, 30.0))):
        shaded_map(ax, u, lo, hi)
    for ax in axs[:2]:
        ax.tick_params(bottom=False, labelbottom=False)
    fig.suptitle("Example of shaded contours")
    fig.savefig(FIG / "panel_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One map with a legend.** Hatching three times over identical contours says the same thing three ways; one map with both regions
#   hatched differently and a legend does it once.
# - **Filled bands instead of hatch.** Light fill below 0 (westerlies reversed) and above 30 (jet cores) reads faster than line patterns, and prints well in grey.

# %%
from matplotlib.patches import Patch
lon, lat, v = cyclic(u)
fig, ax = plt.subplots(figsize=(9, 4.8), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
ax.contourf(lon, lat, v, levels=[-1e9, 0], colors=["#9ecae1"], transform=PC)
ax.contourf(lon, lat, v, levels=[30, 1e9], colors=["#fdae6b"], transform=PC)
cs = ax.contour(lon, lat, v, levels=LEVELS, colors="0.15", linewidths=0.5, transform=PC)
ax.clabel(cs, fmt="%g", fontsize=6)
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.4")
ax.spines["geo"].set_visible(False)
ax.legend(handles=[Patch(color="#9ecae1", label="U < 0 (easterly)"), Patch(color="#fdae6b", label="U > 30 m/s (jet cores)")],
          loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
ax.set_title("July 300 hPa zonal wind", loc="left", fontweight="bold")
fig.savefig(FIG / "panel_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_contour_shade(plot, low, high, opt)` → `contourf(levels=[-inf, low], hatches=[...], colors="none")` for each end. NCL shades *outside* [low, high].
# - `gsnPanel*` plus `tmXBOn = False` → `gridspec_kw(hspace=...)` and `ax.tick_params(bottom=False, labelbottom=False)`.
# - NCL's fill patterns 3 and 17 are approximated by `////` and `....`.
