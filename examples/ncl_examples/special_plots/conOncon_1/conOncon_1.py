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
# # conOncon_1: zonal wind and meridional wind on a pressure-height section
#
# Python version of NCL's [`conOncon_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_1.ncl)
# (gallery page: [Contouring on contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Drawing one set of contours on top of another on a pressure/height plot (`gsn_csm_pres_hgt`, `overlay`)
# - A thicker zero line (`gsnContourZeroLineThicknessF`) and dashed negative contours (`gsnContourNegLineDashPattern`)
#
# January zonal-mean U (red) and V (blue) from `mxclim.nc`, an ensemble average for 1987-89 (14 pressure levels, 64 Gaussian latitudes). Tiers: xarray → numpy only: a zonal mean as a function of latitude and level is not a spherical mesh, so there is **no UXarray tier**.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import lines, nice_levels
from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("mxclim.nc", decode_times=False)
u, v = ds["U"].isel(time=0), ds["V"].isel(time=0)           # (lev, lat), January
print(dict(u.sizes), "levels:", ds.lev.values)

# %% [markdown]
# ## Tiers
# The global mean of U at every level, with the Gaussian weights the file carries (`gw`, which sum to 2), against cos(latitude) weights: xarray and numpy with `gw` must agree exactly; cos(lat) is
# a different (approximate) set of weights for these latitudes, so it agrees only to a percent or so of the wind's range.

# %%
gw = ds["gw"]
mean_xr = u.weighted(gw).mean("lat")
ok = np.isfinite(u.values)                                  # the lowest levels have missing values (below ground); xarray skips them, so do the same
mean_np = (np.where(ok, u.values, 0) * gw.values[None, :]).sum(axis=1) / (ok * gw.values[None, :]).sum(axis=1)
mean_cos = u.weighted(np.cos(np.deg2rad(u.lat.astype("float64")))).mean("lat")
np.testing.assert_allclose(mean_xr.values, mean_np, rtol=1e-5, atol=1e-6)
assert np.abs(mean_cos.values - mean_xr.values).max() < 0.5
print("global-mean U at 500 hPa: gw", round(float(mean_xr.sel(lev=500)), 3), "| cos(lat)", round(float(mean_cos.sel(lev=500)), 3), "m/s")

# %% [markdown]
# ## Plot 1: NCL look
# `gsn_csm_pres_hgt` puts pressure on the left axis and an approximate height on the right. Matplotlib draws the pressure axis on a log scale here, which I assumed NCL does; I did not check
# NCL's scaling. Levels are chosen automatically for each field (`nice_levels`, about ten, as NCL's automatic levels). U: red, zero line doubled, negative dashed. V: blue, thicker.

# %%
H = 7.0                                       # km, scale height for the approximate height axis (NCL uses a standard atmosphere; this is simpler)
def pres_hgt_axes(ax):
    ax.set_yscale("log"); ax.set_ylim(1000, 10)
    ax.set_yticks([1000, 700, 500, 300, 200, 100, 50, 30, 10]); ax.set_yticklabels(["1000", "700", "500", "300", "200", "100", "50", "30", "10"]); ax.minorticks_off()
    ax.set_xlim(-90, 90); ax.set_xticks(np.arange(-90, 91, 30))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):g}{'N' if x > 0 else 'S' if x < 0 else ''}"))
    sec = ax.secondary_yaxis("right", functions=(lambda p: -H * np.log(p / 1000.0), lambda z: 1000.0 * np.exp(-z / H)))
    sec.set_yticks([0, 5, 10, 15, 20, 30]); sec.yaxis.set_major_formatter(plt.FuncFormatter(lambda z, _: f"{z:g}")); sec.yaxis.set_minor_locator(plt.NullLocator()); sec.set_ylabel("Approx. height (km)")
    ax.set_ylabel("Pressure (hPa)")
lev_u, lev_v = nice_levels(u.values), nice_levels(v.values)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    lines(ax, u.lat, u.lev, u.values, lev_u, zero_width=2.0, dash_negative=True, color="red")
    cs = ax.contour(v.lat, v.lev, v.values, levels=lev_v, colors="blue", linewidths=2.0, linestyles=["dashed" if x < 0 else "solid" for x in lev_v])
    ax.clabel(cs, fmt="%g", fontsize=7)
    pres_hgt_axes(ax)
    ax.set_title("Ensemble Average 1987-89", pad=14)
    ax.annotate("Zonal Wind (m/s)", (0, 1.01), xycoords="axes fraction", fontsize=9, color="red")
    ax.annotate("Meridional Wind (m/s)", (1, 1.01), xycoords="axes fraction", fontsize=9, color="blue", ha="right")
    fig.savefig(FIG / "conOncon_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shade the zonal wind, draw V as lines.** The red/blue lines of the NCL plot all look alike and the two sets cross everywhere; U is the large, smooth field (jets), so it goes in a diverging palette centred on zero, and V, which is an order of magnitude smaller, stays as thin labelled lines with its own dashed negatives.
# - **A symmetric colour range** so that blue is exactly "westward" and red "eastward", and one colour bar saying so.
# - Same axes as before, with lat labels in degrees.

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
lim = float(np.abs(u).max())
levs = np.arange(-np.ceil(lim / 5) * 5, np.ceil(lim / 5) * 5 + 1, 5)
cf = ax.contourf(u.lat, u.lev, u.values, levels=levs, cmap="RdBu_r", extend="neither")
cs = lines(ax, v.lat, v.lev, v.values, lev_v, zero_width=1.2, dash_negative=True, color="0.15", labels=False)
for t in ax.clabel(cs, fmt="%g", fontsize=7):
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
pres_hgt_axes(ax)
fig.colorbar(cf, ax=ax, pad=0.12, shrink=0.85, label="Zonal wind (m/s)")
ax.set_title("January zonal-mean wind, 1987-89 ensemble: U (shading), V (lines, m/s)", loc="left", fontweight="bold", fontsize=10)
fig.savefig(FIG / "conOncon_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_pres_hgt` → a log-pressure axis with a secondary height axis from a scale-height formula (a simplification of NCL's).
# - `gsnContourZeroLineThicknessF` / `gsnContourNegLineDashPattern = 1` → `hackn.contour.lines(..., zero_width, dash_negative)`.
# - `overlay(plotu, plotv)` → two contour calls on one axes.
# - The file's Gaussian weights `gw` are used for the tiers; NCL's area-weighted examples would use them with `wgt_areaave`.
