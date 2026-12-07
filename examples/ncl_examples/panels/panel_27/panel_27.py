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
# # panel_27: nine maps of two overlaid fields, with two labelbars (one of them a custom pattern legend)
#
# Python version of NCL's [`panel_27.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_27.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing panel plots with two labelbars, one common and one custom (`gsn_create_labelbar`)
# - Overlaying a filled field (sea level pressure) and a pattern-shaded field (precipitation) on one map (`overlay`)
# - Using fill patterns for one of the fields (`cnFillPatterns`)
#
# **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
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

minlat, maxlat, minlon, maxlon = -45, -6, 110, 155
nplots, nlat, nlon = 9, 130, 130
lat, lon = np.linspace(minlat, maxlat, nlat), np.linspace(minlon, maxlon, nlon)
rng = np.random.default_rng(27)
psl_min, psl_max = rng.uniform(998, 1002, nplots), rng.uniform(1027, 1030, nplots)
psl_low, psl_hgh = rng.integers(2, 9, nplots), rng.integers(10, 19, nplots)
pcp_min, pcp_max = rng.uniform(0.00, 0.04, nplots), rng.uniform(0.3, 0.35, nplots)
pcp_low, pcp_hgh = rng.integers(3, 5, nplots), rng.integers(3, 5, nplots)
mk = lambda a: xr.DataArray(a, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
psl = [mk(generate_2d_array(psl_low[i], psl_hgh[i], psl_min[i], psl_max[i], 2 * i, (nlat, nlon))) for i in range(nplots)]
pcp = [mk(generate_2d_array(pcp_low[i], pcp_hgh[i], pcp_min[i], pcp_max[i], 2 * i + 1, (nlat, nlon))) for i in range(nplots)]

# %% [markdown]
# ## Tiers
# The area-weighted mean of each field over the map window, three ways. The window is small and the latitude spacing even, so the three agree closely; UXarray uses the true cell areas.

# %%
for name, fl in (("psl", psl), ("pcp", pcp)):
    r = np.array([area_mean_tiers(f) for f in fl])
    np.testing.assert_allclose(r[:, 1], r[:, 2], rtol=1e-9)
    np.testing.assert_allclose(r[:, 0], r[:, 1], rtol=2e-3)
    print(name, "area means (UXarray, xarray):", np.round(r[:3, :2], 4).tolist(), "...")

# %% [markdown]
# ## Plot 1: NCL look
# Filled pressure (levels 1000 to 1027 by 3, 12 colours from `precip2_17lev`, no lines) with precipitation overlaid as black contour lines and pattern fills
# (levels 0.05 to 0.3 by 0.05; the lowest class has no pattern). A common horizontal labelbar is for pressure, and a custom vertical one at the right for the patterns.
# NCL's pattern numbers 3 to 8 are approximated by hatches.

# %%
lev_p = np.arange(1000, 1027.1, 3)
cols_p = ncl_palette(np.asarray(cmaps.precip2_17lev.colors)[2:14], len(lev_p) + 1)
lev_q = np.arange(0.05, 0.301, 0.05)
HATCH = ["", "/", "\\", "x", "+", ".", "o"]               # one per class, lowest (none) to highest
with ncl_style(), plt.rc_context({"hatch.linewidth": 0.4}):
    fig = plt.figure(figsize=(11, 9.5))
    gs = fig.add_gridspec(3, 3, left=0.06, right=0.82, top=0.92, bottom=0.2, hspace=0.25, wspace=0.18)
    for i in range(nplots):
        ax = fig.add_subplot(gs[i // 3, i % 3], projection=PC)
        cf = ax.contourf(lon, lat, psl[i].values, levels=lev_p, colors=cols_p, extend="both", transform=PC)
        ax.contourf(lon, lat, pcp[i].values, levels=np.r_[-1, lev_q, 1], colors="none", hatches=HATCH, transform=PC)
        ax.contour(lon, lat, pcp[i].values, levels=lev_q, colors="black", linewidths=0.4, transform=PC)
        ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
        ax.add_feature(cfeature.COASTLINE, lw=0.6)
        ax.set_xticks([120, 140], crs=PC)
        ax.set_yticks([-40, -30, -20, -10], crs=PC)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(lambda v, p: f"{v:g}E")
        ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}S")
    cax = fig.add_axes([0.1, 0.1, 0.6, 0.025])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev_p, format="%g", drawedges=True)
    cb.ax.tick_params(length=0, labelsize=8)
    # custom pattern labelbar at the right
    lax = fig.add_axes([0.88, 0.23, 0.06, 0.62])
    edges = np.r_[0, lev_q, 0.35]
    for k, h in enumerate(HATCH):
        lax.add_patch(plt.Rectangle((0, k), 1, 1, fc="0.8", ec="black", hatch=h, lw=0.6))
    lax.set_xlim(0, 1); lax.set_ylim(0, len(HATCH))
    lax.set_xticks([]); lax.yaxis.tick_right()
    lax.set_yticks(np.arange(1, len(HATCH)), [f"{v:g}" for v in lev_q])
    for s in ("top", "bottom", "left", "right"):
        lax.spines[s].set_visible(False)
    fig.suptitle("Panel plot with two labelbars", fontsize=13)
    fig.savefig(FIG / "panel_27_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Precipitation as lines plus a light veil**, not hatching: patterns on top of a colour fill are hard to read, and the legend needed a custom drawn labelbar. Here pressure is filled and
#   precipitation is drawn as white contours every 0.05, with a translucent white veil where it exceeds 0.2, so both can be read together.
# - **Two standard colour bars** made by `fig.colorbar`, one per field, each labelled with units that the NCL script does not give (pressure in hPa and precipitation are assumed from the names and ranges; the data are synthetic anyway).

# %%
fig, axs = plt.subplots(3, 3, figsize=(11, 9), subplot_kw=dict(projection=PC), layout="constrained")
for i, ax in enumerate(axs.ravel()):
    cf = ax.contourf(lon, lat, psl[i].values, levels=lev_p, cmap="viridis", extend="both", transform=PC)
    ax.contourf(lon, lat, pcp[i].values, levels=[0.2, 1], colors=["white"], alpha=0.4, transform=PC)
    ax.contour(lon, lat, pcp[i].values, levels=lev_q, colors="white", linewidths=0.6, transform=PC)
    ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.6, color="0.1")
    ax.set_title(f"({'abcdefghi'[i]})", loc="left", fontsize=9, fontweight="bold")
fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.6, label="synthetic sea level pressure (hPa)", pad=0.02)
fig.suptitle("Pressure (colour) with precipitation (white contours every 0.05, shaded above 0.2): synthetic data", fontweight="bold", fontsize=11)
fig.savefig(FIG / "panel_27_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(map, fill); overlay(map, shade)` → draw both fields into one axes with `contourf` and `contour`; the map is just the axes.
# - `cnFillPatterns = (/-1,3,4,5,6,7,8/)` → the `hatches=` argument of `contourf` (with `colors="none"`); patterns are not identical to NCL's.
# - The custom labelbar built from `getvalues plot "cnFillPatterns"` → rectangles with `hatch=`; matplotlib legends cannot show the contour levels of a `hatches=` fill, so they are drawn by hand.
# - `random_uniform` / `generate_2d_array` → seeded numpy; see the note at the top.
