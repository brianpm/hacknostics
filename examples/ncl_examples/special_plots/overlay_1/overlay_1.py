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
# # overlay_1: temperature fill with wind contour lines, two plots overlaid
#
# Python version of NCL's [`overlay_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_1.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying one contour plot on another with `overlay` (the second plot is drawn, with its own levels, on the first)
# - Explicit contour levels, `BlueDarkRed18` palette, a regional map window without land fill
#
# Temperature (filled) and zonal wind (lines) at 500 hPa from `80.nc` (T42 Gaussian grid), over North America. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("80.nc", decode_times=False)
pick = lambda v: ds[v].isel(time=0).sel(lev=500, method="nearest")      # NCL: a->T(0,{500},:,:), which takes the nearest level
temp, uwnd = pick("T"), pick("U")
print(f"level used for 500 hPa: {float(temp.lev):.2f}")
MINLAT, MAXLAT, MINLON, MAXLON = 20, 60, 230, 300
EXT = [MINLON, MAXLON, MINLAT, MAXLAT]
win = lambda a: a.sel(lat=slice(MINLAT, MAXLAT), lon=slice(MINLON, MAXLON))
t_win, u_win = win(temp), win(uwnd)

# %% [markdown]
# ## Tiers
# Area-weighted mean temperature and zonal wind of the plotted window (20 to 60°N, 230 to 300°E). UXarray weights by the true face areas of the Gaussian grid,
# xarray and numpy by cos(latitude).

# %%
for name, a in (("T", t_win), ("U", u_win)):
    ux_, xr_, np_ = area_mean_tiers(a)
    np.testing.assert_allclose(xr_, np_, rtol=1e-9)
    np.testing.assert_allclose(ux_, xr_, rtol=2e-3, atol=2e-3)
    print(f"{name}: UXarray {ux_:.3f}, xarray {xr_:.3f}, numpy {np_:.3f}")

# %% [markdown]
# The two NCL plots below (fill + lines) are the same picture however they are built, so there is one Python plot; the notebook's notes say how each NCL script builds it.

# %% [markdown]
# ## Plot 1: NCL look
# NCL makes the filled temperature map with `gsn_csm_contour_map`, the zonal wind with `gsn_csm_contour`, and calls `overlay(plot, plot_ov)` before drawing. The wind lines keep NCL's defaults (labelled, solid, no zero-line emphasis). Matplotlib has no `overlay`: both fields are drawn into the same axes.

# %%
levels_t = np.arange(215, 266, 5)                      # ispan(215,265,5)
levels_u = np.arange(-5, 36, 5)                        # ispan(-5,35,5)
pal = ncl_palette(np.asarray(cmaps.BlueDarkRed18.colors), len(levels_t) + 1)
cmap = mcolors.ListedColormap(pal[1:-1], over=pal[-1], under=pal[0])
proj = ccrs.PlateCarree()                             # the window (230 to 300E) lies on one side of the date line, so no recentring is needed
def base(ax, lab_levels=True, labels=True):
    cf = ax.contourf(temp.lon, temp.lat, temp.values, levels=levels_t, cmap=cmap, extend="both", transform=PC)
    cs = ax.contour(uwnd.lon, uwnd.lat, uwnd.values, levels=levels_u, colors="black", linewidths=0.7, transform=PC)
    if labels:
        ax.clabel(cs, fmt="%g", fontsize=7)
    ax.set_extent(EXT, PC)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.8, zorder=3)
    ncl_map_ticks(ax, lon_step=10, lat_step=10)
    return cf
with ncl_style():
    fig = plt.figure(figsize=(9, 5.5))
    ax = fig.add_subplot(projection=proj)
    cf = base(ax)
    ncl_titles(ax, main="T/U @500hPa", left=temp.attrs.get("long_name", "temperature"), right=temp.attrs.get("units", "K"))
    ncl_labelbar(fig, ax, cf, levels_t, shrink=0.8)
    fig.savefig(FIG / "overlay_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Dashed negatives and a heavier zero line** for the wind lines, so westerlies and easterlies are told apart without reading labels. The first plot's solid lines all look the same.
# - **Halo around the labels** so they stay readable over the shading, and a **sequential** temperature palette (the light 70 % of `YlOrRd`, so dark lines stay legible): absolute temperature has no meaningful centre, which `BlueDarkRed18` (blue-to-red through a neutral middle) suggests.
# - State boundaries and a labelled colour bar; the title names both fields and the units.

# %%
fig, ax = plt.subplots(figsize=(9, 5.2), subplot_kw=dict(projection=proj), layout="constrained")
warm = mcolors.LinearSegmentedColormap.from_list("YlOr_light", plt.cm.YlOrRd(np.linspace(0, 0.7, 256)))   # lighter end only, so dark lines stay legible
cf = ax.contourf(temp.lon, temp.lat, temp.values, levels=np.arange(215, 266, 2.5), cmap=warm, extend="both", transform=PC)
cs = lines(ax, uwnd.lon, uwnd.lat, uwnd.values, levels_u, zero_width=1.6, dash_negative=True, labels=False, color="0.1", transform=PC)
for t in ax.clabel(cs, fmt="%g", fontsize=8):
    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])
ax.set_extent(EXT, PC)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, color="0.3", zorder=3)
ax.add_feature(cfeature.STATES.with_scale("50m"), lw=0.3, edgecolor="0.5", zorder=3)
ax.gridlines(draw_labels=True, lw=0.3, color="0.6", alpha=0.6)
ax.set_title("500 hPa temperature (shading) and zonal wind (lines, m/s)", loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.7, pad=0.04, label="Temperature (K)")
fig.savefig(FIG / "overlay_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(plot, plot_ov)` with `gsnDraw = False` on both → two calls on one axes (`contourf` then `contour`).
# - `a->T(0,{500},:,:)` selects the nearest level; here `.sel(lev=500, method="nearest")`, which is 501.28 hPa in this file.
# - `cnLevelSelectionMode = "ExplicitLevels"` → `levels=`; palette entries are thinned with `ncl_palette` as NCL does.
# - `mpFillOn = False` is simply not drawing land; the window 230 to 300°E is plotted by setting the extent in degrees east; cartopy wraps it to 130 to 60°W.
