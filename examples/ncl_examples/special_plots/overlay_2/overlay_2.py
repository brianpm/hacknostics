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
# # overlay_2: the same overlay in one call (gsn_csm_contour_map_overlay)
#
# Python version of NCL's [`overlay_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_2.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying one contour plot on another with a single call, `gsn_csm_contour_map_overlay`, taking two resource lists
# - Explicit contour levels, `BlueDarkRed18` palette, a regional map window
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
# `gsn_csm_contour_map_overlay(wks, temp, uwnd, res, sres)` replaces the three steps of `overlay_1` (two plots and `overlay`) and gives the same picture; `sres` holds the resources for the second field.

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
    fig.savefig(FIG / "overlay_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Swap the roles of the fields.** The *signed* variable (zonal wind, with a meaningful zero) goes in the shading with a **diverging** palette centred on zero (`RdBu_r`, limits ±35 m/s), and the absolute temperature, which has no natural centre, is drawn as labelled lines. In `overlay_1` and the NCL plot it is the other way round and the diverging-looking palette is on the temperature.
# - Labels with a white halo; a labelled colour bar in m/s.

# %%
fig, ax = plt.subplots(figsize=(9, 5.2), subplot_kw=dict(projection=proj), layout="constrained")
lim = 35.0
cf = ax.contourf(uwnd.lon, uwnd.lat, uwnd.values, levels=np.arange(-35, 36, 5), cmap="RdBu_r", extend="both", transform=PC)
cs = ax.contour(temp.lon, temp.lat, temp.values, levels=levels_t, colors="0.15", linewidths=0.8, transform=PC)
for t in ax.clabel(cs, fmt="%g", fontsize=8):
    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])
ax.set_extent(EXT, PC)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, color="0.3", zorder=3)
ax.gridlines(draw_labels=True, lw=0.3, color="0.6", alpha=0.6)
ax.set_title("500 hPa zonal wind (shading, m/s) and temperature (lines, K)", loc="left", fontweight="bold", fontsize=11)
fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.7, pad=0.04, label="Zonal wind (m/s)")
fig.savefig(FIG / "overlay_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_contour_map_overlay(wks, a, b, res, sres)` → `contourf` + `contour` on one axes; the two resource lists become the two calls' keyword arguments.
# - The output is the same as `overlay_1`; the point of the NCL function is only fewer lines of code.
# - Same nearest-level selection and palette thinning as `overlay_1`.
