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
# # overlay_3: two map plots drawn one on top of the other
#
# Python version of NCL's [`overlay_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_3.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Drawing a second `gsn_csm_contour_map` on top of the first without `overlay`: the first plot is drawn without advancing the frame (`gsnFrame = False`), the second is drawn into the same frame
# - Labelled contour lines (`cnLineLabelsOn`) on top of a filled plot; blanking the sub-titles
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
# Here NCL does not use `overlay`. It draws the filled temperature map, does not advance the frame, then draws a second map of the zonal wind (lines only, with labels) into the same frame, which works because both maps have identical viewports. The sub-titles are blanked (`gsnLeftString = ""`) so the second plot does not print over the first one's.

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
    ncl_titles(ax, main="T/U @500hPa")
    ncl_labelbar(fig, ax, cf, levels_t, shrink=0.8)
    fig.savefig(FIG / "overlay_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Two fields as two panels.** Two dense fields on one map hide each other: the wind lines cross the temperature gradient exactly where the colour changes fastest. Side by side, each field gets its own palette (sequential for temperature, diverging for the wind) and its own colour bar, and the eye can compare them by position. Overlaying is useful when the *relationship* is the point (as in `overlay_1`); here a pair of panels is clearer.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), subplot_kw=dict(projection=proj), layout="constrained")
for ax, a, cmap_, lev, title, lab in ((axs[0], temp, "YlOrRd", np.arange(215, 266, 2.5), "Temperature", "K"),
                                     (axs[1], uwnd, "RdBu_r", np.arange(-35, 36, 5), "Zonal wind", "m/s")):
    cf = ax.contourf(a.lon, a.lat, a.values, levels=lev, cmap=cmap_, extend="both", transform=PC)
    ax.set_extent(EXT, PC)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, color="0.3", zorder=3)
    ax.gridlines(draw_labels=True, lw=0.3, color="0.6", alpha=0.6)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.04, label=lab)
fig.suptitle("500 hPa, side by side instead of overlaid", fontweight="bold")
fig.savefig(FIG / "overlay_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's "draw a second plot into the same frame" trick is just drawing twice into one axes in matplotlib.
# - The second plot's `gsnLeftString = ""` and `gsnRightString = ""` (so that two sub-titles do not overprint) have no equivalent need here.
# - Output is identical to `overlay_1` and `overlay_2` apart from the line labels.
