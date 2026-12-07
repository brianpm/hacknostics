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
# # conOncon_2: SST anomalies filled, OLR anomalies as lines
#
# Python version of NCL's [`conOncon_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_2.ncl)
# (gallery page: [Contouring on contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Overlaying two sets of contours on a map with one call, `gsn_csm_contour_map_overlay`, for fields on **different grids**
# - Dashed negative contours and a thicker zero line; a map centred on 180 degrees with a regional window
# - A colour table (`BlWhRe`) with explicit manual levels
#
# December 1982 (a strong El Niño): sea-surface-temperature anomalies from `sst8292a.nc` (2 degree regular grid, land is missing) and outgoing-longwave-radiation anomalies from `olr7991a.nc` (Gaussian T42 grid, longitudes -180 to 177). Tiers: UXarray → xarray → numpy, on the area-weighted mean anomaly over the plotted window.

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
sst_ds = open_dataset("sst8292a.nc", decode_times=False)
olr_ds = open_dataset("olr7991a.nc", decode_times=False)
sst = sst_ds["SSTA"].isel(time=int(np.flatnonzero(sst_ds["date"].values == 198212)[0]))
olr = olr_ds["OLRA"].isel(time=int(np.flatnonzero(olr_ds["date"].values == 198212)[0]))
olr = olr.assign_coords(lon=olr.lon % 360).sortby("lon")           # the OLR file has longitudes -180..177; the SST file 0..358
print(f"SST anomaly {float(sst.min()):.1f} to {float(sst.max()):.1f} {sst.attrs['units']} ({float(sst.isnull().mean()):.0%} missing); OLR anomaly {float(olr.min()):.0f} to {float(olr.max()):.0f} {olr.attrs['units']}")
MINLON, MAXLON, MINLAT, MAXLAT = 100, 300, -60, 60
win = lambda a: a.sel(lat=slice(MINLAT, MAXLAT), lon=slice(MINLON, MAXLON))

# %% [markdown]
# ## Tiers
# Area-weighted mean December-1982 anomaly of each field over 60S-60N, 100E-300E. The two fields live on different grids, so each gets its own UXarray grid;
# the SST field has NaNs over land and every tier skips them.

# %%
for name, a in (("SST anomaly", win(sst)), ("OLR anomaly", win(olr))):
    ux_, xr_, np_ = area_mean_tiers(a)
    np.testing.assert_allclose(xr_, np_, rtol=1e-9)
    np.testing.assert_allclose(ux_, xr_, rtol=5e-3, atol=5e-3)
    print(f"{name}: UXarray {ux_:.3f}, xarray {xr_:.3f}, numpy {np_:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# SST: manual levels -5 to 5 by 0.5 with `BlWhRe`; OLR: lines every 10 W m-2 from -80 to 40, labelled, zero line doubled, negatives dashed (pattern 1). NCL fills the SST *before* it draws the map (`cnFillDrawOrder = "Predraw"`), which here just means the coastline is drawn on top.
# The right-hand title in the NCL script is the string "(W m s~S~-2~N~)", which is the OLR file's unit string `W-m/s2` written out; W m-2 is almost certainly what is meant, and that is what is printed here.

# %%
lev_s = np.arange(-5, 5.01, 0.5)
lev_o = np.arange(-80, 41, 10)
pal = ncl_palette(np.asarray(cmaps.BlWhRe.colors), len(lev_s) + 1)
cmap = mcolors.ListedColormap(pal[1:-1], over=pal[-1], under=pal[0])
proj = ccrs.PlateCarree(central_longitude=180)
def lon_ticks(ax, step=30):
    ax.set_xticks(np.arange(120, 301, step), crs=PC)
    ax.set_yticks(np.arange(-60, 61, 20), crs=PC)
    from hackn.ncl_style import lat_formatter, lon_formatter
    # with a map centred on 180 the axis values are longitude - 180, so shift them back before labelling
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: lon_formatter()(x + 180, p))); ax.yaxis.set_major_formatter(lat_formatter())
    ax.tick_params(top=True, right=True, direction="out", length=5)
with ncl_style():
    fig = plt.figure(figsize=(10, 5.2))
    ax = fig.add_subplot(projection=proj)
    cf = ax.contourf(sst.lon, sst.lat, sst.values, levels=lev_s, cmap=cmap, extend="both", transform=PC)
    lines(ax, olr.lon, olr.lat, olr.values, lev_o, zero_width=2.0, dash_negative=True, transform=PC)
    ax.set_extent([MINLON, MAXLON, MINLAT, MAXLAT], PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.7, zorder=3)
    lon_ticks(ax)
    ncl_titles(ax, center="December 1982", left="degC", right="(W m$^{-2}$)")
    cb = fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.8, pad=0.05, ticks=lev_s[::2], format="%g")
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "conOncon_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A diverging palette with a true white zero** (`RdBu_r`, ±4 °C, blue = cool) for an anomaly field. The plot also puts the sign of the OLR anomaly in the line style (convection, i.e. negative OLR, dashed).
# - **Land in grey**, so missing SST does not look like zero-anomaly white, which the NCL map leaves open to misreading.
# - OLR labels with halos; one colour bar and a title that says what the two fields are and for which month.

# %%
fig = plt.figure(figsize=(10.5, 5.2), layout="constrained")
ax = fig.add_subplot(projection=proj)
ax.add_feature(cfeature.LAND, facecolor="0.82", zorder=0)
cf = ax.contourf(sst.lon, sst.lat, sst.values, levels=np.arange(-4, 4.01, 0.5), cmap="RdBu_r", extend="both", transform=PC, zorder=1)
cs = lines(ax, olr.lon, olr.lat, olr.values, lev_o, zero_width=1.8, dash_negative=True, labels=False, color="0.1", transform=PC)
for t in ax.clabel(cs, fmt="%g", fontsize=7):
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
ax.set_extent([MINLON, MAXLON, MINLAT, MAXLAT], PC)
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.3", zorder=3)
lon_ticks(ax)
ax.set_title("December 1982: SST anomaly (shading, °C) and OLR anomaly (lines, W m$^{-2}$)", loc="left", fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.85, pad=0.02, label="SST anomaly (°C)")
fig.savefig(FIG / "conOncon_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_contour_map_overlay(wks, sst, olr, res1, res2)` for two grids → two matplotlib contour calls, each with its own coordinates (matplotlib needs no regridding to overlay).
# - The OLR file's longitudes (-180..177) are converted to 0..360 to match the SST file; with a projection centred on 180° this puts the Pacific in the middle.
# - `ind(date.eq.198212)` → `np.flatnonzero(date == 198212)`; `date` is stored as a float.
# - `mpCenterLonF = 180` → `central_longitude=180`; ticks are set in 0..360 and labelled with `lon_formatter`.
