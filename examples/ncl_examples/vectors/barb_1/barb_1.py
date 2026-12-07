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
# # barb_1: default wind barbs on a map
#
# Python version of NCL's [`barb_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/barb_1.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Drawing wind barbs (`vcGlyphStyle = "WindBarb"`) instead of arrows
# - Thinning the barbs so they do not overlap (`vcMinDistanceF`)
#
# Winds on the 13th model level of `83.nc` (T42 Gaussian grid, 64 x 128; level 12 counting from 0, near 695 hPa). Tiers: UXarray → xarray → numpy,
# on the area-weighted mean wind speed.
#
# **Reading a barb:** the staff points *into* the wind, each full feather is 10 units, a half feather 5 and a pennant 50. NCL and matplotlib both use these increments,
# and the file's winds are in m/s, so no unit conversion is applied; a reader used to knots should multiply by 1.94.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import match_height, to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("83.nc", decode_times=False)
u = ds["U"].isel(time=0, lev=12)
v = ds["V"].isel(time=0, lev=12)
print("level", float(ds["lev"][12]), "| max speed", float(np.hypot(u, v).max()), u.attrs.get("units"))
# for plotting, longitudes -180..180 (cartopy drops points at 180..360 when regridding)
wrap = lambda a: a.assign_coords(lon=((a.lon + 180) % 360) - 180).sortby("lon")
u180, v180 = wrap(u), wrap(v)

# %% [markdown]
# ## Tiers
# The map itself needs no arithmetic, so the tiers compute the global mean of the wind speed. UXarray weights by the true face areas of the grid built from the
# Gaussian latitudes and longitudes; xarray and numpy use cos(latitude). Gaussian rows are not equally spaced in latitude, so the weights differ a little and the
# two answers agree to about a percent, not exactly.

# %%
spd = np.hypot(u, v)
uspd = np.sqrt(to_ux(u) ** 2 + to_ux(v) ** 2)
mean_ux = float(uspd.weighted_mean())
w = np.cos(np.deg2rad(spd.lat.astype("float64")))
mean_xr = float(spd.weighted(w).mean())
mean_np = float((spd.values.mean(axis=1) * w.values).sum() / w.values.sum())
np.testing.assert_allclose(mean_xr, mean_np, rtol=1e-6)
np.testing.assert_allclose(mean_ux, mean_xr, rtol=0.01)
print(f"area-weighted mean speed: UXarray {mean_ux:.3f}, xarray {mean_xr:.3f}, numpy {mean_np:.3f} m/s")

# %% [markdown]
# ## Plot 1: NCL look
# `vcMinDistanceF = 0.025` thins the barbs so that none is closer than 2.5 % of the plot width; `regrid_shape=(40, 20)` puts the barbs on an even 40 x 20 screen grid,
# which has the same purpose. The barb length (`vcRefLengthF = 0.05`) is set by eye.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.5), subplot_kw=dict(projection=PC))
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ax.barbs(u180.lon.values, u180.lat.values, u180.values, v180.values, transform=PC, regrid_shape=(40, 20), length=4.2, linewidth=0.6)
    ncl_map_ticks(ax)
    ncl_titles(ax, main="Default Wind Barbs", left=u.attrs.get("long_name", "wind"), right=u.attrs.get("units", ""))
    fig.savefig(FIG / "barb_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show the speed as well as the barbs.** A barb encodes speed only in steps of 5 and is hard to read at a glance; a pale speed shading underneath makes the jets visible and lets the barbs carry the direction.
# - **A key**: the NCL figure has none for barbs (a reference barb is drawn by default but is not labelled in this script); a one-line note explains the feather code.
# - Fewer, slightly larger barbs in dark grey, a Robinson projection and a colour bar in m/s.

# %%
fig, ax = plt.subplots(figsize=(10, 5.4), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
from cartopy.util import add_cyclic_point
sv, lons = add_cyclic_point(spd.values, coord=spd.lon.values)
pm = ax.pcolormesh(lons, spd.lat.values, sv, cmap="Blues", vmin=0, transform=PC, shading="auto")
ax.barbs(u180.lon.values, u180.lat.values, u180.values, v180.values, transform=PC, regrid_shape=(30, 15), length=5, linewidth=0.7, color="0.15")
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.45")
ax.spines["geo"].set_visible(False)
ax.set_title("Wind speed and direction near 695 hPa", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, label="Wind speed (m/s)")
ax.annotate("Barb: half feather 5, full feather 10, pennant 50 m/s", (0.0, -0.02), xycoords="axes fraction", fontsize=8, color="0.3", va="top")
fig.savefig(FIG / "barb_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_vector_map` with `vcGlyphStyle = "WindBarb"` → `ax.barbs(..., regrid_shape=...)`. cartopy rotates the barbs correctly for the projection only when `transform` is given.
# - `vcMinDistanceF` has no equivalent: `regrid_shape` gives an even screen grid instead of thinning by distance.
# - The barb length and thickness are chosen by eye; NCL's `vcRefLengthF` is a fraction of the plot width and has no direct matplotlib counterpart.
