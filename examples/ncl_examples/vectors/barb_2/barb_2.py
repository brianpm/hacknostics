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
# # barb_2: wind barbs coloured by a scalar
#
# Python version of NCL's [`barb_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/barb_2.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Wind barbs coloured by a scalar field (temperature) with `vcMonoWindBarbColor = False`
# - `gsn_csm_vector_scalar_map` and the `BlAqGrYeOrReVi200` colour table
#
# Winds and temperature on level 12 of `83.nc`. Tiers: UXarray → xarray → numpy, on the area-weighted mean temperature.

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
u, v, t = (ds[k].isel(time=0, lev=12) for k in "UVT")
print(f"T {float(t.min()):.1f} to {float(t.max()):.1f} {t.attrs.get('units')}")
wrap = lambda a: a.assign_coords(lon=((a.lon + 180) % 360) - 180).sortby("lon")
u180, v180, t180 = wrap(u), wrap(v), wrap(t)

# %% [markdown]
# ## Tiers
# Area-weighted mean temperature of the level. UXarray uses true face areas of the Gaussian grid, xarray and numpy cos(latitude); they agree to a small fraction of a kelvin, not exactly.

# %%
mean_ux = float(to_ux(t).weighted_mean())
w = np.cos(np.deg2rad(t.lat.astype("float64")))
mean_xr = float(t.weighted(w).mean())
mean_np = float((t.values.mean(axis=1) * w.values).sum() / w.values.sum())
np.testing.assert_allclose(mean_xr, mean_np, rtol=1e-6)
assert abs(mean_ux - mean_xr) < 0.3
print(f"area-weighted mean T: UXarray {mean_ux:.2f}, xarray {mean_xr:.2f}, numpy {mean_np:.2f} K")

# %% [markdown]
# ## Plot 1: NCL look
# Every barb is coloured by the temperature at its own grid point (`BlAqGrYeOrReVi200`, the table NCL uses), with a labelbar for the scalar.

# %%
cmap = cmaps.BlAqGrYeOrReVi200
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.8), subplot_kw=dict(projection=PC))
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    b = ax.barbs(u180.lon.values, u180.lat.values, u180.values, v180.values, t180.values, transform=PC, regrid_shape=(40, 20), length=4.2, linewidth=0.8, cmap=cmap)
    ncl_map_ticks(ax)
    ncl_titles(ax, main="WindBarbs colored by a scalar map")
    fig.colorbar(b, ax=ax, orientation="horizontal", shrink=0.8, pad=0.08, label="Temperature (K)")
    fig.savefig(FIG / "barb_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shade the temperature, draw the barbs in one dark colour.** A barb is a thin line, and a thin line has too little area for a colour to be read reliably (and `BlAqGrYeOrReVi200` is a rainbow, which is hard to read anyway). The temperature field is shown as an area; the barbs show the wind.
# - A sequential colour map (`magma`) for temperature, with the barbs in white-edged grey so they stay legible on dark and light shading.

# %%
from cartopy.util import add_cyclic_point
tv, lons = add_cyclic_point(t.values, coord=t.lon.values)
fig, ax = plt.subplots(figsize=(10, 5.4), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pm = ax.pcolormesh(lons, t.lat.values, tv, cmap="magma", transform=PC, shading="auto")
ax.barbs(u180.lon.values, u180.lat.values, u180.values, v180.values, transform=PC, regrid_shape=(30, 15), length=5, linewidth=0.8, color="white")
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.7")
ax.spines["geo"].set_visible(False)
ax.set_title("Temperature (shading) and wind (barbs) near 695 hPa", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, label="Temperature (K)")
fig.savefig(FIG / "barb_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_vector_scalar_map` + `vcMonoWindBarbColor = False` → `ax.barbs(x, y, u, v, C, cmap=...)`; the colour array is regridded together with the winds.
# - `vcLevelPalette = "BlAqGrYeOrReVi200"` → `cmaps.BlAqGrYeOrReVi200`; NCL colours in discrete level bins, matplotlib continuously.
