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
# # vector_3: vectors on a global map
#
# Python version of NCL's [`vector_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/vector_3.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - A vector map with a reference arrow (`vcRefMagnitudeF = 10`)
# - Thinning by minimum on-screen distance (`vcMinDistanceF`)
#
# 300 hPa winds from `uv300.nc`. Tiers: UXarray → xarray → numpy.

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
import uxarray as ux
from cartopy.util import add_cyclic_point

from hackn.data import open_dataset
from hackn.maps import match_height
from hackn.ncl_style import lat_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()


def to_ux(a):
    """A (lat, lon) DataArray as a UXarray face variable (lat ascending, lon fastest)."""
    grid = ux.Grid.from_structured(lon=a["lon"].values, lat=a["lat"].values)
    return ux.UxDataArray(a.transpose("lat", "lon").values.ravel(), dims=["n_face"], uxgrid=grid, name=a.name)


def cyclic(a):
    v, lon = add_cyclic_point(a.values, coord=a["lon"].values)
    return lon, a["lat"].values, v


def geo(ax, land="0.8"):
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    ncl_map_ticks(ax)

ds = open_dataset("uv300.nc", decode_times=False)
u, v = ds["U"].isel(time=1), ds["V"].isel(time=1)
uu, uv_ = to_ux(u), to_ux(v)

# %% [markdown]
# ## Tiers
# The panels need no arithmetic except the wind speed for the vectors, so that is what the tiers compute.

# %%
spd_ux = np.sqrt(uu**2 + uv_**2)                    # UXarray
spd_xr = np.hypot(u, v)                             # xarray
spd_np = np.hypot(u.values, v.values)               # numpy
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
print("max wind speed", float(spd_np.max()), u.attrs.get("units"))

# %% [markdown]
# ## Plot 1: NCL look
# NCL draws *curly* vectors. matplotlib has no such glyph, so these are straight arrows; `regrid_shape` spaces them evenly on screen,
# like `vcMinDistanceF`.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.5), subplot_kw=dict(projection=PC))
    geo(ax)
    q = ax.quiver(u.lon.values, u.lat.values, u.values, v.values, transform=PC, regrid_shape=30, scale=700, width=0.0014)
    ax.quiverkey(q, 0.93, -0.12, 10, "10 " + u.attrs["units"], labelpos="S")
    ncl_titles(ax, left="Zonal Wind", right=u.attrs["units"])
    fig.savefig(FIG / "vector_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Speed as colour, direction as arrows**: jets are visible at a glance, and arrows can all have the same length.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pm = ax.pcolormesh(*cyclic(spd_xr), cmap="Blues", transform=PC)
unit_u, unit_v = u / spd_xr, v / spd_xr
ax.quiver(u.lon.values, u.lat.values, unit_u.values, unit_v.values, transform=PC, regrid_shape=28, scale=55, width=0.0012, color="0.15")
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.4")
ax.spines["geo"].set_visible(False)
ax.set_title("300 hPa wind: speed and direction", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, shrink=0.8, label=u.attrs["units"])
fig.savefig(FIG / "vector_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_vector_map` → `ax.quiver(..., transform=PlateCarree(), regrid_shape=n)`; `vcRefMagnitudeF` → `quiverkey`.
