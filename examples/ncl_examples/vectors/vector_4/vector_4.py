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
# # vector_4: vectors coloured by a scalar
#
# Python version of NCL's [`vector_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/vector_4.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Colouring each arrow by temperature (`gsn_csm_vector_scalar_map_ce`)
#
# `U`, `V`, `T` at level index 12 of `83.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("83.nc", decode_times=False)
# longitudes to -180..180: cartopy's `regrid_shape` silently drops arrows given as 180..360
ds = ds.assign_coords(lon=(ds.lon + 180) % 360 - 180).sortby("lon")
u, v, t = (ds[n].isel(time=0, lev=12) for n in "UVT")

# %% [markdown]
# ## Tiers
# Wind speed, which sets the arrow length.

# %%
spd_ux = np.sqrt(to_ux(u)**2 + to_ux(v)**2)
spd_xr = np.hypot(u, v)
spd_np = np.hypot(u.values, v.values)
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
print(f"level {float(u.lev):.0f}: max speed {spd_np.max():.1f}, T {float(t.min()):.1f} to {float(t.max()):.1f} K")

# %% [markdown]
# ## Plot 1: NCL look
# Straight arrows stand in for NCL's curly vectors.

# %%
cols = np.asarray(cmaps.BlAqGrYeOrReVi200.colors)[6:194]
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 6), subplot_kw=dict(projection=PC))
    geo(ax)
    q = ax.quiver(u.lon.values, u.lat.values, u.values, v.values, t.values, cmap=mcolors.ListedColormap(cols),
                  transform=PC, regrid_shape=30, scale=500, width=0.0016)
    ax.quiverkey(q, 0.93, -0.1, 5, "5 " + u.attrs.get("units", ""), labelpos="S", color="black")
    ncl_titles(ax, main="Vectors colored by a scalar map", left=t.attrs.get("long_name"), right=t.attrs.get("units"))
    fig.colorbar(q, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
    fig.savefig(FIG / "vector_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Temperature as a filled background, wind as dark arrows.** Colour on thin arrows is hard to read; a field is easy.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pm = ax.pcolormesh(*cyclic(t), cmap="magma", transform=PC)
q = ax.quiver(u.lon.values, u.lat.values, u.values, v.values, transform=PC, regrid_shape=28, scale=500, width=0.0016, color="white")
ax.quiverkey(q, 0.92, -0.03, 10, "10 " + u.attrs.get("units", ""), labelpos="E", color="black")
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.7")
ax.spines["geo"].set_visible(False)
ax.set_title(f"Temperature and wind, model level {float(u.lev):.0f}", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, shrink=0.8, label=t.attrs.get("units"))
fig.savefig(FIG / "vector_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `quiver`'s optional fifth positional argument is the scalar that colours the arrows.
