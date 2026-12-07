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
# # stream_4: streamlines on a polar projection
#
# Python version of NCL's [`stream_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/stream_4.ncl)
# (gallery page: [Streamlines](https://www.ncl.ucar.edu/Applications/stream.shtml)).
#
# **Concepts illustrated**
# - North polar stereographic map from 20N (`gsnPolarNH`, `mpMinLatF`)
#
# `U` and `V` at level index 1 of `atmos.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("atmos.nc", decode_times=False)
u, v = ds["U"].isel(time=0, lev=1), ds["V"].isel(time=0, lev=1)

# %% [markdown]
# ## Tiers
# Streamline integration needs a regular grid, so only the wind speed is computed in all three tiers.

# %%
spd_ux = np.sqrt(to_ux(u)**2 + to_ux(v)**2)
spd_xr = np.hypot(u, v)
spd_np = np.hypot(u.values, v.values)
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
print("max speed", float(spd_np.max()))

# %% [markdown]
# ## Plot 1: NCL look

# %%
x, y, uc = cyclic(u.sel(lat=slice(15, 90)))
vc = cyclic(v.sel(lat=slice(15, 90)))[2]
theta = np.linspace(0, 2 * np.pi, 200)
circle = mpath.Path(np.c_[np.sin(theta), np.cos(theta)] * 0.5 + 0.5)


def polar(figsize):
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection=ccrs.NorthPolarStereo()), layout="constrained")
    ax.set_extent([-180, 180, 20, 90], PC)
    ax.set_boundary(circle, transform=ax.transAxes)
    return fig, ax


with ncl_style():
    fig, ax = polar((7, 7))
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    ax.streamplot(x, y, uc, vc, transform=PC, color="black", linewidth=0.6, density=2, arrowsize=0.8)
    ncl_titles(ax, left="Streamlines on a polar projection", right=u.attrs.get("units"))
    fig.savefig(FIG / "stream_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Speed as a pale background** under the lines, so the vortex strength is visible.

# %%
fig, ax = polar((7.5, 6.5))
pm = ax.pcolormesh(x, y, np.hypot(uc, vc), cmap="Blues", transform=PC)
ax.streamplot(x, y, uc, vc, transform=PC, color="0.15", linewidth=0.5, density=1.8, arrowsize=0.7)
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.45")
ax.set_title("Northern Hemisphere flow", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, shrink=0.7, label=u.attrs.get("units"))
fig.savefig(FIG / "stream_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPolarNH` → `NorthPolarStereo` plus a circular `set_boundary`.
