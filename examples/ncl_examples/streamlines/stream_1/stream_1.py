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
# # stream_1: streamlines on a global map
#
# Python version of NCL's [`stream_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/stream_1.ncl)
# (gallery page: [Streamlines](https://www.ncl.ucar.edu/Applications/stream.shtml)).
#
# **Concepts illustrated**
# - A basic streamline map (`gsn_csm_streamline_map_ce`)
#
# `U` and `V` (first time and level) from `uvt.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("uvt.nc", decode_times=False)
u, v = ds["U"].isel({ds["U"].dims[0]: 0, ds["U"].dims[1]: 0}), ds["V"].isel({ds["V"].dims[0]: 0, ds["V"].dims[1]: 0})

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
# Line placement differs: NCL and matplotlib use different seeding and integration.

# %%
x, y, uc = cyclic(u)
vc = cyclic(v)[2]
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.5), subplot_kw=dict(projection=PC))
    geo(ax)
    ax.streamplot(x, y, uc, vc, transform=PC, color="black", linewidth=0.6, density=2.5, arrowsize=0.8)
    ncl_titles(ax, main="Example of a streamline plot", left=u.attrs.get("long_name"), right=u.attrs.get("units"))
    fig.savefig(FIG / "stream_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Line width and colour follow speed**, which plain streamlines throw away.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
speed = np.hypot(uc, vc)
sp = ax.streamplot(x, y, uc, vc, transform=PC, color=speed, cmap="viridis_r", linewidth=0.3 + 1.6 * speed / speed.max(), density=2.2, arrowsize=0.6)
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.6")
ax.set_global()
ax.spines["geo"].set_visible(False)
ax.set_title("Flow, weighted by speed", loc="left", fontweight="bold")
fig.colorbar(sp.lines, ax=ax, shrink=0.8, label=u.attrs.get("units"))
fig.savefig(FIG / "stream_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `streamplot` needs evenly spaced coordinates after projection; cartopy regrids for you when `transform` is given.
