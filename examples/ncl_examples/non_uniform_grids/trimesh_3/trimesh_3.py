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
# # trimesh_3: marking the node locations
#
# Python version of NCL's [`trimesh_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/trimesh_3.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Drawing a dot at every data location on top of the contour fill (`gsn_coordinates`)
#
# The Chesapeake Bay mesh of [`trimesh_1`](../trimesh_1/trimesh_1.ipynb). Tiers: UXarray → numpy.

# %%
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.maps import tri_contourf
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("ctcbay.nc", decode_times=False)
lon, lat, depth = ds["lon"].values, ds["lat"].values, ds["depth"]
ele0 = ds["ele"].values - 1                      # NCL: sfFirstNodeIndex = 1
EXT = [-77.5, -75.5, 36.6, 39.7]
grid = ux.Grid.from_topology(node_lon=lon, node_lat=lat, face_node_connectivity=ele0, fill_value=-1)

def bay_axes(figsize=(6, 8)):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), lw=0.5, zorder=3)
    ncl_map_ticks(ax, lon_step=1, lat_step=1, extent=EXT)
    return fig, ax

# %% [markdown]
# ## Tiers
# The node positions come from the grid; the same arrays are in the file.

# %%
x_ux, y_ux = grid.node_lon.values, grid.node_lat.values
np.testing.assert_allclose(((x_ux + 180) % 360) - 180, lon, atol=1e-4)
np.testing.assert_allclose(y_ux, lat, atol=1e-4)
print(grid.n_node, "nodes")

# %% [markdown]
# ## Plot 1: NCL look

# %%
levels = np.arange(0, np.ceil(float(depth.max()) / 5) * 5 + 5, 5)
cols = cmaps.rainbow(np.linspace(13 / 254, 1, 241))[:, :3]
with ncl_style():
    fig, ax = bay_axes()
    cf = tri_contourf(ax, lon, lat, ele0, depth.values, levels, ncl_palette(cols, len(levels) + 1), extend="max")
    ax.plot(lon, lat, ".", color="black", ms=1.5, transform=ccrs.PlateCarree(), zorder=4)
    ncl_titles(ax, main="Lat/lon locations drawn w/filled dots", left="Bathymetry", right="meters")
    fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.08, ticks=levels, drawedges=True)
    fig.savefig(FIG / "trimesh_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour the dots with the data** and drop the interpolated fill: what is shown is exactly what was measured or computed, at the places where it exists.
# - A zoom on part of the bay, because 7,000 dots at full extent merge into a smear.

# %%
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
sc = ax.scatter(lon, lat, c=depth.values, s=8, cmap="viridis_r", transform=ccrs.PlateCarree())
ax.set_extent([-76.7, -75.9, 38.4, 39.2], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.9", zorder=0)
ax.add_feature(cfeature.COASTLINE.with_scale("10m"), lw=0.5, color="0.5")
ax.spines["geo"].set_visible(False)
fig.colorbar(sc, ax=ax, shrink=0.7, label="Depth (m)")
ax.set_title("Mesh nodes, coloured by depth", loc="left", fontweight="bold")
fig.savefig(FIG / "trimesh_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_coordinates` → `ax.plot(lon, lat, ".")` or `ax.scatter` with a colour array.
