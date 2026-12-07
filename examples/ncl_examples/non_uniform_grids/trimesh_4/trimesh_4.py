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
# # trimesh_4: drawing the mesh itself
#
# Python version of NCL's [`trimesh_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/trimesh_4.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Drawing the triangle edges (`gsn_coordinates` with `gsnCoordsMeshVerticesOnCell`)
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
# UXarray derives the unique edges from the face-node connectivity (`grid.edge_node_connectivity`). In numpy that is a sort-and-unique over
# the three sides of every triangle.

# %%
edges_ux = np.sort(grid.edge_node_connectivity.values, axis=1)
sides = np.vstack([ele0[:, [0, 1]], ele0[:, [1, 2]], ele0[:, [2, 0]]])
edges_np = np.unique(np.sort(sides, axis=1), axis=0)
np.testing.assert_array_equal(edges_ux[np.lexsort(edges_ux.T[::-1])], edges_np)
print(grid.n_face, "triangles,", len(edges_np), "unique edges")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = bay_axes()
    ax.triplot(lon, lat, ele0, color="blue", lw=0.4, transform=ccrs.PlateCarree())
    ncl_titles(ax, main="Triangular mesh drawn by gsn_coordinates")
    fig.savefig(FIG / "trimesh_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Zoom to where the mesh can be seen**: at full extent the triangles in the channels merge into solid blue.
# - Thin grey edges over the land mask, and no frame.

# %%
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#efe9df", zorder=0)
ax.triplot(lon, lat, ele0, color="#08519c", lw=0.5, transform=ccrs.PlateCarree())
ax.set_extent([-76.6, -76.0, 38.7, 39.3], crs=ccrs.PlateCarree())
ax.spines["geo"].set_visible(False)
ax.set_title(f"Upper Chesapeake Bay mesh (of {grid.n_face:,} triangles)", loc="left", fontweight="bold")
fig.savefig(FIG / "trimesh_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_coordinates` with a mesh → `ax.triplot(lon, lat, triangles)`.
