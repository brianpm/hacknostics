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
# # trimesh_1: bathymetry on a triangular mesh
#
# Python version of NCL's [`trimesh_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/trimesh_1.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Plotting node data on a triangular finite-element mesh given as node positions plus an element list (`sfElementNodes`, `sfFirstNodeIndex = 1`)
# - Zooming a map to a region (Chesapeake Bay) and using a rainbow colour table
# - Building a UXarray grid from node coordinates and a face-node connectivity (`Grid.from_topology`)
#
# `ctcbay.nc` has 7,258 nodes (`lon`, `lat`, `depth`) and 13,044 triangles (`ele`, node numbers counted from 1). Tiers: UXarray → xarray → numpy.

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
from hackn.maps import tri_contourf, ux_cells
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("ctcbay.nc", decode_times=False)
lon, lat, depth = ds["lon"].values, ds["lat"].values, ds["depth"]
ele0 = ds["ele"].values - 1            # NCL: sfFirstNodeIndex = 1; UXarray (and numpy) count from 0
print(lon.size, "nodes,", ele0.shape[0], "triangles | depth", depth.attrs)

# %% [markdown]
# ## Tier 1: UXarray
# `Grid.from_topology` takes node coordinates and the face-node connectivity directly. Data on nodes lives on the `n_node` dimension;
# `topological_mean(destination="face")` averages a triangle's three nodes, and the grid's face areas give an area-weighted mean depth.

# %%
grid = ux.Grid.from_topology(node_lon=lon, node_lat=lat, face_node_connectivity=ele0, fill_value=-1)
uda = ux.UxDataArray(depth.values, dims=["n_node"], uxgrid=grid, name="depth", attrs=depth.attrs)
face_depth = uda.topological_mean(destination="face")
mean_ux = float(face_depth.weighted_mean())
print(grid.n_node, "nodes,", grid.n_face, "faces | area-weighted mean depth over triangles:", round(mean_ux, 3))

# %% [markdown]
# ## Tier 2: xarray
# Without a mesh, the depth can be averaged over nodes, but a node in a fine part of the mesh counts the same as one in a coarse part.

# %%
mean_nodes = float(depth.mean())

# %% [markdown]
# ## Tier 3: numpy
# Triangle means from the connectivity, and the triangles' areas by hand (planar, in degrees, scaled by cos of the mean latitude, which is
# adequate for a 2° wide bay) for an area-weighted mean.

# %%
tri_mean = depth.values[ele0].mean(axis=1)
x, y = lon[ele0], lat[ele0]
area = 0.5 * np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) * np.cos(np.deg2rad(y.mean(axis=1)))
mean_np = float((tri_mean * area).sum() / area.sum())
np.testing.assert_allclose(face_depth.values, tri_mean)
np.testing.assert_allclose(mean_ux, mean_np, rtol=2e-3)
print(f"node mean {mean_nodes:.3f} | area-weighted: UXarray {mean_ux:.3f}, numpy planar {mean_np:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# The `rainbow` table (`cmaps.rainbow`, sampled from entry 13 of 254 on; this is the package's continuous version of NCL's table), a vertical labelbar, and the map zoomed to 77.5W to 75.5W, 36.6N to 39.7N.

# %%
levels = np.arange(0, np.ceil(depth.max() / 5) * 5 + 5, 5)
cols = cmaps.rainbow(np.linspace(13 / 254, 1, 241))[:, :3]     # NCL: cmap(13:,:) of its 254-colour `rainbow`
with ncl_style():
    fig = plt.figure(figsize=(6, 8))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    cf = tri_contourf(ax, lon, lat, ele0, depth.values, levels, ncl_palette(cols, len(levels) + 1), extend="max")
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="lightgray", zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), lw=0.6, zorder=3)
    ncl_map_ticks(ax, lon_step=1, lat_step=1, extent=(-77.5, -75.5, 36.6, 39.7))
    ncl_titles(ax, main="Chesapeake Bay", left=depth.attrs.get("long_name", "").strip(), right=depth.attrs.get("units"))
    cb = fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.8, pad=0.08, ticks=levels, drawedges=True, format="%g")
    fig.savefig(FIG / "trimesh_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Draw the triangles, not a contour of them.** Each triangle gets one colour, so the figure shows the mesh resolution (dense in the channels) instead of implying a smooth field.
# - **A sequential, perceptually uniform scale** (`viridis_r`: dark for deep). The rainbow table makes arbitrary boundaries.
# - **Land in a neutral grey**, a labelled colourbar with units (`positive: down`, so depth increases downward).

# %%
fig, ax = plt.subplots(figsize=(5, 7), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
pc = ux_cells(ax, face_depth, "viridis_r", 0, float(depth.max()))
pc.set_edgecolor("none")
ax.set_extent([-77.5, -75.5, 36.6, 39.7], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.85", zorder=2)
ax.add_feature(cfeature.COASTLINE.with_scale("10m"), lw=0.5, color="0.4", zorder=3)
ax.spines["geo"].set_visible(False)
fig.colorbar(pc, ax=ax, shrink=0.7, pad=0.02, label=f"Depth ({depth.attrs.get('units', 'm')})")
ax.set_title("Chesapeake Bay bathymetry", loc="left", fontweight="bold")
fig.savefig(FIG / "trimesh_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `sfElementNodes` + `sfFirstNodeIndex = 1` → the `ele` array minus 1. Forgetting the "minus 1" is the usual bug when moving from NCL or Fortran.
# - NCL's `mpDataBaseVersion = "HighRes"` → `cfeature.COASTLINE.with_scale("10m")` (Natural Earth, downloaded on first use).
# - Triangle data come from node data by averaging; NCL contours the node values directly, which the `tricontourf` plot does too.
