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
# # homme_1: HOMME (cubed-sphere) data from lat/lon point lists
#
# Python version of NCL's [`homme_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/homme_1.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Plotting surface pressure from a model whose output is a set of points (`lat2d`, `lon2d` flattened to 1-D)
# - Building an unstructured grid from those points with UXarray
#
# `seam.nc` holds the HOMME spectral-element nodes (9,600 of them) as 2-D coordinates `lat2d(lat, lon)` and `lon2d(lat, lon)`, and `ps(time, lat, lon)`.
# The "2-D" shape has no geographic meaning; it is just how the points were stored, so everything is flattened. Tiers: UXarray → xarray → numpy.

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
ds = open_dataset("seam.nc", decode_times=False)
lat1d, lon1d = ds["lat2d"].values.ravel(), ds["lon2d"].values.ravel()        # NCL: ndtooned
ps = ds["ps"].isel(time=0)
ps1d = ps.values.ravel()
print(lat1d.size, "points;", float(lat1d.min()), "to", float(lat1d.max()), "N; lon", float(lon1d.min()), "to", float(lon1d.max()), "| ps", ps.attrs)

# %% [markdown]
# ## Tier 1: UXarray
# Triangulate the points on the sphere (`spherical_delaunay`) and attach the pressure to its nodes. Each triangle then gets the mean of its three nodes
# (`topological_mean`), which turns node data into face data.

# %%
grid = ux.Grid.from_points((lon1d, lat1d), method="spherical_delaunay")
uda = ux.UxDataArray(ps1d, dims=["n_node"], uxgrid=grid, name="ps")
face_mean = uda.topological_mean(destination="face")
print(grid.n_node, "nodes,", grid.n_face, "triangles; mean over triangles:", float(face_mean.mean()))

# %% [markdown]
# ## Tier 2: xarray
# Without a mesh the points can only be averaged directly. Spectral elements share their edge nodes, so the 9,600 stored points contain
# duplicates (checked in the numpy tier), and the plain mean counts those twice.

# %%
mean_xr = float(ps.mean())

# %% [markdown]
# ## Tier 3: numpy
# The mean of the triangle means, using the mesh's own connectivity, and a count of distinct points: a triangulation of N distinct points on a
# sphere has 2N - 4 triangles, which is a check on the duplicates.

# %%
tri = grid.face_node_connectivity.values
mean_tri_np = ps1d[tri].mean(axis=1).mean()
np.testing.assert_allclose(face_mean.values, ps1d[tri].mean(axis=1))
np.testing.assert_allclose(float(face_mean.mean()), mean_tri_np)
n_unique = len(np.unique(np.round(np.column_stack([lat1d, lon1d]), 4), axis=0))
assert grid.n_face == 2 * n_unique - 4
print(f"{lat1d.size} points, {n_unique} distinct")
print(f"plain mean {mean_xr:.1f} vs triangle mean {mean_tri_np:.1f}")

# %% [markdown]
# ## Plot 1: NCL look
# NCL's `BlAqGrYeOrReVi200` colour table and its automatically chosen levels; `tricontourf` of the triangulation on a global map.

# %%
lon180 = (lon1d + 180) % 360 - 180
levels = np.arange(np.floor(ps1d.min() / 5000) * 5000, ps1d.max() + 5000, 5000)
cols = np.asarray(cmaps.BlAqGrYeOrReVi200.colors)
with ncl_style():
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    cf = tri_contourf(ax, lon180, lat1d, tri, ps1d, levels, ncl_palette(cols, len(levels) + 1))
    ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=3)
    ncl_map_ticks(ax, extent=(-180, 180, -90, 90))
    ncl_titles(ax, main="HOMME grid using triangular mesh conversion", left="surface pressure")
    cb = ncl_labelbar(fig, ax, cf, levels, shrink=0.8)
    for i, lab in enumerate(cb.ax.get_xticklabels()):
        lab.set_visible(i % 2 == 0)
    fig.savefig(FIG / "homme_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show the triangulation**, faintly, so it is visible that the field is an interpolation between nodes.
# - A sequential colour map and a colourbar with units (the file gives none for `ps`; Pa is assumed from the magnitude, about 1e5).

# %%
fig, ax = plt.subplots(figsize=(8, 4.2), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pc = ux_cells(ax, face_mean, "viridis", float(ps1d.min()), float(ps1d.max()))
pc.set_transform(ccrs.PlateCarree())
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="white")
ax.spines["geo"].set_visible(False)
fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, label="Surface pressure (Pa, assumed)")
ax.set_title("Surface pressure on the HOMME triangulation", loc="left", fontweight="bold")
fig.savefig(FIG / "homme_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `ndtooned` → `.ravel()`; NCL's `sfXArray`/`sfYArray` tell it where each value lives, which in UXarray is the grid.
# - Node data (`n_node`) is turned into face data with `topological_mean(destination="face")`, so cells can be drawn with `to_polycollection`.
