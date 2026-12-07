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
# # mpas_1: surface pressure on an MPAS mesh
#
# Python version of NCL's [`mpas_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mpas_1.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Plotting data on an unstructured mesh from cell centres alone (`sfXArray`, `sfYArray`, `trGridType = "TriangularMesh"`)
# - Reading a model file whose coordinates are in radians
# - The UXarray version of this task: build a mesh from points, then plot the real cells
#
# `MPAS.nc` has 163,842 cells and only three variables: `lonCell`, `latCell` and `surface_pressure`. It has no mesh connectivity, so
# NCL triangulates the points itself; this notebook does the same with UXarray's `Grid.from_points`. Tiers: UXarray → xarray → numpy.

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
ds = open_dataset("MPAS.nc", decode_times=False)
lon = np.rad2deg(ds["lonCell"].values)            # NCL: lonCell*get_r2d("double")
lat = np.rad2deg(ds["latCell"].values)
sp = ds["surface_pressure"].isel(Time=0)
sp_k = sp.values / 1000.0                          # NCL divides by 1000, "not sure what the pressure units are"
print(f"{lon.size} cells; surface pressure {sp_k.min():.1f} to {sp_k.max():.1f} (after /1000)")

# %% [markdown]
# ## Tier 1: UXarray
# `Grid.from_points` builds either the Delaunay **triangulation** of the points (what NCL's `TriangularMesh` does: values on its nodes) or the
# **Voronoi** cells around them (what MPAS cells actually are: values on its faces). The Voronoi version gives each cell an area, so
# an area-weighted global mean is a one-liner. The face order follows the input points.

# %%
grid_vor = ux.Grid.from_points((lon, lat), method="spherical_voronoi")
uda = ux.UxDataArray(sp_k, dims=["n_face"], uxgrid=grid_vor, name="sp")
mean_ux = float(uda.weighted_mean())
grid_tri = ux.Grid.from_points((lon, lat), method="spherical_delaunay")
print(grid_vor.n_face, "Voronoi faces |", grid_tri.n_face, "Delaunay triangles | area-weighted mean:", round(mean_ux, 3))

# %% [markdown]
# ## Tier 2: xarray
# Without a mesh, an xarray user has the cell latitudes only. Two approximations: the plain mean over cells (right if all cells had equal
# area, which an MPAS mesh nearly does) and a `cos(lat)` weight per cell (right for a regular lat/lon grid, where rows of cells shrink
# towards the poles, but not for a mesh whose cells are all about the same size). Neither is the area-weighted answer; the numbers below show how far off they are.

# %%
mean_plain = float(sp.mean() / 1000)
mean_cos = float((sp / 1000).weighted(xr.DataArray(np.cos(np.deg2rad(lat)), dims=sp.dims)).mean())
print(f"plain mean {mean_plain:.3f}   cos(lat)-weighted {mean_cos:.3f}   UXarray area-weighted {mean_ux:.3f}")

# %% [markdown]
# ## Tier 3: numpy
# The same plain mean; and the Delaunay triangulation by hand with `scipy.spatial.ConvexHull` on the unit sphere (the triangulation of
# points on a sphere is their convex hull), which is what UXarray does inside `spherical_delaunay`.

# %%
from scipy.spatial import ConvexHull
xyz = np.column_stack([np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lon)), np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon)), np.sin(np.deg2rad(lat))])
hull = ConvexHull(xyz)
print(hull.simplices.shape, "triangles from ConvexHull")

# %%
np.testing.assert_allclose(mean_plain, sp_k.mean())
assert hull.simplices.shape[0] == grid_tri.n_face       # same number of triangles: 2N - 4
assert abs(mean_ux - mean_plain) < 1.0                  # near-uniform mesh: area weights barely matter
print("number of triangles agree; the area-weighted and plain means differ by", round(abs(mean_ux - mean_plain), 3))

# %% [markdown]
# ## Plot 1: NCL look
# NCL's `RasterFill` mode paints each cell its own colour; here the Delaunay triangles with filled contours, `cmap(48:208)` of
# `WhiteBlueGreenYellowRed`, levels 55 to 100 by 2.5, and no map fill. Triangles that straddle the 0/360 seam are dropped.

# %%
levels = np.arange(55, 100.1, 2.5)
palette = np.asarray(cmaps.WhiteBlueGreenYellowRed.colors)[48:209]
lon180 = (lon + 180) % 360 - 180
with ncl_style():
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    cf = tri_contourf(ax, lon180, lat, grid_tri.face_node_connectivity.values, sp_k, levels, ncl_palette(palette, len(levels) + 1))
    ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=3)
    ncl_map_ticks(ax, extent=(-180, 180, -90, 90))
    ncl_titles(ax, main=f"Surface pressure on MPAS grid ({sp.size} cells)")
    cb = ncl_labelbar(fig, ax, cf, levels, shrink=0.8)
    for i, lab in enumerate(cb.ax.get_xticklabels()):
        lab.set_visible(i % 2 == 0)      # NCL thins the labels so they do not collide
    fig.savefig(FIG / "mpas_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Draw the cells, not a contour of a triangulation of their centres.** The Voronoi faces from UXarray are the MPAS cells, and
#   the picture then shows exactly the model's resolution (here about 15 km, so at global scale they merge into a smooth field).
# - A perceptually uniform colour map: `viridis`, instead of a white-to-red scale where white is also the missing-value colour.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pc = ux_cells(ax, uda, "viridis", 55, 100)
pc.set_transform(ccrs.PlateCarree())
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="white")
ax.spines["geo"].set_visible(False)
fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, label="Surface pressure (units as in file / 1000)")
ax.set_title(f"Surface pressure, {sp.size:,} MPAS cells", loc="left", fontweight="bold")
fig.savefig(FIG / "mpas_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs `sfXArray`/`sfYArray` and `TriangularMesh` to draw point data; UXarray turns the points into an actual grid (`Grid.from_points`) that
#   can then be used for weighted means, remapping or plotting.
# - `get_r2d` → `np.rad2deg`.
# - The pressure units are not stated in the file; the plot says so rather than guessing.
