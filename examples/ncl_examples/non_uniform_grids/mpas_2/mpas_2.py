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
# # mpas_2: the edges of an MPAS-Ocean mesh
#
# Python version of NCL's [`mpas_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mpas_2.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Drawing a subset of an MPAS-O (ocean) grid, as polylines on a map
# - Cylindrical equidistant and north polar stereographic maps
#
# `MPASOcean60km.nc` has 114,540 cells, 349,339 edges and 234,610 vertices, with the full mesh connectivity. NCL loops over the edges and
# calls `gsn_polyline` for each one inside the map window; here the segments go into one `LineCollection`.
# Tiers: UXarray (build the mesh and derive its edges) → xarray (select edges) → numpy (the segments).
#
# **Data:** this file is not on the NCL website. It came from Dennis Shea's directories, where it is stored as `MPASOcean60km.nc.gz`;
# `gunzip` it and point `$HACKN_DATA` at the folder.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
from matplotlib.collections import LineCollection

from hackn.data import open_dataset
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("MPASOcean60km.nc", decode_times=False)
lon_v = np.rad2deg(ds["lonVertex"].values)          # NCL: * get_r2d("double")
lat_v = np.rad2deg(ds["latVertex"].values)
voe = ds["verticesOnEdge"].values - 1                # NCL/Fortran indices count from 1
print(ds.sizes["nCells"], "cells,", ds.sizes["nEdges"], "edges,", ds.sizes["nVertices"], "vertices")

# %% [markdown]
# ## Tier 1: UXarray
# Build the mesh from its topology: nodes are the MPAS vertices, faces are the cells (`verticesOnCell`). That array is padded out to
# `maxEdges = 10` columns, but the padding is **not** zero in this file, so each row has to be cut at `nEdgesOnCell` before it is given to UXarray.
# UXarray then derives the edges itself, and we can compare them with the `verticesOnEdge` that MPAS wrote.

# %%
voc = ds["verticesOnCell"].values - 1
voc[np.arange(voc.shape[1])[None, :] >= ds["nEdgesOnCell"].values[:, None]] = -1
grid = ux.Grid.from_topology(node_lon=lon_v, node_lat=lat_v, face_node_connectivity=voc, fill_value=-1)
ux_edges = grid.edge_node_connectivity.values
print(grid.n_face, "faces,", grid.n_edge, "edges derived by UXarray;", ds.sizes["nEdges"], "edges in the file")

pairs = lambda a: {tuple(r) for r in np.sort(a, axis=1)}
only_file = pairs(voe) - pairs(ux_edges)
only_ux = pairs(ux_edges) - pairs(voe)
print("edges only in the file:", len(only_file), "| edges only in UXarray:", len(only_ux))

# %% [markdown]
# ## Tier 2: xarray
# NCL's test, written once: an edge is drawn if either end lies inside the longitude range *and* either end lies inside the latitude range
# (the two `any` tests are independent, so this is slightly looser than "an end inside the box"). For the polar map the test is "either end north of 70°N".
# The first step, taking the end points of every edge from the vertex arrays, is fancy indexing.

# %%
import xarray as xr
e = xr.Dataset({"lon0": ("edge", lon_v[voe[:, 0]]), "lon1": ("edge", lon_v[voe[:, 1]]),
                "lat0": ("edge", lat_v[voe[:, 0]]), "lat1": ("edge", lat_v[voe[:, 1]])})
LON0, LON1, LAT0, LAT1 = -60, 0, 0, 40
inside = lambda v, lo, hi: (v >= lo) & (v <= hi)
in_box = (inside(e.lon0, LON0, LON1) | inside(e.lon1, LON0, LON1)) & (inside(e.lat0, LAT0, LAT1) | inside(e.lat1, LAT0, LAT1))
in_polar = (e.lat0 >= 70) | (e.lat1 >= 70)
print("edges in the box:", int(in_box.sum()), "| edges north of 70N:", int(in_polar.sum()))

# %% [markdown]
# ## Tier 3: numpy
# The segments. An edge whose ends are on opposite sides of the date line would be drawn the long way round, so NCL subtracts 360 from the
# eastern end (`ii0`, `ii1` in the script). Same here.

# %%
def segments(sel):
    x0, x1 = e.lon0.values[sel], e.lon1.values[sel]
    y0, y1 = e.lat0.values[sel], e.lat1.values[sel]
    far = np.abs(x0 - x1) > 180
    west_first = x0 > x1                      # NCL's ii0: start is the eastern end; ii1: the end is
    x0, x1 = np.where(far & west_first, x0 - 360, x0), np.where(far & ~west_first, x1 - 360, x1)
    return np.stack([np.stack([x0, y0], -1), np.stack([x1, y1], -1)], axis=1)

seg_box, seg_polar = segments(in_box.values), segments(in_polar.values)
# every segment now spans less than 180 degrees of longitude
assert (np.abs(seg_box[:, 0, 0] - seg_box[:, 1, 0]) < 180).all() and (np.abs(seg_polar[:, 0, 0] - seg_polar[:, 1, 0]) < 180).all()
# UXarray's edge set is the file's edge set
assert len(only_file) == 0 and len(only_ux) == 0
print(seg_box.shape, seg_polar.shape)

# %% [markdown]
# **Agreement.** The 349,339 edges UXarray derives from the cell topology are exactly the edges in `verticesOnEdge` (same vertex pairs, order aside),
# so the two descriptions of the mesh agree. The picture uses the file's edges, as NCL does.

# %% [markdown]
# ## Plot 1: NCL look
# Tan land, no ocean fill, navy lines, the file name as the title. NCL draws both maps from one script by flipping `POLAR_MAP`; both are shown.

# %%
land = cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="tan", edgecolor="black", lw=0.5)
def circle_boundary(ax):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.cos(t), np.sin(t)]) * 0.5 + 0.5), transform=ax.transAxes)

with ncl_style():
    fig = plt.figure(figsize=(7, 5.6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.set_extent([LON0, LON1, LAT0, LAT1], ccrs.PlateCarree())
    ax.add_feature(land, zorder=2)
    ax.add_collection(LineCollection(seg_box, colors="navy", linewidths=0.6, transform=ccrs.PlateCarree(), zorder=1))
    ncl_map_ticks(ax, lon_step=10, lat_step=10)
    ncl_titles(ax, main="MPASOcean60km.nc")
    fig.savefig(FIG / "mpas_2_ncl.png")

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 70, 90], ccrs.PlateCarree())
    circle_boundary(ax)
    ax.add_feature(land, zorder=2)
    ax.add_collection(LineCollection(seg_polar, colors="navy", linewidths=0.6, transform=ccrs.PlateCarree(), zorder=1))
    ncl_titles(ax, main="MPASOcean60km.nc")
    fig.savefig(FIG / "mpas_2_polar_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Fill the cells, coloured by size** (`sqrt(areaCell)`, a length in km), with the edges as hairlines. The "60 km" in the file name is a nominal
#   spacing: the cells actually span a narrow range, and the colours show *where* they are smaller or larger. Navy lines on white cannot show that.
#   Cells are smallest (about 52 km against 57 km) around two points, 30°W 26°N and the pole; the first has a pentagonal outline. That is what a
#   spherical centroidal Voronoi mesh seeded from an icosahedron would be expected to do around its twelve vertices, but this notebook does not check how the mesh was made.
# - Land in light grey with a thin outline, so the mesh is the subject. Both views share one colour scale and one colour bar.
# - Cell counts in the titles say how much of the 114,540-cell mesh is on show.

# %%
cell_lon, cell_lat = np.rad2deg(ds["lonCell"].values), np.rad2deg(ds["latCell"].values)
cell_lon = (cell_lon + 180) % 360 - 180
size_km = np.sqrt(ds["areaCell"].values) / 1000
n_v = ds["nEdgesOnCell"].values

def cell_polys(sel):
    """Polygons (lon, lat) of the cells `sel`; a polygon that straddles the date line is moved to 0..360."""
    polys = []
    for c in np.flatnonzero(sel):
        v = voc[c, : n_v[c]]
        x, y = lon_v[v], lat_v[v]
        if x.max() - x.min() > 180:
            x = x % 360
        polys.append(np.column_stack([x, y]))
    return polys

cell_box = (cell_lon >= LON0 - 3) & (cell_lon <= LON1 + 3) & (cell_lat >= LAT0 - 3) & (cell_lat <= LAT1 + 3)
cell_polar = cell_lat >= 67
from matplotlib.collections import PolyCollection
vmin, vmax = np.percentile(size_km, [1, 99])
fig = plt.figure(figsize=(11, 5), layout="constrained")
ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.NorthPolarStereo())
for ax, sel in ((ax1, cell_box), (ax2, cell_polar)):
    pc = PolyCollection(cell_polys(sel), array=size_km[sel], cmap="viridis", edgecolors="0.25", linewidths=0.15, transform=ccrs.PlateCarree(), zorder=1)
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="0.88", edgecolor="0.4", lw=0.4), zorder=2)
ax1.set_extent([LON0, LON1, LAT0, LAT1], ccrs.PlateCarree())
ax1.gridlines(draw_labels=True, lw=0.3, color="0.6", xlocs=range(-60, 1, 10), ylocs=range(0, 41, 10))
ax2.set_extent([-180, 180, 70, 90], ccrs.PlateCarree())
circle_boundary(ax2)
ax2.gridlines(lw=0.3, color="0.6")
ax1.set_title(f"Subtropical Atlantic: {cell_box.sum():,} cells drawn", loc="left", fontweight="bold")
ax2.set_title(f"North of 67°N: {cell_polar.sum():,} cells drawn", loc="left", fontweight="bold")
fig.colorbar(pc, ax=[ax1, ax2], orientation="horizontal", shrink=0.5, pad=0.03, extend="both", label="Cell size, sqrt(area) (km)")
fig.suptitle("MPAS-Ocean 60 km mesh", fontweight="bold")
fig.savefig(FIG / "mpas_2_better.png", dpi=150)
print(f"cell size: 1st-99th percentile {vmin:.0f}-{vmax:.0f} km; min {size_km.min():.0f}, max {size_km.max():.0f}")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_polyline` in a loop (NCL's own comment: "extremely slow") becomes a single `LineCollection`; the speed-up NCL added later with `gsSegments` is what this does naturally.
# - NCL's one-based `verticesOnEdge` indices become zero-based; `get_r2d` is `np.rad2deg`.
# - `mpDataBaseVersion = "MediumRes"` has no exact equivalent; Natural Earth 50 m land is used. `"tan"` is matplotlib's `tan`.
# - The land is drawn above the lines here; I did not check NCL's draw order, so the first plot may differ from NCL's where edges cross the coast.
# - `verticesOnCell` looks zero-padded but is not (the unused columns hold other numbers), so the `nEdgesOnCell` cut above is needed before UXarray
#   can use it. With a plain slice to six columns UXarray derived 7 spurious extra edges.
