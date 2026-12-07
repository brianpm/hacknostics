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
# # mpas_4: sea surface height on an MPAS-Ocean mesh
#
# Python version of NCL's [`mpas_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mpas_4.ncl)
# (gallery page: [Non-uniform Grids](https://www.ncl.ucar.edu/Applications/nonuniform.shtml)).
#
# **Concepts illustrated**
# - Raster-filled contours of `ssh` on an MPAS-O (ocean) grid
# - 254 evenly spaced levels between the data minimum and maximum, with the labelbar showing every 25th
# - The same field on a zoomed map and a polar map (NCL's `ZOOM` and `POLAR_MAP` switches)
#
# `MPASOcean60km.nc` has 114,540 ocean cells, 70 % of the sphere by area (the land cells are not in the mesh) and one time step of `ssh` (m).
# Tiers: UXarray → xarray → numpy, shown on the area-weighted global-ocean mean of `ssh`.
#
# **Data:** not on the NCL website; taken from Dennis Shea's directories (`MPASOcean60km.nc.gz`, unzip it and point `$HACKN_DATA` at the folder).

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

from hackn.data import open_dataset
from hackn.maps import mpas_to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("MPASOcean60km.nc", decode_times=False)
ssh = ds["ssh"].isel(Time=0)                         # "Only one timestep on file"
print(f"ssh {ssh.min().item():.3f} to {ssh.max().item():.3f} m on {ssh.size} cells; no missing values: {not ssh.isnull().any().item()}")

# %% [markdown]
# ## Tier 1: UXarray
# `mpas_to_ux` (in `hackn.maps`) builds the mesh from `verticesOnCell`, cutting each row at `nEdgesOnCell` (the unused columns are not zero in this file).
# The faces are the cells, so `ssh` is a face variable and `weighted_mean()` weights by the area UXarray computes for each polygon.

# %%
grid = mpas_to_ux(ds)
uda = ux.UxDataArray(ssh.values, dims=["n_face"], uxgrid=grid, name="ssh")
mean_ux = float(uda.weighted_mean())
print(f"{grid.n_face} faces; area-weighted mean ssh (UXarray) {mean_ux:.5f} m")

# %% [markdown]
# ## Tier 2: xarray
# MPAS writes each cell's area (`areaCell`, m², on the model's sphere of radius 6,371,220 m), so xarray can weight with it directly.

# %%
mean_xr = float(ssh.weighted(ds["areaCell"]).mean())
print(f"area-weighted mean ssh (xarray, areaCell) {mean_xr:.5f} m;  unweighted {float(ssh.mean()):.5f} m")

# %% [markdown]
# ## Tier 3: numpy
# The same weighted mean as one dot product.

# %%
a = ds["areaCell"].values
mean_np = float((ssh.values * a).sum() / a.sum())
print(f"area-weighted mean ssh (numpy) {mean_np:.5f} m")

# %%
np.testing.assert_allclose(mean_xr, mean_np, atol=1e-12)   # the mean is ~0, so an absolute tolerance
np.testing.assert_allclose(mean_ux, mean_xr, atol=1e-9)
assert abs(float(ssh.mean())) > 1e-3        # only the unweighted mean is visibly different
print("UXarray differs from areaCell weighting by", f"{abs(mean_ux - mean_xr):.2e} m")

# %% [markdown]
# **Agreement.** All three area-weighted means are zero to rounding error (about 1e-17 m), so UXarray's own polygon areas and MPAS's `areaCell` give the same weights
# to well within what matters here. The file's `ssh` is evidently an anomaly with the area-weighted ocean mean already removed; the *unweighted* mean is 0.0026 m, which is the
# size of error you make by ignoring the cell areas. That is why the assertions use an absolute tolerance: a relative one is meaningless around zero.

# %% [markdown]
# ## Plot 1: NCL look
# NCL's levels are `fspan(min, max, 254)`, a palette of `NCV_jet`, raster fill, and land (`wheat2`) drawn *after* the contours (`mpFillDrawOrder = "PostDraw"`), with a labelbar
# that prints every 25th level to two decimals. Cells that straddle the date line are split into two pieces (`periodic_elements="split"`), so there is no seam.

# %%
levels = np.linspace(ssh.min().item(), ssh.max().item(), 254)
palette = ncl_palette(np.asarray(cmaps.NCV_jet.colors), len(levels) + 1)
cmap = mcolors.ListedColormap(palette[1:-1], over=palette[-1], under=palette[0])
norm = mcolors.BoundaryNorm(levels, cmap.N)

def cells(ax, cmap, norm):
    pc = uda.to_polycollection(periodic_elements="split")
    pc.set_cmap(cmap)
    pc.set_norm(norm)
    pc.set_array(np.asarray(pc.get_array()))
    pc.set_transform(ccrs.PlateCarree())
    pc.set_antialiased(False)
    ax.add_collection(pc)
    return pc

wheat2 = cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="#eed8ae", edgecolor="black", lw=0.5)

def circle_boundary(ax):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.cos(t), np.sin(t)]) * 0.5 + 0.5), transform=ax.transAxes)

def ncl_figure(proj, extent, name, polar=False, lon_step=60, lat_step=30, figsize=(9, 6), stride=25, bar=0.75):
    with ncl_style():
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection=proj)
        pc = cells(ax, cmap, norm)
        ax.add_feature(wheat2, zorder=3)
        ax.set_extent(extent, ccrs.PlateCarree())
        if polar:
            circle_boundary(ax)
        else:
            ncl_map_ticks(ax, lon_step, lat_step)
        ncl_titles(ax, main="MPASOcean60km.nc (RasterFill)")
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", location="bottom", pad=0.1, shrink=bar, aspect=30, ticks=levels[::stride], drawedges=False)
        cb.ax.set_xticklabels([f"{v:.2f}" for v in levels[::stride]])
        cb.minorticks_off()
        cb.ax.tick_params(length=0)
        fig.savefig(FIG / name)
    plt.close(fig)

ncl_figure(ccrs.PlateCarree(), (-180, 180, -90, 90), "mpas_4_ncl.png")
ncl_figure(ccrs.PlateCarree(), (-70, 15, 0, 60), "mpas_4_zoom_ncl.png", lon_step=10, lat_step=10, figsize=(8, 6))
ncl_figure(ccrs.NorthPolarStereo(), (-180, 180, 70, 90), "mpas_4_polar_ncl.png", polar=True, figsize=(6.5, 6.5), stride=50, bar=1.0)

# %% [markdown]
# ## Plot 2: a better version
# - **A diverging colour map centred on zero**, since SSH is a signed anomaly. `NCV_jet` has no neutral point and its bright green/yellow band falls
#   on small values; the eye reads those as important. `RdBu_r` makes "above" and "below" the mean sea level immediately readable, and, unlike jet, is legible in greyscale.
# - **A symmetric range from the 1st and 99th percentiles** (±1.74 m), not the data min and max, and 254 levels is far more than an eye can tell apart: the colour scale is continuous, with arrows for the values beyond it.
# - A Robinson projection for the global view, with the zoom (North Atlantic) beside it; both use one colour bar.
# - The edges of the land are a thin grey line, not black, so they do not compete with the field.

# %%
lim = float(np.percentile(np.abs(ssh.values), 99))
fig = plt.figure(figsize=(12, 4.6), layout="constrained")
ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.Robinson())
ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
bnorm = mcolors.Normalize(-lim, lim)
for ax in (ax1, ax2):
    pc = cells(ax, "RdBu_r", bnorm)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="0.85", edgecolor="0.45", lw=0.3), zorder=3)
ax1.set_global()
ax1.spines["geo"].set_visible(False)
ax2.set_extent((-70, 15, 0, 60), ccrs.PlateCarree())
ax2.gridlines(draw_labels=True, lw=0.3, color="0.6", xlocs=range(-70, 16, 10), ylocs=range(0, 61, 10))
ax1.set_title("Global ocean", loc="left", fontweight="bold")
ax2.set_title("North Atlantic", loc="left", fontweight="bold")
fig.colorbar(pc, ax=[ax1, ax2], orientation="horizontal", shrink=0.5, pad=0.03, extend="both", label="Sea surface height (m)")
fig.savefig(FIG / "mpas_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `RasterFill` with `sfXArray`/`sfYArray` samples the cell centres on a raster; here each cell is drawn as the polygon it is, which is what NCL's own `mpas_cell_4.ncl` ("a nicer looking but slower version") does with `CellFill`. The first plot is therefore closer to that script than to the raster look.
# - `NCV_jet` comes from `cmaps`. It has 256 colours; 255 fill regions are needed (254 levels plus one more), so it is thinned with `ncl_palette` as NCL does.
# - The ssh units are not stated in the file; the plots assume metres (typical MPAS-O output, not verified).
# - `lbLabelStride = 25` becomes `ticks=levels[::25]` (every 50th on the narrow polar plot, where every 25th overlap).
# - The white patches (Mediterranean, Black Sea, Hudson Bay, parts of the Antarctic coast) are places with no cell in this ocean mesh and no land in the Natural Earth fill.
