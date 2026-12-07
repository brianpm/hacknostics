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
# # topo_5: land and ocean from a subset of the 1' ETOPO1 grid
#
# Python version of NCL's [`topo_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/topo_5.ncl)
# (gallery page: [Topography](https://www.ncl.ucar.edu/Applications/topo.shtml)).
#
# **Concepts illustrated**
# - Drawing two topographic maps from a subset (30°S to 30°N, 60°W to 60°E) of 1' data
# - Two colour maps and two sets of contour levels on one frame: land elevations above, ocean depths below
# - Using `cnFillPalette` to assign a colour table to the contours
#
# Tiers: UXarray → xarray → numpy.
#
# **Data caveat.** NCL reads `ETOPO1_Bed_c_gmt4.grd.nc` (ETOPO1 bedrock, *cell*-registered). That file could not be found. The only ETOPO1 bedrock file available is
# `ETOPO1_Bedrock.nc`, from Dennis Shea's directories (stored as `.nc.gz`), whose attributes say it was converted from `ETOPO1_Bed_g_gmt4.grd`: the same
# 1 arc-minute product, but *grid*-registered (10801 x 21601 points on the whole degrees, instead of 10800 x 21600 cell centres half a minute off them).
# The elevations are the same model sampled half a cell differently, so the maps below agree with NCL's to the eye but not value for value.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.contour import nice_mnmxintvl
from hackn.data import open_dataset
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
MINLAT, MAXLAT, MINLON, MAXLON = -30, 30, -60, 60
EXT = [MINLON, MAXLON, MINLAT, MAXLAT]
z = open_dataset("ETOPO1_Bedrock.nc")["z"].sel(lat=slice(MINLAT, MAXLAT), lon=slice(MINLON, MAXLON)).load()   # NCL: a->z({minlat:maxlat},{minlon:maxlon})
print(dict(z.sizes), f"{z.min().item():.0f} to {z.max().item():.0f} m")

# %% [markdown]
# ## Tiers
# What is the area-weighted mean elevation of this window, and what fraction of it is land? The UXarray tier averages 5 x 5 blocks (5') and uses true face
# areas; the grid-registered file has a point on each boundary, so the blocks are trimmed to 720 x 1440. xarray and numpy use all points with cos(latitude) weights.
# The mean is linear, so it survives the averaging almost exactly; the land fraction does not, because it depends on where the coastline falls.

# %%
w = np.cos(np.deg2rad(z.lat.astype("float64")))
mean_xr = float(z.weighted(w).mean())
mean_np = float((z.values.mean(axis=1) * w.values).sum() / w.values.sum())
land_xr = float((z > 0).weighted(w).mean())

coarse = z.coarsen(lat=5, lon=5, boundary="trim").mean()
lat5 = MINLAT + (np.arange(coarse.sizes["lat"]) + 0.5) * 5 / 60
lon5 = MINLON + (np.arange(coarse.sizes["lon"]) + 0.5) * 5 / 60
grid = ux.Grid.from_structured(lon=lon5, lat=lat5)
uz = ux.UxDataArray(coarse.values.ravel(), dims=["n_face"], uxgrid=grid, name="z")
mean_ux = float(uz.weighted_mean())
land_ux = float((uz > 0).astype("float64").weighted_mean())

np.testing.assert_allclose(mean_xr, mean_np, rtol=1e-9)
assert abs(mean_ux - mean_xr) < 0.02 * abs(mean_xr) and abs(land_ux - land_xr) < 0.02
print(f"mean elevation: xarray {mean_xr:.1f} m, numpy {mean_np:.1f} m, UXarray (5') {mean_ux:.1f} m;   land fraction: xarray {land_xr:.3f}, UXarray {land_ux:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# NCL draws two maps with different palettes and panels them 2 x 1.
# - **Land**: values below -90 m are missing; `OceanLakeLandSnow(3:)`; levels from `nice_mnmxintvl(min, max, 18)` with a spacing one eighth of the nice one; the missing (ocean) area is blue.
# - **Ocean**: values of 0 m and above are missing and show as tan; a 127-colour table that the script defines inline (copied below), levels chosen the same way.
# As in `topo_3`, NCL paints the ocean and land from the map's polygons; here the masked cells themselves are blue or tan, so coasts follow the data.

# %%
OCEAN_RGB = [
    (0, 123, 3), (0, 119, 5), (0, 117, 7), (0, 114, 8), (0, 110, 10), (0, 107, 12), (0, 105, 15), (0, 102, 17),
    (0, 100, 17), (0, 96, 21), (0, 94, 22), (0, 89, 24), (0, 88, 26), (0, 84, 28), (0, 82, 29), (0, 77, 33),
    (0, 75, 35), (0, 73, 35), (0, 68, 38), (0, 66, 40), (0, 63, 42), (0, 61, 43), (0, 56, 47), (0, 54, 49),
    (0, 51, 51), (0, 49, 52), (0, 45, 54), (0, 42, 56), (0, 38, 59), (0, 37, 59), (0, 33, 63), (0, 29, 65),
    (0, 26, 66), (0, 24, 68), (0, 21, 70), (0, 17, 73), (0, 16, 73), (0, 12, 77), (0, 8, 79), (0, 5, 80),
    (0, 3, 82), (0, 0, 84), (0, 3, 86), (0, 5, 89), (0, 7, 89), (0, 12, 93), (0, 15, 94), (0, 17, 96),
    (0, 21, 98), (0, 24, 100), (0, 26, 103), (0, 29, 105), (0, 31, 105), (0, 35, 109), (0, 38, 110), (0, 42, 112),
    (0, 45, 114), (0, 47, 117), (0, 51, 119), (0, 54, 121), (0, 55, 121), (0, 59, 124), (0, 63, 126), (0, 66, 128),
    (0, 68, 130), (0, 72, 133), (0, 75, 135), (0, 77, 137), (0, 80, 138), (0, 84, 140), (0, 86, 142), (0, 89, 144),
    (0, 93, 147), (0, 96, 149), (0, 97, 149), (0, 102, 153), (0, 105, 154), (0, 107, 156), (0, 110, 158), (0, 114, 161),
    (0, 117, 163), (0, 119, 165), (0, 123, 167), (0, 126, 168), (3, 128, 170), (8, 131, 172), (15, 135, 175), (21, 137, 177),
    (26, 140, 179), (33, 144, 181), (35, 145, 181), (45, 149, 184), (51, 153, 186), (56, 156, 188), (63, 158, 191), (68, 161, 193),
    (75, 165, 195), (80, 168, 196), (86, 170, 198), (93, 174, 200), (98, 177, 202), (105, 179, 205), (110, 182, 207), (117, 186, 209),
    (123, 188, 211), (128, 191, 212), (131, 193, 214), (140, 198, 216), (147, 200, 219), (153, 204, 221), (158, 207, 223), (165, 209, 225),
    (170, 212, 226), (177, 216, 228), (182, 219, 230), (188, 221, 232), (195, 225, 235), (200, 228, 237), (207, 230, 239), (212, 233, 240),
    (219, 237, 242), (225, 239, 244), (228, 241, 246), (237, 246, 249), (242, 249, 251), (249, 251, 253), (255, 255, 255),
]
ocean_colors = np.array(OCEAN_RGB) / 255.0
assert len(ocean_colors) == 127

def levels_and_cmap(a, palette):
    lo, hi, step = nice_mnmxintvl(float(a.min()), float(a.max()), 18)
    levels = np.arange(lo, hi + 1e-6, step / 8) + 0.0       # + 0.0 turns -0.0 into 0.0 for the labels
    return levels, mcolors.ListedColormap(ncl_palette(palette, len(levels) + 1)), step

land = z.where(z >= -90)
ocean = z.where(z < 0)
lev_l, cm_l, step_l = levels_and_cmap(land, np.asarray(cmaps.OceanLakeLandSnow.colors)[3:])
lev_o, cm_o, step_o = levels_and_cmap(ocean, ocean_colors)
cm_l.set_bad("blue")
cm_o.set_bad("tan")
for cm in (cm_l, cm_o):
    cm.set_under(cm(0))
    cm.set_over(cm(cm.N - 1))
print(f"land: step {step_l:g}, {len(lev_l)} levels;  ocean: step {step_o:g}, {len(lev_o)} levels")

with ncl_style():
    fig, axs = plt.subplots(2, 1, figsize=(8, 9), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
    for ax, a, levels, cm in ((axs[0], land, lev_l, cm_l), (axs[1], ocean, lev_o, cm_o)):
        im = ax.imshow(np.ma.masked_invalid(a.values[::-1]), extent=[MINLON, MAXLON, MINLAT, MAXLAT], cmap=cm, norm=mcolors.BoundaryNorm(levels, cm.N, extend="both"),
                       transform=ccrs.PlateCarree(), interpolation="nearest")
        ax.set_extent(EXT, ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.8)
        ncl_map_ticks(ax, lon_step=20, lat_step=10)
        cb = fig.colorbar(im, ax=ax, orientation="vertical", shrink=0.9, pad=0.04, ticks=levels[::16], format="%g")
        cb.minorticks_off()
        cb.ax.tick_params(length=0)
    fig.suptitle("ETOPO1_Bedrock.nc (elevation in meters)", fontsize=14)
    fig.savefig(FIG / "topo_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One map, one scale.** Two panels with two unrelated colour tables force the reader to compare a green-brown and a blue-green-white scale by their labels. One map with
#   ocean ramp and land ramp joined at 0 m (`TwoSlopeNorm`) shows the whole data set and the coastline once.
# - **Hillshading** at the full 1' resolution; in this window it brings out the Andes, the Mid-Atlantic Ridge, the East African rift and the Congo basin.
# - The ocean ramp runs from pale (shallow) to dark (deep). The NCL ocean table starts green, goes through blue and ends white, which puts the *deepest* water in dark green and the shallowest in white.

# %%
from matplotlib.colors import LightSource, TwoSlopeNorm
tn = TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=6000)
topo_cmap = mcolors.ListedColormap(np.vstack([plt.cm.Blues_r(np.linspace(0.05, 0.85, 128)), plt.cm.terrain(np.linspace(0.25, 1.0, 128))]))
rgb = LightSource(azdeg=315, altdeg=45).shade(z.values[::-1], cmap=topo_cmap, norm=tn, vert_exag=0.03, blend_mode="soft")
fig = plt.figure(figsize=(10, 5.6), layout="constrained")
ax = fig.add_subplot(projection=ccrs.PlateCarree())
ax.imshow(rgb, extent=[MINLON, MAXLON, MINLAT, MAXLAT], transform=ccrs.PlateCarree(), interpolation="nearest")
ax.set_extent(EXT, ccrs.PlateCarree())
ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.6, xlocs=range(-60, 61, 20), ylocs=range(-30, 31, 10))
fig.colorbar(plt.cm.ScalarMappable(norm=tn, cmap=topo_cmap), ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, extend="both", label="Elevation (m)")
ax.set_title("ETOPO1 topography and bathymetry, 30°S to 30°N", loc="left", fontweight="bold")
fig.savefig(FIG / "topo_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_panel` of two plots → `plt.subplots(2, 1)`; the panel title is `fig.suptitle`. `lbOrientation = "Vertical"` → `orientation="vertical"`.
# - `mpOceanFillColor = "blue"` / `mpLandFillColor = "tan"` (map polygons, drawn after the contours) → the masked cells themselves are blue / tan (`set_bad`).
# - `ETOPO1_Bed_c_gmt4.grd.nc` (cell-registered) is replaced by the grid-registered `ETOPO1_Bedrock.nc`; see the caveat at the top.
# - `cmap(3:,:)` → slicing the `cmaps` array; the 127-colour ocean table is copied from the NCL script.
# - `nice_mnmxintvl` is `hackn.contour.nice_mnmxintvl` (written from NCL's documentation, not verified against NCL's output).
