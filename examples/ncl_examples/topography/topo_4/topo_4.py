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
# # topo_4: 2' topography zoomed in on Australia
#
# Python version of NCL's [`topo_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/topo_4.ncl)
# (gallery page: [Topography](https://www.ncl.ucar.edu/Applications/topo.shtml)).
#
# **Concepts illustrated**
# - Zooming in on a topographic map (45°S to 6°S, 110°E to 155°E) from the 2' ETOPO2 data. NCL's description says "Australia and New Zealand", but this window ends at 155°E and New Zealand (about 166 to 179°E) is outside it; the script's `draw_topo_map(wks,-45,-6,110,155)` is what is translated.
# - `RasterFill` instead of `MeshFill` (`topo_3`), for comparison
# - Ocean filled `LightBlue` after the contours, country boundaries drawn
#
# Tiers: UXarray → xarray → numpy. **Data:** `ETOPO2_GLOBAL_2_ELEVATION.nc` came from Dennis Shea's directories (`.nc.gz`); unzip it and point `$HACKN_DATA` at the folder.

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
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
MINLAT, MAXLAT, MINLON, MAXLON = -45, -6, 110, 155
EXT = [MINLON, MAXLON, MINLAT, MAXLAT]
full = open_dataset("ETOPO2_GLOBAL_2_ELEVATION.nc")["ELEV"].rename(LAT="lat", LON="lon")
elev = full.sel(lat=slice(MINLAT, MAXLAT), lon=slice(MINLON, MAXLON)).load()   # NCL: a->ELEV({minlat:maxlat},{minlon:maxlon})
print(dict(elev.sizes), f"{elev.min().item():.0f} to {elev.max().item():.0f} m")

# %% [markdown]
# ## Tiers
# A question about the region: what fraction of the box is above sea level, and what is the mean height of the land? Land fraction uses cos(latitude) weights.
# The UXarray tier averages 5 x 5 blocks (10') and uses the true face areas of the structured grid; xarray and numpy use the full 2' data. Averaging before testing `> 0`
# moves the coast, so the fractions agree to about a percent.

# %%
w = np.cos(np.deg2rad(elev.lat.astype("float64")))     # the file stores float32 coordinates
frac_xr = float((elev > 0).weighted(w).mean())
frac_np = float(((elev.values > 0).mean(axis=1) * w.values).sum() / w.values.sum())
mean_land_xr = float(elev.where(elev > 0).weighted(w).mean())

coarse = elev.astype("float32").coarsen(lat=5, lon=5, boundary="trim").mean()
grid = ux.Grid.from_structured(lon=coarse.lon.values, lat=coarse.lat.values)
uelev = ux.UxDataArray(coarse.values.ravel(), dims=["n_face"], uxgrid=grid, name="elev")
frac_ux = float((uelev > 0).astype("float64").weighted_mean())

np.testing.assert_allclose(frac_xr, frac_np, rtol=1e-6)
assert abs(frac_ux - frac_xr) < 0.02
print(f"land fraction of the box: xarray {frac_xr:.4f}, numpy {frac_np:.4f}, UXarray (10') {frac_ux:.4f}; mean land elevation {mean_land_xr:.0f} m")

# %% [markdown]
# ## Plot 1: NCL look
# As in `topo_3`: values below -100 m are missing, levels from 0 to the "nice" top in steps of one eighth of the nice spacing, `OceanLakeLandSnow(2:)`, ocean `LightBlue`.
# NCL draws the ocean fill from the map's polygons; here the missing (below -100 m) cells are light blue, so the coast sits where the data cross -100 m, not at the map's coastline.
# Country boundaries come from Natural Earth (NCL's `Earth..4` data set with `AllBoundaries`).

# %%
masked = elev.where(elev >= -100)
lo, hi, step = nice_mnmxintvl(float(masked.min()), float(masked.max()), 18)
levels = np.arange(0, hi + 1e-6, step / 8)
palette = np.asarray(cmaps.OceanLakeLandSnow.colors)[2:]
print(f"nice levels: step {step:g}, top {hi:g}; {len(levels)} levels")
cmap = mcolors.ListedColormap(ncl_palette(palette, len(levels) + 1))
cmap.set_bad("lightblue")
cmap.set_under(cmap(0))
norm = mcolors.BoundaryNorm(levels, cmap.N, extend="both")
with ncl_style():
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    im = ax.imshow(np.ma.masked_invalid(masked.values[::-1]), extent=[MINLON, MAXLON, MINLAT, MAXLAT], cmap=cmap, norm=norm,
                   transform=ccrs.PlateCarree(), interpolation="nearest")
    ax.set_extent(EXT, ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=1.5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=1.0, ls=(0, (4, 2)))
    ncl_map_ticks(ax, lon_step=10, lat_step=10)
    ncl_titles(ax, main="ETOPO2_GLOBAL_2_ELEVATION.nc", left="elevation", right="m")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8, pad=0.08, ticks=levels[::16], format="%g")
    cb.minorticks_off()
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "topo_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Keep the sea floor** (the Tasman Sea basin, the Java Trench, the Great Barrier Reef shelf), with ocean and land on separate colour ramps that step at 0 m, so the coast reads without an outline.
# - **Hillshading** at the full 2' resolution: at this zoom the relief is the point of the map.
# - Country boundaries as a thin grey line rather than a thick dashed one.

# %%
from matplotlib.colors import LightSource, TwoSlopeNorm
tn = TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=4500)
topo_cmap = mcolors.ListedColormap(np.vstack([plt.cm.Blues_r(np.linspace(0.05, 0.85, 128)), plt.cm.terrain(np.linspace(0.25, 1.0, 128))]))
rgb = LightSource(azdeg=315, altdeg=45).shade(elev.values[::-1], cmap=topo_cmap, norm=tn, vert_exag=0.03, blend_mode="soft")
fig = plt.figure(figsize=(8.5, 6.8), layout="constrained")
ax = fig.add_subplot(projection=ccrs.PlateCarree())
ax.imshow(rgb, extent=[MINLON, MAXLON, MINLAT, MAXLAT], transform=ccrs.PlateCarree(), interpolation="nearest")
ax.set_extent(EXT, ccrs.PlateCarree())
ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, color="0.3")
ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.6, xlocs=range(110, 156, 10), ylocs=range(-40, -5, 10))
fig.colorbar(plt.cm.ScalarMappable(norm=tn, cmap=topo_cmap), ax=ax, orientation="horizontal", shrink=0.7, pad=0.03, extend="both", label="Elevation (m)")
ax.set_title("Australia: ETOPO2, hillshaded", loc="left", fontweight="bold")
fig.savefig(FIG / "topo_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `RasterFill` and `MeshFill` coincide for a regular grid; both are `imshow(..., interpolation="nearest")` here, which is why `topo_3` and this example share their code.
# - NCL sets `mpCenterLonF` to the middle of the window; a plain PlateCarree map is enough here, since the window does not cross the date line.
# - NCL's `mpDataSetName = "Earth..4"` boundaries are not available in Python; Natural Earth 50 m coastlines and borders are used and differ in detail.
# - `nice_mnmxintvl` is `hackn.contour.nice_mnmxintvl` (written from NCL's documentation, not verified against NCL's output).
