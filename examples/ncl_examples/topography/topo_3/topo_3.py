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
# # topo_3: global topography from the 2' ETOPO2 file
#
# Python version of NCL's [`topo_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/topo_3.ncl)
# (gallery page: [Topography](https://www.ncl.ucar.edu/Applications/topo.shtml)).
#
# **Concepts illustrated**
# - Drawing a topographic map from 2' data (5401 x 10801 points, 58 million values)
# - `OceanLakeLandSnow` colour table; land values only, the ocean filled in light blue
# - "Nice" contour levels chosen from the data range
#
# NCL masks every value below -100 m and relies on the map's ocean fill to colour the sea. Tiers: UXarray → xarray → numpy.
#
# **Data:** `ETOPO2_GLOBAL_2_ELEVATION.nc` is not served by the NCL website any more. It came from Dennis Shea's directories (stored as `.nc.gz`);
# unzip it and point `$HACKN_DATA` at the folder.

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
elev = open_dataset("ETOPO2_GLOBAL_2_ELEVATION.nc")["ELEV"].rename(LAT="lat", LON="lon")
print(dict(elev.sizes), f"{elev.min().item():.0f} to {elev.max().item():.0f} m; spacing", round(float(elev.lat.diff("lat").mean()) * 60, 3), "arc-minutes")

# %% [markdown]
# ## Tiers
# The same question as in `topo_2`: what fraction of the Earth's surface is above sea level? A cross-check is available: ETOPO5 (topo_2) gives about 29 %.
# The file has 58 million points, so the UXarray tier first averages 30 x 30 blocks to 1 degree; xarray and numpy use the full resolution with cos(latitude) weights
# (the rows at the poles get zero weight). Averaging before testing `> 0` moves coastlines, so the tiers agree to a percent or so, not exactly.

# %%
w = np.cos(np.deg2rad(elev.lat.astype("float64")))
frac_xr = float((elev > 0).weighted(w).mean())
frac_np = float(((elev.values > 0).mean(axis=1) * w.values).sum() / w.values.sum())

coarse = elev.astype("float32").coarsen(lat=30, lon=30, boundary="trim").mean()      # 180 x 360
lat1, lon1 = np.arange(-89.5, 90), np.arange(-179.5, 180)
grid = ux.Grid.from_structured(lon=lon1, lat=lat1)
uelev = ux.UxDataArray(coarse.values.ravel(), dims=["n_face"], uxgrid=grid, name="elev")
frac_ux = float((uelev > 0).astype("float64").weighted_mean())

np.testing.assert_allclose(frac_xr, frac_np, rtol=1e-6)
assert abs(frac_ux - frac_xr) < 0.02 and 0.27 < frac_xr < 0.31
print(f"land fraction: xarray {frac_xr:.4f}, numpy {frac_np:.4f}, UXarray (1 deg) {frac_ux:.4f}")

# %% [markdown]
# ## Plot 1: NCL look
# `nice_mnmxintvl(min, max, 18)` on the masked data gives the level range and spacing; the contour interval is one eighth of that spacing, from 0 up. `cmap(2:)` is the colour table
# without its first two entries. Values below -100 m are missing; the missing area is painted `LightBlue`. NCL does that with the map's ocean polygons, drawn after the
# contours; here the missing data themselves are light blue, which differs near coasts and over inland seas.

# %%
masked = elev.where(elev >= -100)
lo, hi, step = nice_mnmxintvl(float(masked.min()), float(masked.max()), 18)
levels = np.arange(0, hi + 1e-6, step / 8)
palette = np.asarray(cmaps.OceanLakeLandSnow.colors)[2:]
print(f"nice levels: step {step:g}, top {hi:g}; {len(levels)} levels -> {len(levels) + 1} colours from {len(palette)}")
cmap = mcolors.ListedColormap(ncl_palette(palette, len(levels) + 1))
cmap.set_bad("lightblue")
cmap.set_under(cmap(0))
norm = mcolors.BoundaryNorm(levels, cmap.N, extend="both")
z = masked.values[::-1]                           # imshow wants north at the top
with ncl_style():
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    im = ax.imshow(np.ma.masked_invalid(z), extent=[-180, 180, -90, 90], cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), interpolation="nearest")
    ax.add_feature(cfeature.COASTLINE, lw=1.0)
    ncl_map_ticks(ax, extent=[-180, 180, -90, 90])
    ncl_titles(ax, left="elevation", right="m")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8, pad=0.08, ticks=levels[::16], format="%g", spacing="uniform")
    cb.minorticks_off()
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "topo_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Keep the sea floor.** NCL throws away everything below -100 m and paints a flat blue, though the file has the bathymetry: trenches, ridges and shelves. Here
#   the ocean is pale-to-dark blue by depth and the land green-to-brown, with a visible step at 0 m (`TwoSlopeNorm`), so one scale holds the whole data set and the
#   coastline needs no outline. A diverging map that passes through white (such as `BrBG`) was tried first: it makes low land and shallow sea look alike.
# - **Hillshading** (light from the north-west) shows relief that colour alone cannot at this scale. It is a rendering aid, not data.
# - Robinson projection and a colour bar in metres with the full range, with arrows at the ends.

# %%
from matplotlib.colors import LightSource, TwoSlopeNorm
dz = elev.values[::-1][::3, ::3]
tn = TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=6000)
topo_cmap = mcolors.ListedColormap(np.vstack([plt.cm.Blues_r(np.linspace(0.05, 0.85, 128)), plt.cm.terrain(np.linspace(0.25, 1.0, 128))]))
rgb = LightSource(azdeg=315, altdeg=45).shade(dz, cmap=topo_cmap, norm=tn, vert_exag=0.015, blend_mode="soft")
fig, ax = plt.subplots(figsize=(10, 5.4), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
ax.imshow(rgb, extent=[-180, 180, -90, 90], origin="upper", transform=ccrs.PlateCarree())
ax.spines["geo"].set_visible(False)
fig.colorbar(plt.cm.ScalarMappable(norm=tn, cmap=topo_cmap), ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, extend="both", label="Elevation (m)")
ax.set_title("ETOPO2 topography and bathymetry, hillshaded", loc="left", fontweight="bold")
fig.savefig(FIG / "topo_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `short2flt` is not needed: xarray applies the file's scaling when it opens it.
# - `MeshFill` (NCL's faster fill, one rectangle per grid cell) is `imshow(..., interpolation="nearest")`, and for this grid that is exact.
# - `nice_mnmxintvl` is `hackn.contour.nice_mnmxintvl`, written from NCL's documentation; the printed step and top level are what it gives, not verified against NCL.
# - NCL's ocean fill (`mpOceanFillColor`, drawn after the contours) is replaced by colouring the masked cells; coasts therefore follow the elevation data, not the map's coastline database.
# - The gallery's 109 seconds on a Mac for this plot is a few seconds here, since nothing is contoured.
