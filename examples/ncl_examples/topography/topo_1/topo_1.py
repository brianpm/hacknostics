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
# # topo_1: global topography from ETOPO5
#
# Python version of NCL's [`topo_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/topo_1.ncl)
# (gallery page: [Topography](https://www.ncl.ucar.edu/Applications/topo.shtml)).
#
# **Concepts illustrated**
# - Reading a flat binary file
# - Raster-filled contours (`cnFillMode = "RasterFill"`) every 125 m on a global map
#
# `ETOPO5.DAT` is a raw big-endian 16-bit file (2160 x 4320); `hackn.data.open_etopo5` does what NCL's `cbinread` plus
# `read_elev_data` do. Tiers: UXarray → xarray → numpy.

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
import xarray as xr

from hackn.data import open_etopo5
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
elev = open_etopo5()
# for plotting: longitudes -180..180
elev180 = elev.assign_coords(lon=((elev.lon + 180) % 360) - 180).sortby("lon")
EXT = [-180, 180, -90, 90]

# %% [markdown]
# ## Tiers
# A question to answer with the data: what fraction of the Earth is above sea level? (about 29%). The file has 9.3 million points,
# too many to turn into an unstructured grid here, so the UXarray tier first averages to 1 degree (12 x 12 blocks) and the other two use
# the full resolution with cos(latitude) weights. Averaging elevation before testing `> 0` shifts coastlines, so the tiers agree only to a percent or two.

# %%
w = np.cos(np.deg2rad(elev.lat))
frac_xr = float((elev > 0).weighted(w).mean())                                     # xarray, full resolution
land = elev.values > 0
frac_np = float((land.mean(axis=1) * w.values).sum() / w.values.sum())             # numpy, full resolution

coarse = elev.astype("float32").coarsen(lat=12, lon=12).mean()                      # 180 x 360 blocks
grid = ux.Grid.from_structured(lon=coarse.lon.values, lat=coarse.lat.values[::-1])  # latitudes ascending
uelev = ux.UxDataArray(coarse.values[::-1].ravel(), dims=["n_face"], uxgrid=grid, name="elev")
frac_ux = float((uelev > 0).astype("float64").weighted_mean())                      # UXarray, 1 degree, true face areas

np.testing.assert_allclose(frac_xr, frac_np, rtol=1e-6)
assert abs(frac_ux - frac_xr) < 0.02
print(f"land fraction: xarray {frac_xr:.4f}, numpy {frac_np:.4f}, UXarray (1 deg) {frac_ux:.4f}")

# %% [markdown]
# ## Plot 1: NCL look
# Levels every 125 m (as `cnLevelSpacingF`), NCL's default colour table approximated with `cmaps.BlAqGrYeOrRe`; `imshow` is
# matplotlib's raster fill. Which default table NCL would use here depends on its version, so this colour choice is a stand-in.

# %%
levels = np.arange(np.floor(float(elev.min()) / 125) * 125, float(elev.max()) + 125, 125)
cmap = mcolors.ListedColormap(ncl_palette(np.asarray(cmaps.BlAqGrYeOrRe.colors), len(levels) - 1))
norm = mcolors.BoundaryNorm(levels, cmap.N)
with ncl_style():
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    im = ax.imshow(elev180.values, extent=EXT, origin="upper", cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), interpolation="nearest")
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ncl_map_ticks(ax, extent=EXT)
    ncl_titles(ax, main="ETOPO5.DAT")
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8, pad=0.08, ticks=np.arange(-10000, 8001, 2000))
    fig.savefig(FIG / "topo_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A diverging scale centred on sea level**, teal below and brown above, with the break at 0 m: the one threshold that matters.
# - Asymmetric limits, because the deepest trench is deeper than the highest mountain is high; `TwoSlopeNorm` keeps 0 in the middle.
# - Coastlines are unnecessary: the colour change at 0 draws them from the data.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
norm = mcolors.TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=6000)
im = ax.imshow(elev180.values[::3, ::3], extent=EXT, origin="upper", cmap="BrBG_r", norm=norm, transform=ccrs.PlateCarree())
ax.spines["geo"].set_visible(False)
fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, extend="both", label="Elevation (m)")
ax.set_title("Surface elevation and bathymetry", loc="left", fontweight="bold")
fig.savefig(FIG / "topo_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `setfileoption("bin", "ReadByteOrder", "BigEndian")` + `cbinread(..., "short")` → `np.fromfile(f, dtype=">i2")`.
# - NCL's `lat = fspan(90, -90, nlat)` is reproduced exactly; note these are not cell centres.
