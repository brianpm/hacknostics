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
# # topo_2: global topography from ETOPO5
#
# Python version of NCL's [`topo_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/topo_2.ncl)
# (gallery page: [Topography](https://www.ncl.ucar.edu/Applications/topo.shtml)).
#
# **Concepts illustrated**
# - Building a colour table from two tables: ocean colours below a split elevation, land colours above it
# - Explicit contour levels with different spacing below and above, and a labelbar labelled only at the ends and the split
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
# The levels follow NCL's `calc_levels_and_colors`: 43 colours of `GMT_ocean` below `split_elev = -62` m and every other colour
# of `OceanLakeLandSnow` above it.

# %%
split, n_ocean = -62.0, 43
emin, emax = float(elev.min()), float(elev.max())
ocean = np.asarray(cmaps.GMT_ocean.colors)[:n_ocean]
landc = np.asarray(cmaps.OceanLakeLandSnow.colors)[2::2]
cols = np.vstack([ocean, landc])
olev = np.linspace(emin, split, n_ocean)
llev = np.linspace(split, emax, len(cols) - n_ocean + 1)
levels = np.concatenate([olev[1:], llev[1:-1]])
cols = ncl_palette(cols, len(levels) + 1)       # NCL's level formula gives one region fewer than there are colours
bounds = np.concatenate([[emin], levels, [emax]])
cmap = mcolors.ListedColormap(cols)
norm = mcolors.BoundaryNorm(bounds, cmap.N)
with ncl_style():
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    im = ax.imshow(elev180.values, extent=EXT, origin="upper", cmap=cmap, norm=norm, transform=ccrs.PlateCarree(), interpolation="nearest")
    ax.add_feature(cfeature.COASTLINE, lw=1.0)
    ncl_map_ticks(ax, extent=EXT)
    ncl_titles(ax, main="ETOPO5.DAT")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8, pad=0.08, spacing="uniform", ticks=[emin, split, emax], format="%g")
    fig.savefig(FIG / "topo_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Split at sea level, not -62 m.** The NCL split is chosen to make coasts look good with its colour table; a break at 0 m is honest and
#   readers know what it means.
# - **Hillshading** adds relief without more colours: slopes facing north-west are lit. (Shade is a visual aid, not data.)

# %%
from matplotlib.colors import LightSource, TwoSlopeNorm
z = elev180.values[::4, ::4].astype(float)
rgb = LightSource(azdeg=315, altdeg=45).shade(z, cmap=plt.get_cmap("BrBG_r"), norm=TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=6000),
                                               vert_exag=0.02, blend_mode="soft")
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
ax.imshow(rgb, extent=EXT, origin="upper", transform=ccrs.PlateCarree())
ax.spines["geo"].set_visible(False)
sm = plt.cm.ScalarMappable(norm=TwoSlopeNorm(vmin=-8000, vcenter=0, vmax=6000), cmap="BrBG_r")
fig.colorbar(sm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, extend="both", label="Elevation (m)")
ax.set_title("Topography with hillshading", loc="left", fontweight="bold")
fig.savefig(FIG / "topo_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `read_colormap_file` + `array_append_record` → `np.vstack` of two palettes from the `cmaps` package.
# - `cnLevels` with `ExplicitLevels` → `BoundaryNorm`; NCL's custom labelbar strings → `ticks=[min, split, max]`.
