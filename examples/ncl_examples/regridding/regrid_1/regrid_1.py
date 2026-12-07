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
# # regrid_1: bilinear interpolation of SST
#
# Python version of NCL's [`regrid_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regrid_1.ncl)
# (gallery page: [Regridding](https://www.ncl.ucar.edu/Applications/regrid.shtml)).
#
# **Concepts illustrated**
# - Bilinear interpolation between lat/lon grids (`linint2`)
# - A two-plot panel with one labelbar
#
# SST from `sst.nc`, onto 24 latitudes (60S-60N) and 72 longitudes. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

def panel(pairs, levels, extent=None, figsize=(7, 8), main=None):
    cols = ncl_palette(np.asarray(cmaps.gui_default.colors), len(levels) + 1)
    cmap = mcolors.ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
    fig, axs = plt.subplots(len(pairs), 1, figsize=figsize, subplot_kw=dict(projection=PC), layout="constrained")
    for ax, (title, a) in zip(axs, pairs):
        geo(ax, extent=extent)
        x, y, v = cyclic(a) if np.ptp(a[a.dims[1]].values) > 300 else (a[a.dims[1]].values, a[a.dims[0]].values, a.values)
        cf = ax.contourf(x, y, v, levels=levels, cmap=cmap, extend="both", transform=PC, zorder=1)
        ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=2)
        ncl_titles(ax, main=title)
    fig.colorbar(cf, ax=axs, orientation="horizontal", ticks=levels[::2], shrink=0.85, pad=0.02)
    return fig

ds = open_dataset("sst.nc", decode_times=False)
orig = ds["TEMP"].isel(TIME=0, DEPTH=0).sel(LON=slice(0, 360)).load()
newlat, newlon = np.linspace(-60, 60, 24), np.linspace(0, 355, 72)

# %% [markdown]
# ## Tiers
# `linint2` is bilinear in longitude and latitude. UXarray's `remap.bilinear` interpolates on the sphere between face centres,
# so it is close but not identical, and it differs most next to land (missing values). Points outside the source latitudes are missing.

# %%
# `linint2(..., True, ...)`: longitude is cyclic, so wrap one column onto each end
padded = orig.pad(LON=1, mode="wrap")
padded = padded.assign_coords(LON=np.r_[orig.LON.values[-1] - 360, orig.LON.values, orig.LON.values[0] + 360])
new = padded.interp(LAT=newlat, LON=newlon)                                       # xarray
f = padded.values
la, lo = padded.LAT.values, padded.LON.values
i = np.clip(np.searchsorted(la, newlat) - 1, 0, len(la) - 2)
j = np.clip(np.searchsorted(lo, newlon) - 1, 0, len(lo) - 2)
wy = ((newlat - la[i]) / (la[i + 1] - la[i]))[:, None]
wx = (newlon - lo[j]) / (lo[j + 1] - lo[j])
new_np = ((1 - wy) * (1 - wx) * f[np.ix_(i, j)] + (1 - wy) * wx * f[np.ix_(i, j + 1)]
          + wy * (1 - wx) * f[np.ix_(i + 1, j)] + wy * wx * f[np.ix_(i + 1, j + 1)])    # numpy
new_np[(newlat < la[0]) | (newlat > la[-1])] = np.nan
both = np.isfinite(new_np) & np.isfinite(new.values)
np.testing.assert_allclose(new.values[both], new_np[both], rtol=1e-5)

# UXarray
src = to_ux(orig)
dst = ux.Grid.from_structured(lon=newlon, lat=newlat)
new_ux = src.remap.bilinear(dst)
d = new_ux.values - new.values.ravel()
d = d[np.isfinite(d)]
print(f"UXarray vs xarray: median |difference| {np.median(np.abs(d)):.3f} C, 95th percentile {np.percentile(np.abs(d), 95):.3f} C")
assert np.median(np.abs(d)) < 0.2

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig = panel([("Original Grid", orig), ("Grid after linint2", new)], np.arange(4, 33, 2), extent=[-180, 180, -60, 60], figsize=(7, 6))
    fig.savefig(FIG / "regrid_1_ncl.png")
VIEW, UNITS = ccrs.PlateCarree(central_longitude=180), "°C"

# %% [markdown]
# ## Plot 2: a better version
# - Regridding is judged by **what changed**, which two side-by-side maps cannot show. The third panel is the
#   difference, taken after interpolating the new field back onto the original points.

# %%
back = new.interp({new.dims[0]: orig[orig.dims[0]], new.dims[1]: orig[orig.dims[1]]}, kwargs=dict(fill_value=None))
diff = back - orig
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), subplot_kw=dict(projection=VIEW), layout="constrained")
vmin, vmax = float(orig.min()), float(orig.max())
for ax, a, t in zip(axs[:2], (orig, new), ("Original", "Regridded")):
    pm = ax.pcolormesh(a[a.dims[1]], a[a.dims[0]], a, vmin=vmin, vmax=vmax, cmap="magma", transform=PC)
    ax.set_title(f"{t}: {a.shape[0]} x {a.shape[1]}", loc="left", fontweight="bold")
fig.colorbar(pm, ax=axs[:2], orientation="horizontal", shrink=0.6, label=UNITS)
lim = float(np.nanpercentile(np.abs(diff), 99))
pm = axs[2].pcolormesh(diff[diff.dims[1]], diff[diff.dims[0]], diff, cmap="RdBu_r", vmin=-lim, vmax=lim, transform=PC)
axs[2].set_title("Regridded minus original", loc="left", fontweight="bold")
fig.colorbar(pm, ax=axs[2], orientation="horizontal", shrink=0.9, label=UNITS, extend="both")
for ax in axs:
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
fig.savefig(FIG / "regrid_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `linint2(..., True, ...)` treats longitude as cyclic; xarray's `interp` does not, hence the one-column wrap.
# - `sst&LAT` coordinate subscripting → `.sel`.
