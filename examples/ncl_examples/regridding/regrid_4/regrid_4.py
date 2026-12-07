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
# # regrid_4: spherical-harmonic regridding, fixed to fixed
#
# Python version of NCL's [`regrid_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regrid_4.ncl)
# (gallery page: [Regridding](https://www.ncl.ucar.edu/Applications/regrid.shtml)).
#
# **Concepts illustrated**
# - Spherical-harmonic interpolation (`f2fsh`)
# - Two maps compared in a panel
#
# 2 m temperature from `T2m_1x1.nc`. Tiers: UXarray (a local method, for comparison) → numpy/scipy spectral transform.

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

from hackn.regrid import gauss_lat, spectral

ds = open_dataset("T2m_1x1.nc", decode_times=False)
orig = ds["T"].isel(time=0).sortby("lat").load()
newlat, newlon = np.linspace(-90, 90, 50), np.arange(100) * 360 / 100

# %% [markdown]
# ## Tiers
# `hackn.regrid.spectral` does the transform with scipy's Legendre functions. It is not Spherepack, so values need not match
# NCL to the last digit. xarray has no spherical harmonics; UXarray offers local remapping only, shown as a cross-check.

# %%
new = xr.DataArray(spectral(orig.values, orig.lat.values, newlat, len(newlon)), coords=dict(lat=newlat, lon=newlon), dims=("lat", "lon"))

def gmean(a):
    return float(a.weighted(np.cos(np.deg2rad(a.lat))).mean())

dst = ux.Grid.from_structured(lon=newlon, lat=newlat)
new_ux = to_ux(orig).remap.bilinear(dst)                                            # UXarray
inside = np.abs(dst.face_lat.values) < 85                    # outside the source latitudes UXarray extrapolates badly
d = np.abs(new_ux.values - new.values.ravel())[inside]
print(f"global mean: original {gmean(orig):.3f} K, spectral {gmean(new):.3f} K")
print(f"spectral vs UXarray bilinear: median |difference| {np.nanmedian(d):.2f} K, max {np.nanmax(d):.1f} K")
assert abs(gmean(orig) - gmean(new)) < 0.3
assert np.nanmedian(d) < 1.5

# %% [markdown]
# ## Plot 1: NCL look

# %%
west = lambda a: a.assign_coords(lon=(a.lon - 360)).sel(lon=slice(-180, 0))
levels = np.arange(220, 311, 5)
with ncl_style():
    fig = panel([("Fixed Grid (lat=180, lon=360)", west(orig)), ("f2fsh: (/50,100/)", west(new))], levels, extent=[-180, 0, -90, 90], figsize=(6, 11))
    fig.savefig(FIG / "regrid_4_ncl.png")
VIEW, UNITS = ccrs.PlateCarree(), "K"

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
fig.savefig(FIG / "regrid_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `f2fsh` picks the truncation from the coarser grid; `spectral` does the same (`ntrunc` can be set by hand).
# - Spectral interpolation is smooth and global: sharp coastlines and mountains produce ripples, visible in the difference panel.
