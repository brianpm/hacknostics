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
# # dev_1: deviation from the zonal mean
#
# Python version of NCL's [`dev_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/dev_1.ncl)
# (gallery page: [Deviations](https://www.ncl.ucar.edu/Applications/dev.shtml)).
#
# **Concepts illustrated**
# - Removing the zonal mean (`dim_rmvmean`)
# - Original field with its zonal mean beside it, anomaly below
#
# Surface temperature from `83.nc`. Tiers: UXarray → xarray → numpy.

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
from cartopy.util import add_cyclic_point

from hackn.data import open_dataset
from hackn.maps import match_height
from hackn.ncl_style import lat_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()


def to_ux(a):
    """A (lat, lon) DataArray as a UXarray face variable (lat ascending, lon fastest)."""
    grid = ux.Grid.from_structured(lon=a["lon"].values, lat=a["lat"].values)
    return ux.UxDataArray(a.transpose("lat", "lon").values.ravel(), dims=["n_face"], uxgrid=grid, name=a.name)


def cyclic(a):
    v, lon = add_cyclic_point(a.values, coord=a["lon"].values)
    return lon, a["lat"].values, v


def geo(ax, land="0.8"):
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    ncl_map_ticks(ax)

ds = open_dataset("83.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
uts = to_ux(ts)
lat = ts["lat"].values

# %% [markdown]
# ## Tiers
# On an unstructured mesh there are no latitude rows to average. UXarray evaluates the zonal mean on latitude circles, which is then
# looked up (interpolated) at each face latitude and subtracted.
# On this grid it differs from the row mean by up to about 0.014 K on a few rows, hence the looser tolerance.

# %%
zm_ux = uts.zonal_mean(lat=lat)
anom_ux = uts - np.interp(uts.uxgrid.face_lat.values, lat, zm_ux.values)      # UXarray
anom_xr = ts - ts.mean("lon")                                                   # xarray
anom_np = ts.values - ts.values.mean(axis=-1, keepdims=True)                    # numpy
np.testing.assert_allclose(anom_ux.values, anom_np.ravel(), atol=0.05)
np.testing.assert_allclose(anom_xr.values, anom_np, atol=1e-4)
print("anomaly range", anom_np.min().round(1), anom_np.max().round(1), "K")

# %% [markdown]
# ## Plot 1: NCL look

# %%
cmap = np.asarray(cmaps.BlWhRe.colors)[22:-25]            # NCL: cmap(22:ncolors-26)
alim = np.ceil(np.abs(anom_np).max() / 5) * 5
alev = np.arange(-alim, alim + 1, 5)
cols = ncl_palette(cmap, len(alev) - 1)
anom = ts.copy(data=anom_np)
with ncl_style():
    fig = plt.figure(figsize=(9, 9), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.16])
    a0, z, a1 = fig.add_subplot(gs[0, 0], projection=PC), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0], projection=PC)
    geo(a0, land="none")
    cs = a0.contour(*cyclic(ts), levels=np.arange(220, 321, 10), colors="black", linewidths=0.7, transform=PC)
    a0.clabel(cs, fmt="%g", fontsize=7)
    ncl_titles(a0, center="Original Data")
    z.plot(ts.values.mean(axis=-1), lat, color="black")
    z.set_ylim(-90, 90)
    z.set_yticklabels([])
    geo(a1, land="none")
    cf = a1.contourf(*cyclic(anom), levels=alev, colors=cols, transform=PC)
    ncl_titles(a1, center="Deviation from zonal ave")
    fig.colorbar(cf, ax=a1, ticks=alev, drawedges=True)
    match_height(fig, a0, z)
    fig.savefig(FIG / "dev_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Only the anomaly gets colour**, on a diverging scale with white at zero; the original field is a quiet single-hue map for context.
# - Both maps keep the same projection and size so features line up vertically.

# %%
fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.5, 8), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
p0 = a0.pcolormesh(*cyclic(ts), cmap="magma", transform=PC)
p1 = a1.pcolormesh(*cyclic(anom), cmap="RdBu_r", vmin=-30, vmax=30, transform=PC)
for ax, p, t, lab, ext in ((a0, p0, "Surface temperature", "K", "neither"), (a1, p1, "Departure from the mean at the same latitude", "K", "both")):
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.2")
    ax.spines["geo"].set_visible(False)
    ax.set_title(t, loc="left", fontweight="bold")
    fig.colorbar(p, ax=ax, shrink=0.8, label=lab, extend=ext)
fig.savefig(FIG / "dev_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `dim_rmvmean` removes the mean of the rightmost dimension → `ts - ts.mean("lon")`.
