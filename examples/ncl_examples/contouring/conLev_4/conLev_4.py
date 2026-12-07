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
# # conLev_4: unequally spaced levels
#
# Python version of NCL's [`conLev_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLev_4.ncl)
# (gallery page: [Contour Levels](https://www.ncl.ucar.edu/Applications/conLev.shtml)).
#
# **Concepts illustrated**
# - Anomalies from the time mean (`dim_rmvmean_n`)
# - `ExplicitLevels` with finer steps near zero and a white middle class
#
# Surface temperature from `b003_TS_200-299.nc`. Tiers: UXarray → xarray → numpy.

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

from hackn.contour import lines, nice_levels, pressure_axis, shade

ds = open_dataset("b003_TS_200-299.nc", decode_times=False)
ts = ds["TS"].load()
anom = (ts - ts.mean("time")).isel(time=0)


def base(ax_extent=None, figsize=(9, 5), step=(60, 30), land="0.8", proj=PC):
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection=proj), layout="constrained")
    geo(ax, land=land, extent=ax_extent, lon_step=step[0], lat_step=step[1])
    return fig, ax


def info(ax, levels):
    """NCL's contour info label."""
    ax.annotate(f"CONTOUR FROM {levels[0]:g} TO {levels[-1]:g} BY {levels[1] - levels[0]:g}", (1, 0), xycoords="axes fraction",
                xytext=(0, -26), textcoords="offset points", ha="right", va="top", fontsize=8, bbox=dict(fc="white", ec="black", lw=0.5))


def better_map(field, units, title, cmap="RdBu_r", symmetric=True, extent=None, proj=None, levels=15, lines_too=False):
    fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=proj or (ccrs.Robinson() if extent is None else PC)), layout="constrained")
    x, y, v = cyclic(field) if extent is None else (field[field.dims[1]].values, field[field.dims[0]].values, field.values)
    if symmetric:
        lim = float(np.nanpercentile(np.abs(v), 99))
        levels = np.linspace(-lim, lim, 16)
    cf = ax.contourf(x, y, v, levels=levels, cmap=cmap, extend="both", transform=PC)
    if extent is not None:
        ax.set_extent(extent, PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.25")
    ax.spines["geo"].set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(cf, ax=ax, label=units, shrink=0.8, format="%g")
    return fig, ax

# %% [markdown]
# ## Tiers
# Remove the time mean at every point.

# %%
uts = to_ux(ts)
anom_ux = (uts - uts.mean("time")).isel(time=0)                                # UXarray
anom_np = ts.values[0] - ts.values.mean(axis=0)                                # numpy
np.testing.assert_allclose(anom_ux.values, anom_np.ravel(), atol=1e-3)
np.testing.assert_allclose(anom.values, anom_np, atol=1e-3)
print("anomaly range", anom_np.min().round(2), anom_np.max().round(2), "K")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = [-12, -10, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 10, 12]
    cols = list(ncl_palette(cmaps.BlRe.colors, 14))
    cols.insert(7, (1, 1, 1))
    cmap = mcolors.ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
    fig, ax = base(land="none", figsize=(10, 5.5))
    cf = ax.contourf(*cyclic(anom), levels=levels, cmap=cmap, extend="both", transform=PC)
    fig.colorbar(cf, ax=ax, orientation="horizontal", ticks=levels)
    ncl_titles(ax, left="TS anomaly", right="K")
    fig.savefig(FIG / "conLev_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - The same uneven levels on a smooth diverging map, whose lightness grows away from zero.

# %%
levels = [-12, -10, -8, -6, -4, -2, -1, 1, 2, 4, 6, 8, 10, 12]
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
cf = ax.contourf(*cyclic(anom), levels=levels, cmap=plt.get_cmap("RdBu_r"), norm=mcolors.BoundaryNorm(levels, 256, extend="both"), extend="both", transform=PC)
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
ax.spines["geo"].set_visible(False)
ax.set_title("Temperature departure from the 100-record mean", loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, label="K", ticks=levels, shrink=0.8)
fig.savefig(FIG / "conLev_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cnFillColors` index list → a `ListedColormap`.
