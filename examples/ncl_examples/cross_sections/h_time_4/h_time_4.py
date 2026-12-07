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
# # h_time_4: a sub-range of levels
#
# Python version of NCL's [`h_time_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/h_time_4.ncl)
# (gallery page: [Height-Time](https://www.ncl.ucar.edu/Applications/h_time.shtml)).
#
# **Concepts illustrated**
# - Selecting 1000-500 hPa by coordinate
#
# Meridional wind from `ts.nc` (132 months). Tiers: xarray → pandas → numpy.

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

def better_section(x, y, z, title, units, xlabel, xfmt=None, ylog=True, symmetric=True, name="", ylabel=None, reverse_y=False):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    if symmetric:
        lim = float(np.nanpercentile(np.abs(z), 99.5))
        cf = ax.contourf(x, y, z, levels=np.linspace(-lim, lim, 17), cmap="RdBu_r", extend="both")
        ax.contour(x, y, z, levels=[0], colors="0.2", linewidths=0.8)
    else:
        cf = ax.contourf(x, y, z, levels=16, cmap="magma")
    if ylog:
        pressure_axis(ax, y, height=False)
    else:
        ax.set_ylabel(ylabel)
        if reverse_y:
            ax.invert_yaxis()
    if xfmt is not None:
        ax.xaxis.set_major_formatter(xfmt)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(cf, ax=ax, label=units)
    fig.savefig(FIG / f"{name}_better.png", dpi=150)

ds = open_dataset("ts.nc", decode_times=False)
wgt = np.array([1, 3, 4, 3, 1]) / 12
J = 30
v = ds["V"].isel(lat=J).load()                     # (time, lev)

# %% [markdown]
# ## Tiers
# `wgt_runave(..., 0)` is a weighted running mean with missing ends. The file holds zonal means (`time, lev, lat`), so there is no
# UXarray tier; xarray, pandas and numpy do the filter.

# %%
smooth = v.rolling(time=5, center=True).construct("w").dot(xr.DataArray(wgt, dims="w"))   # xarray
by_pd = pd.DataFrame(v.values).rolling(5, center=True).apply(lambda s: s @ wgt, raw=True).values        # pandas
by_np = np.full(v.shape, np.nan)
by_np[2:-2] = np.lib.stride_tricks.sliding_window_view(v.values, 5, axis=0) @ wgt                        # numpy
np.testing.assert_allclose(smooth.transpose("time", "lev").values, by_np, atol=1e-5)
np.testing.assert_allclose(by_pd, by_np, atol=1e-5)
z = by_np.T                                          # (lev, time)
t, lev = np.arange(z.shape[1]), v.lev.values
print("filtered range", np.nanmin(z).round(2), np.nanmax(z).round(2), "m/s")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6.5, 6))
    keep = lev >= 500
    z, lev = z[keep], lev[keep]
    levels = np.arange(-4, 4.1, 0.5)
    cf = ax.contourf(t, lev, z, levels=levels, cmap=cmaps.BlWhRe, extend="both")
    fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.12)
    pressure_axis(ax, lev, height=True)
    ax.set_xlabel("time")
    ncl_titles(ax, left=ds["V"].attrs["long_name"], right=ds["V"].attrs["units"])
    fig.savefig(FIG / "h_time_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour carries sign and size**: a diverging scale symmetric about zero, with only the zero line drawn.
# - Fewer frame elements and axis labels that say what the numbers are.

# %%
better_section(t, lev, z, "Meridional wind, 5-month weighted mean", ds["V"].attrs["units"], "Months since start of record", name="h_time_4")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `v(lat|j,lev|:,time|:)` reorders dimensions by name; xarray's `.isel` + `.transpose` is the equivalent.
# - The height axis uses a 7 km scale height.
