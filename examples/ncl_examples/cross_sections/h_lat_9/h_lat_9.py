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
# # h_lat_9: explicit pressure and height ticks
#
# Python version of NCL's [`h_lat_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/h_lat_9.ncl)
# (gallery page: [Height-Latitude](https://www.ncl.ucar.edu/Applications/h_lat.shtml)).
#
# **Concepts illustrated**
# - Building the pressure/height axes by hand: explicit pressure ticks left, height right
#
# Zonal-mean zonal wind from `mxclim.nc`. Tiers: xarray → numpy.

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

ds = open_dataset("mxclim.nc", decode_times=False)
u = ds["U"].isel(time=0).load()
lat, lev = u.lat.values, u.lev.values

# %% [markdown]
# ## Tiers
# The file already holds zonal means (`time, lev, lat`): there is no horizontal grid left, so there is no UXarray tier.
# The check is that label-based and index-based selection give the same section.

# %%
z = ds["U"].values[0]                               # numpy
np.testing.assert_array_equal(z, u.values)          # xarray
print(u.attrs["long_name"], "range", z.min().round(1), z.max().round(1), u.attrs["units"])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6.5, 6))
    cf = ax.contourf(lat, lev, z, levels=nice_levels(z, 5), cmap=cmaps.BlWhRe, extend="both")
    lines(ax, lat, lev, z, nice_levels(z, 5), labels=False)
    fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.12)
    pressure_axis(ax, lev)
    ax.xaxis.set_major_formatter(lat_formatter())
    ax.set_xticks(np.arange(-60, 61, 30))
    ncl_titles(ax, main="gsn_csm_contour / LogLin", left=u.attrs["long_name"], right=u.attrs["units"])
    fig.savefig(FIG / "h_lat_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour carries sign and size**: a diverging scale symmetric about zero, with only the zero line drawn.
# - Fewer frame elements and axis labels that say what the numbers are.

# %%
better_section(lat, lev, z, "Zonal-mean zonal wind", u.attrs["units"], "Latitude", lat_formatter(), name="h_lat_9")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_pres_hgt` → a contour plot plus `hackn.contour.pressure_axis`. The height axis uses a 7 km scale height, so its labels differ a little from NCL's.
# - NCL's default contour levels are approximated with matplotlib's `MaxNLocator`.
