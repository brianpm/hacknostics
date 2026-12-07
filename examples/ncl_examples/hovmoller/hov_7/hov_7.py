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
# # hov_7: calendar-aware tick marks
#
# Python version of NCL's [`hov_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/hov_7.ncl)
# (gallery page: [Hovmöller](https://www.ncl.ucar.edu/Applications/hov.shtml)).
#
# **Concepts illustrated**
# - Major ticks at month boundaries from each month's length, labels centred in the month
#
# 200 hPa velocity potential from `chi200_ud_smooth.nc`. Tiers: xarray → numpy.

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

ds = open_dataset("chi200_ud_smooth.nc", decode_times=False)
chi = (ds["CHI"] / 1e6).load()
chi = chi.sel(lon=slice(100, 220))
x, t, z = chi.lon.values, chi.time.values, chi.values

# %% [markdown]
# ## Tiers
# The data are `time × longitude` only: no spherical grid, so no UXarray tier. The scaling is checked in xarray and numpy.

# %%
np.testing.assert_allclose(z, ds["CHI"].sel(lon=chi.lon).values / 1e6)
print("velocity potential range (1e6 m2/s)", z.min().round(1), z.max().round(1), z.shape)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6.5, 6))
    lines(ax, x, t, z, nice_levels(z, 2))
    starts = np.r_[0, np.cumsum(pd.period_range("1950-12", "1951-05", freq="M").days_in_month)]
    ax.set_yticks(starts[:-1], [])
    ax.set_yticks((starts[:-1] + starts[1:]) / 2, ["DEC", "JAN", "FEB", "MAR", "APR", "MAY"], minor=True)
    ax.tick_params(axis="y", which="major", length=9, width=2)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.xaxis.set_major_formatter(lon_formatter())
    ax.set_xticks(np.arange(120, 241, 30))
    ax.set_xlim(x[0], x[-1])
    ncl_titles(ax, main="Pacific Region", left=ds["CHI"].attrs["long_name"], right="1e6 m2/s")
    fig.savefig(FIG / "hov_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour carries sign and size**: a diverging scale symmetric about zero, with only the zero line drawn.
# - Fewer frame elements and axis labels that say what the numbers are.

# %%
better_section(x, t, z, "200 hPa velocity potential", "10⁶ m² s⁻¹", "Longitude", lon_formatter(), ylog=False, ylabel="Day (from 1 December)", reverse_y=True, name="hov_7")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_hov` → `contour`/`contourf` with longitude on x and time on y.
# - The better plot runs time downwards, the usual convention for following eastward propagation.
