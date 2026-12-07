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
# # h_long_5: a colour-filled longitude section
#
# Python version of NCL's [`h_long_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/h_long_5.ncl)
# (gallery page: [Height-Longitude](https://www.ncl.ucar.edu/Applications/h_long.shtml)).
#
# **Concepts illustrated**
# - Coordinate selection `{-16}` of the nearest latitude, colour fill -50..50
#
# Zonal wind from `uvt.nc` along one latitude. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("uvt.nc", decode_times=False)
u = ds["U"].isel(time=0).sel(lat=-16, method="nearest").load()
x, lev = u.lon.values, u.lev.values

# %% [markdown]
# ## Tiers
# On an unstructured mesh there are no latitude rows to index. UXarray's `subset.constant_latitude` picks every cell crossed
# by the latitude circle, which on this grid is exactly one row.

# %%

full = ds["U"].isel(time=0)
sec_ux = to_ux(full).subset.constant_latitude(float(u.lat))                 # UXarray
order = np.argsort(sec_ux.uxgrid.face_lon.values)
j = int(np.abs(ds.lat.values - float(u.lat)).argmin())
z = ds["U"].values[0, :, j, :]                                              # numpy
np.testing.assert_allclose(sec_ux.values[:, order], z)
np.testing.assert_array_equal(u.values, z)                                  # xarray
print(f"section at latitude {float(u.lat):.2f}: {z.shape}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6.5, 6))
    levels = np.arange(-50, 51, 5)
    cf = ax.contourf(x, lev, z, levels=levels, cmap=cmaps.BlWhRe, extend="both")
    lines(ax, x, lev, z, levels)
    fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.12)
    pressure_axis(ax, lev)
    ax.xaxis.set_major_formatter(lon_formatter())
    ax.set_xticks(np.arange(-180, 181, 60))
    ncl_titles(ax, main="January 1988", left=u.attrs["long_name"], right=u.attrs["units"])
    fig.savefig(FIG / "h_long_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour carries sign and size**: a diverging scale symmetric about zero, with only the zero line drawn.
# - Fewer frame elements and axis labels that say what the numbers are.

# %%
better_section(x, lev, z, f"Zonal wind along {abs(float(u.lat)):.1f}°S", u.attrs["units"], "Longitude", lon_formatter(), name="h_long_5")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL finds the row with `ind(lat.eq.value)`, an exact float comparison; `.sel(method="nearest")` is safer.
# - The height axis uses a 7 km scale height.
