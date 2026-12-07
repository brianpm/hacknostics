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
# # coneff_3: dashed negative contours
#
# Python version of NCL's [`coneff_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/coneff_3.ncl)
# (gallery page: [Contour Effects](https://www.ncl.ucar.edu/Applications/coneff.shtml)).
#
# **Concepts illustrated**
# - Latitude-time section at 90W, 9-point smoothing (`smooth92d`)
# - Dashed negative contours (`gsnContourNegLineDashPattern`)
#
# SST anomalies from `sst8292a.nc`. Tiers: xarray → numpy/scipy.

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

from scipy.ndimage import convolve

ds = open_dataset("sst8292a.nc", decode_times=False)
sst = ds["SSTA"].sel(lon=270, method="nearest").transpose("lat", "time").load()
w = np.array([[0.25 / 4, 0.5 / 4, 0.25 / 4], [0.5 / 4, 0, 0.5 / 4], [0.25 / 4, 0.5 / 4, 0.25 / 4]])


def smth9(a, p=0.5, q=0.25):
    """NCL smth9 / smooth92d: f0 + p/4 * (sum of 4 sides - 4 f0) + q/4 * (sum of 4 corners - 4 f0); edges unchanged."""
    cross = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    corner = np.array([[1, 0, 1], [0, -4, 0], [1, 0, 1]])
    out = a.copy()
    out[1:-1, 1:-1] = (a + p / 4 * convolve(a, cross) + q / 4 * convolve(a, corner))[1:-1, 1:-1]
    return out


z = smth9(sst.values)
lat, t = sst.lat.values, np.arange(sst.sizes["time"])

# %% [markdown]
# ## Tiers
# A latitude-time section (one longitude), so no UXarray. The 9-point smoother is written with scipy and checked by hand at one point.

# %%
a = sst.values
i, j = 5, 7
manual = a[i, j] + 0.125 * (a[i-1, j] + a[i+1, j] + a[i, j-1] + a[i, j+1] - 4*a[i, j]) + 0.0625 * (a[i-1, j-1] + a[i-1, j+1] + a[i+1, j-1] + a[i+1, j+1] - 4*a[i, j])
np.testing.assert_allclose(z[i, j], manual, rtol=1e-5)
print("smoothed anomaly range", np.nanmin(z).round(2), np.nanmax(z).round(2), "C")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    keep = np.abs(lat) <= 30
    levels = np.arange(-4, 4.01, 0.25)
    levels = levels[~np.isclose(levels, 0)] if False else levels
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    lines(ax, t, lat[keep], z[keep], levels, dash_negative=True, labels=False)
    cs = ax.contour(t, lat[keep], z[keep], levels=np.arange(-4, 5), colors="black", linewidths=0, linestyles="solid")
    ax.clabel(cs, levels=[l for l in cs.levels if l != 0 or True], fmt="%g", fontsize=7)
    ax.yaxis.set_major_formatter(lat_formatter())
    ax.set_xlabel("time")
    ncl_titles(ax, main="Anomalies at 90W", left="SST", right="C")
    fig.savefig(FIG / "coneff_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour for sign and size; time labelled in years from the start of the record.

# %%
keep = np.abs(lat) <= 30
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
cf = ax.contourf(t / 12, lat[keep], z[keep], levels=np.linspace(-4, 4, 17), cmap="RdBu_r", extend="both")
ax.yaxis.set_major_formatter(lat_formatter())
ax.set_xlabel("Years from start of record")
ax.set_title("SST anomaly along 90°W", loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, label="°C")
fig.savefig(FIG / "coneff_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `smooth92d(x, 0.5, 0.25)` → the `smth9` function above.
