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
# # conLev_2: a maximum number of levels
#
# Python version of NCL's [`conLev_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLev_2.ncl)
# (gallery page: [Contour Levels](https://www.ncl.ucar.edu/Applications/conLev.shtml)).
#
# **Concepts illustrated**
# - `EqualSpacedLevels` with `cnMaxLevelCount = 20`
#
# Surface temperature (°C) from `b003_TS_200-299.nc`. Tiers: UXarray → xarray → numpy.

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
x = (ds["TS"].isel(time=15) - 273.15).load()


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
# These examples are about how the plot is drawn, so the computation is one check that the three libraries hold the same field:
# its area-weighted global mean (UXarray uses true cell areas, the others cos(latitude)).

# %%
m_ux = float(to_ux(x).weighted_mean())                                          # UXarray
m_xr = float(x.weighted(np.cos(np.deg2rad(x[x.dims[0]]))).mean())        # xarray
w = np.cos(np.deg2rad(x[x.dims[0]].values))
m_np = float((x.values.mean(axis=1) * w).sum() / w.sum())                        # numpy
np.testing.assert_allclose(m_xr, m_np, rtol=1e-4)
np.testing.assert_allclose(m_ux, m_np, atol=max(abs(m_np), float(x.std())) * 0.02)
print(f"area-weighted mean: UXarray {m_ux:.3f}, xarray {m_xr:.3f}, numpy {m_np:.3f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = np.linspace(float(x.min()), float(x.max()), 22)[1:-1]
    fig, ax = base([-180, 180, -70, 70], figsize=(10, 5))
    lon, lat, val = cyclic(x)
    lines(ax, lon, lat, val, levels, labels=True, transform=PC)
    ax.add_feature(cfeature.LAND, facecolor="0.75", zorder=3)
    ncl_titles(ax, left="TS", right="C")
    fig.savefig(FIG / "conLev_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Filled colour over ocean only, with round levels.

# %%
fig, ax = better_map(x, "°C", "Surface temperature", cmap="magma", symmetric=False, levels=np.arange(-5, 31, 2.5))
ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=2)
fig.savefig(FIG / "conLev_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `EqualSpacedLevels` → an explicit array of levels.
