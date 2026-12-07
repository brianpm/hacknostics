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
# # ce_3: tick marks on a regional map
#
# Python version of NCL's [`ce_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/ce_3.ncl)
# (gallery page: [Cylindrical Equidistant](https://www.ncl.ucar.edu/Applications/ce.shtml)).
#
# **Concepts illustrated**
# - Map tick labels on all sides (`pmTickMarkDisplayMode = "Always"`) versus the default
# - Subsetting by coordinate
#
# Temperature from `h_avg_Y0191_D000.00.nc`, 60S-30N, 30-120E. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("h_avg_Y0191_D000.00.nc", decode_times=False)
full = ds["T"].isel({ds["T"].dims[0]: 0, ds["T"].dims[1]: 0}).load()
la, lo = full.dims
t = full.sel({la: slice(-60, 30), lo: slice(30, 120)})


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
# The field has missing values, so the three libraries are compared on the number of valid cells and their plain mean.

# %%
uf = to_ux(full)
n_xr, n_np = int(full.count()), int(np.isfinite(full.values).sum())
assert n_xr == n_np == int(np.isfinite(uf.values).sum())
np.testing.assert_allclose([float(uf.mean()), float(full.mean())], np.nanmean(full.values), rtol=1e-5)
print(n_np, "valid cells; mean", np.nanmean(full.values))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = nice_levels(t.values, 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, title, always in zip(axs, ["Default map tickmark labels", "pmTickMarkDisplayMode = 'Always'"], [False, True]):
        cf = ax.contourf(t[lo], t[la], t, levels=levels, cmap=cmaps.BlAqGrYeOrRe, extend="both", transform=PC)
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.set_extent([30, 120, -60, 30], PC)
        ncl_map_ticks(ax, 15 if always else 30, 15 if always else 30)
        ax.tick_params(labelright=always, labeltop=always)
        ncl_titles(ax, main=title)
    fig.colorbar(cf, ax=axs, shrink=0.8)
    fig.savefig(FIG / "ce_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One map, labels on two sides only: repeated labels add ink and no information. Perceptually uniform colours.

# %%
fig, ax = better_map(t, "Temperature", "Surface-level temperature, Indian Ocean", cmap="magma", symmetric=False, extent=[30, 120, -60, 30])
ncl_map_ticks(ax, 30, 30)
ax.tick_params(top=False, right=False)
fig.savefig(FIG / "ce_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The file gives no units attribute for T that this notebook relies on.
