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
# # ce_5: contour label placement with zonal means
#
# Python version of NCL's [`ce_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/ce_5.ncl)
# (gallery page: [Cylindrical Equidistant](https://www.ncl.ucar.edu/Applications/ce.shtml)).
#
# **Concepts illustrated**
# - Two label placement modes, each map with its zonal mean
#
# 300 hPa zonal wind from `uv300.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("uv300.nc", decode_times=False)
u = ds["U"].isel(time=1).load()
v = ds["V"].isel(time=1).load()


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
m_ux = float(to_ux(u).weighted_mean())                                          # UXarray
m_xr = float(u.weighted(np.cos(np.deg2rad(u[u.dims[0]]))).mean())        # xarray
w = np.cos(np.deg2rad(u[u.dims[0]].values))
m_np = float((u.values.mean(axis=1) * w).sum() / w.sum())                        # numpy
np.testing.assert_allclose(m_xr, m_np, rtol=1e-4)
np.testing.assert_allclose(m_ux, m_np, atol=max(abs(m_np), float(u.std())) * 0.02)
print(f"area-weighted mean: UXarray {m_ux:.3f}, xarray {m_xr:.3f}, numpy {m_np:.3f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig = plt.figure(figsize=(9, 9), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.16])
    for row, title in enumerate(["Label Placement: Random (default)", "Label Placement: Computed"]):
        ax, z = fig.add_subplot(gs[row, 0], projection=PC), fig.add_subplot(gs[row, 1])
        geo(ax, land="none")
        cs = lines(ax, *cyclic(u), nice_levels(u.values), labels=False, transform=PC)
        ax.clabel(cs, fontsize=7, fmt="%g", inline=True, use_clabeltext=bool(row))
        ncl_titles(ax, center=title)
        z.plot(u.mean("lon"), u.lat, color="black")
        z.set_ylim(-90, 90)
        z.set_yticklabels([])
    fig.savefig(FIG / "ce_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Filled, diverging colour centred on zero** shows easterlies and westerlies at a glance; line-only contours must be traced label by label.

# %%
fig, (ax, z) = plt.subplots(1, 2, figsize=(10, 4.5), width_ratios=[1, 0.22], layout="constrained")
cf = ax.contourf(u.lon, u.lat, u, levels=np.linspace(-45, 45, 19), cmap="RdBu_r")
ax.set(title="300 hPa zonal wind", xlabel="Longitude", ylabel="Latitude")
z.plot(u.mean("lon"), u.lat, color="#b2182b")
z.axvline(0, color="0.7", lw=0.8)
z.set(ylim=(-90, 90), xlabel="Zonal mean", yticklabels=[])
fig.colorbar(cf, ax=ax, label="m s⁻¹", location="left")
fig.savefig(FIG / "ce_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - matplotlib's `clabel` chooses positions itself; NCL's "random" and "computed" modes have no exact equivalent.
