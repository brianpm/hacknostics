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
# # lb_4: title on the right, labels in box centres
#
# Python version of NCL's [`lb_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/lb_4.ncl)
# (gallery page: [Labelbars](https://www.ncl.ucar.edu/Applications/lb.shtml)).
#
# **Concepts illustrated**
# - `lbTitlePosition = "Right"`, `lbLabelAlignment = "BoxCenters"`, bold labels
#
# Meridional wind, level index 3 of `atmos.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("atmos.nc", decode_times=False)
v = ds["V"].isel(time=0, lev=3).load()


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
m_ux = float(to_ux(v).weighted_mean())                                          # UXarray
m_xr = float(v.weighted(np.cos(np.deg2rad(v[v.dims[0]]))).mean())        # xarray
w = np.cos(np.deg2rad(v[v.dims[0]].values))
m_np = float((v.values.mean(axis=1) * w).sum() / w.sum())                        # numpy
np.testing.assert_allclose(m_xr, m_np, rtol=1e-4)
np.testing.assert_allclose(m_ux, m_np, atol=max(abs(m_np), float(v.std())) * 0.02)
print(f"area-weighted mean: UXarray {m_ux:.3f}, xarray {m_xr:.3f}, numpy {m_np:.3f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = nice_levels(v.values)
    cols = ncl_palette(np.asarray(cmaps.wgne15.colors), len(levels) + 1)
    cmap = mcolors.ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
    fig, ax = base(figsize=(10, 6.5), land="none")
    cf = ax.contourf(*cyclic(v), levels=levels, cmap=cmap, extend="both", transform=PC)
    ax.contour(*cyclic(v), levels=levels, colors="black", linewidths=0.4, transform=PC)
    ncl_titles(ax, left=v.attrs.get("long_name"), right=v.attrs.get("units"))
    full = np.r_[levels[0] - (levels[1] - levels[0]), levels, levels[-1] + (levels[1] - levels[0])]
    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", drawedges=True, shrink=0.85)
    cb.set_ticks((levels[:-1] + levels[1:]) / 2, labels=[str(k + 2) for k in range(len(levels) - 1)])
    plt.setp(cb.ax.get_xticklabels(), fontweight="bold")
    cb.ax.text(1.06, 0.5, "m/s", transform=cb.ax.transAxes, va="center")
    fig.savefig(FIG / "lb_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A horizontal-or-vertical colour bar matters less than **what it says**: diverging colours centred on zero, round ticks, units.

# %%
fig, ax = better_map(v, "m s⁻¹", "Meridional wind (northward positive)")
fig.savefig(FIG / "lb_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Ticks at box centres are just ticks halfway between levels.
