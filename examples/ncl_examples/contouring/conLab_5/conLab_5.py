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
# # conLab_5: label density
#
# Python version of NCL's [`conLab_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLab_5.ncl)
# (gallery page: [Contour Labels](https://www.ncl.ucar.edu/Applications/conLab.shtml)).
#
# **Concepts illustrated**
# - `cnLineLabelDensityF = 3`
#
# 300 hPa zonal wind, 0-70E, 30S-30N. Tiers: UXarray → xarray → numpy.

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
    x, y, z = u.lon.values, u.lat.values, u.values
    levels = nice_levels(u.sel(lon=slice(0, 70), lat=slice(-30, 30)).values, 4)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, title, n in zip(axs, ["Randomized: w/ no adjustments", "Randomized: Density = 3.0"], [1, 3]):
        geo(ax, extent=[0, 70, -30, 30], lon_step=20, lat_step=10)
        cs = ax.contour(x, y, z, levels=levels, colors="black", linewidths=0.8, transform=PC, linestyles="solid")
        for k in range(n):                                    # one labelled position per pass, at evenly spaced longitudes
            px = 70 * (k + 0.5) / n
            pts = [(px, q[np.argmin(np.abs(q[:, 0] - px)), 1]) for path in cs.get_paths() for q in path.to_polygons(closed_only=False) if q[:, 0].min() < px < q[:, 0].max()]
            pts = [p for p in pts if -30 < p[1] < 30]
            if pts:
                ax.clabel(cs, manual=pts, fmt="%g", fontsize=7)
        ncl_titles(ax, main=title)
    fig.savefig(FIG / "conLab_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour carries the values, so only a few contour lines need labels (or none): label placement stops being a problem.

# %%
fig, ax = better_map(u.sel(lon=slice(-5, 75), lat=slice(-35, 35)), "m s⁻¹", "300 hPa zonal wind, July", extent=[0, 70, -30, 30])
fig.savefig(FIG / "conLab_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Density is emulated by passing explicit label positions to `clabel(manual=...)`.
