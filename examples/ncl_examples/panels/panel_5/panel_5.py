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
# # panel_5: lettered panels
#
# Python version of NCL's [`panel_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_5.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Labelling panels a), b), c) in the top-left corner (`gsnPanelFigureStrings`)
#
# 300 hPa winds from `uv300.nc` (time index 1). Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
from cartopy.util import add_cyclic_point

from hackn.data import open_dataset
from hackn.maps import match_height
from hackn.ncl_style import lat_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()


def to_ux(a):
    """A (lat, lon) DataArray as a UXarray face variable (lat ascending, lon fastest)."""
    grid = ux.Grid.from_structured(lon=a["lon"].values, lat=a["lat"].values)
    return ux.UxDataArray(a.transpose("lat", "lon").values.ravel(), dims=["n_face"], uxgrid=grid, name=a.name)


def cyclic(a):
    v, lon = add_cyclic_point(a.values, coord=a["lon"].values)
    return lon, a["lat"].values, v


def geo(ax, land="0.8"):
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    ncl_map_ticks(ax)

ds = open_dataset("uv300.nc", decode_times=False)
u, v = ds["U"].isel(time=1), ds["V"].isel(time=1)
uu, uv_ = to_ux(u), to_ux(v)

# %% [markdown]
# ## Tiers
# The panels need no arithmetic except the wind speed for the vectors, so that is what the tiers compute.

# %%
spd_ux = np.sqrt(uu**2 + uv_**2)                    # UXarray
spd_xr = np.hypot(u, v)                             # xarray
spd_np = np.hypot(u.values, v.values)               # numpy
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
print("max wind speed", float(spd_np.max()), u.attrs.get("units"))

# %% [markdown]
# ## Plot 1: NCL look
# Contour levels, colour table and arrow style are approximations of NCL's defaults.

# %%
levels = np.arange(-10, 46, 5)
cols = ncl_palette(np.asarray(cmaps.gui_default.colors)[:-2], len(levels) + 1)
cmap = mcolors.ListedColormap(cols[1:-1]).with_extremes(under=cols[0], over=cols[-1])
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(6, 10.100000000000001), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, a in zip(axs, (u, v, u)):
        geo(ax)
        cf = ax.contourf(*cyclic(a), levels=levels, cmap=cmap, extend="both", transform=PC)
        ax.contour(*cyclic(a), levels=levels, colors="black", linewidths=0.4, negative_linestyles="solid", transform=PC)
        ncl_titles(ax, left=a.attrs["long_name"], right=a.attrs["units"])
    for ax, s in zip(axs, ["a)", "b)", "c)"]):
        ax.text(0.015, 0.96, s, transform=ax.transAxes, va="top", bbox=dict(fc="white", ec="black"), zorder=5)
    fig.colorbar(cf, ax=axs, orientation="horizontal", ticks=levels, drawedges=True, shrink=0.9, pad=0.02)
    fig.suptitle('A common title')
    fig.text(0.5, -0.01, "Figure 1: A nifty panel plot", ha="center")
    fig.savefig(FIG / "panel_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A **diverging** scale symmetric about zero. NCL's -10..45 range treats the two signs differently and hides how far v goes below -10.
# - Panel letters sit in the titles, off the data.

# %%
fig, axs = plt.subplots(3, 1, figsize=(6.5, 9.8), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
lim = float(max(abs(u).max(), abs(v).max()))
for ax, a, t, s in zip(axs, (u, v, u), ['Zonal wind', 'Meridional wind', 'Zonal wind (repeated, as in the NCL script)'], "abc"):
    pm = ax.pcolormesh(*cyclic(a), cmap="RdBu_r", vmin=-lim, vmax=lim, transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
    ax.set_title(f"{s}  {t}", loc="left")
fig.colorbar(pm, ax=axs, orientation="horizontal", shrink=0.7, pad=0.02, label=f"300 hPa wind ({u.attrs['units']})")
fig.savefig(FIG / "panel_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_panel` → `plt.subplots(n, 1)`; a shared labelbar is `fig.colorbar(..., ax=axs)` and the common title is `fig.suptitle`.
