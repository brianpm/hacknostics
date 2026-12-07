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
# # panel_2: a panel with a common title
#
# Python version of NCL's [`panel_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_2.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Adding one title above all panels (`gsnPanelMainString`)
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
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(6, 10), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, a in zip(axs, (u, v)):
        geo(ax)
        cs = ax.contour(*cyclic(a), levels=10, colors="black", linewidths=0.7, negative_linestyles="solid", transform=PC)
        ax.clabel(cs, fmt="%g", fontsize=7)
        ncl_titles(ax, left=a.attrs["long_name"], right=a.attrs["units"])
    geo(axs[2])
    s = slice(None, None, 4)
    q = axs[2].quiver(u.lon.values[s], u.lat.values[s], u.values[s, s], v.values[s, s], transform=PC, width=0.002)
    axs[2].quiverkey(q, 0.92, -0.2, 20, "20 " + u.attrs["units"], labelpos="S")
    ncl_titles(axs[2], left="Vector Wind", right=u.attrs["units"])
    fig.suptitle('A common title')
    fig.savefig(FIG / "panel_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - u and v share one **diverging** scale centred on zero, so sign and size compare directly between panels.
# - The vector panel is drawn over wind speed, which carries the magnitude that short arrows cannot.

# %%
speed_max = float(max(abs(u).max(), abs(v).max()))
norm = mcolors.TwoSlopeNorm(0, -speed_max, speed_max)
fig, axs = plt.subplots(3, 1, figsize=(6.5, 10), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
for ax, a, t in zip(axs, (u, v), ("Zonal wind (eastward positive)", "Meridional wind (northward positive)")):
    pm = ax.pcolormesh(*cyclic(a), cmap="RdBu_r", norm=norm, transform=PC)
    ax.set_title(t, loc="left")
fig.colorbar(pm, ax=axs[:2], shrink=0.6, label=u.attrs["units"])
pm2 = axs[2].pcolormesh(*cyclic(spd_xr), cmap="Blues", transform=PC)
s = slice(None, None, 4)
axs[2].quiver(u.lon.values[s], u.lat.values[s], u.values[s, s], v.values[s, s], transform=PC, width=0.002)
axs[2].set_title("Wind speed and direction", loc="left")
fig.colorbar(pm2, ax=axs[2], shrink=0.8, label=u.attrs["units"])
for ax in axs:
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
fig.suptitle('300 hPa wind', fontweight='bold')
fig.savefig(FIG / "panel_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_panel` → `plt.subplots(n, 1)`; a shared labelbar is `fig.colorbar(..., ax=axs)` and the common title is `fig.suptitle`.
