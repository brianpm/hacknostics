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
# # panel_13: contours and vectors overlaid on two maps, paneled
#
# Python version of NCL's [`panel_13.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_13.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Using `overlay` to overlay contours and vectors on separate maps
# - Paneling two plots vertically on a page
# - Drawing curly vectors
#
# Speed (top) and U (bottom), each with wind vectors every 4th point, from `uv300.nc`, time index 1. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("uv300.nc", decode_times=False)
u, v = ds["U"].isel(time=1), ds["V"].isel(time=1)
s4 = slice(None, None, 4)

# %% [markdown]
# ## Tiers
# Speed is computed three ways, and the vectors are thinned to every 4th point as in NCL (`u(::4,::4)`).

# %%
spd_ux = np.sqrt(to_ux(u) ** 2 + to_ux(v) ** 2)
spd_xr = np.hypot(u, v)
spd_np = np.hypot(u.values, v.values)
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
print("thinned vector grid:", u.values[s4, s4].shape, " max speed", float(spd_np.max()), u.attrs["units"])

# %% [markdown]
# ## Plot 1: NCL look
# NCL's `CurlyVector` glyphs have no matplotlib equivalent; plain arrows (reference 20 m/s) stand in. Filled contours use `gui_default` with NCL-style automatic levels.

# %%
speed = spd_xr
sp_levels = np.arange(5, 55, 5)
u_levels = np.arange(-10, 40, 5)
pal = np.asarray(cmaps.gui_default.colors)
with ncl_style():
    fig, axs = plt.subplots(2, 1, figsize=(7, 8.5), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, a, lev, left in ((axs[0], speed, sp_levels, "Speed"), (axs[1], u, u_levels, "Wind")):
        cols = ncl_palette(pal[:-2], len(lev) + 1)
        cf = ax.contourf(*cyclic(a), levels=lev, colors=cols, extend="both", transform=PC)
        geo(ax, land="none")
        q = ax.quiver(u.lon.values[s4], u.lat.values[s4], u.values[s4, s4], v.values[s4, s4], transform=PC, width=0.0018, scale=20 * 40)
        ax.quiverkey(q, 0.5, 1.04, 20, "20 m/s", labelpos="E")
        ncl_titles(ax, left=left, right=u.attrs["units"])
        fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.12, aspect=40)
    fig.savefig(FIG / "panel_13_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Streamlines for direction.** Arrows every 4th point sample the flow; streamlines over zonal wind show where the flow turns and converges, which sampled arrows hide.
# - **Dark-to-light speed scale with white arrows**, so arrows stay legible where the wind is strong, and a diverging scale for U that is centred on zero.
# - One colour bar per panel, labelled in the units.

# %%
fig, axs = plt.subplots(2, 1, figsize=(7.5, 8.5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pm = axs[0].pcolormesh(*cyclic(speed), cmap="viridis", transform=PC)
axs[0].quiver(u.lon.values[s4], u.lat.values[s4], u.values[s4, s4], v.values[s4, s4], transform=PC, width=0.0018, color="white", scale=20 * 40)
axs[0].set_title("Speed with wind vectors", loc="left")
fig.colorbar(pm, ax=axs[0], shrink=0.7, label=u.attrs["units"])
lon, lat, uc = cyclic(u)
_, _, vc = cyclic(v)
norm = mcolors.TwoSlopeNorm(0, -float(abs(u).max()), float(abs(u).max()))
pm2 = axs[1].pcolormesh(lon, lat, uc, cmap="RdBu_r", norm=norm, transform=PC)
axs[1].streamplot(lon, lat, uc, vc, transform=PC, color="0.25", linewidth=0.5, density=1.3, arrowsize=0.6)
axs[1].set_title("Zonal wind with streamlines", loc="left")
fig.colorbar(pm2, ax=axs[1], shrink=0.7, label=u.attrs["units"])
for ax in axs:
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
fig.savefig(FIG / "panel_13_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `overlay(plotA, plotB)` puts a vector plot on a contour map object; in matplotlib everything is drawn into the same axes, so no overlay step exists.
# - `vcGlyphStyle = "CurlyVector"` has no equivalent; `quiver` is used.
# - `speed(::4,::4)` in NCL subsamples the *contour* data too (so the contour grid is coarse); here the contours use the full grid and only the vectors are thinned. This is a deliberate difference.
