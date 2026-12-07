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
# # conOncon_3: filled U wind with V wind lines on a polar map
#
# Python version of NCL's [`conOncon_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_3.ncl)
# (gallery page: [Contouring on contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Overlaying line contours on filled contours on a north polar stereographic map
# - Using the blue-white-red `blwhre` table for the fill, thicker contour lines, and no tick marks on the overlaid plot
#
# 300 hPa U (filled) and V (lines) from `uv300.nc`, first time step. Tiers: UXarray → xarray → numpy, on the Northern-Hemisphere area-weighted means.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import lines, nice_levels
from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("uv300.nc", decode_times=False)
u, v = ds["U"].isel(time=0), ds["V"].isel(time=0)
print(dict(u.sizes), f"U {float(u.min()):.1f} to {float(u.max()):.1f}; V {float(v.min()):.1f} to {float(v.max()):.1f}", u.attrs.get("units"))
nh = lambda a: a.sel(lat=slice(0, 90))

# %% [markdown]
# ## Tiers
# Area-weighted mean U and V over the Northern Hemisphere (0 to 90°N): UXarray with the face areas of the Gaussian grid, xarray and numpy with cos(latitude).

# %%
for name, a in (("U", nh(u)), ("V", nh(v))):
    ux_, xr_, np_ = area_mean_tiers(a)
    np.testing.assert_allclose(xr_, np_, rtol=1e-9)
    np.testing.assert_allclose(ux_, xr_, rtol=5e-3, atol=5e-3)
    print(f"NH mean {name}: UXarray {ux_:.3f}, xarray {xr_:.3f}, numpy {np_:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# `gsnPolarNH` shows the hemisphere from the equator to the pole, with a circular edge; the levels are NCL's automatic ones, which I take to be about ten "nice" values (`nice_levels`). V is drawn with thicker lines and no labels.
# The script's `blwhre` table is `BlWhRe` in the `cmaps` package (the lower-case name is not there; this assumes they are the same blue-white-red table).

# %%
import matplotlib.path as mpath
from cartopy.util import add_cyclic_point
def circle(ax):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.cos(t), np.sin(t)]) * 0.5 + 0.5), transform=ax.transAxes)
def cyc(a):
    vals, lon = add_cyclic_point(a.values, coord=a.lon.values)
    return lon, a.lat.values, vals
lev_u = nice_levels(u.values)
pal = ncl_palette(np.asarray(cmaps.BlWhRe.colors), len(lev_u) + 1)
cmap = mcolors.ListedColormap(pal[1:-1], over=pal[-1], under=pal[0])
with ncl_style():
    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 0, 90], PC); circle(ax)
    lon, lat, uc = cyc(u); _, _, vc = cyc(v)
    cf = ax.contourf(lon, lat, uc, levels=lev_u, cmap=cmap, extend="both", transform=PC)
    ax.contour(lon, lat, vc, levels=nice_levels(v.values), colors="black", linewidths=1.2, linestyles="solid", transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ax.gridlines(lw=0.3, color="0.5")
    ncl_titles(ax, left=u.attrs.get("long_name", "U"), right=u.attrs.get("units", ""))
    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.06, ticks=lev_u)
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "conOncon_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Symmetric levels around zero** for U (white = no zonal wind), as the NCL levels are not symmetric about zero for the sign of the wind.
# - **Dashed negative V lines, labelled with halos**, and a **thin zero line**: with all lines solid and unlabelled the V field cannot be read.
# - Latitude circles labelled (30°N, 60°N); a colour bar in m/s.

# %%
fig = plt.figure(figsize=(7.5, 7.5), layout="constrained")
ax = fig.add_subplot(projection=ccrs.NorthPolarStereo())
ax.set_extent([-180, 180, 0, 90], PC); circle(ax)
lim = np.ceil(float(np.abs(u).max()) / 10) * 10
cf = ax.contourf(lon, lat, uc, levels=np.arange(-lim, lim + 1, 10), cmap="RdBu_r", extend="neither", transform=PC)
lev_v5 = np.arange(-15, 16, 5)
cs = ax.contour(lon, lat, vc, levels=lev_v5, colors="0.1", linewidths=0.8, linestyles=["dashed" if x < 0 else "solid" for x in lev_v5], transform=PC)
for t in ax.clabel(cs, fmt="%g", fontsize=7):
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
gl = ax.gridlines(lw=0.3, color="0.5", ylocs=[30, 60], draw_labels=False)
fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.04, label="300 hPa U (m/s)")
ax.set_title("300 hPa wind: U (shading), V (lines, dashed = southward)", loc="left", fontweight="bold", fontsize=10)
fig.savefig(FIG / "conOncon_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_contour_map_polar` with `gsnPolarNH` → `NorthPolarStereo` and an extent of 0 to 90°N, with a dense circular boundary (`Path.unit_circle()` is only a polygon).
# - `overlay(plot1, plot2)` with `gsnTickMarksOn = False` on the second plot → one axes, so tick marks are not an issue.
# - The script says "this includes the cyclic point"; `uv300.nc` has 128 longitudes (0 to 357.2) and no repeated point, so one is added with `add_cyclic_point`.
