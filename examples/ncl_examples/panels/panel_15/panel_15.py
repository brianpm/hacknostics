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
# # panel_15: two sets of paneled maps with a labelbar for each set
#
# Python version of NCL's [`panel_15.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_15.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Combining two sets of paneled plots on one page (NCL's `panel_two_sets`)
# - Giving each set its own contour levels and labelbar
# - Filling land white
#
# Ocean potential temperature at levels 0 and 1 (levels 0 to 28 by 2) and at level 6 (0 to 20 by 2) from `h_avg_Y0191_D000.00.nc`.
# Tiers: UXarray → xarray → numpy.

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
import xarray as xr

from hackn.contour import nice_levels
from hackn.data import open_dataset
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("h_avg_Y0191_D000.00.nc", decode_times=False)
T = ds["T"].isel(time=0).sel(lon_t=slice(0, 360))     # NCL: T(:,:,:,{0:360}) -- drops the two overlap columns
S = ds["S"].isel(time=0).sel(lon_t=slice(0, 360))
depth = lambda k: f"{float(ds.z_t[k]) / 100:.0f} m"     # z_t is in cm
GUI = np.asarray(cmaps.gui_default.colors)
# %% [markdown]
# ## Tiers
# The question: what is the area-weighted mean over the open ocean? The latitude rows of this ocean grid are **not evenly spaced** (the rows are closer together
# near the equator), so cos(latitude) alone is the wrong weight. UXarray gets the cell areas from the grid itself; for xarray and numpy the
# weight is cos(lat) times the row height `dlat`. NaN (land) cells are skipped. With the correct weights the three agree within 0.1%.
# With plain cos(lat) the mean is wrong by more than 2 degrees C at the surface.

# %%
ux_, xr_, np_ = area_mean_tiers(T.isel(z_t=0), lat="lat_t", lon="lon_t", uneven_lat=True)
np.testing.assert_allclose(xr_, np_, rtol=1e-9)
assert abs(ux_ - xr_) < 1e-3 * abs(xr_)
print(f"T level 0: UXarray {ux_:.3f}  xarray {xr_:.3f}  numpy {np_:.3f}")
ux_, xr_, np_ = area_mean_tiers(T.isel(z_t=1), lat="lat_t", lon="lon_t", uneven_lat=True)
np.testing.assert_allclose(xr_, np_, rtol=1e-9)
assert abs(ux_ - xr_) < 1e-3 * abs(xr_)
print(f"T level 1: UXarray {ux_:.3f}  xarray {xr_:.3f}  numpy {np_:.3f}")
ux_, xr_, np_ = area_mean_tiers(T.isel(z_t=6), lat="lat_t", lon="lon_t", uneven_lat=True)
np.testing.assert_allclose(xr_, np_, rtol=1e-9)
assert abs(ux_ - xr_) < 1e-3 * abs(xr_)
print(f"T level 6: UXarray {ux_:.3f}  xarray {xr_:.3f}  numpy {np_:.3f}")

# %% [markdown]
# NCL's `panel_two_sets` (a helper script loaded by this example) puts two panels on one page, each with its own labelbar. The two sets here have 2 rows and 1 row
# in one column, so they are stacked, with vertical labelbars. In matplotlib that is `fig.subfigures(2, 1, height_ratios=[2, 1])`, one subfigure per set.

# %% [markdown]
# ## Plot 1: NCL look

# %%
def ocean_map(ax, a, lev, cols):
    lon, lat, v = cyclic(a)
    cf = ax.contourf(lon, lat, v, levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="white", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=3)
    ncl_map_ticks(ax)
    return cf


lev1, lev2 = np.arange(0, 28.1, 2.0), np.arange(0, 20.1, 2.0)
with ncl_style():
    fig = plt.figure(figsize=(7.5, 10.5))
    top, bot = fig.subfigures(2, 1, height_ratios=[2, 1], hspace=0.02)
    axs = top.subplots(2, 1, subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.1, right=0.82, hspace=0.35, top=0.93, bottom=0.07))
    cols = ncl_palette(GUI, len(lev1) + 1)
    for ax, k in zip(axs, (0, 1)):
        cf = ocean_map(ax, T.isel(z_t=k), lev1, cols)
        ncl_titles(ax, center=f"level {k}")
    top.colorbar(cf, ax=axs, orientation="vertical", shrink=0.8, pad=0.03, ticks=lev1, format="%g", drawedges=True)
    ax = bot.subplots(1, 1, subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.1, right=0.82, top=0.85, bottom=0.12))
    cf = ocean_map(ax, T.isel(z_t=6), lev2, ncl_palette(GUI, len(lev2) + 1))
    ncl_titles(ax, center="level 6")
    bot.colorbar(cf, ax=ax, orientation="vertical", shrink=0.9, pad=0.03, ticks=lev2, format="%g", drawedges=True)
    fig.savefig(FIG / "panel_15_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour scale for all three maps.** NCL gives levels 6 their own top (20 vs 28), so the same colour means different temperatures in the two sets.
#   With one scale and one colour bar, the cooling with depth is visible directly.
# - **Depth in the titles** (levels 0, 1 and 6 are 6 m, 20 m and 183 m) and a perceptual palette.

# %%
fig, axs = plt.subplots(3, 1, figsize=(7.5, 10), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
cols = plt.get_cmap("inferno")(np.linspace(0.05, 0.95, len(lev1) + 1))
for ax, k in zip(axs, (0, 1, 6)):
    lon, lat, v = cyclic(T.isel(z_t=k))
    cf = ax.contourf(lon, lat, v, levels=lev1, colors=cols, extend="both", transform=PC)
    ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    ax.spines["geo"].set_visible(False)
    ax.set_title(f"Potential temperature, {depth(k)}", loc="left", fontsize=10)
fig.colorbar(cf, ax=axs, shrink=0.6, label="°C", ticks=lev1[::2])
fig.savefig(FIG / "panel_15_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `panel_two_sets` (an NCL helper that returns two `gsn_panel_return` results and draws them) → two `subfigures`; no helper is needed.
# - `gsnAddCyclic = False` in NCL, because the file already contains the overlapping columns; here those two columns are dropped and a cyclic point is added instead.
# - `mpLandFillColor = "white"` → a white `LAND` feature drawn on top of the ocean data.
