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
# # panel_12: two panels on one page, each with its own labelbar
#
# Python version of NCL's [`panel_12.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_12.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing four plots on a page with two separate labelbars (`gsnPanelLeft`, `gsnPanelRight`)
# - Southern-hemisphere polar maps
# - Labelling only every 2nd or 4th labelbar label (`lbLabelStride`)
#
# Left: `T` at two depths with levels 0 to 30 by 2. Right: `S` at two depths with levels -0.001 to 0.001 by 0.0001.
# **Heads-up about the NCL script:** salinity in this file is 5 to 40 psu, so those levels (which look as if they were meant for a different field)
# put every point above the top level and the right-hand panel is one flat colour. The NCL-look plot reproduces that; the better plot uses levels that fit the data.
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


def polar(ax, a, levels, cols, hemi="N", extend="both"):
    """Filled contours on a circular polar-stereographic map (NCL's gsn_csm_contour_map_polar). Land is drawn over the ocean data."""
    lon, lat, v = cyclic(a)
    ax.set_extent([-180, 180, 0, 90] if hemi == "N" else [-180, 180, -90, 0], PC)
    th = np.linspace(0, 2 * np.pi, 100)
    ax.set_boundary(mpath.Path(np.c_[np.sin(th), np.cos(th)] * 0.5 + 0.5), transform=ax.transAxes)
    cf = ax.contourf(lon, lat, v, levels=levels, colors=cols, extend=extend, transform=PC)
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    ax.gridlines(color="0.4", lw=0.4, ls=":")
    return cf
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
print(f"T at 6 m: UXarray {ux_:.3f}  xarray {xr_:.3f}  numpy {np_:.3f}")
ux_, xr_, np_ = area_mean_tiers(S.isel(z_t=0), lat="lat_t", lon="lon_t", uneven_lat=True)
np.testing.assert_allclose(xr_, np_, rtol=1e-9)
assert abs(ux_ - xr_) < 1e-3 * abs(xr_)
print(f"S at 6 m: UXarray {ux_:.3f}  xarray {xr_:.3f}  numpy {np_:.3f}")

print("S range:", float(S.min()), float(S.max()), " NCL levels: -0.001 to 0.001")

# %% [markdown]
# ## Plot 1: NCL look
# Two `subfigures` give the two separately placed panels, each with its own horizontal labelbar.

# %%
levT = np.arange(0, 30.1, 2.0)
levS = np.arange(-0.001, 0.00101, 0.0001)
with ncl_style():
    fig = plt.figure(figsize=(10, 9))
    sfs = fig.subfigures(1, 2, wspace=0.02)
    for sf, var, ks, lev, stride in ((sfs[0], T, (0, 5), levT, 2), (sfs[1], S, (0, 3), levS, 4)):
        axs = sf.subplots(2, 1, subplot_kw=dict(projection=ccrs.SouthPolarStereo()), gridspec_kw=dict(left=0.02, right=0.98, top=0.95, bottom=0.14, hspace=0.18))
        cols = ncl_palette(GUI[:-2], len(lev) + 1)
        for ax, k in zip(axs, ks):
            cf = polar(ax, var.isel(z_t=k), lev, cols, hemi="S")
            ncl_titles(ax, left=var.attrs["long_name"], right=var.attrs["units"])
        cb = sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.9, aspect=35, pad=0.04, ticks=lev[::stride], format="%g")
    fig.savefig(FIG / "panel_12_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Levels that fit the data.** Salinity is drawn with levels taken from its own range, so the right-hand panel shows structure.
# - **Perceptual palettes and depth in the titles** as in panel_6, and unit labels on the colour bars.

# %%
fig = plt.figure(figsize=(10.5, 6.5), layout="constrained")
sfs = fig.subfigures(1, 2)
for sf, var, ks, cmap, lab in ((sfs[0], T, (0, 5), "inferno", "Potential temperature (°C)"), (sfs[1], S, (0, 3), "viridis", "Salinity (psu)")):
    axs = sf.subplots(2, 1, subplot_kw=dict(projection=ccrs.SouthPolarStereo()))
    lev = nice_levels(np.concatenate([var.isel(z_t=k).values.ravel() for k in ks]))
    cols = plt.get_cmap(cmap)(np.linspace(0.05, 0.95, len(lev) + 1))
    for ax, k in zip(axs, ks):
        cf = polar(ax, var.isel(z_t=k), lev, cols, hemi="S")
        ax.set_title(f"{var.attrs['long_name']}, {depth(k)}", fontsize=10)
    sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.85, label=lab)
fig.savefig(FIG / "panel_12_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelLeft/Right = 0.5` and two `gsn_panel` calls before one `frame` → `fig.subfigures(1, 2)`; each subfigure is laid out and gets a colour bar of its own.
# - `lbLabelStride` → pass `ticks=levels[::stride]`.
# - The data have no values south of about 79S, so the polar cap is blank, as in NCL.
