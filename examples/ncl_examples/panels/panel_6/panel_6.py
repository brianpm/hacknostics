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
# # panel_6: four polar maps in a 2 x 2 panel, with white space around them
#
# Python version of NCL's [`panel_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_6.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling four plots on a page
# - Adding white space around paneled plots (`gsnPanelXWhiteSpacePercent`, `gsnPanelYWhiteSpacePercent`)
# - Drawing polar maps of ocean-model output
#
# Potential temperature `T` and salinity `S` from the NCAR ocean model file `h_avg_Y0191_D000.00.nc`: `T` at the top level and at level 5,
# `S` at the top level and at level 3. NCL draws the panel twice, first with default spacing and then with 5% white space; the figure below is the second.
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

# %% [markdown]
# ## Plot 1: NCL look
# Levels are chosen automatically (about ten "nice" ones per plot), each plot has its own vertical labelbar, as in the NCL script.

# %%
panels = [(T, 0, "Potential Temperature"), (T, 5, None), (S, 0, "Salinity"), (S, 3, None)]
with ncl_style():
    fig, axs = plt.subplots(2, 2, figsize=(9, 8.5), subplot_kw=dict(projection=ccrs.NorthPolarStereo()),
                            gridspec_kw=dict(hspace=0.12, wspace=0.3))
    for ax, (a, k, _) in zip(axs.ravel(), panels):
        a2 = a.isel(z_t=k)
        lev = nice_levels(a2.values)
        cf = polar(ax, a2, lev, ncl_palette(GUI[:-2], len(lev) + 1))
        ncl_titles(ax, left=a.attrs["long_name"], right=a.attrs["units"])
        fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.75, pad=0.04, format="%g")
    fig.savefig(FIG / "panel_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour scale per row.** In NCL each map picks its own levels, so 6 m and `z_t[5]` look alike even when the temperatures are very different. Here the two temperature
#   maps share levels and one colour bar, and so do the two salinity maps. Differences between depths are then differences in the data.
# - **Depth in the titles.** The NCL maps do not say which level they show.
# - **Perceptual palettes** (`inferno`, `viridis`) instead of the rainbow `gui_default`.

# %%
fig, axs = plt.subplots(2, 2, figsize=(8.5, 8.5), subplot_kw=dict(projection=ccrs.NorthPolarStereo()), layout="constrained")
for row, (var, ks, cmap, lab) in enumerate(((T, (0, 5), "inferno", "Potential temperature (°C)"), (S, (0, 3), "viridis", "Salinity (psu)"))):
    both = np.concatenate([var.isel(z_t=k).values.ravel() for k in ks])
    lev = nice_levels(both)
    cols = plt.get_cmap(cmap)(np.linspace(0.05, 0.95, len(lev) + 1))
    for ax, k in zip(axs[row], ks):
        cf = polar(ax, var.isel(z_t=k), lev, cols)
        ax.set_title(f"{var.attrs['long_name']}, {depth(k)}", fontsize=10)
    fig.colorbar(cf, ax=axs[row], shrink=0.7, label=lab)
fig.savefig(FIG / "panel_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelXWhiteSpacePercent` / `gsnPanelYWhiteSpacePercent` → `wspace` / `hspace` of the subplot grid.
# - `gsnPolar = "NH"` → `NorthPolarStereo` with the extent cut at the equator and a circular boundary (`set_boundary`).
# - Land is *drawn over* the data: the file has no values over land (they are NaN), and the grey is the map's land fill, as in NCL.
# - The latitude spacing is uneven; see the tiers for why that matters for weights.
