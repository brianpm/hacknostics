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
# # panel_28: sixty small maps in a 10 x 6 panel
#
# Python version of NCL's [`panel_28.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_28.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing 10 x 6 plots in one panel
# - Special panel resources to draw plots closer together (`gsnPanelXWhiteSpacePercent`, `gsnPanelYWhiteSpacePercent`, `gsnPanelScalePlotIndex`)
# - Tick labels only on the outer edges; raster fill; a reversed colour table
#
# **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Sixty 8 x 16 fields of uniform random numbers between -6.5 and 6.5 on a regional grid (35 to 57N, 41 to 82E). Tiers: UXarray → xarray → numpy.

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

from hackn.data import open_dataset
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

nlat, nlon, nrows, ncols = 8, 16, 10, 6
minlat, maxlat, minlon, maxlon = 35, 57, 41, 82
lat, lon = np.linspace(minlat, maxlat, nlat), np.linspace(minlon, maxlon, nlon)
rng = np.random.default_rng(28)
data4d = xr.DataArray(rng.uniform(-6.5, 6.5, (nrows, ncols, nlat, nlon)), dims=("rows", "cols", "lat", "lon"), coords={"lat": lat, "lon": lon})

# %% [markdown]
# ## Tiers
# The area-weighted mean of every one of the 60 fields. A uniform variable on (-6.5, 6.5) has standard deviation 3.75, so the mean of 128 values has a sampling error of about 0.33; the test requires the
# 60 means to lie within 4 of those, and the three tiers to agree with each other (UXarray's cell areas differ a little from cos(lat) weights on this small grid).

# %%
res = np.array([area_mean_tiers(data4d.isel(rows=r, cols=c)) for r in range(nrows) for c in range(ncols)])
np.testing.assert_allclose(res[:, 1], res[:, 2], rtol=1e-9)
assert np.abs(res[:, 0] - res[:, 1]).max() < 0.2
assert np.abs(res[:, 1]).max() < 4 * 13 / np.sqrt(12) / np.sqrt(nlat * nlon)
print("60 area means: min %.2f max %.2f" % (res[:, 1].min(), res[:, 1].max()))

# %% [markdown]
# ## Plot 1: NCL look
# `BlueYellowRed` reversed, levels -6 to 6 by 1, raster fill (each grid cell is one colour: `pcolormesh`). Only the outer axes keep tick marks and labels (x on the top row and bottom row, y on the left column and right column);
# one labelbar below the panel.

# %%
lev = np.arange(-6, 6.1, 1)
cols = ncl_palette(np.asarray(cmaps.BlueYellowRed.colors)[::-1], len(lev) + 1)
cmap = mcolors.ListedColormap(cols[1:-1], name="byr_r")
cmap.set_under(cols[0]); cmap.set_over(cols[-1])
norm = mcolors.BoundaryNorm(lev, cmap.N)
with ncl_style():
    fig, axs = plt.subplots(nrows, ncols, figsize=(8, 12), subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.1, right=0.9, top=0.94, bottom=0.08, hspace=0.12, wspace=0.12))
    for i, ax in enumerate(axs.ravel()):
        r, c = divmod(i, ncols)
        pm = ax.pcolormesh(lon, lat, data4d.isel(rows=r, cols=c).values, cmap=cmap, norm=norm, transform=PC, shading="nearest")
        ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
        ax.add_feature(cfeature.COASTLINE, lw=0.4)
        ax.set_xticks([50, 70], crs=PC) if (i < 6 or i >= 54) else ax.set_xticks([])
        ax.set_yticks([40, 50], crs=PC) if (c in (0, 5)) else ax.set_yticks([])
        ax.xaxis.set_major_formatter(lambda v, p: f"{v:g}E")
        ax.yaxis.set_major_formatter(lambda v, p: f"{v:g}N")
        ax.tick_params(labelsize=5, top=(i < 6), labeltop=(i < 6), bottom=(i >= 54), labelbottom=(i >= 54),
                       left=(c == 0), labelleft=(c == 0), right=(c == 5), labelright=(c == 5))
    cax = fig.add_axes([0.1, 0.035, 0.8, 0.012])
    cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=lev, extend="both")
    cb.ax.tick_params(labelsize=7)
    fig.savefig(FIG / "panel_28_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A diverging palette with a neutral middle** (`RdBu_r`) instead of a blue-yellow-red table; for numbers that run through zero, yellow in the middle of the scale is easy to misread as a "high" value.
# - **Drawn without map furniture.** Sixty 8 x 16 maps with coastlines and tick labels are mostly clutter; here the maps are plain rasters with row and column labels outside, and a shared colour bar.

# %%
fig, axs = plt.subplots(nrows, ncols, figsize=(7, 10.5), sharex=True, sharey=True, layout="constrained")
for r in range(nrows):
    for c in range(ncols):
        im = axs[r, c].pcolormesh(lon, lat, data4d.isel(rows=r, cols=c).values, cmap="RdBu_r", vmin=-6.5, vmax=6.5, shading="nearest")
        axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
for c in range(ncols):
    axs[0, c].set_title(f"col {c + 1}", fontsize=8)
for r in range(nrows):
    axs[r, 0].set_ylabel(f"row {r + 1}", fontsize=8)
fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.6, label="synthetic value", extend="both")
fig.suptitle("60 synthetic fields on one scale", fontweight="bold")
fig.savefig(FIG / "panel_28_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cnFillMode = "RasterFill"` → `pcolormesh`, where each cell is a single colour (contour-fill smooths between points).
# - `cmap(::-1,:)` → `[::-1]`; the loops that switch `tmXBOn`, `tmYLOn`, ... by index → `ax.tick_params` conditions on the row and column.
# - `gsnPanelScalePlotIndex` (size all plots as one of them) is not needed: all 60 axes have the same size in a regular grid.
# - `random_uniform` → seeded numpy; the numbers are not NCL's.
