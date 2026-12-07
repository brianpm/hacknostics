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
# # panel_old_34: a 3 x 3 panel with two vertical labelbars drawn by hand, the older way
#
# Python version of NCL's [`panel_old_34.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_old_34.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - A single (3 x 3) panel, the first row with one set of levels and colours and the other two rows with another
# - Two labelbars on the right of the page, one spanning one row of plots, one spanning two rows; made from the plots' own levels and fill colours (`getvalues`, `gsn_create_labelbar`)
# - Leaving room on the right with `gsnPanelRight`; a common title
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Three fields between 1 and 12 and six between -6 and 6 on a 32 x 64 grid over 20S to 15N, 20W to 30E (the same as `panel_34`). Tiers: UXarray → xarray → numpy.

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
from hackn.contour import nice_mnmxintvl
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

minlat, maxlat, minlon, maxlon, nlat, nlon = -20, 15, -20, 30, 32, 64
lat, lon = np.linspace(minlat, maxlat, nlat), np.linspace(minlon, maxlon, nlon)
rng = np.random.default_rng(1234)


def dummy_data(lo, hi, n):
    """`n` smooth random fields scaled to [lo, hi]."""
    out = [generate_2d_array(rng.integers(3, 11), rng.integers(7, 11), lo, hi, int(rng.integers(0, 100)), (nlat, nlon)) for _ in range(n)]
    return xr.DataArray(np.array(out), dims=("dummy", "lat", "lon"), coords={"dummy": np.arange(1, n + 1), "lat": lat, "lon": lon})


data1, data2 = dummy_data(1.0, 12.0, 3), dummy_data(-6.0, 6.0, 6)
lev1, lev2 = np.arange(15, 118, 9) / 10, np.arange(-60, 61, 9) / 5

# %% [markdown]
# ## Tiers
# The labelbars of this example are built from the plots' own levels and colours; the check here is on that link. Each field's range is checked, its area mean computed three ways, and the number of colours of each bar equals the number of levels plus one.

# %%
cols1 = ncl_palette(np.asarray(cmaps.precip3_16lev.colors), len(lev1) + 1)
cols2 = ncl_palette(np.asarray(cmaps.GMT_drywet.colors)[:41], len(lev2) + 1)
assert len(cols1) == len(lev1) + 1 and len(cols2) == len(lev2) + 1
for d, lo, hi in [(data1, 1, 12), (data2, -6, 6)]:
    for k in range(d.sizes["dummy"]):
        f = d.isel(dummy=k)
        assert np.isclose(float(f.min()), lo) and np.isclose(float(f.max()), hi)
        m = area_mean_tiers(f)
        np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
        assert abs(m[0] - m[1]) < 0.15 * (hi - lo)
print(f"{len(cols1)} colours for the first bar, {len(cols2)} for the second; nine fields checked")

# %% [markdown]
# ## Plot 1: NCL look
# `gsn_panel` leaves 10% of the width free on the right (`gsnPanelRight = 0.90`); two labelbars of width 0.10 are then added at x = 0.91: the first from the top of row 1 to the bottom of row 1, the second from the top of row 2 to the bottom of row 3.
# The bars are drawn from the same colours and levels as the plots, with labels at the interior edges.

# %%
with ncl_style():
    fig = plt.figure(figsize=(9, 9))
    gs = fig.add_gridspec(3, 3, left=0.08, right=0.88, top=0.9, bottom=0.05, hspace=0.3, wspace=0.3)
    axs = np.empty((3, 3), dtype=object)
    for k in range(9):
        r, c = divmod(k, 3)
        ax = fig.add_subplot(gs[r, c], projection=PC)
        f, lev, cols = (data1.isel(dummy=k), lev1, cols1) if k < 3 else (data2.isel(dummy=k - 3), lev2, cols2)
        cf = ax.contourf(lon, lat, f.values, levels=lev, colors=cols, extend="both", transform=PC)
        ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
        ax.coastlines(lw=0.5)
        ax.set_xticks([-20, 0, 20], crs=PC); ax.set_yticks([-20, -10, 0, 10], crs=PC)
        ax.xaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("W" if v < 0 else "E" if v > 0 else ""))
        ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
        ax.tick_params(labelsize=6)
        axs[r, c] = ax
        if k == 2:
            cf1 = cf
        if k == 8:
            cf2 = cf
    fig.canvas.draw()
    p1 = axs[0, 2].get_position()
    cax1 = fig.add_axes([0.91, p1.y0, 0.025, p1.height])
    fig.colorbar(cf1, cax=cax1, ticks=lev1).ax.tick_params(labelsize=7)
    pt, pb = axs[1, 2].get_position(), axs[2, 2].get_position()
    cax2 = fig.add_axes([0.91, pb.y0, 0.025, pt.y1 - pb.y0])
    fig.colorbar(cf2, cax=cax2, ticks=lev2).ax.tick_params(labelsize=7)
    fig.suptitle("Single (3 x 3) panel plot with two sets of labelbars", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "panel_old_34_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The labelbars come from the plots, not from a hand-built list of boxes:** `fig.colorbar(mappable, ax=[the axes it serves])` takes colours, levels and the range from the contour set itself and places the bar beside exactly those axes, so there is no `getvalues` step and nothing to keep in step.
# - **Levels matched to the data:** the second set spans -6 to 6, so symmetric levels and a diverging map (`BrBG`); the first set uses a sequential map.

# %%
fig = plt.figure(figsize=(9, 8.5), layout="constrained")
axs = fig.subplots(3, 3, sharex=True, sharey=True, subplot_kw=dict(projection=PC))
for k in range(9):
    r, c = divmod(k, 3)
    if k < 3:
        im1 = axs[r, c].contourf(lon, lat, data1.isel(dummy=k).values, levels=np.arange(1, 12.1, 1), cmap="YlGnBu", transform=PC)
    else:
        im2 = axs[r, c].contourf(lon, lat, data2.isel(dummy=k - 3).values, levels=np.arange(-6, 6.1, 1), cmap="BrBG", extend="both", transform=PC)
    axs[r, c].coastlines(lw=0.5)
fig.colorbar(im1, ax=axs[0, :], shrink=0.9, label="first set (synthetic)")
fig.colorbar(im2, ax=axs[1:, :], shrink=0.9, label="second set (synthetic)")
fig.suptitle("Three rows, two colour scales", fontweight="bold")
fig.savefig(FIG / "panel_old_34_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The NCL `labelbar` function digs the levels and fill colours out of the plot's overlay list (`pmOverlaySequenceIds`, then `getvalues` on the `contourPlotClass` member) to feed `gsn_create_labelbar`; in matplotlib the `ContourSet` is the plot's own record of both.
# - `gsnPanelRight = 0.90`, `gsnPanelSave = True` → explicit GridSpec margins, and `ax.get_position()` for the vertical extent of each bar. See `panel_34` for the newer `panel_two_sets` version.
# - The listed concept "filling contours with multiple shaded patterns" does not occur in the script's code. `random_uniform` and `generate_2d_array` → seeded numpy; the numbers are not NCL's.
