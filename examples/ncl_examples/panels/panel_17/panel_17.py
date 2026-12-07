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
# # panel_17: two sets of paneled Lambert conformal maps, with a labelbar for each set
#
# Python version of NCL's [`panel_17.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_17.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Combining two sets of paneled plots on one page (`gsnPanelTop`, `gsnPanelBottom`)
# - Drawing two labelbars in a combined panel plot, and adding text to the page (`gsn_text_ndc`)
# - Putting index-grid data on a map window defined by its corners (`mpLimitMode = "Corners"`, `tfDoNDCOverlay`)
#
# **The data are synthetic.** NCL's `generate_2d_array` (random smooth highs and lows) cannot be reproduced, so `hackn.ncl_funcs.generate_2d_array` makes a similar
# seeded field that spans the same minimum and maximum. The pictures look alike in kind, but the numbers are not NCL's.
# Tiers: xarray → numpy.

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

from hackn.contour import nice_levels, nice_mnmxintvl
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

LCC = ccrs.LambertConformal(central_longitude=-76.99792, central_latitude=38.5, standard_parallels=(38.5, 38.5))
x0, y0 = LCC.transform_point(-86.81332, 29.44295, PC)       # mpLeftCorner: lower left
x1, y1 = LCC.transform_point(-64.54309, 46.52098, PC)       # mpRightCorner: upper right
xs, ys = np.linspace(x0, x1, 129), np.linspace(y0, y1, 129)  # tfDoNDCOverlay: the 129 x 129 data fill the map's rectangle


def lcc_map(ax, z, levels, colors):
    """Filled contours of an index-grid field laid over the Lambert conformal map window."""
    cf = ax.contourf(xs, ys, z, levels=levels, colors=colors, extend="both", transform=LCC)
    ax.set_extent([x0, x1, y0, y1], crs=LCC)
    ax.add_feature(cfeature.COASTLINE, lw=0.6)
    ax.add_feature(cfeature.STATES, lw=0.3, edgecolor="0.3")
    gl = ax.gridlines(draw_labels=True, lw=0, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = dict(size=7)
    return cf

FIELDS = [("PLOT 1", generate_2d_array(10, 10, -19.69, 21.82, 0, (129, 129)), (-19.69, 21.82)),
          ("PLOT 2", generate_2d_array(10, 10, -27.95, 19.05, 1, (129, 129)), (-27.95, 19.05)),
          ("PLOT 3", generate_2d_array(10, 10, 1.00, 8.17, 2, (129, 129)), (1.00, 8.17)),
          ("PLOT 4", generate_2d_array(10, 10, 0.00, 6.89, 3, (129, 129)), (0.00, 6.89))]

# %% [markdown]
# ## Tiers
# These are index grids with no geographic coordinates (the data fill the map window), so there is no UXarray tier. The checks are that the generator
# spans the requested minimum and maximum and that the fraction of cells above a threshold agrees between xarray and numpy.

# %%
for name, a, (lo, hi) in FIELDS:
    assert np.isclose(a.min(), lo) and np.isclose(a.max(), hi), name
da = xr.DataArray(FIELDS[0][1], dims=("y", "x"))
thr = 0.0
np.testing.assert_allclose(float((da > thr).mean()), (FIELDS[0][1] > thr).mean())
print({n: (round(float(a.min()), 2), round(float(a.max()), 2)) for n, a, _ in FIELDS}, " fraction > 0 in PLOT 1:", round(float((da > thr).mean()), 3))

# %% [markdown]
# ## Plot 1: NCL look
# Top set: levels -20 to 20 by 2.5 with `testcmap`; bottom set: levels 1 to 8 by 1 with `precip_11lev`. Each set has one horizontal labelbar.

# %%
lev_u, lev_l = np.arange(-20, 20.1, 2.5), np.arange(1, 8.1, 1.0)
col_u = ncl_palette(np.asarray(cmaps.testcmap.colors), len(lev_u) + 1)
col_l = ncl_palette(np.asarray(cmaps.precip_11lev.colors), len(lev_l) + 1)
with ncl_style():
    fig = plt.figure(figsize=(9, 9.5), layout="constrained")
    fig.suptitle("Paneling dummy-data plots", fontsize=14)
    top, bot = fig.subfigures(2, 1)
    for sf, fl, lev, cols in ((top, FIELDS[:2], lev_u, col_u), (bot, FIELDS[2:], lev_l, col_l)):
        axs = sf.subplots(1, 2, subplot_kw=dict(projection=LCC))
        for ax, (tag, z, _) in zip(axs, fl):
            cf = lcc_map(ax, z, lev, cols)
            ncl_titles(ax, left="DUMMY DATA", right=tag)
        sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.8, pad=0.08, ticks=lev, format="%g", drawedges=True)
    fig.savefig(FIG / "panel_17_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Scales that fit the data.** The top fields have positive and negative values, so they get a diverging scale centred on 0; the bottom ones are positive only, so a sequential scale.
#   NCL's `testcmap` and `precip_11lev` are arbitrary tables for dummy data.
# - **Panel letters** (a) to (d) instead of "PLOT 1..4", and a unit-less, honest title: the data are synthetic.

# %%
fig = plt.figure(figsize=(9, 9.5), layout="constrained")
fig.suptitle("Synthetic data on a Lambert conformal window", fontweight="bold")
top, bot = fig.subfigures(2, 1)
k = 0
for sf, fl, lev, cmap, norm in ((top, FIELDS[:2], lev_u, "RdBu_r", mcolors.TwoSlopeNorm(0, -28, 28)), (bot, FIELDS[2:], lev_l, "YlGnBu", None)):
    axs = sf.subplots(1, 2, subplot_kw=dict(projection=LCC))
    for ax, (tag, z, _) in zip(axs, fl):
        cf = ax.contourf(xs, ys, z, levels=14, cmap=cmap, norm=norm, transform=LCC)
        ax.set_extent([x0, x1, y0, y1], crs=LCC)
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.STATES, lw=0.25, edgecolor="0.4")
        ax.set_title(f"({'abcd'[k]})", loc="left", fontweight="bold")
        k += 1
    sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.7, pad=0.05)
fig.savefig(FIG / "panel_17_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `mpLimitMode = "Corners"` with `mpLambertParallel1F/2F` and `mpLambertMeridianF` → `LambertConformal(central_longitude, standard_parallels)` and the two corners projected with `transform_point`.
# - `tfDoNDCOverlay = True` (data drawn in the plot's native space) → contour with the projected x, y of the window and `transform=LCC`.
# - Two `gsn_panel` calls with `gsnPanelTop/Bottom` → two `subfigures`; `gsn_text_ndc` → `fig.suptitle`.
# - The generator is `hackn.ncl_funcs.generate_2d_array`; see the note at the top.
