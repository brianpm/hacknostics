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
# # panel_22: two panel columns, each with its own title and labelbar
#
# Python version of NCL's [`panel_22.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_22.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Combining two sets of paneled plots on one page (`gsnPanelLeft`, `gsnPanelRight`)
# - Drawing two labelbars and a separate title (`gsnPanelMainString`, `gsnPanelMainPosXF`) for each set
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

FIELDS = [("PLOT 1", generate_2d_array(10, 10, -19.69, 15.82, 0, (129, 129)), (-19.69, 15.82)),
          ("PLOT 2", generate_2d_array(10, 10, -27.95, 15.85, 1, (129, 129)), (-27.95, 15.85)),
          ("PLOT 3", generate_2d_array(10, 10, 1.00, 7.17, 2, (129, 129)), (1.00, 7.17)),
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
# Left column: levels -20 to 20 by 2.5; right column: 0 to 8 by 1; both with `testcmap`. Each column is a subfigure with a bold title and a horizontal labelbar.

# %%
levs = [np.arange(-20, 20.1, 2.5), np.arange(0, 8.1, 1.0)]
titles = ["String for left column", "String for right column"]
pal = np.asarray(cmaps.testcmap.colors)
with ncl_style():
    fig = plt.figure(figsize=(10, 8.5), layout="constrained")
    for sf, fl, lev, t in zip(fig.subfigures(1, 2), (FIELDS[:2], FIELDS[2:]), levs, titles):
        axs = sf.subplots(2, 1, subplot_kw=dict(projection=LCC))
        cols = ncl_palette(pal, len(lev) + 1)
        for ax, (tag, z, _) in zip(axs, fl):
            cf = lcc_map(ax, z, lev, cols)
            ncl_titles(ax, left="DUMMY DATA", right=tag)
        sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.9, pad=0.06, ticks=lev[::2] if len(lev) > 10 else lev, format="%g", drawedges=True)
        sf.suptitle(t, fontweight="bold")
    fig.savefig(FIG / "panel_22_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Scale chosen per column from the data**: diverging and centred on 0 on the left (values of both signs), sequential on the right.
# - **A single title row** keeps the two column titles level, and panel letters replace "PLOT n".

# %%
fig = plt.figure(figsize=(10, 8.5), layout="constrained")
k = 0
for sf, fl, t, cmap, norm in zip(fig.subfigures(1, 2), (FIELDS[:2], FIELDS[2:]), titles, ("RdBu_r", "YlGnBu"), (mcolors.TwoSlopeNorm(0, -28, 28), None)):
    axs = sf.subplots(2, 1, subplot_kw=dict(projection=LCC))
    for ax, (tag, z, _) in zip(axs, fl):
        cf = ax.contourf(xs, ys, z, levels=14, cmap=cmap, norm=norm, transform=LCC)
        ax.set_extent([x0, x1, y0, y1], crs=LCC)
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.STATES, lw=0.25, edgecolor="0.4")
        ax.set_title(f"({'abcd'[k]})", loc="left", fontweight="bold")
        k += 1
    sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.8, pad=0.05)
    sf.suptitle(t, fontweight="bold")
fig.savefig(FIG / "panel_22_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelLeft/Right = 0.5` and `gsnPanelMainPosXF` → `fig.subfigures(1, 2)` with a `suptitle` in each; each subfigure has its own colour bar.
# - `pmTickMarkDisplayMode = "Always"` → `gridlines(draw_labels=True, lw=0)` gives the latitude/longitude tick labels on the Lambert map.
# - Synthetic data, as in panel_17.
