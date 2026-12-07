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
# # panel_36: four plots, one title, three labelbars
#
# Python version of NCL's [`panel_36.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_36.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling four plots in 2 x 2 where the top two have their own labelbars and the bottom two share one
# - Making the bottom plots' own labelbars invisible, and drawing a common labelbar from the plots' stored levels and labels
# - Different colour tables for different plots (`BlueRed`, `BlueYellowRed`, `NCV_banded`)
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Four 100 x 100 fields with ranges (-19, 16), (0, 100), (-50, 10) and (-40, 20). These are index grids with no latitudes and longitudes, so the tiers are xarray → numpy. Plot 2 uses levels 0 to 100 by 2.5;
# the other three use automatic "nice" levels.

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

nx = ny = 100
specs = [(10, 10, -19., 16., 0), (10, 10, 0., 100., 3), (10, 12, -50., 10., 1), (10, 15, -40., 20., 2)]
fields = xr.DataArray(np.array([generate_2d_array(a, b, lo, hi, s, (ny, nx)) for a, b, lo, hi, s in specs]),
                      dims=("plot", "y", "x"), coords={"plot": [1, 2, 3, 4], "y": np.arange(ny), "x": np.arange(nx)})


def auto_levels(a):
    """NCL's default ('ManualLevels' without limits): a nice interval giving at most about 16 levels."""
    mn, mx, sp = nice_mnmxintvl(float(a.min()), float(a.max()), 16, False)
    return np.arange(mn, mx + sp / 2, sp)


levels = [auto_levels(fields[0]), np.arange(0, 100.1, 2.5), auto_levels(fields[2]), auto_levels(fields[3])]
for i, lev in enumerate(levels, 1):
    print(f"plot {i}: {len(lev)} levels from {lev[0]:g} to {lev[-1]:g}")

# %% [markdown]
# ## Tiers
# Question: how much of each plot's area lies in each colour band (the share of grid cells per level interval)? `xarray` bins with `np.digitize` through `xr.apply_ufunc`; numpy uses `np.histogram` on the same edges. The bands include the two open-ended ones, so the shares sum to one.

# %%
for i, lev in enumerate(levels):
    a = fields[i]
    edges = np.concatenate([[-np.inf], lev, [np.inf]])
    share_np = np.histogram(a.values.ravel(), bins=edges)[0] / a.size
    band = xr.apply_ufunc(np.digitize, a, kwargs=dict(bins=lev))
    share_xr = np.array([float((band == b).mean()) for b in range(len(lev) + 1)])
    np.testing.assert_allclose(share_xr, share_np, atol=1e-12)
    assert np.isclose(share_np.sum(), 1.0)
print("band shares from xarray and numpy agree for all four plots")

# %% [markdown]
# ## Plot 1: NCL look
# Plots 1 and 2 get a labelbar each; plots 3 and 4 get none, and one labelbar underneath them spans both, labelled with plot 3's levels, as in the script. (Plot 4's levels are different, so the common bar is
# only right for plot 3: a flaw in the NCL example that the second figure fixes.) The common bar uses the full `NCV_banded` table thinned to the number of levels.

# %%
pal = [cmaps.BlueRed, cmaps.BlueYellowRed, cmaps.NCV_banded, cmaps.NCV_banded]
cols = [ncl_palette(np.asarray(p.colors), len(lv) + 1) for p, lv in zip(pal, levels)]
with ncl_style():
    fig = plt.figure(figsize=(8, 9))
    gs = fig.add_gridspec(2, 2, left=0.1, right=0.95, top=0.9, bottom=0.17, hspace=0.38, wspace=0.25)
    axs, cfs = [], []
    for i in range(4):
        ax = fig.add_subplot(gs[divmod(i, 2)])
        cf = ax.contourf(fields.x, fields.y, fields[i].values, levels=levels[i], colors=cols[i], extend="both")
        ax.tick_params(labelsize=7)
        axs.append(ax); cfs.append(cf)
    for i in (0, 1):
        cax = axs[i].inset_axes([0.0, -0.22, 1.0, 0.07])
        cb = fig.colorbar(cfs[i], cax=cax, orientation="horizontal", ticks=levels[i][::2 if i == 0 else 4])
        cb.ax.tick_params(labelsize=6)
    p3, p4 = axs[2].get_position(), axs[3].get_position()
    cax = fig.add_axes([p3.x0, 0.05, p4.x1 - p3.x0, 0.035])
    cb = fig.colorbar(cfs[2], cax=cax, orientation="horizontal", ticks=levels[2])
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Four plots, one title, three labelbars", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "panel_36_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Plots 3 and 4 share levels, so the shared labelbar is true.** The levels run over the range of both fields (-50 to 20) and the bar is made from the same mappable that draws the plots.
# - **Plot 1 uses a diverging map centred on zero** (its data run from -19 to 16) and plot 2 a sequential one; the banded NCV table is replaced with `viridis` for plots 3 and 4, since bands that alternate colours are read as categories.

# %%
fig = plt.figure(figsize=(8, 8.6), layout="constrained")
axs = fig.subplots(2, 2, sharex=True, sharey=True)
lev34 = np.arange(-50, 20.1, 5)
c1 = axs[0, 0].contourf(fields.x, fields.y, fields[0].values, levels=np.arange(-20, 20.1, 4), cmap="RdBu_r", extend="both")
c2 = axs[0, 1].contourf(fields.x, fields.y, fields[1].values, levels=np.arange(0, 100.1, 10), cmap="YlGnBu")
c3 = axs[1, 0].contourf(fields.x, fields.y, fields[2].values, levels=lev34, cmap="viridis", extend="both")
c4 = axs[1, 1].contourf(fields.x, fields.y, fields[3].values, levels=lev34, cmap="viridis", extend="both")
fig.colorbar(c1, ax=axs[0, 0], orientation="horizontal", pad=0.04)
fig.colorbar(c2, ax=axs[0, 1], orientation="horizontal", pad=0.04)
fig.colorbar(c4, ax=axs[1, :], orientation="horizontal", pad=0.04, shrink=0.8, label="plots 3 and 4 (same levels)")
for ax, lab in zip(axs.ravel(), "abcd"):
    ax.set_title(lab + ")", loc="left", fontweight="bold")
fig.suptitle("Four plots, one title, three labelbars", fontweight="bold")
fig.savefig(FIG / "panel_36_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The invisible labelbars (transparent fills, white labels) and `getvalues` to recover `vpXF`, `vpWidthF` and the labels exist only to reserve space and position a common bar; matplotlib needs none of that: the common colorbar's axes
#   are placed from the two plots' positions with `ax.get_position()`.
# - `gsnPanelSave` / `gsn_labelbar_ndc` → `fig.add_axes` + `fig.colorbar(cax=...)`.
# - `span_color_rgba(palette, n)` → `ncl_palette(colors, n)` (thin a table to `n` colours). `generate_2d_array` → seeded stand-in; values are not NCL's.
