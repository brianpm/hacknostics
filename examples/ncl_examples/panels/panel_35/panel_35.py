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
# # panel_35: three plots attached along their Y axes, with one labelbar and a title
#
# Python version of NCL's [`panel_35.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_35.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Attaching plots along the Y axis (`gsn_attach_plots`), so that three plots share edges
# - Drawing one labelbar for the whole group, placed from the bounding box of the first plot (`NhlGetBB`)
# - Adding a main title above a plot, also from its bounding box
# - Choosing the contour levels from all the data (`nice_mnmxintvl`)
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Three 100 x 100 smooth fields, ranges (-19, 16), (-28, 15) and (-25, 18). Tiers: xarray → numpy only: these are index grids with no latitudes and
# longitudes, so there is no UXarray tier.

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
rngs = [(-19.0, 16.0, 0), (-28.0, 15.0, 1), (-25.0, 18.0, 2)]
data = xr.DataArray(np.array([generate_2d_array(10, 10, lo, hi, seed, (ny, nx)) for lo, hi, seed in rngs]),
                    dims=("plot", "y", "x"), coords={"plot": [0, 1, 2], "y": np.arange(ny), "x": np.arange(nx)})
mn, mx, sp = nice_mnmxintvl(float(data.min()), float(data.max()), 16, False)
levels = np.arange(mn, mx + sp / 2, sp)
print("levels:", mn, mx, sp, len(levels))

# %% [markdown]
# ## Tiers
# Question: which levels serve all three plots, and what is the mean of each field? xarray reductions against numpy, and the levels checked against the data range.

# %%
m_xr = data.mean(("y", "x")).values
m_np = np.array([data.values[k].mean() for k in range(3)])
np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
for k, (lo, hi, _) in enumerate(rngs):
    assert np.isclose(float(data[k].min()), lo) and np.isclose(float(data[k].max()), hi)
assert levels[0] >= data.min() - sp and levels[-1] <= data.max() + sp
print("field means:", np.round(m_xr, 2))

# %% [markdown]
# ## Plot 1: NCL look
# Three contour plots with no gap between them (`hspace=0`), shared X axis labels only at the bottom, `BlueYellowRed` fill, and a single horizontal labelbar below them with a bold title above.

# %%
cols = ncl_palette(np.asarray(cmaps.BlueYellowRed.colors), len(levels) + 1)
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(6, 9.5), sharex=True, gridspec_kw=dict(hspace=0, left=0.15, right=0.85, top=0.93, bottom=0.14))
    for k, ax in enumerate(axs):
        cf = ax.contourf(data.x, data.y, data[k].values, levels=levels, colors=cols, extend="both")
        ax.set_aspect("auto")
        ax.tick_params(labelsize=8)
    cax = fig.add_axes([0.15, 0.05, 0.7, 0.03])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Three dummy plots attached along Y axes", fontsize=12, fontweight="bold", y=0.97)
    fig.savefig(FIG / "panel_35_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shared axes make the attachment honest:** a single X axis, no repeated Y tick labels, and a panel label on each strip instead of three unlabelled plots.
# - **Perceptually uniform diverging map** (`RdBu_r`) centred on zero, since the data run through zero (`TwoSlopeNorm`), instead of blue-yellow-red.

# %%
fig, axs = plt.subplots(3, 1, figsize=(6, 8.5), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.03), layout="constrained")
norm = mcolors.TwoSlopeNorm(vmin=float(data.min()), vcenter=0, vmax=float(data.max()))
for k, ax in enumerate(axs):
    im = ax.pcolormesh(data.x, data.y, data[k].values, cmap="RdBu_r", norm=norm, shading="nearest", rasterized=True)
    ax.text(0.02, 0.92, "abc"[k], transform=ax.transAxes, fontweight="bold", va="top", bbox=dict(fc="w", ec="none", pad=1.5))
fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.7, pad=0.03, label="synthetic value")
fig.suptitle("Three dummy plots attached along Y axes", fontweight="bold")
fig.savefig(FIG / "panel_35_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_attach_plots` (plus `NhlGetBB`-based placement of a labelbar and a title) → a `subplots` grid with `hspace=0` and `sharex=True`; the labelbar and title are placed in figure coordinates.
# - NCL passes the labelbar `cnLevels` and `cnFillColors` queried from the plot with `getvalues`; here the same `levels` and `cols` arrays are used for the plots and the colorbar.
# - `generate_2d_array` → `hackn.ncl_funcs.generate_2d_array`, a seeded stand-in; the values are not NCL's.
