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
# # panel_23: twelve plots with shared axes, placed by hand
#
# Python version of NCL's [`panel_23.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_23.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling 12 plots touching each other, with shared axes: tick labels only on the outer edges
# - Adding a common labelbar and a main title by hand
# - Choosing contour levels that suit all of the data (`nice_mnmxintvl`)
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

ny = nx = 100
lows = [-19, -28, -25, -24, -21, -23, -27, -26, -22, -21, -24, -23]
highs = [16, 15, 18, 17, 16, 14, 18, 16, 15, 19, 18, 15]
data = np.stack([generate_2d_array(10, 10, lo, hi, i, (ny, nx)) for i, (lo, hi) in enumerate(zip(lows, highs))])

# %% [markdown]
# ## Tiers
# One set of levels must serve all 12 plots, so the data question is the overall minimum and maximum, from which `nice_mnmxintvl(min, max, 16)` picks the levels.
# `nice_mnmxintvl` here is written from NCL's documentation, not from its source, so edge cases could differ from NCL's.

# %%
da = xr.DataArray(data, dims=("plot", "y", "x"))
np.testing.assert_allclose(float(da.min()), data.min())
np.testing.assert_allclose(da.max("x").max("y").values, data.reshape(12, -1).max(axis=1))
mn, mx, sp = nice_mnmxintvl(float(da.min()), float(da.max()), 16, False)
levels = np.arange(mn, mx + sp / 2, sp)
print("overall range", float(da.min()), float(da.max()), "-> levels", mn, mx, "by", sp)

# %% [markdown]
# ## Plot 1: NCL look
# The plots are 0.2 x 0.2 of the page and abut each other. Only the outer axes keep ticks and labels: x on the top row and bottom row, y on the left column and right column;
# the two middle plots have none at all. NCL's hand-built labelbar sits at the bottom centre.

# %%
cols = ncl_palette(np.asarray(cmaps.StepSeq25.colors), len(levels) + 1)
with ncl_style():
    fig, axs = plt.subplots(4, 3, figsize=(7.5, 9.5), gridspec_kw=dict(hspace=0, wspace=0, left=0.2, right=0.8, top=0.9, bottom=0.22))
    for i, ax in enumerate(axs.ravel()):
        cf = ax.contourf(data[i], levels=levels, colors=cols, extend="both")
        r, c = divmod(i, 3)
        ax.tick_params(top=(r == 0), labeltop=(r == 0), bottom=(r == 3), labelbottom=(r == 3),
                       left=(c == 0), labelleft=(c == 0), right=(c == 2), labelright=(c == 2), labelsize=7)
        if i in (4, 7):
            ax.tick_params(top=False, bottom=False, left=False, right=False)
    cax = fig.add_axes([0.15, 0.10, 0.7, 0.03])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels, format="%g", drawedges=True)
    cb.ax.tick_params(length=0, labelsize=8)
    fig.text(0.5, 0.96, "This is a main title", ha="center", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "panel_23_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **`sharex`/`sharey` and `label_outer`** do the axis trimming automatically, with no per-plot rules.
# - **A diverging scale** (the data run from about -28 to 19, negative and positive), and a standard colour bar with a label; the colour bar's `extend` shows that values outside the levels exist.
# - **Panel letters** let the text refer to a plot.

# %%
fig, axs = plt.subplots(4, 3, figsize=(7.5, 8.5), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.04, wspace=0.04), layout="constrained")
norm = mcolors.TwoSlopeNorm(0, data.min(), data.max())
for i, ax in enumerate(axs.ravel()):
    im = ax.imshow(data[i], origin="lower", cmap="RdBu_r", norm=norm, aspect="equal")
    ax.text(0.04, 0.93, f"({chr(97 + i)})", transform=ax.transAxes, va="top", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    ax.label_outer()
fig.colorbar(im, ax=axs, shrink=0.6, label="value (synthetic)", orientation="horizontal", pad=0.03)
fig.suptitle("This is a main title", fontweight="bold")
fig.savefig(FIG / "panel_23_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Setting `vpXF`, `vpYF` and per-plot `tmXBOn`, `tmYLLabelsOn`, ... in a loop with `any(i.eq.(...))` tests → `plt.subplots(4, 3, hspace=0, wspace=0)` and `ax.tick_params(...)`, or just `sharex/sharey` with `label_outer()`.
# - The labelbar built from `getvalues plot "cnLevels" "cnFillColors"` → `fig.colorbar` from any one of the plots, because all share levels.
# - `maximize_output` has no counterpart.
