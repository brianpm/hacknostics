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
# # panel_39: four dummy plots with four different colour tables, paneled automatically and then placed by hand
#
# Python version of NCL's [`panel_39.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_39.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling four contour plots, each with its own colour table (`BlueDarkRed18`, `BrownBlue12`, `BlueDarkOrange18`, `GreenMagenta16`)
# - Printing the viewport positions that `gsn_panel` chose (`gsnPanelDebug`) and then drawing the same four plots at those positions without `gsn_panel`
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Four 100 x 100 fields with ranges (-19, 16), (10, 50), (-30, -10) and (30, 90). These are index grids, so the tiers are xarray → numpy. NCL draws two frames; here the second is saved as `figures/panel_39_ncl_2.png`.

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

specs = [(5, 10, -19, 16, 0), (3, 15, 10, 50, 1), (8, 13, -30, -10, 2), (4, 12, 30, 90, 3)]
fields = xr.DataArray(np.array([generate_2d_array(a, b, lo, hi, s, (100, 100)) for a, b, lo, hi, s in specs]),
                      dims=("plot", "y", "x"), coords={"plot": [1, 2, 3, 4], "y": np.arange(100), "x": np.arange(100)})
palettes = [cmaps.BlueDarkRed18, cmaps.BrownBlue12, cmaps.BlueDarkOrange18, cmaps.GreenMagenta16]


def auto_levels(a):
    """NCL's default levels: a nice interval giving at most about 16 levels."""
    mn, mx, sp = nice_mnmxintvl(float(a.min()), float(a.max()), 16, False)
    return np.arange(mn, mx + sp / 2, sp)


levels = [auto_levels(fields[i]) for i in range(4)]
print([(lv[0], lv[-1], round(float(np.diff(lv)[0]), 2)) for lv in levels])

# %% [markdown]
# ## Tiers
# For each plot the share of grid cells in the top colour band (at or above the last level). xarray with a boolean mean; numpy with `np.count_nonzero`; the two agree exactly.

# %%
for i in range(4):
    a = fields[i]
    share_xr = float((a >= levels[i][-1]).mean())
    share_np = np.count_nonzero(a.values >= levels[i][-1]) / a.size
    np.testing.assert_allclose(share_xr, share_np, atol=1e-15)
    assert np.isclose(float(a.min()), specs[i][2]) and np.isclose(float(a.max()), specs[i][3])
    print(f"plot {i + 1}: {100 * share_xr:.1f}% of cells at or above {levels[i][-1]:g}")

# %% [markdown]
# ## Plot 1: NCL look
# `gsn_panel(wks, plot, (/2,2/))`: a 2 x 2 grid with each plot's labelbar below it. Frame 2 (`figures/panel_39_ncl_2.png`) repeats it with the viewport positions `gsnPanelDebug` printed: width and height 0.335466, x at 0.151784 and 0.539827, y at 0.972398 and 0.472398.

# %%
cols = [ncl_palette(np.asarray(p.colors), len(lv) + 1) for p, lv in zip(palettes, levels)]


def draw(fig, ax, i):
    cf = ax.contourf(fields.x, fields.y, fields[i].values, levels=levels[i], colors=cols[i], extend="both")
    ax.tick_params(labelsize=7)
    ncl_titles(ax, left="DUMMY DATA", right=f"PLOT {i + 1}")
    cax = ax.inset_axes([0.0, -0.2, 1.0, 0.06])
    fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels[i][::2]).ax.tick_params(labelsize=6)


with ncl_style():
    fig = plt.figure(figsize=(8, 8))
    gs = fig.add_gridspec(2, 2, left=0.1, right=0.92, top=0.9, bottom=0.12, hspace=0.45, wspace=0.28)
    for i in range(4):
        draw(fig, fig.add_subplot(gs[divmod(i, 2)]), i)
    fig.savefig(FIG / "panel_39_ncl.png")
    fig = plt.figure(figsize=(8, 8))
    w = 0.335466
    for i, (x, ytop) in enumerate([(0.151784, 0.972398), (0.539827, 0.972398), (0.151784, 0.472398), (0.539827, 0.472398)]):
        draw(fig, fig.add_axes([x, ytop - w, w, w]), i)
    fig.savefig(FIG / "panel_39_ncl_2.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Hand-placed axes are not needed:** `layout="constrained"` finds a layout with the same result, and keeps working when a label or font size changes (the typed-in coordinates of the second frame do not).
# - **Palettes chosen for the data:** a diverging map centred on zero for plot 1 (the only field with both signs), sequential maps for the others, and labelled panels (a to d) in place of the "DUMMY DATA / PLOT n" strings.

# %%
from matplotlib.colors import TwoSlopeNorm
fig, axs = plt.subplots(2, 2, figsize=(7.5, 8), layout="constrained", sharex=True, sharey=True)
kw = [dict(cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-19, vcenter=0, vmax=16)), dict(cmap="viridis"), dict(cmap="Blues_r"), dict(cmap="magma_r")]
for i, ax in enumerate(axs.ravel()):
    im = ax.contourf(fields.x, fields.y, fields[i].values, levels=levels[i], extend="both", **kw[i])
    ax.set_title("abcd"[i] + ")", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.04)
fig.suptitle("Four dummy plots, four colour tables", fontweight="bold")
fig.savefig(FIG / "panel_39_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelDebug = True` prints the viewport sizes and positions `gsn_panel` computes, so that they can be pasted in as `vpXF`, `vpYF`, `vpWidthF`, `vpHeightF`; the equivalent is `fig.add_axes([x, y_bottom, w, h])` (NCL's `vpYF` is the *top* edge).
# - `cnFillPalette = "BlueDarkRed18"` → `cmaps.BlueDarkRed18`, thinned by `ncl_palette` to the number of levels chosen automatically.
# - `generate_2d_array` → seeded stand-in; the values are not NCL's.
