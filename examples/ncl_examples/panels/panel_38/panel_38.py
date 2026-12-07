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
# # panel_38: three rows of regional maps, each row with its own title and a shared labelbar
#
# Python version of NCL's [`panel_38.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_38.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling three separate (1 x 4) sets of plots on one page, each with its own title and (for the lower two) a labelbar, placed with `gsnPanelTop`, `gsnPanelBottom` and `gsnPanelYF`
# - Zooming in on south-west Australia; filling the ocean in white *after* the contours, so that only land shows the data (`mpFillDrawOrder = "PostDraw"`)
# - Figure strings (DJF, MAM, JJA, SON) in each map; a labelbar title with a superscript (`mm season~S~-1~N~`)
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Twelve 30 x 30 fields on 35 to 30S, 114 to 119E: eight between 35 and 385 (two rows of seasonal "rainfall"), and four between -105 and 105 (anomalies). Tiers: UXarray → xarray → numpy.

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

minlat, maxlat, minlon, maxlon = -35, -30, 114, 119
lat, lon = np.linspace(minlat, maxlat, 30), np.linspace(minlon, maxlon, 30)
rng = np.random.default_rng(38)


def dummy_data(lo, hi, n):
    """`n` smooth random fields scaled to [lo, hi] (the number of highs and lows varies from field to field)."""
    out = [generate_2d_array(rng.integers(3, 11), rng.integers(7, 11), lo, hi, int(rng.integers(0, 100)), (30, 30)) for _ in range(n)]
    return xr.DataArray(np.array(out), dims=("index", "lat", "lon"), coords={"index": np.arange(n), "lat": lat, "lon": lon})


data1, data2 = dummy_data(35, 385, 8), dummy_data(-105, 105, 4)
seasons = ["DJF", "MAM", "JJA", "SON"]
OCEAN = cfeature.NaturalEarthFeature("physical", "ocean", "50m", facecolor="white", edgecolor="none")
COAST = cfeature.NaturalEarthFeature("physical", "coastline", "50m", facecolor="none", edgecolor="k", lw=0.5)

# %% [markdown]
# ## Tiers
# The area-weighted mean of each of the twelve fields, from true cell areas (UXarray), cos(latitude) weights (xarray) and a hand-written sum (numpy). On a 5 degree box the three agree closely.

# %%
means = [area_mean_tiers(f) for f in list(data1) + list(data2)]
for m in means:
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 0.01 * 210
print("area means (first row):", [round(m[1], 1) for m in means[:4]])
for d, lo, hi in [(data1, 35, 385), (data2, -105, 105)]:
    assert np.isclose(float(d.min()), lo) and np.isclose(float(d.max()), hi)

# %% [markdown]
# ## Plot 1: NCL look
# Three subfigures stacked, each (1 x 4) with its own bold title. Rows 2 and 3 have a labelbar with the title (mm season^-1); row 1 does not (in the script the labelbar resources are switched on only after the first `gsn_panel` call), which is
# kept here. The ocean is filled in white after the contours: contour fill over the sea is hidden.

# %%
lev1, lev2 = np.arange(40, 381, 20), np.arange(-100, 101, 10)
c1 = ncl_palette(np.asarray(cmaps.BlGrYeOrReVi200.colors), len(lev1) + 1)
c2 = ncl_palette(np.asarray(cmaps.precip4_diff_19lev.colors), len(lev2) + 1)


def row(sf, fields, lev, cols, title, bar):
    sf.suptitle(title, fontsize=8, fontweight="bold", y=0.97)
    gs = sf.add_gridspec(1, 4, left=0.04, right=0.96, top=0.88, bottom=0.28 if bar else 0.05, wspace=0.08)
    for i in range(4):
        ax = sf.add_subplot(gs[i], projection=PC)
        cf = ax.contourf(lon, lat, fields[i].values, levels=lev, colors=cols, extend="both", transform=PC)
        ax.add_feature(OCEAN, zorder=2)
        ax.add_feature(COAST, zorder=3)
        ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
        ax.text(0.97, 0.03, seasons[i], transform=ax.transAxes, ha="right", va="bottom", fontsize=7, zorder=5)
    if bar:
        cax = sf.add_axes([0.2, 0.1, 0.6, 0.06])
        cb = sf.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("(mm season$^{-1}$)", fontsize=7)


with ncl_style():
    fig = plt.figure(figsize=(10, 10))
    sfs = fig.subfigures(3, 1, hspace=0.02)
    row(sfs[0], data1[:4], lev1, c1, "Long title for the first row of plots", False)
    row(sfs[1], data1[4:], lev1, c1, "Long title for the second row of plots", True)
    row(sfs[2], data2, lev2, c2, "Long title for the third row of plots", True)
    fig.savefig(FIG / "panel_38_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One labelbar per variable, shared by every row that uses it.** Rows 1 and 2 are the same quantity on the same levels, so one bar serves both (in the NCL figure only the second row carries one, so the first row cannot be read).
# - **Rows and columns are labelled once** (season above each column, row title at the left) instead of a long title over each row and a label inside every map.
# - **The anomaly row is on a diverging palette centred on zero** (`RdBu`), where NCL's `precip4_diff_19lev` is similar but its neutral colours are not guaranteed to line up with zero.

# %%
fig, axs = plt.subplots(3, 4, figsize=(9, 8), subplot_kw=dict(projection=PC), layout="constrained")
for r in range(3):
    for i in range(4):
        f = data1[r * 4 + i] if r < 2 else data2[i]
        kw = dict(levels=np.arange(40, 381, 20), cmap="YlGnBu", extend="both") if r < 2 else dict(levels=np.arange(-100, 101, 20), cmap="RdBu", extend="both")
        im = axs[r, i].contourf(lon, lat, f.values, transform=PC, **kw)
        axs[r, i].add_feature(OCEAN, zorder=2)
        axs[r, i].add_feature(COAST, zorder=3)
        axs[r, i].set_extent([minlon, maxlon, minlat, maxlat], PC)
        if r == 0:
            axs[r, i].set_title(seasons[i])
    if r == 0:
        cb1 = None
    if r == 1:
        fig.colorbar(im, ax=axs[:2, :], shrink=0.6, label="seasonal total (mm season$^{-1}$)")
    if r == 2:
        fig.colorbar(im, ax=axs[2, :], shrink=0.6, orientation="horizontal", label="anomaly (mm season$^{-1}$)")
for r, lab in enumerate(["Row 1", "Row 2", "Anomaly"]):
    axs[r, 0].text(-0.08, 0.5, lab, transform=axs[r, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold")
fig.suptitle("Synthetic seasonal fields over south-west Australia", fontweight="bold")
fig.savefig(FIG / "panel_38_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Three `gsn_panel` calls with `gsnPanelTop`/`gsnPanelBottom`/`gsnPanelYF` (and a main-title position for each) → three subfigures of equal height, each with its own `suptitle`.
# - `mpFillDrawOrder = "PostDraw"` with a white ocean and transparent land → the Natural Earth `ocean` feature in white, drawn above the contours (`zorder`); `mpDataBaseVersion = "MediumRes"` → the 50m feature scale.
# - `lbTitleString = "(mm season~S~-1~N~)"` → mathtext `$^{-1}$`. `random_uniform`, `generate_2d_array` → seeded numpy; the numbers are not NCL's.
