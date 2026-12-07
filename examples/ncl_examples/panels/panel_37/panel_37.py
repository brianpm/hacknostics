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
# # panel_37: a 4 x 3 panel of latitude-versus-year plots with four vertical labelbars
#
# Python version of NCL's [`panel_37.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_37.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling 12 plots in 4 rows x 3 columns where each row has its own palette and levels, and a vertical labelbar (with a rotated title) at the end of the row
# - Different year ranges in each column (1980-2005, 2025-2050, 2075-2100) with rotated tick labels, and y tick labels on the first column only
# - Figure strings "a)" to "l)" (`gsnPanelFigureStrings`)
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Twelve fields of latitude (30 to 41N by 0.5) against 26 years. These are not on a spherical grid (latitude by year), so the tiers are xarray → numpy.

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

years = [np.arange(1980, 2006), np.arange(2025, 2051), np.arange(2075, 2101)]
lat = np.arange(300, 411, 5) / 10.0
nlat, nyear = len(lat), 26
ranges = [(-6, 6), (-55, 5), (-220, 0), (-1, 9)]
rng = np.random.default_rng(37)
data = {}
for r, (lo, hi) in enumerate(ranges):
    for c in range(3):
        f = generate_2d_array(rng.integers(3, 11), rng.integers(7, 11), lo, hi, 37 + 3 * r + c, (nlat, nyear))
        data[r, c] = xr.DataArray(f, dims=("lat", "time"), coords={"lat": lat, "time": years[c]}, attrs={"units": "dummy"})
levels = [np.arange(-5, 6, 1), np.arange(-50, 1, 10), np.arange(-200, 1, 40), np.arange(0, 9, 1)]
palettes = [cmaps.ncl_default, cmaps.gui_default, cmaps.WhiteYellowOrangeRed, cmaps.precip2_17lev]
titles = ["Dummy data 1", "Dummy data 2", "Dummy data 3", "Dummy data 4 with a longer title"]
print({k: (round(float(v.min()), 1), round(float(v.max()), 1)) for k, v in list(data.items())[:4]})

# %% [markdown]
# ## Tiers
# Question: for each row, how does the mean over the 26 years vary with latitude (the profile NCL users would take with `dim_avg_n(x, 1)`)? xarray reduces over `time`; numpy over axis 1; the two must agree, and the ranges of every field are checked.

# %%
for (r, c), f in data.items():
    prof_xr = f.mean("time")
    prof_np = f.values.mean(axis=1)
    np.testing.assert_allclose(prof_xr.values, prof_np, rtol=1e-12)
    lo, hi = ranges[r]
    assert np.isclose(float(f.min()), lo) and np.isclose(float(f.max()), hi)
print("12 fields: ranges exact, latitude profiles agree")

# %% [markdown]
# ## Plot 1: NCL look
# One colour table per row, `levels` as given (explicit), a vertical labelbar beside the third column, whose title is rotated and sits to the right. Years on the x axis are labelled every 5 years starting at the first, rotated 90 degrees.
# The first column carries the y tick labels.

# %%
with ncl_style():
    fig = plt.figure(figsize=(8, 10))
    gs = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 0.07], left=0.1, right=0.92, top=0.92, bottom=0.07, hspace=0.45, wspace=0.12)
    n = 0
    for r in range(4):
        cols = ncl_palette(np.asarray(palettes[r].colors), len(levels[r]) + 1)
        for c in range(3):
            ax = fig.add_subplot(gs[r, c])
            cf = ax.contourf(data[r, c].time, data[r, c].lat, data[r, c].values, levels=levels[r], colors=cols, extend="both")
            ax.set_xticks(years[c][::5])
            ax.tick_params(axis="x", labelrotation=90, labelsize=7, top=False)
            ax.tick_params(axis="y", labelsize=7, right=False, labelleft=(c == 0))
            ax.yaxis.set_major_formatter(lambda v, p: f"{v:g}N")
            ax.set_title("abcdefghijkl"[n] + ")", loc="left", fontsize=9)
            n += 1
        cax = fig.add_subplot(gs[r, 3])
        cb = fig.colorbar(cf, cax=cax, ticks=levels[r])
        cb.ax.tick_params(labelsize=6)
        cb.set_label(titles[r], rotation=90, fontsize=7, labelpad=4)
        cb.ax.yaxis.set_label_position("right")
    fig.suptitle("4 x 3 panel plot with four vertical labelbars", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "panel_37_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Real axes labels:** the x axis is "year" and y is "latitude (degrees north)", written once on the outer edges, instead of rotated year labels on 12 plots.
# - **Row-wise sharing:** the x ticks of each column are shared down the rows (all four rows of a column cover the same years), so only the bottom plot shows years, and they are horizontal.
# - **Row titles on the colour bars,** and a perceptual palette for the three sequential rows; the diverging first row is centred on zero.

# %%
fig = plt.figure(figsize=(8.5, 9), layout="constrained")
axs = fig.subplots(4, 3, sharey=True, sharex="col")
pm = ["RdBu_r", "viridis", "YlOrRd_r", "magma_r"]
for r in range(4):
    for c in range(3):
        d = data[r, c]
        im = axs[r, c].contourf(d.time, d.lat, d.values, levels=levels[r], cmap=pm[r], extend="both")
        axs[r, c].set_title("abcdefghijkl"[r * 3 + c] + ")", loc="left", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=axs[r, :], pad=0.02, aspect=14).set_label(titles[r].replace(" with a longer title", ""), fontsize=8)
for c in range(3):
    axs[3, c].set_xlabel("year")
    axs[3, c].set_xticks(years[c][::5])
for r in range(4):
    axs[r, 0].set_ylabel("latitude (degrees N)", fontsize=8)
fig.suptitle("4 x 3 panel plot with four vertical colorbars", fontweight="bold")
fig.savefig(FIG / "panel_37_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `lbLabelBarOn = True` only on column 3 and `gsn_panel`'s handling of the shrinking plot → an explicit narrow fourth GridSpec column for each row's colorbar.
# - `tmXBLabelAngleF = 90`, `tmXBLabelJust = "CenterLeft"` → `labelrotation=90`; `tmXBTickStartF` → the tick list starting at the first year; `lbTitleString`/`lbTitlePosition = "Right"` → `cb.set_label` on the right.
# - `gsnPanelFigureStrings` → `ax.set_title("a)", loc="left")`. `random_uniform` and `generate_2d_array` → seeded numpy stand-ins; the values are not NCL's.
