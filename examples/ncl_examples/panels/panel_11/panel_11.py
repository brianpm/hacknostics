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
# # panel_11: seven Hovmoeller plots in rows of 1, 3, 2 and 1, centred and left-justified
#
# Python version of NCL's [`panel_11.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_11.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Specifying how many plots to draw in each row (`gsnPanelRowSpec`, `/1,3,2,1/`)
# - Centring and left-justifying a ragged last row (`gsnPanelCenter`)
#
# Seven longitude windows (0-80E, 10-90E, ..., 60-140E) of `CHI` from `chi200_ud_smooth.nc`, as line contours -10 to 10 by 2.
# This is a time-longitude section, so there is no UXarray tier. Tiers: xarray → numpy.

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

ds = open_dataset("chi200_ud_smooth.nc", decode_times=False)
chi = ds["CHI"] / 1.0e6
windows = [(0, 80), (10, 90), (20, 100), (30, 110), (40, 120), (50, 130), (60, 140)]
subs = [chi.sel(lon=slice(a, b)) for a, b in windows]
print([s.shape[1] for s in subs], "longitudes in each window")

# %% [markdown]
# ## Tiers
# The time mean in each longitude window, with xarray and with numpy; NCL's `{a:b}` subscript is inclusive on both ends, as `slice(a, b)` is for a label-based `.sel`.

# %%
for (a, b), s in zip(windows, subs):
    m_np = np.nanmean(chi.values[:, (chi.lon.values >= a) & (chi.lon.values <= b)].astype("float64"))
    np.testing.assert_allclose(float(s.mean()), m_np, rtol=1e-4, atol=1e-8)
print("window means:", [round(float(s.mean()), 3) for s in subs])

# %% [markdown]
# ## Plot 1: NCL look
# `gsnPanelRowSpec = True` with `(/1,3,2,1/)` places 1, 3, 2 and 1 plots in the four rows. By default the short rows are centred (left) and with `gsnPanelCenter = False` they are left-justified (right).
# A 6-column grid does it: a row of 3 uses 2 columns each, a row of 2 uses 3 each, a single plot uses 6 (or 2 here, so that all plots stay the same width).

# %%
spec = [1, 3, 2, 1]
lev = np.arange(-10, 10.1, 2)


def hov(ax, s, title="Pacific Region"):
    cs = ax.contour(s["lon"], s["time"], s.values, levels=lev, colors="black", linewidths=0.6, negative_linestyles="dashed")
    ax.clabel(cs, fmt="%g", fontsize=6)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7, top=True, right=True)


def row_spec_panel(sf, center, label=lambda i: "Pacific Region"):
    gs = sf.add_gridspec(len(spec), 6, hspace=0.45, wspace=0.8, left=0.07, right=0.97, top=0.94, bottom=0.05)
    k = 0
    for r, n in enumerate(spec):
        start = (6 - 2 * n) // 2 if center else 0               # each plot spans 2 of the 6 columns
        for c in range(n):
            ax = sf.add_subplot(gs[r, start + 2 * c: start + 2 * c + 2])
            hov(ax, subs[k], label(k))
            k += 1


with ncl_style():
    fig = plt.figure(figsize=(12, 8))
    l, r = fig.subfigures(1, 2)
    row_spec_panel(l, True)
    l.suptitle("gsnPanelCenter = True (default)", fontsize=10, y=0.995)
    row_spec_panel(r, False)
    r.suptitle("gsnPanelCenter = False", fontsize=10, y=0.995)
    fig.savefig(FIG / "panel_11_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A title that says which window it is.** NCL gives every plot the same main title, "Pacific Region", which cannot be right for 0-80E; the titles here state each window.
# - **Shared time axis and one left y label per row**: only the first plot in each row carries the y tick labels, and the figure is drawn as one 4-row layout without ragged gaps (`GridSpec` with the same row spec).

# %%
fig = plt.figure(figsize=(8, 8.5), layout="constrained")
gs = fig.add_gridspec(len(spec), 6)
k = 0
first = None
for r, n in enumerate(spec):
    start = (6 - 2 * n) // 2
    for c in range(n):
        ax = fig.add_subplot(gs[r, start + 2 * c: start + 2 * c + 2], sharey=first)
        first = first or ax
        pm = ax.contourf(subs[k]["lon"], subs[k]["time"], subs[k].values, levels=lev, cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -10, 10), extend="both")
        a, b = windows[k]
        ax.set_title(f"{a}E to {b}E", loc="left", fontsize=9)
        ax.tick_params(labelleft=(c == 0))
        k += 1
fig.supylabel("Time index")
fig.supxlabel("Longitude (degrees east)")
fig.colorbar(pm, ax=fig.axes, shrink=0.5, label="CHI / 1e6", location="right")
fig.suptitle("Velocity potential, seven longitude windows", fontweight="bold")
fig.savefig(FIG / "panel_11_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelRowSpec = True` and `(/1,3,2,1/)` → a `GridSpec` with 6 columns and a slice of two per plot; the number of columns per plot is a choice.
# - `gsnPanelCenter` → the start column of each row (centred or 0).
# - NCL's two `gsn_panel` calls draw two frames; here the two variants are shown side by side.
