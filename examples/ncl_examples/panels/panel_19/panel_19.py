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
# # panel_19: adjusting where plots sit in a panel
#
# Python version of NCL's [`panel_19.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_19.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling four plots on a page
# - Adjusting the X and Y positions of plots in a panel (`gsnPanelXF`, `gsnPanelYF`)
# - Zooming in on a region of a map centred on 180 degrees, with a common labelbar
#
# Sea surface temperature anomalies (`SSTA`) from `sst8292a.nc` for four months (December 1982, August 1990, May 1987, November 1984), between 100E and 300E and 60S and 60N.
# NCL draws three frames (default positions, right column moved, bottom row moved) and prints position information with `gsnPanelDebug`; here the first and the last are shown side by side.
# Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_palette, ncl_style

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
CC = ccrs.PlateCarree(central_longitude=180)           # NCL: mpCenterLonF = 180
MONTHS = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ds = open_dataset("sst8292a.nc", decode_times=False)
ssta = ds["SSTA"]
dates = [198212, 199008, 198705, 198411]
conv_date = lambda d: f"{MONTHS[d % 100]} {d // 100}"                 # NCL's conv_date function
at = lambda d: ssta.isel(time=int(np.where(ds["date"].values == d)[0][0])).sel(lat=slice(-60, 60), lon=slice(100, 300))
fields = [at(d) for d in dates]
print([conv_date(d) for d in dates])

# %% [markdown]
# ## Tiers
# The area-weighted mean anomaly over the plotted region for each month. UXarray uses true cell areas of the regional structured grid.

# %%
for d, f in zip(dates, fields):
    m_ux, m_xr, m_np = area_mean_tiers(f.astype("float64"))
    np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
    assert abs(m_ux - m_xr) < 0.02
    print(f"{conv_date(d):>16}: UXarray {m_ux:+.3f}  xarray {m_xr:+.3f}  numpy {m_np:+.3f}  C")

# %% [markdown]
# ## Plot 1: NCL look
# A map centred on 180 has axis values `lon - 180`, so the tick labels are shifted back (as in conOncon_2). On the left the four plots are at their default positions; on the right the rightmost
# column is moved to x = 0.53 and the bottom row to y = 0.48, which closes the gaps (NCL's `gsnPanelXF`, `gsnPanelYF`). In matplotlib any axes can be moved with `set_position`.

# %%
lev = np.arange(-5, 5.1, 0.5)
cols = ncl_palette(np.asarray(cmaps.BlueRed.colors), len(lev) + 1)


def sst_map(ax, a):
    cf = ax.contourf(a.lon.values, a.lat.values, a.values, levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_extent([-80, 120, -60, 60], CC)
    ax.add_feature(cfeature.LAND, facecolor="0.8", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    xt = [-80, -30, 20, 70, 120]
    ax.set_xticks(xt, crs=CC)
    ax.set_xticklabels([f"{abs(((x + 360) % 360)) if (x + 360) % 360 <= 180 else 360 - (x + 360) % 360}{'E' if (x + 360) % 360 <= 180 else 'W'}" for x in [x + 180 for x in xt]])
    ax.set_yticks([-60, -30, 0, 30, 60], crs=CC)
    ax.set_yticklabels(["60S", "30S", "0", "30N", "60N"])
    ax.tick_params(right=False, top=False)
    return cf


def four(sf, adjust, title):
    axs = sf.subplots(2, 2, subplot_kw=dict(projection=CC), gridspec_kw=dict(left=0.08, right=0.97, top=0.88, bottom=0.2, hspace=0.5, wspace=0.3))
    for ax, f, d in zip(axs.ravel(), fields, dates):
        cf = sst_map(ax, f)
        ax.set_title(conv_date(d), fontsize=9)
    if adjust:                                               # move the right column left and the bottom row up
        for ax in axs[:, 1]:
            p = ax.get_position()
            ax.set_position([p.x0 - 0.03, p.y0, p.width, p.height])
        for ax in axs[1]:
            p = ax.get_position()
            ax.set_position([p.x0, p.y0 + 0.04, p.width, p.height])
    cax = sf.add_axes([0.15, 0.08, 0.7, 0.03])
    cb = sf.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev[::2], format="%g", drawedges=True)
    cb.ax.tick_params(length=0)
    sf.suptitle(title, fontsize=10)


with ncl_style():
    fig = plt.figure(figsize=(12, 5.5))
    left, right = fig.subfigures(1, 2)
    four(left, False, "Default X and Y positions of all plots")
    four(right, True, "Adjust X position of rightmost plots and Y of bottommost")
    fig.savefig(FIG / "panel_19_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Chronological order.** NCL's order (Dec 1982, Aug 1990, May 1987, Nov 1984) is arbitrary; sorting by date makes the panel readable as a sequence.
# - **No hand-placed positions.** `layout="constrained"` closes the gaps without `gsnPanelXF/YF`, and the colour scale is a diverging one centred on zero with one shared labelled colour bar.

# %%
order = np.argsort(dates)
fig, axs = plt.subplots(2, 2, figsize=(10, 6), subplot_kw=dict(projection=CC), layout="constrained")
for ax, i in zip(axs.ravel(), order):
    a = fields[i]
    pm = ax.pcolormesh(a.lon.values, a.lat.values, a.values, cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -5, 5), transform=PC)
    ax.set_extent([-80, 120, -60, 60], CC)
    ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    ax.set_title(conv_date(dates[i]), loc="left", fontsize=10)
    ax.set_xticks([-80, -30, 20, 70, 120], crs=CC)
    ax.set_xticklabels(["100E", "150E", "160W", "110W", "60W"])
    ax.set_yticks([-60, -30, 0, 30, 60], crs=CC)
    ax.set_yticklabels(["60S", "30S", "0", "30N", "60N"])
fig.colorbar(pm, ax=axs, shrink=0.6, extend="both", label="SST anomaly (°C)")
fig.savefig(FIG / "panel_19_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelXF` / `gsnPanelYF` (page fractions, -1 meaning "leave alone") → `ax.set_position(...)` after creating the axes; with `layout="constrained"` it is rarely needed.
# - `gsnPanelDebug` prints where `gsn_panel` put each plot; matplotlib's equivalent is `ax.get_position()`.
# - `conv_date` in NCL slices the date string; the Python version uses integer division and remainder.
# - `mpCenterLonF = 180` → `PlateCarree(central_longitude=180)`; tick labels have to be converted back to the data longitudes by hand.
