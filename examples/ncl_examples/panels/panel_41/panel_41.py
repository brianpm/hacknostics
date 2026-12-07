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
# # panel_41: six surface-temperature maps with one labelbar and titles added to the whole panel
#
# Python version of NCL's [`panel_41.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_41.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Selecting time steps of a rectilinear (Gaussian) grid and paneling them 3 x 2 with a common labelbar
# - Date strings from the time axis used as figure strings (`cd_string`)
# - Adding left, right and main titles to a whole panel (NCL's `draw_panel_titles` procedure, written from the plots' bounding boxes)
#
# Surface temperature `tsurf` from `rectilinear_grid_2D.nc` (a 96 x 192 Gaussian grid, 6-hourly from 1 January 2001): time steps 0, 6, 18, 24, 30 and 36. Tiers: UXarray → xarray → numpy.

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

import pandas as pd

ds = open_dataset("rectilinear_grid_2D.nc")
tsurf = ds["tsurf"]
fili = "rectilinear_grid_2D.nc"
idx = [0, 6, 18, 24, 30, 36]
dates = [pd.Timestamp(t).strftime("%d-%b %Y (%HH)") for t in tsurf.time.values[idx]]      # NCL: cd_string(time, "%D-%c %Y (%HH)")
print(dates)

# %% [markdown]
# ## Tiers
# The global (area-weighted) mean surface temperature at each of the six times, three ways. The grid is Gaussian, so the latitudes are not evenly spaced; UXarray's `Grid.from_structured` takes the true cell areas from the
# latitudes it is given, and the `cos(latitude)` weights of the other two tiers are a close but not identical stand-in.

# %%
res = np.array([area_mean_tiers(tsurf.isel(time=i)) for i in idx])
np.testing.assert_allclose(res[:, 1], res[:, 2], rtol=1e-9)
assert np.abs(res[:, 0] - res[:, 1]).max() < 0.5
print("global mean tsurf (K): UXarray / xarray / numpy")
for d, r in zip(dates, res):
    print(f"  {d}: {r[0]:.2f} {r[1]:.2f} {r[2]:.2f}")

# %% [markdown]
# ## Plot 1: NCL look
# Levels 250 to 310 by 1 (61 levels, so the default `ncl_default` table is thinned to 62 colours), one labelbar 0.8 of the width below the panel, dates as figure strings.
# `draw_panel_titles` finds the top of the plots and the left and right edges of the panel from their bounding boxes and puts the titles there; here the axes positions give the same numbers.

# %%
levels = np.arange(250, 311, 1)
cols = ncl_palette(np.asarray(cmaps.ncl_default.colors), len(levels) + 1)
with ncl_style():
    fig = plt.figure(figsize=(8.5, 10.5))
    gs = fig.add_gridspec(3, 2, left=0.09, right=0.97, top=0.9, bottom=0.14, hspace=0.12, wspace=0.18)
    axs = []
    for k, i in enumerate(idx):
        ax = fig.add_subplot(gs[divmod(k, 2)], projection=PC)
        lon, lat, z = cyclic(tsurf.isel(time=i))
        cf = ax.contourf(lon, lat, z, levels=levels, colors=cols, extend="both", transform=PC)
        ax.coastlines(lw=0.4)
        ax.set_global()
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=PC)
        ax.set_yticks([-60, -30, 0, 30, 60], crs=PC)
        ax.xaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("W" if v < 0 else "E" if v > 0 else ""))
        ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
        ax.tick_params(labelsize=6)
        ax.text(0.98, 0.03, dates[k], transform=ax.transAxes, ha="right", va="bottom", fontsize=6, bbox=dict(fc="w", ec="none", pad=1))
        axs.append(ax)
    cax = fig.add_axes([0.1, 0.07, 0.8, 0.022])
    fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels[::5]).ax.tick_params(labelsize=7)
    fig.canvas.draw()
    pos = [a.get_position() for a in axs]
    top = max(p.y1 for p in pos)
    xl, xr_ = min(p.x0 for p in pos), max(p.x1 for p in pos)
    fig.text(xl, top + 0.012, tsurf.attrs["long_name"], ha="left", va="bottom", fontsize=9)
    fig.text(xr_, top + 0.012, "degK", ha="right", va="bottom", fontsize=9)
    fig.text((xl + xr_) / 2, top + 0.035, fili, ha="center", va="bottom", fontsize=12, fontweight="bold")
    fig.savefig(FIG / "panel_41_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A projection that does not stretch the poles and a perceptual palette** (`RdYlBu_r` at 5 K intervals; 1 K intervals on a 60 K range give 61 colours that nobody can tell apart).
# - **The date is the title of each map**, and the top-level title says what and in which unit, with the global mean from the tiers added where the eye needs it.
# - **Constrained layout** replaces the bounding-box arithmetic of `draw_panel_titles`.

# %%
fig, axs = plt.subplots(3, 2, figsize=(9, 9), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
for ax, i, d, r in zip(axs.ravel(), idx, dates, res):
    lon, lat, z = cyclic(tsurf.isel(time=i))
    cf = ax.contourf(lon, lat, z, levels=np.arange(220, 326, 5), cmap="RdYlBu_r", extend="both", transform=PC)
    ax.coastlines(lw=0.4)
    ax.set_title(f"{d}   (mean {r[1]:.1f} K)", fontsize=9)
fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.6, pad=0.03, label="surface temperature (K)")
fig.suptitle(f"{fili}: {tsurf.attrs['long_name']}", fontweight="bold")
fig.savefig(FIG / "panel_41_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cd_string(time, "%D-%c %Y (%HH)")` → `pd.Timestamp(t).strftime("%d-%b %Y (%HH)")`; NCL's `%c` is the month abbreviation.
# - `gsnPanelSave = True` + `draw_panel_titles` (a procedure of about 60 lines that reads the plots' viewports and bounding boxes) → axes positions from `ax.get_position()` after a draw, and three `fig.text` calls.
# - `gsnPanelLabelBar` with `pmLabelBarWidthF = 0.8` → one `colorbar` axes of 0.8 figure width.
# - The data have a minimum of 219.6 and a maximum of 321.5 K, beyond the levels 250 to 310, so both ends of the colorbar are arrows (`extend="both"`).
