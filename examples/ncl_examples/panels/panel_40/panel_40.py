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
# # panel_40: four maps attached along their Y axes, then paneled to add a common title
#
# Python version of NCL's [`panel_40.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_40.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Attaching four map plots side by side (`gsn_attach_plots`, `gsnAttachPlotsYAxis`) so that they share edges and the left axis
# - One labelbar for the group (only the last plot draws one); a left and a right string on every plot
# - Using `gsn_panel` on a single (attached) plot as a "trick" to add a common title
# - Filling the ocean in white after the contours, so that only the land shows the data
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Four 90 x 180 fields on 60S to 12N, 90W to 60W (the west coast of South America), with ranges 270-310, 290-315, 260-309 and 275-311 K. Tiers: UXarray → xarray → numpy. NCL draws two frames (without and with the title); the first is `figures/panel_40_ncl_nt.png`.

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

nlat, nlon, minlat, maxlat, minlon, maxlon = 90, 180, -60, 12, -90, -60
lat, lon = np.linspace(minlat, maxlat, nlat), np.linspace(minlon, maxlon, nlon)
specs = [(10, 12, 270., 310.), (9, 14, 290., 315.), (10, 13, 260., 309.), (12, 15, 275., 311.)]
fields = [xr.DataArray(generate_2d_array(a, b, lo, hi, 0, (nlat, nlon)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}) for a, b, lo, hi in specs]
levels = np.arange(260, 306, 5)
OCEAN = cfeature.NaturalEarthFeature("physical", "ocean", "50m", facecolor="white", edgecolor="none")
COAST = cfeature.NaturalEarthFeature("physical", "coastline", "50m", facecolor="none", edgecolor="k", lw=0.6)

# %% [markdown]
# ## Tiers
# The area-weighted mean of each field, three ways. (All four use seed 0, as in NCL, so the shapes are alike; only the numbers of highs and lows and the ranges differ.)

# %%
means = [area_mean_tiers(f) for f in fields]
for (a, b, lo, hi), f, m in zip(specs, fields, means):
    assert np.isclose(float(f.min()), lo) and np.isclose(float(f.max()), hi)
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 0.01 * (hi - lo)
print("area means (K):", [round(m[1], 2) for m in means])

# %% [markdown]
# ## Plot 1: NCL look
# Four maps in one row with no gap, y tick labels on the first only and one vertical labelbar on the right. `WhiteBlueGreenYellowRed`, levels 260 to 305 by 5. Values are drawn over land only, as the white ocean is on top.

# %%
cols = ncl_palette(np.asarray(cmaps.WhiteBlueGreenYellowRed.colors), len(levels) + 1)


def attached(title=None):
    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(1, 4, left=0.08, right=0.88, top=0.85, bottom=0.1, wspace=0)
    for i, f in enumerate(fields):
        ax = fig.add_subplot(gs[i], projection=PC)
        cf = ax.contourf(lon, lat, f.values, levels=levels, colors=cols, extend="both", transform=PC)
        ax.add_feature(OCEAN, zorder=2)
        ax.add_feature(COAST, zorder=3)
        ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
        ax.set_yticks([-60, -40, -20, 0], crs=PC) if i == 0 else ax.set_yticks([])
        ax.set_xticks([])
        ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
        ax.tick_params(labelsize=8)
        ncl_titles(ax, left=f" Plot{i + 1}", right=f"Date{i + 1} ")
    cax = fig.add_axes([0.9, 0.1, 0.02, 0.75])
    fig.colorbar(cf, cax=cax, ticks=levels).ax.tick_params(labelsize=7)
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    return fig


with ncl_style():
    attached().savefig(FIG / "panel_40_ncl_nt.png")
    attached("Use gsn_panel 'trick' to add a common title").savefig(FIG / "panel_40_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shared axes, not attached plots.** `sharey=True` with a small `wspace` gives the same row without any attach step, and each map keeps its own title.
# - **Ocean shown as a light grey, not white,** so the land stays outlined even without the coastline, and the data are masked to the land *before* plotting (`NaN` over sea) instead of being painted over.
# - **One horizontal colorbar with a label and units** (the NCL bar has neither).

# %%
from cartopy.io import shapereader
import shapely.vectorized as sv
from shapely.ops import unary_union
land = unary_union(list(shapereader.Reader(shapereader.natural_earth("50m", "physical", "land")).geometries()))
LON, LAT = np.meshgrid(lon, lat)
on_land = sv.contains(land, LON, LAT)

fig, axs = plt.subplots(1, 4, figsize=(7.5, 6.4), subplot_kw=dict(projection=PC), sharey=True, layout="constrained")
for i, ax in enumerate(axs):
    im = ax.contourf(lon, lat, np.where(on_land, fields[i].values, np.nan), levels=levels, cmap="turbo", extend="both", transform=PC)
    ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
    ax.set_facecolor("0.9")
    ax.add_feature(COAST, lw=0.5)
    ax.set_title(f"Plot {i + 1}", fontsize=9, loc="left")
fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.6, pad=0.04, label="dummy temperature (K)")
fig.suptitle("Four maps in one row with a common title", fontweight="bold")
fig.savefig(FIG / "panel_40_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_attach_plots(plot1, (/plot2,plot3,plot4/), res1, res2)` → one `GridSpec` row with `wspace=0`; the axes are made the right shape for the common map extent by choosing the figure size.
# - The `gsn_panel(wks, plot1, (/1,1/), pres)` "trick" for a common title → `fig.suptitle`.
# - `mpFillDrawOrder = "PostDraw"` with a white ocean → the Natural Earth ocean polygon in white above the contours (plot 1) or masking the data to land (plot 2).
# - `generate_2d_array` → seeded stand-in; the values are not NCL's.
