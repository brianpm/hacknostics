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
# # panel_30: a 4 x 8 panel of map tiles, each with two bar charts overlaid
#
# Python version of NCL's [`panel_30.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_30.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Cutting the globe into 45 x 45 degree map tiles and paneling them with no white space between them
# - Overlaying two bar charts on each map (`overlay`): one filled with a colour, one transparent (outline only), drawn on a shared reference line (`gsnYRefLine`)
# - Drawing land fill below the bars (`mpFillDrawOrder = "PreDraw"`); tick labels on the left column only
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# The 2 x 32 bar charts, 10 bars each, are uniform random numbers between 0 and 100. Tiers: xarray → numpy only: the tiles are
# not a grid on which UXarray would help.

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

nlat_t, nlon_t, nbars = 4, 8, 10
dlat, dlon = 180 // nlat_t, 360 // nlon_t                      # 45 degrees each
lons0 = np.arange(-180, 180, dlon)
lats0 = np.arange(-90, 90, dlat)
rng = np.random.default_rng(30)
y = xr.DataArray(rng.uniform(0, 100, (2, nlat_t * nlon_t, nbars)), dims=("set", "tile", "bar"),
                 coords={"set": ["filled", "outline"], "tile": np.arange(nlat_t * nlon_t), "bar": np.arange(1, nbars + 1)})
print(y.shape, float(y.min()), float(y.max()))

# %% [markdown]
# ## Tiers
# The question for each tile: which of its two bar charts has the larger mean, and how many tiles favour the filled one?
# Computed with xarray reductions and then with plain numpy, which must agree exactly.

# %%
mean_xr = y.mean("bar")                                         # (set, tile)
filled_wins_xr = int((mean_xr.sel(set="filled") > mean_xr.sel(set="outline")).sum())
v = y.values
mean_np = v.mean(axis=2)
filled_wins_np = int((mean_np[0] > mean_np[1]).sum())
np.testing.assert_allclose(mean_xr.values, mean_np, rtol=1e-12)
assert filled_wins_xr == filled_wins_np
print(f"tiles where the filled chart has the larger mean: {filled_wins_xr} of {nlat_t * nlon_t}")

# %% [markdown]
# ## Plot 1: NCL look
# Tile `(row, col)` covers latitudes `lat0 .. lat0+45` and longitudes `lon0 .. lon0+45`; row 0 is the northernmost, as in the panel.
# Both bar charts share the reference line at the data minimum and the y range `min .. max + 2`. The inner axes are transparent so that the land fill shows through.

# %%
ref, top = float(y.min()), float(y.max()) + 2
with ncl_style():
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(nlat_t, nlon_t, left=0.04, right=0.995, top=0.93, bottom=0.01, wspace=0, hspace=0)
    for r in range(nlat_t):
        for c in range(nlon_t):
            lat0, lon0 = lats0[nlat_t - 1 - r], lons0[c]
            k = r * nlon_t + c
            ax = fig.add_subplot(gs[r, c], projection=PC)
            ax.set_extent([lon0, lon0 + dlon, lat0, lat0 + dlat], PC)
            ax.add_feature(cfeature.LAND, facecolor="0.8", edgecolor="none", zorder=0)
            ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=1)
            ax.set_xticks([]); ax.set_yticks([lat0, lat0 + dlat // 2], crs=PC) if c == 0 else ax.set_yticks([])
            ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
            ax.tick_params(labelsize=6, labelleft=(c == 0), left=(c == 0))
            bax = ax.inset_axes([0, 0, 1, 1], zorder=5)
            bax.patch.set_alpha(0)
            bax.axis("off")
            bax.set_xlim(0.5, nbars + 0.5); bax.set_ylim(ref, top)
            bax.bar(y.bar, y.values[0, k] - ref, bottom=ref, width=1, color="#eedc82", edgecolor="none")     # lightgoldenrod2
            bax.bar(y.bar, y.values[1, k] - ref, bottom=ref, width=1, facecolor="none", edgecolor="k", lw=0.6)
    fig.suptitle("Maps with filled and transparent bars", fontsize=13, fontweight="bold")
    fig.savefig(FIG / "panel_30_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The two series are told apart by colour,** with a legend, rather than by "filled" against "outline", which only reads when you already know the rule.
# - **A scale for the bars.** The bars have no axis in the NCL figure, so their heights mean nothing; each tile here gets a thin guide line at 50, and the shared range is stated.
# - **Quiet map base** (pale land, no ticks on every tile) so that the bars are the figure, with tile edges labelled by corner coordinates once, on the outside.

# %%
from matplotlib.patches import Patch
fig = plt.figure(figsize=(14, 7.6), layout="none")
gs = fig.add_gridspec(nlat_t, nlon_t, left=0.04, right=0.995, top=0.9, bottom=0.04, wspace=0.03, hspace=0.03)
for r in range(nlat_t):
    for c in range(nlon_t):
        lat0, lon0 = lats0[nlat_t - 1 - r], lons0[c]
        k = r * nlon_t + c
        ax = fig.add_subplot(gs[r, c], projection=PC)
        ax.set_extent([lon0, lon0 + dlon, lat0, lat0 + dlat], PC)
        ax.add_feature(cfeature.LAND, facecolor="0.93", edgecolor="none")
        ax.add_feature(cfeature.COASTLINE, lw=0.3, edgecolor="0.5")
        bax = ax.inset_axes([0.05, 0.05, 0.9, 0.9])
        bax.patch.set_alpha(0); bax.axis("off")
        bax.set_xlim(0.5, nbars + 0.5); bax.set_ylim(0, 105)
        bax.axhline(50, color="0.6", lw=0.5, ls=":")
        w = 0.4
        bax.bar(y.bar - w / 2, y.values[0, k], width=w, color="#4c78a8")
        bax.bar(y.bar + w / 2, y.values[1, k], width=w, color="#f58518")
fig.legend(handles=[Patch(fc="#4c78a8", label="set 1 (NCL: filled)"), Patch(fc="#f58518", label="set 2 (NCL: outline)")], loc="lower center", ncol=2, frameon=False)
fig.suptitle("Maps with two bar charts each (synthetic, 0-100; dotted line = 50)", fontweight="bold")
fig.savefig(FIG / "panel_30_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(map, xy)` with `tfDoNDCOverlay = True` → a transparent inset axes the size of the map axes, with its own data limits.
# - `gsnXYBarChart` with `gsnYRefLine = min(y)` → `ax.bar(x, y - ref, bottom=ref)`; the `gsnAboveYRefLineBarColors = "transparent"` chart → `facecolor="none"` with an edge colour.
# - `gsn_csm_map_ce` with `mpMin/MaxLatF/LonF` → `ax.set_extent`. (The NCL script swaps `lat_spacing` and `lon_spacing` in the max-limit lines; they are both 45, so it makes no difference.)
# - `gsnPanelXWhiteSpacePercent = 0` → `GridSpec(wspace=0, hspace=0)`. `random_uniform` → seeded numpy; the numbers are not NCL's.
