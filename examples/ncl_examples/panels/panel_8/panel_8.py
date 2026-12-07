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
# # panel_8: four shaded-contour maps in a 2 x 2 panel with inner tick labels removed
#
# Python version of NCL's [`panel_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_8.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling four plots on a page
# - Removing tickmarks and labels from paneled plots so they can be drawn closer together
#
# July 300 hPa zonal wind from `uv300.nc`. Tiers: UXarray → xarray → numpy.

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

from hackn.data import open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("uv300.nc", decode_times=False)
u = ds["U"].isel(time=1)

LEVELS = np.arange(-10, 36, 5)
HATCH_LOW, HATCH_HIGH = "////", "...."     # NCL fill patterns 3 and 17, approximated


def shaded_map(ax, a, low=None, high=None, ticks="all"):
    """Line contours of `a` (every 5 from -10 to 35) and hatching where a < low and/or a > high (gsn_contour_shade)."""
    geo(ax)
    cs = ax.contour(*cyclic(a), levels=LEVELS, colors="black", linewidths=0.6, negative_linestyles="dashed", transform=PC)
    ax.clabel(cs, fmt="%g", fontsize=6)
    lon, lat, v = cyclic(a)
    if low is not None:
        ax.contourf(lon, lat, v, levels=[-1e9, low], colors="none", hatches=[HATCH_LOW], transform=PC)
    if high is not None:
        ax.contourf(lon, lat, v, levels=[high, 1e9], colors="none", hatches=[HATCH_HIGH], transform=PC)
    ncl_titles(ax, left=a.attrs["long_name"], right=a.attrs["units"])

# %% [markdown]
# ## Tiers
# `gsn_contour_shade` marks regions by threshold, so the data question is how much of the globe each region covers: the area-weighted
# fraction of cells with U < 0 and with U > 30 m/s. UXarray uses true face areas; xarray and numpy use cos(latitude) weights.

# %%
uu = to_ux(u)
f_ux = [float((uu < t).astype("float64").weighted_mean()) if s < 0 else float((uu > t).astype("float64").weighted_mean()) for s, t in ((-1, 0.0), (1, 30.0))]
w = np.cos(np.deg2rad(u.lat.astype("float64")))
f_xr = [float((u < 0).weighted(w).mean()), float((u > 30).weighted(w).mean())]
wn = np.cos(np.deg2rad(u.lat.values.astype("float64")))
f_np = [float(((u.values < 0).mean(axis=1) * wn).sum() / wn.sum()), float(((u.values > 30).mean(axis=1) * wn).sum() / wn.sum())]
np.testing.assert_allclose(f_xr, f_np, rtol=1e-6)
np.testing.assert_allclose(f_ux, f_xr, atol=2e-3)       # cos(lat) weights vs true spherical-cell areas
print(f"fraction U<0: {f_xr[0]:.3f}   fraction U>30: {f_xr[1]:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# Top row: no bottom labels; right column: no left labels; no right labels anywhere. Shading: top-left U < -5 and U > 30; top-right U < 0;
# bottom-left U > 30; bottom-right U < 0 and U > 30.

# %%
specs = [(-5.0, 30.0), (0.0, None), (None, 30.0), (0.0, 30.0)]
with ncl_style():
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), subplot_kw=dict(projection=PC), gridspec_kw=dict(hspace=0.06, wspace=0.12))
    for k, (ax, (lo, hi)) in enumerate(zip(axs.ravel(), specs)):
        shaded_map(ax, u, lo, hi)
        ax.tick_params(right=False, labelright=False)
        if k < 2:
            ax.tick_params(bottom=False, labelbottom=False)
        if k % 2 == 1:
            ax.tick_params(left=False, labelleft=False)
    fig.savefig(FIG / "panel_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shared axes.** `sharex`/`sharey` style trimming is done once, so every outer edge keeps its labels and no map carries redundant ones.
# - **One scale, one fill.** The four panels differ only in which thresholds are marked, so they use the same light fill and a title that states the rule, rather than four hatch combinations the reader has to decode.

# %%
titles = ["U < -5 or U > 30", "U < 0", "U > 30", "U < 0 or U > 30"]
fig, axs = plt.subplots(2, 2, figsize=(11, 6), subplot_kw=dict(projection=PC), layout="constrained")
lon, lat, v = cyclic(u)
for ax, (lo, hi), t in zip(axs.ravel(), specs, titles):
    geo(ax, land="white")
    if lo is not None:
        ax.contourf(lon, lat, v, levels=[-1e9, lo], colors=["#9ecae1"], transform=PC)
    if hi is not None:
        ax.contourf(lon, lat, v, levels=[hi, 1e9], colors=["#fdae6b"], transform=PC)
    ax.contour(lon, lat, v, levels=LEVELS, colors="0.2", linewidths=0.4, transform=PC)
    ax.set_title(t, loc="left", fontsize=10)
for ax in axs[0]:
    ax.tick_params(labelbottom=False)
for ax in axs[:, 1]:
    ax.tick_params(labelleft=False)
for ax in axs.ravel():
    ax.tick_params(labelright=False, labeltop=False)
fig.suptitle("Where the July 300 hPa zonal wind is shaded", fontweight="bold")
fig.savefig(FIG / "panel_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Per-plot `tmXBOn`, `tmYLOn`, ... resources → `ax.tick_params(bottom=..., labelbottom=...)` after creating the grid.
# - `gsn_panel(wks, plot, (/2,2/), False)` → `plt.subplots(2, 2)`.
# - Hatching approximates NCL's fill patterns 3 and 17.
