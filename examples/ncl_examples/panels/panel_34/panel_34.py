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
# # panel_34: two sets of dummy panels in two layouts
#
# Python version of NCL's [`panel_34.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_34.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling two sets of plots of different shapes on one page, each with a labelbar (`panel_two_sets`), in two orientations: (1 x 3) over (2 x 3), then (3 x 1) beside (3 x 2)
# - Zooming in on a map region (`mpLimitMode = "LatLon"`); two palettes from the NCL colour-table collection, one of them cut to its first 41 colours
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Three fields between 1 and 12 and six between -6 and 6, on a 32 x 64 grid over 20S to 15N, 20W to 30E. Tiers: UXarray → xarray → numpy.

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

minlat, maxlat, minlon, maxlon, nlat, nlon = -20, 15, -20, 30, 32, 64
lat, lon = np.linspace(minlat, maxlat, nlat), np.linspace(minlon, maxlon, nlon)
rng = np.random.default_rng(34)


def dummy_data(lo, hi, n):
    """`n` smooth random fields scaled to [lo, hi]; the number of highs and lows varies from field to field, as in NCL's `dummy_data`."""
    out = [generate_2d_array(rng.integers(3, 11), rng.integers(7, 11), lo, hi, int(rng.integers(0, 100)), (nlat, nlon)) for _ in range(n)]
    return xr.DataArray(np.array(out), dims=("dummy", "lat", "lon"), coords={"dummy": np.arange(1, n + 1), "lat": lat, "lon": lon})


data1, data2 = dummy_data(1.0, 12.0, 3), dummy_data(-6.0, 6.0, 6)

# %% [markdown]
# ## Tiers
# Every field is built to span exactly its range, so those are the first checks. The area-weighted mean of each field is then computed three ways.

# %%
for d, lo, hi in [(data1, 1, 12), (data2, -6, 6)]:
    for k in range(d.sizes["dummy"]):
        f = d.isel(dummy=k)
        assert np.isclose(float(f.min()), lo) and np.isclose(float(f.max()), hi)
        m = area_mean_tiers(f)
        np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
        assert abs(m[0] - m[1]) < 0.15 * (hi - lo)
print("9 fields: ranges exact; area means agree between xarray and numpy; UXarray within sampling of the cell-area weights")

# %% [markdown]
# ## Plot 1: NCL look
# The first palette is `precip3_16lev` with levels 1.5 to 11.7 by 0.9. The second is the first 41 colours of `GMT_drywet` with levels -12 to 11.4 by 1.8:
# NCL's levels run to twice the data range (-6 to 6), so the second set only uses the middle of its palette, which is what the figure below shows too.
# `panel_two_sets` is a subfigure pair here (two rows of ratio 1 : 2 for the (1 x 3) over (2 x 3) layout, two columns for the (3 x 1) beside (3 x 2) one).

# %%
lev1 = np.arange(15, 118, 9) / 10
lev2 = np.arange(-60, 61, 9) / 5
cols1 = ncl_palette(np.asarray(cmaps.precip3_16lev.colors), len(lev1) + 1)
cols2 = ncl_palette(np.asarray(cmaps.GMT_drywet.colors)[:41], len(lev2) + 1)


def small_map(sf, spec, f, lev, cols):
    ax = sf.add_subplot(spec, projection=PC)
    cf = ax.contourf(lon, lat, f.values, levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_extent([minlon, maxlon, minlat, maxlat], PC)
    ax.coastlines(lw=0.5)
    ax.set_xticks([-20, 0, 20], crs=PC)
    ax.set_yticks([-20, -10, 0, 10], crs=PC)
    ax.xaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("W" if v < 0 else "E" if v > 0 else ""))
    ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
    ax.tick_params(labelsize=6)
    return cf


def two_sets(fig, shape1, shape2, title, horizontal_stack):
    """(shape1) set of data1 plots and (shape2) set of data2 plots; stacked vertically, or side by side when `horizontal_stack` is False."""
    fig.suptitle(title, fontsize=12, fontweight="bold")
    if horizontal_stack:
        a, b = fig.subfigures(2, 1, height_ratios=[shape1[0], shape2[0]], hspace=0.02, wspace=0)
    else:
        a, b = fig.subfigures(1, 2, width_ratios=[shape1[1], shape2[1]], wspace=0.02)
    for sf, shape, d, lev, cols in [(a, shape1, data1, lev1, cols1), (b, shape2, data2, lev2, cols2)]:
        gs = sf.add_gridspec(*shape, left=0.12, right=0.95, top=0.9 if horizontal_stack and shape[0] == 1 else (0.95 if horizontal_stack else 0.86), bottom=0.2 if shape[0] == 1 or not horizontal_stack else 0.14, hspace=0.3, wspace=0.35)
        for k in range(shape[0] * shape[1]):
            cf = small_map(sf, gs[divmod(k, shape[1])], d.isel(dummy=k), lev, cols)
        cax = sf.add_axes([0.2, 0.03, 0.6, 0.05 if horizontal_stack and shape[0] == 2 else 0.07])
        sf.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev[::2], format="%g").ax.tick_params(labelsize=6)


with ncl_style():
    fig = plt.figure(figsize=(8, 9))
    two_sets(fig, (1, 3), (2, 3), "Set of (1 x 3)  and (2 x 3) plots", True)
    fig.savefig(FIG / "panel_34_ncl.png")
    fig = plt.figure(figsize=(7.5, 5.5))
    two_sets(fig, (3, 1), (3, 2), "Set of (3 x 1)  and (3 x 2) plots", False)
    fig.savefig(FIG / "panel_34_ncl_2.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Levels matched to the data.** The second set spans -6 to 6, so its levels do too (symmetric, -6 to 6 by 1) with a diverging map (`BrBG`, because "dry-wet" is the intent); the first set (1 to 12) uses a sequential one.
# - **Shared axes and one colorbar per set,** with tick labels only on the outer panels, so the axes do not repeat.

# %%
fig = plt.figure(figsize=(8, 8.5), layout="constrained")
a, b = fig.subfigures(2, 1, height_ratios=[1, 2])
axa = a.subplots(1, 3, sharex=True, sharey=True, subplot_kw=dict(projection=PC))
for k, ax in enumerate(axa):
    im = ax.contourf(lon, lat, data1.isel(dummy=k).values, levels=np.arange(1, 12.1, 1), cmap="YlGnBu", transform=PC)
    ax.coastlines(lw=0.5)
a.colorbar(im, ax=axa, orientation="horizontal", shrink=0.5, label="set 1 (synthetic)")
axb = b.subplots(2, 3, sharex=True, sharey=True, subplot_kw=dict(projection=PC))
for k, ax in enumerate(axb.ravel()):
    im = ax.contourf(lon, lat, data2.isel(dummy=k).values, levels=np.arange(-6, 6.1, 1), cmap="BrBG", transform=PC, extend="both")
    ax.coastlines(lw=0.5)
b.colorbar(im, ax=axb, orientation="horizontal", shrink=0.5, label="set 2 (synthetic)")
fig.suptitle("Two sets of maps, each on one scale", fontweight="bold")
fig.savefig(FIG / "panel_34_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL draws two frames (`panel_two_sets` is called twice); the second frame is saved as `figures/panel_34_ncl_2.png`.
# - `mpLimitMode = "LatLon"` + `mpMin/MaxLat/LonF` → `ax.set_extent`.
# - `cmap(0:40,:)` → `[:41]` on the palette array. `random_uniform` and `generate_2d_array` → seeded numpy; the numbers are not NCL's.
