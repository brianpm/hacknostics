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
# # panel_trilbar_17: four maps in two rows, with triangle-ended labelbars
#
# Python version of NCL's [`panel_trilbar_17.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_trilbar_17.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling two sets of plots on a Lambert conformal map zoomed to the north-eastern United States; the second set with its own palette and levels
# - Labelbar end caps: `TriangleBothEnds` for the top row, `TriangleHighEnd` for the bottom (the low end stays rectangular)
# - Placing the data on the map by its native projection (`tfDoNDCOverlay = "NDCViewport"`), since the arrays carry no latitudes and longitudes
# - Adding a text title with `gsn_text_ndc`
#
# # **The data are synthetic.** NCL's `random_uniform` and `generate_2d_array` cannot be reproduced, so seeded numpy generators stand in
# (`hackn.ncl_funcs.generate_2d_array` for the smooth fields). The figures look alike in kind, but the numbers are not NCL's.
# Four 129 x 129 smooth fields, with ranges (-19.69, 21.82), (-27.95, 19.05), (1.00, 8.17) and (0.00, 6.89). These arrays have no coordinates, so the tiers are xarray → numpy only.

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

specs = [(-19.69, 21.82, 0), (-27.95, 19.05, 1), (1.00, 8.17, 2), (0.00, 6.89, 3)]
fields = xr.DataArray(np.array([generate_2d_array(10, 10, lo, hi, s, (129, 129)) for lo, hi, s in specs]),
                      dims=("plot", "y", "x"), coords={"plot": [1, 2, 3, 4]})
lev_u, lev_l = np.arange(-20, 20.1, 2.5), np.arange(1, 8.1, 1)

# %% [markdown]
# ## Tiers
# Question: what share of each map falls in the colour band at each end of the labelbar (below the lowest level, above the highest)? These are the cells the two triangle ends represent. xarray vs numpy; the two must agree exactly.

# %%
for i, lev in enumerate([lev_u, lev_u, lev_l, lev_l]):
    a = fields[i]
    lo_xr, hi_xr = float((a < lev[0]).mean()), float((a > lev[-1]).mean())
    lo_np, hi_np = np.count_nonzero(a.values < lev[0]) / a.size, np.count_nonzero(a.values > lev[-1]) / a.size
    assert (lo_xr, hi_xr) == (lo_np, hi_np)
    assert np.isclose(float(a.min()), specs[i][0]) and np.isclose(float(a.max()), specs[i][1])
    print(f"plot {i + 1}: {100 * lo_xr:.1f}% below {lev[0]:g}, {100 * hi_xr:.1f}% above {lev[-1]:g}")

# %% [markdown]
# ## Plot 1: NCL look
# A Lambert conformal map (standard parallel 38.5N, central meridian 77W) zoomed to corners (29.4N, 86.8W) to (46.5N, 64.5W), with the data drawn across the whole map frame: that is what `tfDoNDCOverlay` does (the array is stretched over the plot's viewport, not
# placed by latitude and longitude). The `testcmap` and `precip_11lev` tables; labelbars 0.6 of the page width.

# %%
proj = ccrs.LambertConformal(central_longitude=-76.99792, central_latitude=38.50165, standard_parallels=(38.5, 38.5))
corners = [-86.81332, -64.54309, 29.44295, 46.52098]
STATES = cfeature.NaturalEarthFeature("cultural", "admin_1_states_provinces_lines", "50m", facecolor="none", edgecolor="0.4", lw=0.3)


def lam_map(sf, spec, f, lev, cols, right):
    ax = sf.add_subplot(spec, projection=proj)
    ax.set_extent(corners, PC)
    x = np.linspace(0, 1, f.shape[1]); y = np.linspace(0, 1, f.shape[0])
    cf = ax.contourf(x, y, f, levels=lev, colors=cols, extend="both", transform=ax.transAxes)   # NCL paints below-minimum cells with the first colour
    ax.coastlines(lw=0.6)
    ax.add_feature(STATES)
    ncl_titles(ax, left="DUMMY DATA", right=right)
    return cf


def capped_bar(sf, cax, lev, cols, caps):
    """Labelbar with the end caps of `lbBoxEndCapStyle`: caps = "both" (TriangleBothEnds) or "max" (TriangleHighEnd: the low end stays rectangular)."""
    cmap = mcolors.ListedColormap(cols[1:-1])
    cmap.set_under(cols[0]); cmap.set_over(cols[-1])
    sm = plt.cm.ScalarMappable(norm=mcolors.BoundaryNorm(lev, cmap.N), cmap=cmap)
    return sf.colorbar(sm, cax=cax, orientation="horizontal", ticks=lev, extend=caps)


cu = ncl_palette(np.asarray(cmaps.testcmap.colors), len(lev_u) + 1)
cl = ncl_palette(np.asarray(cmaps.precip_11lev.colors), len(lev_l) + 1)
with ncl_style():
    fig = plt.figure(figsize=(10, 9))
    fig.text(0.5, 0.96, "lbBoxEndCapStyle: triangle-end labelbars", ha="center", fontsize=14)
    sf_u, sf_l = fig.subfigures(2, 1, height_ratios=[1, 1], hspace=0.0)
    for sf, fl, lev, cols, rights, caps in [(sf_u, fields[:2], lev_u, cu, ("PLOT 1", "PLOT 2"), "both"), (sf_l, fields[2:], lev_l, cl, ("PLOT 3", "PLOT 4"), "max")]:
        gs = sf.add_gridspec(1, 2, left=0.06, right=0.96, top=0.82 if sf is sf_u else 0.9, bottom=0.25, wspace=0.15)
        for i in range(2):
            lam_map(sf, gs[i], fl[i].values, lev, cols, rights[i])
        capped_bar(sf, sf.add_axes([0.2, 0.08, 0.6, 0.05]), lev, cols, caps).ax.tick_params(labelsize=7)
    fig.savefig(FIG / "panel_trilbar_17_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The end caps say what they mean.** NCL's bottom-row bar is `TriangleHighEnd`, but the tiers above show 7.9% of plot 4 lies *below* the lowest level (the data minimum is 0, the lowest level 1): those cells are painted in the first colour with no cap on the bar to say so.
#   Here every bar that has data beyond an end gets a triangle at that end, so the bottom row has both.
# - **Shared bar per row, perceptual and diverging palettes** (`RdBu_r` centred on zero; `YlGnBu` for the positive fields), and panels labelled a to d.

# %%
from matplotlib.colors import TwoSlopeNorm
fig = plt.figure(figsize=(9, 8.5), layout="constrained")
sf_u, sf_l = fig.subfigures(2, 1)
for sf, fl, lev, kw, ext, labs in [(sf_u, fields[:2], lev_u, dict(cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20)), "both", "ab"),
                                   (sf_l, fields[2:], lev_l, dict(cmap="YlGnBu"), "both", "cd")]:
    axs = sf.subplots(1, 2, subplot_kw=dict(projection=proj))
    for ax, f, lab in zip(axs, fl, labs):
        ax.set_extent(corners, PC)
        x = np.linspace(0, 1, 129)
        im = ax.contourf(x, x, f.values, levels=lev, extend=ext, transform=ax.transAxes, **kw)
        ax.coastlines(lw=0.5); ax.add_feature(STATES)
        ax.set_title(lab + ")", loc="left", fontweight="bold")
    sf.colorbar(im, ax=axs, orientation="horizontal", shrink=0.6)
fig.suptitle("Triangle-end labelbars (synthetic data)", fontweight="bold")
fig.savefig(FIG / "panel_trilbar_17_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `lbBoxEndCapStyle = "TriangleBothEnds"` / `"TriangleHighEnd"` / default `"RectangleEnds"` → `extend="both"` / `"max"` / `"neither"` on the colorbar. NCL always paints cells beyond the levels with the first and last colours; the `contourf` therefore uses `extend="both"` and the bar is built from a `ScalarMappable` so that its caps can differ from the plot's.
# - `tfDoNDCOverlay = "NDCViewport"` → `transform=ax.transAxes` with the array's index space mapped to 0..1; `mpLimitMode = "Corners"` plus the Lambert resources → `LambertConformal(...)` and `set_extent` with corner longitudes and latitudes.
# - `gsn_text_ndc(wks, text, 0.5, 0.95, txres)` → `fig.text(0.5, 0.95, ...)`. `generate_2d_array` → seeded stand-in; the values are not NCL's.
