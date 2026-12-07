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
# # panel_26: nine Aitoff maps in three rows, each row with its own colour table
#
# Python version of NCL's [`panel_26.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_26.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Using three different colour maps on one page (`cnFillPalette`), one per row of plots
# - Drawing a common labelbar per row and panel figure strings "a)" to "i)"
# - Aitoff maps
#
# **The data are synthetic.** NCL's `generate_2d_array` (random smooth highs and lows) cannot be reproduced, so `hackn.ncl_funcs.generate_2d_array` makes a similar
# seeded field that spans the same minimum and maximum. The pictures look alike in kind, but the numbers are not NCL's.
# The random numbers that choose each field's number of highs and lows, and its minimum and maximum, are numpy's (seeded) rather than NCL's `random_uniform`.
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
import xarray as xr

from hackn.contour import nice_levels, nice_mnmxintvl
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

nlat, nlon = 64, 128
lat = np.linspace(-90, 90, nlat)
lon = np.linspace(-178.5, 178.5, nlon)
dmins, dmaxs, dspas = [-20.0, -10.0, -21.0], [16.0, 10.0, 17.0], [4.0, 1.0, 3.0]
rng = np.random.default_rng(26)
fields = []
for n in range(9):
    dmin, dmax = dmins[n // 3], dmaxs[n // 3]
    mstart, mend = int(rng.uniform(10, 25)), int(rng.uniform(10, 25))
    xstart, xend = rng.uniform(dmin, dmin + 2), rng.uniform(dmax - 2, dmax)
    fields.append(xr.DataArray(generate_2d_array(mstart, mend, xstart, xend, n, (nlat, nlon)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}))

# %% [markdown]
# ## Tiers
# The global area-weighted mean of each of the nine fields. The grid runs from pole to pole with a point on each pole, so UXarray's true cell areas and cos(lat) weights differ a little.

# %%
rows = []
for n, f in enumerate(fields):
    m_ux, m_xr, m_np = area_mean_tiers(f)
    np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
    assert abs(m_ux - m_xr) < 0.05 * float(f.max() - f.min())
    rows.append((m_ux, m_xr))
print(np.round(rows, 3).T)

# %% [markdown]
# ## Plot 1: NCL look
# Three subfigures, each a 1 x 3 set with one horizontal labelbar: `wgne15` for levels -20 to 16 by 4, `StepSeq25` for -10 to 10 by 1 and `BlueDarkRed18` for -21 to 17 by 3.
# cartopy has an `Aitoff` projection, so NCL's `mpProjection = "Aitoff"` carries over.

# %%
names = ["wgne15", "StepSeq25", "BlueDarkRed18"]
with ncl_style():
    fig = plt.figure(figsize=(11, 8.5), layout="constrained")
    fig.suptitle("Multiple panels on one page, dummy data, 3 different colormaps", fontsize=13)
    for r, sf in enumerate(fig.subfigures(3, 1)):
        lev = np.arange(dmins[r], dmaxs[r] + 0.01, dspas[r])
        cols = ncl_palette(np.asarray(getattr(cmaps, names[r]).colors), len(lev) + 1)
        axs = sf.subplots(1, 3, subplot_kw=dict(projection=ccrs.Aitoff()))
        for c, ax in enumerate(axs):
            f = fields[3 * r + c]
            cf = ax.contourf(f.lon, f.lat, f.values, levels=lev, colors=cols, extend="both", transform=PC)
            ax.add_feature(cfeature.COASTLINE, lw=0.4)
            ax.text(0.02, 0.97, f"{'abcdefghi'[3 * r + c]})", transform=ax.transAxes, va="top", fontsize=9)
        sf.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.7, pad=0.04, ticks=lev, format="%g", drawedges=True)
    fig.savefig(FIG / "panel_26_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour scale for all nine** (diverging, centred on 0). Three different palettes make the rows impossible to compare, and rainbow-like tables such as `wgne15` have no ordering.
#   The rows have different ranges, so a symmetric limit covers all of them.
# - **Robinson instead of Aitoff**, which is used far more in climate figures and has straight parallels.

# %%
vmax = max(float(abs(f).max()) for f in fields)
fig, axs = plt.subplots(3, 3, figsize=(11, 7.5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
for k, (ax, f) in enumerate(zip(axs.ravel(), fields)):
    pm = ax.pcolormesh(f.lon, f.lat, f.values, cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -vmax, vmax), transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.3, color="0.3")
    ax.spines["geo"].set_visible(False)
    ax.text(0.02, 0.97, f"({'abcdefghi'[k]})", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
fig.colorbar(pm, ax=axs, orientation="horizontal", shrink=0.5, pad=0.03, label="synthetic value", extend="both")
fig.suptitle("Nine synthetic fields on one diverging scale", fontweight="bold")
fig.savefig(FIG / "panel_26_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_panel_return`, `NhlGetBB` and the loop that sets `gsnPanelTop/Bottom` per row just arrange three rows; `fig.subfigures(3, 1)` replaces all of it.
# - `gsnPanelFigureStrings` ("a)", ...) → `ax.set_title(..., loc="left")`.
# - `random_uniform` and `generate_2d_array` are replaced by seeded numpy; see the notes at the top.
