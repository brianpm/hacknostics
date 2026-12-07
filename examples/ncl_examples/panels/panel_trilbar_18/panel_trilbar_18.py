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
# # panel_trilbar_18: two TS maps and their difference, the difference with a triangle-ended labelbar
#
# Python version of NCL's [`panel_trilbar_18.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_trilbar_18.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Two sets of paneled plots, (2 x 1) over (1 x 1), each set with its own labelbar (`panel_two_sets`)
# - `lbBoxEndCapStyle = "TriangleBothEnds"` on the labelbar of the difference, which uses a palette with white in the middle (`BlueWhiteOrangeRed`)
#
# Surface temperature `TS` (degC) from `TS.cam3.toga_ENS.1950-2000.nc`, time index 600 (labelled "Jan. 1999" in the script) and index 12 ("Jan. 1951"), and their difference.
# Index 600 is January 2000 in the file's time axis; the script's label is kept and flagged (as in `panel_18`). Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("TS.cam3.toga_ENS.1950-2000.nc")
t = ds["TS"] - 273.15
t.attrs["units"] = "C"
yr0, yr1 = t.isel(time=12), t.isel(time=600)
diff = yr1 - yr0
print(float(diff.min()), float(diff.max()))

# %% [markdown]
# ## Tiers
# Global area-weighted means of the three fields. Mean of the difference = difference of the means (a check on the weights).

# %%
m0, m1, md = (area_mean_tiers(f) for f in (yr0, yr1, diff))
for m in (m0, m1, md):
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 0.3
np.testing.assert_allclose(md[1], m1[1] - m0[1], atol=1e-9)
print(f"global means: yr0 {m0[1]:.3f}  yr1 {m1[1]:.3f}  diff {md[1]:.3f} degC (UXarray: {m0[0]:.3f} {m1[0]:.3f} {md[0]:.3f})")

# %% [markdown]
# ## Plot 1: NCL look
# Top set: the two fields (levels -3 to 27 by 1.5, `BlAqGrYeOrRe`) with one vertical labelbar; bottom set: the difference (levels -4 to 4, `BlueWhiteOrangeRed`) with a bar with triangle ends. Subfigures of height ratio 2 : 1.

# %%
def mapax(sf, spec, da, lev, cols, left="TS", right="degC", center=""):
    """One NCL-look global contour map on subfigure/figure `sf` at gridspec cell `spec`."""
    ax = sf.add_subplot(spec, projection=PC)
    lon, lat, z = cyclic(da)
    cf = ax.contourf(lon, lat, z, levels=lev, colors=cols, extend="both", transform=PC)
    ax.coastlines(lw=0.4)
    ax.set_global()
    ax.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=PC)
    ax.set_yticks([-60, -30, 0, 30, 60], crs=PC)
    ax.xaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("W" if v < 0 else "E" if v > 0 else ""))
    ax.yaxis.set_major_formatter(lambda v, p: f"{abs(v):g}" + ("S" if v < 0 else "N" if v > 0 else ""))
    ax.tick_params(labelsize=6)
    ncl_titles(ax, left=left, right=right, center=center)
    return cf

lev1, lev2 = np.arange(-30, 271, 15) * 0.1, np.arange(-4, 5, 1)
c1 = ncl_palette(np.asarray(cmaps.BlAqGrYeOrRe.colors), len(lev1) + 1)
c2 = ncl_palette(np.asarray(cmaps.BlueWhiteOrangeRed.colors), len(lev2) + 1)
with ncl_style():
    fig = plt.figure(figsize=(7, 10.5))
    top, bot = fig.subfigures(2, 1, height_ratios=[2, 1], hspace=0.02)
    gs = top.add_gridspec(2, 1, left=0.1, right=0.8, top=0.95, bottom=0.05, hspace=0.35)
    mapax(top, gs[0], yr1, lev1, c1, right="°C", center="Jan. 1999")
    cf = mapax(top, gs[1], yr0, lev1, c1, right="°C", center="Jan. 1951")
    top.colorbar(cf, ax=top.axes, orientation="vertical", shrink=0.8, pad=0.04, ticks=lev1, format="%5.1f").ax.tick_params(labelsize=6)
    gs2 = bot.add_gridspec(1, 1, left=0.1, right=0.8, top=0.85, bottom=0.12)
    cf = mapax(bot, gs2[0], diff, lev2, c2, right="°C", center="Difference: Jan 1999 - Jan 1951")
    bot.colorbar(cf, ax=bot.axes, orientation="vertical", shrink=0.9, pad=0.04, ticks=lev2, format="%5.1f").ax.tick_params(labelsize=6)
    fig.savefig(FIG / "panel_trilbar_18_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The difference is centred on zero with a symmetric diverging map** (`RdBu_r`, -4 to 4), and its title carries the global mean change from the tiers.
# - **The two time labels are right:** the maps are titled with the dates the data really have (January 1951 and January 2000, not "Jan. 1999").
# - Perceptual map for the fields; Robinson projection.

# %%
fig = plt.figure(figsize=(7, 9.5), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[2, 1])
axs = top.subplots(2, 1, subplot_kw=dict(projection=ccrs.Robinson()))
for ax, f, lab in zip(axs, (yr0, yr1), ("Jan 1951", "Jan 2000")):
    lon, lat, z = cyclic(f)
    cf = ax.contourf(lon, lat, z, levels=np.arange(-4, 29, 2), cmap="viridis", extend="both", transform=PC)
    ax.coastlines(lw=0.4); ax.set_title(f"TS, {lab}", loc="left", fontsize=9)
top.colorbar(cf, ax=axs, shrink=0.8, label="degC")
ax = bot.subplots(1, 1, subplot_kw=dict(projection=ccrs.Robinson()))
lon, lat, z = cyclic(diff)
cf = ax.contourf(lon, lat, z, levels=np.arange(-4, 4.1, 1), cmap="RdBu_r", extend="both", transform=PC)
ax.coastlines(lw=0.4); ax.set_title(f"Jan 2000 minus Jan 1951 (global mean {md[1]:+.2f} degC)", loc="left", fontsize=9)
bot.colorbar(cf, ax=ax, shrink=0.9, label="degC")
fig.savefig(FIG / "panel_trilbar_18_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `lbBoxEndCapStyle = "TriangleBothEnds"` → `extend="both"` (pointed ends); `panel_two_sets` → two subfigures; `~S~o~N~C` (superscript o) → a degree sign here.
# - `diff = yr1; diff = yr1 - yr0` (to copy the metadata) → one xarray subtraction, which keeps the coordinates.
