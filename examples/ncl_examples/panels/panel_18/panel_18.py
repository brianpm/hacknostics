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
# # panel_18: two sets of maps, each set with its own colour table and labelbar
#
# Python version of NCL's [`panel_18.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_18.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Combining two sets of paneled plots on one page (NCL's `panel_two_sets`)
# - Using a colour table with white in the middle for the difference map
# - Labelbar labels formatted with `sprintf("%4.1f", ...)`
#
# CAM3 surface temperature `TS` for January of two years from `TS.cam3.toga_ENS.1950-2000.nc` (a file that is on D. Shea's disk and not on the NCL website),
# and their difference. **Dating:** the file starts in January 1950 and has 612 monthly values, so index 12 is January 1951 and index 600 is
# January **2000**. The NCL script labels the second one "Jan. 1999"; that looks like an off-by-one-year slip, and the titles here say 2000.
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
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("TS.cam3.toga_ENS.1950-2000.nc", decode_times=False)
yr0 = ds["TS"].isel(time=12) - 273.15
yr1 = ds["TS"].isel(time=600) - 273.15
diff = yr1 - yr0
print("time values (days since 1950-01-01):", float(yr0.time), float(yr1.time), "->", 1950 + float(yr0.time) / 365, 1950 + float(yr1.time) / 365)
print(f"diff min {float(diff.min()):.2f}  max {float(diff.max()):.2f}")

# %% [markdown]
# ## Tiers
# The global area-weighted mean of each field, and of the difference. The grid is a Gaussian grid, so UXarray's true cell areas and cos(lat) weights differ a little.
# The mean of the difference equals the difference of the means (a quick consistency check on the weights).

# %%
res = {n: area_mean_tiers(a.astype("float64")) for n, a in (("Jan 1951", yr0), ("Jan 2000", yr1), ("difference", diff))}
for n, (m_ux, m_xr, m_np) in res.items():
    np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
    assert abs(m_ux - m_xr) < 0.05
    print(f"{n}: UXarray {m_ux:.3f}  xarray {m_xr:.3f}  numpy {m_np:.3f}  C")
np.testing.assert_allclose(res["difference"][1], res["Jan 2000"][1] - res["Jan 1951"][1], atol=1e-9)

# %% [markdown]
# ## Plot 1: NCL look
# The first set has two maps (levels -3 to 27 by 1.5, `BlAqGrYeOrRe`), the second has one (levels -4 to 4 by 1, `BlueWhiteOrangeRed`); each set has a vertical labelbar.

# %%
def tmap(ax, a, lev, cols):
    cf = ax.contourf(*cyclic(a), levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ncl_map_ticks(ax)
    return cf


lev1, lev2 = np.arange(-3, 27.1, 1.5), np.arange(-4, 4.1, 1.0)
with ncl_style():
    fig = plt.figure(figsize=(7.5, 10.5))
    top, bot = fig.subfigures(2, 1, height_ratios=[2, 1], hspace=0.02)
    axs = top.subplots(2, 1, subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.1, right=0.82, hspace=0.35, top=0.93, bottom=0.07))
    cols = ncl_palette(np.asarray(cmaps.BlAqGrYeOrRe.colors), len(lev1) + 1)
    for ax, a, d in zip(axs, (yr1, yr0), ("Jan. 2000", "Jan. 1951")):
        cf = tmap(ax, a, lev1, cols)
        ncl_titles(ax, left="TS", center=d, right="°C")
    top.colorbar(cf, ax=axs, orientation="vertical", shrink=0.8, pad=0.03, ticks=lev1[::2], format="%4.1f", drawedges=True)
    ax = bot.subplots(1, 1, subplot_kw=dict(projection=PC), gridspec_kw=dict(left=0.1, right=0.82, top=0.85, bottom=0.12))
    cf = tmap(ax, diff, lev2, ncl_palette(np.asarray(cmaps.BlueWhiteOrangeRed.colors), len(lev2) + 1))
    ncl_titles(ax, left="TS", center="Difference: Jan 2000 - Jan 1951", right="°C")
    bot.colorbar(cf, ax=ax, orientation="vertical", shrink=0.9, pad=0.03, ticks=lev2, format="%4.1f", drawedges=True)
    fig.savefig(FIG / "panel_18_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The two temperature maps share one scale and one colour bar**; the difference map has its own because it is a different quantity.
# - **A diverging scale centred on 0 °C** for temperature, so freezing is visible, and a symmetric diverging scale for the difference, with a note that it compares two single months
#   (weather noise included) rather than a trend.

# %%
fig = plt.figure(figsize=(8, 10.5), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[2, 1])
axs = top.subplots(2, 1, subplot_kw=dict(projection=ccrs.Robinson()))
norm = mcolors.TwoSlopeNorm(0, -30, 30)
for ax, a, d in zip(axs, (yr0, yr1), ("January 1951", "January 2000")):
    pm = ax.pcolormesh(*cyclic(a), cmap="RdBu_r", norm=norm, transform=PC)
    ax.set_title(f"Surface temperature, {d}", loc="left", fontsize=10)
top.colorbar(pm, ax=axs, shrink=0.7, label="°C", extend="both")
ax = bot.subplots(1, 1, subplot_kw=dict(projection=ccrs.Robinson()))
pm2 = ax.pcolormesh(*cyclic(diff), cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -8, 8), transform=PC)
ax.set_title("January 2000 minus January 1951 (two single months)", loc="left", fontsize=10)
bot.colorbar(pm2, ax=ax, shrink=0.7, label="°C", extend="both")
for ax in list(axs) + [ax]:
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
fig.savefig(FIG / "panel_18_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `panel_two_sets` → `fig.subfigures(2, 1, height_ratios=[2, 1])` (2 rows + 1 row), one colour bar per subfigure.
# - `lbLabelStrings = sprintf("%4.1f", ...)` → `format="%4.1f"` on the colour bar.
# - The date labels in NCL say 1999; the data are for January 2000 (see the top of the notebook).
