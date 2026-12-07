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
# # panel_5x2_33: January temperatures in six years (3 x 2) and their two differences (2 x 2)
#
# Python version of NCL's [`panel_5x2_33.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_5x2_33.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling two sets of plots of different shapes with `panel_two_sets`: three rows of fields (start, middle and end years) and two rows of differences (middle minus start, end minus middle)
# - Triangle-ended labelbar for the differences
#
# As `panel_33`, with a middle year added: January 1951, 1971, 1991 (left column) and 1961, 1981, 2001 (right column) from `TS.cam3.toga_ENS.1950-2000.nc`, in degC. Tiers: UXarray → xarray → numpy.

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
year, month = ds.time.dt.year, ds.time.dt.month
start_years, mid_years, end_years = [1951, 1961], [1971, 1981], [1991, 2001]


def jan(y):
    """The January field of year `y` (index picked from the calendar, as NCL does with `cd_calendar`)."""
    return t.isel(time=int(np.flatnonzero(((year == y) & (month == 1)).values)[0]))


fields = [[jan(y) for y in ys] for ys in (start_years, mid_years, end_years)]          # [row][col]
d_mid = [fields[1][c] - fields[0][c] for c in range(2)]
d_end = [fields[2][c] - fields[1][c] for c in range(2)]
for c in range(2):
    print(f"col {c}: mid-start {float(d_mid[c].min()):.2f}..{float(d_mid[c].max()):.2f}, end-mid {float(d_end[c].min()):.2f}..{float(d_end[c].max()):.2f}")

# %% [markdown]
# ## Tiers
# Global area-weighted means of the nine fields, three ways. The two differences in a column must add up to the end-minus-start difference of means.

# %%
mf = [[area_mean_tiers(f) for f in row] for row in fields]
md = [[area_mean_tiers(d) for d in ds_] for ds_ in (d_mid, d_end)]
for m in sum(mf, []) + sum(md, []):
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 0.3
for c in range(2):
    np.testing.assert_allclose(md[0][c][1] + md[1][c][1], mf[2][c][1] - mf[0][c][1], atol=1e-9)
print("global means (xarray):", [[round(m[1], 2) for m in row] for row in mf])

# %% [markdown]
# ## Plot 1: NCL look
# Top set 3 x 2, bottom set 2 x 2, height ratio 3 : 2; levels -3 to 27 by 1.5 (`BlAqGrYeOrRe`) and -4 to 4 (`temp_diff_18lev`, triangle ends), one labelbar per set.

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
c2 = ncl_palette(np.asarray(cmaps.temp_diff_18lev.colors), len(lev2) + 1)
labs = [start_years, mid_years, end_years]
with ncl_style():
    fig = plt.figure(figsize=(9, 14))
    top, bot = fig.subfigures(2, 1, height_ratios=[3, 2], hspace=0.02)
    top.suptitle("TS.cam3.toga_ENS.1950-2000.nc", fontsize=11, fontweight="bold")
    gs = top.add_gridspec(3, 2, left=0.08, right=0.95, top=0.93, bottom=0.08, hspace=0.35, wspace=0.2)
    for r in range(3):
        for c in range(2):
            cf = mapax(top, gs[r, c], fields[r][c], lev1, c1, center=f"Jan {labs[r][c]}")
    top.colorbar(cf, cax=top.add_axes([0.1, 0.02, 0.8, 0.015]), orientation="horizontal", ticks=lev1, format="%4.1f").ax.tick_params(labelsize=6)
    gs2 = bot.add_gridspec(2, 2, left=0.08, right=0.95, top=0.93, bottom=0.12, hspace=0.35, wspace=0.2)
    for r, (dd, a, b) in enumerate([(d_mid, start_years, mid_years), (d_end, mid_years, end_years)]):
        for c in range(2):
            cf = mapax(bot, gs2[r, c], dd[c], lev2, c2, center=f"Difference: Jan {b[c]}-{a[c]}")
    bot.colorbar(cf, cax=bot.add_axes([0.1, 0.03, 0.8, 0.02]), orientation="horizontal", ticks=lev2, format="%4i").ax.tick_params(labelsize=6)
    fig.savefig(FIG / "panel_5x2_33_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A difference palette centred on zero** (`RdBu_r`), so that warming and cooling are told apart at a glance; the global mean change is in each title (from the tiers).
# - **Columns and rows labelled once** (years across, "difference" rows below) rather than a title on every map.

# %%
fig = plt.figure(figsize=(8, 12.5), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[3, 2])
axs = top.subplots(3, 2, subplot_kw=dict(projection=ccrs.Robinson()))
for r in range(3):
    for c in range(2):
        lon, lat, z = cyclic(fields[r][c])
        cf = axs[r, c].contourf(lon, lat, z, levels=np.arange(-4, 29, 2), cmap="viridis", extend="both", transform=PC)
        axs[r, c].coastlines(lw=0.4); axs[r, c].set_title(f"Jan {labs[r][c]}", fontsize=9)
top.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.6, label="TS (degC)")
axs2 = bot.subplots(2, 2, subplot_kw=dict(projection=ccrs.Robinson()))
for r, (dd, a, b) in enumerate([(d_mid, start_years, mid_years), (d_end, mid_years, end_years)]):
    for c in range(2):
        lon, lat, z = cyclic(dd[c])
        cf2 = axs2[r, c].contourf(lon, lat, z, levels=np.arange(-4, 4.1, 1), cmap="RdBu_r", extend="both", transform=PC)
        axs2[r, c].coastlines(lw=0.4); axs2[r, c].set_title(f"Jan {b[c]} - Jan {a[c]} ({md[r][c][1]:+.2f})", fontsize=9)
bot.colorbar(cf2, ax=axs2, orientation="horizontal", shrink=0.6, label="difference (degC)")
fig.savefig(FIG / "panel_5x2_33_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `panel_two_sets(wks, plots, diff_plots, dims1, dims2, pres1, pres2, pres)` with `dims1 = (/3,2/)`, `dims2 = (/2,2/)` → `fig.subfigures(2, 1, height_ratios=[3, 2])`, one gridspec each.
# - `ind(years.eq.y .and. months.eq.m)` → a boolean mask on `ds.time.dt.year` / `.dt.month`. See `panel_33` for the single-difference version.
