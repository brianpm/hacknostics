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
# # panel_33: two sets of panels: January temperatures in four years, and their differences
#
# Python version of NCL's [`panel_33.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_33.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Selecting January fields from a monthly time series by calendar year (`cd_calendar`)
# - Paneling two sets of plots on one page, each set with its own labelbar (NCL's `panel_two_sets` helper)
# - Different colour tables and levels for the fields and for their differences, with a triangle-ended labelbar
#
# Surface temperature `TS` from the CAM3 ensemble file `TS.cam3.toga_ENS.1950-2000.nc`, in degC. Top set: January 1951 and 1961 (row 1) against
# January 1991 and 2001 (row 2). Bottom set: the two differences (1991 - 1951, 2001 - 1961). Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("TS.cam3.toga_ENS.1950-2000.nc")
t = ds["TS"] - 273.15
t.attrs["units"] = "degC"
year, month = ds.time.dt.year, ds.time.dt.month
start_years, end_years = [1951, 1961], [1991, 2001]


def jan(y):
    """The January field of year `y` (the time index is picked from the calendar, as NCL does with `cd_calendar`)."""
    return t.isel(time=int(np.flatnonzero(((year == y) & (month == 1)).values)[0]))


first, last = [jan(y) for y in start_years], [jan(y) for y in end_years]
diffs = [b - a for a, b in zip(first, last)]
for d, a, b in zip(diffs, start_years, end_years):
    print(f"{b}-{a}: min {float(d.min()):.2f} max {float(d.max()):.2f}")

# %% [markdown]
# ## Tiers
# The question for each of the six fields is its global area-weighted mean, so that the January mean temperature rise from the 1950s/60s to the 1990s/2000s can be quoted.
# Differences of means equal means of differences, so this is also a check: mean(diff) = mean(end) - mean(start).

# %%
means = [area_mean_tiers(f) for f in first + last + diffs]
for m in means:
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 0.3
for i in range(2):
    np.testing.assert_allclose(means[4 + i][1], means[2 + i][1] - means[i][1], atol=1e-9)
print("global means (degC), UXarray / xarray / numpy:")
for lab, m in zip(["Jan 1951", "Jan 1961", "Jan 1991", "Jan 2001", "diff 91-51", "diff 01-61"], means):
    print(f"  {lab:11s} {m[0]:7.3f} {m[1]:7.3f} {m[2]:7.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# `panel_two_sets` is an NCL helper that stacks two panels with different shapes, each with a labelbar; here it is a figure with two subfigures of height ratio 2:1.
# Levels -3 to 27 by 1.5 (`BlAqGrYeOrRe`) for the fields; -4 to 4 by 1 (`temp_diff_18lev`) for the differences, with triangle end caps.

# %%
lev1 = np.arange(-30, 271, 15) * 0.1
lev2 = np.arange(-4, 5, 1)
c1 = ncl_palette(np.asarray(cmaps.BlAqGrYeOrRe.colors), len(lev1) + 1)
c2 = ncl_palette(np.asarray(cmaps.temp_diff_18lev.colors), len(lev2) + 1)


def mapax(sf, spec, da, lev, cols, center):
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
    ncl_titles(ax, left="TS", right="degC", center=center)
    return cf


with ncl_style():
    fig = plt.figure(figsize=(9, 10))
    top, bot = fig.subfigures(2, 1, height_ratios=[2, 1], hspace=0.02)
    top.suptitle("TS.cam3.toga_ENS.1950-2000.nc", fontsize=11, fontweight="bold")
    gs = top.add_gridspec(2, 2, left=0.08, right=0.95, top=0.9, bottom=0.12, hspace=0.35, wspace=0.2)
    for i in range(2):
        cf = mapax(top, gs[0, i], first[i], lev1, c1, f"Jan {start_years[i]}")
        cf = mapax(top, gs[1, i], last[i], lev1, c1, f"Jan {end_years[i]}")
    cax = top.add_axes([0.1, 0.03, 0.8, 0.02])
    top.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev1, format="%4.1f").ax.tick_params(labelsize=7)
    gs2 = bot.add_gridspec(1, 2, left=0.08, right=0.95, top=0.88, bottom=0.25, wspace=0.2)
    for i in range(2):
        cf = mapax(bot, gs2[0, i], diffs[i], lev2, c2, f"Difference: Jan {end_years[i]}-{start_years[i]}")
    cax = bot.add_axes([0.1, 0.07, 0.8, 0.04])
    bot.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev2, format="%4i").ax.tick_params(labelsize=7)
    fig.savefig(FIG / "panel_33_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One scale per kind of quantity, one labelbar each**, as in NCL, but the difference maps use a symmetric diverging palette (`RdBu_r`) centred on zero, so that warming and cooling are told apart at a glance.
# - **A common projection that does not stretch the poles** (Robinson), and the differences annotated with their global mean from the tiers above.
# - The January fields are shown as differences from their own global mean, so that the pattern is not dominated by the pole-to-equator gradient: not done here, because that would change what the figure says; the 21-level rainbow is replaced by a perceptual map (`viridis`) with 2 degC intervals.

# %%
rob = ccrs.Robinson()
fig = plt.figure(figsize=(9, 9.5), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[2, 1])
axs = top.subplots(2, 2, subplot_kw=dict(projection=rob))
lev_b = np.arange(-4, 29, 2)
for i in range(2):
    for r, (da, y) in enumerate([(first[i], start_years[i]), (last[i], end_years[i])]):
        lon, lat, z = cyclic(da)
        cf = axs[r, i].contourf(lon, lat, z, levels=lev_b, cmap="viridis", extend="both", transform=PC)
        axs[r, i].coastlines(lw=0.4)
        axs[r, i].set_title(f"Jan {y}", fontsize=9)
top.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.6, label="TS (degC)")
axs2 = bot.subplots(1, 2, subplot_kw=dict(projection=rob))
for i in range(2):
    lon, lat, z = cyclic(diffs[i])
    cf2 = axs2[i].contourf(lon, lat, z, levels=np.arange(-4, 4.1, 1), cmap="RdBu_r", extend="both", transform=PC)
    axs2[i].coastlines(lw=0.4)
    axs2[i].set_title(f"Jan {end_years[i]} minus Jan {start_years[i]}  (mean {means[4 + i][1]:+.2f} degC)", fontsize=9)
bot.colorbar(cf2, ax=axs2, orientation="horizontal", shrink=0.6, label="difference (degC)")
fig.suptitle("CAM3 January surface temperature and its change", fontweight="bold")
fig.savefig(FIG / "panel_33_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cd_calendar(time, 0)` + `ind(years.eq.y .and. months.eq.m)` → `ds.time.dt.year` / `.dt.month` with a boolean mask. The file's calendar is a no-leap one; xarray decodes it to `cftime` objects, which have these accessors.
# - `panel_two_sets` (NCL helper) → two matplotlib subfigures with height ratios 2:1, each with its own colorbar.
# - `lbBoxEndCapStyle = "TriangleBothEnds"` → `extend="both"`; `sprintf("%4.1f", levels)` labels → `format="%4.1f"`.
# - `diff = t(sy,:,:)` followed by `diff = t(ey,:,:) - t(sy,:,:)` (copying metadata) → xarray subtraction keeps coordinates by itself.
