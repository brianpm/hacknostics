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
# # bar_8: bar fill patterns
#
# Python version of NCL's [`bar_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_8.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Filling bars with patterns (`gsnAboveYRefLineBarPatterns`, `gsnXYBarChartPatterns2`)
#
# Same data as [`bar_1`](../bar_1/bar_1.ipynb): the Darwin Southern Oscillation Index (soi.nc), every 8th month.
# Tiers (tabular, 1-D): xarray → numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_funcs import yyyymm_to_yyyyfrac
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("soi.nc")

# %% [markdown]
# ## Tiers
# NCL: `dateF = yyyymm_to_yyyyfrac(date, 0)`, then `dateF(::8)`, `dsoik(::8)`.

# %%
sub = ds.isel(time=slice(None, None, 8))                                   # xarray
x_xr, y_xr = yyyymm_to_yyyyfrac(sub["date"].values, 0), sub["DSOI_KET"].values

x_np = yyyymm_to_yyyyfrac(ds["date"].values, 0)[::8]                       # numpy
y_np = ds["DSOI_KET"].values[::8]

df_pd = (pd.DataFrame({"date": pd.to_datetime(ds["date"].values.astype(int).astype(str), format="%Y%m"),
                       "soi": ds["DSOI_KET"].values}).iloc[::8])           # pandas

df_pl = (pl.DataFrame({"date": ds["date"].values.astype(int).astype(str), "soi": ds["DSOI_KET"].values})
         .with_columns(pl.col("date").add("01").str.strptime(pl.Date, "%Y%m%d"))
         .gather_every(8))                                                 # polars

np.testing.assert_array_equal(x_xr, x_np)
np.testing.assert_array_equal(y_xr, y_np)
np.testing.assert_array_equal(df_pd["soi"].to_numpy(), y_np)
np.testing.assert_array_equal(df_pl["soi"].to_numpy(), y_np)
print(len(y_np), "bars; all tiers agree")

# %% [markdown]
# ## Plot 1: NCL look
# NCL fill-pattern numbers become matplotlib hatches. Frame 1: three hatches above the line, three below, in red and blue. Frame 2: six patterns in sequence. The mapping from NCL's pattern indices (1, 3, 4, 13, 14, 15) to hatches here is a choice, not a lookup.

# %%
width = 8 / 12   # NCL's default bar width is the spacing of the x values
def frame(title, name):
    fig, ax = plt.subplots(figsize=(9, 9 * 0.43 / 0.85))
    ax.set_ylim(-3, 3)
    ax.set_xlim(x_np[0] - 2, x_np[-1] + 2)
    ax.set_ylabel("Anomalies")
    ax.axhline(0, color="black", lw=0.8)
    ncl_titles(ax, main=title)
    return fig, ax
def cycle(items, n):
    return np.array(items, dtype=object)[np.arange(n) % len(items)]

up, dn = y_np >= 0, y_np < 0
hatch_up, hatch_dn = ["", "///", "xxx"], ["\\\\\\", "...", "++"]
with ncl_style():
    plt.rcParams["hatch.linewidth"] = 0.8
    fig, ax = frame("patterns chosen for above and below", "bar_8a")
    for sel, hs, col in ((up, hatch_up, "red"), (dn, hatch_dn, "blue")):
        for xi, yi, h in zip(x_np[sel], y_np[sel], cycle(hs, sel.sum())):
            ax.bar(xi, yi, width=width, facecolor="none", edgecolor=col, hatch=h*3, lw=0.5)
    fig.savefig(FIG / "bar_8_ncl_a.png")

    fig, ax = frame("patterns sequential regardless of orientation", "bar_8b")
    for xi, yi, h in zip(x_np, y_np, cycle(["", "///", "xxx", "\\\\\\", "...", "++"], len(y_np))):
        ax.bar(xi, yi, width=width, facecolor="none", edgecolor="black", hatch=h*3, lw=0.5)
    fig.savefig(FIG / "bar_8_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour pair, meaning the sign.** Hatches are for black-and-white print. On screen, a solid fill carries the sign far more clearly and costs no visual noise.
# - Colour-blind-safe blue/orange rather than red/blue; no frame, top or right ticks.
# - A y label that says what the quantity is.

# %%
pos, neg = "#0072B2", "#D55E00"
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ax.bar(x_np, y_np, width=width, color=np.where(y_np >= 0, pos, neg))
ax.axhline(0, color="0.3", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylim(-3, 3)
ax.set_ylabel("Darwin SOI (11-pt smoothed)")
ax.set_title("Southern Oscillation Index, 1880-1995 (every 8th month)", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL fill-pattern indices → matplotlib `hatch=` strings; they are per-bar, so draw bars in a loop.
# - `hatch` takes its colour from `edgecolor`, so the outline (`lw=0.5`) is the same colour.
