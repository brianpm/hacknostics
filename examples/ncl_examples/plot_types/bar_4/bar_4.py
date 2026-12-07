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
# # bar_4: bar outlines
#
# Python version of NCL's [`bar_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_4.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Controlling the colour of the bar outlines (`xyLineColors`)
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
# NCL draws the outline with `xyLineColors`; here it is set to red/blue, the same as the fill, so the outline disappears into the bar.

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
with ncl_style():
    fig, ax = frame("Darwin Southern Oscillation Index", "bar_4")
    c = np.where(y_np >= 0, "red", "blue")
    ax.bar(x_np, y_np, width=width, color=c, edgecolor=c, lw=0.8)
    fig.savefig(FIG / "bar_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour pair, meaning the sign.** Outlines are drawn in the fill colour (or not at all): with bars this thin a black outline would be most of the ink.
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
fig.savefig(FIG / "bar_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `xyLineColors` → `edgecolor=` in `ax.bar`; `lw=0` removes the outline.
