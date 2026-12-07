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
# # bar_horz_1: horizontal bars from an XY plot
#
# Python version of NCL's [`bar_horz_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_horz_1.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Drawing horizontal bars (time on the y axis) with an X reference line
# - Outline-only bars
#
# The same Darwin SOI data as [`bar_1`](../bar_1/bar_1.ipynb), every 8th month. Tiers: xarray → numpy → pandas → polars.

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

# %%
sub = ds.isel(time=slice(None, None, 8))                                   # xarray
x_xr, y_xr = sub["DSOI_KET"].values, yyyymm_to_yyyyfrac(sub["date"].values, 0)
x_np, y_np = ds["DSOI_KET"].values[::8], yyyymm_to_yyyyfrac(ds["date"].values, 0)[::8]   # numpy
df_pd = pd.DataFrame({"soi": ds["DSOI_KET"].values, "year": yyyymm_to_yyyyfrac(ds["date"].values, 0)}).iloc[::8]
df_pl = pl.DataFrame({"soi": ds["DSOI_KET"].values, "year": yyyymm_to_yyyyfrac(ds["date"].values, 0)}).gather_every(8)
for a, b in ((x_xr, x_np), (df_pd["soi"].to_numpy(), x_np), (df_pl["soi"].to_numpy(), x_np), (y_xr, y_np), (df_pl["year"].to_numpy(), y_np)):
    np.testing.assert_array_equal(a, b)
print(len(x_np), "bars; tiers agree")

# %% [markdown]
# ## Plot 1: NCL look
# The plot is tall and narrow (aspect 0.85 / 0.43). Bars hang from the data minimum in frames 1 and 2, and from 0 in frame 3.
# NCL's default bar fill is black; "outline only" removes the fill.

# %%
height = 8 / 12

def hbars(kind):
    fig, ax = plt.subplots(figsize=(5, 5 * 0.85 / 0.43))
    base = np.nanmin(x_np) if kind != "ref" else 0
    if kind == "outline":
        ax.barh(y_np, x_np - base, height=height, left=base, fill=False, edgecolor="black", lw=0.8)
    else:
        ax.barh(y_np, x_np - base, height=height, left=base, color="black")
        ax.axvline(base, color="black", lw=0.8)
    ax.set_ylim(y_np[0] - 2, y_np[-1] + 2)
    return fig, ax

with ncl_style():
    for kind, title, tag in (("min", "Bar plot", "a"), ("outline", "Bar plot with outlines", "b"),
                             ("ref", "Bar plot with a reference line", "c")):
        fig, ax = hbars(kind)
        ncl_titles(ax, main=title)
        fig.savefig(FIG / f"bar_horz_1_ncl_{tag}.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Bars from zero**, coloured by sign: a bar that starts at the data minimum says nothing about the value.
# - **Time runs downwards** (earliest at the top), as in a table; years on the left, a light zero line, no frame.
# - A horizontal layout is a better fit for a long record when the figure is tall, but a vertical time axis is unusual:
#   the plain `bar_1` layout remains the better default for a time series. The point of this version is that if you need a tall page, the bars must still start at zero.

# %%
pos, neg = "#0072B2", "#D55E00"
fig, ax = plt.subplots(figsize=(4, 8), layout="constrained")
ax.barh(y_np, x_np, height=height, color=np.where(x_np >= 0, pos, neg))
ax.axvline(0, color="0.3", lw=0.8)
ax.invert_yaxis()
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="Darwin SOI (11-pt smoothed)", ylabel="Year")
ax.set_title("Southern Oscillation Index", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_horz_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Horizontal bars: `ax.barh(y, width, height=, left=)`. NCL swaps the arguments of `gsn_csm_xy` and uses `gsnXRefLine`; matplotlib has a separate function.
# - NCL bars hang from the minimum; matplotlib's from zero unless `left=` is given.
