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
# # bar_1: bar charts from an XY plot
#
# Python version of NCL's [`bar_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_1.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Drawing bars instead of curves in an XY plot
# - Changing the aspect ratio of a bar plot
# - Drawing bars up or down based on a Y reference value
#
# The data is the Darwin Southern Oscillation Index (monthly, 1880-1995). Tiers (tabular, 1-D):
# xarray → numpy → pandas → polars. NCL plots every 8th month, and so do we.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_funcs import yyyymm_to_yyyyfrac
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data
# `date` is an integer-like YYYYMM (a float in this file) and `DSOI_KET` is the Darwin SOI smoothed with an
# 11-point filter.

# %%
ds = open_dataset("soi.nc")
ds[["date", "DSOI_KET"]]

# %% [markdown]
# ## Tier 1: xarray
# Convert YYYYMM to a fractional year (NCL: `yyyymm_to_yyyyfrac(date, 0)`, see `hackn.ncl_funcs`) and take every
# 8th point. NCL's `(::8)` is Python's `[::8]`; in xarray, `isel(time=slice(None, None, 8))`.

# %%
sub = ds.isel(time=slice(None, None, 8))
x_xr = yyyymm_to_yyyyfrac(sub["date"].values, 0)
y_xr = sub["DSOI_KET"].values

# %% [markdown]
# ## Tier 2: numpy

# %%
x_np = yyyymm_to_yyyyfrac(ds["date"].values, 0)[::8]
y_np = ds["DSOI_KET"].values[::8]

# %% [markdown]
# ## Tier 3: pandas
# Here a real datetime is better than a fractional year: parse the YYYYMM, then subsample by row position.

# %%
df_pd = pd.DataFrame({"date": pd.to_datetime(ds["date"].values.astype(int).astype(str), format="%Y%m"),
                      "soi": ds["DSOI_KET"].values})
df_pd = df_pd.iloc[::8]
df_pd.head(3)

# %% [markdown]
# ## Tier 4: polars
# `gather_every(8)` is polars' version of `[::8]`; dates are parsed with `str.strptime`.

# %%
df_pl = (pl.DataFrame({"date": ds["date"].values.astype(int).astype(str), "soi": ds["DSOI_KET"].values})
         .with_columns(pl.col("date").add("01").str.strptime(pl.Date, "%Y%m%d"))
         .gather_every(8))
df_pl.head(3)

# %%
np.testing.assert_array_equal(x_xr, x_np)
np.testing.assert_array_equal(y_xr, y_np)
np.testing.assert_array_equal(df_pd["soi"].to_numpy(), y_np)
np.testing.assert_array_equal(df_pl["soi"].to_numpy(), y_np)
assert (df_pd["date"].dt.year.to_numpy() == x_np.astype(int)).all()
assert (df_pl["date"].dt.year().to_numpy() == x_np.astype(int)).all()
print(len(y_np), "bars; all tiers agree")

# %% [markdown]
# ## Plot 1: NCL look
# Three frames as in the NCL script: plain bars, outlines only, and bars pivoting about a reference line at 0.
# NCL's plain bars hang from the minimum of the data; with a reference line they go up or down from it.
# The plot is stretched (`vpHeightF=0.43`, `vpWidthF=0.85`), i.e. an aspect of about 0.5.

# %%
width = 8 / 12   # each point stands for 8 months

def bars(ax, kind):
    if kind == "min":      # NCL default: bars hang from the minimum Y
        ax.bar(x_np, y_np - y_np.min(), width=width, bottom=y_np.min(), color="black", align="center")
    elif kind == "outline":
        ax.bar(x_np, y_np - y_np.min(), width=width, bottom=y_np.min(), fill=False, edgecolor="black", lw=0.8)
    else:                  # about the reference line y=0
        ax.bar(x_np, y_np, width=width, color="black", align="center")
        ax.axhline(0, color="black", lw=0.8)

with ncl_style():
    for kind, title, name in (("min", "Bar plot", "a"), ("outline", "Bar plot with outlines", "b"),
                              ("ref", "Bar plot with a reference line", "c")):
        fig, ax = plt.subplots(figsize=(9, 9 * 0.43 / 0.85))
        bars(ax, kind)
        ax.set_xlim(x_np[0] - 2, x_np[-1] + 2)
        ncl_titles(ax, main=title)
        fig.savefig(FIG / f"bar_1_ncl_{name}.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour carries the sign.** Above-zero and below-zero bars get two colours, so the
#   reference line is no longer the only cue. A colour-blind-safe blue/orange pair is used.
# - **Honest baseline.** Bars start at zero, never at the data minimum. A bar's length is the value only if
#   it starts at zero.
# - **Less ink**: no frame, no top or right ticks, and a light zero line.
# - **Axes say what they show.** The y label has the quantity, not an empty string.

# %%
pos, neg = "#0072B2", "#D55E00"
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ax.bar(x_np, y_np, width=width, color=np.where(y_np >= 0, pos, neg))
ax.axhline(0, color="0.3", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("Year")
ax.set_ylabel("Darwin SOI (11-pt smoothed)")
ax.set_title("Southern Oscillation Index, 1880-1995 (every 8th month)", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_1_better.png", dpi=150)

# %% [markdown]
# ## Plotly

# %%
fig_px = go.Figure(go.Bar(x=df_pl["date"], y=df_pl["soi"],
                          marker_color=np.where(df_pl["soi"].to_numpy() >= 0, pos, neg)))
fig_px.update_layout(title="Southern Oscillation Index (every 8th month)", template="simple_white",
                     yaxis_title="Darwin SOI (11-pt smoothed)")
fig_px.write_html(FIG / "bar_1_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnXYBarChart` has no direct matplotlib switch: use `ax.bar`. NCL hangs bars from the data minimum;
#   matplotlib hangs them from zero unless you set `bottom=`.
# - `gsnYRefLine` → `ax.axhline`, and bars pointing up/down is just the sign of the value.
# - `yyyymm_to_yyyyfrac` is NCL-specific; with pandas/polars a real date is more useful.
