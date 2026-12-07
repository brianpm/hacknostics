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
# # xy_5: filled XY plot plus an extra polyline
#
# Python version of NCL's [`xy_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_5.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Shading above and below a reference line (colour, and black-and-white)
# - Adding a thick polyline on top of an XY plot (`gsn_polyline`)
#
# Darwin SOI, 11-point smoothed (`DSOI_KET`, filled) and decadal (`DSOI_DEC`, line). Tiers: xarray → numpy → pandas → polars.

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
# NCL builds `dateF` with a loop; `yyyymm_to_yyyyfrac` (see `hackn.ncl_funcs`) is the one-liner.

# %%
date_f = yyyymm_to_yyyyfrac(ds["date"].values, 0)                 # xarray values -> numpy
ket_xr, dec_xr = ds["DSOI_KET"].values, ds["DSOI_DEC"].values

d = ds["date"].values.astype(int)                                  # numpy, spelled out like the NCL loop
date_np = d // 100 + ((d % 100) - 1) / 12.0
ket_np, dec_np = np.asarray(ds["DSOI_KET"]), np.asarray(ds["DSOI_DEC"])

df_pd = pd.DataFrame({"t": pd.to_datetime(d.astype(str), format="%Y%m"), "ket": ket_np, "dec": dec_np})
df_pl = pl.DataFrame({"t": df_pd["t"].to_numpy(), "ket": ket_np, "dec": dec_np})

np.testing.assert_allclose(date_f, date_np)
np.testing.assert_array_equal(df_pd["ket"].to_numpy(), ket_xr)
np.testing.assert_array_equal(df_pl["dec"].to_numpy(), dec_xr)
print(len(date_f), "months; tiers agree")

# %% [markdown]
# ## Plot 1: NCL look
# Frame 1 is red/blue, frame 2 is gray25/gray75 for black-and-white printing. NCL gives a filled curve by
# `gsnAbove/BelowYRefLineColor`; in matplotlib that is `fill_between` with `where=`. The decadal series is
# drawn with a thick line (`gsLineThicknessF = 3`).

# %%
def ncl_xy(above, below, name):
    fig, ax = plt.subplots(figsize=(9, 9 * 0.4 / 0.8))
    ax.fill_between(date_f, ket_np, 0, where=ket_np >= 0, color=above, interpolate=True, lw=0)
    ax.fill_between(date_f, ket_np, 0, where=ket_np <= 0, color=below, interpolate=True, lw=0)
    ax.plot(date_f, dec_np, color="black", lw=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(ylim=(-3, 3), ylabel="Anomalies", xlim=(date_f[0], date_f[-1]))
    ncl_titles(ax, main="Darwin Southern Oscillation Index")
    fig.savefig(FIG / f"{name}.png")

with ncl_style():
    ncl_xy("red", "blue", "xy_5_ncl_a")
    ncl_xy("0.25", "0.75", "xy_5_ncl_b")

# %% [markdown]
# ## Plot 2: a better version
# - **Two series, two roles.** The monthly series is context (pale fill); the decadal curve is the story (dark, thin line).
#   A 3-pt black line over a fill hides the fill, and 3 pt of line says nothing the data does not.
# - **Direct labels** instead of a legend, a colour-blind-safe pair, and no frame.

# %%
pos, neg = "#9ecae1", "#fdbb84"
fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
ax.fill_between(date_f, ket_np, 0, where=ket_np >= 0, color=pos, interpolate=True, lw=0)
ax.fill_between(date_f, ket_np, 0, where=ket_np <= 0, color=neg, interpolate=True, lw=0)
ax.plot(date_f, dec_np, color="0.15", lw=1.5)
ax.axhline(0, color="0.5", lw=0.8)
ax.text(1884, 2.2, "11-pt smoothed", color="#3182bd")
ax.text(1884, 1.7, "decadal", color="0.15")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(ylim=(-3, 3), ylabel="Darwin SOI", xlim=(date_f[0], date_f[-1]))
ax.set_title("Southern Oscillation Index, 1880-1995", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnAboveYRefLineColor` / `gsnBelowYRefLineColor` → `fill_between(where=...)` with `interpolate=True` so the fill meets zero exactly.
# - `gsn_polyline` is just another `ax.plot` call; matplotlib needs no separate "add primitive" step.
