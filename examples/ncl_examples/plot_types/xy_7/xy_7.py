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
# # xy_7: two curves with their own y axes
#
# Python version of NCL's [`xy_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_7.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Plotting two variables against one x axis with a left and a right y axis (`gsn_csm_xy2`)
# - Setting each axis range separately to offset the curves
#
# Bogus temperature and pressure for 36 months. Tiers: xarray → numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("TestData.xy3.nc")

# %% [markdown]
# ## Tiers
# NCL: `t = f->T(0,0:35)` (first case, first 36 times).

# %%
t_xr = ds["T"].isel(case=0, time=slice(0, 36))
p_xr = ds["P"].isel(case=0, time=slice(0, 36))
time = ds["time"].values[:36]
t_np, p_np = ds["T"].values[0, :36], ds["P"].values[0, :36]
df_pd = pd.DataFrame({"time": time, "T": t_np, "P": p_np})
df_pl = pl.DataFrame({"time": time, "T": t_np, "P": p_np})
np.testing.assert_array_equal(t_xr.values, t_np)
np.testing.assert_array_equal(df_pd["P"].to_numpy(), p_xr.values)
np.testing.assert_array_equal(df_pl["T"].to_numpy(), t_np)
t_lab = f"{ds['T'].attrs['long_name']}  [{ds['T'].attrs['units']}]"
p_lab = f"{ds['P'].attrs['long_name']}  [{ds['P'].attrs['units']}]"
print(len(time), "points")

# %% [markdown]
# ## Plot 1: NCL look
# `twinx` is the matplotlib version of `gsn_csm_xy2`. Frame 1: default ranges, solid vs dashed. Frame 2: offset the
# curves by fixing the ranges (0-16 and 1008-1024), with blue and red lines.

# %%
def ncl_xy2(offset):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax2 = ax.twinx()
    cl, cr = ("blue", "red") if offset else ("black", "black")
    ax.plot(time, t_np, color=cl, lw=2)
    ax2.plot(time, p_np, color=cr, lw=2, ls="--")
    ax.set_ylabel(t_lab + "  [solid]")
    ax2.set_ylabel(p_lab + "  [dash]")
    ax.tick_params(right=False, which="both")
    if offset:
        ax.set_ylim(0, 16)
        ax2.set_ylim(1008, 1024)
        ncl_titles(ax, main="Curves Offset")
    return fig

with ncl_style():
    ncl_xy2(False).savefig(FIG / "xy_7_ncl_a.png")
    ncl_xy2(True).savefig(FIG / "xy_7_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Avoid the second y axis.** With two scales you can make the curves cross or track each other at will
#   (NCL's second frame is exactly that), so a reader cannot trust what they see. Two panels sharing the x axis
#   show both series on honest scales and let the eye compare timing.
# - Axis labels with units on each panel; the curve name is the title, so no `[solid]`/`[dash]` key.

# %%
fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")
a.plot(time, t_np, color="#D55E00", lw=1.8)
b.plot(time, p_np, color="#0072B2", lw=1.8)
a.set(ylabel=f"{ds['T'].attrs['long_name']} ({ds['T'].attrs['units']})")
b.set(ylabel=f"{ds['P'].attrs['long_name']} ({ds['P'].attrs['units']})", xlabel="Year")
for ax in (a, b):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
a.set_title("Bogus temperature and pressure, 36 months", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_xy2` → `ax.twinx()`. Per-axis resources (`resL`, `resR`) become calls on `ax` and `ax2`.
# - `trYMinF`/`trYMaxF` → `set_ylim`.
