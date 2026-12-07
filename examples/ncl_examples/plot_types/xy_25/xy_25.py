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
# # xy_25: add a curve to a two-axis XY plot
#
# Python version of NCL's [`xy_25.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_25.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - A left and a right y axis, each coloured like its curve (`tiYAxisFontColor`)
# - Adding a second curve to the right axis (`NhlAddData`)
# - Setting each axis range from the data (`trYMinF`, `trYMaxF`)
#
# Bogus temperature (case 1 and 3) and pressure (case 1 and 2) from `TestData.xy3.nc`. Tiers: xarray → numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("TestData.xy3.nc")

# %% [markdown]
# ## Tiers
# NCL: `t0 = T(0,0:35)`, `t1 = T(2,0:35)`, `p0 = P(0,0:35)`, `p1 = P(1,0:35)`. Axis limits are the min/max of the two curves on each side.

# %%
sl = slice(0, 36)
t0, t1 = ds["T"].isel(case=0, time=sl).values, ds["T"].isel(case=2, time=sl).values
p0, p1 = ds["P"].isel(case=0, time=sl).values, ds["P"].isel(case=1, time=sl).values
time = ds["time"].values[sl]
T, P = ds["T"].values, ds["P"].values
np.testing.assert_array_equal(t1, T[2, :36])
np.testing.assert_array_equal(p1, P[1, :36])

df_pd = pd.DataFrame({"time": time, "t0": t0, "t1": t1, "p0": p0, "p1": p1})
df_pl = pl.DataFrame({"time": time, "t0": t0, "t1": t1, "p0": p0, "p1": p1})
tlim = (min(t0.min(), t1.min()), max(t0.max(), t1.max()))
plim = (min(p0.min(), p1.min()), max(p0.max(), p1.max()))
assert tlim == (df_pd[["t0", "t1"]].min().min(), df_pd[["t0", "t1"]].max().max())
assert plim[1] == max(df_pl["p0"].max(), df_pl["p1"].max())
print("T range", tlim, "P range", plim)

# %% [markdown]
# ## Plot 1: NCL look
# Brown solid (T, left axis), navy dashed (P, right axis) and a second navy dash pattern for `p1`. The axis labels
# take the colour of their curves.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 9 * 0.4 / 0.8))
    ax2 = ax.twinx()
    ax.plot(time, t0, color="brown", lw=2.5)
    ax2.plot(time, p0, color="navy", lw=2.5, ls=(0, (4, 3)))
    ax2.plot(time, p1, color="navy", lw=2.5, ls=(0, (1, 2)))
    ax.set(ylim=tlim, ylabel="Temperature (C)")
    ax2.set(ylim=plim, ylabel="Sea Level Pressure (hPa)")
    ax.yaxis.label.set_color("brown")
    ax2.yaxis.label.set_color("navy")
    ax.tick_params(right=False, which="both")
    fig.savefig(FIG / "xy_25_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Two stacked panels, one per variable**, sharing the time axis, instead of a twin-axis plot. Two pressure runs
#   are directly comparable on the same axis; the temperature run is on its own.
# - Direct labels on each curve and no legend; colour by variable.

# %%
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, layout="constrained")
a.plot(time, t0, color="#8c510a", lw=1.8)
a.set_ylabel("Temperature (°C)")
b.plot(time, p0, color="#08519c", lw=1.8)
b.plot(time, p1, color="#6baed6", lw=1.8)
b.annotate("case 1", (time[-1], p0[-1]), xytext=(4, 0), textcoords="offset points", color="#08519c", annotation_clip=False)
b.annotate("case 2", (time[-1], p1[-1]), xytext=(4, 0), textcoords="offset points", color="#3182bd", annotation_clip=False)
b.set(ylabel="Sea level pressure (hPa)", xlabel="Year")
for ax_ in (a, b):
    for s in ("top", "right"):
        ax_.spines[s].set_visible(False)
a.set_title("Temperature and pressure", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_25_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `NhlAddData` on the right-hand plot is a second `ax2.plot` call.
# - Line-dash pattern numbers (2, 7) → `(offset, (on, off))` tuples; they are matched by eye.
