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
# # scatter_4: a scatter plot with a regression line
#
# Python version of NCL's [`scatter_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_4.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Smoothing a time series with a running mean (`runave`) and fitting a least-squares line (`regline`)
# - Markers for the data and a line for the fit
#
# Surface temperature at 60N, 180E from `b003_TS_200-299.nc`. The 40-point running mean leaves NaNs at both ends, so the
# fit uses only the finite points. Tiers: xarray → numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from hackn.data import open_dataset
from hackn.ncl_funcs import runave
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("b003_TS_200-299.nc", decode_times=False)   # time units are invalid for CF decoding
ts = ds["TS"].sel(lat=60, lon=180, method="nearest")
print("grid point used:", float(ts["lat"]), float(ts["lon"]), "| n =", ts.size)

# %% [markdown]
# ## Tiers
# NCL: `ts = runave(ts, 40, 0)`, then `regline(x, ts)` with `x = 0, 1, ..., n-1`. Missing values are skipped.
# `hackn.ncl_funcs.runave` reproduces NCL's window placement, in which an even window is centred half a step to the
# right. pandas/polars give the same numbers from a trailing `rolling_mean` shifted back.

# %%
n = 40
x = np.arange(ts.size, dtype=float)

sm_np = runave(ts.values, n)                                                   # numpy
sm_xr = ts.rolling(time=n).mean().shift(time=-(n - 1 - (n - 1) // 2)).values   # xarray
sm_pd = pd.Series(ts.values).rolling(n).mean().shift(-(n - 1 - (n - 1) // 2)).to_numpy()
sm_pl = pl.Series(ts.values).rolling_mean(n).shift(-(n - 1 - (n - 1) // 2)).to_numpy()
for s in (sm_xr, sm_pd, sm_pl):
    np.testing.assert_allclose(s, sm_np, rtol=1e-5, equal_nan=True)

ok = np.isfinite(sm_np)
fit = stats.linregress(x[ok], sm_np[ok])
line = fit.slope * (x - x[ok].mean()) + sm_np[ok].mean()       # NCL: rc*(x - rc@xave) + rc@yave
np.testing.assert_allclose(line[ok], fit.intercept + fit.slope * x[ok], rtol=1e-4)
print(f"slope = {fit.slope:.5f} K/step, r = {fit.rvalue:.3f}, finite points = {ok.sum()}")

# %% [markdown]
# ## Plot 1: NCL look
# Small red markers for the smoothed series, a black thicker line for the fit.

# %%
t = ds["time"].values
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(t, sm_np, "o", color="red", ms=3)
    ax.plot(t, line, color="black", lw=2)
    ncl_titles(ax, main="Output from regline")
    fig.savefig(FIG / "scatter_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The smoothed series is a line, not markers.** Consecutive running-mean points are not independent (each shares 39
#   of 40 values with its neighbour), so markers invite the reader to treat them as separate observations.
# - **The raw series is shown faintly** so the smoothing is visible, and the fit is labelled with its slope.
# - A caution in the label: because the points are autocorrelated, the correlation `r` of a fit to smoothed data
#   cannot be read as a significance level.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.plot(t, ts.values, color="0.8", lw=0.8, label="raw")
ax.plot(t, sm_np, color="#D55E00", lw=1.8, label=f"{n}-month running mean")
ax.plot(t, line, color="0.2", lw=1.2, ls="--", label=f"linear fit, {fit.slope * 12:.3f} K/yr")
ax.legend(frameon=False, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="model time (days)", ylabel="Surface temperature (K)")
ax.set_title("TS at 60°N, 180°E", loc="left", fontweight="bold")
fig.savefig(FIG / "scatter_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `regline` → `scipy.stats.linregress` (or `np.polyfit(x, y, 1)`); NCL's `rc@xave`, `rc@yave` become `x.mean()`, `y.mean()` of the finite points.
# - `runave(x, n, 0)` has no one-line equivalent that matches for even `n`; see `hackn.ncl_funcs.runave`.
# - The slope is per time step. The file is monthly, so the "per year" number in the better plot is `slope * 12`.
