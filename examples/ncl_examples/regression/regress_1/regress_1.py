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
# # regress_1: a least-squares line
#
# Python version of NCL's [`regress_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regress_1.ncl)
# (gallery page: [Regression](https://www.ncl.ucar.edu/Applications/regress.shtml)).
#
# **Concepts illustrated**
# - `regline` and a scatter plot with the fitted line
#
# Two columns from `regress_1.txt`. Tiers: pandas / polars / numpy / scipy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

import polars as pl
from scipy import stats

from hackn.ncl_style import ncl_titles
rng = np.random.default_rng(1)          # NCL's random_* cannot be reproduced


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

df = pd.read_csv(fetch("regress_1.txt"), header=None, names=["x", "y"], skipinitialspace=True).replace(-9999.0, np.nan).dropna()
x, y = df.x.to_numpy(float), df.y.to_numpy(float)

# %% [markdown]
# ## Tiers
# The slope four ways.

# %%
fit = stats.linregress(x, y)                                                 # scipy
slope_np = np.polyfit(x, y, 1)[0]                                            # numpy
slope_pd = df.x.cov(df.y) / df.x.var()                                       # pandas
slope_pl = pl.from_pandas(df).select(pl.cov("x", "y") / pl.col("x").var()).item()   # polars
np.testing.assert_allclose([slope_np, slope_pd, slope_pl], fit.slope, rtol=1e-6)
print(f"slope {fit.slope:.3e} K/day, intercept {fit.intercept:.2f}, r {fit.rvalue:.2f}, p {fit.pvalue:.3f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.plot(x, y, "o", color="red", ms=4)
    ax.plot(x, fit.intercept + fit.slope * x, color="black", lw=2)
    ax.set_title("Output from regline")
    fig.savefig(FIG / "regress_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - State the fit **with its uncertainty** on the plot; a line alone invites more belief than it deserves.

# %%
n = len(x)
xs = np.linspace(x.min(), x.max(), 200)
resid = y - (fit.intercept + fit.slope * x)
se = np.sqrt((resid**2).sum() / (n - 2) * (1 / n + (xs - x.mean())**2 / ((x - x.mean())**2).sum()))
band = stats.t.ppf(0.975, n - 2) * se
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.scatter(x, y, s=12, color="0.45")
ax.plot(xs, fit.intercept + fit.slope * xs, color="#0072B2")
ax.fill_between(xs, fit.intercept + fit.slope * xs - band, fit.intercept + fit.slope * xs + band, color="#0072B2", alpha=0.2)
ax.set(xlabel="Time (days)", ylabel="Temperature (K)")
ax.set_title(f"Trend {fit.slope * 365.25:+.3f} K/yr (band: 95% confidence of the fit)", loc="left")
clean(ax)
fig.savefig(FIG / "regress_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `regline` → `scipy.stats.linregress`. The band assumes independent residuals, which time series usually are not.
