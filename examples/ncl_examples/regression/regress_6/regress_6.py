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
# # regress_6: a line and a cubic fit
#
# Python version of NCL's [`regress_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regress_6.ncl)
# (gallery page: [Regression](https://www.ncl.ucar.edu/Applications/regress.shtml)).
#
# **Concepts illustrated**
# - `lspoly_n` (cubic) and `regline` on the same scatter
#
# 8-year trends of the IPO index and global temperature. Tiers: pandas / polars / numpy.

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

x, y = np.loadtxt(fetch("tsind_8yrTrend.asc")), np.loadtxt(fetch("ipoind_8yrTrend.asc"))
df = pd.DataFrame({"x": x, "y": y})
df = df[(df.abs() < 1e30).all(axis=1)].sort_values("x")
x, y = df.x.to_numpy(), df.y.to_numpy()

# %% [markdown]
# ## Tiers
# Following the script, `x` is the file `tsind` and `y` the file `ipoind`.

# %%
cubic = np.polynomial.Polynomial.fit(x, y, 3)
line = stats.linregress(x, y)
np.testing.assert_allclose(cubic(x), np.polyval(np.polyfit(x, y, 3), x), rtol=1e-6)
r_pl = pl.from_pandas(df).select(pl.corr("x", "y")).item()
np.testing.assert_allclose(r_pl, line.rvalue, rtol=1e-6)
print(f"n={len(x)}, r={line.rvalue:.2f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.plot(x, y, "o", color="red", ms=3)
    ax.plot(x, cubic(x), color="blue", lw=2)
    ax.plot(x, line.intercept + line.slope * x, color="black", lw=2)
    ax.set(xlabel="IPO trend", ylabel="Temperature trend (°C/dec)")
    ax.set_title("Decadal trend of IPO and Global mean T (8-yr)")
    fig.savefig(FIG / "regress_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Labelled fits and faint points. The axis names are corrected to match the file names (the script's labels appear swapped).
# - Overlapping 8-year windows make the points far from independent, so no significance is claimed.

# %%
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
ax.scatter(x, y, s=6, color="0.6", alpha=0.5)
ax.plot(x, line.intercept + line.slope * x, color="#000000")
ax.plot(x, cubic(x), color="#D55E00")
ax.text(x[-1], cubic(x[-1]), " cubic", color="#D55E00", va="center")
ax.text(x[-1], line.intercept + line.slope * x[-1], " linear", va="center")
ax.set(xlabel="Global temperature trend (tsind)", ylabel="IPO trend (ipoind)")
clean(ax)
fig.savefig(FIG / "regress_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Missing values in these files are 9.96921e+36.
# - `lspoly_n` → `numpy.polynomial.Polynomial.fit`.
