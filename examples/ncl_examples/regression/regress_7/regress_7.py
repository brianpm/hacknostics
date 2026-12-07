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
# # regress_7: regression at two sample sizes
#
# Python version of NCL's [`regress_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regress_7.ncl)
# (gallery page: [Regression](https://www.ncl.ucar.edu/Applications/regress.shtml)).
#
# **Concepts illustrated**
# - `regline` and correlation (`escorc`) for 15 and for all 82 law schools, side by side
#
# LSAT and GPA by school. Tiers: pandas / polars / numpy.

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

data = {n: pd.read_csv(fetch(f"law_school_{n}.txt"), sep=r"\s+") for n in (15, 82)}

# %% [markdown]
# ## Tiers
# Correlation three ways.

# %%
fits = {}
for n, df in data.items():
    fits[n] = stats.linregress(df.LSAT, df.GPA)
    r = [np.corrcoef(df.LSAT, df.GPA)[0, 1], df.LSAT.corr(df.GPA), pl.from_pandas(df).select(pl.corr("LSAT", "GPA")).item()]
    np.testing.assert_allclose(r, fits[n].rvalue, rtol=1e-6)
    print(f"N={n}: r={fits[n].rvalue:.3f}, slope={fits[n].slope:.5f}")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, (n, df) in zip(axs, data.items()):
        xs = np.sort(df.LSAT)
        ax.plot(df.LSAT, df.GPA, "o", color="red", ms=4)
        ax.plot(xs, fits[n].intercept + fits[n].slope * xs, color="black", lw=2)
        ax.set(xlim=(460, 720), ylim=(2.4, 3.6), xlabel="LSAT", ylabel="GPA")
        ax.set_title(f"law_school_{n}.txt")
    fig.suptitle("Insert your own title here")
    fig.savefig(FIG / "regress_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Overlay the two: the sample of 15 inside the population of 82, with both fits and correlations.

# %%
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
ax.scatter(data[82].LSAT, data[82].GPA, s=14, color="0.7", label=f"all 82 (r = {fits[82].rvalue:.2f})")
ax.scatter(data[15].LSAT, data[15].GPA, s=22, color="#D55E00", label=f"sample of 15 (r = {fits[15].rvalue:.2f})")
for n, color in ((82, "0.4"), (15, "#D55E00")):
    xs = np.array([data[82].LSAT.min(), data[82].LSAT.max()])
    ax.plot(xs, fits[n].intercept + fits[n].slope * xs, color=color)
ax.set(xlabel="LSAT", ylabel="GPA")
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "regress_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - This is the classic bootstrap example data set.
