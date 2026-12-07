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
# # xy_31: dash patterns
#
# Python version of NCL's [`xy_31.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_31.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Predefined and custom dash patterns for four curves
#
# Analytic curves. Tiers: pandas / numpy.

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

theta = np.pi / 100 * np.arange(500)
y = np.array([np.sin((i + 1) * np.sqrt(theta)) for i in range(4)])
y[2:] += 2
df = pd.DataFrame(y.T, columns=["y1", "y2", "y3", "y4"])

# %% [markdown]
# ## Tiers
# The curves.

# %%
np.testing.assert_allclose(df.y3, 2 + np.sin(3 * theta ** 0.5))
print(df.describe().loc[["min", "max"]])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(2, 1, figsize=(9, 9), layout="constrained")
    styles = [["-", "--", ":", "-."], [(0, (8, 2, 2, 2)), (0, (1, 3, 3, 3)), (0, (4, 4)), (0, (1, 3))]]
    for ax, st, title in zip(axs, styles, ["Using predefined dash patterns", "Creating your own dash patterns"]):
        for col, ls in zip(df, st):
            ax.plot(df[col], ls=ls, color="black", lw=3, label=col)
        ax.set_ylim(-2, None)
        ax.legend(loc="lower right")
        ax.set_title(title)
    fig.savefig(FIG / "xy_31_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour plus direct labels beats four dash patterns; keep dashes for a second variable or for print.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for col, color in zip(df, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]):
    ax.plot(theta, df[col], color=color, lw=1.6)
    ax.annotate(col, (theta[-1], df[col].iloc[-1]), xytext=(4, 0), textcoords="offset points", color=color, va="center")
ax.set_xlabel("θ")
clean(ax)
fig.savefig(FIG / "xy_31_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's dash strings (`$$___`) → matplotlib `(offset, (on, off, ...))` tuples; patterns are approximations.
