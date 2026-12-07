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
# # xy_23: stacked panels with a shared axis
#
# Python version of NCL's [`xy_23.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_23.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Four curves in vertically attached panels, y axes on the right
#
# Analytic functions. Tiers: pandas / numpy.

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
df = pd.DataFrame({"xy1": np.sin(theta), "xy2": np.sin(theta * theta), "xy3": np.sin(np.e ** theta), "xy4": np.sin(3 * np.sqrt(np.abs(theta)))})

# %% [markdown]
# ## Tiers
# The functions.

# %%
np.testing.assert_allclose(df.xy4, np.sin(3 * theta ** 0.5))
print(df.describe().loc[["min", "max"]])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True, gridspec_kw=dict(hspace=0))
    for ax, col, color in zip(axs, df, ["purple", "brown", "orange", "forestgreen"]):
        ax.plot(df[col], color=color, lw=2)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("left")
        ax.set_ylabel(col)
        ax.set_yticks([-1, 0, 1])
    fig.savefig(FIG / "xy_23_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One colour, no boxes; note that `xy3` oscillates far faster than the sampling resolves, so what is drawn there is aliasing.

# %%
fig, axs = plt.subplots(4, 1, figsize=(8, 5.5), sharex=True, layout="constrained")
for ax, col, label in zip(axs, df, ["sin θ", "sin θ²", "sin eᶿ (aliased beyond θ ≈ 4)", "sin 3√θ"]):
    ax.plot(theta, df[col], color="#0072B2", lw=1)
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_yticks([-1, 1])
    clean(ax)
axs[-1].set_xlabel("θ")
fig.savefig(FIG / "xy_23_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_attach_plots` → `subplots(sharex=True, gridspec_kw=dict(hspace=0))`.
