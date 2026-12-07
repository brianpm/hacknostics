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
# # xy_19: three y axes
#
# Python version of NCL's [`xy_19.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_19.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Three variables with their own y axes (`gsn_csm_xy3`) and a legend
#
# Columns of `xy.asc`. Tiers: pandas / polars / numpy.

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

df = pd.read_csv(fetch("xy.asc"), sep=r"\s+", header=None, names=["i", "u", "v", "t"])
df["lon"] = (df.i - 1) * 360 / 128
df["t"] = (df.t - 273.15) * 9 / 5 * 32      # as written in the script (it multiplies by 32; adding was surely meant)

# %% [markdown]
# ## Tiers
# Ranges of the three series.

# %%
raw = np.loadtxt(fetch("xy.asc"))
np.testing.assert_allclose(df.u, raw[:, 1])
np.testing.assert_allclose(pl.from_pandas(df).select("u", "v").max().row(0), raw[:, 1:3].max(axis=0))
print(df[["u", "v", "t"]].describe().loc[["min", "max"]])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    axes = [ax, ax.twinx(), ax.twinx()]
    axes[2].spines["right"].set_position(("axes", 1.12))
    for a, col, color in zip(axes, ["t", "u", "v"], ["red", "green", "blue"]):
        a.plot(df.lon, df[col], color=color, label=col)
        a.set_ylabel(col)
    ax.set_xlim(0, df.lon.max())
    ax.legend(handles=[a.lines[0] for a in axes], loc="lower right")
    fig.savefig(FIG / "xy_19_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Stacked panels sharing x** instead of three overlaid scales: crossings between lines on different axes mean nothing.
# - Temperature is converted correctly (°F = 9/5 °C + 32).

# %%
tf = (pd.read_csv(fetch("xy.asc"), sep=r"\s+", header=None)[3] - 273.15) * 9 / 5 + 32
fig, axs = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout="constrained")
for a, y, label, color in zip(axs, [tf, df.u, df.v], ["T (°F)", "u", "v"], ["#D55E00", "#009E73", "#0072B2"]):
    a.plot(df.lon, y, color=color)
    a.set_ylabel(label)
    clean(a)
axs[-1].set(xlabel="Longitude (°E)", xlim=(0, 360))
fig.savefig(FIG / "xy_19_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_xy3` → `twinx` twice with an offset spine.
