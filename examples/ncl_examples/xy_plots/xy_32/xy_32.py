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
# # xy_32: many series and a date axis
#
# Python version of NCL's [`xy_32.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_32.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Overlaying four XY plots, calendar tick labels (`time_axis_labels`), a legend
#
# Velocity potential at the first eight longitudes. Tiers: xarray / pandas / polars.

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

ds = open_dataset("chi200_ud_smooth.nc", decode_times=False)
chi = (ds["CHI"] / 1e6).isel(lon=slice(0, 8)).load()
dates = pd.date_range("1990-12-01", periods=chi.sizes["time"], freq="D")     # assumed start; see notes
df = pd.DataFrame(chi.values.astype(float), index=dates, columns=[f"lon = {v:g}" for v in chi.lon.values])

# %% [markdown]
# ## Tiers
# Monthly means of each series.

# %%
monthly = df.resample("MS").mean()
by_pl = pl.from_pandas(df.reset_index()).group_by_dynamic("index", every="1mo").agg(pl.exclude("index").fill_nan(None).mean())
np.testing.assert_allclose(by_pl.drop("index").to_numpy(), monthly.values, rtol=1e-6)
np.testing.assert_allclose(np.nanmean(chi.values, axis=0), df.mean(), rtol=1e-5)
print("missing values:", int(df.isna().sum().sum()))
print(monthly.iloc[:3, :3])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for col, color in zip(df, ["blue", "red", "darkgreen", "darkorange", "brown", "purple", "navy", "black"]):
        ax.plot(df.index, df[col], color=color, lw=2, label=col)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%-m/%-d/%y"))
    ax.set_title(ds["CHI"].attrs["long_name"])
    ax.legend(ncols=2, fontsize=8)
    fig.savefig(FIG / "xy_32_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Eight neighbouring longitudes are nearly the same curve: show their spread and one representative line.

# %%
fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), color="#0072B2", alpha=0.25, label="range over 0–20°E")
ax.plot(df.index, df.mean(axis=1), color="#0072B2", label="mean")
ax.axhline(0, color="0.7", lw=0.8)
ax.xaxis.set_major_formatter(plt.matplotlib.dates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
ax.set_ylabel("Velocity potential (10⁶ m² s⁻¹)")
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "xy_32_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The file's time axis is only "days"; the calendar start date used here is an assumption, so the month labels are illustrative.
