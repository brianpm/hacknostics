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
# # scatter_7: two classifications in one plot
#
# Python version of NCL's [`scatter_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_7.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Marker shape for the driving model, colour for the regional model
# - A hand-built two-part legend
#
# Nine values typed into the script. Tiers: pandas / polars.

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

T = [1.965796, 1.777351, 1.915377, 1.818644, 1.766584, 1.569580, 2.101717, 1.859297, 1.662189]
P = [-8.902548, -9.490757, -9.976177, -1.000492, 2.248538, -2.698187, 9.177564, 3.478979, 4.059988]
rcm = ["CRCM", "CRCM", "ECP2", "MM5I", "HRM3", "ECP2", "RCM3", "WRFG", "RCM3"]
gcm = ["CCSM", "CCSM", "CCSM", "HADCM3", "HADCM3", "GFDL", "CGCM3", "GFDL", "GFDL"]
df = pd.DataFrame({"dT": T, "dP": P, "rcm": rcm, "gcm": gcm})

# %% [markdown]
# ## Tiers
# The script gives colours and marker codes by position; the model pairing used here is **an illustrative assignment**, since the script does not name each point.

# %%
pdf = pl.from_pandas(df)
np.testing.assert_allclose(pdf.group_by("gcm").agg(pl.col("dP").mean()).sort("gcm")["dP"], df.groupby("gcm")["dP"].mean())
np.testing.assert_allclose(df[["dT", "dP"]].mean(), np.array([T, P]).mean(axis=1))
print(df)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    colors = ["dodgerblue", "firebrick", "forestgreen", "dodgerblue", "darkorange", "forestgreen", "deeppink", "darkorange", "purple"]
    markers = ["o", "o", "o", "x", "x", "x", "^", "s", "s"]
    half = (max(P) - abs(min(P))) / 2
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    for t, p, c, m in zip(T, P, colors, markers):
        ax.scatter(t, p, c=c, marker=m, s=120)
    ax.set(xlim=(0, 5), ylim=(half - 25, half + 25), xlabel="Delta T", ylabel="% Change P")
    ax.set_title("30 av Annual % Change P vs Delta T\nfor the WetSouth")
    fig.savefig(FIG / "scatter_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Direct labels** instead of two legends to decode, axes fitted to the data, and a zero line: the sign of the change is the point.

# %%
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
ax.axhline(0, color="0.7", lw=0.8)
ax.scatter(df.dT, df.dP, color="#0072B2", s=30)
for r in df.itertuples():
    ax.annotate(f"{r.rcm}/{r.gcm}", (r.dT, r.dP), xytext=(5, 3), textcoords="offset points", fontsize=7)
ax.set(xlabel="Temperature change (°C)", ylabel="Precipitation change (%)")
clean(ax)
fig.savefig(FIG / "scatter_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Legends built from text and marker primitives in NCL are ordinary `annotate` calls here.
