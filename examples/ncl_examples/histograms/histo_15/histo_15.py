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
# # histo_15: discrete bins and string labels
#
# Python version of NCL's [`histo_15.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_15.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - One bar per discrete value (`gsnHistogramDiscreteBinValues`)
# - Rotated text labels under every fourth bar
#
# Synthetic samples (NCL uses `rand()`/`random_*`). Tiers: pandas / polars / numpy.

# %%
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl
from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(1)          # NCL's rand()/random_* cannot be reproduced; any seed shows the same technique


def counts(x, edges):
    """Bin counts three ways, checked against each other."""
    c = np.histogram(x, edges)[0]
    np.testing.assert_array_equal(hist_counts_pd(x, edges), c)        # pandas
    np.testing.assert_array_equal(hist_counts_pl(x, edges), c)        # polars
    return c


def bars(ax, edges, c, color="0.75", width=1.0, offset=0.0, **kw):
    """NCL gsn_histogram look: one box per bin, equally spaced even if bins are uneven."""
    kw.setdefault("edgecolor", "black")
    ax.bar(np.arange(len(c)) + 0.5 + offset, c, width, color=color, **kw)
    ax.set_xticks(np.arange(len(edges)), [f"{e:g}" for e in edges])
    ax.set_xlim(0, len(c))


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

x = rng.integers(0, 32768, 1000) // 320
x = x[x < 100]
values = np.arange(0, 100, 3)          # only these exact values are counted

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
c = np.array([(x == v).sum() for v in values])                                              # numpy
np.testing.assert_array_equal(pd.Series(x).value_counts().reindex(values, fill_value=0), c)          # pandas
by_pl = pl.DataFrame({"v": values}).join(pl.Series("v", x).value_counts(), on="v", how="left").fill_null(0).sort("v")["count"]
np.testing.assert_array_equal(by_pl, c)                                                              # polars

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    for ax in axs:
        ax.bar(np.arange(len(values)), c, 1, color=plt.cm.viridis(np.linspace(0, 1, len(values))), edgecolor="black")
    axs[0].set_xticks(np.arange(len(values)), values, fontsize=6)
    words = ["zero", "twelve", "twenty-four", "thirty-six", "forty-eight", "sixty", "seventy-two", "eighty-four", "ninety-six"]
    axs[1].set_xticks(np.arange(0, len(values), 4), words, rotation=-45, ha="left")
    axs[0].set_title("Every bar is labeled with a number")
    axs[1].set_title("Every fourth bar labeled with a string")
    fig.savefig(FIG / "histo_15_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Say what is counted: only multiples of 3 are shown, two thirds of the data are not. Numbers rather than words, horizontal.

# %%
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.vlines(values, 0, c, color="#0072B2", lw=3)
ax.set(xlabel="Value (multiples of 3 only)", ylabel="Count", ylim=0, xticks=values[::4])
clean(ax)
fig.savefig(FIG / "histo_15_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
