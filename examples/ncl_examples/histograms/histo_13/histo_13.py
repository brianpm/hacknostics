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
# # histo_13: bins that span the data exactly
#
# Python version of NCL's [`histo_13.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_13.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Turning off "nice" intervals (`gsnHistogramSelectNiceIntervals = False`)
# - Reformatting the bin labels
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

x = rng.uniform(0, 33, 150).astype(int)
edges = np.linspace(x.min(), x.max(), 12)          # 11 bins from min to max

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
c = counts(x, edges)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 5))
    bars(ax, edges, c, color="0.7")
    ax.set_xticklabels([f"{e:.3g}" for e in edges])
    ax.set_ylabel("Number")
    fig.savefig(FIG / "histo_13_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - With integer data, **integer-wide bins** avoid the artificial spikes and dips that fractional edges produce.

# %%
values, n = np.unique(x, return_counts=True)
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
ax.vlines(values, 0, n, color="#0072B2", lw=4)
ax.set(xlabel="Integer value", ylabel="Count", ylim=0)
clean(ax)
fig.savefig(FIG / "histo_13_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
# - The NCL bins are not equal in the number of integers they cover; the better plot counts each value.
