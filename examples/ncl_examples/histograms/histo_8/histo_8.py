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
# # histo_8: a horizontal histogram
#
# Python version of NCL's [`histo_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_8.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - `gsnHistogramHorizontal`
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

x = rng.integers(0, 32768, 1000) // 320          # NCL: rand()/320, integers 0..102
edges = np.arange(0, 111, 10)

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
c = counts(x, edges)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(np.arange(len(c)) + 0.5, c, 1, color=plt.cm.rainbow(np.linspace(0, 1, len(c))), edgecolor="black")
    ax.set_yticks(np.arange(len(edges)), edges)
    ax.set_ylim(0, len(c))
    ax.set_xlabel("Number")
    fig.savefig(FIG / "histo_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Bins labelled as ranges, one colour, counts at the bar ends.

# %%
fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
b = ax.barh([f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])], c, color="#0072B2")
ax.bar_label(b, padding=2)
ax.invert_yaxis()
ax.set(xticks=[], ylabel="Value range")
for s in ("top", "right", "bottom"):
    ax.spines[s].set_visible(False)
fig.savefig(FIG / "histo_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
