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
# # histo_11: bar width
#
# Python version of NCL's [`histo_11.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_11.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - `gsnHistogramBarWidthPercent` at 80, 100 and 70%, the last with two datasets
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

z = rng.uniform(0, 320, (2, 1000))
edges = np.arange(0, 321, 40)

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
c0, c1 = counts(z[0], edges), counts(z[1], edges)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(7, 11), layout="constrained")
    for ax, w in zip(axs[:2], (0.8, 1.0)):
        bars(ax, edges, c0, color="khaki", width=w)
    bars(axs[2], edges, c0, color="khaki", width=0.35, offset=-0.17)
    bars(axs[2], edges, c1, color="salmon", width=0.35, offset=0.17)
    for ax, p in zip(axs, (80, 100, 70)):
        ax.set_title(f"Bar width is {p}% of bin width")
    fig.savefig(FIG / "histo_11_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - For a continuous variable bars should **touch** (gaps suggest categories); use side-by-side bars only to compare samples.

# %%
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.stairs(c0, edges, color="#0072B2", lw=2, label="sample 1")
ax.stairs(c1, edges, color="#D55E00", lw=2, label="sample 2")
ax.set(xlabel="Value", ylabel="Count", ylim=0)
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "histo_11_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
