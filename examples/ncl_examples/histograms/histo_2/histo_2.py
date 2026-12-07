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
# # histo_2: choosing the bins
#
# Python version of NCL's [`histo_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_2.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - About 10 bins, about 20 bins, and explicit uneven class intervals, side by side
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
specs = {"# of bins ~= 10": edges, "# of bins ~= 20": np.arange(0, 106, 5), "Explicitly setting bin intervals": np.array([0, 5, 15, 30, 50, 70, 105])}
result = {k: counts(x, e) for k, e in specs.items()}

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, (title, e) in zip(axs, specs.items()):
        bars(ax, e, result[title], color=plt.cm.rainbow(np.linspace(0, 1, len(e) - 1)))
        ax.set_title(title)
        ax.set_ylabel("Number")
    fig.savefig(FIG / "histo_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - With uneven bins, equal-width boxes mislead. Draw each bar at its **true width** with height as density, so area is proportional to count.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained", sharey=True)
for ax, (title, e) in zip(axs, specs.items()):
    ax.stairs(result[title] / np.diff(e) / len(x), e, fill=True, color="#0072B2")
    ax.set_title(["10-unit bins", "5-unit bins", "Uneven bins"][list(specs).index(title)], loc="left")
    ax.set_xlabel("Value")
    clean(ax)
axs[0].set_ylabel("Density")
fig.savefig(FIG / "histo_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
