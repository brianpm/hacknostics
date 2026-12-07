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
# # histo_5: histogram with user-chosen class intervals
#
# Python version of NCL's [`histo_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_5.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Unequal bin widths (`gsnHistogramClassIntervals`)
#
# NCL's `rand()` sequence is not reproducible outside NCL, so this uses numpy's generator: same distribution (integers 0..102), different numbers.
# Tiers (tabular, 1-D): numpy → pandas → polars. There is no gridded data, so no xarray/UXarray tier.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
x = rng.integers(0, 32767, size=1000) // 320      # NCL: x = rand()/320, rand() is 0..32766 -> x is 0..102

# %% [markdown]
# ## Tiers
# Edges 10, 30, 40, ... 100. Values outside 10..100 are not counted.

# %%
edges = np.array([10, 30, 40, 50, 60, 70, 80, 90, 100])
c_np, _ = np.histogram(x, bins=edges)
np.testing.assert_array_equal(c_np, hist_counts_pd(x, edges))
np.testing.assert_array_equal(c_np, hist_counts_pl(x, edges))
print(c_np)

# %% [markdown]
# ## Plot 1: NCL look
# NCL draws every class as an equal-width bar, even though the first class is 20 wide and the rest are 10 wide.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(np.arange(len(c_np)), c_np, width=1.0, color="tab:blue", edgecolor="black")
    ax.set_xticks(np.arange(len(c_np)), [f"{a}:{b}" for a, b in zip(edges[:-1], edges[1:])], rotation=315, ha="left", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(c_np) - 0.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.savefig(FIG / "histo_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Unequal bins are plotted as density**, so the wide first class does not look twice as tall as it should.
# - Bars on a true numeric axis, so widths show the class widths.

# %%
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.hist(x, bins=edges, density=True, color="#4C72B0", edgecolor="white")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="value", ylabel="density")
ax.set_xticks(edges)
ax.set_title("Unequal class widths, plotted as density", loc="left", fontweight="bold")
fig.savefig(FIG / "histo_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL gives equal-width bars to unequal classes; matplotlib draws true widths, so use `density=True` to compare.
