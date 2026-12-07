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
# # bar_21: a bar chart of already-binned data
#
# Python version of NCL's [`bar_21.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_21.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Using the counts returned by a histogram call and drawing them as an ordinary bar chart on the bin mid-points
# - Bar width as a fraction (80%) of the bin width
#
# 50 uniform random values on 0..100 (numpy's generator, not NCL's), binned into ten bins. Tiers: numpy → pandas → polars.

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
y = np.random.default_rng(21).uniform(0, 100, 50)
levels = np.arange(0, 101, 10)

# %% [markdown]
# ## Tiers
# NCL's `gsn_histogram` returns the counts as `plot@NumInBins`. Here the counts come straight from the library.

# %%
c_np, _ = np.histogram(y, bins=levels)
c_pd = hist_counts_pd(y, levels)
c_pl = hist_counts_pl(y, levels)
np.testing.assert_array_equal(c_np, c_pd)
np.testing.assert_array_equal(c_np, c_pl)
mid = (levels[1:] + levels[:-1]) / 2
print(c_np, c_np.sum())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(mid, c_np, width=0.8 * 10, color="blue")
    ax.set(xlim=(0, 100), ylim=(0, c_np.max() + 1), xlabel="Intervals", ylabel="Frequency")
    ax.set_xticks(levels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Bar chart of already-binned data")
    fig.savefig(FIG / "bar_21_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A histogram has no gaps.** Bars touch because the bins are contiguous intervals of a continuous quantity; gaps suggest categories.
# - Count labels on the bars, a quiet fill and no frame.

# %%
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.bar(levels[:-1], c_np, width=10, align="edge", color="#4C72B0", edgecolor="white")
for m, c in zip(mid, c_np):
    ax.text(m, c + 0.1, str(c), ha="center", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xticks(levels)
ax.set(xlabel="value", ylabel="count")
ax.set_title("50 uniform random values in ten bins", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_21_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `plot@NumInBins` (a histogram's return value) has no counterpart because `np.histogram` returns counts and drawing is separate.
# - A bar chart of counts on mid-points and `ax.hist` give the same picture; this notebook keeps NCL's two-step approach.
