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
# # histo_3: histogram of integers, one bin per value
#
# Python version of NCL's [`histo_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_3.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Discrete bin values: one bar per integer (`gsnHistogramDiscreteBinValues`)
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
# Count of each integer 0..25 (NCL's script discards everything at or above 25 in a copy it never plots; the plot only shows 0..25).

# %%
vals = np.arange(0, 26)
c_np = np.bincount(x[x <= 25], minlength=26)
c_pd = pd.Series(x).value_counts().reindex(vals, fill_value=0).to_numpy()
c_pl = (pl.DataFrame({"x": x}).group_by("x").len().join(pl.DataFrame({"x": vals}), on="x", how="right")
        .fill_null(0).sort("x")["len"].to_numpy())
np.testing.assert_array_equal(c_np, c_pd)
np.testing.assert_array_equal(c_np, c_pl)
print(c_np)

# %% [markdown]
# ## Plot 1: NCL look
# One bar per integer, with every other x label (`tmXBLabelStride = 2`).

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(vals, c_np, width=1.0, color="tab:blue", edgecolor="black")
    ax.set_xticks(vals[::2])
    ax.set_xlim(-0.7, 25.7)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.savefig(FIG / "histo_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Zero-based, labelled axes** (the NCL plot has no axis titles).
# - Lighter bars with white gaps; no outline on every bar.
# - Expected count for a uniform distribution drawn as a reference (1000 values over 103 integers is ~9.7 each).

# %%
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.bar(vals, c_np, width=0.85, color="#4C72B0")
ax.axhline(1000 / 103, color="0.3", lw=0.8, ls="--")
ax.text(25.4, 1000 / 103 + 0.3, "expected if uniform", ha="right", fontsize=8, color="0.3")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="value", ylabel="count")
ax.set_title("Counts of each integer, 0-25", loc="left", fontweight="bold")
fig.savefig(FIG / "histo_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnHistogramDiscreteBinValues` → `np.bincount` (non-negative ints) or `value_counts`/`group_by` in pandas/polars.
