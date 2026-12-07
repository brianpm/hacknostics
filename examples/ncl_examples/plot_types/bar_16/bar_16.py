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
# # bar_16: a stacked bar chart
#
# Python version of NCL's [`bar_16.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_16.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Stacking four series on top of one another (NCL draws each segment as a polygon)
# - Horizontal grid lines drawn behind the bars
#
# Typed-in data for three categories. Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
cities = ["a", "b", "c"]
d = np.array([[1.0, 2.0, 3.0], [0.3, 0.5, 0.7], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])   # rows: series d1..d4

# %% [markdown]
# ## Tiers
# A stacked bar is a running sum: the bottom of each segment is the total of the segments below it.

# %%
bottoms_np = np.vstack([np.zeros(3), np.cumsum(d, axis=0)[:-1]])
df_pd = pd.DataFrame(d.T, index=cities, columns=["d1", "d2", "d3", "d4"])
bottoms_pd = df_pd.cumsum(axis=1).shift(axis=1, fill_value=0.0)
df_pl = pl.DataFrame({"cat": cities, **{f"d{i+1}": d[i] for i in range(4)}})
cum_pl = df_pl.select(pl.cum_sum_horizontal(*[f"d{i+1}" for i in range(4)]))
np.testing.assert_allclose(bottoms_pd.to_numpy().T, bottoms_np)
np.testing.assert_allclose(cum_pl.unnest("cum_sum").to_numpy().T[-1], d.sum(axis=0))
print("totals:", d.sum(axis=0))

# %% [markdown]
# ## Plot 1: NCL look
# Bars 0.5 wide in red, blue, green, orange, with black edges and dashed horizontal grid lines under them.

# %%
cols = ["red", "blue", "green", "orange"]
with ncl_style():
    fig, ax = plt.subplots(figsize=(3.5, 9))
    ax.yaxis.grid(True, ls=(0, (4, 4)), color="0.5")
    ax.set_axisbelow(True)
    x = np.arange(1, 4)
    for h, b, c in zip(d, bottoms_np, cols):
        ax.bar(x, h, bottom=b, width=0.5, color=c, edgecolor="black", lw=1)
    ax.set_xticks(x, cities)
    ax.set(xlim=(0, 4), ylim=(0, d.sum(axis=0).max() * 1.2))
    ax.tick_params(axis="x", length=0, which="both")
    ax.tick_params(axis="y", top=False)
    fig.savefig(FIG / "bar_16_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One hue, light to dark**, ordered like the stack, so the segments read as ordered pieces rather than four unrelated colours.
# - **Direct labels** on the first bar replace a legend; the bar totals are written at the top.
# - Bars at a normal aspect, no frame, no vertical grid.

# %%
shades = ["#c6dbef", "#9ecae1", "#4292c6", "#08519c"]
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
for i, (h, b, c) in enumerate(zip(d, bottoms_np, shades)):
    ax.bar(cities, h, bottom=b, width=0.55, color=c, edgecolor="white")
    ax.text(-0.33, b[0] + h[0] / 2, f"d{i+1}", ha="right", va="center", fontsize=9, color="0.3")
for xi, t in zip(cities, d.sum(axis=0)):
    ax.text(xi, t + 0.1, f"{t:g}", ha="center", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Stacked bars, four series", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_16_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL builds each segment as a polygon with `gsn_add_polygon`; matplotlib's `bar(..., bottom=)` stacks directly.
# - The `bottoms` cumulative sum is the only logic; `np.cumsum`, `DataFrame.cumsum` and `pl.cum_sum_horizontal` are the three spellings.
