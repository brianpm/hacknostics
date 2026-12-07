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
# # bar_10: horizontal bars with overlaid series
#
# Python version of NCL's [`bar_10.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_10.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - A long, narrow horizontal bar chart with city names as y labels
# - Overlaying two bar series: an outlined long bar and two coloured shorter bars on top
#
# Made-up data for 30 cities: `data1` uniform on 5..75, `data2 = data1 +` uniform on 5..30. Numbers are not NCL's (its generator
# cannot be reproduced). Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
cities = ["Dallas", "Boston", "Las Vegas", "Austin", "Seattle", "Miami", "Baltimore", "Denver", "Portland", "Hartford",
          "Detroit", "Richmond", "Nashville", "Charlotte", "Atlanta", "Kansas City", "Rochester", "Minneapolis", "Chicago",
          "Washington DC", "New York", "Columbus", "New Orleans", "San Antonio", "Phoenix", "Memphis", "Cincinnati",
          "St. Louis", "Pittsburgh", "Salt Lake City"]   # NCL's "Balitmore" and "Cincinatti" are spelled correctly here
rng = np.random.default_rng(10)
n = len(cities)
data1 = rng.uniform(5, 75, n)
data2 = data1 + rng.uniform(5, 30, n)
y = np.arange(1, n + 1)

# %% [markdown]
# ## Tiers
# The question that needs a table: which cities have the biggest gap between the two series?

# %%
gap_np = data2 - data1
top_np = np.array(cities)[np.argsort(gap_np)[::-1][:3]]
df_pd = pd.DataFrame({"city": cities, "d1": data1, "d2": data2}).assign(gap=lambda d: d.d2 - d.d1)
df_pl = pl.DataFrame({"city": cities, "d1": data1, "d2": data2}).with_columns(gap=pl.col("d2") - pl.col("d1"))
assert list(df_pd.nlargest(3, "gap")["city"]) == list(df_pl.sort("gap", descending=True).head(3)["city"]) == list(top_np)
print("largest gaps:", list(top_np))

# %% [markdown]
# ## Plot 1: NCL look
# The long outlined bars are `data2`; red bars of `data2` sit under blue bars of `data1`, so only the extra length shows red.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(4.5, 10))
    ax.barh(y, data2, height=0.6, fill=False, edgecolor="black")
    ax.barh(y, data2, height=0.6, color="red")
    ax.barh(y, data1, height=0.6, color="blue")
    ax.set(xlim=(0, data2.max() * 1.1), ylim=(0, n + 1))
    ax.set_yticks(y, cities, fontsize=8)
    ax.tick_params(axis="y", length=0, which="both")
    ax.tick_params(axis="x", top=False)
    ax.xaxis.grid(True, ls=(0, (4, 4)), color="0.5")
    ax.set_axisbelow(True)   # y = 1 (Dallas) is at the bottom, as in NCL
    fig.savefig(FIG / "bar_10_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Sort the cities** by the larger value; an alphabet or arbitrary order hides the ranking.
# - **A dumbbell (lollipop) chart** for the pair: a dot for each value and a line for the gap, which is the thing being compared.
#   The bars' length wrongly suggests that the red part is a stacked quantity.
# - Light grid only where it helps, no frame.

# %%
order = np.argsort(data2)
fig, ax = plt.subplots(figsize=(5, 7), layout="constrained")
yy = np.arange(n)
ax.hlines(yy, data1[order], data2[order], color="0.75", lw=2)
ax.plot(data1[order], yy, "o", color="#0072B2", label="data1")
ax.plot(data2[order], yy, "o", color="#D55E00", label="data2")
ax.set_yticks(yy, np.array(cities)[order], fontsize=8)
ax.xaxis.grid(True, color="0.92")
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Two made-up series by city", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL overlays three plots to get the layering (`overlay`); matplotlib just draws in order, later calls on top.
# - `tmYLMode = "Explicit"` + labels → `set_yticks(positions, labels)`.
