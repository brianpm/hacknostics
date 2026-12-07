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
# # bar_20: bar colours from RGB and RGBA arrays
#
# Python version of NCL's [`bar_20.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_20.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Colouring bars from arrays of RGB values, and from RGBA values with a different transparency per bar
#
# Five typed-in values. Tiers: numpy → pandas → polars (colours kept as columns).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
y = np.array([17., 16., 20., 21., 4.])
x = np.arange(5)
rgb = np.array([[0.972549, 0, 0], [0.533333, 0.25098, 0.12549], [0, 0, 0.972549], [0.972549, 0.470588, 0], [0.972549, 0, 0.972549]])
alpha = np.array([0.0, 0.3, 0.4, 0.5, 0.6])
rgba = np.column_stack([rgb, alpha])

# %% [markdown]
# ## Tiers
# matplotlib takes an (N, 3) or (N, 4) array as `color=` directly. The tables keep red/green/blue/alpha as columns and convert back to an array.

# %%
df_pd = pd.DataFrame(rgba, columns=list("rgba")).assign(x=x, y=y)
df_pl = pl.DataFrame({"x": x, "y": y, **{c: rgba[:, i] for i, c in enumerate("rgba")}})
np.testing.assert_array_equal(df_pd[list("rgba")].to_numpy(), rgba)
np.testing.assert_array_equal(df_pl.select(list("rgba")).to_numpy(), rgba)
print(rgba.shape)

# %% [markdown]
# ## Plot 1: NCL look
# Two panels: opaque RGB, then RGBA with the alpha of each bar written in a white box above it.

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, c, title in zip(axs, (rgb, rgba), ("RGB colors, no transparency", "RGB/A colors w/varying transparency")):
        ax.bar(x, y, width=0.8, color=c)
        ax.set(ylim=(0, np.ceil(y.max()) + 1))
        ax.set_title(title, fontsize=11)
    for xi, a in zip(x, alpha):
        axs[1].text(xi, 3, f"alpha\n{a:3.1f}", ha="center", va="center", fontsize=8, bbox=dict(fc="white", ec="black", lw=0.6))
    fig.suptitle("Coloring vertical bars with RGB & RGB/A values", fontweight="bold")
    fig.savefig(FIG / "bar_20_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Transparency encoding nothing is noise.** A bar with alpha 0 is invisible (the first bar disappears completely in the NCL plot), and the alpha values here have no relation to the data.
# - Use transparency to show an *uncertainty or a second variable*. For these five bars the alpha is replaced by a plain
#   colour and the value is written on the bar.

# %%
fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
ax.bar(x, y, width=0.7, color="#4C72B0")
for xi, yi in zip(x, y):
    ax.text(xi, yi + 0.3, f"{yi:g}", ha="center", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylim(0, 24)
ax.set_title("Five values", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_20_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnXYBarChartColors` as an N×3 or N×4 float array → `color=` as an (N, 3) or (N, 4) array. The fourth column is alpha (0 = clear), as in NCL.
# - `gsn_add_text` with `txBackgroundFillColor` → `ax.text(..., bbox=dict(fc="white"))`.
