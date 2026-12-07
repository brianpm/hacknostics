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
# # bar_19: bars of the same width in different panels
#
# Python version of NCL's [`bar_19.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_19.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Three bar charts with 5, 8 and 10 bars in one row of panels, first with the default bar width in data units, then
#   rescaled so every bar is the same physical width
# - Cycling five colours through the bars
#
# Random values in -5..5 (numpy's generator, not NCL's). Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(19)
ns = [5, 8, 10]
ys = [rng.uniform(-5, 5, n) for n in ns]
xs = [np.arange(1, n + 1) for n in ns]
colors = ["blue", "lawngreen", "papayawhip", "orange", "brown"]

# %% [markdown]
# ## Tiers
# A "long" table (one row per bar, with its panel) is the form pandas and polars like.

# %%
rows = [(p, xi, yi) for p, (x, y) in enumerate(zip(xs, ys)) for xi, yi in zip(x, y)]
df_pd = pd.DataFrame(rows, columns=["panel", "x", "y"])
df_pl = pl.DataFrame(rows, schema=["panel", "x", "y"], orient="row")
np.testing.assert_allclose(df_pd.groupby("panel")["y"].mean().to_numpy(), [y.mean() for y in ys])
np.testing.assert_allclose(df_pl.group_by("panel", maintain_order=True).agg(pl.col("y").mean())["y"].to_numpy(), [y.mean() for y in ys])
print("bars per panel:", df_pd.groupby("panel").size().tolist())

# %% [markdown]
# ## Plot 1: NCL look
# Frame 1 uses the default width (one x unit). In frame 2 each panel's bar width is `min_width / width_i`, with `width_i = 1/n_i`, which
# makes all bars the same width on the page: the panel with the most bars (10) sets the width, and the others get narrower bars in data units.

# %%
def panel(title, same):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), layout="constrained")
    mw = min(1 / n for n in ns)
    for ax, x, y, n in zip(axs, xs, ys, ns):
        w = mw / (1 / n) if same else 1.0
        ax.bar(x, y, width=w, color=[colors[i % 5] for i in range(n)], edgecolor="black", lw=0.6)
        ax.set(ylim=(-5, 5), xlim=(0, n + 1))
        ax.axhline(0, color="black", lw=0.8)
    fig.suptitle(title)
    return fig

with ncl_style():
    panel("Multi-colored bars, different widths", False).savefig(FIG / "bar_19_ncl_a.png")
    panel("Multi-colored bars, same width", True).savefig(FIG / "bar_19_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One axes, not three panels,** with the groups side by side: the equal width comes for free, and all the bars share one axis.
# - **Colour for the sign**, not for the bar's position; cycling five colours through bars means nothing.

# %%
fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
off = 0
ticks = []
for k, (n, y) in enumerate(zip(ns, ys)):
    pos = off + np.arange(n)
    ax.bar(pos, y, width=0.8, color=np.where(y >= 0, "#0072B2", "#D55E00"))
    ticks.append(off + (n - 1) / 2)
    off += n + 1.5
ax.set_xticks(ticks, [f"group {k+1} (n={n})" for k, n in enumerate(ns)])
ax.axhline(0, color="0.3", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_title("Three groups on one axis", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_19_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's bar width is in data units, which is why bars in panels with different x ranges come out different on the page; matplotlib behaves the same.
# - `gsn_panel(wks, plots, (/1,3/))` + `gsnPanelMainString` → `plt.subplots(1, 3)` + `fig.suptitle`.
