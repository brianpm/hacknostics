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
# # scatter_1: a basic scatter plot
#
# Python version of NCL's [`scatter_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_1.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Plotting a 1-D array against its index with markers only (`gsn_csm_y`, `xyMarkLineMode = "Markers"`)
#
# The data are 50 draws from a chi-square distribution with 2 degrees of freedom (`random_chi`). NCL's generator and
# seeds cannot be reproduced, so the numbers differ; the distribution does not. Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Tiers
# The "tabular" tiers hold the index and the value together, which is what you want when the next step is a
# filter or a group-by.

# %%
rng = np.random.default_rng(36484749)
t_np = rng.chisquare(2.0, 50)

df_pd = pd.DataFrame({"i": np.arange(50), "t": t_np})
df_pl = pl.DataFrame({"i": np.arange(50), "t": t_np})
big = df_pd[df_pd.t > 4]
big_pl = df_pl.filter(pl.col("t") > 4)
assert len(big) == len(big_pl) == (t_np > 4).sum()
print(f"mean {t_np.mean():.2f} (expected 2), {len(big)} values above 4")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(df_pd["i"], df_pd["t"], "o", color="navy", ms=6)
    ax.set_xlim(-2.5, 51.5)
    ncl_titles(ax, main="Scatter Plot")
    fig.savefig(FIG / "scatter_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Smaller, slightly transparent markers** so overlapping points stay visible, and **no frame**.
# - The expected mean (2) is a reference line; for a skewed distribution like chi-square, that shows at a glance why
#   most points are low and a few are far above.
# - Labelled axes: "draw number" and "value".

# %%
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.axhline(2, color="0.6", lw=0.8, ls="--")
ax.text(49.5, 2.15, "expected mean", ha="right", color="0.4", fontsize=8)
ax.plot(df_pd["i"], df_pd["t"], "o", color="#0072B2", ms=4, alpha=0.8, mec="none")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="draw number", ylabel="value", ylim=(0, None))
ax.set_title("50 draws from chi-square, 2 dof", loc="left", fontweight="bold")
fig.savefig(FIG / "scatter_1_better.png", dpi=150)

# %% [markdown]
# ## Plotly

# %%
import plotly.graph_objects as go

fig_px = go.Figure(go.Scatter(x=df_pl["i"], y=df_pl["t"], mode="markers", marker=dict(color="#0072B2", size=7, opacity=0.8)))
fig_px.update_layout(title="50 draws from chi-square, 2 dof", template="simple_white", xaxis_title="draw number", yaxis_title="value")
fig_px.write_html(FIG / "scatter_1_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_y` plots against the index; in matplotlib pass `np.arange(n)` yourself (or `ax.plot(t, "o")`, which also uses the index).
# - `random_chi(df, n)` → `rng.chisquare(df, n)` with a `numpy.random.Generator`.
