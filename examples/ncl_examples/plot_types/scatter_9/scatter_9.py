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
# # scatter_9: least-squares polynomial fit
#
# Python version of NCL's [`scatter_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_9.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Fitting a cubic with `lspoly`, drawing the data as markers and the fit as a line
#
# 20 random values on 1..10. Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
nx = 20
x = np.arange(1, nx + 1)
y = rng.uniform(1, 10, nx)

# %% [markdown]
# ## Tiers
# NCL `lspoly(x, y, 1, 4)` = a degree-3 polynomial with all weights 1. `np.polynomial.polynomial.polyfit` is the same
# fit (lowest power first, like NCL's `c(0)..c(3)`). pandas and polars have no polynomial fit of their own: they hold the data,
# and the fit still comes from numpy.
#
# NCL's script then evaluates the polynomial at `y(0,:)` (the y values), not at `x`, so its second curve is not the
# fit at the data's own positions. The sensible version, which this notebook draws, evaluates it at `x`.

# %%
c = np.polynomial.polynomial.polyfit(x, y, 3)
fit_np = np.polynomial.polynomial.polyval(x, c)

df_pd = pd.DataFrame({"x": x, "y": y})
fit_pd = np.polynomial.polynomial.polyval(df_pd["x"], np.polynomial.polynomial.polyfit(df_pd["x"], df_pd["y"], 3))
df_pl = pl.DataFrame({"x": x, "y": y}).with_columns(fit=pl.Series(fit_np))
np.testing.assert_allclose(fit_pd, fit_np)
np.testing.assert_allclose(np.polyfit(x, y, 3)[::-1], c, rtol=1e-6, atol=1e-8)   # np.polyfit orders highest power first
print("coefficients (c0..c3):", c.round(4))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(x, y, "o", color="purple", ms=5)
    ax.plot(x, fit_np, color="mediumorchid", lw=3)
    ncl_titles(ax, main="least-squares polynomial fit (lspoly)")
    fig.savefig(FIG / "scatter_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Evaluate the fit on a fine grid** so the curve is smooth, not a polyline through 20 points.
# - Thin line, data in a stronger colour, and the polynomial degree stated: a cubic through 20 random numbers is
#   not a model of anything, and the title says so.

# %%
xf = np.linspace(x.min(), x.max(), 200)
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
ax.plot(xf, np.polynomial.polynomial.polyval(xf, c), color="0.5", lw=1.5, label="cubic fit")
ax.plot(x, y, "o", color="#0072B2", ms=5, label="data")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="x", ylabel="y")
ax.set_title("A cubic fitted to 20 random values (no real signal)", loc="left", fontweight="bold")
fig.savefig(FIG / "scatter_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `lspoly(x, y, weights, n)` → `np.polynomial.polynomial.polyfit(x, y, n-1, w=...)`. NCL's last argument is the number of *terms* (degree + 1).
# - `random_uniform(1, 10, n)` → `rng.uniform(1, 10, n)`; NCL's random stream cannot be reproduced.
