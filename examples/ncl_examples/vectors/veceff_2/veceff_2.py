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
# # veceff_2: line arrows with uniformly sized heads
#
# Python version of NCL's [`veceff_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/veceff_2.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Setting the minimum and maximum arrow head size to the same value (`vcLineArrowHeadMinSizeF = vcLineArrowHeadMaxSizeF = 0.01`) so every head is the same size
# - A reference magnitude of 20 (arrows about 70 % of the length they would have with the data maximum as reference)
# - Colouring by magnitude with the `temp1` table
#
# Same synthetic field as `veceff_1`. Line arrows are drawn by `hackn.vectors.line_arrows`.

# %%
import warnings
from pathlib import Path

import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.ncl_style import ncl_style, ncl_titles
from hackn.vectors import line_arrows

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# NCL: V = 10 cos(2 pi j / M) along x (M = 30 columns); U = 10 cos(2 pi i / N) along y (N = 25 rows); the grid has no coordinates, so x and y are the indices
M, N = 30, 25
x, y = np.arange(M), np.arange(N)
V = xr.DataArray(10.0 * np.cos(2 * np.pi / M * x)[None, :].repeat(N, 0), dims=("y", "x"), coords=dict(y=y, x=x))
U = xr.DataArray(10.0 * np.cos(2 * np.pi / N * y)[:, None].repeat(M, 1), dims=("y", "x"), coords=dict(y=y, x=x))
speed = np.hypot(U, V)
print(f"U, V are {U.shape}; speed {float(speed.min()):.2f} to {float(speed.max()):.2f}")

# %% [markdown]
# ## Tiers
# The field is a toy on an index grid (no latitudes or longitudes), so there is no spherical mesh and **no UXarray tier**. xarray and numpy compute the same thing: the vorticity
# dV/dx - dU/dy by centred differences, compared with the analytic answer. U depends only on y and V only on x, so the divergence is exactly zero, which is a second check.

# %%
vort_xr = V.differentiate("x") - U.differentiate("y")
div_xr = U.differentiate("x") + V.differentiate("y")
vort_np = np.gradient(V.values, axis=1) - np.gradient(U.values, axis=0)
np.testing.assert_allclose(vort_xr.values, vort_np)
analytic = -10 * (2 * np.pi / M) * np.sin(2 * np.pi / M * x)[None, :] + 10 * (2 * np.pi / N) * np.sin(2 * np.pi / N * y)[:, None]
inner = (slice(1, -1), slice(1, -1))                                                 # the edges use one-sided differences
err = np.abs(vort_xr.values - analytic)[inner].max()
assert err < 0.02 * np.abs(analytic).max()                                           # centred difference of a sampled cosine: sin(h)/h, about 0.7 %
assert np.abs(div_xr.values).max() < 1e-12
print(f"vorticity: interior max |centred difference - analytic| = {err:.3f} (analytic range +-{np.abs(analytic).max():.2f}); divergence max {np.abs(div_xr.values).max():.1e}")

# %% [markdown]
# ## Plot 1: NCL look
# With a reference magnitude of 20 the longest arrow (magnitude 14.1) is 0.71 of the reference length; heads are all 0.01 of the plot width, which is
# about 0.3 of one grid step, set equal for every arrow with `head_min = head_max`.

# %%
levels = np.linspace(float(speed.min()), float(speed.max()), 14)
cmap = mcolors.ListedColormap(np.asarray(cmaps.temp1.colors)[np.round(np.linspace(0, 60, 14)).astype(int)])
norm = mcolors.BoundaryNorm(levels, cmap.N)
X, Y = np.meshgrid(x, y)
ref_len = 0.0331 * (M - 1) * 1.25
with ncl_style():
    fig, ax = plt.subplots(figsize=(7.5, 6.2), layout="constrained")
    lc = line_arrows(ax, X, Y, U.values, V.values, 20.0, ref_len, min_frac=0.3, head_min=0.3, head_max=0.3, array=speed.values, cmap=cmap, norm=norm, lw=1.0)
    ax.set_xlim(-0.8, M - 0.2); ax.set_ylim(-0.8, N - 0.2); ax.set_aspect("equal")
    ncl_titles(ax, main="Uniformly-sized Arrow Heads")
    fig.colorbar(lc, ax=ax, shrink=0.8, pad=0.03, ticks=levels[::3], format="%.1f")
    fig.savefig(FIG / "veceff_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Uniform heads are right for direction, wrong for magnitude**: with all heads one size, a short arrow is mostly head, so its length no longer reads as speed. Showing direction with unit-length arrows and putting the speed in the colour avoids the conflict.
# - **A sequential colour map** and a labelled colour bar, as in `veceff_1`.

# %%
fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
lc = line_arrows(ax, X, Y, (U / speed).values, (V / speed).values, 1.0, 0.85, head_min=0.3, head_max=0.3, array=speed.values, cmap="viridis", lw=1.6)
ax.set_xlim(-0.8, M - 0.2); ax.set_ylim(-0.8, N - 0.2); ax.set_aspect("equal")
ax.set_xlabel("x index"); ax.set_ylabel("y index")
fig.colorbar(lc, ax=ax, shrink=0.8, label="Speed (arbitrary units)")
ax.set_title("Direction as arrows, speed as colour", loc="left", fontweight="bold")
fig.savefig(FIG / "veceff_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `vcLineArrowHeadMinSizeF`/`MaxSizeF` are fractions of the plot width; here `head_min`/`head_max` are in grid units, converted by eye (0.01 of the width is about 0.3 grid steps).
# - The head angle and the number of colour bins are choices of this translation, not read from NCL.
