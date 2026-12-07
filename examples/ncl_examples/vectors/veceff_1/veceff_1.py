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
# # veceff_1: line-drawn vectors: default, coloured by magnitude, thickened
#
# Python version of NCL's [`veceff_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/veceff_1.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Plotting vectors with `gsn_csm_vector` on a plain (non-map) grid
# - Colouring line arrows by magnitude (`vcMonoLineArrowColor = False`, `vcLevelPalette = "temp1"`), a minimum arrow length (`vcMinFracLengthF`) and thicker lines
#
# The field is built in the script: `V = 10 cos(2 pi j / 30)` along x and `U = 10 cos(2 pi i / 25)` along y, on a 25 x 30 index grid.
# NCL's line arrows are drawn by `hackn.vectors.line_arrows` (matplotlib's `quiver` only draws filled arrows).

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
# ## Plot 1: NCL look (three panels: no resources, coloured by magnitude, thickened)
# NCL's reference magnitude defaults to the largest vector (here 14.1) and the reference length to about one grid spacing. `vcRefLengthF = 0.0331` is a fraction of the plot width, i.e. about one grid step.
# Vectors shorter than `vcMinFracLengthF = 0.3` of the reference length are drawn at that length, so even the weakest ones have a visible direction.

# %%
ref_mag = float(speed.max())
levels = np.linspace(float(speed.min()), float(speed.max()), 14)
cmap = mcolors.ListedColormap(np.asarray(cmaps.temp1.colors)[np.round(np.linspace(0, 60, 14)).astype(int)])
norm = mcolors.BoundaryNorm(levels, cmap.N)
X, Y = np.meshgrid(x, y)
with ncl_style():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    for ax, (title, kw) in zip(axs, [("No resources set", dict(color="black", lw=1.0)),
                                      ("Line-Drawn Vectors (colored by magnitude)", dict(array=speed.values, cmap=cmap, norm=norm, lw=1.0)),
                                      ("Thickened Vectors", dict(array=speed.values, cmap=cmap, norm=norm, lw=2.5))]):
        mf = 0.0 if title == "No resources set" else 0.3
        lc = line_arrows(ax, X, Y, U.values, V.values, ref_mag, 0.0331 * (M - 1) * 1.25, min_frac=mf, **kw)
        ax.set_xlim(-0.8, M - 0.2); ax.set_ylim(-0.8, N - 0.2); ax.set_aspect("equal")
        ncl_titles(ax, main=title)
    fig.colorbar(lc, ax=axs[1:], shrink=0.7, pad=0.02, ticks=levels[::3], format="%.1f")
    fig.savefig(FIG / "veceff_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One arrow length scale, speed as colour.** Here the field is two crossing cosines, and its structure is the *pattern of direction*; the lengths add little. Arrows of equal length coloured by speed show the cells of the pattern clearly, with the magnitude still in the colour.
# - **A sequential colour map (`viridis`)** instead of `temp1`, a rainbow-like table whose hues have no natural order and which does not survive greyscale printing.
# - A colour bar with a label, and the axes labelled as indices (the data have no coordinates).

# %%
fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
unit_u, unit_v = (U / speed).values, (V / speed).values
lc = line_arrows(ax, X, Y, unit_u, unit_v, 1.0, 0.85, head_min=0.3, head_max=0.3, array=speed.values, cmap="viridis", lw=1.6)
ax.set_xlim(-0.8, M - 0.2); ax.set_ylim(-0.8, N - 0.2); ax.set_aspect("equal")
ax.set_xlabel("x index"); ax.set_ylabel("y index")
fig.colorbar(lc, ax=ax, shrink=0.8, label="Speed (arbitrary units)")
ax.set_title("Direction as arrows, speed as colour", loc="left", fontweight="bold")
fig.savefig(FIG / "veceff_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `onedtond` + `transpose` → `np.cos(...)[None, :].repeat(...)` along the right axis.
# - `gsn_csm_vector` on a plain grid: x and y are the indices because the arrays have no coordinate variables.
# - `vcLevelPalette = "temp1"` colours arrows by discrete magnitude bins; here 14 bins from the 61-colour `temp1` table. The exact number of bins NCL chooses was not checked.
# - The arrow head angle (22 degrees) and the head size range are chosen by eye; NCL's `vcLineArrowHead*` fractions are not reproduced exactly.
# - NCL's `PI = 3.14159` is used in the original; `np.pi` here, a difference of 3e-6 relative.
