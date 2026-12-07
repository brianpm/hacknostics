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
# # overlay_8: scatter markers overlaid on filled contours
#
# Python version of NCL's [`overlay_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_8.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying an XY plot (markers only) on a contour plot with `overlay`
# - Generating a bullseye pattern for contours
# - A vertical labelbar (`lbOrientation`)
#
# **The data are synthetic.** NCL's `random_uniform` cannot be reproduced, so a seeded numpy generator stands in.
# The figures look alike in kind, but the numbers are not NCL's.
# A 25 x 25 bullseye `T = 100 - 8 sqrt(x² + y²)` on an index grid (x, y from -12 to 12) and 50 random points. Index grids have no UXarray
# tier. Tiers: xarray → numpy → scipy.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

M = 25
s = np.arange(-(M // 2), M // 2 + 1)
T = xr.DataArray(100.0 - np.sqrt(64 * (s[:, None] ** 2 + s[None, :] ** 2)), dims=("y", "x"),
                 coords={"y": s.astype(float), "x": s.astype(float)}, name="T")
rng = np.random.default_rng(8)
px = rng.uniform(s.min(), s.max(), 50)
py = rng.uniform(s.min(), s.max(), 50)

# %% [markdown]
# ## Tiers
# The value of `T` under each marker, by bilinear interpolation. With the formula known, the exact value can be compared too: bilinear
# interpolation of a cone is a little low near the centre.

# %%
t_xr = T.interp(x=xr.DataArray(px, dims="p"), y=xr.DataArray(py, dims="p")).values               # xarray
t_sp = RegularGridInterpolator((T.y.values, T.x.values), T.values)(np.column_stack([py, px]))      # scipy
ix = np.clip(np.floor(px - s[0]).astype(int), 0, M - 2)                                            # numpy: by hand
iy = np.clip(np.floor(py - s[0]).astype(int), 0, M - 2)
fx, fy = px - s[ix], py - s[iy]
v = T.values
t_np = (v[iy, ix] * (1 - fx) * (1 - fy) + v[iy, ix + 1] * fx * (1 - fy) + v[iy + 1, ix] * (1 - fx) * fy + v[iy + 1, ix + 1] * fx * fy)
np.testing.assert_allclose(t_xr, t_sp, rtol=1e-12)
np.testing.assert_allclose(t_np, t_sp, rtol=1e-12)
exact = 100 - 8 * np.hypot(px, py)
print(f"mean T under markers {t_np.mean():.2f}; largest interpolation error {np.abs(t_np - exact).max():.2f}")

# %% [markdown]
# ## Plot 1: NCL look
# NCL's default levels for this field (about 0 to 90 by 10) and the default colour table, a vertical labelbar on the right.

# %%
import cmaps
levels = np.arange(0, 91, 10)
cols = ncl_palette(np.asarray(cmaps.ncl_default.colors), len(levels) + 1)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cf = ax.contourf(T.x, T.y, T, levels=levels, colors=cols, extend="both")
    ax.plot(px, py, "o", color="black", ms=6)
    ax.set_aspect("equal")
    fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.9, drawedges=True)
    ncl_titles(ax, main="Overlaying an XY plot on a contour plot")
    fig.savefig(FIG / "overlay_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **White markers with a dark edge**, readable on every colour. (Colouring them by the value under them would only repeat the background.)
# - **A sequential colour map** for a field that rises to a single peak; NCL's rainbow puts its brightest bands (yellow, cyan) at arbitrary values.
# - Labelled contour lines carry the values, so the colour bar is optional; it is kept small.

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.6), layout="constrained")
cf = ax.contourf(T.x, T.y, T, levels=levels, cmap="viridis", extend="both")
cs = ax.contour(T.x, T.y, T, levels=levels[1:-1], colors="white", linewidths=0.6, alpha=0.7)
ax.clabel(cs, fmt="%d", fontsize=8)
ax.scatter(px, py, s=36, c="white", edgecolors="black", linewidths=1, zorder=3, label="sample points")
ax.set_aspect("equal")
ax.set(xlabel="x", ylabel="y")
ax.legend(loc="upper right", framealpha=0.9)
fig.colorbar(cf, ax=ax, shrink=0.6, label="T")
ax.set_title("50 sample points on a bullseye field", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(plot_contour, plot_xy)` → `ax.plot` (or `ax.scatter`) on the axes that holds `contourf`.
# - `xyMarkLineMode = "Markers"`, `xyMarker = 16` → `"o"` marker style with no line.
# - `conform_dims(..., ispan(-M/2, M/2, 1)^2, ...)` → numpy broadcasting `s[:, None]**2 + s[None, :]**2`.
