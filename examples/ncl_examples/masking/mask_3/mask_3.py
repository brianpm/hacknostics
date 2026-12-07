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
# # mask_3: keep only a range of the data
#
# Python version of NCL's [`mask_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mask_3.ncl)
# (gallery page: [Masking](https://www.ncl.ucar.edu/Applications/mask.shtml)).
#
# **Concepts illustrated**
# - Masking by the data's own value: `mask(ts, ts .ge. 279, True)` keeps only values of at least 279 K
# - Manual contour levels (219 to 310 by 3)
#
# Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.maps import ncl_contour_map, ux_cells
from hackn.ncl_style import ncl_style

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("atmos.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
palette = np.asarray(cmaps.BlAqGrYeOrRe.colors)[10:97]      # NCL: cmap(10:96,:)
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=ds["lat"].values)
uts = ux.UxDataArray(ts.stack(n_face=("lat", "lon")).values, dims=["n_face"], uxgrid=grid, name="TS", attrs=ts.attrs)

# %% [markdown]
# ## Tiers

# %%
thr = 279.0
ux_masked = uts.where(uts >= thr)                          # UXarray
xr_masked = ts.where(ts >= thr)                            # xarray
np_masked = np.where(ts.values >= thr, ts.values, np.nan)  # numpy
np.testing.assert_array_equal(xr_masked.values, np_masked)
np.testing.assert_array_equal(ux_masked.values, xr_masked.stack(n_face=("lat", "lon")).values)
print(f"{int(np.isfinite(np_masked).sum())} of {np_masked.size} cells kept")

# %% [markdown]
# ## Plot 1: NCL look
# Manual levels from 219 to 310 by 3, white land, every 4th labelbar label.

# %%
levels = np.arange(219, 311, 3)
with ncl_style():
    fig = ncl_contour_map(xr_masked, levels, palette, "Range Only", ts.attrs["long_name"], ts.attrs["units"],
                          label_stride=4, land="white")
    fig.savefig(FIG / "mask_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show what was masked.** Cells below the threshold are drawn in pale grey instead of left blank, so the reader sees
#   that they exist and where, rather than inferring "no data".
# - The threshold is marked on the colourbar, and the colour map is perceptually uniform.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
below = uts.where(uts < thr)
ux_cells(ax, below, "Greys", 0, 1000)          # a flat pale grey: 0..1000 K maps every value to the same light tone
pc = ux_cells(ax, ux_masked, "magma", thr, float(ts.max()))
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.2")
ax.spines["geo"].set_visible(False)
cb = fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, label="Surface temperature (K), cells ≥ 279 K")
ax.set_title("Cells at or above 279 K (grey: below)", loc="left", fontweight="bold")
fig.savefig(FIG / "mask_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `mask(x, cond, True)` → `x.where(cond)`; the result has NaN where NCL has the missing value.
# - NCL's `ManualLevels` (`cnMinLevelValF`, `cnMaxLevelValF`, `cnLevelSpacingF`) → `np.arange(min, max + step, step)`.
