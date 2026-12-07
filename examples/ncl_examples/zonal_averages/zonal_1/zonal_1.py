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
# # zonal_1: a zonal average line plot
#
# Python version of NCL's [`zonal_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/zonal_1.ncl)
# (gallery page: [Zonal Averages](https://www.ncl.ucar.edu/Applications/zonal.shtml)).
#
# **Concepts illustrated**
# - Averaging over longitude (`dim_avg`), then plotting the result against latitude
#
# Surface temperature `TS` from `83.nc` (a T42 grid). Tiers: UXarray → xarray → numpy.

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
from hackn.maps import map_with_zonal, match_height, ux_cells
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("83.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
lat = ds["lat"].values
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=lat)
def to_ux(a):
    return ux.UxDataArray(a.stack(n_face=("lat", "lon")).transpose(..., "n_face").values if "lat" in a.dims else a.values,
                          dims=[d for d in a.dims if d not in ("lat", "lon")] + ["n_face"], uxgrid=grid, name=a.name, attrs=a.attrs)
uts = to_ux(ts)

# %% [markdown]
# ## Tiers
# NCL's `dim_avg` over the rightmost dimension (longitude). UXarray's `zonal_mean(lat=...)` integrates the cells that cross each latitude circle:
# on an MPAS or HEALPix mesh that is the only way to get a zonal mean, on this regular grid it agrees with the plain longitude mean.

# %%
zave_ux = uts.zonal_mean(lat=lat).rename(latitudes="lat")      # UXarray
zave_xr = ts.mean("lon")                                       # xarray
zave_np = ts.values.mean(axis=-1)                              # numpy
np.testing.assert_allclose(zave_ux.values, zave_xr.values, atol=1e-3)
np.testing.assert_allclose(zave_xr.values, zave_np, rtol=1e-5)
print("zonal means agree; range", float(zave_np.min()), "to", float(zave_np.max()), ts.attrs.get("units"))

# %% [markdown]
# ## Plot 1: NCL look
# NCL plots the temperature on x and latitude on y, with no title.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(zave_np, lat, color="black")
    ax.yaxis.set_major_formatter(lat_formatter())
    fig.savefig(FIG / "zonal_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Latitude along the x axis**, as in a cross section or a time series: the reader follows the curve from pole to pole.
# - Units on the y label, the freezing point as a reference, and no frame.

# %%
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
ax.axhline(273.15, color="0.7", lw=0.8, ls="--")
ax.text(88, 273.15 + 0.8, "0 °C", ha="right", color="0.4", fontsize=8)
ax.plot(lat, zave_np, color="#0072B2", lw=1.8)
ax.xaxis.set_major_formatter(lat_formatter())
ax.set_xticks(np.arange(-90, 91, 30))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="Latitude", ylabel=f"{ts.attrs['long_name']} ({ts.attrs['units']})", xlim=(-90, 90))
ax.set_title("Zonal mean surface temperature", loc="left", fontweight="bold")
fig.savefig(FIG / "zonal_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `dim_avg(ts)` averages the *rightmost* dimension; xarray names it (`mean("lon")`), which is safer when a file's dimension order changes.
# - UXarray's `zonal_mean` takes the latitudes to evaluate on and returns a plain `DataArray` with a `latitudes` dimension.
