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
# # overlay_14: a pressure–latitude section with vectors, line contours and the terrain
#
# Python version of NCL's [`overlay_14.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_14.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Coordinate subscripting (`{LON}`) to take a latitude–pressure section
# - Overlaying filled contours with vectors (`gsn_csm_pres_hgt_vector`), line contours (`gsn_csm_pres_hgt`) and an XY curve filled below (the terrain)
# - Curly vectors (`vcGlyphStyle = "CurlyVector"`) and semi-transparent fill (`cnFillOpacityF`)
#
# NCEP/NCAR reanalysis means for June–September 2016 (`mainprf.nc`, 2.5° grid over 50–130°E, 10–65°N, 12 levels), at 96°E through the
# Tibetan Plateau. The variable `air` is labelled "Air temperature" in K but holds **potential** temperature (287 to 430 K, increasing upward);
# NCL's title says so. Surface height `hgt` is turned into a surface pressure with the standard atmosphere,
# `p = 1013 (1 - 6.5 z / 288000)^5.255`. `omega` runs from −24 to 11.5 "Pa/s", far outside the file's own `actual_range` (−0.50 to 0.78) and
# far larger than a seasonal mean can be: like `air`, it was rescaled when the file was made, by an unknown factor. The arrows show relative
# vertical motion only. A section has no UXarray tier. Tiers: xarray → numpy.

# %%
import warnings
from pathlib import Path

import cmaps
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import pressure_axis
from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

LON = 96
ds = open_dataset("mainprf.nc", decode_times=False).isel(time=0).sel(lon=LON, method="nearest")   # NCL's {96} → nearest, 95°E
th, w, u = ds["air"], ds["omega"], ds["uwnd"]
g = ds["hgt"]
gp = 1013 * (1 - 6.5 / 288000 * g) ** 5.255                     # surface pressure (hPa) from surface height (m)
lat, lev = ds.lat.values, ds.level.values
print(f"section at {float(ds.lon):g}E; highest surface {float(g.max()):.0f} m = {float(gp.min()):.0f} hPa")

# %% [markdown]
# ## Tiers
# Reanalysis fields exist below the ground (they are extrapolated), and at 96°E much of the section is underground: the plateau surface is near
# 550 hPa. What share of the section's grid points are below the surface, and how strong is the vertical motion there compared with above it?

# %%
below_xr = ds.level > gp                                        # (level, lat): pressure greater than surface pressure
w_above_xr = float(abs(w).where(~below_xr).mean())
w_below_xr = float(abs(w).where(below_xr).mean())
below_np = lev[:, None] > (1013 * (1 - 6.5 / 288000 * g.values) ** 5.255)[None, :]
w_above_np, w_below_np = np.abs(w.values)[~below_np].mean(), np.abs(w.values)[below_np].mean()
np.testing.assert_array_equal(below_xr.transpose("level", "lat").values, below_np)
np.testing.assert_allclose([w_above_xr, w_below_xr], [w_above_np, w_below_np], rtol=1e-6)
print(f"{below_np.mean():.0%} of the points are underground; mean |omega| {w_above_np:.3f} Pa/s above ground, {w_below_np:.3f} below")

# %% [markdown]
# ## Plot 1: NCL look
# Potential temperature filled at 40% opacity (`MPL_rainbow`, 300 to 390 K by 10), blue curly vectors of (v, ω) with v set to zero, so all
# arrows are vertical, red zonal-wind contours, and the surface pressure as a green line with black below it. `vcMapDirection = True` maps
# the arrow direction through the reversed pressure axis, so positive ω (sinking, pressure increasing) points down the page.

# %%
lev_th = np.arange(300, 391, 10)
cols = ncl_palette(np.asarray(cmaps.MPL_rainbow.colors), len(lev_th) + 1)
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 7))
    cf = ax.contourf(lat, lev, th, levels=lev_th, colors=cols, alpha=0.4, extend="both")
    cs = ax.contour(lat, lev, u, levels=np.arange(-20, 31, 5), colors="red", linewidths=0.9)
    ax.clabel(cs, fmt="%g", fontsize=8)
    LAT, LEV = np.meshgrid(lat, lev)
    q = ax.quiver(LAT, LEV, np.zeros_like(w.values), -w.values, color="blue", scale=5 / 0.08, scale_units="width", width=0.004,
                  angles="uv")                                  # -w: the y axis runs from high to low pressure
    ax.quiverkey(q, 0.9, -0.1, 5, "5", labelpos="E", coordinates="axes", color="black")
    ax.plot(lat, gp, color="green", lw=3)
    ax.fill_between(lat, gp, 1000, color="black")
    pressure_axis(ax, lev)
    ax.set_ylabel("Pressure Levels (hPa)")
    ax.set_xlim(lat.min(), lat.max())
    ax.xaxis.set_major_formatter(lat_formatter())
    fig.suptitle(f"NCEP/NCAR Reanalysis Data June-September 2016 @ {LON}E", fontsize=15)
    ncl_titles(ax, left="Mean Potential Air Temperature", right=th.attrs.get("units", "K"))
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.12, drawedges=True)
    fig.savefig(FIG / "overlay_14_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Isentropes as lines, wind as colour.** Potential temperature is smooth and increases with height, so labelled lines carry it well; the
#   zonal wind, with an easterly jet in the south and the westerly jet north of the plateau, gets a diverging fill centred on zero.
# - **The terrain is named and drawn on top**, in an earth colour. Below it the reanalysis extrapolates: the tiers find one point in six
#   underground, with |ω| there twice the value above ground. Arrows are drawn only above the surface, and any average over the section has
#   to mask those points first.
# - **Fewer, lighter arrows**, every other latitude, with a key in the file's units, which are only relative (see the data note above).

# %%
from matplotlib.colors import TwoSlopeNorm
fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
cf = ax.contourf(lat, lev, u, levels=np.arange(-30, 31, 5), cmap="RdBu_r", norm=TwoSlopeNorm(0, -30, 30), extend="both")
cs = ax.contour(lat, lev, th, levels=np.arange(300, 431, 10), colors="0.15", linewidths=0.8)
ax.clabel(cs, fmt="%d K", fontsize=7)
ok = ~below_np
ok[:, 1::2] = False                                              # every other latitude
q = ax.quiver(LAT[ok], LEV[ok], np.zeros(ok.sum()), -w.values[ok], color="0.1", scale=120, width=0.0025, angles="uv", zorder=2)
ax.quiverkey(q, 0.80, 0.03, 5, "5 (file units, relative)", labelpos="E", coordinates="axes", labelcolor="white", color="white")
ax.fill_between(lat, gp, 1050, color="#8c6d46", zorder=3)
ax.text(33, 800, "Tibetan Plateau", color="white", ha="center", fontweight="bold", zorder=4)
pressure_axis(ax, [100, 1000])
ax.set_xlim(lat.min(), lat.max())
ax.xaxis.set_major_formatter(lat_formatter())
fig.colorbar(cf, ax=ax, label="Zonal wind (m/s)")
ax.set_title(f"June–September 2016, {float(ds.lon):g}°E: zonal wind, isentropes, vertical motion", loc="left", fontweight="bold", fontsize=11, pad=18)
fig.savefig(FIG / "overlay_14_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `a->air(nt,:,:,{LON})` → `.sel(lon=LON, method="nearest")`; NCL's `{}` picks the nearest coordinate too.
# - `gsn_csm_pres_hgt_vector` → `contourf` + `quiver` on a log-pressure axis (`hackn.contour.pressure_axis`). Matplotlib has no curly vectors;
#   with v = 0 they would be straight anyway.
# - `gsnBelowYRefLineColor` with `gsnYRefLine = (/100, 1000/)` → `fill_between(lat, gp, 1000)`.
# - `cnFillOpacityF = 0.4` → `alpha=0.4`.
