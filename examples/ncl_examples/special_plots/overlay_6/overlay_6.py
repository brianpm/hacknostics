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
# # overlay_6: pressure, streamlines and temperature-coloured vectors on one map
#
# Python version of NCL's [`overlay_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_6.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying filled contours (sea-level pressure), streamlines (500 hPa wind) and filled vectors coloured by a scalar (surface wind coloured by temperature) on a map
# - Using the palette resources (`cnFillPalette`, `vcLevelPalette`) to give the contours and the vectors their own colour tables
# - A Lambert equal-area map with filled land and ocean, outlines drawn last (`mpOutlineDrawOrder = "PostDraw"`)
#
# The January 1996 US East Coast blizzard: six files (`Ustorm.cdf`, `Vstorm.cdf`, `Pstorm.cdf`, `Tstorm.cdf`, `U500storm.cdf`, `V500storm.cdf`)
# on a 1.25° x 2.5° grid over North America, 64 six-hourly steps from 1996-01-05 00Z. The first step is plotted. NCL converts pressure to hPa
# and temperature to °F. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

first = lambda f, v: open_dataset(f)[v].isel(timestep=0)
p = first("Pstorm.cdf", "p") / 100.0                              # Pa → hPa
t = (first("Tstorm.cdf", "t") - 273.15) * 9.0 / 5.0 + 32.0        # K → °F
u, v = first("Ustorm.cdf", "u"), first("Vstorm.cdf", "v")
u5, v5 = first("U500storm.cdf", "u"), first("V500storm.cdf", "v")
reftime = open_dataset("Vstorm.cdf")["reftime"].values.item().decode()
print("reference time:", reftime, "| grid", p.shape, "| missing points:", int(p.isnull().sum()))

# %% [markdown]
# ## Tiers
# Two questions: the area-mean sea-level pressure and temperature of the domain, and where the lowest pressure is. At this first step
# (5 January) the blizzard has not formed yet; the deepest low is a separate system off Newfoundland.

# %%
for name, a in (("SLP (hPa)", p), ("T (°F)", t)):
    ux_, xr_, np_ = area_mean_tiers(a)
    np.testing.assert_allclose(xr_, np_, rtol=1e-9)
    np.testing.assert_allclose(ux_, xr_, rtol=2e-3)
    print(f"{name}: UXarray {ux_:.2f}, xarray {xr_:.2f}, numpy {np_:.2f}")
lat_xr, lon_xr = p.stack(pt=("lat", "lon")).idxmin("pt").item()          # xarray
j, i = np.unravel_index(np.nanargmin(p.values), p.shape)                   # numpy (the file has missing points)
assert (lat_xr, lon_xr) == (p.lat.values[j], p.lon.values[i])
print(f"lowest pressure {float(p.min()):.1f} hPa at {p.lat.values[j]:.2f}N, {-p.lon.values[i]:.1f}W")

# %% [markdown]
# ## Plot 1: NCL look
# Every other grid point for the pressure and the surface vectors (`::2`); vectors are filled arrows coloured by temperature (`amwg_blueyellowred`,
# -20 to 100 °F by 10), streamlines are the 500 hPa wind in black, sea-level pressure is `StepSeq25` (980 to 1040 hPa by 5).

# %%
proj = ccrs.LambertAzimuthalEqualArea(central_longitude=-100, central_latitude=40)
EXT = [-128, -58, 18, 65]
lev_p = np.arange(980, 1041, 5)
lev_t = np.arange(-20, 101, 10)
cols_p = ncl_palette(np.asarray(cmaps.StepSeq25.colors), len(lev_p) + 1)
cols_t = ncl_palette(np.asarray(cmaps.amwg_blueyellowred.colors), len(lev_t) + 1)
norm_t = mpl.colors.BoundaryNorm(np.concatenate([[-1e3], lev_t, [1e3]]), len(cols_t))
cmap_t = mpl.colors.ListedColormap(cols_t)
s2 = dict(lat=slice(None, None, 2), lon=slice(None, None, 2))
with ncl_style():
    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_axes([0.05, 0.2, 0.78, 0.7], projection=proj)
    ax.set_extent(EXT, PC)
    ax.add_feature(cfeature.OCEAN, facecolor="#b0e2ff", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="gray", zorder=0)
    ps = p.isel(**s2)
    cf = ax.contourf(ps.lon, ps.lat, ps, levels=lev_p, colors=cols_p, extend="both", transform=PC, zorder=1)
    ax.streamplot(u5.lon.values, u5.lat.values, u5.values, v5.values, color="black", linewidth=0.8, density=1.4, arrowsize=0.8,
                  transform=PC, zorder=2)
    us, vs, ts = u.isel(**s2), v.isel(**s2), t.isel(**s2)
    q = ax.quiver(us.lon.values, us.lat.values, us.values, vs.values, ts.values, cmap=cmap_t, norm=norm_t, transform=PC,
                  scale=20 / 0.045 * 0.78 * 10 / 10, scale_units="width", width=0.004, headwidth=3, edgecolor="black", linewidth=0.3, zorder=3)
    ax.quiverkey(q, 0.93, 1.03, 20, "20", labelpos="E", coordinates="axes")
    ax.add_feature(cfeature.COASTLINE, lw=0.8, zorder=4)
    ax.add_feature(cfeature.BORDERS, lw=0.6, zorder=4)
    ax.set_title(f"January 1996 Snow Storm\n{reftime} + 0", fontsize=15)
    fig.colorbar(cf, cax=fig.add_axes([0.87, 0.25, 0.025, 0.6]), drawedges=True).set_label("Sea Level Pressure", labelpad=-60)
    sm = mpl.cm.ScalarMappable(norm=norm_t, cmap=cmap_t)
    cb = fig.colorbar(sm, cax=fig.add_axes([0.12, 0.12, 0.64, 0.03]), orientation="horizontal", drawedges=True, ticks=lev_t)
    cb.ax.set_title("Surface Temperature", fontsize=12)
    fig.savefig(FIG / "overlay_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Two levels, two panels.** Surface fields (pressure, temperature, wind) on the left, the 500 hPa flow on the right. NCL's map stacks four layers
#   from two levels; the black 500 hPa streamlines cross the surface arrows and read as if they were surface flow.
# - **Pressure as labelled isobars** over a temperature fill. Isobars and wind together show the circulation; the cold air behind the storm is
#   the colour. Colouring each arrow by temperature (NCL) makes 300 small patches of colour that the eye cannot integrate.
# - **500 hPa streamlines coloured by wind speed**, so the jet stands out. The lowest pressure in the domain (from the tiers) is marked in both panels.
# - °C rather than °F for a scientific audience (the NCL script converts to °F).

# %%
tc = (t - 32) * 5 / 9
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), subplot_kw=dict(projection=proj), layout="constrained")
for ax in axs:
    ax.set_extent([-125, -62, 22, 60], PC)
    ax.add_feature(cfeature.LAND, facecolor="0.93", zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.6, color="0.3", zorder=4)
    ax.add_feature(cfeature.BORDERS, lw=0.4, color="0.4", zorder=4)
    ax.add_feature(cfeature.STATES, lw=0.25, edgecolor="0.6", zorder=4)
    ax.plot(p.lon.values[i], p.lat.values[j], marker="x", color="black", ms=10, mew=2.5, transform=PC, zorder=6)
ax = axs[0]
cf = ax.contourf(tc.lon, tc.lat, tc, levels=np.arange(-30, 31, 5), cmap="RdBu_r", extend="both", transform=PC, zorder=1)
cs = ax.contour(p.lon, p.lat, p, levels=np.arange(980, 1045, 4), colors="black", linewidths=0.8, transform=PC, zorder=3)
ax.clabel(cs, fmt="%d", fontsize=7)
s3 = dict(lat=slice(None, None, 2), lon=slice(None, None, 2))
ax.quiver(u.isel(**s3).lon.values, u.isel(**s3).lat.values, u.isel(**s3).values, v.isel(**s3).values, transform=PC, color="0.15",
          scale=400, width=0.0025, zorder=5)
fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, label="Surface temperature (°C)")
ax.set_title("Surface: temperature, isobars (hPa), wind", loc="left", fontweight="bold", fontsize=11)
ax = axs[1]
spd = np.hypot(u5, v5)
sp = ax.streamplot(u5.lon.values, u5.lat.values, u5.values, v5.values, color=spd.values, cmap="viridis", norm=mpl.colors.Normalize(0, 60),
                   linewidth=1.1, density=1.6, arrowsize=0.9, transform=PC, zorder=2)
fig.colorbar(sp.lines, ax=ax, orientation="horizontal", shrink=0.8, label="500 hPa wind speed (m/s)", extend="max")
ax.set_title("500 hPa: streamlines coloured by speed", loc="left", fontweight="bold", fontsize=11)
fig.suptitle(f"January 1996 snowstorm data, first step: {reftime} UTC  (x: lowest pressure)", fontweight="bold")
fig.savefig(FIG / "overlay_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_csm_vector_scalar` with `vcMonoFillArrowFillColor = False` → `quiver(x, y, u, v, C, cmap=..., norm=...)`; `vcRefMagnitudeF`/`vcRefLengthF`
#   (20 m/s drawn 0.045 of the plot width) → `scale` with `scale_units="width"`, plus `quiverkey`.
# - `gsn_csm_streamline` → `streamplot`; NCL's streamline density and arrow spacing differ, so the lines are not in the same places.
# - `LambertEqualArea` → `ccrs.LambertAzimuthalEqualArea`; `mpLimitMode = "LatLon"` → `set_extent`. Three `overlay` calls → drawing into one axes.
