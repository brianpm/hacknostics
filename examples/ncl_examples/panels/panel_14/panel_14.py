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
# # panel_14: XY profiles and contour sections combined on one page
#
# Python version of NCL's [`panel_14.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_14.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Combining a two-panel contour panel with two hand-placed line plots (`gsn_panel` assumes all plots are the same size)
# - Adding a common labelbar to the paneled plots
# - Reversing the Y axis so depth increases downward
#
# Top: temperature against depth at (30N, 180E) and (30S, 180E). Bottom: latitude-depth sections of temperature at 270E and 200E.
# The NCAR ocean file `h_avg_Y0191_D000.00.nc` has depth `z_t` in cm. There is no UXarray tier: these are profiles and sections, not horizontal
# grids. Tiers: xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import nice_levels
from hackn.data import open_dataset
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("h_avg_Y0191_D000.00.nc", decode_times=False)
T = ds["T"].isel(time=0)
GUI = np.asarray(cmaps.gui_default.colors)
prof30 = T.sel(lat_t=30, lon_t=180, method="nearest")
prof30s = T.sel(lat_t=-30, lon_t=180, method="nearest")
print("profiles taken at", float(prof30.lat_t), float(prof30.lon_t), "and", float(prof30s.lat_t), float(prof30s.lon_t))
sec270 = T.sel(lon_t=270, method="nearest")
sec200 = T.sel(lon_t=200, method="nearest")
print("sections taken at", float(sec270.lon_t), "and", float(sec200.lon_t), "(270 and 180 are exactly between two columns 3.6 degrees apart)")

# %% [markdown]
# ## Tiers
# The profile at 30N has a mean temperature weighted by the thickness of each model layer (the spacing of the interfaces `z_w`), which is the
# natural vertical average. xarray does it with `.weighted`, numpy with `np.average`; the unweighted mean is shown for contrast.

# %%
dz = xr.DataArray(np.diff(ds["z_w"].values.astype("float64")), dims="z_t", coords={"z_t": ds["z_t"]})
m_xr = float(prof30.astype("float64").weighted(dz).mean())
ok = np.isfinite(prof30.values)
m_np = float(np.average(prof30.values[ok].astype("float64"), weights=dz.values[ok]))
np.testing.assert_allclose(m_xr, m_np, rtol=1e-12)
print(f"thickness-weighted mean T at 30N: {m_xr:.3f}   unweighted: {float(prof30.mean()):.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# NCL places the four plots by hand with `vpXF`/`vpYF` and sizes them with `vpWidthF`; here the same figure is made with `add_axes`.
# The depth axis is plain `z_t` in cm, as NCL draws it.

# %%
sections = [(sec270, f"{float(sec270.lon_t):.0f}E (nearest to 270E)"), (sec200, f"{float(sec200.lon_t):.0f}E (nearest to 200E)")]
lev = nice_levels(np.concatenate([s.values.ravel() for s, _ in sections]))
cols = ncl_palette(GUI[:-2], len(lev) + 1)
with ncl_style():
    fig = plt.figure(figsize=(9, 9))
    for k, (p, x0) in enumerate(((prof30, 0.12), (prof30s, 0.55))):
        ax = fig.add_axes([x0, 0.54, 0.36, 0.36])
        ax.plot(p.values, p.z_t.values, color="black", lw=1)
        ax.invert_yaxis()
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Potential Temperature")
        ax.tick_params(right=True, labeltop=True, top=True, labelbottom=False, labelleft=(k == 0))
        if k == 0:
            ax.set_ylabel("z_t")
    for k, ((s, name), x0, w) in enumerate(zip(sections, (0.08, 0.53), (0.42, 0.42))):
        ax = fig.add_axes([x0, 0.20, w, 0.26])
        cf = ax.contourf(s.lat_t.values, s.z_t.values, s.values, levels=lev, colors=cols, extend="both")
        ax.invert_yaxis()
        ax.tick_params(right=True, top=True, labelleft=(k == 0))
        if k == 0:
            ax.set_ylabel("Depth (T grid)")
    cax = fig.add_axes([0.12, 0.08, 0.76, 0.03])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev, format="%g", drawedges=True)
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "panel_14_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Depth in metres**, and the two profiles **share both axes**, so the drop in temperature with depth is directly comparable between latitudes.
# - **Shared latitude-depth axes** for the two sections, a single labelbar with a unit label, and a perceptual palette.
# - Each section is labelled with its longitude; the NCL version leaves that to the reader.

# %%
fig = plt.figure(figsize=(9, 8), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
axp = [fig.add_subplot(gs[0, 0])]
axp.append(fig.add_subplot(gs[0, 1], sharex=axp[0], sharey=axp[0]))
for ax, p in zip(axp, (prof30, prof30s)):
    name = f"{abs(float(p.lat_t)):.0f}{'N' if p.lat_t > 0 else 'S'}, {float(p.lon_t):.0f}E (nearest grid point)"
    ax.plot(p.values, p.z_t.values / 100, color="C3", lw=1.8)
    ax.set_title(name, loc="left")
    ax.set_xlabel("Potential temperature (°C)")
axp[0].invert_yaxis()
axp[0].set_ylabel("Depth (m)")
axp[1].tick_params(labelleft=False)
axs = [fig.add_subplot(gs[1, 0])]
axs.append(fig.add_subplot(gs[1, 1], sharex=axs[0], sharey=axs[0]))
cols2 = plt.get_cmap("inferno")(np.linspace(0.05, 0.95, len(lev) + 1))
for ax, (s, name) in zip(axs, sections):
    cf = ax.contourf(s.lat_t.values, s.z_t.values / 100, s.values, levels=lev, colors=cols2, extend="both")
    ax.set_title(name, loc="left")
    ax.set_xlabel("Latitude")
axs[0].invert_yaxis()
axs[0].set_ylabel("Depth (m)")
axs[1].tick_params(labelleft=False)
fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.7, label="Potential temperature (°C)")
fig.savefig(FIG / "panel_14_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `trYReverse` → `ax.invert_yaxis()`; `tiXAxisSide = "top"` plus `tmXTLabelsOn` → `xaxis.tick_top()` and `set_label_position("top")`.
# - `gsnPanelXF = (/0.121578, 0.55/)` and `vp*` resources → `fig.add_axes([x, y, w, h])`; the grid-based version in the better plot needs no coordinates.
# - Section data have NaN where the ocean floor is; `contourf` leaves those cells blank.
