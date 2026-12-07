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
# # panel_21: a six-panel figure with common axis labels, a second y axis and a common labelbar
#
# Python version of NCL's [`panel_21.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_21.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling six contour plots on one page, with one x label, one left y label and one right y label for the whole panel
# - Adding a common labelbar with a title, and a common title
# - Adding a polyline and text to each plot (`gsn_add_polyline`, `gsn_add_text`) and a second y axis with its own labels
#
# This one has **no random data**: the field is an analytic expression for the temperature tendency at the centre of a vortex as a function of heating location,
# maximum wind speed and core radius. Tiers: a direct translation with loops → numpy broadcasting → xarray.

# %%
import warnings
from pathlib import Path

import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import nice_levels
from hackn.ncl_style import ncl_palette, ncl_style

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

nhloc = nvmax = 26
pi, gravity, dry_gas_constant = np.pi, 9.80655, 287.0
background_coriolis, N, T0 = 5.0e-5, 1.0e-2, 300.0
scale_height = dry_gas_constant * T0 / gravity
muf = 1.0 / 1.0e6                                    # inverse Rossby radius in the far field (1000 km)
ztop = pi / np.sqrt(muf**2 * N**2 / background_coriolis**2 - 0.25 / scale_height**2)
rmax = np.array([30.0, 25.0, 20.0, 15.0, 10.0, 5.0]) * 1000.0
rmax_km = rmax / 1000.0
hloc_km = np.linspace(1000.0, 40000.0, nhloc) / 1000.0
vmax = np.linspace(0.0, 75.0, nvmax)

# inverse Rossby radius: effective Coriolis parameter first, then 1/mu
fc = background_coriolis + 2.0 * vmax[None, :] / rmax[:, None]                       # (rmax, vmax)
muc = (fc / N) * np.sqrt(pi**2 / ztop**2 + 0.25 / scale_height**2)
imuc_km = 1.0 / muc / 1000.0
print(f"top of the model atmosphere {ztop / 1000:.1f} km; Rossby radius {imuc_km[0, 0]:.0f} km at vmax = 0 and {imuc_km[0, -1]:.0f} km at vmax = 75 m/s for rmax = 30 km")

# %% [markdown]
# ## Tiers
# The temperature tendency is `rmax_km * (j+1)/nvmax * sin(pi * (k+1 + j + rmax_km) / nhloc)` for intensity index `j` and heating-location index `k`. NCL fills it with three nested
# `do` loops. The same thing is done here with loops, with numpy broadcasting and with labelled xarray coordinates; they agree exactly. The `1 / mu` radius at `vmax = 0` also
# equals 1000 km by construction (the model top `ztop` is derived from it), which is a check on the constants.

# %%
loop = np.empty((6, nvmax, nhloc))
for jr in range(6):
    for ji in range(nvmax):
        for jh in range(nhloc):
            loop[jr, ji, jh] = rmax_km[jr] * ((ji + 1.0) / nvmax) * np.sin(pi * (jh + 1.0 + ji + rmax_km[jr]) / nhloc)
jj, kk = np.arange(nvmax), np.arange(nhloc)
vec = rmax_km[:, None, None] * ((jj[None, :, None] + 1.0) / nvmax) * np.sin(pi * (kk[None, None, :] + 1.0 + jj[None, :, None] + rmax_km[:, None, None]) / nhloc)
da = xr.DataArray(rmax_km, dims="coresize", coords={"coresize": rmax_km}) * ((xr.DataArray(jj, dims="intensity") + 1.0) / nvmax) * np.sin(
    pi * (xr.DataArray(kk, dims="heatinglocation") + 1.0 + xr.DataArray(jj, dims="intensity") + xr.DataArray(rmax_km, dims="coresize")) / nhloc)
da = da.transpose("coresize", "intensity", "heatinglocation")
np.testing.assert_allclose(vec, loop, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(da.values, loop, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(imuc_km[:, 0], 1000.0, rtol=1e-9)
data3D = vec
print("range of the tendency:", data3D.min().round(2), data3D.max().round(2), "K/h")

# %% [markdown]
# ## Plot 1: NCL look
# `WhBlGrYeRe` spread over the levels. NCL picks each plot's own default levels; here one set of levels (from the whole array) is used for all six, so that the common labelbar is correct for every panel.
# The red line marks `r_c`, the core radius, and the right axis gives the Rossby radius for that panel's core radius at each tick of the left axis.

# %%
lev = nice_levels(data3D)
cols = ncl_palette(np.asarray(cmaps.WhBlGrYeRe.colors), len(lev) + 1)
with ncl_style():
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.5), gridspec_kw=dict(left=0.1, right=0.9, top=0.88, bottom=0.30, hspace=0.18, wspace=0.12))
    for i, ax in enumerate(axs.ravel()):
        cf = ax.contourf(hloc_km, vmax, data3D[i], levels=lev, colors=cols, extend="both")
        ax.plot([rmax_km[i]] * 2, [0, 75], color="red", lw=2)
        ax.text(rmax_km[i] + 3, 37.5, f"$r_c$ = {rmax_km[i]:g} km", rotation=90, ha="left", va="center", fontsize=9)
        ax.set_yticks(vmax[::5])
        ax.set_xticks([10, 20, 30, 40])
        ax.tick_params(labelsize=9, right=False)
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(vmax[::5])
        ax2.set_yticklabels([f"{v:.1f}" for v in imuc_km[i, ::5]])
        ax2.tick_params(labelsize=9)
        if i % 3 != 0:
            ax.tick_params(labelleft=False)
        if i % 3 != 2:
            ax2.tick_params(labelright=False)
        if i < 3:
            ax.tick_params(labelbottom=False)
    cax = fig.add_axes([0.2, 0.13, 0.6, 0.03])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev, format="%g", drawedges=True)
    cb.set_label("Temperature Tendency at Vortex Center (K h$^{-1}$)", fontsize=10)
    fig.text(0.5, 0.235, "Location of Heating, $r_h$ (km)", ha="center", fontsize=11)
    fig.text(0.04, 0.59, "Maximum Wind Speed (m s$^{-1}$)", rotation=90, va="center", fontsize=11)
    fig.text(0.96, 0.59, "Rossby Radius, $\\mu^{-1}$ (km)", rotation=-90, va="center", fontsize=11)
    fig.suptitle("Variation of T$_t$(0) with Heating Location and Rossby Radius", fontsize=13)
    fig.savefig(FIG / "panel_21_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Shared axes** (`sharex`, `sharey`), so the common labels are real axis labels and need no `gsn_text_ndc` placement by hand.
# - **A diverging scale centred on zero.** The tendency is positive and negative (it is a sine), so a sequential rainbow hides the sign; red is heating, blue is cooling.
# - **Core radius and Rossby radius in the titles.** The line is kept, but both radii are written in the title instead of rotated text inside the plot and a second axis. The Rossby radius falls from 1000 km to a few km as
#   the wind speed rises, so a second y axis labelled in km is very nonlinear and its tick labels crowd together at one end; stating the range is clearer.
# - The scale is **asymmetric about zero** (the tendency runs from about -16 to +30 K/h), with white at zero.

# %%
fig, axs = plt.subplots(2, 3, figsize=(11, 6.8), sharex=True, sharey=True, layout="constrained")
dmin_, dmax_ = float(data3D.min()), float(data3D.max())
for i, ax in enumerate(axs.ravel()):
    cf = ax.contourf(hloc_km, vmax, data3D[i], levels=np.linspace(dmin_, dmax_, 17), cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, dmin_, dmax_))
    ax.axvline(rmax_km[i], color="k", lw=1.5, ls="--")
    ax.set_title(f"$r_c$ = {rmax_km[i]:g} km;  Rossby radius {imuc_km[i, 0]:.0f} to {imuc_km[i, -1]:.1f} km", loc="left", fontsize=9)
fig.supxlabel("Location of heating, $r_h$ (km)")
fig.supylabel("Maximum wind speed (m s$^{-1}$)")
fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=0.6, label="Temperature tendency at vortex centre (K h$^{-1}$)")
fig.suptitle("Variation of T$_t$(0) with heating location and Rossby radius", fontweight="bold")
fig.savefig(FIG / "panel_21_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - The three nested `do` loops that fill `data3D` are kept in the tiers as a loop; broadcasting or xarray replaces them in practice.
# - `gsn_add_polyline` / `gsn_add_text` → `ax.plot` / `ax.text` (or `axvline`); no attachment step is needed.
# - The right y axis with different labels per panel: NCL turns off `tmYUseLeft` and gives explicit labels; here `twinx` with explicit tick labels (plot 1 only).
# - `gsnPanelLeft/Right = 0.1/0.9` and `gsn_text_ndc` for the common axis labels → `gridspec_kw(left, right)` and `fig.text`, or `fig.supxlabel` / `fig.supylabel`.
