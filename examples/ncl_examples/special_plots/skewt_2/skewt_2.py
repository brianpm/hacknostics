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
# # skewt_2: a sounding with wind barbs and thermodynamic indices
#
# Python version of NCL's [`skewt_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_2.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Plotting temperature and dew point on a skew-T (`skewT_PlotData`)
# - Wind barbs at the sounding levels and at extra heights (pibal reports: `PlotWindH`, `Height`, `Hspd`, `Hdir`)
# - Thicker wind barbs (`DrawWindBarbThk`)
# - Lifting condensation level, Showalter index, precipitable water and CAPE printed under the title (`ThermoInfo`)
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# `sounding.testdata` is a 30-level tropical sounding (1008 to 20 hPa) with 16 columns; NCL uses pressure (column 1), height (2),
# temperature (5) and dew point (9), and adds 2 °C to the temperature "for demo purposes". **The winds are made up**: speed rises evenly
# from 0 to 150 and direction from 0 to 360° through the 30 levels, and four "pibal" reports are invented. Tiers: MetPy → numpy → pandas.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import pandas as pd
from metpy.plots import SkewT
from metpy.units import units

from hackn.data import fetch
from hackn.skewt import ncl_skewt, plot_data

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %%
path = fetch("sounding.testdata")
d = np.loadtxt(path)                                  # numpy
df = pd.read_csv(path, sep=r"\s+", header=None)       # pandas
np.testing.assert_allclose(d, df.to_numpy())
p, z, tc, tdc = d[:, 1], d[:, 2], d[:, 5] + 2.0, d[:, 9]
nlvl = len(p)
wspd = np.linspace(0, 150, nlvl)                      # NCL: fspan(0., 150., nlvl)
wdir = np.linspace(0, 360, nlvl)
hght = np.array([1000.0, 3000, 7000, 25000]) / 3.208  # NCL's "hgt in M": feet / 3.208 (the factor should be 3.2808)
hspd = np.array([50.0, 27, 123, 13])
hdir = np.array([95.0, 185, 275, 355])
print(f"{nlvl} levels, {p[0]:g} to {p[-1]:g} hPa")

# %% [markdown]
# ## Tiers: the numbers under the title
# NCL prints `Plcl`, `Tlcl`, `Shox` (Showalter index), `Pwat` (precipitable water) and `Cape` from its own Fortran routines, using the
# levels at or below 100 hPa and a parcel lifted from the lowest level. Below they come from MetPy, and the first two also from plain
# numpy: Bolton's (1980) formula for the LCL temperature, and precipitable water as the integral of mixing ratio over pressure,
# `PW = (1/g) ∫ w dp`.

# %%
ok = p >= 100
P, T, Td = p[ok] * units.hPa, tc[ok] * units.degC, tdc[ok] * units.degC
plcl_mp, tlcl_mp = mpcalc.lcl(P[0], T[0], Td[0])
pw_mp = mpcalc.precipitable_water(P, Td).to("mm").m
prof = mpcalc.parcel_profile(P, T[0], Td[0])
cape_mp, cin_mp = mpcalc.cape_cin(P, T, Td, prof)
shox_mp = mpcalc.showalter_index(P, T, Td).m.item()

tk, tdk = tc[0] + 273.15, tdc[0] + 273.15                                     # numpy
tlcl_np = 1 / (1 / (tdk - 56) + np.log(tk / tdk) / 800) + 56                   # Bolton (1980), eq. 15
plcl_np = p[0] * (tlcl_np / tk) ** (1004.0 / 287.04)
e = 6.112 * np.exp(17.67 * tdc[ok] / (tdc[ok] + 243.5))
w = 0.622 * e / (p[ok] - e)
pw_np = -np.trapezoid(w, p[ok] * 100) / 9.81                                    # kg/m2 = mm

np.testing.assert_allclose([plcl_mp.m, tlcl_mp.to("degC").m], [plcl_np, tlcl_np - 273.15], atol=1.0)
np.testing.assert_allclose(pw_mp, pw_np, rtol=0.01)
print(pd.DataFrame({"NCL gallery": [928, 24, 3, 5, 4455],
                    "MetPy": [plcl_mp.m, tlcl_mp.to("degC").m, shox_mp, pw_mp / 10, cape_mp.m],
                    "numpy": [plcl_np, tlcl_np - 273.15, np.nan, pw_np / 10, np.nan]},
                   index=["Plcl (hPa)", "Tlcl (°C)", "Showalter", "Pwat (cm)", "CAPE (J/kg)"]).round(1))

# %% [markdown]
# The LCL, Showalter index and precipitable water agree with NCL once rounded. **CAPE does not**: NCL prints 4455 J/kg, MetPy gives
# about 3200. MetPy's parcel follows the pseudo-adiabat from the LCL; NCL's parcel (the red dashed line in its gallery plot) is several degrees
# warmer in the upper troposphere, so it encloses more area; the red dashed line in the NCL-look plots here is MetPy's parcel. With a value this sensitive to how the parcel is lifted, quote the method along with the number.

# %% [markdown]
# ## Plot 1: NCL look
# Three plots: no winds; winds at every second level (NCL's default `Wthin = 2`) plus the four "pibal" reports; the same with thicker
# barbs. The heights printed on the left are the file's geopotential heights at the mandatory levels.

# %%
fig, ax = ncl_skewt("Raob Data; No Winds", color_fill=True)
plot_data(ax, p, tc, tdc, z)
fig.savefig(FIG / "skewt_2_ncl_1.png")

fig, ax = ncl_skewt("Raob; [Wind Reports]", color_fill=True)
plot_data(ax, p, tc, tdc, z, wspd, wdir, height_winds=(hght, hspd, hdir))
fig.savefig(FIG / "skewt_2_ncl_2.png")

fig, ax = ncl_skewt("Raob; Thicker Wind Barbs", color_fill=True)
plot_data(ax, p, tc, tdc, z, wspd, wdir, height_winds=(hght, hspd, hdir), barb_lw=1.5)
fig.savefig(FIG / "skewt_2_ncl_3.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The parcel and its energy are drawn, not only printed.** The surface parcel's path is plotted, with CAPE shaded red and CIN blue, and
#   the LCL, LFC and EL are marked where they are, so the numbers under the NCL title have a place on the chart.
# - **No invented winds.** The barbs in the NCL plots are a ramp from 0 to 150 knots and 0 to 360°, there to show the barb shapes; on a
#   real chart they would be read as data. They are left out here.
# - **The 2 °C added to the temperature is stated** on the chart, since it changes the CAPE.
# - Temperatures in °C, the unit of the data; the indices sit in a box beside the profile instead of a line under the title.

# %%
lcl_p, lcl_t = mpcalc.lcl(P[0], T[0], Td[0])
lfc_p, _ = mpcalc.lfc(P, T, Td, prof)
el_p, _ = mpcalc.el(P, T, Td, prof)

fig = plt.figure(figsize=(7.5, 7.5))
skew = SkewT(fig, rotation=45)
skew.ax.set_ylim(1050, 100)
skew.ax.set_xlim(-40, 45)
skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.3, linewidths=0.7)
skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.3, linewidths=0.7)
skew.plot_mixing_lines(colors="#2b6cb0", alpha=0.35, linewidths=0.7)
skew.shade_cape(P, T, prof, alpha=0.25)
skew.shade_cin(P, T, prof, Td, alpha=0.25)
skew.plot(P, T, color="#c0392b", lw=2.2, label="temperature (+2 °C, as in NCL)")
skew.plot(P, Td, color="#1f6fb2", lw=2.2, label="dew point")
skew.plot(P, prof.to("degC"), color="k", lw=1.3, ls="--", label="surface parcel")
marks = [(lcl_p, "LCL"), (lfc_p, "LFC"), (el_p, "EL")]
if abs((lcl_p - lfc_p).m) < 1:                        # here the parcel is buoyant as soon as it saturates
    marks = [(lcl_p, "LCL = LFC\n"), (el_p, "EL")]
for pp, name in marks:
    tt = np.interp(pp.m, P.m[::-1], prof.to("degC").m[::-1])
    skew.ax.plot(tt, pp.m, "o", color="k", ms=5, zorder=5)
    skew.ax.annotate(f"{name} {pp.m:.0f} hPa".replace("\n ", "\n"), (tt, pp.m), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
skew.ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
skew.ax.set_title("Tropical test sounding: surface parcel", loc="left", fontweight="bold")
box = (f"CAPE   {cape_mp.m:6.0f} J/kg\nCIN    {cin_mp.m:6.0f} J/kg\nLCL    {plcl_mp.m:6.0f} hPa\n"
       f"       {tlcl_mp.to('degC').m:6.1f} °C\nShowalter {shox_mp:4.1f}\nPW     {pw_mp:6.0f} mm")
box += "\n\nMetPy; parcel from\nthe lowest level"
skew.ax.text(0.97, 0.97, box, transform=skew.ax.transAxes, va="top", ha="right", multialignment="left", family="monospace", fontsize=9.5,
             bbox=dict(boxstyle="round,pad=0.6", fc="white", ec="0.7"))
fig.savefig(FIG / "skewt_2_better.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `skewT_PlotData(wks, bkgd, p, tc, tdc, z, wspd, wdir, dataOpts)` → `hackn.skewt.plot_data(ax, p, tc, tdc, z, wspd, wdir, ...)`;
#   `PlotWindH` with `Height`/`Hspd`/`Hdir` → `height_winds=(hght, hspd, hdir)`, `DrawWindBarbThk` → `barb_lw`.
# - Wind barbs: `wmbarb` → `ax.barbs` (or `skew.plot_barbs` in MetPy). Both take (u, v); from speed and meteorological direction,
#   `u = −s sin(d)`, `v = −s cos(d)` (`mpcalc.wind_components`).
# - NCL's `ThermoInfo` routines → `mpcalc.lcl`, `showalter_index`, `precipitable_water`, `parcel_profile` + `cape_cin`, `lfc`, `el`.
# - `new(nlvl, "float", -999.)` for "no winds" → just don't pass winds.
