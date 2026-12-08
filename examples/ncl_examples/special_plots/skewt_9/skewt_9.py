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
# # skewt_9: a sounding with a page of stability indices, and a hodograph
#
# Python version of NCL's [`skewt_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_9.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - A skew-T with an index panel: about thirty thermodynamic and wind-shear indices printed beside the chart (`gsn_text_ndc`)
# - A hodograph with labelled heights and an estimated storm motion (`hodograph_dafis.ncl`)
# - Reading a whitespace-separated text file whose last line has missing fields (`numAsciiRow`, `asciiread`)
# - A light colour for the isotherm bands (`DrawColAreaColor`) and a colour table for the text (`WhViBlGrYeOrReWh`)
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# The scripts were contributed by Stavros Dafis (National Observatory of Athens); they load modified copies of NCL's skew-T library
# (`skewt_func_dafis.ncl`, `hodograph_dafis.ncl`). The data are a radiosonde ascent from Athens (WMO 16716, Elliniko), 89 lines of 11
# columns: pressure, height (m above sea level), temperature, dew point, relative humidity, mixing ratio, wind direction, wind speed (knots),
# θ, θe and θv. The last line has no wind and is dropped, as NCL drops it. **The file has no date.** NCL's title takes the date and hour
# from the computer's clock when the script runs, so the gallery figure says "21 APR 2018, 2:00 UTC" only because that is when it was made.
# Tiers: the NCL script's formulas in numpy → MetPy's standard definitions.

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
path = fetch("Athens_latest.txt")
d = np.genfromtxt(path, max_rows=88)                  # the 89th line lacks two fields
df = pd.read_csv(path, sep=r"\s+", header=None, nrows=88,
                 names=["p", "z", "tc", "tdc", "rh", "mix", "wdir", "wkt", "theta", "thetae", "thetav"])
np.testing.assert_allclose(d, df.to_numpy())
p, z, tc, tdc, rh, mix, wdir, wkt, theta, thetae, thetav = d.T
wspd = wkt / 1.94384                                   # m/s, as NCL
u, v = -wspd * np.sin(np.deg2rad(wdir)), -wspd * np.cos(np.deg2rad(wdir))
print(f"{len(p)} levels, {p[0]:g} to {p[-1]:g} hPa, {z[0]:g} to {z[-1]:g} m")

# %% [markdown]
# ## Tiers: the indices, as the NCL script computes them and by their standard definitions
# The NCL script computes most indices itself, in a few lines each. Nearly all take the value at the **level nearest** a target height or
# pressure (`closest_val`), not an interpolated one. The first block below ports those lines to numpy exactly; the second computes the
# same quantities with MetPy, which interpolates and follows the published definitions.

# %%
def near(arr, target):                                 # NCL's closest_val: index of the nearest value (first one on a tie)
    return int(np.argmin(np.abs(arr - target)))


ncl = {}
i850, i700, i600, i500 = (near(p, x) for x in (850, 700, 600, 500))
t850, td850, t700, td700, t500 = tc[i850], tdc[i850], tc[i700], tdc[i700], tc[i500]
ncl["K-index (°C)"] = round(t850 - t500 + td850 - t700 + td700)
ncl["Total totals (°C)"] = tt = round(t850 + td850 - 2 * t500)
ncl["TQ index (°C)"] = round(t850 + td850 - 1.7 * t700)
ncl["LR 850-600 (°C/km)"] = round(-(tc[i600] - t850) / (z[i600] - z[i850]) * 1000, 1)
ncl["PBL mixing (g/kg)"] = round(mix[: near(z, 1000) + 1].mean(), 1)
ncl["KO-index (K)"] = round(0.5 * (thetae[i700] + thetae[i500]) - 0.5 * (thetae[near(p, 950)] + thetae[i850]), 1)
ncl["Freezing level (m)"] = z[np.argmax(tc < 1)]                                  # first level colder than 1 °C
ncl["Th1000-500 (gpm)"] = z[i500] - z[near(p, 1000)]

# Lifted index: a parcel with the mean temperature of the lowest 500 m, cooled at a fixed 7 K/km. Only if the level nearest 500 m is below 600 m.
iz0 = near(z, 500)
ncl["Lifted index (°C)"] = round(t500 - (-0.0070 * (z[i500] - z[iz0]) + tc[: iz0 + 1].mean()), 1) if z[iz0] <= 600 else -999

# SWEAT, with the script's "or" where the definition has "and"
d850, d500 = np.deg2rad(wdir[i850]), np.deg2rad(wdir[i500])
s = 125 * (np.sin(d500 - d850) + 0.2)
s = s if (130 <= wdir[i850] <= 250) or (210 <= wdir[i500] <= 310) else 0
ncl["SWEAT"] = round(max(12 * td850, 0) + (20 * (tt - 49) if tt >= 49 else 0) + 2 * wkt[i850] + wkt[i500] + max(s, 0))

# bulk shear between the levels nearest 10 m and 1, 3, 6 km
i0 = near(z, 10)
for top in (6, 3, 1):
    k = near(z, top * 1000)
    ncl[f"Shear 0-{top} km (m/s)"] = round(np.hypot(u[k] - u[i0], v[k] - v[i0]), 1)

# storm motion (mean of 13 levels, 7.5 m/s to the right of the "1000-500 hPa" shear) and helicity, at the nearest levels to these heights
hts = [0, 400, 900, 1450, 1900, 2200, 3000, 3600, 4000, 4800, 5600, 6100, 7300]
ks = [near(z, h) for h in hts]
um, vm = u[ks].mean(), v[ks].mean()
ush, vsh = u[ks[10]] - u[ks[0]], v[ks[10]] - v[ks[0]]
sh = np.hypot(ush, vsh)
cu, cv = um + 7.5 / sh * vsh, vm - 7.5 / sh * ush
terms = [(u[ks[j + 1]] - cu) * (v[ks[j]] - cv) - (u[ks[j]] - cu) * (v[ks[j + 1]] - cv) for j in range(6)]
ncl["SREH 0-3 km (m2/s2)"] = round(sum(terms), 1)
ncl["SREH 0-1 km (m2/s2)"] = round(sum(terms[:2]), 1)
ncl["Storm motion u, v (m/s)"] = (round(cu, 1), round(cv, 1))

# MetPy: interpolated levels and standard definitions
P, T, Td = p * units.hPa, tc * units.degC, tdc * units.degC
H = (z - z[0]) * units.m                               # height above the station
U, V = u * units("m/s"), v * units("m/s")
mp = {}
mp["K-index (°C)"] = mpcalc.k_index(P, T, Td).m
mp["Total totals (°C)"] = mpcalc.total_totals_index(P, T, Td).m
prof = mpcalc.parcel_profile(P, T[0], Td[0])
mp["Lifted index (°C)"] = float(np.squeeze(mpcalc.lifted_index(P, T, prof).m))
mp["SWEAT"] = float(np.squeeze(mpcalc.sweat_index(P, T, Td, wkt * units.knots, wdir * units.deg).m))
mp["Freezing level (m)"] = float(np.interp(0, -tc[: np.argmax(tc < 0) + 1], z[: np.argmax(tc < 0) + 1]))   # where T first crosses 0 °C
mp["Th1000-500 (gpm)"] = float(np.interp(np.log(500), np.log(p[::-1]), z[::-1]) - np.interp(np.log(1000), np.log(p[::-1]), z[::-1]))
for top in (6, 3, 1):
    su, sv = mpcalc.bulk_shear(P, U, V, height=H, depth=top * units.km)
    mp[f"Shear 0-{top} km (m/s)"] = float(np.hypot(su, sv).m)
rm, lm, mean = mpcalc.bunkers_storm_motion(P, U, V, H)
for top in (3, 1):
    mp[f"SREH 0-{top} km (m2/s2)"] = mpcalc.storm_relative_helicity(H, U, V, depth=top * units.km, storm_u=rm[0], storm_v=rm[1])[2].m
mp["Storm motion u, v (m/s)"] = (round(rm[0].m, 1), round(rm[1].m, 1))
cape, cin = mpcalc.cape_cin(P, T, Td, prof)
gallery = {"K-index (°C)": 20, "Total totals (°C)": 52, "TQ index (°C)": 13, "LR 850-600 (°C/km)": 6.5, "PBL mixing (g/kg)": 5.9,
           "KO-index (K)": 1.4, "Freezing level (m)": 1534, "Th1000-500 (gpm)": 5398, "Lifted index (°C)": -999, "SWEAT": 126,
           "Shear 0-6 km (m/s)": 11.1, "Shear 0-3 km (m/s)": 10.3, "Shear 0-1 km (m/s)": 3.4, "SREH 0-3 km (m2/s2)": 69.9,
           "SREH 0-1 km (m2/s2)": 27.8}
for key, val in gallery.items():                       # the numpy port reproduces every number in NCL's figure
    np.testing.assert_allclose(ncl[key], val, atol=0.051, err_msg=key)
table = pd.DataFrame({"NCL gallery": pd.Series(gallery), "NCL formula (numpy)": pd.Series(ncl, dtype=object),
                      "MetPy": pd.Series({k: (round(v, 1) if np.isscalar(v) else v) for k, v in mp.items()}, dtype=object)})
print(table.fillna("–").to_string())

# %% [markdown]
# The numpy port reproduces every one of these numbers in NCL's figure, so the differences from MetPy are in the definitions:
# - **Lifted index**: the script prints −999 because the level nearest 500 m is at 741 m, past its 600 m limit. Its formula is not the
#   lifted index anyway: it cools the parcel at a fixed 7 K/km instead of lifting it along a dry and then a moist adiabat. MetPy's value,
#   from the surface parcel, is about −1 °C.
# - **SWEAT**: the shear term should count only when *all* of its conditions hold (850 hPa wind from 130–250°, 500 hPa wind from
#   210–310°, veering, both at least 15 kt). The script uses "or", so it adds 25 here; MetPy does not. The other 8 of the
#   difference come from the script rounding the total totals (51.6 to 52) before using it.
# - **Freezing level**: the script reports the first level colder than **1 °C**, not where the temperature crosses 0 °C.
# - **Helicity and shear**: nearest levels in place of interpolation, and a home-made storm motion in place of Bunkers'. The 0–1 km shear
#   is also measured to 1 km above *sea level* (the heights in the file are above sea level); MetPy measures from the station.
# - The script also prints EHI, STP, BRN and SCP; its STP subtracts the LCL *pressure* (about 940 hPa) where the formula uses the LCL *height* (m).
# - **CAPE**: NCL's figure prints 1379 J/kg (labelled MUCAPE, but from the lowest level) with an EL at 8.6 km. MetPy's surface-based CAPE
#   is 305 J/kg (EL 7.9 km), and its most unstable parcel gives the same. As in skewt_2, NCL's `cape_thermo` gives far more than MetPy.
#   The NCL-look index panel below uses MetPy for CAPE, LCL, precipitable water, Showalter index and EL, so those lines, and EHI, BRN
#   and SCP, which use CAPE, differ from the gallery figure.

# %% [markdown]
# ## Plot 1: NCL look
# The skew-T with lavender bands, red temperature, green dew point and blue barbs at every level, and the index panel on the right.
# The barbs are drawn from speeds in m/s, so a full barb means 10 m/s, not 10 knots. The title has no date (the file has none).

# %%
from hackn.contour import nice_mnmxintvl
from hackn.skewt import background, thermo_info

info = thermo_info(p, tc, tdc)
el_km = np.interp(np.log(info["el"]), np.log(p[::-1]), z[::-1]) / 1000
cape0 = round(info["cape"])
plcl = round(info["plcl"])
ehi = round(cape0 * ncl["SREH 0-3 km (m2/s2)"] / 160000)
stp = round((cape0 / 1500) * ((2000 - plcl) / 1000) * (ncl["SREH 0-1 km (m2/s2)"] / 150) * (ncl["Shear 0-6 km (m/s)"] / 20))
brn = round(cape0 / (0.5 * ncl["Shear 0-6 km (m/s)"] ** 2), 1)
scp = round((cape0 / 1000) * (ncl["SREH 0-3 km (m2/s2)"] / 100) * (brn / 40))
thompson = ncl["K-index (°C)"] - ncl["Lifted index (°C)"]
thompson = thompson if thompson <= 60 else ncl["K-index (°C)"]
blocks = [("black", [f"MUCAPE = {cape0} J/kg", f"PBL mixing = {ncl['PBL mixing (g/kg)']} g/kg", f"LCL level = {plcl} hPa",
                     f"LCL temp = {info['tlcl']:.1f} °C", f"PWAT = {info['pwat'] * 10:.0f} mm", f"TQ index = {ncl['TQ index (°C)']} °C",
                     f"K-index = {ncl['K-index (°C)']} °C", f"EL = {el_km:.1f} km", f"SWI = {info['shox']:.1f} °C",
                     f"SWEAT = {ncl['SWEAT']}", f"KO-index = {ncl['KO-index (K)']} K", f"Total Totals = {ncl['Total totals (°C)']} °C",
                     f"Lifted index = {ncl['Lifted index (°C)']} °C", f"LR 850-600 = {ncl['LR 850-600 (°C/km)']} °C/km",
                     f"Thompson index = {thompson} °C"]),
          ("blue", [f"Th1000-500 = {ncl['Th1000-500 (gpm)']:.0f} gpm", f"Th1000-850 = {z[i850] - z[near(p, 1000)]:.0f} gpm",
                    f"Th1000-700 = {z[i700] - z[near(p, 1000)]:.0f} gpm", f"Freezing level = {ncl['Freezing level (m)']:.0f} m",
                    f"T850 = {t850} °C", f"T700 = {t700} °C", f"T500 = {t500} °C"]),
          ("#8b4513", [f"Shear 0-6km = {ncl['Shear 0-6 km (m/s)']} m/s", f"Shear 0-3km = {ncl['Shear 0-3 km (m/s)']} m/s",
                       f"Shear 0-1km = {ncl['Shear 0-1 km (m/s)']} m/s", f"SREH0-3km = {ncl['SREH 0-3 km (m2/s2)']} m²/s²",
                       f"SREH0-1km = {ncl['SREH 0-1 km (m2/s2)']} m²/s²", f"EHI0-3km = {ehi}", f"STP = {stp}", f"BRN = {brn}",
                       f"SCP = {scp}"])]

fig, ax = plt.subplots(figsize=(10.5, 9))
fig.subplots_adjust(left=0.07, right=0.73, bottom=0.07, top=0.92)
background(ax, "16716 LGAT Athens (the file has no date)", fahrenheit=False, color_fill=True, fill_color="#e6dff0",
           title_size=15, title_x=0.5)
ax.title.set_fontweight("bold")
plot_data(ax, p, tc, tdc, z, wspd, wdir, thermo=False, wthin=1, col_temperature="red", col_dewpt="#66cd00", col_wind="blue",
          lw=2.5, barb_length=5.5)
y = 0.93
fig.text(0.87, y, "Thermodynamic parameters", ha="center", fontweight="bold", fontsize=11)
for col, lines in blocks:
    y -= 0.012
    for line in lines:
        y -= 0.0205
        fig.text(0.87, y, line, ha="center", color=col, fontsize=10.5)
for k, line in enumerate(["Elliniko airport", "Station latitude: 37.90°", "Station longitude: 23.73°", "Station elevation: 15 m"]):
    fig.text(0.87, 0.16 - 0.02 * k, line, ha="center", fontweight="bold", fontsize=8.5)
fig.text(0.86, 0.03, "(c) National Observatory of Athens", ha="center", fontweight="bold", fontsize=9.5)
fig.savefig(FIG / "skewt_9_ncl_1.png")

# the hodograph: rings at a "nice" spacing, red dots at the levels nearest each km, and the script's storm motion in blue
lo, hi, step = nice_mnmxintvl(0.0, float(wspd.max()), 5, True)
lim = hi + 0.5 * step
km = [10] + [1000 * k for k in range(1, 10)] + [9500]
kk = [near(z, h) for h in km]
fig, ax = plt.subplots(figsize=(7.5, 7.5))
for r in np.arange(step, hi + step / 2, step):
    ax.add_patch(plt.Circle((0, 0), r, fill=False, color="0.6", lw=0.6))
    ax.text(0, -r, f"{r:g}", ha="center", va="center", fontsize=11)
ax.axhline(0, color="red", lw=0.8)
ax.axvline(0, color="red", lw=0.8)
ax.plot(u[kk], v[kk], color="k", lw=0.8)
ax.plot(u[kk], v[kk], "o", color="red", ms=9)
for k, lab in zip(kk, ["sfc"] + [f"{j}km" for j in range(1, 11)]):
    ax.text(u[k], v[k], lab, ha="right", va="top", fontsize=11)
ax.plot(*ncl["Storm motion u, v (m/s)"], "o", color="blue", ms=8)
ax.text(*ncl["Storm motion u, v (m/s)"], "SRM", color="blue", ha="right", va="top", fontsize=9)
ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
ax.set_xlabel("u-wind (m/s)", fontsize=16)
ax.set_ylabel("v-wind (m/s)", fontsize=16)
ax.tick_params(labelsize=14, top=True, right=True, direction="out")
ax.set_title("16716 LGAT Athens (the file has no date)", fontsize=17)
fig.savefig(FIG / "skewt_9_ncl_2.png", bbox_inches="tight")

# %% [markdown]
# NCL's hodograph script draws its own storm motion, `0.9 ×` the mean 0–6 km wind turned 23° to the right, which is not the point the
# index panel uses for helicity; above, the dot is the index panel's storm motion. The "10km" label sits on the level nearest **9.5** km.
#
# ## Plot 2: a better version
# - **One figure**: the skew-T, a hodograph and the indices together, so a wind shear number can be checked against the hodograph beside it.
# - **Fewer, standard indices, grouped and with units**: CAPE and CIN for three parcels, LCL, LFC and EL, precipitable water, K-index,
#   total totals, lifted index, shear and helicity (Bunkers right-mover), all from MetPy. Indices the script computes by its own shortcuts
#   (the lifted index at a fixed lapse rate, the SWEAT with "or", the freezing level at 1 °C) are replaced by the standard ones, and the
#   composite indices (EHI, STP, SCP, BRN), which are built for strong convection and are near zero here, are left out.
# - **Barbs in knots**, the convention, every 50 hPa; the hodograph coloured by height above the station, with the Bunkers storm motion.

# %%
from metpy.plots import Hodograph

sb = cape, cin
ml = mpcalc.mixed_layer_cape_cin(P, T, Td, depth=100 * units.hPa)
mu = mpcalc.most_unstable_cape_cin(P, T, Td, depth=300 * units.hPa)
lcl_p, _ = mpcalc.lcl(P[0], T[0], Td[0])
lfc_p, _ = mpcalc.lfc(P, T, Td, prof)
el_p, _ = mpcalc.el(P, T, Td, prof)
pw = mpcalc.precipitable_water(P, Td).to("mm").m
zkm = lambda pp: np.interp(np.log(pp.m), np.log(p[::-1]), z[::-1] - z[0]) / 1000   # height above the station (km)

fig = plt.figure(figsize=(12.5, 8))
skew = SkewT(fig, rotation=45, rect=(0.06, 0.08, 0.5, 0.84))
skew.ax.set_ylim(1020, 100)
skew.ax.set_xlim(-40, 35)
skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.25, linewidths=0.6)
skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.25, linewidths=0.6)
skew.plot_mixing_lines(colors="#2b6cb0", alpha=0.3, linewidths=0.6)
skew.shade_cape(P, T, prof, alpha=0.25)
skew.plot(P, T, color="#c0392b", lw=2, label="temperature")
skew.plot(P, Td, color="#2a8c2a", lw=2, label="dew point")
skew.plot(P, prof.to("degC"), color="k", lw=1.1, ls="--", label="surface parcel")
keep = np.unique([near(p, t) for t in np.arange(1000, 99, -50)])
skew.plot_barbs(P[keep], (u * 1.94384)[keep] * units.knots, (v * 1.94384)[keep] * units.knots, xloc=1.05, length=6)
skew.ax.legend(loc="lower left", fontsize=9)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
skew.ax.set_title("Athens (16716, Elliniko), radiosonde ascent", loc="left", fontweight="bold")
fig.text(0.06, 0.015, "Barbs every 50 hPa, in knots. The file gives no date.", fontsize=8.5, color="0.35")

hax = fig.add_axes((0.66, 0.53, 0.3, 0.38))
h = Hodograph(hax, component_range=25)
h.add_grid(increment=5, lw=0.5, color="0.75")
top = (z - z[0]) <= 10000
lc = h.plot_colormapped(U[top], V[top], H[top].to("km"), cmap="viridis", lw=2.2)
hax.plot(rm[0].m, rm[1].m, "o", mfc="white", mec="k", ms=7)
hax.annotate("storm motion\n(Bunkers right)", (rm[0].m, rm[1].m), xytext=(8, -18), textcoords="offset points", fontsize=8)
cb = fig.colorbar(lc, ax=hax, pad=0.02, fraction=0.05)
cb.set_label("km above the station", fontsize=8.5)
hax.set_title("Hodograph, 0–10 km (m/s)", fontsize=10.5, loc="left", fontweight="bold")
hax.tick_params(labelsize=8)

rows = [("Instability", None),
        ("CAPE / CIN, surface", f"{sb[0].m:5.0f} / {sb[1].m:4.0f} J/kg"),
        ("CAPE / CIN, mixed 100 hPa", f"{ml[0].m:5.0f} / {ml[1].m:4.0f} J/kg"),
        ("CAPE / CIN, most unstable", f"{mu[0].m:5.0f} / {mu[1].m:4.0f} J/kg"),
        ("LCL / LFC / EL", f"{lcl_p.m:.0f} / {lfc_p.m:.0f} / {el_p.m:.0f} hPa"),
        ("", f"{zkm(lcl_p):.1f} / {zkm(lfc_p):.1f} / {zkm(el_p):.1f} km"),
        ("Lifted index (surface parcel)", f"{mp['Lifted index (°C)']:.1f} °C"),
        ("K-index / total totals", f"{mp['K-index (°C)']:.0f} / {mp['Total totals (°C)']:.0f} °C"),
        ("Precipitable water", f"{pw:.0f} mm"),
        ("Freezing level", f"{(mp['Freezing level (m)'] - z[0]) / 1000:.1f} km"),
        ("Wind", None),
        ("Bulk shear 0–1 / 0–6 km", f"{mp['Shear 0-1 km (m/s)']:.1f} / {mp['Shear 0-6 km (m/s)']:.1f} m/s"),
        ("Helicity 0–1 / 0–3 km", f"{mp['SREH 0-1 km (m2/s2)']:.0f} / {mp['SREH 0-3 km (m2/s2)']:.0f} m²/s²")]
y = 0.44
for name, val in rows:
    if val is None:
        fig.text(0.62, y, name, fontweight="bold", fontsize=10.5)
    else:
        fig.text(0.62, y, name, fontsize=9.5)
        fig.text(0.985, y, val, fontsize=9.5, ha="right", family="monospace")
    y -= 0.031
fig.text(0.62, y - 0.005, "MetPy; heights above the station (15 m)", fontsize=8, color="0.35")
fig.savefig(FIG / "skewt_9_better.png", dpi=150)

# %% [markdown]
# ## Plot 3: the whole NCL panel, from data and by the published definitions
# The better plot above keeps only the standard indices. This one keeps NCL's layout and all of its indices, but computes each one
# as it is defined in the literature, and draws the panel from a table instead of from thirty hand-written lines.
# `hackn.indices.sounding_indices` returns one row per index (group, name, value, units, format, definition):
# - **Levels are interpolated** (log p for pressures, height for heights). The script takes the nearest level instead.
# - **Layers are measured from the station**, and the storm motion is Bunkers' right-mover.
# - **Each formula is the published one**:
#   - the SWEAT shear term needs all four of its conditions;
#   - the lifted index lifts the surface parcel along the dry and then the moist adiabat;
#   - the freezing level is where the temperature crosses 0 °C;
#   - the KO-index uses 1000 hPa, not 950;
#   - STP uses the LCL height;
#   - BRN uses the difference of the density-weighted mean winds, 0–6 km minus 0–500 m;
#   - SCP is SPC's fixed-layer form.
# - **Missing values show as "–"** instead of −999. A value is missing when the sounding does not reach a level, or when there is no CAPE.
#
# Only the station name in the title is typed in; the colours follow each row's group. To redraw the panel for another sounding,
# change the file that is read and the title.

# %%
from hackn.indices import format_value, sounding_indices
from hackn.skewt import skewtx, skewty

tab = sounding_indices(p, z, tc, tdc, wdir, wkt)
print(tab[["group", "name", "value", "units", "definition"]].to_string(index=False))

# side by side with NCL's figure, for the indices both print
cmp = tab.set_index("name")["value"].rename("standard").to_frame()
names = {"K-index (°C)": "K-index", "Total totals (°C)": "Total Totals", "TQ index (°C)": "TQ index", "LR 850-600 (°C/km)": "LR 850-600",
         "PBL mixing (g/kg)": "PBL mixing", "KO-index (K)": "KO-index", "Freezing level (m)": "Freezing level",
         "Th1000-500 (gpm)": "Th1000-500", "Lifted index (°C)": "Lifted index", "SWEAT": "SWEAT", "Shear 0-6 km (m/s)": "Shear 0-6km",
         "Shear 0-3 km (m/s)": "Shear 0-3km", "Shear 0-1 km (m/s)": "Shear 0-1km", "SREH 0-3 km (m2/s2)": "SREH0-3km",
         "SREH 0-1 km (m2/s2)": "SREH0-1km"}
cmp["NCL gallery"] = pd.Series({names[k]: v for k, v in gallery.items()})
print(cmp.dropna().round(1).to_string())

# %%
colours = {"Thermodynamic parameters": "black", "Thickness and temperatures": "blue", "Kinematic parameters": "#8b4513"}
fig, ax = plt.subplots(figsize=(10.5, 9))
fig.subplots_adjust(left=0.07, right=0.73, bottom=0.07, top=0.92)
background(ax, "16716 LGAT Athens: indices by standard definitions", fahrenheit=False, color_fill=True,
           fill_color="#e6dff0", title_size=13, title_x=0.5)
ax.title.set_fontweight("bold")
plot_data(ax, p, tc, tdc, z, wspd, wdir, thermo=False, wthin=1, col_temperature="red", col_dewpt="#66cd00", col_wind="blue",
          lw=2.5, barb_length=5.5)
mu_p, mu_t = tab.attrs["mu_profile"]                    # the most unstable parcel, whose CAPE and EL the panel prints
ax.plot(skewtx(mu_t, skewty(mu_p)), skewty(mu_p), color="k", lw=1.2, ls="--")
y = 0.98
for group, rows in tab.groupby("group", sort=False):
    y -= 0.03
    fig.text(0.87, y, group, ha="center", fontweight="bold", fontsize=10.5, color=colours[group])
    for row in rows.itertuples():
        y -= 0.021
        fig.text(0.87, y, format_value(row), ha="center", color=colours[group], fontsize=10)
fig.text(0.87, y - 0.04, "Levels interpolated; layers from the station;\nstorm motion: Bunkers right-mover", ha="center",
         fontsize=8, color="0.35")
fig.savefig(FIG / "skewt_9_standard.png")

# %% [markdown]
# Most of the numbers agree with NCL's to within rounding. These change:
# - Lifted index, SWEAT and freezing level, for the reasons under the tiers.
# - KO-index: 1000 hPa in place of 950 hPa.
# - PBL mixing ratio: a pressure-weighted mean over the lowest 1 km above the station. The script averages the levels up to 1 km above sea level.
# - 0–1 km shear and 0–1 km helicity: measured from the station, with interpolated levels.
#
# The dashed curve is the most unstable parcel; here it is the surface parcel.
# For a sounding with no CAPE, the EL and BRN are undefined and print "–". CAPE, EHI and the composite indices print 0.

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `numAsciiRow`/`asciiread` with one row fewer than the file → `np.genfromtxt(path, max_rows=88)` or `pd.read_csv(..., nrows=88)`.
# - `closest_val(x, arr)` → `np.argmin(np.abs(arr - x))`; `decimalPlaces(x, n, True)` → `round(x, n)`.
# - MetPy has the standard indices: `k_index`, `total_totals_index`, `lifted_index`, `sweat_index`, `showalter_index`, `bulk_shear`,
#   `bunkers_storm_motion`, `storm_relative_helicity`, `mixed_layer_cape_cin`, `most_unstable_cape_cin`.
# - `gsn_text_ndc(wks, text, x, y, res)` → `fig.text(x, y, text)` (both in page coordinates, 0 to 1).
# - The hodograph: `metpy.plots.Hodograph` (`add_grid`, `plot_colormapped`) in place of `hodograph_dafis.ncl`.
