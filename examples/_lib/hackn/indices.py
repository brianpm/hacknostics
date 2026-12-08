"""Sounding indices by their published definitions, as one table, for an index panel drawn from data.

NCL's `skewt_9.ncl` (Stavros Dafis) prints about thirty indices, each computed in a few lines of its own: values at the level
*nearest* a target pressure or height, some formulas changed from the published ones (SWEAT, lifted index, freezing level, STP).
`sounding_indices` computes the same set from the profile with MetPy where MetPy has the index, interpolating to each target
level (linear in log p for pressures, linear in height for heights), and returns a table:

    group | name | value | units | fmt | definition

so a figure or a report can be drawn from the rows, and an index that cannot be computed (no CAPE, a level outside the
sounding) is NaN, never a −999 that looks like a number.

    tab = sounding_indices(p, z, tc, tdc, wdir, wspd_kt)
    for row in tab.itertuples(): print(row.name, format_value(row))

Heights `z` are above sea level (as in radiosonde files); every height-based layer (shear, helicity, mixing) is measured from
the station, z[0], and the levels quoted in metres (freezing level, EL) are given above sea level, as NCL prints them.
"""
import metpy.calc as mpcalc
import numpy as np
import pandas as pd
from metpy.units import units


def _at_p(p, a, target):
    """`a` interpolated to pressure `target` (hPa), linear in log p; NaN outside the sounding."""
    lp = np.log(p[::-1])
    t = np.log(target)
    return float(np.interp(t, lp, a[::-1])) if lp[0] <= t <= lp[-1] else np.nan


def _freezing_level(z, tc):
    """Height (m, as z) where the temperature first falls through 0 °C, linear in height; the surface if it is below 0 °C."""
    if tc[0] <= 0:
        return float(z[0])
    k = int(np.argmax(tc <= 0))
    if tc[k] > 0:
        return np.nan
    return float(np.interp(0.0, [tc[k], tc[k - 1]], [z[k], z[k - 1]]))


def sounding_indices(p, z, tc, tdc, wdir, wspd_kt):
    """The NCL skewt_9 index panel by standard definitions. Inputs are 1-D numpy arrays from the surface up: pressure (hPa),
    height above sea level (m), temperature and dew point (°C), wind direction (degrees from) and speed (knots)."""
    P, T, Td = p * units.hPa, tc * units.degC, tdc * units.degC
    H = (z - z[0]) * units.m
    U, V = mpcalc.wind_components(wspd_kt * units.knots, wdir * units.deg)
    U, V = U.to("m/s"), V.to("m/s")
    rows = []

    def add(group, name, value, unit, fmt, definition):
        value = np.nan if value is None else float(np.squeeze(getattr(value, "m", value)))
        rows.append((group, name, value, unit, fmt, definition))

    # parcels: surface (for LCL, lifted index, STP), most unstable in the lowest 300 hPa (CAPE, EL)
    sb_prof = mpcalc.parcel_profile(P, T[0], Td[0])
    sbcape, sbcin = mpcalc.cape_cin(P, T, Td, sb_prof)
    mu_p, mu_t, mu_td, mu_i = mpcalc.most_unstable_parcel(P, T, Td, depth=300 * units.hPa)
    mu_prof = mpcalc.parcel_profile(P[mu_i:], mu_t, mu_td)
    mucape, mucin = mpcalc.cape_cin(P[mu_i:], T[mu_i:], Td[mu_i:], mu_prof)
    el_p, _ = mpcalc.el(P[mu_i:], T[mu_i:], Td[mu_i:], mu_prof)
    lcl_p, lcl_t = mpcalc.lcl(P[0], T[0], Td[0])
    lcl_h = _at_p(p, z - z[0], lcl_p.m)
    li = mpcalc.lifted_index(P, T, sb_prof)

    w = mpcalc.mixing_ratio_from_relative_humidity(P, T, mpcalc.relative_humidity_from_dewpoint(T, Td)).to("g/kg")
    (w_pbl,) = mpcalc.mixed_layer(P, w, height=H, depth=1000 * units.m)
    the = mpcalc.equivalent_potential_temperature(P, T, Td).m
    t = {lev: _at_p(p, tc, lev) for lev in (1000, 850, 700, 600, 500)}
    td = {lev: _at_p(p, tdc, lev) for lev in (850, 700)}
    zz = {lev: _at_p(p, z, lev) for lev in (1000, 850, 700, 600, 500)}
    ko = 0.5 * (_at_p(p, the, 500) + _at_p(p, the, 700)) - 0.5 * (_at_p(p, the, 850) + _at_p(p, the, 1000))
    kidx = mpcalc.k_index(P, T, Td).m
    el_z = _at_p(p, z, el_p.m) if np.isfinite(el_p.m) else np.nan

    g = "Thermodynamic parameters"
    add(g, "MUCAPE", mucape, "J/kg", "{:.0f}", "CAPE of the most unstable parcel in the lowest 300 hPa (MetPy, no virtual-temperature correction)")
    add(g, "SBCIN", sbcin, "J/kg", "{:.0f}", "CIN of the surface parcel")
    add(g, "PBL mixing", w_pbl, "g/kg", "{:.1f}", "pressure-weighted mean mixing ratio, lowest 1 km above the station")
    add(g, "LCL level", lcl_p, "hPa", "{:.0f}", "lifting condensation level of the surface parcel")
    add(g, "LCL temp", lcl_t.to("degC"), "°C", "{:.1f}", "temperature at the LCL")
    add(g, "PWAT", mpcalc.precipitable_water(P, Td).to("mm"), "mm", "{:.0f}", "precipitable water, whole sounding")
    add(g, "TQ index", t[850] + td[850] - 1.7 * t[700], "°C", "{:.0f}", "T850 + Td850 − 1.7 T700 (Henry 2000)")
    add(g, "K-index", kidx, "°C", "{:.0f}", "T850 − T500 + Td850 − (T700 − Td700)")
    add(g, "EL", el_z / 1000, "km", "{:.1f}", "equilibrium level of the most unstable parcel, above sea level")
    add(g, "SWI", mpcalc.showalter_index(P, T, Td) if p[0] >= 850 else None, "°C", "{:.1f}",
        "Showalter: T500 minus a parcel lifted from 850 hPa")
    add(g, "SWEAT", mpcalc.sweat_index(P, T, Td, wspd_kt * units.knots, wdir * units.deg), "", "{:.0f}",
        "Miller (1972); the shear term only when all four wind conditions hold")
    add(g, "KO-index", ko, "K", "{:.1f}", "½(θe500 + θe700) − ½(θe850 + θe1000) (Andersson et al. 1989)")
    add(g, "Total Totals", mpcalc.total_totals_index(P, T, Td), "°C", "{:.0f}", "T850 + Td850 − 2 T500")
    add(g, "Lifted index", li, "°C", "{:.1f}", "T500 minus the surface parcel lifted dry then moist to 500 hPa")
    add(g, "LR 850-600", (t[850] - t[600]) / (zz[600] - zz[850]) * 1000, "°C/km", "{:.1f}", "lapse rate, 850 to 600 hPa")
    add(g, "Thompson index", kidx - li.m.item(), "°C", "{:.0f}", "K-index − lifted index")

    g = "Thickness and temperatures"
    for top in (500, 850, 700):
        add(g, f"Th1000-{top}", zz[top] - zz[1000], "gpm", "{:.0f}", f"height of {top} hPa minus height of 1000 hPa")
    add(g, "Freezing level", _freezing_level(z, tc), "m", "{:.0f}", "height where T first falls through 0 °C, above sea level")
    for lev in (850, 700, 500):
        add(g, f"T{lev}", t[lev], "°C", "{:.1f}", f"temperature at {lev} hPa")

    # winds: layers above the station, Bunkers right-mover for the storm motion
    g = "Kinematic parameters"
    shear = {}
    for top in (6, 3, 1):
        su, sv = mpcalc.bulk_shear(P, U, V, height=H, depth=top * units.km)
        shear[top] = np.hypot(su, sv).m
        add(g, f"Shear 0-{top}km", shear[top], "m/s", "{:.1f}", f"bulk wind difference, station to {top} km above it")
    rm, _, _ = mpcalc.bunkers_storm_motion(P, U, V, H)
    srh = {top: mpcalc.storm_relative_helicity(H, U, V, depth=top * units.km, storm_u=rm[0], storm_v=rm[1])[2].m
           for top in (3, 1)}
    add(g, "SREH0-3km", srh[3], "m²/s²", "{:.0f}", "storm-relative helicity 0–3 km, Bunkers right-mover")
    add(g, "SREH0-1km", srh[1], "m²/s²", "{:.0f}", "storm-relative helicity 0–1 km, Bunkers right-mover")
    add(g, "EHI0-3km", sbcape.m * srh[3] / 160000, "", "{:.1f}", "energy-helicity index: SBCAPE × SRH(0–3 km) / 160 000")
    stp = mpcalc.significant_tornado(sbcape, lcl_h * units.m, srh[1] * units("m^2/s^2"), shear[6] * units("m/s"))
    add(g, "STP", stp, "", "{:.1f}", "significant tornado parameter, fixed layer (SPC; uses the LCL height, not pressure)")
    # BRN: CAPE over half the squared difference of the density-weighted 0-6 km and 0-500 m mean winds (Weisman & Klemp 1982)
    rho = mpcalc.density(P, T, mpcalc.mixing_ratio_from_relative_humidity(P, T, mpcalc.relative_humidity_from_dewpoint(T, Td)))
    mean = {}
    for top in (6000, 500):
        k = H.m <= top
        mean[top] = [np.trapezoid((rho * c)[k].m, H[k].m) / np.trapezoid(rho[k].m, H[k].m) for c in (U, V)]
    brn_shear = 0.5 * ((mean[6000][0] - mean[500][0]) ** 2 + (mean[6000][1] - mean[500][1]) ** 2)
    add(g, "BRN", sbcape.m / brn_shear if sbcape.m > 0 else None, "", "{:.1f}",
        "bulk Richardson number: CAPE / ½|mean wind 0–6 km − mean wind 0–500 m|²")
    scp = mpcalc.supercell_composite(mucape, srh[3] * units("m^2/s^2"), shear[6] * units("m/s"))
    add(g, "SCP", scp, "", "{:.1f}", "supercell composite, fixed layer: MUCAPE, SRH 0–3 km, shear 0–6 km in place of the effective layer")

    tab = pd.DataFrame(rows, columns=["group", "name", "value", "units", "fmt", "definition"])
    tab.attrs["storm_motion"] = (rm[0].m, rm[1].m)
    tab.attrs["mu_profile"] = (p[mu_i:], mu_prof.to("degC").m)
    return tab


def format_value(row):
    """'name = value units' for one row of `sounding_indices`, with '–' for an index that could not be computed."""
    val = "–" if not np.isfinite(row.value) else row.fmt.format(row.value)
    return f"{row.name} = {val} {row.units}".rstrip()
