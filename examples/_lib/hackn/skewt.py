"""NCL's skew-T chart (`skewt_func.ncl`: `skewT_BackGround`, `skewT_PlotData`) in matplotlib, for the NCL-look plots.

NCL does not draw on a log-pressure axis. It maps pressure and temperature to a flat plane and draws everything there:

    y = 132.182 - 44.061 log10(p)        x = 0.54 T + 0.90692 y        (p in hPa, T in °C)

so the chart is the USAF form DOD-WPC 9-16-1: isotherms at 45°, 1050 to 100 hPa, with a notch cut out of the right edge above
400 hPa. The functions here draw in the same (x, y) plane on an ordinary matplotlib Axes, so each NCL option has a keyword.
For a real skew-T in Python use MetPy's `metpy.plots.SkewT`, as the "better" plots in the examples do.

    fig, ax = plt.subplots(figsize=(8, 8.5))
    background(ax, title="Default Skew-T")
    info = plot_data(ax, p, tc, tdc, z, wspd, wdir)
"""
import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
from matplotlib.patches import Polygon
from metpy.units import units
from scipy.interpolate import CubicSpline

# --- the transform and the frame -----------------------------------------------------------------------------------------
def skewty(p):
    """y coordinate of pressure `p` (hPa)."""
    return 132.182 - 44.061 * np.log10(p)


def skewtx(t, y):
    """x coordinate of temperature `t` (°C) at height `y` = skewty(p)."""
    return 0.54 * np.asarray(t) + 0.90692 * np.asarray(y)


XMIN, XMAX = -19.0, 27.1                     # left and right edges
YBOT, YTOP = -0.935, 44.061                  # skewty(1050), skewty(100)
FRAME_X = [XMIN, XMIN, XMAX, XMAX, 18.60, 18.6, XMIN]
FRAME_Y = [YTOP, YBOT, YBOT, 9.0, 17.53, YTOP, YTOP]
PRES = np.array([1050., 1000, 850, 700, 500, 400, 300, 250, 200, 150, 100])
XPR = [27.1, 27.1, 27.1, 27.1, 22.83, 18.6, 18.6, 18.6, 18.6, 18.6, 18.6]

# U.S. Standard Atmosphere, 0-16 km (NCL's table)
ZSA = np.arange(17.0)
PSA = np.array([1013.25, 898.71, 794.90, 700.99, 616.29, 540.07, 471.65, 410.46, 355.82, 307.24, 264.19,
                226.31, 193.93, 165.33, 141.35, 120.86, 103.30])
TSA = np.array([15.0, 8.5, 2.0, -4.5, -11.0, -17.5, -24.0, -30.5, -37.0, -43.5, -50.0,
                -56.5, -56.5, -56.5, -56.5, -56.5, -56.5])
_P_OF_ZKM = CubicSpline(ZSA, PSA)            # NCL's ftcurv (a tension spline); a cubic spline is close enough here
F2M = 1 / 3.2808

TAN, GREEN = "tan", "lime"


# --- the curves of the background (NCL's THERMO routines) ------------------------------------------------------------------
def tda(theta, p):
    """Temperature (°C) at `p` on the dry adiabat of potential temperature `theta` (°C)."""
    return (theta + 273.15) * (np.asarray(p) / 1000.0) ** 0.288 - 273.15


def tmr(w, p):
    """Temperature (°C) at which the saturation mixing ratio is `w` (g/kg) at `p` (hPa): NCL's tmr (Stipanuk 1973)."""
    x = np.log10(w * p / (622.0 + w))
    return 10 ** (0.0498646455 * x + 2.4082965) - 280.23475 + 38.9114 * (10 ** (0.0915 * x) - 1.2035) ** 2


def satlft(thw, p):
    """Temperature (°C) at pressures `p` on the moist adiabat whose temperature at 1000 hPa is `thw` (°C)."""
    p = np.atleast_1d(np.asarray(p, float))
    t = mpcalc.moist_lapse(p * units.hPa, thw * units.degC, reference_pressure=1000 * units.hPa)
    return np.atleast_1d(t.to("degC").m)


# --- background ------------------------------------------------------------------------------------------------------------
def background(ax, title="", *, fahrenheit=True, color_fill=False, fill_color="palegreen", height_scale=False,
               height_ft=True, draw_wind=True, color_lines=True, xlabel=None, ylabel="P (hPa)", label_size=11,
               title_size=20, title_x=0.30):
    """Draw NCL's skew-T background (`skewT_BackGround`) on `ax`. Keyword names follow the NCL options:
    `DrawFahrenheit`, `DrawColAreaFill`, `DrawColAreaColor`, `DrawHeightScale`, `DrawHeightScaleFt`, `DrawWind`, `DrawColLine`.
    Returns the frame polygon (use it as a clip path)."""
    tan, green = (TAN, GREEN) if color_lines else ("k", "k")
    xmax = skewtx(55.0, skewty(1013.0)) if height_scale else XMAX
    ax.set_xlim(XMIN, xmax)
    ax.set_ylim(YBOT, YTOP)
    for s in ax.spines.values():
        s.set_visible(False)
    frame = Polygon(np.c_[FRAME_X, FRAME_Y], closed=True, fill=False, ec="k", lw=0.8, zorder=5)
    ax.add_patch(frame)
    clip = dict(clip_path=frame, clip_on=True)

    temp = np.arange(-100.0, 51, 10)
    if color_fill:                                                   # bands between alternate isotherms
        yb, yt = skewty(1100.0), skewty(90.0)
        for i in range(0, len(temp) - 1, 2):
            t0, t1 = temp[i], temp[i + 1]
            band = Polygon([(skewtx(t0, yb), yb), (skewtx(t1, yb), yb), (skewtx(t1, yt), yt), (skewtx(t0, yt), yt)],
                           fc=fill_color, ec="none", zorder=0)
            ax.add_patch(band)
            band.set_clip_path(frame)

    # isotherms, labelled in °C at their upper ends
    lendt = [132, 181, 247, 337, 459, 625, 855] + [1050] * 9
    rendt = [100] * 7 + [135, 185, 251, 342, 430, 500, 580, 730, 993]
    for t, pl, pr in zip(temp[:-2], lendt, rendt):
        y = skewty(np.array([pl, pr], float))
        ax.plot(skewtx(t, y), y, color=tan, lw=1.2, zorder=1, **clip)
        ax.text(skewtx(t, y[1]) + 0.625, y[1] + 0.55, f"{int(t)}", color=tan, rotation=45, fontsize=label_size + 1,
                ha="center", va="center", clip_on=True)
    for p, xr in zip(PRES, XPR):                                     # isobars
        ax.plot([XMIN, xr], [skewty(p)] * 2, color=tan, lw=1.2, zorder=1)

    for w in [20.0, 12, 8, 5, 3, 2, 1]:                              # saturation mixing ratio, dashed
        ptop = 440.0 if w == 20 else 400.0
        y = skewty(np.array([1000.0, ptop]))
        x = skewtx([tmr(w, 1000.0), tmr(w, ptop)], y)
        ax.plot(x, y, color=green, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(x[0] - 0.25, y[0] - 0.45, f"{int(w)}", color=green, rotation=65, fontsize=label_size - 3, ha="center", va="center")

    theta = np.arange(-30.0, 171, 10)                                # dry adiabats, 10 hPa steps, labelled at the top
    lendth = [880, 670, 512, 388, 292, 220, 163, 119] + [100] * 13
    rendth = [1050] * 8 + [1003, 852, 728, 618, 395, 334, 286, 245, 210, 180, 155, 133, 115]
    for th, pl, pr in zip(theta, lendth, rendth):
        p = np.append(np.arange(pl, pr, 10.0), pr)
        y = skewty(p)
        x = skewtx(tda(th, p), y)
        if th < 170:
            ax.plot(x[1:], y[1:], color=tan, lw=1.2, zorder=1)
            yl = skewty(pl + 5.0)
            ax.text(skewtx(tda(th, pl + 5.0), yl), yl, f"{int(th)}", color=tan, rotation=-60, fontsize=label_size - 2,
                    ha="center", va="center")
        else:
            ax.plot(x, y, color=tan, lw=1.2, zorder=1)

    p = np.arange(1050.0, 239, -10)                                  # moist adiabats, 1050 to 240 hPa
    for thw in [32.0, 28, 24, 20, 16, 12, 8]:
        y = skewty(p)
        ax.plot(skewtx(satlft(thw, p), y), y, color=green, lw=1.2, zorder=1)
        yl = skewty(235.0)
        ax.text(skewtx(satlft(thw, 237.5)[0], yl), yl, f"{int(thw)}", color=green, fontsize=label_size, ha="center", va="bottom")

    y = skewty(PSA)                                                  # standard atmosphere
    ax.plot(skewtx(TSA, y), y, color=tan, lw=0.8, zorder=1)

    if draw_wind:                                                    # the staff for wind barbs
        xw = skewtx(45.0, skewty(1013.0))
        pw = PRES.copy()
        pw[0] = 1013.0
        ax.plot([xw] * len(pw), skewty(pw), color="k", lw=0.6, zorder=2)
        ax.plot([xw] * (len(pw) - 1), skewty(pw[1:]), "o", mfc="none", mec="k", ms=4, mew=0.6, zorder=2)
        zft = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50.0])
        ax.plot([xw] * len(zft), skewty(_P_OF_ZKM(zft * F2M)), "o", color="k", ms=4.5, zorder=2)

    # axes: pressure labels on the left (no ticks), temperature ticks along the bottom
    ax.set_yticks(skewty(PRES[1:]), [f"{int(p)}" for p in PRES[1:]])
    ax.tick_params(axis="y", length=0, labelsize=label_size + 1)
    tc = (np.arange(-20, 101, 20) - 32) * 0.55555 if fahrenheit else np.arange(-30.0, 41, 10)
    labels = np.arange(-20, 101, 20) if fahrenheit else tc.astype(int)
    ax.set_xticks(skewtx(tc, skewty(1050.0)), [f"{int(v)}" for v in labels])
    ax.tick_params(axis="x", length=6, width=1.5, direction="out", labelsize=label_size + 1)
    ax.set_xlabel(xlabel if xlabel is not None else ("Temperature (F)" if fahrenheit else "Temperature (C)"), fontsize=label_size)
    ax.set_ylabel(ylabel, fontsize=label_size, labelpad=2)

    if height_scale:                                                 # heights in the standard atmosphere on the right
        zr = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50.0]) if height_ft else np.arange(17.0)
        pr = _P_OF_ZKM(zr * F2M if height_ft else zr)
        ax2 = ax.twinx()
        ax2.set_ylim(YBOT, YTOP)
        ax2.set_yticks(skewty(pr), [f"{int(v)}" for v in zr])
        ax2.tick_params(axis="y", length=6, width=1.5, labelsize=label_size + 1)
        for s in ("top", "bottom", "left"):
            ax2.spines[s].set_visible(False)
        ax2.set_ylabel("Height (1000 Feet)" if height_ft else "Height (Km)", fontsize=label_size + 2, rotation=270, labelpad=16)
    if title:
        ax.set_title(title, fontsize=title_size, x=title_x, pad=title_size * 0.6 + 8)
    return frame


# --- data ------------------------------------------------------------------------------------------------------------------
def _barbs(ax, x, p, spd, wdir, color, lw, hemisphere, length=6.5):
    rad = np.deg2rad(wdir)
    u, v = -spd * np.sin(rad), -spd * np.cos(rad)                   # meteorological direction: where the wind comes from
    ax.barbs(np.full(len(p), x), skewty(p), u, v, color=color, length=length, linewidth=0.8 * lw, zorder=6,
             flip_barb=hemisphere == "SH", clip_on=False)


def showalter(p, tc, tdc):
    """Showalter index: 500 hPa temperature minus that of a parcel lifted from 850 hPa. MetPy's `showalter_index` fails when the
    sounding starts above 850 hPa (a high station); like NCL, extrapolate T and Td linearly in log p to 850 hPa then."""
    P, T, Td = p * units.hPa, tc * units.degC, tdc * units.degC
    if p.max() >= 850:
        return float(np.squeeze(mpcalc.showalter_index(P, T, Td).m))
    lp = np.log(p)
    t850, td850 = (np.polyval(np.polyfit(lp[:2], a[:2], 1), np.log(850.0)) for a in (tc, tdc))
    tp = mpcalc.parcel_profile(np.array([850.0, 500.0]) * units.hPa, t850 * units.degC, td850 * units.degC)[1].to("degC").m
    return float(np.interp(np.log(500.0), lp[::-1], tc[::-1]) - tp)


def thermo_info(p, tc, tdc, parcel=0):
    """NCL's ThermoInfo quantities for a parcel lifted from level `parcel`, computed with MetPy: LCL pressure (hPa) and temperature
    (°C), Showalter index, precipitable water (cm), CAPE (J/kg), and the parcel temperature profile (°C), LFC and EL (hPa)."""
    P, T, Td = p * units.hPa, tc * units.degC, tdc * units.degC
    plcl, tlcl = mpcalc.lcl(P[parcel], T[parcel], Td[parcel])
    prof = mpcalc.parcel_profile(P[parcel:], T[parcel], Td[parcel])
    cape, _ = mpcalc.cape_cin(P[parcel:], T[parcel:], Td[parcel:], prof)
    lfc, _ = mpcalc.lfc(P[parcel:], T[parcel:], Td[parcel:], prof)
    el, _ = mpcalc.el(P[parcel:], T[parcel:], Td[parcel:], prof)
    return dict(plcl=plcl.m, tlcl=tlcl.to("degC").m, shox=showalter(p, tc, tdc),
                pwat=mpcalc.precipitable_water(P, Td).to("cm").m, cape=cape.m, tparcel=prof.to("degC").m,
                p_parcel=p[parcel:], lfc=lfc.m, el=el.m)


def plot_data(ax, p, tc, tdc, z=None, wspd=None, wdir=None, *, print_z=True, thermo=True, plot_cape=True, parcel=0, wthin=2,
              col_temperature="k", col_dewpt="royalblue", col_cape="red", col_wind=None, col_info="sienna", ls_dewpt="-",
              lw=3, xp_wind=45.0, height_winds=None, barb_lw=1.0, hemisphere="NH", info_size=11, z_size=10,
              barb_length=6.5):
    """Draw a sounding on a `background` (NCL's `skewT_PlotData`). Keyword names follow the NCL `dataOpts`: `PrintZ`, `ThermoInfo`,
    `Cape`, `Parcel`, `Wthin`, `colTemperature`, `colDewPt`, `colCape`, `colWindP`, `linePatternDewPt`, `xpWind`,
    `DrawWindBarbThk`, `hemisphere`; `info_size`, `z_size`, `barb_length` scale the text and barbs for small panels; `height_winds=(height_m, speed, direction)` is `PlotWindH` with `Height`/`Hspd`/`Hdir`.
    Note NCL's default `Wthin = 2` draws every second barb. Returns the `thermo_info` dict (or None)."""
    p, tc, tdc = (np.asarray(a, float) for a in (p, tc, tdc))
    ok = np.isfinite(p) & np.isfinite(tc) & np.isfinite(tdc) & (p >= 100)
    y = skewty(p[ok])
    ax.plot(skewtx(tc[ok], y), y, color=col_temperature, lw=lw, zorder=4)
    ax.plot(skewtx(tdc[ok], y), y, color=col_dewpt, lw=lw, ls=ls_dewpt, zorder=4)

    info = None
    if thermo:
        info = thermo_info(p[ok], tc[ok], tdc[ok], parcel)
        txt = (f"Plcl={int(info['plcl'] + 0.5)} Tlcl[C]={int(info['tlcl'] + 0.5)} Shox={int(info['shox'] + 0.5)} "
               f"Pwat[cm]={int(info['pwat'] + 0.5)} Cape[J]= {int(info['cape'])}")
        ax.text(0.5, 1.005, txt, transform=ax.transAxes, color=col_info, fontsize=info_size, ha="center", va="bottom")
        if plot_cape and info["cape"] > 0:
            pp = info["p_parcel"]
            m = (pp <= info["lfc"] + 1e-6) & (pp >= info["el"] - 1e-6)
            m[np.flatnonzero(m)[0] - 1] = True                      # NCL starts the line at the level below the LFC
            yp = skewty(pp[m])
            ax.plot(skewtx(info["tparcel"][m], yp), yp, color=col_cape, lw=1.2, ls=(0, (6, 4)), zorder=4)

    if print_z and z is not None:
        z = np.asarray(z, float)
        x = skewtx(-30.0, skewty(1000.0))
        for pk, zk in zip(p, z):
            if pk in (1000, 850, 700, 500, 400, 300, 250, 200, 150, 100) and np.isfinite(zk):
                ax.text(x, skewty(pk), f"{int(zk)}", fontsize=z_size, va="center", ha="center", zorder=6)

    col_wind = col_wind or col_temperature
    xw = skewtx(xp_wind, skewty(1013.0))
    if wspd is not None and wdir is not None:
        wspd, wdir = np.asarray(wspd, float), np.asarray(wdir, float)
        idw = np.flatnonzero(np.isfinite(p) & (p >= 100) & np.isfinite(wspd) & np.isfinite(wdir))
        if wthin > 1:
            idw = idw[::wthin]
        if len(idw):
            _barbs(ax, xw, p[idw], wspd[idw], wdir[idw], col_wind, barb_lw, hemisphere, barb_length)
    if height_winds is not None:                                     # pibal winds at heights: height -> pressure with a spline
        h, s, d = (np.asarray(a, float) for a in height_winds)
        zz, pz = np.asarray(z, float), p
        okz = np.isfinite(zz) & np.isfinite(pz)
        ph = CubicSpline(zz[okz], pz[okz])(h)
        _barbs(ax, skewtx(45.0, skewty(1013.0)), ph, s, d, col_wind, barb_lw, hemisphere, barb_length)
    return info


def ncl_skewt(title="", figsize=(8.6, 9), **kw):
    """New figure with an NCL skew-T background. Returns (fig, ax)."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.09, right=0.93 if kw.get("height_scale") else 0.97, bottom=0.08, top=0.9)
    background(ax, title, **kw)
    return fig, ax
