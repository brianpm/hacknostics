"""NCL-style contour plots without a map: line contours, pattern shading, pressure/height axes."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def nice_levels(z, spacing=None):
    """Contour levels at multiples of `spacing`, or about ten "nice" ones (NCL's default behaviour)."""
    lo, hi = np.nanmin(z), np.nanmax(z)
    if spacing is None:
        return mpl.ticker.MaxNLocator(10, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return np.arange(np.ceil(lo / spacing), np.floor(hi / spacing) + 1) * spacing


def lines(ax, x, y, z, levels, zero_width=None, dash_negative=False, labels=True, color="black", **kw):
    """Labelled contour lines. `zero_width` = gsnContourZeroLineThicknessF, `dash_negative` = gsnContourNegLineDashPattern."""
    levels = np.asarray(levels)
    widths = [zero_width if zero_width and np.isclose(v, 0) else 0.7 for v in levels]
    styles = ["dashed" if dash_negative and v < 0 else "solid" for v in levels]
    cs = ax.contour(x, y, z, levels=levels, colors=color, linewidths=widths, linestyles=styles, **kw)
    if labels:
        ax.clabel(cs, fmt="%g", fontsize=7)
    return cs


def shade(ax, x, y, z, below=None, above=None, hatches=("///", "..."), **kw):
    """gsn_contour_shade with patterns: hatch where z < below and where z > above."""
    for lo, hi, hatch in ((-np.inf, below, hatches[0]), (above, np.inf, hatches[1])):
        if lo is None or hi is None:
            continue
        lo, hi = max(lo, np.nanmin(z) - 1), min(hi, np.nanmax(z) + 1)
        if lo < hi:
            ax.contourf(x, y, z, levels=[lo, hi], colors="none", hatches=[hatch], **kw)


def pressure_axis(ax, p, height=True, ticks=(1000, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 10)):
    """Log pressure (hPa) decreasing upwards, with approximate log-pressure height on the right (as gsn_csm_pres_hgt).
    Height uses z = 7 km * ln(1000/p), not NCL's standard-atmosphere table."""
    pmin, pmax = float(np.min(p)), float(np.max(p))
    ax.set_yscale("log")
    ax.set_ylim(pmax, pmin)
    ax.set_yticks([t for t in ticks if pmin <= t <= pmax])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylabel("Pressure (hPa)")
    if height:
        ax.tick_params(axis="y", which="both", right=False)
        r = ax.secondary_yaxis("right", functions=(lambda v: 7 * np.log(1000 / np.clip(v, 1e-3, None)), lambda z: 1000 * np.exp(-z / 7)))
        r.yaxis.set_major_locator(mpl.ticker.MaxNLocator(8, integer=True))
        r.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        r.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        r.set_ylabel("Height (km)")


def nice_mnmxintvl(lo, hi, max_levels, outer=False):
    """(min, max, spacing) like NCL's `nice_mnmxintvl`: the smallest "nice" spacing (1, 2, 2.5 or 5 times a power of ten) that
    gives at most `max_levels` levels between `lo` and `hi`. With `outer` the range is widened to whole spacings, else it is rounded
    inwards. This is written from NCL's documentation, not from its source, so the choice can differ from NCL's in edge cases."""
    raw = (hi - lo) / max_levels
    p = 10.0 ** np.floor(np.log10(raw))
    step = next(m * p for m in (1, 2, 2.5, 5, 10) if m * p >= raw)
    f = (np.floor, np.ceil) if outer else (np.ceil, np.floor)
    return f[0](lo / step) * step, f[1](hi / step) * step, step
