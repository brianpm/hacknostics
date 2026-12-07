"""NCL-style vector glyphs that matplotlib's `quiver` does not draw: line arrows with a head that scales with length, and filled arrows built from NCL's shape fractions.

Both work in *data units*, so draw them on an axes with `aspect="equal"` (or accept that arrows are stretched like the axes).
"""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection


def _lengths(u, v, ref_mag, ref_len, min_frac):
    """Arrow length in data units: |V|/ref_mag * ref_len, but never shorter than min_frac * ref_len (NCL's vcMinFracLengthF)."""
    mag = np.hypot(u, v)
    return np.maximum(mag / ref_mag, min_frac) * ref_len, mag


def line_arrows(ax, x, y, u, v, ref_mag, ref_len, min_frac=0.0, head_min=None, head_max=None, head_angle=22.0, array=None, color="black", cmap=None, norm=None, lw=1.0, **kw):
    """Draw each vector as a shaft and two head strokes (NCL's `LineArrow`), tail at (x, y).

    The head length goes from `head_min` (shortest arrow) to `head_max` (longest) in data units, so passing the same value for both
    gives uniformly sized heads (`vcLineArrowHeadMinSizeF = vcLineArrowHeadMaxSizeF`). Returns the LineCollection; `array` colours the arrows."""
    x, y, u, v = (np.ravel(a).astype(float) for a in (x, y, u, v))
    ln, mag = _lengths(u, v, ref_mag, ref_len, min_frac)
    th = np.arctan2(v, u)
    tip_x, tip_y = x + ln * np.cos(th), y + ln * np.sin(th)
    head_min = ref_len * 0.25 if head_min is None else head_min
    head_max = ref_len * 0.5 if head_max is None else head_max
    rel = (ln - ln.min()) / max(np.ptp(ln), 1e-12)
    hl = head_min + (head_max - head_min) * rel
    a = np.deg2rad(head_angle)
    segs = []
    for sign in (0, 1, -1):
        if sign == 0:
            segs.append(np.stack([np.column_stack([x, y]), np.column_stack([tip_x, tip_y])], axis=1))
        else:
            hx, hy = tip_x - hl * np.cos(th + sign * a), tip_y - hl * np.sin(th + sign * a)
            segs.append(np.stack([np.column_stack([tip_x, tip_y]), np.column_stack([hx, hy])], axis=1))
    segments = np.concatenate(segs)
    lc = LineCollection(segments, linewidths=lw, capstyle="round", **kw)
    if array is not None:
        lc.set_array(np.tile(np.asarray(array, float).ravel(), 3))
        lc.set_cmap(cmap)
        if norm is not None:
            lc.set_norm(norm)
    else:
        lc.set_color(color)
    ax.add_collection(lc)
    ax.autoscale_view()
    return lc


def fill_arrows(ax, x, y, u, v, ref_mag, ref_len, min_frac=0.0, width=0.15, head_x=1.0, head_interior_x=0.5, head_y=0.15,
                array=None, cmap=None, norm=None, facecolor="black", edgecolor="black", lw=0.5, **kw):
    """Filled arrows (NCL's `vcFillArrowsOn`): `width` is the shaft width as a fraction of `ref_len`; `head_x` the tip, `head_interior_x` the inner corners of the head
    and `head_y` its half width, as fractions of the arrow's own length (x) and of `ref_len` (y). Mapping NCL's `vcFillArrow*` fractions
    this way is an approximation made from NCL's documentation. Returns the PolyCollection."""
    x, y, u, v = (np.ravel(a).astype(float) for a in (x, y, u, v))
    ln, mag = _lengths(u, v, ref_mag, ref_len, min_frac)
    th = np.arctan2(v, u)
    w, hy = width * ref_len / 2, head_y * ref_len
    shape = np.array([(0, -w), (head_interior_x, -w), (head_interior_x, -hy), (head_x, 0), (head_interior_x, hy), (head_interior_x, w), (0, w)])
    polys = []
    for xi, yi, li, ti in zip(x, y, ln, th):
        px = shape[:, 0] * li
        py = shape[:, 1]
        c, s = np.cos(ti), np.sin(ti)
        polys.append(np.column_stack([xi + px * c - py * s, yi + px * s + py * c]))
    pc = PolyCollection(polys, linewidths=lw, edgecolors=edgecolor, **kw)
    if array is not None:
        pc.set_array(np.asarray(array, float).ravel())
        pc.set_cmap(cmap)
        if norm is not None:
            pc.set_norm(norm)
    else:
        pc.set_facecolor(facecolor)
    ax.add_collection(pc)
    ax.autoscale_view()
    return pc
