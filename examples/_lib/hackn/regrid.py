"""NCL regridding functions with no ready-made counterpart: spherical-harmonic and conservative remapping.

`python -m hackn.regrid` runs the self-check.
"""
import numpy as np
from scipy.special import assoc_legendre_p_all


def gauss_lat(nlat):
    """Gaussian latitudes (degrees, south to north) and weights: NCL latGau / latGauWgt."""
    z, w = np.polynomial.legendre.leggauss(nlat)
    return np.rad2deg(np.arcsin(z)), w


def spectral(field, lat_in, lat_out, nlon_out, ntrunc=None):
    """Spherical-harmonic regridding (NCL g2gsh, g2fsh, f2fsh, f2gsh), triangular truncation.

    `field` is (..., lat, lon) on evenly spaced longitudes starting at the same meridian as the output.
    For each zonal wavenumber m the Fourier coefficient is fitted to Legendre functions of degree m..ntrunc by
    area-weighted least squares, which on a Gaussian grid is exactly Gaussian quadrature.
    ponytail: dense solve per m, fine to a few hundred latitudes; use pyshtools/shtns beyond that.
    """
    field = np.asarray(field, float)
    lat_in, lat_out = np.asarray(lat_in, float), np.asarray(lat_out, float)
    nlon_in = field.shape[-1]
    if ntrunc is None:
        ntrunc = min(len(lat_in) - 1, len(lat_out) - 1, (min(nlon_in, nlon_out) - 1) // 2)
    pin = assoc_legendre_p_all(ntrunc, ntrunc, np.sin(np.deg2rad(lat_in)), norm=True)[0]    # (n, m, lat)
    pout = assoc_legendre_p_all(ntrunc, ntrunc, np.sin(np.deg2rad(lat_out)), norm=True)[0]
    edges = np.r_[-90, (lat_in[1:] + lat_in[:-1]) / 2, 90]
    w = np.sqrt(np.abs(np.diff(np.sin(np.deg2rad(edges)))))
    if np.allclose(gauss_lat(len(lat_in))[0], lat_in, atol=0.1):
        w = np.sqrt(gauss_lat(len(lat_in))[1])
    fm = np.fft.rfft(field, axis=-1) / nlon_in
    lead = field.shape[:-2]
    out = np.zeros(lead + (len(lat_out), nlon_out // 2 + 1), complex)
    for m in range(ntrunc + 1):
        a = pin[m:, m].T * w[:, None]
        b = (fm[..., m] * w).reshape(-1, len(lat_in)).T
        coef = np.linalg.lstsq(a, b, rcond=None)[0]
        out[..., m] = (pout[m:, m].T @ coef).T.reshape(lead + (len(lat_out),))
    return np.fft.irfft(out * nlon_out, n=nlon_out, axis=-1)


def _edges(x, lo=None, hi=None):
    e = np.r_[1.5 * x[0] - 0.5 * x[1], (x[1:] + x[:-1]) / 2, 1.5 * x[-1] - 0.5 * x[-2]]
    return e if lo is None else np.clip(e, lo, hi)


def _overlap(src, dst):
    return np.clip(np.minimum.outer(dst[1:], src[1:]) - np.maximum.outer(dst[:-1], src[:-1]), 0, None)


def conservative(field, lat_in, lon_in, lat_out, lon_out):
    """Area-conserving remap between lat/lon grids (NCL area_conserve_remap): each output cell is the mean of the
    input cells it overlaps, weighted by overlap area. Coordinates ascending; longitude periodic. NaNs are skipped."""
    ey = lambda lat: np.sin(np.deg2rad(_edges(np.asarray(lat, float), -90, 90)))
    wy = _overlap(ey(lat_in), ey(lat_out))
    ex_in, ex_out = _edges(np.asarray(lon_in, float)), _edges(np.asarray(lon_out, float))
    wx = sum(_overlap(ex_in + shift, ex_out) for shift in (-360, 0, 360))
    good = np.isfinite(field)
    total = np.einsum("ji,...il,kl->...jk", wy, np.where(good, field, 0), wx, optimize=True)
    area = np.einsum("ji,...il,kl->...jk", wy, good.astype(float), wx, optimize=True)
    return np.where(area > 0, total / np.where(area > 0, area, 1), np.nan)


if __name__ == "__main__":
    lat_f = lambda la, n: np.add.outer(3 * np.sin(np.deg2rad(la)) ** 2, np.zeros(n)) + np.outer(
        np.cos(np.deg2rad(la)) ** 2, np.cos(2 * np.arange(n) * 2 * np.pi / n))
    g, reg = gauss_lat(32)[0], np.linspace(-90, 90, 37)
    for a, b in ((g, reg), (reg, g)):          # band-limited fields must be reproduced exactly
        np.testing.assert_allclose(spectral(lat_f(a, 64), a, b, 48), lat_f(b, 48), atol=1e-10)
    la, lo = np.arange(-89, 90, 2.0), np.arange(1, 360, 2.0)
    la2, lo2 = np.arange(-87.5, 90, 5.0), np.arange(2.5, 360, 5.0)
    f = np.random.default_rng(0).random((len(la), len(lo)))
    area = lambda x, y: np.average(np.average(x, axis=1), weights=np.diff(np.sin(np.deg2rad(_edges(y, -90, 90)))))
    np.testing.assert_allclose(area(conservative(f, la, lo, la2, lo2), la2), area(f, la), rtol=1e-12)
    print("hackn.regrid ok")
