"""Gaussian point splatting for one 2D Gaussian: the math behind Tutorial 12 (2026-12-03).

Rijsdijk, Peters, Weinmann and Marroquim, "Gaussian Point Splatting", ACM TOG 45(4) (SIGGRAPH 2026).
Instead of alpha-blending a Gaussian, GPS splats opaque, pixel-sized points sampled from it: a pixel
turns black if at least one point lands on it. This file covers the paper's Fig. 3 for one opaque
Gaussian on a 40 x 40 pixel grid.

    naive       N points drawn from the Gaussian itself. Pixel j turns black with probability
                1 - (1 - q_j)^N, where q_j is the Gaussian's probability mass inside pixel j.
                Points that land on an already black pixel are wasted, so the centre stays too light.
    corrected   points drawn from the density p(x) ~ -ln(1 - alpha(x)), and a Poisson count with mean
                lambda = 2 pi sigma1 sigma2 Li2(o) / A. Then P(no point in pixel j) = exp(-lambda q_j)
                = 1 - alpha_j exactly (paper Eqs. 1-3).

The radius is drawn by inverting the radial CDF: u = Li2^-1(xi Li2(o)) is the opacity at the sampled
radius, so r = sqrt(-2 ln(u / o)) (paper Sec. 3.4 and Appendix B). The naive radius is the Box-Muller
one, r = sqrt(-2 ln xi).

Run  python gps_lib.py  to check the formulas numerically.
"""
import numpy as np
from scipy.special import spence

G = 40                  # pixels per side
CENTER = 20.5           # the Gaussian's mean, in pixel units: the middle of pixel (20, 20)
LI2_1 = np.pi ** 2 / 6  # Li2(1)


def li2(z):
    """The dilogarithm Li2(z) = z + z^2/4 + z^3/9 + ...  (scipy's spence(x) is Li2(1 - x))."""
    return spence(1.0 - np.asarray(z, dtype=float))


_LI2_T = np.linspace(0.0, 1.0, 4097)
_LI2_Y = li2(_LI2_T)


def li2_inv(y):
    """Inverse of Li2 on [0, 1], by interpolating a table (Li2 is increasing there)."""
    return np.interp(y, _LI2_Y, _LI2_T)


class Shape:
    """One 2D Gaussian: geometric-mean size sqrt(s1 s2), anisotropy s1 / s2, rotation phi, opacity o."""

    def __init__(self, size=5.66, aniso=2.0, phi=30.0, opacity=1.0):
        self.size, self.aniso, self.phi, self.opacity = size, aniso, phi, opacity

    @property
    def s1(self):
        return self.size * np.sqrt(self.aniso)

    @property
    def s2(self):
        return self.size / np.sqrt(self.aniso)

    def _cs(self):
        a = np.radians(self.phi)
        return np.cos(a), np.sin(a)

    def mahal(self, dx, dy):
        """Squared Mahalanobis distance (x - mu)^T Sigma^-1 (x - mu) for offsets from the mean."""
        c, s = self._cs()
        u, v = c * dx + s * dy, -s * dx + c * dy
        return (u / self.s1) ** 2 + (v / self.s2) ** 2

    def alpha(self, x, y):
        """Opacity at pixel coordinates (x, y)."""
        return self.opacity * np.exp(-0.5 * self.mahal(x - CENTER, y - CENTER))

    def to_screen(self, r, theta):
        """Polar coordinates in the Gaussian's own frame (units of sigma) -> pixel coordinates."""
        c, s = self._cs()
        z1, z2 = self.s1 * r * np.cos(theta), self.s2 * r * np.sin(theta)
        return np.stack([CENTER + c * z1 - s * z2, CENTER + s * z1 + c * z2], axis=-1)


def lam_naive(shape):
    """Points that make the mean pixel expect alpha hits: the integral of alpha = 2 pi s1 s2 o (A = 1)."""
    return 2 * np.pi * shape.s1 * shape.s2 * shape.opacity


def lam_corrected(shape):
    """Paper Eq. 3: lambda = integral of -ln(1 - alpha) = 2 pi s1 s2 Li2(o) (A = 1)."""
    return 2 * np.pi * shape.s1 * shape.s2 * float(li2(shape.opacity))


def pixel_tables(shape):
    """Per-pixel quantities, each a (G, G) array indexed [row, col]:

    q_naive   probability that one naive point lands in the pixel (the Gaussian's mass there)
    q_corr    probability that one corrected point lands in the pixel
    target    the opacity the pixel should have: 1 - exp(-pixel average of -ln(1 - alpha)). For
              Gaussians much larger than a pixel this is alpha at the pixel; for smaller ones it is
              the pixel average GPS aims for (3DGS samples alpha at the pixel centre instead: the
              paper's "differences in aliasing").
    """
    sb = int(np.clip(np.ceil(3.0 / shape.s2), 8, 40))
    sb += sb % 2                             # even: no sample lands exactly on the mean
    xs = (np.arange(G)[:, None] + (np.arange(sb) + 0.5) / sb).ravel()
    X, Y = np.meshgrid(xs, xs)               # Y varies along rows
    a = np.minimum(shape.alpha(X, Y), 1 - 1e-12)
    block = lambda f: f.reshape(G, sb, G, sb).mean(axis=(1, 3))
    a_avg = block(a)
    m_avg = block(-np.log1p(-a))
    return dict(q_naive=a_avg / lam_naive(shape),
                q_corr=m_avg / lam_corrected(shape),
                target=1 - np.exp(-m_avg))


def sample_naive(shape, n, rng):
    """n points from the Gaussian itself (Box-Muller radius)."""
    r = np.sqrt(-2 * np.log1p(-rng.random(n)))
    return shape.to_screen(r, 2 * np.pi * rng.random(n))


def sample_corrected(shape, n, rng):
    """n points from the density ~ -ln(1 - alpha) by inverse-CDF sampling of the radius."""
    o = shape.opacity
    u = li2_inv((1 - rng.random(n)) * li2(o))          # the opacity at the sampled radius
    r = np.sqrt(np.maximum(0.0, -2 * np.log(np.maximum(u, 1e-300) / o)))
    return shape.to_screen(r, 2 * np.pi * rng.random(n))


def hits(points):
    """(G, G) bool: pixels with at least one point, indexed [row, col]."""
    out = np.zeros((G, G), dtype=bool)
    if len(points):
        ij = np.floor(points).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < G) & (ij[:, 1] >= 0) & (ij[:, 1] < G)
        out[ij[ok, 1], ij[ok, 0]] = True
    return out


def p_black_fixed(q, n):
    """Fixed count: every one of the n points misses the pixel with probability (1 - q)^n."""
    return 1 - (1 - q) ** n


def p_black_poisson(q, lam):
    """Poisson count with mean lambda: P(no point) = sum_n e^-lam lam^n / n! (1 - q)^n = e^(-lam q)."""
    return 1 - np.exp(-lam * q)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    print(f'Li2(1) = {float(li2(1.0)):.6f} (pi^2/6 = {LI2_1:.6f}),  Li2^-1(Li2(0.7)) = {float(li2_inv(li2(0.7))):.4f}')
    for size, aniso, phi in [(5.66, 1.0, 0.0), (5.66, 2.0, 30.0), (5.66, 4.0, 45.0), (2.0, 2.0, 30.0),
                             (0.8, 2.0, 30.0), (0.5, 2.0, 30.0), (0.3, 2.0, 30.0), (0.2, 2.0, 30.0)]:
        sh = Shape(size, aniso, phi)
        t = pixel_tables(sh)
        ln, lc = lam_naive(sh), lam_corrected(sh)
        naive = p_black_fixed(t['q_naive'], round(ln))
        pois = p_black_poisson(t['q_corr'], lc)
        fixed = p_black_fixed(t['q_corr'], round(lc))
        print(f'size {size:4.2f} aniso {aniso:3.1f}: lambda naive {ln:7.2f} corrected {lc:7.2f} | max gap: naive '
              f'{np.abs(naive - t["target"]).max():.3f}  corrected+fixed {np.abs(fixed - t["target"]).max():.3f}  '
              f'corrected+Poisson {np.abs(pois - t["target"]).max():.4f} | mass on the grid {t["q_corr"].sum():.3f}')
    # Monte Carlo: the black frequency of sampled renders matches the formulas
    for size in (5.66, 0.5):
        sh = Shape(size, 2.0, 30.0)
        t, lc = pixel_tables(sh), lam_corrected(sh)
        acc_p, acc_n, runs = np.zeros((G, G)), np.zeros((G, G)), 4000
        for _ in range(runs):
            acc_p += hits(sample_corrected(sh, rng.poisson(lc), rng))
            acc_n += hits(sample_naive(sh, round(lam_naive(sh)), rng))
        print(f'Monte Carlo, size {size}: corrected+Poisson vs formula {np.abs(acc_p / runs - p_black_poisson(t["q_corr"], lc)).max():.3f}, '
              f'naive vs formula {np.abs(acc_n / runs - p_black_fixed(t["q_naive"], round(lam_naive(sh)))).max():.3f} '
              f'(sampling noise ~{2 * np.sqrt(0.25 / runs):.3f})')
