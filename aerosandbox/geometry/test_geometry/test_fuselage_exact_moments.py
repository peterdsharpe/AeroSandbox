"""The exact areas, volumes and moments of fuselages' superellipses (`aerosandbox.geometry._superellipse`)."""

import math
from typing import Any

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.geometry._superellipse import log_gamma

SHAPES = [0.7, 1, 1.5, 2, 3, 10, 100]


def test_log_gamma():
    """Lanczos's log-gamma is within 4e-15 of `math.lgamma()` (times max(1, lgamma)) from 1 to 1000."""
    x = onp.concatenate([onp.linspace(1, 3, 2001), onp.geomspace(3, 1000, 2000)])
    exact = onp.array([math.lgamma(v) for v in x])
    assert onp.all(onp.abs(log_gamma(x) - exact) <= 4e-15 * onp.maximum(1, onp.abs(exact)))


def _fuselage(shapes, tilt: bool = True, seed: int = 1) -> asb.Fuselage:
    rng = onp.random.default_rng(seed)
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(
                xyz_c=[1.3 * i, *(rng.uniform(-0.2, 0.2, 2) if tilt else (0, 0))],
                xyz_normal=[1, *(rng.uniform(-0.3, 0.3, 2) if tilt else (0, 0))],
                width=rng.uniform(0.5, 1.2),
                height=rng.uniform(0.5, 1.2),
                shape=shape,
                xyz_up=[0, rng.uniform(-0.3, 0.3), 1] if tilt else None,
            )
            for i, shape in enumerate(shapes)
        ]
    )


def _by_quadrature(fuselage: asb.Fuselage) -> onp.ndarray:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the straight loft, relative to the first center, from its
    parametrization X = C(t) + rho Q(t, theta) (`straight_loft_moments()`): by Gauss in t and rho (exact, as the
    integrand is a polynomial in them), and in theta, on each eighth of a turn, by tanh-sinh quadrature, after
    theta = axis + (pi/4) v^k with k >= 1/p, which makes the derivatives' singularities |cos|^(p - 1) bounded.
    """
    xsecs = fuselage._stack_xsecs()
    _, yg, zg = fuselage._compute_frames()
    C = xsecs.xyz_c - xsecs.xyz_c[0]
    widths: Any = xsecs.width
    heights: Any = xsecs.height
    U, V = yg * widths[:, None] / 2, zg * heights[:, None] / 2
    # The superellipses that each outline blends (one for a superellipse), and their shares in y and z
    n = len(fuselage.xsecs)
    shapes, y_sizes, z_sizes = ([onp.ones(n) * x for x in xs] for xs in xsecs._terms())
    y_shares, z_shares = ([x / onp.where(t == 0, 1, t) for x in sizes] for sizes, t in ((y_sizes, widths), (z_sizes, heights)))
    powers = [2 / s for s in shapes]
    gauss, gauss_weights = onp.polynomial.legendre.leggauss(4)
    gauss, gauss_weights = (gauss + 1) / 2, gauss_weights / 2
    tau = onp.linspace(-4, 4, 513)
    log_v = -onp.logaddexp(0, -onp.pi * onp.sinh(tau))  # Tanh-sinh on [0, 1], v = exp(log_v)
    v = onp.exp(log_v)
    log_v_weights = onp.log((tau[1] - tau[0]) * onp.pi * onp.cosh(tau)) + log_v - onp.logaddexp(0, onp.pi * onp.sinh(tau))
    total = onp.zeros(10)
    for i in range(len(fuselage.xsecs) - 1):
        k = max(1.0, 1 / min(min(p[i], p[i + 1]) for p in powers))
        log_delta = onp.log(onp.pi / 4) + k * log_v
        delta = onp.exp(log_delta)
        log_weights = log_v_weights + onp.log(onp.pi / 4 * k) + (k - 1) * log_v  # Of the derivatives, as logarithms
        small = (onp.sin(delta), log_delta + onp.log(onp.sinc(delta / onp.pi)))  # sin(delta), log(sin(delta))
        large = (onp.cos(delta), onp.log(onp.cos(delta)))
        for quarter in range(4):
            for sense in (1, -1):
                c, s = large, (sense * small[0], small[1])  # Exactly, from the axis: (value, log of its size)
                if sense < 0:  # The eighth before the next axis
                    c, s = (-s[0], s[1]), c
                for _ in range(quarter):
                    c, s = (-s[0], s[1]), c

                def outline(j):
                    cc = sum(a[j] * onp.sign(c[0]) * onp.exp(p[j] * c[1]) for p, a in zip(powers, y_shares))
                    ss = sum(b[j] * onp.sign(s[0]) * onp.exp(p[j] * s[1]) for p, b in zip(powers, z_shares))
                    dc = sum(  # Times the weights
                        -a[j] * p[j] * onp.exp((p[j] - 1) * c[1] + log_weights) * s[0] for p, a in zip(powers, y_shares)
                    )
                    ds = sum(b[j] * p[j] * onp.exp((p[j] - 1) * s[1] + log_weights) * c[0] for p, b in zip(powers, z_shares))
                    return onp.outer(cc, U[j]) + onp.outer(ss, V[j]), onp.outer(dc, U[j]) + onp.outer(ds, V[j])

                (q0, d0), (q1, d1) = outline(i), outline(i + 1)
                D = C[i + 1] - C[i]
                for t, wt in zip(gauss, gauss_weights):
                    q, dq = (1 - t) * q0 + t * q1, (1 - t) * d0 + t * d1
                    for r, wr in zip(gauss, gauss_weights):
                        x, y, z = (C[i] + t * D + r * q).T
                        jacobian = onp.sum((D + r * (q1 - q0)) * onp.cross(q, r * dq), axis=1)
                        f = [1 + 0 * x, x, y, z, x * x, y * y, z * z, x * y, y * z, x * z]
                        total += [wt * wr * onp.sum(jacobian * g) for g in f]
    return total


@pytest.mark.parametrize(
    "shapes",
    [[s, s] for s in SHAPES] + [[2, 3], [0.7, 10], [1.5, 2, 5, 100]],
)
def test_straight_loft_is_exact(shapes):
    """
    Volume, center and second moments of straight lofts between tilted superellipses, also of different shapes, match a
    quadrature of their surface to rounding (where the polygons of 360 points of 5.0's betas were off by 5e-5 to 5e-3).
    """
    fuselage = _fuselage(shapes)
    exact = onp.array([float(m) for m in fuselage._moments_of_straight_sections()[0]])
    reference = _by_quadrature(fuselage)
    assert onp.abs(exact - reference).max() < 2e-14 * onp.abs(reference).max()
    assert fuselage.volume() == pytest.approx(abs(reference[0]), rel=2e-15 * len(shapes))
    mass = fuselage.mass_properties(density=1.0)
    assert mass.mass == pytest.approx(fuselage.volume(), rel=1e-14)


def test_pieces_between_shapes_are_exact():
    """
    The pieces of `subdivide_sections()` between different shapes blend both superellipses (see `FuselageXSec._blend`):
    their moments match a quadrature of their surface to rounding, also tilted, and untilted (where they lie on the
    straight surface), those of the whole, in the inside to rounding and in the skin within its accuracy (each is within 5e-8 of the
    exact one between very different shapes; here up to 2.4e-7 apart).
    """
    tilted = _fuselage([1.5, 8, 3]).subdivide_sections(3)
    exact = onp.array([float(m) for m in tilted._moments_of_straight_sections()[0]])
    reference = _by_quadrature(tilted)
    assert onp.abs(exact - reference).max() < 2e-14 * onp.abs(reference).max()

    whole = _fuselage([0.7, 10, 2], tilt=False)
    for pieces in (whole.subdivide_sections(4), whole.subdivide_sections(2).subdivide_sections(3)):
        assert pieces.xsecs[1]._blend is not None
        for kind, rel in ((dict(density=1.0), 1e-13), (dict(areal_density=1.0), 5e-7)):
            m_whole, m_pieces = whole.mass_properties(**kind), pieces.mass_properties(**kind)
            assert m_pieces.mass == pytest.approx(m_whole.mass, rel=rel)
            assert onp.asarray(m_pieces.xyz_cg) == pytest.approx(onp.asarray(m_whole.xyz_cg), rel=rel, abs=rel)
            assert onp.asarray(m_pieces.inertia_tensor) == pytest.approx(
                onp.asarray(m_whole.inertia_tensor), rel=rel, abs=rel * onp.abs(m_whole.inertia_tensor).max()
            )


@pytest.mark.parametrize(
    "shapes, rel",
    [([s, s, s], 1e-8) for s in SHAPES] + [([2, 3, 2], 1e-8), ([1, 3, 3], 5e-8), ([0.7, 100, 10], 5e-8)],
)
def test_skin_converges(shapes, rel, monkeypatch):
    """
    The moments of the skin of tilted straight lofts, from a cross-section of zero size, are within the stated accuracy
    of the quadrature's limit (step 1/16 and 40 nodes in t), of the outlines' size times their largest.
    """
    import aerosandbox.geometry._superellipse as superellipse

    fuselage = _fuselage(shapes)
    fuselage.xsecs[0].width = fuselage.xsecs[0].height = 0
    found = onp.array([float(m) for m in superellipse.straight_loft_skin_moments(*fuselage._loft_axes())])
    monkeypatch.setattr(superellipse, "_SKIN_STEP", 1 / 16)
    monkeypatch.setattr(superellipse, "_SKIN_T_NODES", 40)
    superellipse._skin_nodes.cache_clear()
    try:
        reference = onp.array([float(m) for m in superellipse.straight_loft_skin_moments(*fuselage._loft_axes())])
    finally:
        superellipse._skin_nodes.cache_clear()
    assert onp.abs(found - reference).max() < rel * onp.abs(reference).max()


@pytest.mark.parametrize("shape", [0.7, 2, 15, 100, 1e4, math.inf])
def test_skin_for_an_unknown_shape(shape):
    """
    The nodes for a shape that is an unknown (one for all cross-sections), which serve every shape at once, give the
    skin within 1e-8 of those for the shape as a number, tilted and twisted, from a cross-section of zero size.
    """
    from aerosandbox.geometry._superellipse import straight_loft_skin_moments

    fuselage = _fuselage([shape] * 3)
    fuselage.xsecs[0].width = fuselage.xsecs[0].height = 0
    axes = fuselage._loft_axes()
    known = onp.array([float(m) for m in straight_loft_skin_moments(*axes)])
    unknown = onp.array([float(m) for m in straight_loft_skin_moments(*axes, _for_every_shape=True)])
    assert onp.abs(unknown - known).max() < 1e-8 * onp.abs(known).max()


@pytest.mark.parametrize("shape", [3.0, 100.0])
def test_skin_with_the_shape_a_variable(shape, monkeypatch):
    """
    With the shape a variable of an `Opti`, one for all cross-sections, the skin's mass and inertia are within 1e-8 of
    the quadrature's limit for the shape as a number (step 1/16 and 40 nodes in t).
    """
    import aerosandbox.geometry._superellipse as superellipse

    def skin(s):
        fuselage = _fuselage([s] * 3)
        fuselage.xsecs[0].width = fuselage.xsecs[0].height = 0
        mass = fuselage.mass_properties(areal_density=1.0)
        return [mass.mass, mass.x_cg, mass.Ixx, mass.Iyy, mass.Izz, mass.Ixz]

    opti = asb.Opti()
    x = opti.variable(init_guess=shape)
    opti.minimize((x - shape) ** 2)
    solution = opti.solve(verbose=False)
    found = onp.array([float(solution(v)) for v in skin(x)])
    monkeypatch.setattr(superellipse, "_SKIN_STEP", 1 / 16)
    monkeypatch.setattr(superellipse, "_SKIN_T_NODES", 40)
    superellipse._skin_nodes.cache_clear()
    try:
        reference = onp.array([float(v) for v in skin(shape)])
    finally:
        superellipse._skin_nodes.cache_clear()
    scale = onp.array([reference[0], 1, *[onp.abs(reference[2:5]).max()] * 4])  # Mass, length, inertia
    assert onp.all(onp.abs(found - reference) < 1e-8 * scale)


def test_skin_of_tilted_twisted_ellipses():
    """
    The skin of tilted and twisted straight lofts between ellipses, from a cross-section of zero size, matches an
    independent quadrature of |X_t x X_theta| from the points themselves (exponentially convergent, as the integrand
    is periodic and smooth in theta: the trapezoidal rule there, Gauss in t), within 1e-8 of the largest moment.
    """
    from aerosandbox.geometry._superellipse import straight_loft_skin_moments

    fuselage = _fuselage([2, 2, 2, 2])
    fuselage.xsecs[0].width = fuselage.xsecs[0].height = 0
    C, U, V, _ = fuselage._loft_axes()
    theta = onp.linspace(0, 2 * onp.pi, 512, endpoint=False)
    t, t_weights = onp.polynomial.legendre.leggauss(40)
    t, t_weights = (t + 1) / 2, t_weights / 2
    reference = onp.zeros(10)
    for k in range(len(fuselage.xsecs) - 1):
        def point(j: int) -> onp.ndarray:
            return C[j] + onp.outer(onp.cos(theta), U[j]) + onp.outer(onp.sin(theta), V[j])

        def tangent(j: int) -> onp.ndarray:
            return -onp.outer(onp.sin(theta), U[j]) + onp.outer(onp.cos(theta), V[j])

        for tt, wt in zip(t, t_weights):
            x, y, z = ((1 - tt) * point(k) + tt * point(k + 1)).T
            normal = onp.cross(point(k + 1) - point(k), (1 - tt) * tangent(k) + tt * tangent(k + 1))
            area = wt * 2 * onp.pi / len(theta) * onp.linalg.norm(normal, axis=1)
            reference += [onp.sum(area * f) for f in (1 + 0 * x, x, y, z, x * x, y * y, z * z, x * y, y * z, x * z)]
    found = onp.array([float(m) for m in straight_loft_skin_moments(C, U, V, onp.array([2.0] * 4))])
    assert onp.abs(found - reference).max() < 1e-8 * onp.abs(reference).max()


def test_cylinders_and_cones():
    """Closed forms of a circular cylinder and of a cone of square cross-sections, to rounding."""
    cylinder = asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.5) for x in (1, 3)])
    mass = cylinder.mass_properties(density=2.0)
    m = 2.0 * math.pi * 0.25 * 2
    assert [mass.mass, mass.x_cg, mass.Ixx, mass.Iyy] == pytest.approx(
        [m, 2, m * 0.25 / 2, m * (0.25 / 4 + 4 / 12)], rel=1e-14
    )
    # A pyramid of a square base a x a (a box: shape inf), height h: I about its axis, m a^2 / 10
    a, h = 0.8, 1.5
    pyramid = asb.Fuselage(
        xsecs=[asb.FuselageXSec(xyz_c=[0, 0, 0], width=0, height=0, shape=math.inf),
               asb.FuselageXSec(xyz_c=[h, 0, 0], width=a, height=a, shape=math.inf)]
    )
    mass = pyramid.mass_properties(density=1.0)
    assert [mass.mass, mass.x_cg, mass.Ixx] == pytest.approx([a * a * h / 3, 3 * h / 4, a**4 * h / 30], rel=1e-14)


@pytest.mark.parametrize("shapes", [[2] * 5, [2, 3, 1.5, 4, 2]])
def test_smooth_loft_is_exact(shapes):
    """
    The moments of a smooth loft's curved surface are converged in t (16 Gauss points as 48), and are the limit of
    its straight pieces, whose moments are exact, also where the shape blends from one cross-section to the next.
    """
    fuselage = _fuselage(shapes, seed=3)
    fuselage.loft = "smooth"
    curve = fuselage._moments_of_curve()
    finer = fuselage._moments_of_curve(n_nodes=48)
    for i in curve:
        assert onp.array(curve[i], float) == pytest.approx(onp.array(finer[i], float), rel=1e-13, abs=1e-15)
    totals = onp.array([sum(float(m[k]) for m in curve.values()) for k in range(10)])
    pieces = [onp.array(fuselage.subdivide_sections(n)._moments_of_straight_sections()[0], float) for n in (128, 256)]
    assert totals == pytest.approx((4 * pieces[1] - pieces[0]) / 3, rel=0, abs=1e-10 * onp.abs(totals).max())
    mass = fuselage.mass_properties(density=1.0)
    assert mass.mass == pytest.approx(fuselage.volume(), rel=1e-14)


def test_derivatives_through_a_variable_shape():
    """
    The slopes by the shape of the area, the volume and the inertia, of an Opti, PyTorch and JAX, match central
    differences of the numbers, at shapes where nothing switches (the formulas have no branch).
    """
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")

    def measures(shape):
        fuselage = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=[0, 0, 0], width=0.6, height=0.8, shape=2.5),
                asb.FuselageXSec(xyz_c=[1, 0, 0.1], xyz_normal=[1, 0, 0.2], width=0.9, height=0.7, shape=shape),
                asb.FuselageXSec(xyz_c=[2, 0.1, 0], width=0.3, height=0.4, shape=1.5 * shape),
            ]
        )
        mass = fuselage.mass_properties(density=1.0)
        return np.stack([fuselage.xsecs[1].xsec_area(), fuselage.volume(), mass.Ixx, mass.Iyy, mass.x_cg, mass.Ixz])

    from aerosandbox.numpy._dispatch import _module

    with jax_in_double_precision():
        of_jax = jax.jit(jax.jacfwd(measures))  # Traced once for both shapes
        for shape in (0.8, 3.0):
            h = 1e-5 * shape
            central = (measures(shape + h) - measures(shape - h)) / (2 * h)
            found = {
                "opti": _module("unsolved").jacobian(measures, shape),
                "torch": torch.autograd.functional.jacobian(measures, torch.tensor(shape, dtype=torch.float64)).numpy(),
                "jax": onp.asarray(of_jax(jax.numpy.asarray(shape))),
            }
            for name, slopes in found.items():
                assert onp.array([float(d) for d in slopes]) == pytest.approx(central, rel=1e-7, abs=1e-9), name
