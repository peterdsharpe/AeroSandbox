import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.inviscid import (
    CL_over_Cl,
    _inviscid_span_efficiency,
    _relative_aspect_ratios_of_a_vee,
    induced_drag,
    induced_drag_ratio_from_ground_effect,
    optimal_taper_ratio,
    oswalds_efficiency,
)


def test_oswalds_efficiency_of_nita_scholz():
    """
    Nita & Scholz, "Estimating the Oswald Factor from Basic Aircraft Geometrical Parameters", 2012: the span
    efficiency of the wing, times 0.836 for viscous drag, times 1 - 2 (d / b)^2 for the fuselage.
    """
    kwargs = {"taper_ratio": 0.4, "aspect_ratio": 8}
    e = oswalds_efficiency(**kwargs)
    assert e == pytest.approx(0.8232, abs=1e-4)
    assert _inviscid_span_efficiency(**kwargs) == pytest.approx(e / 0.83625)
    assert oswalds_efficiency(
        **kwargs, fuselage_diameter_to_span_ratio=0.2
    ) == pytest.approx(e * (1 - 2 * 0.2**2))


def test_oswalds_efficiency_invalid_method_raises_value_error():
    """Used to raise UnboundLocalError instead of ValueError."""
    with pytest.raises(ValueError):
        oswalds_efficiency(
            taper_ratio=0.5,
            aspect_ratio=8,
            method="raymer",
        )


def solve_crossflow_around_a_vee(dihedral, gap, is_equal, n=100):
    """
    Compute the apparent mass of a V in the Trefftz plane, for motion of each half along its normal.

    This is relative to that of a flat plate with the same length. It uses `n` panels with a constant doublet strength
    on each half, which has a length of 1.
    """
    distance = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    along = np.array([np.cosd(dihedral), np.sind(dihedral)])
    normal = np.array([-along[1], along[0]])
    ends = [gap / 2, 0] + distance[:, None] * along
    centers = (ends[1:] + ends[:-1]) / 2

    def normal_velocities(vortices):
        delta = centers[:, None] - vortices[None]
        velocity = np.stack([-delta[..., 1], delta[..., 0]], axis=-1)
        return velocity @ normal / (2 * np.pi * np.sum(delta**2, axis=-1))

    right = normal_velocities(ends)
    left = normal_velocities(ends * [-1, 1]) * (-1 if is_equal else 1)
    influence = -np.diff(right + left, axis=1)
    strengths = np.linalg.solve(influence, np.ones(n))
    return 2 * np.sum(strengths * np.diff(distance)) / np.pi


@pytest.mark.parametrize(
    "dihedral, gap", [(0, 0), (5, 0), (35, 0), (60, 0), (80, 0), (90, 0.3), (90, 2)]
)
def test_relative_aspect_ratios_of_a_vee(dihedral, gap):
    """Compares this with a numerical solution of the flow, which is about 0.6% too high for a flat plate."""
    relative_aspect_ratios = _relative_aspect_ratios_of_a_vee(
        cos_squared_dihedral=np.cosd(dihedral) ** 2, gap=gap
    )
    flow = [
        solve_crossflow_around_a_vee(dihedral, gap, is_equal)
        for is_equal in (True, False)
    ]
    # The effect of a gap is approximate, within 7% here.
    assert relative_aspect_ratios == pytest.approx(flow, rel=0.08 if gap else 0.015)


def test_limits_of_relative_aspect_ratios_of_a_vee():
    assert _relative_aspect_ratios_of_a_vee(1) == pytest.approx(
        (1, 4 / np.pi**2), rel=1e-5
    )
    assert _relative_aspect_ratios_of_a_vee(0)[1] == pytest.approx(1 / 4, rel=0.01)
    # Two fins that are far apart are two wings, each with half of the total aspect ratio
    assert _relative_aspect_ratios_of_a_vee(0, gap=100) == pytest.approx(
        (1 / 2, 1 / 2), rel=1e-3
    )


def test_oswalds_efficiency_of_jet_transport():
    """
    A Boeing 737-800 with winglets removed: aspect ratio 9.45, taper ratio 0.24, 25 degrees of
    sweep. Jet transports have Oswald efficiencies of 0.7 to 0.85. The Kroo method,
    1 / (Q + 0.38 * CD0 * pi * A), used to take the friction coefficient of a flat plate as CD0,
    which gave 0.92.
    """
    kwargs = {
        "taper_ratio": 0.24,
        "aspect_ratio": 9.45,
        "sweep_deg": 25,
        "fuselage_diameter_to_span_ratio": 0.11,
    }
    assert 0.7 < oswalds_efficiency(**kwargs) < 0.85
    assert 0.7 < oswalds_efficiency(**kwargs, method="kroo") < 0.85

    # The viscous term
    e_1 = oswalds_efficiency(**kwargs, method="kroo", CD0=0.01)
    e_2 = oswalds_efficiency(**kwargs, method="kroo", CD0=0.03)
    assert 1 / e_2 - 1 / e_1 == pytest.approx(0.38 * 0.02 * np.pi * 9.45)


def test_induced_drag():
    """An elliptically-loaded wing: CDi = CL^2 / (pi AR). Here, S = 20, AR = 5, q = 500."""
    CL = 0.6
    CDi = CL**2 / (np.pi * 5)
    assert induced_drag(
        lift=CL * 500 * 20, span=10, dynamic_pressure=500
    ) == pytest.approx(CDi * 500 * 20)


def test_optimal_taper_ratio():
    """Unswept wings: 0.45 (Hoerner; quoted by Nita & Scholz). Sweep lowers it."""
    assert optimal_taper_ratio(sweep_deg=0) == pytest.approx(0.45)
    assert optimal_taper_ratio(sweep_deg=30) == pytest.approx(0.146, abs=1e-3)

    # It is where the span efficiency is highest
    taper = np.linspace(0, 1, 1001)
    for sweep in [0, 15, 30]:
        e = _inviscid_span_efficiency(taper, aspect_ratio=8, sweep_deg=sweep)
        assert taper[np.argmax(e)] == pytest.approx(
            optimal_taper_ratio(sweep_deg=sweep), abs=0.02
        )
        assert 0.96 < np.max(e) < 1

    # Aft sweep: the fit of Nita & Scholz, bit for bit
    aft = np.linspace(0, 90, 91)
    assert np.all(optimal_taper_ratio(sweep_deg=aft) == 0.45 * np.exp(-0.0375 * aft))

    # Forward sweep: it levels off, with the same value and slope at zero sweep, and nothing overflows
    k = 0.45 * 0.0375
    assert optimal_taper_ratio(sweep_deg=-10) == pytest.approx(
        0.45 + 10 * k / (1 + 10 * k / 0.1)
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert optimal_taper_ratio(sweep_deg=-1e6) == pytest.approx(0.55, abs=1e-5)
        assert optimal_taper_ratio(sweep_deg=1e6) == 0
    h = 1e-6
    for taper in [0.3, 1.0]:
        e = [
            _inviscid_span_efficiency(taper, aspect_ratio=8, sweep_deg=sweep)
            for sweep in (-h, 0, h)
        ]
        assert (e[1] - e[0]) / h == pytest.approx((e[2] - e[1]) / h, rel=1e-5)
        assert abs((e[2] - e[1]) / h) > 1e-3

    # The span efficiency of forward-swept wings, relative to that at zero sweep, against a converged vortex-lattice
    # method (straight quarter-chord line, NACA 0012), within the fit's largest error from 0 to -20 degrees (1.5%). The
    # reflection of the fit about zero sweep is 7% off at taper 0.3.
    for aspect_ratio, taper, sweep, e_ratio in [
        (10, 0.3, -10, 0.9890),
        (10, 0.3, -20, 0.9712),
        (10, 1.0, -10, 1.0134),
        (10, 1.0, -20, 1.0202),
        (4, 0.2, -5, 0.9966),
    ]:
        e, e_0 = [
            _inviscid_span_efficiency(taper, aspect_ratio, sweep_deg=s)
            for s in (sweep, 0)
        ]
        assert e / e_0 == pytest.approx(e_ratio, rel=0.015)


def test_CL_over_Cl():
    """
    Limits of the Helmbold/DATCOM formula: at high aspect ratio, the 2D lift slope; at low
    aspect ratio, that of slender-wing theory, pi / 2 * AR, i.e., CL / Cl = AR / 4.
    """
    assert CL_over_Cl(1e4) == pytest.approx(1, abs=1e-2)
    assert CL_over_Cl(0.05) == pytest.approx(0.05 / 4, rel=0.01)
    assert CL_over_Cl(8) == pytest.approx(8 / (2 + (4 + 8**2) ** 0.5), rel=0.02)

    # A long swept wing: simple sweep theory. Compressibility: the Prandtl-Glauert rule.
    assert CL_over_Cl(1e4, sweep_deg=30) == pytest.approx(np.cosd(30), rel=0.01)
    assert CL_over_Cl(1e4, mach=0.6, Cl_is_compressible=False) == pytest.approx(
        1 / 0.8, rel=0.02
    )
    assert CL_over_Cl(1e4, mach=0.6) == pytest.approx(1, rel=0.01)
    # It has little effect on slender wings, and passes smoothly through Mach 1
    assert CL_over_Cl(0.05, mach=0.6, Cl_is_compressible=False) == pytest.approx(
        0.05 / 4, rel=0.01
    )
    assert np.all(np.isfinite(CL_over_Cl(8, mach=np.array([0.99, 1, 1.01]))))


def test_induced_drag_ratio_from_ground_effect():
    """
    Against `VortexLatticeMethod`, for an elliptic wing with an aspect ratio of about 10 at an angle
    of attack of 2 degrees. (A rectangular wing gives 0.02 to 0.05 more at low heights.) Prandtl's
    biplane formula gives 0.77 at a height of 0.25 spans; this function used to give 0.91.
    """
    for h_over_b, vlm in [(0.1, 0.461), (0.15, 0.596), (0.25, 0.751), (0.5, 0.901)]:
        assert induced_drag_ratio_from_ground_effect(h_over_b) == pytest.approx(
            vlm, abs=0.09 if h_over_b < 0.2 else 0.03
        )
    assert induced_drag_ratio_from_ground_effect(2) == pytest.approx(1, abs=0.01)

    # Phillips & Hunsaker, "Lifting-Line Predictions for Induced Drag and Lift in Ground Effect", 2013, Eq. 5
    assert induced_drag_ratio_from_ground_effect(0.5) == pytest.approx(0.9128, abs=1e-4)
    # Smoothed close to the ground, so that a model never gets lift without drag
    assert 0.1 < induced_drag_ratio_from_ground_effect(0) < 0.3
