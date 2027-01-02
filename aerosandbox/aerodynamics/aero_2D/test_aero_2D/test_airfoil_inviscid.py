import warnings

import matplotlib.pyplot as plt
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.mark.parametrize(
    "name, Cl_xfoil",
    [
        ("naca4408", 1.0739),
        ("e423", 1.9246),  # Sharp trailing edge, as s1223
        # Thin or oblique trailing edges
        ("ls417mod", 1.1435),
        ("sc20714", 1.1671),
        ("s1223", 2.1761),
    ],
)
def test_lift_against_xfoil(name, Cl_xfoil):
    """XFoil 6.99, inviscid, with the same coordinates, at 5 degrees."""
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil(name).normalize().repanel(30),
        op_point=asb.OperatingPoint(velocity=1, alpha_deg=5),
    )
    assert a.CL == pytest.approx(Cl_xfoil, rel=0.003)
    with pytest.warns(DeprecationWarning, match="`Cl` is now `CL`"):  # The name of version 4, until version 6
        assert a.Cl == a.CL == a.airfoils[0].Cl

    # The flow leaves the upper and the lower side with the same speed, a bit below that of the freestream
    gamma = a.airfoils[0].gamma
    assert gamma[0] == pytest.approx(-gamma[-1])
    assert 0.6 < gamma[0] < 1


def test_joukowski_airfoil():
    """
    Compare with the exact solution, for an airfoil with a cusped trailing edge: its lift, the speed on its
    surface, and the velocity outside of it.
    """
    alpha = np.radians(5)
    center = -0.08 + 0.1j  # Of the circle, which passes through 1
    radius, angle_TE = np.abs(1 - center), np.angle(1 - center)
    circulation = 4 * np.pi * radius * np.sin(alpha - angle_TE)  # Clockwise

    def get_velocity(zeta):
        """The complex velocity, u - i v, from the flow around the circle in the zeta plane."""
        d = zeta - center
        W = np.exp(-1j * alpha) - radius**2 * np.exp(1j * alpha) / d**2
        return (W + 1j * circulation / (2 * np.pi * d)) / (1 - 1 / zeta**2)

    zeta = center + radius * np.exp(1j * (angle_TE + np.linspace(0, 2 * np.pi, 101)))
    z = zeta + 1 / zeta
    chord = np.max(z.real) - np.min(z.real)

    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("Joukowski", np.stack([z.real, z.imag], axis=1) / chord),
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
    )
    assert a.CL == pytest.approx(2 * circulation / chord, rel=0.002)

    away_from_TE = slice(5, -5)
    assert np.abs(a.airfoils[0].gamma[away_from_TE]) == pytest.approx(
        10 * np.abs(get_velocity(zeta[away_from_TE])), abs=0.1
    )

    zeta = center + radius * np.array([1.2j, -1.3, 1.5 - 1j, -3j])
    z = (zeta + 1 / zeta) / chord
    u, v = a.calculate_velocity(z.real, z.imag)
    assert u - 1j * v == pytest.approx(10 * get_velocity(zeta), abs=0.02)

    u, v = a.calculate_velocity(np.mean(a.airfoils[0].x()), 0.06)  # Inside
    assert (u, v) == pytest.approx((0, 0), abs=0.05)


def test_symmetric_airfoil(capfd):
    """There is no lift, no output from the solver, and no warning, as from the `trapz()` that this used before."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=".*trapz.*", category=DeprecationWarning
        )
        a = asb.AirfoilInviscid(
            airfoil=[asb.Airfoil("naca0012").repanel(20)],
            op_point=asb.OperatingPoint(velocity=1, alpha_deg=0),
        )
    assert a.CL == pytest.approx(0, abs=1e-8)
    assert capfd.readouterr().out == ""


def test_batch_of_operating_points():
    """A batch of speeds and angles gives what each gives alone: the same equations, with two right-hand sides."""
    airfoils = [
        asb.Airfoil("naca4412").repanel(20),
        asb.Airfoil("naca0012").repanel(15).scale(0.4, 0.4).translate(1.1, -0.1),
    ]
    velocity, alpha = np.array([[1.0], [3.0]]), np.array([0.0, 2.0, 5.0])
    batch = asb.AirfoilInviscid(airfoils, asb.OperatingPoint(velocity=velocity, alpha_deg=alpha))
    u, v = batch.calculate_velocity(0.5, 0.3)
    assert np.shape(batch.CL) == np.shape(u) == np.shape(batch.total_vorticity) == (2, 3)
    for i, j in np.ndindex(2, 3):
        one = asb.AirfoilInviscid(airfoils, asb.OperatingPoint(velocity=velocity[i, 0], alpha_deg=alpha[j]))
        assert batch.CL[i, j] == pytest.approx(one.CL, rel=1e-9, abs=1e-12)
        assert (u[i, j], v[i, j]) == pytest.approx(one.calculate_velocity(0.5, 0.3), rel=1e-9)
        for a, b in zip(batch.airfoils, one.airfoils):
            assert a.CL[i, j] == pytest.approx(b.CL, rel=1e-9, abs=1e-12)
            assert a.gamma[i, j] == pytest.approx(b.gamma, rel=1e-9, abs=1e-12)


def test_airfoil_is_not_modified():
    """
    The analysis leaves the airfoil of the caller as it is. (Before, it attached its unknowns to
    it, so that the airfoil could no longer be saved.)
    """
    airfoil = asb.Airfoil("naca4408").repanel(20)
    original = airfoil.copy()
    asb.AirfoilInviscid(
        airfoil=airfoil, op_point=asb.OperatingPoint(velocity=1, alpha_deg=5)
    )
    assert airfoil == original


def get_lift_from_pressures(analysis):
    """The lift of all airfoils, by the chord of the first one. The surface speed is `gamma`, linear along each panel."""
    alpha, lift = analysis.op_point.alpha_deg, 0
    for airfoil in analysis.airfoils:
        speed = airfoil.gamma / analysis.op_point.velocity
        a, b = speed[:-1], speed[1:]
        Cp = 1 - (a**2 + a * b + b**2) / 3
        dx, dy = np.diff(airfoil.x()), np.diff(airfoil.y())
        lift += np.sum(Cp * (dx * np.cosd(alpha) + dy * np.sind(alpha)))
    return lift / analysis._get_chord(analysis.airfoils[0])


def test_ground_effect():
    """
    In ground effect, the flow is that around the airfoil and its mirror image, with a freestream along the
    ground, which no air crosses. Close to the ground, the airfoil has more lift.
    """
    op_point = asb.OperatingPoint(velocity=1, alpha_deg=0)
    airfoil = (
        asb.Airfoil("naca4408").repanel(15).rotate(np.radians(-5)).translate(0, 0.2)
    )
    assert airfoil.coordinates is not None
    mirror_image = asb.Airfoil("Mirror", airfoil.coordinates[::-1, :] * [1, -1])

    a = asb.AirfoilInviscid(airfoil, op_point, ground_effect=True)
    pair = asb.AirfoilInviscid([airfoil, mirror_image], op_point)
    free = asb.AirfoilInviscid(airfoil, op_point)

    assert pair.airfoils[0].CL == pytest.approx(a.CL)
    assert pair.airfoils[1].CL == pytest.approx(-a.CL)
    assert pair.CL == pytest.approx(0, abs=1e-6)
    assert a.CL > 1.1 * free.CL
    assert a.CL == pytest.approx(get_lift_from_pressures(a), rel=0.01)
    with pytest.warns(UserWarning, match="through the ground"):
        asb.AirfoilInviscid(
            airfoil, asb.OperatingPoint(alpha_deg=5), ground_effect=True
        )
    with pytest.raises(ValueError, match="crosses the ground"):
        asb.AirfoilInviscid(
            airfoil.translate(0, -0.2), op_point=op_point, ground_effect=True
        )

    x = np.linspace(-1, 2, 7)
    u, v = a.calculate_velocity(x, np.zeros(7))
    assert v == pytest.approx(np.zeros(7), abs=1e-6)
    assert np.max(np.abs(u - 1)) > 0.1


def test_several_airfoils():
    """
    Two airfoils far apart don't feel each other. All coefficients are normalized: the total by the chord of the
    first airfoil, the others by their own chords, and neither depends on the airspeed.
    """
    airfoil = asb.Airfoil("naca4408").repanel(15)
    flap = airfoil.scale(0.4, 0.4).rotate(np.radians(-20))
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=5)
    alone, flap_alone = [asb.AirfoilInviscid(af, op_point).CL for af in (airfoil, flap)]
    assert flap_alone == pytest.approx(
        asb.AirfoilInviscid(airfoil, asb.OperatingPoint(velocity=1, alpha_deg=25)).CL
    )

    def analyze(x, y):
        return asb.AirfoilInviscid([airfoil, flap.translate(x, y)], op_point)

    far = analyze(0, 1e4)
    assert [af.CL for af in far.airfoils] == pytest.approx(
        [alone, flap_alone], rel=1e-3
    )
    assert far.CL == pytest.approx(alone + 0.4 * flap_alone, rel=1e-3)

    with pytest.raises(ValueError, match="overlap"):
        analyze(0.95, 0)

    # The circulation of a flap behind the trailing edge raises the lift of the airfoil in front, whose
    # downwash lowers that of the flap (A. M. O. Smith, "High-Lift Aerodynamics", J. of Aircraft 12(6), 1975).
    near = analyze(1.02, -0.03)
    assert near.airfoils[0].CL > 1.3 * alone
    assert near.airfoils[1].CL < flap_alone
    assert near.CL == pytest.approx(get_lift_from_pressures(near), rel=0.01)
    near.airfoils = near.airfoils[1:]
    assert near.airfoils[0].CL == pytest.approx(get_lift_from_pressures(near), rel=0.02)


def test_in_optimization():
    """Find the angle of attack for zero lift, where that of a thin NACA 44xx is -4.1 degrees."""
    opti = asb.Opti()
    alpha = opti.variable(init_guess=0)
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4404").repanel(15),
        op_point=asb.OperatingPoint(velocity=1, alpha_deg=alpha),
        opti=opti,
    )
    opti.subject_to(a.CL == 0)
    sol = opti.solve(verbose=False)
    assert sol(alpha) == pytest.approx(-4.15, abs=0.15)


def test_kulfan_airfoil(monkeypatch):
    """
    A KulfanAirfoil can be analyzed. (Regression test for issue #192: `TE_thickness` was a method of other airfoils.)
    """
    airfoil = asb.KulfanAirfoil("naca4408")
    coarse = airfoil.to_airfoil(n_points_per_side=20)
    monkeypatch.setattr(asb.KulfanAirfoil, "coordinates", coarse.coordinates)
    op_point = asb.OperatingPoint(velocity=1, alpha_deg=5)
    assert asb.AirfoilInviscid(airfoil, op_point).CL == pytest.approx(
        asb.AirfoilInviscid(coarse, op_point).CL
    )


# Open and closed at the trailing edge
@pytest.mark.parametrize("name", ["naca4412", "s1223"])
def test_the_shape_and_the_position_can_be_variables(name):
    """An error about the operator `|`, and later one about truth values, used to prevent this."""
    airfoil = asb.Airfoil(name).normalize().repanel(6)

    def analyze(camber_scale, x_flap, **kwargs):
        x, y = airfoil.x(), airfoil.y()
        main = asb.Airfoil("Main", np.stack([x, y * camber_scale], axis=1))
        flap = asb.Airfoil("Flap", np.stack([x_flap + 0.3 * x, 0.3 * y - 0.05], axis=1))
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=5)
        return asb.AirfoilInviscid([main, flap], op_point, **kwargs)

    Cl = analyze(1.1, 1.05).CL
    opti = asb.Opti()
    camber_scale, x_flap = opti.variable(init_guess=1), opti.variable(init_guess=1.1)
    analysis = analyze(camber_scale, x_flap, opti=opti)
    opti.subject_to([analysis.CL == Cl, x_flap == 1.05])
    assert opti.solve(verbose=False)(camber_scale) == pytest.approx(1.1)


def test_draw_cp():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(30),
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
    )
    _, given = plt.subplots()
    ax = a.draw_cp(show=False, ax=given)
    assert ax is given
    Cp = ax.lines[0].get_ydata()
    assert ax.yaxis_inverted()
    assert 0.9 < np.max(Cp) <= 1  # At the stagnation point
    assert -2.5 < np.min(Cp) < -1


def test_draw_streamlines():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(15),
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
    )
    ax = a.draw_streamlines(res=15, show=False)
    assert ax is plt.gcf().axes[0]
    relative_speeds = ax.collections[0].get_array()
    assert relative_speeds is not None
    assert 0.2 < np.min(relative_speeds) < 1 < np.max(relative_speeds) < 2
