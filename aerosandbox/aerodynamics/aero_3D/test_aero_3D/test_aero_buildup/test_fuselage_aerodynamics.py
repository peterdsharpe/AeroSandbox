"""Tests the fuselages of `AeroBuildup`."""

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
    critical_mach,
    fuselage_base_drag_coefficient,
    fuselage_form_factor,
    jorgensen_eta,
    munk_apparent_mass_factor,
)
from aerosandbox.library.aerodynamics.viscous import Cd_cylinder


def make_airplane(points, xyz_ref=(0, 0, 0), **options) -> asb.Airplane:
    """Make an airplane that is a fuselage along the x-axis, from tuples of (x, radius), with reference values of 1."""
    return asb.Airplane(
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
                    for x, radius in points
                ],
                analysis_specific_options={asb.AeroBuildup: options},
            )
        ],
        xyz_ref=xyz_ref,
        s_ref=1,
        c_ref=1,
        b_ref=1,
    )


### The fits of the submodels, against the data that they stand for


def test_fits_of_the_submodels():
    # Munk, NACA Report 184, 1924: the table of k2 - k1
    fineness_ratios = np.array([1.5, 2, 2.99, 4.99, 9.97])
    assert munk_apparent_mass_factor(fineness_ratios) == pytest.approx(
        np.array([0.316, 0.493, 0.681, 0.836, 0.939]), abs=0.003
    )

    # Lamb's spheroids, prolate and oblate, by Carlson's R_D: alpha_0 = 2/3 a b^2 R_D(b^2, b^2, a^2), beta_0 = 2/3 a b^2
    # R_D(a^2, b^2, b^2) for the semi-axis a along the axis and b across it. The factor is analytic through the sphere
    # and the joins of its formulas at fineness ratios of sqrt(2/3) and sqrt(2), where it had a kink at 1.01.
    from scipy.special import elliprd

    def lamb(fineness_ratio):
        a, b = fineness_ratio, 1.0
        alpha_0, beta_0 = 2 / 3 * a * b**2 * elliprd(b**2, b**2, a**2), 2 / 3 * a * b**2 * elliprd(a**2, b**2, b**2)
        return beta_0 / (2 - beta_0) - alpha_0 / (2 - alpha_0)

    fineness_ratios = np.array([0.05, 0.3, 0.8, (2 / 3) ** 0.5, 0.9, 1.0, 1.005, 1.01, 1.2, 2**0.5, 1.5, 3, 10, 1e3, 1e5])
    assert munk_apparent_mass_factor(fineness_ratios) == pytest.approx([lamb(f) for f in fineness_ratios], rel=1e-12, abs=1e-14)
    slopes = [np.gradient_of(munk_apparent_mass_factor, f) for f in fineness_ratios]
    differences = [(lamb(f * (1 + 1e-6)) - lamb(f * (1 - 1e-6))) / (2e-6 * f) for f in fineness_ratios]
    assert slopes == pytest.approx(differences, rel=1e-7, abs=1e-12)
    for join in ((2 / 3) ** 0.5, 2**0.5):  # The slopes on both sides
        below, above = [np.gradient_of(munk_apparent_mass_factor, join * (1 + step)) for step in (-1e-12, 1e-12)]
        assert below == pytest.approx(above, rel=1e-10)

    # Jorgensen, NASA TR R-474, 1977
    assert jorgensen_eta(np.array([4, 10, 20, 40])) == pytest.approx(
        np.array([0.610, 0.682, 0.752, 0.814]), abs=0.005
    )

    # MIL-HDBK-762, Fig. 5-138
    assert fuselage_base_drag_coefficient(
        np.array([0.7, 1.1, 1.5, 2, 3, 4])
    ) == pytest.approx(np.array([0.159, 0.187, 0.173, 0.146, 0.098, 0.0675]), abs=0.002)

    # Raymer, "Aircraft Design: A Conceptual Approach", 2nd Ed., Fig. 12.28, for 2 L_n / d = 4, 6 and 10. This is the
    # mean of the curves for subsonic and supersonic designs. The critical Mach number is 0.108 lower (Mason).
    drag_divergent_mach = critical_mach(np.array([2, 3, 5])) + 0.108
    assert drag_divergent_mach == pytest.approx(
        np.array([0.842, 0.896, 0.944]), abs=0.01
    )

    # Values of version 4.3, with the fit of Goetten et al., 2021: for a circular and a square cross-section
    assert fuselage_form_factor(6) == pytest.approx(1.125467, rel=1e-6)
    assert fuselage_form_factor(6, 0) == pytest.approx(1.1776665, rel=1e-6)


### Lift and moments


@pytest.mark.parametrize(
    "incidence, alpha, beta",
    [((0, 0), 0, 0), ((5, 10), -5, -10), ((0, 0), 5, 5)],
    ids=["aligned", "aligned at an angle", "at incidence"],
)
def test_moment_of_a_closed_body(incidence, alpha, beta):
    """
    The slope of the moment about the middle of this fuselage [m^3], divided by the dynamic pressure, by hand. The mean
    station of the contraction is at x = 0.8 + 0.2 / 3, so the flow separates at x_0 = 0.378 + 0.527 * 0.8667 = 0.8347
    (Hopkins, NACA RM A51C14, Eq. 4). There, the area is 0.1341 m^2; the volume ahead of it is 0.1366 m^3. The ellipsoid
    with the same length and volume has a fineness ratio of 1.91. Its apparent mass factor k2 - k1 is 0.46, from the
    table in Munk, NACA Report 184 (0.316 at a fineness ratio of 1.5, and 0.493 at 2).
    """
    slope = 2 * 0.46 * (0.1366 - (0.8347 - 0.5) * 0.1341)

    a, b = incidence  # Of the fuselage itself
    end = np.array([np.cosd(a) * np.cosd(b), np.sind(b), np.sind(-a)])
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=x * end, radius=radius)
            for x, radius in [(0, 0), (0.2, 0.25), (0.8, 0.25), (1, 0)]
        ]
    ).subdivide_sections(5)
    airplane = asb.Airplane(
        fuselages=[fuselage], xyz_ref=0.5 * end, s_ref=np.pi, c_ref=1, b_ref=0.5
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=100, alpha_deg=alpha, beta_deg=beta)
    ).run_with_stability_derivatives(p=False, q=False, r=False)

    Cma, Cnb = slope / np.pi, -slope / np.pi / 0.5  # Unstable in both
    assert aero["Cma"] == pytest.approx(Cma, rel=0.1)
    assert aero["Cnb"] == pytest.approx(Cnb, rel=0.1)
    # The flow is at these angles to the fuselage
    assert aero["Cm"] == pytest.approx(Cma * np.radians(alpha + a), rel=0.1, abs=1e-3)
    assert aero["Cn"] == pytest.approx(Cnb * np.radians(beta + b), rel=0.1, abs=1e-3)


@pytest.mark.parametrize("droop", [0, 1e-4])
def test_slender_cone(droop):
    """
    In slender-body theory, a cone has a lift slope of 2, based on its base area, and this lift acts at 2/3 of its length. If its axis bends down as z = -droop * x^2, it has a lift of 2 * (2 * droop) at zero angle of attack, and a
    moment about the nose of -3 * droop (Drela, "Flight Vehicle Aerodynamics", Eq. 6.77 and 6.78, integrated by hand).
    """
    radius = 0.01
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, -droop * x**2], radius=radius * x)
            for x in np.linspace(0, 1, 21)
        ]
    )
    airplane = asb.Airplane(
        fuselages=[fuselage], s_ref=np.pi * radius**2, c_ref=1, b_ref=1
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=50), xyz_ref=[0, 0, 0]
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    if droop == 0:
        assert aero["CLa"] == pytest.approx(2, rel=0.01)
        assert aero["CYb"] == pytest.approx(-2, rel=0.01)
        # The drag turns with the flow, too. It acts in the middle.
        moment = 2 * 2 / 3 + aero["CD"] / 2
        assert aero["Cma"] == pytest.approx(-moment, rel=0.01)
        assert aero["Cnb"] == pytest.approx(moment, rel=0.01)
    assert aero["CL"] == pytest.approx(4 * droop, rel=0.06, abs=1e-9)
    assert aero["Cm"] == pytest.approx(-3 * droop, rel=0.06, abs=1e-9)


def test_against_measured_body_of_revolution():
    """
    Compares the moment on a body of revolution with a fineness ratio of 12.5 with a measurement: model 1 in Hopkins,
    NACA RM A51C14, 1951, Fig. 6(a). AeroBuildup is up to 18% low. With slender-body theory alone, it was 49% to 75% high.
    """
    length = 3.454
    airplane = make_airplane(
        [
            (x * length, length / 25 * (4 * x * (1 - x)) ** 0.75)
            for x in np.cosspace(0, 1, 41)
        ],
        xyz_ref=[0.434 * length, 0, 0],
    )
    volume = airplane.fuselages[0].volume()
    airplane.s_ref, airplane.c_ref = volume ** (2 / 3), volume ** (1 / 3)
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=60, alpha_deg=np.array([4, 8, 12]))
    ).run()

    assert aero["Cm"] == pytest.approx(np.array([0.09, 0.163, 0.21]), rel=0.2)


@pytest.mark.parametrize("alpha, beta", [(90, 0), (0, 90)])
def test_cylinder_in_crossflow(alpha, beta):
    """If the flow is at right angles to a long cylinder, it has the drag of a cylinder in 2D, at its middle."""
    diameter, length = 0.1, 10
    airplane = make_airplane(
        [(0, diameter / 2), (length, diameter / 2)], xyz_ref=[length / 2, 0, 0]
    )
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=alpha, beta_deg=beta)
    aero = asb.AeroBuildup(airplane, op_point).run()

    CD = Cd_cylinder(Re_D=op_point.reynolds(diameter), mach=op_point.mach())
    assert aero["CD"] / (diameter * length) == pytest.approx(CD, rel=0.1)
    assert abs(aero["CL"]) + abs(aero["CY"]) < 0.05 * aero["CD"]
    assert abs(aero["Cm"]) + abs(aero["Cn"]) < 0.02 * length * aero["CD"]


def test_step_in_the_radius():
    """Two cross-sections at the same place are the limit of a very short transition."""

    def run(length):
        airplane = make_airplane(
            [(0, 0), (2, 0.5), (4, 0.5), (4 + length, 0.3), (8, 0.3)]
        )
        op_point = asb.OperatingPoint(velocity=60, alpha_deg=5, beta_deg=3)
        aero = asb.AeroBuildup(airplane, op_point).run()
        return [aero[key] for key in ("CL", "CY", "CD", "Cm", "Cn")]

    assert run(0) == pytest.approx(run(1e-6), rel=1e-4)


def test_lift_and_drag_in_optimization():
    """Finds the angles with the best lift-to-drag ratio of a body with a blunt base, and with the least drag."""
    opti = asb.Opti()
    alpha = opti.variable(init_guess=1, lower=0, upper=30)
    beta = opti.variable(init_guess=1)
    airplane = make_airplane(
        [
            (x, asb.Airfoil("naca0010").local_thickness(0.8 * x))
            for x in np.cosspace(0, 1, 10)
        ]
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=10, alpha_deg=alpha, beta_deg=beta)
    ).run()

    opti.minimize(-aero["L"] / aero["D"])
    sol = opti.solve(verbose=False)
    assert 10 < sol(alpha) < 20
    assert sol(beta) == pytest.approx(0, abs=1e-3)

    opti.minimize(aero["D"])
    sol = opti.solve(verbose=False)
    assert [sol(alpha), sol(beta)] == pytest.approx([0, 0], abs=1e-2)


def test_second_derivatives_without_crossflow():
    """They are finite at an angle of attack of zero, where a cylinder across the flow has an infinite drag coefficient."""
    x = cas.MX.sym("x", 3)
    aero = asb.AeroBuildup(
        make_airplane([(0, 0), (x[0], x[1]), (3, 0.2), (4, 0)]),
        asb.OperatingPoint(velocity=x[2], alpha_deg=np.array([0, 1])),
    ).run()
    hessian = cas.Function("hessian", [x], [cas.hessian(np.sum(aero["D"]), x)[0]])
    assert np.all(np.isfinite(hessian([1, 0.2, 50]).full()))


def test_shape_optimization_that_starts_from_a_cylinder():
    """
    Minimizes the drag of a fuselage, with a least volume and a largest pitching moment. The optimizer must converge to
    the same shape from a cylinder and from a nose with a cylinder, which both do not contract, as from a closed body.
    """

    def optimize(init_guess):
        opti = asb.Opti()
        radii = opti.variable(
            init_guess=np.array(init_guess), lower=0.05, upper=1
        )
        airplane = make_airplane(
            [(x, radii[i]) for i, x in enumerate((0, 1, 3, 4))], xyz_ref=[2, 0, 0]
        )
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=30, alpha_deg=5)
        ).run()
        opti.subject_to([airplane.fuselages[0].volume() >= 2, aero["m_b"] <= 60])
        opti.minimize(aero["D"])
        return opti.solve(verbose=False, max_iter=100)(radii)

    closed = optimize([0.1, 0.5, 0.5, 0.1])
    assert optimize([0.5, 0.5, 0.5, 0.5]) == pytest.approx(closed, abs=1e-3)
    assert optimize([0.1, 0.5, 0.5, 0.5]) == pytest.approx(closed, abs=1e-3)


### Drag


@pytest.mark.parametrize("velocity", [50, 200])
def test_friction_of_a_closed_body(velocity):
    """
    Compares the drag with the component buildup of Raymer, "Aircraft Design: A Conceptual Approach", Eq. 12.27 and 12.31,
    for a turbulent boundary layer. It is 3% to 7% lower here.
    """
    length = 8
    airplane = make_airplane(
        [(x * length, 0.4 * (4 * x * (1 - x)) ** 0.75) for x in np.cosspace(0, 1, 30)]
    )
    op_point = asb.OperatingPoint(velocity=velocity)
    Re, mach = op_point.reynolds(length), op_point.mach()
    f = airplane.fuselages[0].fineness_ratio()
    CDA = (
        0.455 / (np.log10(Re) ** 2.58 * (1 + 0.144 * mach**2) ** 0.65)
        * (1 + 60 / f**3 + f / 400)
        * airplane.fuselages[0].area_wetted()
    )  # fmt: skip
    aero = asb.AeroBuildup(airplane, op_point).run()
    assert aero["CD"] == pytest.approx(CDA, rel=0.08)


def test_base_drag():
    """A flat lid at the base only takes away the base drag: a drag coefficient of 0.16, based on the base area."""

    def get_CD(*points):
        airplane = make_airplane([(0, 0), (2, 0.5), (8, 0.5), *points])
        return asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=60)).run()["CD"]

    base_drag = (get_CD() - get_CD((8, 0))) / (np.pi * 0.5**2)
    assert base_drag == pytest.approx(0.16, abs=0.005)


def test_wave_drag():
    """
    At Mach 1.2, the wave drag is that of a Sears-Haack body with the same length and volume, times the option
    `E_wave_drag`. A longer nose only delays it.
    """
    mach = np.array([0.6, 0.95, 1.2])
    op_point = asb.OperatingPoint(velocity=mach * asb.Atmosphere().speed_of_sound())

    def run(include_wave_drag=True, **options):
        airplane = make_airplane([(0, 0), (3, 0.5), (7, 0.5), (10, 0)], **options)
        return airplane, asb.AeroBuildup(
            airplane, op_point, include_wave_drag=include_wave_drag
        ).run()

    airplane, default = run()
    _, perfect = run(E_wave_drag=1)
    _, long_nose = run(nose_fineness_ratio=6)
    _, without = run(include_wave_drag=False)

    sears_haack = 128 * airplane.fuselages[0].volume() ** 2 / (np.pi * 10**4)
    CD_wave = perfect["D_wave"] / op_point.dynamic_pressure()
    assert CD_wave[2] == pytest.approx(sears_haack)
    assert CD_wave[0] < 1e-4 * sears_haack < CD_wave[1] < sears_haack
    assert default["D_wave"] == pytest.approx(2.5 * perfect["D_wave"])
    assert long_nose["D_wave"][1] < 0.5 * default["D_wave"][1]
    assert long_nose["D_wave"][2] == pytest.approx(default["D_wave"][2])

    assert np.all(without["D_wave"] == 0)
    assert default["D"] - without["D"] == pytest.approx(default["D_wave"], abs=1e-6)


def make_fuselage_away_from_the_reference_point():
    airplane = make_airplane(
        [(0, 0), (1, 0.3), (3, 0.3), (5, 0.05)], xyz_ref=[1, 0, -2]
    )
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=8, beta_deg=5)
    return airplane, asb.AeroBuildup(airplane, op_point)


def test_induced_drag():
    """It is that of a wing with an elliptic lift distribution, whose span is the diameter."""
    airplane, analysis = make_fuselage_away_from_the_reference_point()
    with_it, without = [
        analysis._fuselage_aerodynamics(airplane.fuselages[0], include_induced_drag=x)
        for x in (True, False)
    ]
    D_induced = (without.L**2 + without.Y**2) / (
        analysis.op_point.dynamic_pressure() * np.pi * 0.6**2
    )
    assert with_it.D - without.D == pytest.approx(D_induced, rel=0.05)
    assert np.array([with_it.L, with_it.Y]) == pytest.approx(
        np.array([without.L, without.Y])
    )
    assert analysis.run()["D_induced"] == pytest.approx(D_induced, rel=0.05)


def test_fuselage_alone_has_the_loads_of_the_airplane():
    """The two ways to include the induced drag of a fuselage must agree, as they do for a wing."""
    airplane, analysis = make_fuselage_away_from_the_reference_point()
    aero = analysis.run()
    fuselage_aero = analysis._fuselage_aerodynamics(airplane.fuselages[0])
    assert np.array(fuselage_aero.F_g) == pytest.approx(np.array(aero["F_g"]))
    assert np.array(fuselage_aero.M_g) == pytest.approx(np.array(aero["M_g"]))


def _body_with_wing_and_fin(fin_x=0.0, wing_x=0.0, stations=None) -> asb.Airplane:
    """A body (stations at -1, -0.6, 2, 3.5 and 4.5) with a mid wing, whose root's quarter chord is at x = 2 + wing_x,
    and a fin on its top, whose root's mid-chord is at x = 3.5 + fin_x."""
    airfoil, thin = asb.Airfoil("naca2412"), asb.Airfoil("naca0008")
    stations = stations or [(-1, 0, 0.0), (-0.6, 0, 0.25), (2.0, 0, 0.3), (3.5, 0, 0.15), (4.5, 0, 0.0)]
    body = asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, z], radius=r) for x, z, r in stations])
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[1.75 + wing_x, 0, -0.1], chord=1.0, airfoil=airfoil),
                                           asb.WingXSec(xyz_le=[1.95 + wing_x, 3, 0.15], chord=0.5, airfoil=airfoil)])
    fin = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[3.15 + fin_x, 0, 0.1], chord=0.7, airfoil=thin),
                          asb.WingXSec(xyz_le=[3.6 + fin_x, 0, 1.0], chord=0.4, airfoil=thin)])
    return asb.Airplane(wings=[wing, fin], fuselages=[body], xyz_ref=[0.3, 0, 0], s_ref=5, c_ref=0.8, b_ref=6)


def _moved_station(index, P):
    stations = [(-1, 0, 0.0), (-0.6, 0, 0.25), (2.0, 0, 0.3), (3.5, 0, 0.15), (4.5, 0, 0.0)]
    x, z, r = stations[index]
    stations[index] = (x + P, z, r)
    return _body_with_wing_and_fin(stations=stations)


@pytest.mark.parametrize(
    "make, at",
    [
        (lambda P: _body_with_wing_and_fin(fin_x=P), 0.0),  # A fin's root across the station at 3.5
        (lambda P: _body_with_wing_and_fin(wing_x=P), 0.0),  # A wing's root across the station at 2
        # The station at 2 across the aerodynamic center of a strip of the wing (the crossflow of the fuselage there)
        (lambda P: _moved_station(2, P), 0.04609767119902597),
        # The length: the tail's end, so that the end of attached flow passes the station at 3.5 (Hopkins' rule)
        (lambda P: _moved_station(4, P), 0.6309799351707378),
    ],
    ids=["fin root", "wing root", "crossflow at a strip", "end of attached flow"],
)
def test_slopes_are_continuous_where_a_point_passes_a_station(make, at):
    """
    Where a point that AeroBuildup interpolates along a fuselage passes one of its cross-sections, the slope has no kink:
    the stations are interpolated as the quarter-chord line of a wing is, with the kinks rounded (`_hat_weights`), and
    the end of attached flow takes its sections' parts by the same hinges. Second differences at h and h / 2 have a
    ratio of 4 (C1). With linear interpolation (`fraction_between`), they had a ratio of 2 there: slope jumps of up to
    2.4e-4 in CY (a wing's root), 1.0e-3 (a fin's root), and 6.7e-3 in Cm (the end of attached flow).
    """
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=5, p=0.2)

    def coefficients(P):
        aero = asb.AeroBuildup(make(P), op_point).run()
        return np.array([aero[k] for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])

    middle = coefficients(at)
    second = [coefficients(at + h) - 2 * middle + coefficients(at - h) for h in (1e-4, 5e-5)]
    above_round_off = np.abs(second[0]) > 1e-13
    assert np.sum(above_round_off) >= 4
    assert second[0][above_round_off] / second[1][above_round_off] == pytest.approx(4, abs=0.2)


def test_two_cross_sections_at_one_station():
    """A body with a step (two cross-sections at one x, `_has_steps`), with a wing's root and a fin at the step: the
    stations are interpolated linearly, as a wing's stepped chord is, so the results are finite, also with the step's
    length a parameter of an optimization at 0, and equal there."""
    stations = lambda P: [(-1, 0, 0.0), (-0.6, 0, 0.25), (2.0, 0, 0.3), (2.0 + P, 0, 0.2), (4.5, 0, 0.05)]
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=5)
    keys = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    aero = asb.AeroBuildup(_body_with_wing_and_fin(fin_x=-1.5, stations=stations(0.0)), op_point).run()
    opti = asb.Opti()
    P = opti.parameter(value=0.0)
    symbolic = asb.AeroBuildup(_body_with_wing_and_fin(fin_x=-1.5, stations=stations(P)), op_point).run()
    values = np.array([aero[k] for k in keys])
    assert np.all(np.isfinite(values))
    assert np.array([opti.value(symbolic[k]) for k in keys]) == pytest.approx(values, rel=1e-12, abs=1e-14)


def test_slopes_stay_bounded_as_a_section_shortens():
    """A section of length dx between two longer ones, whose end moves up by z: the slopes in z stay bounded as dx goes to
    0, since each section's axis is the direction of the sum of its vector and its neighbours'. With the section's own
    direction, they grew as 1 / dx (dCm/dz 4.7 at dx = 0.01, 4.8e4 at 1e-6)."""
    z = cas.MX.sym("z")
    keys = ("CL", "CY", "Cm", "Cn")

    def slopes(dx):
        body = asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, h], radius=r) for x, h, r in
                                   [(-1, 0, 0.0), (-0.6, 0, 0.25), (2.0, 0, 0.3), (2.0 + dx, z, 0.2), (4.5, 0, 0.05)]])
        airplane = asb.Airplane(fuselages=[body], xyz_ref=[0.3, 0, 0], s_ref=5, c_ref=0.8, b_ref=6)
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=5)).run()
        y = cas.vertcat(*[aero[k] for k in keys])
        return cas.Function("slopes", [z], [cas.jacobian(y, z)])(0.0).full().ravel()

    short, shorter = slopes(1e-2), slopes(1e-6)
    assert np.all(np.isfinite(shorter))
    assert shorter == pytest.approx(short, rel=0.05, abs=1e-3)
