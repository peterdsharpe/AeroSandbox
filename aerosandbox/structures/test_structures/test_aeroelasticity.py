import functools

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.structures import CantileverBeam

symmetric_airfoil = asb.Airfoil("naca0012")


def make_wing(semispan, chord, sweep=0.0, x_over_c=0.0, airfoil=symmetric_airfoil):
    """Make a wing of constant chord, whose axis at `x_over_c` starts at the origin."""
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(sweep) - x_over_c * chord, y, 0],
                chord=chord,
                airfoil=airfoil,
            )
            for y in (0, semispan)
        ],
    )


def test_large_deflection():
    """
    Hang a weight at the tip of a cantilever, without air loads. The published exact solution, by
    elliptic integrals, is in Table 1 of Mattiasson, "Numerical results from large deflection beam and
    frame problems analysed by means of elliptic integrals", International Journal for Numerical Methods
    in Engineering 17, 1981. For P L^2 / (EI) = 2, the tip moves sideways by 0.49346 L and inboard by
    0.16064 L; for 10, by 0.81061 L and 0.55500 L.
    """
    airplane = asb.Airplane(wings=[make_wing(1, 0.2, x_over_c=0.3)])
    for load, heave, shortening in [(2, 0.49346, 0.16064), (10, 0.81061, 0.55500)]:
        aero = asb.AeroelasticAnalysis(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=1e-3),
            EI=1,
            GJ=1,
            axis_x_over_c=0.3,
            point_masses=[asb.MassProperties(mass=load, y_cg=1)],
            load_factor=-1,  # So that the weight pulls up
            g=1,
            spanwise_resolution=30,
            chordwise_resolution=1,
        ).run()
        assert aero["heave"][-1] == pytest.approx(heave, rel=1e-3)
        assert aero["displacements"][1][-1] == pytest.approx(-shortening, rel=2e-3)
        assert aero["twist"][-1] == pytest.approx(0, abs=1e-6)
        assert aero["bending_moment"][0] == pytest.approx(
            load * (1 - shortening), rel=2e-3
        )


def test_divergence_speed_and_twist_of_slender_wing():
    """
    For a uniform wing under strip theory, the dynamic pressure at divergence is (Bisplinghoff, Ashley
    and Halfman, "Aeroelasticity", 1955, Section 8-3)

        q_D = (pi / (2 L))^2 * GJ / (e c a)

    with the semispan L, the distance e c / c from the aerodynamic center to the elastic axis, and the
    lift slope per length c a = 2 pi c. Below it, at an angle of attack alpha, the tip twists by
    alpha * (1 / cos(pi / 2 * sqrt(q / q_D)) - 1). At an aspect ratio of 400, the vortex lattice is
    close to strip theory.
    """
    L, c, e, GJ = 200.0, 1.0, 0.15, 1e6
    q_D = (np.pi / (2 * L)) ** 2 * GJ / (e * c * 2 * np.pi * c)
    V_D = np.sqrt(2 * q_D / 1.225)

    def analyze(alpha, velocity):
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[make_wing(L, c, x_over_c=0.25 + e)]),
            op_point=asb.OperatingPoint(velocity=velocity, alpha=alpha),
            EI=1e12,
            GJ=GJ,
            axis_x_over_c=0.25 + e,
            chordwise_resolution=2,
        )

    assert analyze(1, 1).get_divergence_speed() == pytest.approx(V_D, rel=0.01)

    twist = analyze(0.1, 0.7 * V_D).run()["twist"][-1]
    assert twist == pytest.approx(0.1 * (1 / np.cos(np.pi / 2 * 0.7) - 1), rel=0.03)

    with pytest.raises(RuntimeError, match="diverges"):
        analyze(1, 1.05 * V_D).run()


def make_pazy_wing(alpha, velocity, **kwargs):
    """
    The Pazy wing, a benchmark for large deflections: a cantilever of 0.55 m with a chord of 0.1 m, a
    NACA 0018 airfoil, an aluminum spar and a plastic skin.

    The stiffnesses are those of the beam model by Riso and Cesnik, "Equivalent Beam Distributions of
    the Pazy Wing", University of Michigan, 2020 (from https://github.com/ngoiz/pazy-model, with skin).
    """
    y = 0.03825 * np.array([0, 1, 4, 5, 8, 9, 12, 13, 14, 14.375])
    GJ = [7.99, 7.99, 7.99, 7.10, 7.10, 7.11, 7.11, 7.76, 13.4, 19.1]
    EI = [5.24, 5.09, 4.93, 4.93, 4.93, 4.93, 4.94, 4.97, 5.15, 5.30]
    axis = 0.441
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[-axis * 0.1, y_i, 0], chord=0.1, airfoil=asb.Airfoil("naca0018")
            )
            for y_i in y
        ],
    )
    return asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=velocity, alpha=alpha),
        EI=EI,
        GJ=GJ,
        EI_chordwise=3300,
        axis_x_over_c=axis,
        g=0,
        chordwise_resolution=4,
        **kwargs,
    )


@pytest.mark.parametrize(
    "alpha, velocity, measured, sharpy",
    [
        (5, 40, 0.1004, 0.0942),
        (5, 50, 0.1575, 0.1530),
        (7, 40, 0.136, 0.1265),
        (7, 55, 0.2551, 0.2320),
    ],
)
def test_pazy_wing_in_wind_tunnel(alpha, velocity, measured, sharpy):
    """
    Compare the tip deflection [m] of the Pazy wing, up to 46% of its span, with measurements in
    the Technion's wind tunnel, and with the nonlinear aeroelastic code SHARPy, with the same
    stiffnesses. Both are from https://github.com/ngoiz/pazy-aepw3-results (03_StaticAeroelastic).

    The measured wing bends 6 to 9% more, also in SHARPy, and by about as much under weights at its tip.
    """
    aero = make_pazy_wing(alpha, velocity).run()
    assert aero["heave"][-1] == pytest.approx(sharpy, rel=0.02)
    assert aero["heave"][-1] == pytest.approx(measured, rel=0.10)


def test_small_deflections_agree_with_beam():
    """
    A stiff wing deforms like a `CantileverBeam` under the loads from `get_spanwise_loads()`, and the
    loads at its root are those of the vortex lattice, minus the weight.
    """
    wing = make_wing(4, 0.5, x_over_c=0.35, airfoil=asb.Airfoil("naca2412"))
    wing = wing.subdivide_sections(24)
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=30, alpha=4)
    EI, GJ = 1e7, 1e7
    aero = asb.AeroelasticAnalysis(
        airplane=airplane,
        op_point=op_point,
        EI=EI,
        GJ=GJ,
        axis_x_over_c=0.35,
        mass_per_length=3,
        mass_x_over_c=0.45,
        point_masses=[asb.MassProperties(mass=5, x_cg=-0.3, y_cg=2)],
        load_factor=2,
        chordwise_resolution=4,
    ).run()

    vlm = asb.VortexLatticeMethod(
        airplane, op_point, spanwise_resolution=1, chordwise_resolution=4
    )
    loads = vlm.get_spanwise_loads(axis_x_over_c=0.35)
    y = np.concatenate([[0], loads["y"], [4]])
    beam = CantileverBeam(
        y=y,
        EI=EI,
        GJ=GJ,
        force_per_length=np.interp(y, loads["y"], loads["force_per_span"][2]),
        torque_per_length=np.interp(y, loads["y"], loads["torque_per_span"])
        + 2 * 9.81 * 3 * 0.1 * 0.5,
        point_torques={2: -2 * 9.81 * 5 * 0.3},
        mass_per_length=3,
        point_masses={2: 5},
        load_factor=2,
    )
    assert aero["heave"][-1] == pytest.approx(beam.heave[-1], rel=0.02)
    assert aero["twist"][-1] == pytest.approx(beam.twist[-1], rel=0.02)

    weight = 2 * 9.81
    assert aero["bending_moment"][0] == pytest.approx(
        loads["root_bending_moment"] - weight * (3 * 4 * 2 + 5 * 2), rel=1e-2
    )
    assert aero["torque"][0] == pytest.approx(
        loads["root_torque"] + weight * (3 * 4 * 0.05 - 5 * 0.3), rel=1e-2
    )
    assert aero["shear"][0] == pytest.approx(
        loads["root_shear"] - weight * (3 * 4 + 5), rel=1e-2
    )
    assert aero["shear"][-1] == pytest.approx(0, abs=1e-6)


def test_sweep():
    """
    Bending a swept-back wing up turns its nose down, which reduces its lift. With forward sweep, it is
    the other way around, and such a wing diverges early. (Bisplinghoff, Ashley and Halfman, 1955,
    Section 8-4)
    """
    results = {}
    for sweep in [-20, 0, 20]:
        analysis = asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[make_wing(5, 1, sweep)]),
            op_point=asb.OperatingPoint(velocity=20, alpha=3),
            EI=3e4,
            GJ=3e4,
            axis_x_over_c=0.4,
            chordwise_resolution=2,
        )
        aero = analysis.run()
        results[sweep] = aero["twist"][-1], analysis.get_divergence_speed()

    assert results[-20][0] > results[0][0] > 0 > results[20][0]
    assert results[-20][1] < 0.6 * results[0][1]
    assert results[20][1] == np.inf


def test_place_in_space_does_not_matter():
    """Moving the whole airplane changes nothing. Nor does the number of cross-sections."""
    wing = make_wing(5, 1, sweep=10)
    airplane = asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10)
    results = []
    for wing, xyz_ref in [
        (wing, [0, 0, 0]),
        (wing.translate([3, 0, -2]), [3, 0, -2]),
        (wing.subdivide_sections(4), [0, 0, 0]),
    ]:
        airplane = airplane.copy()
        airplane.wings = [wing]
        point = asb.MassProperties(
            mass=20, x_cg=xyz_ref[0] - 0.5, y_cg=2.2, z_cg=xyz_ref[2]
        )
        aero = asb.AeroelasticAnalysis(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=30, alpha=3),
            EI=3e4,
            GJ=3e4,
            axis_x_over_c=0.4,
            point_masses=[point],
            xyz_ref=xyz_ref,
            chordwise_resolution=2,
        ).run()
        results.append(
            [aero[k] for k in ["CL", "CD", "Cm"]]
            + [aero["heave"][-1], aero["twist"][-1], aero["torque"][0]]
        )
    assert results[1] == pytest.approx(results[0], rel=1e-6)
    assert results[2] == pytest.approx(results[0], rel=1e-6)


def test_in_optimization():
    """
    With `opti`, the equations join a larger problem: here, the angle of attack for a given lift, with
    variables in the geometry and the stiffness. The result agrees with the analysis on its own, and
    the sensitivity of the twist to the stiffness with finite differences.
    """

    def get_kwargs(chord, stiffness):
        wing = make_wing(3, chord, x_over_c=0.4)
        return dict(
            airplane=asb.Airplane(wings=[wing], s_ref=6, c_ref=1, b_ref=6),
            EI=stiffness * np.array([1.0, 0.5]) * 1e4,
            GJ=stiffness * np.array([1.0, 0.5]) * 1e4,
            axis_x_over_c=0.4,
            mass_per_length=stiffness,
            spanwise_resolution=5,
            chordwise_resolution=2,
        )

    opti = asb.Opti()
    alpha = opti.variable(init_guess=3)
    chord = opti.variable(init_guess=0.9)
    stiffness = opti.parameter(1.0)
    aero = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha=alpha),
        opti=opti,
        **get_kwargs(chord, stiffness),
    ).run()
    opti.subject_to([aero["L"] == 1000, chord == 1])
    twist = aero["twist"][-1]
    sol = opti.solve(verbose=False)

    alone = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha=sol(alpha)),
        **get_kwargs(1.0, 1.0),
    ).run()
    for key in ["L", "CD", "Cm"]:
        assert alone[key] == pytest.approx(sol(aero[key]), rel=1e-6)
    for key in ["heave", "twist", "bending_moment", "torque"]:
        assert alone[key] == pytest.approx(sol(aero[key]), rel=1e-5, abs=1e-6)

    ### Gradient: with the implicit function theorem, d(twist)/d(stiffness) at given lift
    import casadi as cas

    residuals = opti.g
    f = cas.Function(
        "f",
        [opti.x, opti.p],
        [
            cas.gradient(twist, stiffness)
            - cas.jacobian(residuals, stiffness).T
            @ cas.solve(cas.jacobian(residuals, opti.x).T, cas.gradient(twist, opti.x))
        ],
    )
    gradient = float(f(sol(opti.x), 1.0))

    def solve(value):
        sol = opti.solve(parameter_mapping={stiffness: value}, verbose=False)
        return sol(twist)

    step = 1e-3
    assert gradient == pytest.approx(
        (solve(1 + step) - solve(1 - step)) / (2 * step), rel=1e-3
    )

    with pytest.raises(ValueError, match="pass `opti`"):
        asb.AeroelasticAnalysis(
            op_point=asb.OperatingPoint(velocity=30, alpha=alpha),
            **get_kwargs(1.0, 1.0),
        ).run()


def test_with_trim():
    """`asb.Trim` can use this analysis: level flight with a flexible wing."""
    tail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[4, y, 0.5],
                chord=0.5,
                airfoil=symmetric_airfoil,
                control_surfaces=[asb.ControlSurface(name="Elevator", hinge_point=0.6)],
            )
            for y in (0, 1)
        ],
    )
    airplane = asb.Airplane(
        wings=[make_wing(5, 1, x_over_c=0.4), tail], s_ref=10, c_ref=1, b_ref=10
    )
    mass = 80.0
    trim = asb.Trim(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=20),
        mass_props=asb.MassProperties(mass=mass, x_cg=0),
        controls=["Elevator"],
        analysis=functools.partial(
            asb.AeroelasticAnalysis,
            EI=2e4,
            GJ=1e4,
            axis_x_over_c=0.4,
            mass_per_length=2,
            spanwise_resolution=6,
            chordwise_resolution=2,
        ),
    )
    assert trim.aero["L"] == pytest.approx(mass * 9.81, rel=1e-4)
    assert trim.aero["Cm"] == pytest.approx(0, abs=1e-5)
    assert trim.aero["twist"][-1] > 0.1
    assert trim.aero["heave"][-1] > 0.1


def test_bad_input():
    airplane = asb.Airplane(wings=[make_wing(5, 1)])
    analyze = functools.partial(
        asb.AeroelasticAnalysis,
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=20, alpha=3),
        axis_x_over_c=0.4,
        EI=1e4,
        GJ=1e4,
        spanwise_resolution=6,
        chordwise_resolution=1,
    )
    with pytest.raises(ValueError, match="`EI` must be"):
        analyze(EI=np.ones(5))
    with pytest.raises(ValueError, match="not on the flexible wing"):
        analyze(point_masses=[asb.MassProperties(mass=1, y_cg=-2)])
    with pytest.raises(ValueError, match="single operating point"):
        analyze(op_point=asb.OperatingPoint(velocity=np.array([10, 20])))
    with pytest.raises(RuntimeError, match="too soft"):
        analyze(EI=0.1, GJ=1e9).run()
