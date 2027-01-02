"""Tests what `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` have in common."""

import warnings
from typing import Any

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.airfoils import (
    AirfoilWithoutMoment,
)

ANALYSES = [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]


def analyze(AnalysisClass, airplane, spanwise_resolution=2, **kwargs):
    """Set up an analysis with a coarse mesh. The remaining arguments are those of the operating point."""
    options = {}
    for name in (
        "xyz_ref",
        "align_trailing_vortices_with_wind",
        "added_velocity",
        "include_profile_drag",
    ):
        if name in kwargs:
            options[name] = kwargs.pop(name)
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3
    if AnalysisClass is asb.LiftingLine:
        options["model_size"] = "medium"  # As in `NonlinearLiftingLine`
    point: dict[str, Any] = {"velocity": 20, **kwargs}
    return AnalysisClass(
        airplane=airplane,
        op_point=asb.OperatingPoint(**point),
        spanwise_resolution=spanwise_resolution,
        **options,
    )


def make_airplane(side=1, fuselage=False) -> asb.Airplane:
    """
    Make an airplane whose two sides differ: one aileron is down and the other one up, and the only fin, with a rudder,
    is to the right of the centerline. With `side=-1`, this is its mirror image. With `fuselage`, it has one.
    """
    aileron = asb.ControlSurface(symmetric=False, deflection_deg=side * 6)
    rudder = asb.ControlSurface(deflection_deg=side * 10)

    def make_wing(root, tip, airfoil="naca0010", surfaces=(), symmetric=True):
        return asb.Wing(
            symmetric=symmetric,
            xsecs=[
                asb.WingXSec(
                    xyz_le=xyz_le,
                    chord=chord,
                    twist_deg=twist,
                    airfoil=asb.Airfoil(airfoil),
                    control_surfaces=list(surfaces),
                )
                for xyz_le, chord, twist in (root, tip)
            ],
        )

    return asb.Airplane(
        wings=[
            make_wing(
                ([0, 0, 0], 1, 1), ([0.9, 4, 0.3], 0.6, -1), "naca2412", [aileron]
            ),
            make_wing(([4, 0, 0.5], 0.6, -2), ([4.2, 1.2, 0.5], 0.4, -2)),
            make_wing(
                ([4, side * 0.3, 0.6], 0.6, 0),
                ([4.3, side * 0.3, 1.5], 0.4, 0),
                surfaces=[rudder],
                symmetric=False,
            ),
        ],
        fuselages=(
            [
                asb.Fuselage(
                    xsecs=[
                        asb.FuselageXSec(xyz_c=[x, 0, z], radius=radius)
                        for x, z, radius in [
                            (-1, 0, 0),
                            (0, 0, 0.3),
                            (3, 0.1, 0.25),
                            (5, 0.4, 0.05),
                        ]
                    ]
                )
            ]
            if fuselage
            else []
        ),
        xyz_ref=[0.5, 0, 0.1],
        s_ref=6.4,
        c_ref=0.8,
        b_ref=8,
    )


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_results_in_all_axes_and_about_another_point(AnalysisClass):
    """
    Geometry axes point aft, right and up; body axes forward, right and down. In wind axes, x points into the wind, and
    z down in the airplane's plane of symmetry.
    """
    alpha, beta = 7, 10
    airplane = make_airplane()
    aero = analyze(AnalysisClass, airplane, alpha_deg=alpha, beta_deg=beta).run()
    F_g, M_g = np.array(aero["F_g"]), np.array(aero["M_g"])

    from_geometry_to_body = np.diag([-1, 1, -1])
    from_body_to_wind = np.array(
        [
            [np.cosd(alpha) * np.cosd(beta), np.sind(beta), np.sind(alpha) * np.cosd(beta)],
            [-np.cosd(alpha) * np.sind(beta), np.cosd(beta), -np.sind(alpha) * np.sind(beta)],
            [-np.sind(alpha), 0, np.cosd(alpha)],
        ]
    )  # fmt: skip
    for vector, name in ((F_g, "F"), (M_g, "M")):
        body = from_geometry_to_body @ vector
        assert np.array(aero[name + "_b"]) == pytest.approx(body)
        assert np.array(aero[name + "_w"]) == pytest.approx(from_body_to_wind @ body)
    assert [-aero["D"], aero["Y"], -aero["L"]] == pytest.approx(list(aero["F_w"]))
    assert [aero["l_b"], aero["m_b"], aero["n_b"]] == pytest.approx(list(aero["M_b"]))

    qS = 0.5 * asb.Atmosphere().density() * 20**2 * airplane.s_ref
    for coefficient, load, length in (
        *[("CL", "L", 1), ("CD", "D", 1), ("CY", "Y", 1)],
        *[("Cl", "l_b", 8), ("Cm", "m_b", 0.8), ("Cn", "n_b", 8)],
    ):
        assert aero[load] != pytest.approx(0, abs=0.1)
        assert aero[coefficient] == pytest.approx(aero[load] / (qS * length))
    if AnalysisClass is asb.NonlinearLiftingLine:
        assert aero["D_induced"] + aero["D_profile"] == pytest.approx(aero["D"])
        for coefficient, load in (
            ("CD_induced", "D_induced"),
            ("CD_profile", "D_profile"),
        ):
            assert aero[coefficient] == pytest.approx(aero[load] / qS)
        assert aero["CL_over_CD"] == pytest.approx(aero["L"] / aero["D"])

    # The moment about another point follows from that about the first one
    offset = np.array([1, -2, 0.7])
    moved = analyze(
        AnalysisClass,
        airplane,
        alpha_deg=alpha,
        beta_deg=beta,
        xyz_ref=airplane.xyz_ref + offset,
    ).run()
    assert np.array(moved["F_g"]) == pytest.approx(F_g)
    assert np.array(moved["M_g"]) == pytest.approx(M_g - np.cross(offset, F_g))


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_mirrored_airplane(AnalysisClass):
    """The mirror image of an airplane in the mirrored flow has the mirrored loads."""
    aero, mirrored = [
        analyze(
            AnalysisClass,
            make_airplane(side),
            alpha_deg=4,
            beta_deg=side * 3,
            p=side * 0.4,
            q=0.3,
            r=side * -0.2,
        ).run()
        for side in (1, -1)
    ]
    for key in ("CL", "CD", "Cm"):
        assert mirrored[key] == pytest.approx(aero[key], rel=1e-5)
    for key in ("CY", "Cl", "Cn"):
        assert abs(aero[key]) > 0.002
        assert mirrored[key] == pytest.approx(-aero[key], rel=1e-5)


@pytest.mark.parametrize(
    "AnalysisClass, options",
    [
        (asb.VortexLatticeMethod, {}),
        (asb.VortexLatticeMethod, {"align_trailing_vortices_with_wind": True}),
        (asb.LiftingLine, {}),
        (asb.NonlinearLiftingLine, {}),
    ],
    ids=[
        "VortexLatticeMethod",
        "with a wake along the wind",
        "LiftingLine",
        "NonlinearLiftingLine",
    ],
)
def test_stability_derivatives_against_differences_of_run(AnalysisClass, options):
    """
    The derivatives are exact: in sideslip, with rates and deflected control surfaces, they equal the closest of central
    differences with several steps, within the error of these. All are per radian, where those by the rates are per radian
    of p b / (2 V), q c / (2 V) and r b / (2 V). About the neutral points, there is (almost) no moment due to angle of
    attack or sideslip.
    """
    airplane = make_airplane()
    state = {"alpha_deg": 3, "beta_deg": 2, "p": 0.1, "q": 0.2, "r": -0.1}
    aero = analyze(
        AnalysisClass, airplane, **state, **options
    ).run_with_stability_derivatives()

    radians = {"alpha_deg": 180 / np.pi, "beta_deg": 180 / np.pi}
    radians |= {"p": 2 * 20 / 8, "q": 2 * 20 / 0.8, "r": 2 * 20 / 8}
    for name, radian in radians.items():
        differences = []
        for step in (1e-3, 1e-4, 1e-5, 1e-6):
            ahead, behind = [
                analyze(
                    AnalysisClass,
                    airplane,
                    **{**state, name: state[name] + sign * step * radian},
                    **options,
                ).run()
                for sign in (1, -1)
            ]
            differences.append(
                {
                    c: (ahead[c] - behind[c]) / (2 * step)
                    for c in ("CL", "CD", "CY", "Cl", "Cm", "Cn")
                }
            )
        for coefficient in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            exact = aero[coefficient + name[0]]
            closest = min(
                (d[coefficient] for d in differences), key=lambda d: abs(d - exact)
            )
            assert exact == pytest.approx(closest, rel=1e-6, abs=1e-8), (
                coefficient + name[0]
            )

    state = {"alpha_deg": 3, "beta_deg": 2}
    aero = analyze(
        AnalysisClass, airplane, **state, **options
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    about_neutral_point, about_lateral_neutral_point = [
        analyze(
            AnalysisClass, airplane, xyz_ref=[aero[x_np], 0, 0.1], **state, **options
        ).run_with_stability_derivatives(p=False, q=False, r=False)
        for x_np in ("x_np", "x_np_lateral")
    ]
    assert about_neutral_point["Cma"] == pytest.approx(0, abs=0.01 * abs(aero["Cma"]))
    # In sideslip, the drag has a side force along the body, too, which `x_np_lateral` may leave out.
    moment_of_drag = (aero["x_np_lateral"] - 0.5) * aero["CD"] / 8
    assert aero["Cnb"] > 0.05
    assert about_lateral_neutral_point["Cnb"] == pytest.approx(
        0, abs=1.1 * moment_of_drag
    )


def make_single_wing() -> asb.Airplane:
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, y, 0], chord=chord, airfoil=asb.Airfoil("naca2412")
                    )
                    for x, y, chord in [(0, 0, 1), (0.8, 3, 0.6)]
                ],
            )
        ],
        xyz_ref=[0.4, 0, 0.2],
        c_ref=0.8,
    )


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_velocity_field(AnalysisClass):
    """
    Around each strip of the wing, the circulation of the flow (the closed line integral of the velocity) is the
    strength of its vortices, also in compressible flow. And far ahead of the wing, there is only the wind.
    """
    airplane = make_single_wing()
    analysis = analyze(AnalysisClass, airplane, velocity=200, alpha_deg=3, beta_deg=2)
    analysis.run()

    angles = np.linspace(0, 360, 200, endpoint=False)
    y_vortices = analysis.vortex_centers[:, 1]
    y = np.max(y_vortices)  # The strip at the right tip
    circle = np.stack([1 + 1.5 * np.cosd(angles), y + 0 * angles, np.sind(angles)], axis=1)  # fmt: skip
    steps = np.stack([-1.5 * np.sind(angles), 0 * angles, np.cosd(angles)], axis=1) * np.radians(360 / 200)  # fmt: skip
    # With lift, the air is faster above the wing, so the circulation is clockwise as seen from the left tip.
    circulation = -np.sum(analysis.get_velocity_at_points(circle) * steps)
    strength = np.sum(analysis.vortex_strengths[y_vortices == y])
    assert strength > 3
    assert circulation == pytest.approx(strength, rel=1e-4)

    # The air that an airplane meets if it turns: V - omega x r, in geometry axes
    analysis = analyze(
        AnalysisClass, airplane, alpha_deg=3, beta_deg=2, p=0.1, q=0.2, r=0.3
    )
    analysis.run()
    point = np.array([-90, 40, 30])
    wind = 20 * np.array([np.cosd(3) * np.cosd(2), -np.sind(2), np.sind(3) * np.cosd(2)])  # fmt: skip
    assert np.array(analysis.steady_freestream_velocity) == pytest.approx(wind)
    expected = wind - np.cross([-0.1, 0.2, -0.3], point - airplane.xyz_ref)
    velocity = analysis.get_velocity_at_points(np.stack([point, point]))
    assert velocity == pytest.approx(np.stack([expected, expected]), abs=2e-3)

    if AnalysisClass is asb.VortexLatticeMethod:  # No air flows through the wing
        normal_velocities = np.sum(
            analysis.get_velocity_at_points(analysis.collocation_points)
            * analysis.normal_directions,
            axis=1,
        )
        assert normal_velocities == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_wake_along_the_wind(AnalysisClass):
    """
    With `align_trailing_vortices_with_wind`, the wake is where the wind takes it, also in compressible flow: a loop
    around the wake of the right half, 10 m behind the wing, encloses the circulation of the root.
    """
    analysis = analyze(
        AnalysisClass,
        make_single_wing(),
        velocity=200,
        alpha_deg=10,
        align_trailing_vortices_with_wind=True,
    )
    analysis.run()
    angles = np.linspace(0, 360, 400, endpoint=False)
    zeros = 0 * angles
    loop = np.stack(
        [zeros + 11, 1.6 + 1.8 * np.cosd(angles), 10 * np.tand(10) + 0.4 * np.sind(angles)], axis=1
    )  # fmt: skip
    steps = np.stack([zeros, -1.8 * np.sind(angles), 0.4 * np.cosd(angles)], axis=1) * np.radians(360 / 400)  # fmt: skip
    circulation = np.sum(analysis.get_induced_velocity_at_points(loop) * steps)
    y = analysis.vortex_centers[:, 1]
    of_root = np.sum(analysis.vortex_strengths[y == np.min(y[y > 0])])
    assert of_root > 10
    assert circulation == pytest.approx(of_root, rel=0.001)


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_streamlines(AnalysisClass):
    """By default, they start at the trailing edge, and are five reference chords long."""
    analysis = analyze(AnalysisClass, make_single_wing(), alpha_deg=8)
    analysis.run()
    streamlines = analysis.trace_streamlines(n_steps=8)
    n = len(streamlines)
    assert n >= 100 and streamlines.shape == (n, 8, 3)
    with pytest.raises(AttributeError, match=r"trace_streamlines\(\)"):  # It keeps nothing
        analysis.streamlines

    x, y, z = streamlines[
        :, 0
    ].T  # The trailing edge runs from x = 1 to 1.4 m, 3 m from the root.
    assert x == pytest.approx(1 + 0.4 / 3 * np.abs(y), abs=0.002)
    assert z == pytest.approx(0, abs=0.01)
    assert np.min(y) == pytest.approx(-np.max(y)) and np.max(y) > 2.9

    steps = np.diff(streamlines, axis=1)
    lengths = np.linalg.norm(steps, axis=-1)
    assert lengths == pytest.approx(5 * 0.8 / 8)
    velocities = analysis.get_velocity_at_points(streamlines[:, 3])
    speeds = np.linalg.norm(velocities, axis=1)
    assert steps[:, 3] == pytest.approx(velocities / speeds[:, None] * 0.5)

    seeds = np.array([[-2, 1, 0.5], [3, -1, 0.2]])
    batch = analysis.trace_streamlines(np.stack([seeds, seeds]), n_steps=5, length=10)
    assert batch.shape == (2, 2, 5, 3)  # Seed points (..., 3) give (..., n_steps, 3)
    assert batch[1, 0, 0] == pytest.approx(seeds[0])
    assert np.linalg.norm(np.diff(batch[1, 0], axis=0), axis=-1) == pytest.approx(2)

    # The method of version 4 gives the xyz components before the steps, and keeps them for `draw()`
    with pytest.warns(DeprecationWarning, match=r"until version 6\. Use `trace_streamlines\(\)`"):
        old = analysis.calculate_streamlines(seeds, 5, 10)
    assert analysis.streamlines is old and old.shape == (2, 3, 5)
    assert np.moveaxis(old, 1, 2) == pytest.approx(batch[0], rel=1e-15)
    with pytest.warns(DeprecationWarning):  # One seed point of shape (3,) is one line, as in version 4
        assert analysis.calculate_streamlines(seeds[0], 5, 10) == pytest.approx(old[:1], rel=1e-15)
    assert analysis.trace_streamlines(np.zeros((0, 3)), n_steps=5).shape == (0, 5, 3)

    # Neither layout is drawn as the other: the argument is (..., n_steps, 3), the attribute (n, 3, n_steps)
    with pytest.raises(ValueError, match=r"\(\.\.\., n_steps, 3\).*trace_streamlines.*np\.moveaxis"):
        analysis.draw(show=False, streamlines=old)
    analysis.streamlines = batch[0]
    with pytest.raises(ValueError, match=r"\(n, 3, n_steps\).*trace_streamlines.*np\.moveaxis"):
        analysis.draw(show=False)

    # With unknowns of an `Opti`
    opti = asb.Opti()
    velocity = opti.variable(init_guess=10.0)
    opti.subject_to(velocity == 20)
    in_opti = analyze(AnalysisClass, make_single_wing(), alpha_deg=8, velocity=velocity)
    in_opti.run()
    streamlines = in_opti.trace_streamlines(seeds, n_steps=5, length=10)
    sol = opti.solve(verbose=False)
    assert sol(streamlines) == pytest.approx(batch[0], rel=1e-6)


@pytest.mark.parametrize("backend", ["pyvista", "plotly"])
@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_draw(AnalysisClass, backend):
    """
    The panels have the color of their vortex strength, and the streamlines are those given, or those that a script for
    version 4 set, (n, 3, n_steps).
    """
    package = pytest.importorskip(backend)
    if backend == "pyvista" and package.vtk_version_info < (9, 4):
        pytest.skip("Without a display, VTK before 9.4 aborts the process")
    analysis = analyze(AnalysisClass, make_single_wing(), alpha_deg=8)
    analysis.run()
    seeds = np.array([[1.5, 1, 0], [1.5, 2, 0]])
    streamlines = analysis.trace_streamlines(seeds, n_steps=4)
    if backend == "pyvista":
        figure = analysis.draw(backend=backend, show=False, streamlines=streamlines)
    else:
        analysis.streamlines = np.moveaxis(streamlines, -1, -2)
        figure = analysis.draw(backend=backend, show=False, colorbar_label="My label")  # Kept, also without `c`
    n_panels = len(analysis.vortex_strengths)
    if backend == "pyvista":
        panels, *streamlines = figure.meshes
        assert panels.n_cells == n_panels
        assert panels.active_scalars == pytest.approx(analysis.vortex_strengths)
        assert [line.points[0] for line in streamlines] == [
            pytest.approx(seed) for seed in seeds
        ]
    else:
        panels, _, streamlines = figure.data
        assert panels.colorbar.title.text == "My label"
        # Four corners each
        assert panels.intensity == pytest.approx(
            np.repeat(analysis.vortex_strengths, 4)
        )
        assert streamlines.x[0] == 1.5 and streamlines.y[0] == 1


def make_fuselage(x, y, radii) -> asb.Fuselage:
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x_i, y, 0], radius=radius)
            for x_i, radius in zip(x, radii)
        ]
    )


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_flow_around_a_fuselage(AnalysisClass):
    """
    A nose that widens to an area A is a source with a volume flux of A times the airspeed (as of a Rankine half-body).
    From far away, it does not matter how it widens, and a tail that closes again cancels it.
    """
    points = np.array([[-80, 0, 0], [0, 60, 80]])

    def get_velocities(radii):
        return analyze(
            AnalysisClass,
            asb.Airplane(
                wings=make_single_wing().wings,
                fuselages=[make_fuselage([0, 1, 2, 3], 0, radii)],
            ),
        )._calculate_fuselage_influences(points)

    flux = 20 * np.pi * 0.5**2
    assert get_velocities([0, 0.4, 0.5, 0.5]) == pytest.approx(
        flux / (4 * np.pi) * np.array([[-1 / 80**2, 0, 0], [0, 0.6 / 100**2, 0.8 / 100**2]]),
        rel=0.05, abs=0.02 * flux / (4 * np.pi) / 80**2,
    )  # fmt: skip
    assert get_velocities([0, 0.5, 0.5, 0]) == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("speeds", [[10, 20, 30], [10, 20]], ids=["as many as the sources", "2"])
def test_flow_around_a_fuselage_for_a_batch(speeds):
    """
    For a batch of speeds, the velocities are those of each speed alone, after the batch axis. With 3 speeds, as many as
    the sources (the area changes), they were silently those of the first speed's (u, v, w), and an error otherwise.
    """
    points = np.array([[-80, 0, 0], [0, 60, 80]])
    airplane = asb.Airplane(wings=make_single_wing().wings, fuselages=[make_fuselage([0, 1, 2, 3], 0, [0, 0.4, 0.5, 0.5])])
    batch = analyze(asb.LiftingLine, airplane, velocity=np.array(speeds, dtype=float))._calculate_fuselage_influences(points)
    one_at_a_time = [analyze(asb.LiftingLine, airplane, velocity=v)._calculate_fuselage_influences(points) for v in speeds]
    assert np.shape(batch) == (len(speeds), 2, 3)
    assert batch == pytest.approx(np.stack(one_at_a_time), rel=1e-12, abs=1e-15)
    opti = asb.Opti()  # Where a column of the speeds and a vector of as many sources would be an ambiguous pair
    in_opti = analyze(asb.LiftingLine, airplane, velocity=opti.parameter(np.array(speeds, dtype=float)))
    assert opti.value(in_opti._calculate_fuselage_influences(points)) == pytest.approx(batch, rel=1e-12, abs=1e-15)


def test_flow_around_two_fuselages():
    """The velocities that they induce add up."""
    fuselages = [make_fuselage([0, 1, 4], y, [0, 0.5, 0.4]) for y in (-1, 1)]
    points = np.array([[-1, 0.5, 0], [2, 0, 1]])
    alone, other, both = [
        analyze(
            asb.LiftingLine,
            asb.Airplane(wings=make_single_wing().wings, fuselages=group),
        )._calculate_fuselage_influences(points)
        for group in (fuselages[:1], fuselages[1:], fuselages)
    ]
    assert both == pytest.approx(alone + other)


@pytest.mark.parametrize(
    "AnalysisClass, drag", [(asb.VortexLatticeMethod, "CD"), (asb.NonlinearLiftingLine, "CD_induced")]
)  # fmt: skip
def test_induced_drag_of_an_elliptic_wing(AnalysisClass, drag):
    """An elliptic wing without twist has the least induced drag, CL^2 / (pi AR)."""
    semispan, root_chord = 5, 1
    y = semispan * np.sind(np.linspace(0, 88, 12))
    xsecs = []
    for y_i in y:
        chord = root_chord * np.sqrt(1 - (y_i / semispan) ** 2)
        xsecs.append(
            asb.WingXSec(
                xyz_le=[-chord / 4, y_i, 0], chord=chord, airfoil=asb.Airfoil("naca0012")
            )
        )  # fmt: skip
    airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)])
    aero = analyze(AnalysisClass, airplane, spanwise_resolution=1, alpha_deg=5).run()
    AR = (2 * semispan) ** 2 / airplane.s_ref
    assert AR == pytest.approx(40 / np.pi, rel=0.01)
    assert aero[drag] == pytest.approx(aero["CL"] ** 2 / (np.pi * AR), rel=0.02)


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_wing_with_a_high_aspect_ratio_acts_like_its_airfoil(AnalysisClass):
    """The lift, the drag and the pitching moment about the quarter chord are those of the 2D flow."""
    airfoil, span = asb.Airfoil("naca4412"), 400
    xsecs = [asb.WingXSec([-0.25, y, 0], chord=1, airfoil=airfoil) for y in (0, span)]
    analysis = analyze(
        AnalysisClass,
        asb.Airplane(wings=[asb.Wing(xsecs=xsecs)], xyz_ref=[0, span / 2, 0]),
        spanwise_resolution=8,
        alpha_deg=5,
    )
    aero, op_point = analysis.run(), analysis.op_point
    downwash = np.degrees(aero["CL"] / (np.pi * span))
    expected = airfoil.get_aero_from_neuralfoil(
        alpha_deg=5 - downwash,
        Re=op_point.reynolds(1),
        mach=op_point.mach(),
        model_size="medium" if AnalysisClass is asb.LiftingLine else "large",
    )
    assert aero["CL"] == pytest.approx(expected["CL"], rel=0.01)
    # The induced drag is small. Without taper, it is between one and two times that of an elliptic wing.
    CDi = aero["CL"] ** 2 / (np.pi * span)
    assert aero["CD"] == pytest.approx(expected["CD"] + 1.5 * CDi, abs=0.5 * CDi)
    assert aero["Cm"] == pytest.approx(expected["CM"], rel=0.02)

    # A pitch rate about the quarter chord curves the flow along the chord, as a camber would. By thin-airfoil theory,
    # this changes the moment by -pi / 4 per unit of q c / (2 V), times Prandtl and Glauert's 1 / beta (here softened,
    # as in NeuralFoil's moment), besides the airfoil's own moment at the angle of 3/4 of the chord, which is left out
    # here. (It used to be the only change.)
    xsecs = [asb.WingXSec([-0.25, y, 0], chord=1, airfoil=AirfoilWithoutMoment("naca4412")) for y in (0, span)]
    for velocity in (20, 170):
        analysis = analyze(
            AnalysisClass,
            asb.Airplane(wings=[asb.Wing(xsecs=xsecs)], xyz_ref=[0, span / 2, 0]),
            spanwise_resolution=8,
            velocity=velocity,
            alpha_deg=0,
        )
        aero = analysis.run_with_stability_derivatives(alpha=False, beta=False, p=False, r=False)
        beta = np.sqrt(1 - analysis.op_point.mach() ** 2)
        assert aero["Cmq"] == pytest.approx(-np.pi / 4 / beta, rel=0.015)


def get_loads(aero: dict) -> np.ndarray:
    return np.concatenate([np.ravel(aero["F_g"]), np.ravel(aero["M_g"])])


def uniform(velocity):
    return lambda points: np.ones_like(points) * velocity


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_added_velocity_like_a_change_of_the_freestream(AnalysisClass):
    """
    A uniform `added_velocity` gives the loads of the same change of the freestream, and the field of a rotation those of
    the rotation rates, for sections without moments; also in a batch. (The Mach number is zero, since the vortex lattice
    takes that of `op_point`.) A field of zero changes nothing, bit for bit.
    """
    airplane = make_airplane()
    fluid = asb.UniformFluid(
        density=1.2, dynamic_viscosity=1.8e-5, speed_of_sound=np.inf, pressure=1e5
    )
    state = {"atmosphere": fluid, "alpha_deg": 4, "beta_deg": 3}
    change = np.array([0.7, -0.4, 1.1])  # In geometry axes: aft, right, up
    wind = analyze(
        AnalysisClass, airplane, **state
    ).op_point.compute_freestream_velocity_geometry_axes()
    u, v, w = wind + change
    speed = np.sqrt(u**2 + v**2 + w**2)
    changed = {
        "velocity": speed,
        "alpha_deg": np.arctan2d(w, u),
        "beta_deg": np.arcsind(-v / speed),
    }
    # In the vortex lattice, also the profile drag of each strip
    options = (
        {"include_profile_drag": True}
        if AnalysisClass is asb.VortexLatticeMethod
        else {}
    )
    in_changed_freestream = analyze(AnalysisClass, airplane, **{**state, **changed}, **options).run()
    expected = get_loads(in_changed_freestream)
    aero = analyze(
        AnalysisClass, airplane, **state, added_velocity=uniform(change), **options
    ).run()
    assert get_loads(aero) == pytest.approx(
        expected, rel=1e-12, abs=1e-12 * np.max(np.abs(expected))
    )
    # Both parts of the drag are taken along the wind that each strip meets, that of the changed freestream here; `D`
    # along the wind axis of `op_point`, so it also holds the field's tilt of the lift
    for key in ("D_induced", "D_profile"):
        assert aero[key] == pytest.approx(in_changed_freestream[key], rel=1e-10)
    assert aero["D"] != pytest.approx(aero["D_induced"] + aero["D_profile"], rel=1e-3)

    # A batch: each operating point with the same field
    batch = analyze(
        AnalysisClass,
        airplane,
        **{**state, "alpha_deg": np.array([4, 6])},
        added_velocity=uniform(change),
        **options,
    )
    in_batch = batch.run()
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "D_induced", "D_profile"):
        assert in_batch[key][0] == pytest.approx(aero[key], rel=1e-10)

    # Without moments of the sections, whose force in rotation the field does not give (see
    # `test_section_moments_do_no_work_in_rotation`)
    for wing in airplane.parts:
        for xsec in wing.xsecs:
            xsec.airfoil = AirfoilWithoutMoment(xsec.airfoil.name)
    rates = {"p": 0.3, "q": -0.2, "r": 0.25}
    rotating = analyze(AnalysisClass, airplane, **state, **rates)
    expected = get_loads(rotating.run())
    rotation = -np.array([-rates["p"], rates["q"], -rates["r"]])
    in_field = analyze(
        AnalysisClass,
        airplane,
        **state,
        added_velocity=lambda points: np.cross(rotation, points - airplane.xyz_ref),
    )
    aero = in_field.run()
    # In the vortex lattice, the drag from the wake is along the wind that each panel meets, with the field.
    tolerance = 1e-3 if AnalysisClass is asb.VortexLatticeMethod else 1e-12
    if AnalysisClass is not asb.VortexLatticeMethod:
        # The lifting lines' sections keep the moment of the flow's curvature along the chord, whose force along each
        # strip's flow only a rotation gives: all else is the same
        couple_forces = rotating.forces_geometry - in_field.forces_geometry
        u = in_field.freestream_velocities
        assert np.cross(couple_forces, u) == pytest.approx(
            0, abs=1e-12 * np.max(np.abs(rotating.forces_geometry)) * np.max(np.abs(u))
        )
        assert np.max(np.abs(couple_forces)) > 1e-6 * np.max(np.abs(rotating.forces_geometry))
        arms = in_field.vortex_centers - np.array(airplane.xyz_ref)
        expected = expected - np.concatenate(
            [np.sum(couple_forces, axis=0), np.sum(np.cross(arms, couple_forces), axis=0)]
        )
    assert get_loads(aero) == pytest.approx(
        expected, rel=tolerance, abs=tolerance * np.max(np.abs(expected))
    )

    analysis = analyze(AnalysisClass, airplane, **state)
    with_zeros = analyze(
        AnalysisClass, airplane, **state, added_velocity=lambda points: 0 * points
    )
    aero, aero_with_zeros = analysis.run(), with_zeros.run()
    assert all(
        np.all(aero_with_zeros[k] == aero[k]) for k in ("F_g", "M_g", "CL", "CD", "Cl")
    )
    assert np.all(with_zeros.vortex_strengths == analysis.vortex_strengths)


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_added_velocity_reaches_the_fuselages(AnalysisClass):
    """
    In the lifting lines, the fuselages, whose loads come from `AeroBuildup`, meet the field too: a uniform one gives the
    loads of the same change of the freestream, fuselage included.
    """
    airplane = make_airplane(fuselage=True)
    state = {"velocity": 30, "alpha_deg": 4, "beta_deg": 3}
    change = np.array([0.7, -0.4, 1.1])
    wind = analyze(
        AnalysisClass, airplane, **state
    ).op_point.compute_freestream_velocity_geometry_axes()
    u, v, w = wind + change
    speed = np.sqrt(u**2 + v**2 + w**2)
    changed = {
        "velocity": speed,
        "alpha_deg": np.arctan2d(w, u),
        "beta_deg": np.arcsind(-v / speed),
    }
    expected = get_loads(analyze(AnalysisClass, airplane, **changed).run())
    aero = analyze(
        AnalysisClass, airplane, **state, added_velocity=uniform(change)
    ).run()
    assert get_loads(aero) == pytest.approx(
        expected, rel=1e-10, abs=1e-10 * np.max(np.abs(expected))
    )


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_added_velocity_linear_in_y_rolls_the_wing(AnalysisClass):
    """
    On a flat wing, an upwash w = p * y is the roll rate p: the wing that goes down meets air from below. An antisymmetric
    field rolls the wing to the side with less lift, and the mirrored field the other way.
    """
    airplane = make_single_wing()
    airplane.xyz_ref = [0.4, 0, 0]  # In the plane of the wing
    p = 0.2
    rolling = analyze(AnalysisClass, airplane, alpha_deg=3, p=p).run()
    in_field = analyze(
        AnalysisClass,
        airplane,
        alpha_deg=3,
        added_velocity=lambda points: np.stack(
            [0 * points[:, 0], 0 * points[:, 0], p * points[:, 1]], axis=1
        ),
    ).run()
    assert rolling["Cl"] < -0.01  # It damps the roll
    tolerance = 1e-3 if AnalysisClass is asb.VortexLatticeMethod else 1e-12
    assert get_loads(in_field) == pytest.approx(
        get_loads(rolling),
        rel=tolerance,
        abs=tolerance * np.max(np.abs(get_loads(rolling))),
    )

    def gust(amplitude):  # Up on the right, down on the left
        return lambda points: np.stack(
            [0 * points[:, 0], 0 * points[:, 0], amplitude * np.sin(points[:, 1])],
            axis=1,
        )

    aero, mirrored = [
        analyze(AnalysisClass, airplane, alpha_deg=3, added_velocity=gust(a)).run()
        for a in (1, -1)
    ]
    assert aero["Cl"] < -0.01
    assert mirrored["Cl"] == pytest.approx(-aero["Cl"], rel=1e-6)


def test_spanwise_gust_on_an_elliptic_wing():
    """
    By lifting-line theory, an elliptic wing at zero lift in an upwash w(y) = V g (16 y^2 / b^2 - 1) gets the circulation
    2 b V A_3 sin(3 theta), with y = b / 2 cos(theta) and A_3 = mu g / (1 + 3 mu), mu = 2 / AR; no lift; and a thrust,
    CD = -pi AR A_3 g / (1 + 3 mu), as its lift tilts forward where the air rises. (Glauert, "The Elements of Aerofoil
    and Airscrew Theory", 1926, ch. 11: the Fourier series of the lift.) The vortex lattice gets there as the aspect ratio
    grows: at 20, the thrust is 3.4% lower, and the peaks of the lift 5.4%.
    """
    AR, span, V, g = 20, 10, 20, 0.02
    root_chord = 4 * span / (np.pi * AR)
    angles = np.linspace(np.pi / 2, 0, 31)
    xsecs = [
        asb.WingXSec(
            [-root_chord / 4 * np.sin(t), span / 2 * np.cos(t), 0],
            root_chord * np.sin(t) + 1e-6,
            airfoil=asb.Airfoil("naca0008"),
        )
        for t in angles
    ]
    wing = asb.Wing(symmetric=True, xsecs=xsecs)
    airplane = asb.Airplane(wings=[wing], b_ref=span)

    def gust(points):
        w = V * g * (16 * points[:, 1] ** 2 / span**2 - 1)
        return np.stack([0 * w, 0 * w, w], axis=1)

    analysis = analyze(
        asb.VortexLatticeMethod,
        airplane,
        spanwise_resolution=1,
        velocity=V,
        added_velocity=gust,
    )
    aero = analysis.run()
    mu = 2 / AR
    A_3 = mu * g / (1 + 3 * mu)
    assert aero["CD"] == pytest.approx(-np.pi * AR * A_3 * g / (1 + 3 * mu), rel=0.04)
    assert aero["CL"] == pytest.approx(0, abs=0.01 * A_3 * np.pi * AR)

    loads = analysis.get_spanwise_loads(wing)
    theta = np.arccos(np.clip(2 * np.ravel(loads["y"]) / span, -1, 1))
    density = analysis.op_point.atmosphere.density()
    expected = density * V * (2 * span * V * A_3 * np.sin(3 * theta))  # rho V Gamma
    assert np.ravel(loads["lift_per_span"]) == pytest.approx(
        expected, abs=0.06 * np.max(expected)
    )


def test_added_velocity_in_still_air():
    """
    In still air, as in a hover, a uniform field of speed u gives the loads of flight at u. Where the air at a panel
    stands still, also where a field cancels the freestream, the direction of its drag from the wake has no kink and no
    NaN: at u = 0, the lift has the slope zero.
    """
    torch = pytest.importorskip("torch")
    airplane = make_single_wing()
    fluid = asb.UniformFluid(  # The Mach number is that of `op_point`: zero
        density=1.2, dynamic_viscosity=1.8e-5, speed_of_sound=np.inf, pressure=1e5
    )

    def run(speed, alpha_deg=0.0):
        return analyze(
            asb.VortexLatticeMethod,
            airplane,
            atmosphere=fluid,
            velocity=0,
            alpha_deg=alpha_deg,
            added_velocity=lambda points: np.stack(
                [np.add(0 * points[:, 0], speed), 0 * points[:, 0], 0 * points[:, 0]],
                axis=1,
            ),
        ).run()

    # The field stays in geometry axes, whatever the angle of attack of `op_point`
    flight = analyze(asb.VortexLatticeMethod, airplane, atmosphere=fluid, velocity=12)
    expected = get_loads(flight.run())
    assert get_loads(run(12.0, alpha_deg=3)) == pytest.approx(
        expected, rel=1e-12, abs=1e-12 * np.max(np.abs(expected))
    )

    # Flight with a tailwind of the same speed: the field cancels the freestream, and nothing is NaN
    point = asb.OperatingPoint(velocity=20, alpha_deg=7.3, beta_deg=1.7)
    tailwind = -point.compute_freestream_velocity_geometry_axes()
    aero = analyze(
        asb.VortexLatticeMethod,
        airplane,
        velocity=20,
        alpha_deg=7.3,
        beta_deg=1.7,
        added_velocity=uniform(tailwind),
    ).run()
    assert get_loads(aero) == pytest.approx(0, abs=1e-9)

    speed = torch.tensor(0.0, requires_grad=True)
    lift = run(speed)["L"]
    (slope,) = torch.autograd.grad(lift, speed)
    assert float(lift) == 0 and float(slope) == 0


def make_gust(amplitude, y, width):
    """An upwash around y = `y`, whose numbers may be variables or tensors."""

    def gust(points):
        w = np.multiply(
            amplitude, np.exp(-(np.multiply(np.add(points[:, 1], -y), 1 / width) ** 2))
        )
        return np.stack([0 * w, 0 * w, w], axis=1)

    return gust


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_derivatives_by_the_added_velocity_in_an_optimization(AnalysisClass):
    """The derivative of the roll moment by the strength of a gust (a parameter) equals central differences."""
    airplane = make_single_wing()

    def roll(amplitude):
        aero = analyze(
            AnalysisClass,
            airplane,
            alpha_deg=3,
            added_velocity=make_gust(amplitude, 1, 0.8),
        ).run()
        return aero["Cl"]

    opti = asb.Opti()
    amplitude = opti.parameter(1.5)
    # The solver of `NonlinearLiftingLine` finds the problem in the values of the field
    Cl = roll(amplitude)
    opti.minimize(Cl)
    sol = opti.solve(verbose=False)
    step = 1e-5
    assert sol(Cl) == pytest.approx(roll(1.5), rel=1e-9)
    assert sol.sensitivity(amplitude) == pytest.approx(
        (roll(1.5 + step) - roll(1.5 - step)) / (2 * step), rel=1e-6
    )


def test_derivatives_by_the_added_velocity_in_jax():
    """`jax.jit()` of the gradient by a gust's parameters equals central differences, and `jax.vmap()` a loop."""
    jax = pytest.importorskip("jax")
    airplane = make_single_wing()

    def roll(x):
        aero = analyze(
            asb.VortexLatticeMethod, airplane, alpha_deg=3, added_velocity=make_gust(*x)
        ).run()
        return aero["Cl"]

    x = np.array([1.5, 1.0, 0.8])
    xs = np.array([[1.5, 1.0, 0.8], [-0.5, 2.0, 0.5]])
    with jax_in_double_precision():
        gradient = jax.jit(jax.grad(roll))(jax.numpy.array(x))
        batch = jax.vmap(roll)(jax.numpy.array(xs))
    step = 1e-5
    differences = [
        (roll(x + step * e) - roll(x - step * e)) / (2 * step) for e in np.eye(3)
    ]
    assert np.asarray(gradient) == pytest.approx(differences, rel=1e-6)
    assert np.asarray(batch) == pytest.approx([roll(x) for x in xs], rel=1e-10)


def _make_wing_and_tail(span: float, tail_height: float) -> asb.Airplane:
    """A wing and a tail, whose tips are in line along the wake when the span is 3 m and the tail is at its height."""
    airfoil = asb.Airfoil("naca0012")
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[x, y, z], chord=chord, airfoil=airfoil)
                    for y in (0, half_span)
                ],
            )
            for x, z, chord, half_span in ((0, 0, 1, span / 2), (4, tail_height, 0.5, 1.5))
        ]
    )


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_vortex_passing_a_control_point_of_another_wing(AnalysisClass, monkeypatch):
    """
    As the span of the wing grows past that of a tail at the same height, its tip vortex runs across the strips of the
    tail. The slope of the pitching moment must not jump there: with the solid core of a Rankine vortex, it went from
    0.88 to 0.48 (VLM) at a span of 3 m; now it is 0.47 on both sides. Where no vortex passes so close, all is as with
    that core.
    """
    from aerosandbox.aerodynamics.aero_3D import horseshoe_loads
    from aerosandbox.aerodynamics.aero_3D.singularities import (
        uniform_strength_horseshoe_singularities as singularities,
    )

    def get_Cm(span, tail_height=0.0):
        return analyze(
            AnalysisClass, _make_wing_and_tail(span, tail_height), 6, alpha_deg=5
        ).run()["Cm"]

    step = 1e-6
    middle = get_Cm(3)
    left, right = (middle - get_Cm(3 - step)) / step, (get_Cm(3 + step) - middle) / step
    assert left == pytest.approx(right, rel=1e-3)

    smooth = get_Cm(3, tail_height=0.3)

    def get_rankine_factor(distance_squared, radius):
        radii = radius if isinstance(radius, tuple) else (radius,)
        least = radii[0]
        for r in radii[1:]:
            least = np.minimum(least, r)
        return np.minimum(distance_squared / least**2, 1)

    for module in (singularities, horseshoe_loads):
        monkeypatch.setattr(module, "_get_solid_core_factor", get_rankine_factor)
    # To the last bits: at the edges of its own strip, a Rankine core gives 1 - 1e-16 for rounding
    assert get_Cm(3, tail_height=0.3) == pytest.approx(smooth, rel=1e-14)


@pytest.mark.parametrize(
    "Analysis, fourth",
    [
        (asb.AeroBuildup, "model_size"),
        (asb.VortexLatticeMethod, "run_symmetric_if_possible"),
        (asb.LiftingLine, "model_size"),
        (asb.NonlinearLiftingLine, "run_symmetric_if_possible"),
        (asb.AVL, "avl_command"),
    ],
)
def test_options_are_given_by_name(Analysis, fourth):
    """
    The fourth argument was another option in each analysis, so all after `xyz_ref` are given by name only, with an
    error that names them. So are those of `run_with_stability_derivatives()`.
    """
    airplane, op_point = make_airplane(), asb.OperatingPoint(velocity=20)
    with pytest.raises(TypeError, match=f"give `{fourth}`, .* by name"):
        Analysis(airplane, op_point, None, True)
    if hasattr(Analysis, "run_with_stability_derivatives"):
        analysis = Analysis(airplane, op_point, None)
        with pytest.raises(TypeError, match="give `alpha`, `beta`, `p`, `q`, `r`, `u`, `alpha_step_deg`, `beta_step_deg` by name"):
            analysis.run_with_stability_derivatives(True, False)


@pytest.mark.parametrize("Analysis", ANALYSES)
def test_run_symmetric_if_possible_is_deprecated(Analysis):
    """It never did anything: False works until version 6, with a warning, and True raises, as in 4.6, naming the class."""
    airplane, op_point = make_airplane(), asb.OperatingPoint(velocity=20)
    with pytest.warns(DeprecationWarning, match="leave it out"):
        Analysis(airplane, op_point, run_symmetric_if_possible=False)
    with pytest.raises(NotImplementedError, match=f"^{Analysis.__name__}\\(\\): .* Leave it out"):
        Analysis(airplane, op_point, run_symmetric_if_possible=True)


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_queries_after_a_change_of_the_inputs(AnalysisClass):
    """
    What reads the results of the last run, such as `get_spanwise_loads()` and the velocity field, runs again once an
    input changed since, also one inside the operating point, and only then.
    """
    airplane, point = make_airplane(), np.array([[0.5, 0.3, 0.1]])
    fresh = analyze(AnalysisClass, airplane, alpha_deg=8)
    expected = fresh.get_spanwise_loads()["root_bending_moment"], fresh.get_velocity_at_points(point)
    for change in (
        lambda analysis: setattr(analysis, "op_point", asb.OperatingPoint(velocity=20, alpha_deg=8)),
        lambda analysis: setattr(analysis.op_point, "alpha_deg", 8),
    ):
        analysis = analyze(AnalysisClass, airplane, alpha_deg=4)
        analysis.run()
        strengths = analysis.vortex_strengths
        before = analysis.get_spanwise_loads()["root_bending_moment"]
        analysis.get_velocity_at_points(point)
        assert analysis.vortex_strengths is strengths  # The same run
        change(analysis)
        loads = analysis.get_spanwise_loads()
        assert loads["root_bending_moment"] == pytest.approx(expected[0], rel=1e-12)
        assert loads["root_bending_moment"] != pytest.approx(before, rel=0.1)
        analysis.op_point.alpha_deg = 8.0  # Another number
        assert analysis.get_velocity_at_points(point) == pytest.approx(expected[1], rel=1e-12)

    # A copy answers from the results that it holds, whose inputs are its own
    copied = analysis.copy()
    strengths = copied.vortex_strengths
    assert copied.get_spanwise_loads()["root_bending_moment"] == pytest.approx(expected[0], rel=1e-12)
    assert copied.vortex_strengths is strengths

    # A tensor changed in place, as by an optimizer's step
    torch = pytest.importorskip("torch")
    alpha = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    analysis = analyze(AnalysisClass, airplane, alpha_deg=alpha)
    analysis.run()
    with torch.no_grad():
        alpha += 4
    loads = analysis.get_spanwise_loads()
    assert float(loads["root_bending_moment"]) == pytest.approx(expected[0], rel=1e-10)


def test_queries_in_an_optimization():
    """
    In an `Opti`, where a run of `NonlinearLiftingLine` adds its unknowns and equations, a query never runs it again: with
    the inputs of the run, it reads its results; after a change, it raises an error that says to call `run()`; and the
    solution's copy, `sol(analysis)`, gives the loads at the solution, as numbers.
    """
    airplane = make_airplane()
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3.0)
    analysis = analyze(asb.NonlinearLiftingLine, airplane, alpha_deg=alpha)
    aero = analysis.run()
    opti.subject_to(aero["CL"] == 0.5)
    sizes = opti.nx, opti.ng
    analysis.get_spanwise_loads()
    assert (opti.nx, opti.ng) == sizes
    sol = opti.solve(verbose=False)
    loads = sol(analysis).get_spanwise_loads()
    assert (opti.nx, opti.ng) == sizes
    assert np.is_number(loads["root_bending_moment"])
    fresh = analyze(asb.NonlinearLiftingLine, airplane, alpha_deg=sol(alpha)).get_spanwise_loads()
    assert loads["root_bending_moment"] == pytest.approx(fresh["root_bending_moment"], rel=1e-6)
    analysis.op_point.velocity = 25
    with pytest.raises(RuntimeError, match="call `run\\(\\)`"):
        analysis.get_spanwise_loads()
    assert (opti.nx, opti.ng) == sizes


@pytest.mark.parametrize("Analysis", [asb.AeroBuildup, *ANALYSES])
def test_reference_points_of_a_batch(Analysis):
    """
    Reference points broadcast with the operating points, as points of shape (..., 3), as a list [x, y, z] of arrays, and
    as the airplane's, with the rates about each. Version 4 read an array (3, n) components first, so an array of shape
    (3, 3), which both read, and one whose last axis is not 3, raise an error, and so does a list of lists of three.
    """
    x = np.array([[0.0], [0.1]])
    points = np.stack([x, 0 * x, 0 * x + 0.02], axis=-1)  # (2, 1, 3)
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=np.array([1.0, 3.0, 5.0]), p=0.3, q=0.2)
    batches = [
        Analysis(make_airplane(), op_point, xyz_ref=points).run_with_stability_derivatives(beta=False, r=False),
        Analysis(make_airplane(), op_point, xyz_ref=[x, 0, 0.02]).run(),
    ]
    airplane = make_airplane()
    airplane.xyz_ref = points
    batches.append(Analysis(airplane, op_point).run())
    for i, j in [(i, j) for i in range(2) for j in range(3)]:
        point = Analysis(make_airplane(), op_point[j], xyz_ref=points[i, 0])
        expected = point.run_with_stability_derivatives(beta=False, r=False)
        for batch in batches:
            for key in ("Cl", "Cm", "Cn", "M_b") + (("Cma", "Clp", "x_np") if "Cma" in batch else ()):
                assert np.shape(batch[key]) == (2, 3) + np.shape(expected[key])
                assert batch[key][i, j] == pytest.approx(expected[key], rel=1e-9, abs=1e-12), key

    three = np.stack([np.array([0.0, 0.1, 0.1]), np.zeros(3), np.array([0.0, 0.0, 0.02])], axis=-1)
    with pytest.raises(ValueError, match=r"shape \(3, 3\).*list\(points.T\)"):
        Analysis(make_airplane(), op_point, xyz_ref=three).run()
    with pytest.raises(ValueError, match=r"shape \(3, 3\)"):
        asb.Airplane(xyz_ref=three)
    with pytest.raises(ValueError, match=r"shape \(3, 2\).*list\(xyz\)"):
        Analysis(make_airplane(), op_point, xyz_ref=np.zeros((3, 2))).run()
    with pytest.raises(ValueError, match="a list of lists of three"):
        Analysis(make_airplane(), op_point, xyz_ref=three.tolist()).run()
    with pytest.raises(ValueError, match="a list of one item"):
        Analysis(make_airplane(), op_point, xyz_ref=[three[0]]).run()
    # Three points as a list [x, y, z] of arrays
    Cm = Analysis(make_airplane(), op_point, xyz_ref=list(three.T)).run()["Cm"]
    for j in range(3):
        assert Cm[j] == pytest.approx(Analysis(make_airplane(), op_point[j], xyz_ref=three[j]).run()["Cm"])


@pytest.mark.parametrize("Analysis", [asb.AeroBuildup, *ANALYSES])
def test_a_batch_of_one_runs_on_a_copy(Analysis, monkeypatch):
    """
    A batch of one runs at its single point on a copy of the analysis, which stays as given while it runs, as it must
    when it runs in several threads at once. What the run sets is left on the analysis, as by a run at a single point.
    """
    airplane = make_airplane()
    airplane.parts[0].xsecs[0].control_surfaces[0].deflection_deg = np.array([6.0])  # The aileron, as a batch of one
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, p=0.3)
    analysis = Analysis(airplane, op_point, xyz_ref=np.array([[0.1, 0, 0.02]]))
    given = dict(vars(analysis))
    is_as_given = []
    convert_axes = asb.OperatingPoint.convert_axes

    def watched(self, *args, **kwargs):
        is_as_given.append(all(vars(analysis)[k] is given[k] for k in ("op_point", "xyz_ref", "airplane")))
        return convert_axes(self, *args, **kwargs)

    monkeypatch.setattr(asb.OperatingPoint, "convert_axes", watched)
    results = analysis.run()
    single = Analysis(make_airplane(), op_point, xyz_ref=[0.1, 0, 0.02])
    expected = single.run()
    for key in ("CL", "Cl", "Cm"):
        assert np.shape(results[key]) == (1,)
        assert results[key][0] == pytest.approx(expected[key], rel=1e-12)
    for wing in results.get("wing_aero_components", []):  # Their operating points, too, were numbers
        assert np.shape(wing.op_point.alpha_deg) == np.shape(wing.F_g)[:-1] == (1,)
    if hasattr(analysis, "get_spanwise_loads"):
        loads, expected_loads = analysis.get_spanwise_loads(), single.get_spanwise_loads()
        assert loads["CL"][0] == pytest.approx(expected_loads["CL"], rel=1e-12)
    assert is_as_given and all(is_as_given)
    assert set(vars(analysis)) == set(vars(single))  # What the runs set
    assert all(vars(analysis)[k] is given[k] for k in ("op_point", "xyz_ref", "airplane"))


@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_no_vortex_core(AnalysisClass):
    """
    Without a core (`vortex_core_radius=0`), as in 4.6, the results are those of the default core of 1e-8 m, and no
    warning: a control point on the bound vortex of its own strip feels none of it, as with any core. (It gave NaN.)
    """
    airplane = _make_wing_and_tail(4, tail_height=0.3)

    def get_CL(**options):
        return AnalysisClass(airplane, asb.OperatingPoint(velocity=20, alpha_deg=4), spanwise_resolution=4, **options).run()["CL"]

    default = get_CL()
    for radius in (0, 0.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert get_CL(vortex_core_radius=radius) == pytest.approx(default, rel=1e-9)


def _make_two_wings(section_y: float, tail: tuple, spanwise_resolution: int = 2) -> asb.Airplane:
    """A wing with a cross-section at `section_y`, and another wing (x, z, chord, half span) of two strips."""
    airfoil = asb.Airfoil("naca0012")
    x, z, chord, half_span = tail
    return asb.Airplane(
        wings=[
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec([0, y, 0], 1, airfoil=airfoil) for y in (0, section_y, 4)]),
            asb.Wing(symmetric=True, xsecs=[asb.WingXSec([x, y, z], chord, airfoil=airfoil) for y in (0, half_span)]),
        ]
    )


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_control_point_on_a_trailing_vortex_of_another_wing(AnalysisClass):
    """
    A tail at the height of the wing, with a control point exactly on a trailing vortex of the wing, from a cross-section
    there: the same results as with that cross-section 1 mm away, since the vortex's core between wings smooths it out.
    """
    tail = (4, 0, 0.5, 1.5)
    analysis = analyze(AnalysisClass, _make_two_wings(1.0, tail), alpha_deg=5)
    analysis.run()
    points = analysis.collocation_points if AnalysisClass is asb.VortexLatticeMethod else analysis.vortex_centers
    y = float(next(p[1] for p in points if p[0] > 3 and p[1] > 0))  # A control point of the tail

    on, beside = (analyze(AnalysisClass, _make_two_wings(s, tail), alpha_deg=5).run() for s in (y, y + 1e-3))
    for name in ("CL", "CD", "Cm"):
        assert np.isfinite(on[name])
        assert on[name] == pytest.approx(beside[name], rel=1e-3)


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_wing_1_mm_above_another(AnalysisClass):
    """Two wings 1 mm apart, one above the other: finite results, which change smoothly with the gap."""
    airfoil = asb.Airfoil("naca0012")

    def get_CL(gap):
        wings = [asb.Wing(symmetric=True, xsecs=[asb.WingXSec([0, y, z], 1, airfoil=airfoil) for y in (0, 2, 4)]) for z in (0, gap)]
        return analyze(AnalysisClass, asb.Airplane(wings=wings), alpha_deg=5).run()["CL"]

    CLs = [get_CL(gap) for gap in (1e-3, 1.1e-3, 1.2e-3)]
    assert np.all(np.isfinite(CLs))
    assert CLs[1] == pytest.approx((CLs[0] + CLs[2]) / 2, rel=1e-3)
