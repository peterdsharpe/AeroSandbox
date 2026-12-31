"""Tests what `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` have in common."""

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

ANALYSES = [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]


def analyze(AnalysisClass, airplane, spanwise_resolution=2, **kwargs):
    """Set up an analysis with a coarse mesh. The remaining arguments are those of the operating point."""
    options = {}
    for name in ("xyz_ref", "align_trailing_vortices_with_wind"):
        if name in kwargs:
            options[name] = kwargs.pop(name)
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3
    if AnalysisClass is asb.LiftingLine:
        options["model_size"] = "medium"  # As in `NonlinearLiftingLine`
    return AnalysisClass(
        airplane=airplane,
        op_point=asb.OperatingPoint(**{"velocity": 20, **kwargs}),
        spanwise_resolution=spanwise_resolution,
        **options,
    )


def make_airplane(side=1) -> asb.Airplane:
    """
    Make an airplane whose two sides differ: one aileron is down and the other one up, and the only fin, with a rudder,
    is to the right of the centerline. With `side=-1`, this is its mirror image.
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
def test_stability_derivatives_against_differences_of_run(
    AnalysisClass, options, monkeypatch
):
    """
    All derivatives are exact, per radian, where those by the rates are per radian of p b / (2 V), q c / (2 V) and
    r b / (2 V). About the neutral points, there is (almost) no moment due to angle of attack or sideslip.
    """
    if (
        AnalysisClass is asb.NonlinearLiftingLine
    ):  # For differences, solve to the last digits
        solve = asb.Opti.solve
        options_of_ipopt = {"ipopt.tol": 1e-14, "ipopt.constr_viol_tol": 1e-14}
        monkeypatch.setattr(
            asb.Opti,
            "solve",
            lambda self, *args, options=None, **kwargs: solve(
                self, *args, options={**(options or {}), **options_of_ipopt}, **kwargs
            ),
        )
    airplane, state = make_airplane(), {"alpha_deg": 3, "beta_deg": 2}
    aero = analyze(
        AnalysisClass, airplane, **state, **options
    ).run_with_stability_derivatives()

    radians = {"alpha_deg": 180 / np.pi, "beta_deg": 180 / np.pi}
    radians |= {"p": 2 * 20 / 8, "q": 2 * 20 / 0.8, "r": 2 * 20 / 8}
    step = 1e-6
    for name, radian in radians.items():
        ahead, behind = [
            analyze(
                AnalysisClass,
                airplane,
                **{**state, name: state.get(name, 0) + sign * step * radian},
                **options,
            ).run()
            for sign in (1, -1)
        ]
        for coefficient in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            difference = (ahead[coefficient] - behind[coefficient]) / (2 * step)
            assert aero[coefficient + name[0]] == pytest.approx(
                difference, rel=1e-6, abs=1e-9
            ), (coefficient + name[0])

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


@pytest.mark.parametrize("AnalysisClass", [asb.AeroBuildup, *ANALYSES])
def test_derivatives_of_numbers_with_derivatives_and_of_casadi_agree(AnalysisClass):
    """
    The stability derivatives come from numbers that carry their derivatives (`aerosandbox.numpy._dual`), and CasADi's
    derivatives are those of the same function: on each test airplane, with and without flaps, at one operating point
    and at several (only `AeroBuildup` and `VortexLatticeMethod` take several).
    """
    import copy

    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries import (
        conventional,
        vanilla,
    )

    options = {"spanwise_resolution": 2} if AnalysisClass is not asb.AeroBuildup else {}
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3
    states = [{}, {"alpha_deg": 5, "beta_deg": -3, "p": 0.3, "q": -0.2, "r": 0.1}]
    if AnalysisClass in (asb.AeroBuildup, asb.VortexLatticeMethod):
        states.append(
            {"alpha_deg": np.array([0, 4, 8]), "beta_deg": np.array([0, 2, -2])}
        )
    radians = {"alpha_deg": 1.0, "beta_deg": 2.0, "p": 3.0, "q": 4.0, "r": 5.0}
    coefficients = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]

    for airplane in (conventional.airplane, vanilla.airplane):
        with_flaps = copy.deepcopy(airplane)
        with_flaps.wings[0].xsecs[0].control_surfaces = [
            asb.ControlSurface(deflection_deg=10, hinge_point=0.7)
        ]
        for plane, state in [(a, s) for a in (airplane, with_flaps) for s in states]:
            analysis = AnalysisClass(
                plane, asb.OperatingPoint(velocity=20, **state), **options
            )._sharing_geometry()
            analysis.run()
            dual = analysis._get_dual_derivatives(coefficients, radians)
            exact, _ = analysis._get_derivatives(coefficients, radians)
            for name in radians:
                for key in coefficients:
                    assert np.ravel(dual[name][key]) == pytest.approx(
                        np.ravel(exact[name][key]), rel=1e-10, abs=1e-12
                    ), (plane.name, state, key + name[0])


@pytest.mark.parametrize("AnalysisClass", [asb.AeroBuildup, asb.LiftingLine])
def test_stability_derivatives_with_a_transition(AnalysisClass):
    """
    `n_crit` and the forced transitions reach every run of the stability derivatives: that on numbers with derivatives,
    CasADi's, and those at changed operating points.
    """
    options = {"model_size": "medium"} if AnalysisClass is asb.LiftingLine else {}
    state = {"velocity": 10, "alpha_deg": 3, "beta_deg": 2}
    radians = {"alpha_deg": 1.0, "beta_deg": 1.0, "q": 1.0}
    coefficients = ["CL", "CD", "Cm"]

    def analyze(alpha_deg=3, **transition):
        return AnalysisClass(
            make_single_wing(),
            asb.OperatingPoint(**{**state, "alpha_deg": alpha_deg}),
            **options,
            **transition,
        )

    transition = {"n_crit": 5.0, "xtr_upper": 0.5}
    aero = analyze(**transition).run_with_stability_derivatives(beta=False, p=False)
    default = analyze().run_with_stability_derivatives(beta=False, p=False)
    assert aero["CDa"] != pytest.approx(default["CDa"], rel=1e-3)

    step = 1e-6
    ahead, behind = [
        analyze(3 + sign * step * 180 / np.pi, **transition).run() for sign in (1, -1)
    ]
    for coefficient in coefficients:
        difference = (ahead[coefficient] - behind[coefficient]) / (2 * step)
        assert aero[coefficient + "a"] == pytest.approx(
            difference, rel=1e-6, abs=1e-9
        ), coefficient

    analysis = analyze(**transition)._sharing_geometry()
    analysis.run()
    dual = analysis._get_dual_derivatives(coefficients, radians)
    exact, _ = analysis._get_derivatives(coefficients, radians)
    for name in radians:
        for key in coefficients:
            assert dual[name][key] == pytest.approx(
                exact[name][key], rel=1e-10, abs=1e-12
            ), (key + name[0])


def test_stability_derivatives_by_a_variable_n_crit():
    """With `n_crit` a variable of an `Opti`, a stability derivative has exact derivatives by it."""
    import casadi as cas

    opti = asb.Opti()
    n_crit = opti.variable(init_guess=6)

    def get_CDa(n_crit):
        return asb.AeroBuildup(
            make_single_wing(),
            asb.OperatingPoint(velocity=10, alpha_deg=3),
            n_crit=n_crit,
        ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)["CDa"]

    CDa = get_CDa(n_crit)
    [symbol] = cas.symvar(n_crit)  # The variable may be scaled
    f = cas.Function(
        "f",
        [symbol],
        [n_crit, cas.jacobian(CDa, symbol) / cas.jacobian(n_crit, symbol)],
    )
    value = float(f(0.0)[0])
    symbol_at_6 = (6.0 - value) / (float(f(1.0)[0]) - value)
    n_crit_value, slope = f(symbol_at_6)
    assert float(n_crit_value) == pytest.approx(6.0)
    step = 1e-5
    difference = (get_CDa(6 + step) - get_CDa(6 - step)) / (2 * step)
    assert abs(difference) > 1e-4
    assert float(slope) == pytest.approx(difference, rel=1e-5)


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
    streamlines = analysis.calculate_streamlines(n_steps=8)
    n = len(streamlines)
    assert n >= 100 and streamlines.shape == (n, 3, 8)
    assert analysis.streamlines is streamlines

    x, y, z = streamlines[
        :, :, 0
    ].T  # The trailing edge runs from x = 1 to 1.4 m, 3 m from the root.
    assert x == pytest.approx(1 + 0.4 / 3 * np.abs(y), abs=0.002)
    assert z == pytest.approx(0, abs=0.01)
    assert np.min(y) == pytest.approx(-np.max(y)) and np.max(y) > 2.9

    steps = np.diff(streamlines, axis=2)
    lengths = np.linalg.norm(steps, axis=1)
    assert lengths == pytest.approx(5 * 0.8 / 8)
    velocities = analysis.get_velocity_at_points(streamlines[:, :, 3])
    speeds = np.linalg.norm(velocities, axis=1)
    assert steps[:, :, 3] == pytest.approx(velocities / speeds[:, None] * 0.5)

    seed = np.array([[-2, 1, 0.5]])
    [streamline] = analysis.calculate_streamlines(seed, n_steps=5, length=10)
    assert streamline[:, 0] == pytest.approx(seed[0])
    assert np.linalg.norm(np.diff(streamline, axis=1), axis=0) == pytest.approx(2)


@pytest.mark.parametrize("backend", ["pyvista", "plotly"])
@pytest.mark.parametrize("AnalysisClass", ANALYSES)
def test_draw(AnalysisClass, backend):
    """The panels have the color of their vortex strength, and the streamlines are those that were calculated last."""
    package = pytest.importorskip(backend)
    if backend == "pyvista" and package.vtk_version_info < (9, 4):
        pytest.skip("Without a display, VTK before 9.4 aborts the process")
    analysis = analyze(AnalysisClass, make_single_wing(), alpha_deg=8)
    analysis.run()
    seeds = np.array([[1.5, 1, 0], [1.5, 2, 0]])
    analysis.calculate_streamlines(seeds, n_steps=4)
    figure = analysis.draw(backend=backend, show=False)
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
        ).calculate_fuselage_influences(points)

    flux = 20 * np.pi * 0.5**2
    assert get_velocities([0, 0.4, 0.5, 0.5]) == pytest.approx(
        flux / (4 * np.pi) * np.array([[-1 / 80**2, 0, 0], [0, 0.6 / 100**2, 0.8 / 100**2]]),
        rel=0.05, abs=0.02 * flux / (4 * np.pi) / 80**2,
    )  # fmt: skip
    assert get_velocities([0, 0.5, 0.5, 0]) == pytest.approx(0, abs=1e-5)


def test_flow_around_two_fuselages():
    """The velocities that they induce add up."""
    fuselages = [make_fuselage([0, 1, 4], y, [0, 0.5, 0.4]) for y in (-1, 1)]
    points = np.array([[-1, 0.5, 0], [2, 0, 1]])
    alone, other, both = [
        analyze(
            asb.LiftingLine,
            asb.Airplane(wings=make_single_wing().wings, fuselages=group),
        ).calculate_fuselage_influences(points)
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


@pytest.mark.parametrize("solve", [True, False])
def test_nonlinear_lifting_line_model_size_reaches_neuralfoil(solve):
    """`model_size` picks the NeuralFoil model of the section aerodynamics, in `run()` and `run(solve=False)`."""
    from unittest.mock import patch

    from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack

    airfoil = asb.Airfoil("naca2412")
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[0, 4, 0], chord=0.6, airfoil=airfoil),
                ],
            )
        ]
    )
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=3)

    sizes = []
    original = _AirfoilStack.get_aero_from_neuralfoil

    def record(self, **kwargs):
        sizes.append(kwargs.get("model_size"))
        return original(self, **kwargs)

    with patch.object(_AirfoilStack, "get_aero_from_neuralfoil", record):
        for requested, expected in ((None, "medium"), ("large", "large")):
            sizes.clear()
            analysis = asb.NonlinearLiftingLine(
                airplane=airplane,
                op_point=op_point,
                spanwise_resolution=2,
                opti=None if solve else asb.Opti(),
                **({} if requested is None else {"model_size": requested}),
            )
            analysis.run(solve=solve)
            assert sizes and set(sizes) == {expected}
