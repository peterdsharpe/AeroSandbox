import re
import warnings
import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest

from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _get_airfoil_between,
    _stack_control_surfaces,
)

airfoils = [
    asb.Airfoil("naca0012"),
    asb.Airfoil("naca4412").rotate(0.1).scale(1.3, 1.3).translate(0.3, 0.02),
    asb.KulfanAirfoil("sd7037"),
    asb.Airfoil("e216"),
]
control_surfaces = [
    [asb.ControlSurface(deflection_deg=5, hinge_point=0.7)],
    [],
    [
        asb.ControlSurface(deflection_deg=-3),
        asb.ControlSurface(deflection_deg=8, hinge_point=0.9),
    ],
    [],
]
alphas = np.array([3.0, -4.0, 12.0, 25.0])
Res = np.array([1e6, 2e5, 3e5, 5e6])
machs = np.array([0.1, 0.75, 0.3, 0.6])


def test_stack_gives_the_same_results_as_each_airfoil():
    aero = _AirfoilStack(airfoils).get_aero_from_neuralfoil(
        alpha_deg=alphas,
        Re=Res,
        mach=machs,
        control_surfaces=_stack_control_surfaces(control_surfaces),
    )
    for i, airfoil in enumerate(airfoils):
        expected = airfoil.get_aero_from_neuralfoil(
            alpha_deg=alphas[i],
            Re=Res[i],
            mach=machs[i],
            control_surfaces=control_surfaces[i],
        )
        assert {"CL", "CD", "CM", "CD_wave", "analysis_confidence"} == aero.keys()
        for key, value in aero.items():
            assert value[i] == pytest.approx(expected[key], rel=1e-8), key


def test_no_boundary_layer_at_low_mach_numbers():
    """
    Where the Mach number is known to be low, only the forces are evaluated, which is faster. That changes the results
    by next to nothing, and the results do not jump at the limit.
    """
    alpha = np.arange(-20.0, 31.0)
    flap = asb.ControlSurface(hinge_point=0.75, deflection_deg=20)

    for airfoil in (asb.Airfoil("naca4412"), asb.Airfoil("naca0008")):

        def get_aero(mach):
            stack = _AirfoilStack([airfoil] * len(alpha))
            return stack.get_aero_from_neuralfoil(
                alpha_deg=alpha, Re=1e6, mach=mach, control_surfaces=[flap]
            )

        below, above = get_aero(0.2), get_aero(0.2 + 1e-9)
        for key in ("CL", "CD", "CM", "CD_wave"):
            assert below[key] == pytest.approx(above[key], abs=3e-5)
            assert np.any(below[key] != above[key])  # The limit is still at Mach 0.2


def test_stack_with_casadi_inputs():
    alphas_sym = cas.MX.sym("alphas", 4)
    deflection_sym = cas.MX.sym("deflection")
    surfaces = [[asb.ControlSurface(deflection_deg=deflection_sym)], [], [], []]

    def get_CL(alphas, surfaces):
        return _AirfoilStack(airfoils).get_aero_from_neuralfoil(
            alpha_deg=alphas, Re=1e6, control_surfaces=_stack_control_surfaces(surfaces)
        )["CL"]

    CL = get_CL(alphas_sym, surfaces)
    function = cas.Function(
        "f", [alphas_sym, deflection_sym], [CL, cas.jacobian(CL, deflection_sym)]
    )
    CL_value, gradient = [x.full().reshape(-1) for x in function(alphas, 5)]

    CL_low, CL_mid, CL_high = [
        get_CL(alphas, [[asb.ControlSurface(deflection_deg=d)], [], [], []])
        for d in (4.99, 5.0, 5.01)
    ]
    assert CL_value == pytest.approx(CL_mid)
    assert gradient == pytest.approx((CL_high - CL_low) / 0.02, abs=1e-6)


@pytest.mark.parametrize("n_lower, n_upper", [(6, 6), (8, 6), (6, 8)])
def test_unsupported_airfoil(n_lower, n_upper):
    airfoil = asb.KulfanAirfoil(
        lower_weights=-0.1 * np.ones(n_lower), upper_weights=0.1 * np.ones(n_upper)
    )
    with pytest.raises(NotImplementedError, match="8 weights per side"):
        _AirfoilStack([airfoil])


def test_leading_edge_control_surfaces():
    """These used to act as trailing-edge ones in the lifting-line methods."""
    airfoil = asb.Airfoil("naca2412")
    surfaces = [
        [asb.ControlSurface(deflection_deg=-10, hinge_point=0.15, trailing_edge=False)],
        [asb.ControlSurface(deflection_deg=5)],
        [],
    ]
    together = _AirfoilStack([airfoil] * 3).get_aero_from_neuralfoil(
        alpha_deg=np.full(3, 4.0),
        Re=1e6,
        control_surfaces=_stack_control_surfaces(surfaces),
    )
    for i, surfs in enumerate(surfaces):
        alone = airfoil.get_aero_from_neuralfoil(
            alpha_deg=4.0, Re=1e6, control_surfaces=surfs
        )
        for key in ("CL", "CD", "CM"):
            assert together[key][i] == pytest.approx(alone[key], rel=1e-6, abs=1e-9)


class TrippedAirfoil(asb.Airfoil):
    def get_aero_from_neuralfoil(self, *args, **kwargs):
        kwargs.update(xtr_upper=0.05, xtr_lower=0.05)
        return super().get_aero_from_neuralfoil(*args, **kwargs)


def trip(airfoil):
    """Replace a method of this one airfoil, which is another way to do the same."""
    original = airfoil.get_aero_from_neuralfoil
    airfoil.get_aero_from_neuralfoil = lambda **kwargs: original(
        **{**kwargs, "xtr_upper": 0.05, "xtr_lower": 0.05}
    )
    return airfoil


class AirfoilWithTable(asb.Airfoil):
    """NeuralFoil can't handle it, since it has no coordinates. Its method takes only scalars."""

    def __init__(self, name="From a table", **more_results):
        with pytest.warns(UserWarning, match="no coordinates"):
            super().__init__(name)
        self.more_results = more_results

    def get_aero_from_neuralfoil(self, *, alpha_deg, Re, mach=0.0, **kwargs):
        if alpha_deg > 20:
            raise ValueError("Too high.")
        return {"CL": 0.1 * alpha_deg, "CD": 0.01, "CM": -0.05, **self.more_results}


@pytest.mark.parametrize("n", [2, 4])  # One or three with their own method
def test_airfoils_with_their_own_method(n):
    stack = [
        asb.Airfoil("naca4412"),
        TrippedAirfoil("naca2412"),
        AirfoilWithTable(),
        trip(asb.KulfanAirfoil("e216")),
    ][:n]
    aero = _AirfoilStack(stack).get_aero_from_neuralfoil(
        alpha_deg=alphas[:n] - 5,
        Re=Res[:n],
        mach=machs[:n],
        control_surfaces=_stack_control_surfaces(control_surfaces[:n]),
    )
    for i, airfoil in enumerate(stack):
        expected = {
            "CD_wave": 0,
            "analysis_confidence": 1,
            **airfoil.get_aero_from_neuralfoil(
                alpha_deg=alphas[i] - 5,
                Re=Res[i],
                mach=machs[i],
                control_surfaces=control_surfaces[i],
            ),
        }
        assert aero.keys() == {"CL", "CD", "CM", "CD_wave", "analysis_confidence"}
        for key in aero:
            assert aero[key][i] == pytest.approx(expected[key], rel=1e-8), key


def test_wrong_results_of_an_airfoils_own_method():
    def analyze(airfoil):
        return _AirfoilStack([airfoil] * 3).get_aero_from_neuralfoil(
            alpha_deg=np.array([1.0, 2.0, 3.0]), Re=1e6
        )

    with pytest.raises(ValueError, match="returned 4 values of 'CL' for 1 operating"):
        analyze(AirfoilWithTable(CL=np.array([1.0, 2.0, 3.0, 4.0])))

    airfoil = asb.Airfoil("naca2412")
    airfoil.get_aero_from_neuralfoil = lambda **kwargs: {"CL": 1.0, "CD": 0.01}
    with pytest.raises(ValueError, match="'naca2412' must return 'CM'"):
        analyze(airfoil)


def test_sections_of_an_airfoil_with_its_own_method_together():
    """
    An airfoil object with its own method gets all its sections in one call, with arrays. If it can't take them, as with
    `if alpha_deg > 20`, it gets one call for each section.
    """
    calls = []

    class Recording(asb.Airfoil):
        def get_aero_from_neuralfoil(self, **kwargs):
            calls.append(kwargs)
            return super().get_aero_from_neuralfoil(**kwargs)

    recording = Recording("naca2412")
    alphas = np.array([1.0, 2.0, 3.0, 4.0])
    aero = _AirfoilStack([recording, asb.Airfoil("naca0012"), recording, recording]).get_aero_from_neuralfoil(
        alpha_deg=alphas, Re=1e6
    )
    (call,) = calls
    assert call["alpha_deg"].tolist() == [1, 3, 4]
    expected = asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha_deg=alphas, Re=1e6)
    assert aero["CL"][[0, 2, 3]] == pytest.approx(expected["CL"][[0, 2, 3]], rel=1e-12)

    table = AirfoilWithTable()
    aero = _AirfoilStack([table, table]).get_aero_from_neuralfoil(alpha_deg=np.array([1.0, 2.0]), Re=1e6)
    assert aero["CL"] == pytest.approx([0.1, 0.2])


def test_what_the_method_of_an_airfoil_gets():
    """As before AeroSandbox 4.3: one call for each airfoil (here each with one section), and only its own control surfaces,
    as numbers."""
    calls = []

    class Recording(asb.Airfoil):
        def get_aero_from_neuralfoil(self, **kwargs):
            calls.append(kwargs)
            return super().get_aero_from_neuralfoil(**kwargs)

    indices = np.array([0, 1, 1, 1, 0, 2])
    surfaces = _stack_control_surfaces([control_surfaces[i] for i in (2, 0, 1)])
    for surf in surfaces:
        surf.deflection_deg = surf.deflection_deg[indices]
        surf.hinge_point = surf.hinge_point[indices]
    _AirfoilStack(
        [asb.Airfoil("naca0012"), Recording("naca2412"), Recording("naca4412")]
    ).take(indices).get_aero_from_neuralfoil(
        alpha_deg=np.arange(6.0), Re=1e6, control_surfaces=surfaces, model_size="small"
    )
    first, second = calls
    assert first["alpha_deg"].tolist() == [1, 2, 3]
    assert first["Re"] == 1e6
    assert first["model_size"] == "small"
    (surf,) = first["control_surfaces"]
    assert (surf.deflection_deg, surf.hinge_point) == (5, 0.7)
    assert type(surf.deflection_deg) is float
    assert np.ndim(second["alpha_deg"]) == 0 and second["alpha_deg"] == 5
    assert second["control_surfaces"] == []


@pytest.mark.parametrize(
    "analysis", [asb.LiftingLine, asb.NonlinearLiftingLine, asb.VortexLatticeMethod]
)
def test_own_method_in_analyses_that_blend_airfoils(analysis):
    """If both ends of a section have the same airfoil, there is no blend, so its own method counts."""

    def get_CD(root, tip):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil)
                for y, airfoil in [(0, root), (4, tip)]
            ],
        )
        kwargs = {}
        if analysis is asb.VortexLatticeMethod:
            kwargs = {"include_profile_drag": True}
        return analysis(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=20, alpha_deg=2),
            spanwise_resolution=1,
            **kwargs,
        ).run()["CD"]

    clean, tripped = asb.Airfoil("naca2412"), TrippedAirfoil("naca2412")
    airfoil_CDs = [
        af.get_aero_from_neuralfoil(alpha_deg=1, Re=1.36e6)["CD"]
        for af in (clean, tripped)
    ]
    extra_drag = airfoil_CDs[1] - airfoil_CDs[0]
    assert extra_drag > 0.003
    CD = get_CD(clean, clean)
    assert get_CD(tripped, tripped) - CD == pytest.approx(extra_drag, rel=0.1)
    with pytest.warns(UserWarning, match="ignored between two cross-sections"):
        assert get_CD(clean, tripped) == pytest.approx(CD, rel=1e-2)


@pytest.mark.parametrize(
    "analysis",
    [
        asb.AeroBuildup,
        asb.LiftingLine,
        asb.NonlinearLiftingLine,
        asb.VortexLatticeMethod,
        asb.BladeElementMomentum,
    ],
)
def test_transition_in_analyses(analysis):
    """
    `n_crit`, `xtr_upper` and `xtr_lower` reach NeuralFoil: their defaults change nothing, and an earlier transition
    adds drag, as in NeuralFoil itself. With a variable `n_crit`, the derivative is exact.
    """
    airfoil = asb.Airfoil("naca2412")

    def get_drag(**transition):
        """The drag of a wing at a Reynolds number of about 3e6 [N], or the mean drag coefficient of a propeller's sections."""
        if analysis is asb.BladeElementMomentum:
            xsecs = [
                asb.PropellerXSec(radius=r, chord=c, twist_deg=t, airfoil=airfoil)
                for r, c, t in [(0.1, 0.12, 40), (0.5, 0.1, 22), (1, 0.06, 12)]
            ]
            propeller = asb.Propeller(n_blades=2, xsecs=xsecs)
            aero = analysis(
                propeller, asb.OperatingPoint(velocity=30), rpm=2000, **transition
            ).run()
            return np.mean(aero["CD"])
        xsecs = [
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.1, 4, 0.1], chord=0.6, airfoil=airfoil),
        ]
        options = {
            asb.AeroBuildup: {},
            asb.VortexLatticeMethod: {
                "spanwise_resolution": 2,
                "chordwise_resolution": 3,
                "include_profile_drag": True,
            },
        }.get(analysis, {"spanwise_resolution": 2})
        return analysis(
            asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)]),
            asb.OperatingPoint(velocity=50, alpha_deg=3),
            **options,
            **transition,
        ).run()["D"]

    drag = get_drag()
    assert get_drag(n_crit=9.0, xtr_upper=1.0, xtr_lower=1.0) == drag
    airfoil_CDs = [
        aero["CD"]
        for aero in (
            airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=3e6),
            airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=3e6, n_crit=4),
            airfoil.get_aero_from_neuralfoil(
                alpha_deg=3, Re=3e6, xtr_upper=0.05, xtr_lower=0.05
            ),
        )
    ]
    assert airfoil_CDs[1] > 1.2 * airfoil_CDs[0]
    assert airfoil_CDs[2] > 1.2 * airfoil_CDs[1]
    assert get_drag(n_crit=4) > drag
    assert get_drag(xtr_upper=0.05, xtr_lower=0.05) > get_drag(n_crit=4)

    opti = asb.Opti()
    n_crit = opti.variable(init_guess=6.0, freeze=True)
    drag = get_drag(n_crit=n_crit)
    # Implicit analyses have unknowns of their own, which their equations fix
    opti.minimize(drag)
    sol = opti.solve(verbose=False)
    assert sol(drag) == pytest.approx(get_drag(n_crit=6.0), rel=1e-8)
    slope = (get_drag(n_crit=6.001) - get_drag(n_crit=5.999)) / 0.002
    assert sol.sensitivity(n_crit) == pytest.approx(slope, rel=1e-5)


SECTION_MODEL_ANALYSES = [asb.AeroBuildup, asb.LiftingLine, asb.NonlinearLiftingLine]


def make_wing_and_tail(wing_name="Wing", tail_name="Tail", wing_airfoil=None, tail_airfoil=None, elevator=None):
    """An airplane with a wing and a tail, of these names; the tail trips itself, with its own method, by default."""
    wing_airfoil = wing_airfoil or asb.Airfoil("naca2412")
    tail_airfoil = tail_airfoil or TrippedAirfoil("naca0010")
    return asb.Airplane(
        wings=[
            asb.Wing(
                name=wing_name,
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=wing_airfoil),
                    asb.WingXSec(xyz_le=[0.1, 4, 0.1], chord=0.6, airfoil=wing_airfoil),
                ],
            ),
            asb.Wing(
                name=tail_name,
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[4, y, 0], chord=0.5, airfoil=tail_airfoil, control_surfaces=[] if elevator is None else [elevator]
                    )
                    for y in (0, 1)
                ],
            ),
        ],
        xyz_ref=[0.3, 0, 0],
    )


def run_with(analysis, airplane, op_point=None, method="run", **kwargs):
    options = {} if analysis is asb.AeroBuildup else {"spanwise_resolution": 2}
    op_point = op_point or asb.OperatingPoint(velocity=50, alpha_deg=3)
    return getattr(analysis(airplane, op_point, **options, **kwargs), method)()


def more_drag(airfoil, **inputs):
    aero = airfoil.get_aero_from_neuralfoil(**inputs)
    return aero | {"CD": 1.1 * aero["CD"]}


def tripped_wing(spar):
    """The model of the guide: the lower side of the sections of "Wing" turbulent from `spar` on."""

    def model(airfoil, *, wing_name, xtr_lower, **inputs):
        return airfoil.get_aero_from_neuralfoil(
            xtr_lower=np.where(wing_name == "Wing", spar, xtr_lower), **inputs
        )

    return model


class TrippedLowerSide(asb.Airfoil):
    """What `tripped_wing(0.3)` does, by an airfoil's own method."""

    def get_aero_from_neuralfoil(self, **kwargs):
        kwargs.update(xtr_lower=0.3)
        return super().get_aero_from_neuralfoil(**kwargs)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_in_analyses(analysis):
    """
    A `section_model` gets all sections at once, with the analysis's inputs, and its results replace NeuralFoil's. One that
    calls NeuralFoil gives the results without it, also with an airfoil's own method, and one that trips it those of
    `xtr_upper` and `xtr_lower`.
    """
    airplane = make_wing_and_tail()

    def run(plane=airplane, **kwargs):
        return run_with(analysis, plane, **kwargs)

    inputs_given = []

    def neuralfoil(airfoil, **inputs):
        inputs_given.append(inputs)
        return airfoil.get_aero_from_neuralfoil(**inputs)

    def tripped(airfoil, **inputs):
        inputs.update(xtr_upper=0.05, xtr_lower=0.05)
        return airfoil.get_aero_from_neuralfoil(**inputs)

    default, same = run(), run(section_model=neuralfoil)
    inputs = inputs_given[0]
    assert {"alpha_deg", "Re", "mach", "control_surfaces", "n_crit", "wing_name", "chord"} <= inputs.keys()
    assert np.length(inputs["alpha_deg"]) > 1  # All sections at once
    assert np.shape(inputs["wing_name"]) == np.shape(inputs["chord"]) == np.shape(inputs["alpha_deg"])
    assert set(inputs["wing_name"]) == {"Wing", "Tail"}
    is_tail = inputs["wing_name"] == "Tail"
    assert inputs["chord"][is_tail] == pytest.approx(0.5)  # The wing's chords go from 1 to 0.6
    assert np.all((inputs["chord"][~is_tail] > 0.6) & (inputs["chord"][~is_tail] < 1))
    with_trip = run(xtr_upper=0.05, xtr_lower=0.05)
    for key in ("CL", "CD", "Cm"):
        assert same[key] == pytest.approx(default[key], rel=1e-12)
        assert run(section_model=tripped)[key] == pytest.approx(with_trip[key], rel=1e-12)
    assert with_trip["CD"] > 1.2 * default["CD"]
    assert run(section_model=more_drag)["CD"] > default["CD"]

    ### Numbers are taken for all sections, and "CD_wave" and "analysis_confidence" may be left out
    flat = run(section_model=lambda airfoil, *, alpha_deg, Re, mach, **inputs: {"CL": 0.0, "CD": 0.01, "CM": 0.0})
    assert flat["CL"] == pytest.approx(0, abs=1e-6)
    assert flat["CD"] > 0

    with pytest.raises(TypeError, match="that takes `\\*\\*inputs`"):
        run(section_model=lambda airfoil, alpha_deg, Re, mach: {})
    with pytest.raises(ValueError, match="must return 'CM'"):
        run(section_model=lambda airfoil, **inputs: {"CL": 0.0, "CD": 0.01})

    def column(airfoil, **inputs):  # As the output layer of a small network gives
        aero = airfoil.get_aero_from_neuralfoil(**inputs)
        return aero | {"CD": np.reshape(aero["CD"], (-1, 1))}

    with pytest.raises(ValueError, match=r"'CD' of shape \(\d+, 1\) for \d+ sections"):
        run(section_model=column)

    ### A trip of one wing only, in the same call, gives what an airfoil's own method there gives
    tripping_wing = run(section_model=tripped_wing(0.3))
    assert default["CD"] < tripping_wing["CD"] < with_trip["CD"]
    own_method = make_wing_and_tail(wing_airfoil=TrippedLowerSide("naca2412"))
    assert tripping_wing["CD"] == pytest.approx(run(own_method)["CD"], rel=1e-9)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_of_wings_with_one_name_or_none(analysis):
    """Wings of the same name are all chosen by it, and wings without a name are "Untitled", as `Wing` names them."""
    plain = asb.Airfoil("naca0010")
    both = make_wing_and_tail(tail_name="Wing", tail_airfoil=plain)
    assert run_with(analysis, both, section_model=tripped_wing(0.3))["CD"] == pytest.approx(
        run_with(analysis, both, xtr_lower=0.3)["CD"], rel=1e-12
    )
    names = []

    def recording(airfoil, *, wing_name, **inputs):
        names.extend(wing_name)
        return airfoil.get_aero_from_neuralfoil(**inputs)

    unnamed = make_wing_and_tail(wing_name=None, tail_name=None, tail_airfoil=plain)
    tripped = run_with(analysis, unnamed, section_model=tripped_wing(0.3))
    assert tripped["CD"] == pytest.approx(run_with(analysis, unnamed)["CD"], rel=1e-12)
    run_with(analysis, unnamed, section_model=recording)
    assert set(names) == {"Untitled"}


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_gets_the_real_sections(analysis):
    """
    Each call gets the analysis's own sections and inputs, also the one by which the lifting lines find what the model
    holds: the elevator, and the Reynolds numbers of a small airplane.
    """
    airplane = make_wing_and_tail(elevator=asb.ControlSurface(deflection_deg=10, hinge_point=0.7))
    calls = []

    def model(airfoil, *, Re, control_surfaces, **inputs):
        calls.append((Re, control_surfaces, inputs))
        return airfoil.get_aero_from_neuralfoil(Re=Re, control_surfaces=control_surfaces, **inputs)

    op_point = asb.OperatingPoint(velocity=10, alpha_deg=3)  # Re below 7e5
    aero = run_with(analysis, airplane, op_point, section_model=model)
    assert aero["Cm"] == pytest.approx(run_with(analysis, airplane, op_point)["Cm"], rel=1e-9)
    assert all(np.max(Re) < 7e5 for Re, _, _ in calls if np.is_number(Re))  # NonlinearLiftingLine's are unknowns, too
    has_elevator = [len(s) == 1 and np.max(s[0].deflection_deg) > 0 for _, s, _ in calls]
    assert all(has_elevator) if analysis is not asb.AeroBuildup else any(has_elevator)
    assert all("model_size" in inputs for _, _, inputs in calls)


def test_section_model_in_nonlinear_lifting_line_at_a_low_reynolds_number():
    """
    NonlinearLiftingLine starts from LiftingLine, whose steps take the model's exact lift slopes, so it finds the solution
    of NeuralFoil's steep lift curves at a Reynolds number of 5e4 with 8 strips. With slopes of zero there, the start was
    so poor that it found no solution. Its `model_size` is NeuralFoil's, "medium" by default.
    """
    airfoil = asb.Airfoil("s1223")
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[asb.WingXSec(xyz_le=[0.025 * y, y, 0.025 * y], chord=1 - 0.1 * y, airfoil=airfoil) for y in (0, 4)],
    )

    def run(**kwargs):
        op_point = asb.OperatingPoint(velocity=0.75, alpha_deg=4)
        return asb.NonlinearLiftingLine(asb.Airplane(wings=[wing]), op_point, spanwise_resolution=8, **kwargs).run()

    default = run()
    same = run(section_model=lambda airfoil, **inputs: airfoil.get_aero_from_neuralfoil(**inputs))
    for key in ("CL", "CD", "Cm"):
        assert same[key] == pytest.approx(default[key], rel=1e-9), key
    assert run(model_size="medium")["CL"] == default["CL"]
    assert run(model_size="xsmall")["CL"] != pytest.approx(default["CL"], rel=1e-3)


def test_section_model_trips_a_small_airplane():
    """
    From a survey of small airplanes, at a Reynolds number of 5e4 with 8 strips: over the angles of attack, the trip of
    the wing by `tripped_wing()` gives what an airfoil's own method gives, where NonlinearLiftingLine found no solution.
    """
    dihedral = np.tand(3)
    tail = asb.Airfoil("naca0008")

    def airplane(wing_airfoil):
        wing = asb.Wing(
            name="Wing",
            symmetric=True,
            xsecs=[asb.WingXSec(xyz_le=[0, y, y * dihedral], chord=0.2, airfoil=wing_airfoil) for y in (0, 0.3, 0.6)],
        )
        tail_xsecs = [([0.69, 0, 0.01], 0.098), ([0.70, 0.22, 0.01], 0.069)]
        return asb.Airplane(
            wings=[
                wing,
                asb.Wing(
                    name="Tail",
                    symmetric=True,
                    xsecs=[asb.WingXSec(xyz_le=xyz, chord=c, twist_deg=-2, airfoil=tail) for xyz, c in tail_xsecs],
                ),
            ],
            xyz_ref=[0.06, 0, 0],
        )

    for alpha in (-2, 2, 6, 10):
        aero = [
            asb.NonlinearLiftingLine(
                plane, asb.OperatingPoint(velocity=3.5, alpha_deg=alpha), spanwise_resolution=8, **kwargs
            ).run()
            for plane, kwargs in [
                (airplane(asb.Airfoil("s1223")), {"section_model": tripped_wing(0.3)}),
                (airplane(TrippedLowerSide("s1223")), {}),
            ]
        ]
        for key in ("CL", "CD", "Cm"):
            assert aero[0][key] == pytest.approx(aero[1][key], rel=1e-7, abs=1e-9), (alpha, key)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_analysis_saved_before_section_model(analysis):
    """An analysis saved before `section_model` came runs as before."""
    options = {} if analysis is asb.AeroBuildup else {"spanwise_resolution": 2}
    new = analysis(make_wing_and_tail(), asb.OperatingPoint(velocity=50, alpha_deg=3), **options)
    old = object.__new__(analysis)
    old.__setstate__({k: v for k, v in vars(new).items() if k != "section_model"})
    assert old.run()["CL"] == pytest.approx(new.run()["CL"], rel=1e-12)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_in_a_batch(analysis):
    """A batch of operating points of any shape gives what each point gives alone."""
    airplane = make_wing_and_tail()
    alphas = np.array([[0.0, 3.0, 6.0], [1.0, 4.0, 8.0]])
    velocities = np.array([[40.0], [60.0]])
    batch = run_with(
        analysis,
        airplane,
        asb.OperatingPoint(velocity=velocities, alpha_deg=alphas),
        section_model=more_drag,
    )
    assert np.shape(batch["CL"]) == alphas.shape
    for i, j in np.ndindex(*alphas.shape):
        alone = run_with(
            analysis,
            airplane,
            asb.OperatingPoint(velocity=velocities[i, 0], alpha_deg=alphas[i, j]),
            section_model=more_drag,
        )
        for key in ("CL", "CD", "Cm"):
            assert batch[key][i, j] == pytest.approx(alone[key], rel=1e-6, abs=1e-9), key


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_in_stability_derivatives(analysis):
    airplane = make_wing_and_tail()
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=3, beta_deg=2)
    keys = ["CLa", "Cma", "CYb", "Cnb", "Clp", "Cmq"]

    def derivatives(plane=airplane, **kwargs):
        return run_with(analysis, plane, op_point, method="run_with_stability_derivatives", **kwargs)

    default = derivatives()
    same = derivatives(section_model=lambda airfoil, **inputs: airfoil.get_aero_from_neuralfoil(**inputs))
    tripped = derivatives(section_model=tripped_wing(0.3))
    own_method = derivatives(make_wing_and_tail(wing_airfoil=TrippedLowerSide("naca2412")))
    for key in keys:
        assert same[key] == pytest.approx(default[key], rel=1e-9), key
        assert tripped[key] == pytest.approx(own_method[key], rel=1e-7, abs=1e-10), key


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_in_each_library(analysis, in_library):
    """
    With a `section_model`, the same drag and the derivative of central differences, with the angle of attack a number, a
    variable of an `Opti`, or a tensor of PyTorch or JAX.
    """
    airplane = make_wing_and_tail()

    def get_CD(alpha):
        op_point = asb.OperatingPoint(velocity=50, alpha_deg=alpha)
        return run_with(analysis, airplane, op_point, section_model=tripped_wing(0.3))["CD"]

    x0, step = 3.0, 1e-3
    slope = (get_CD(x0 + step) - get_CD(x0 - step)) / (2 * step)
    assert in_library(get_CD, x0) == pytest.approx(get_CD(x0), rel=1e-8)

    def get_CD_of_transition(n_crit):  # An input of the analysis that the model passes on
        return run_with(analysis, airplane, n_crit=n_crit, section_model=more_drag)["CD"]

    assert in_library(get_CD_of_transition, 7.0) == pytest.approx(get_CD_of_transition(7.0), rel=1e-8)
    assert in_library(lambda x: np.gradient_of(get_CD, x), x0) == pytest.approx(slope, rel=1e-4)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_that_holds_arrays(analysis):
    """
    A `section_model` can hold the variables of an `Opti`, such as the spar of `tripped_wing()`, and in `AeroBuildup` also
    tensors. The solvers of the lifting lines work with numbers, so these say so for tensors.
    """
    torch = pytest.importorskip("torch")
    airplane = make_wing_and_tail()

    def get_CD(spar):
        return run_with(analysis, airplane, section_model=tripped_wing(spar))["CD"]

    x0, step = 0.3, 1e-4
    slope = (get_CD(x0 + step) - get_CD(x0 - step)) / (2 * step)
    if analysis is not asb.NonlinearLiftingLine:  # Its derivatives: `test_section_model_in_an_optimization()`
        assert np.gradient_of(get_CD, x0) == pytest.approx(slope, rel=1e-4)
    opti = asb.Opti()
    spar = opti.parameter(x0)
    CD = get_CD(spar)
    value = opti.solve(verbose=False)(CD) if opti.nx > 0 else opti.value(CD)  # The lifting lines add unknowns
    assert value == pytest.approx(get_CD(x0), rel=1e-8)

    spar = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    if analysis is not asb.AeroBuildup:
        with pytest.raises(TypeError, match="holds tensors of torch"):
            get_CD(spar)
        return
    (derivative,) = torch.autograd.grad(get_CD(spar), spar)
    assert float(derivative) == pytest.approx(slope, rel=1e-4)


@pytest.mark.parametrize("exact_hessian", [True, False])
@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_in_an_optimization(analysis, exact_hessian):
    """The optimum and the sensitivity of the drag to the spar of `tripped_wing()`, with both Hessians of IPOPT."""
    airplane = make_wing_and_tail()

    def get_drag(spar, alpha):
        return run_with(
            analysis, airplane, asb.OperatingPoint(velocity=50, alpha_deg=alpha), section_model=tripped_wing(spar)
        )

    opti = asb.Opti()
    spar = opti.variable(init_guess=0.3, freeze=True)
    alpha = opti.variable(init_guess=3.0)
    aero = get_drag(spar, alpha)
    opti.subject_to(aero["CL"] == 0.5)
    opti.minimize(aero["CD"])
    sol = opti.solve(verbose=False, exact_hessian=exact_hessian)
    check = get_drag(0.3, sol(alpha))
    assert check["CL"] == pytest.approx(0.5, rel=1e-6)
    assert sol(aero["CD"]) == pytest.approx(check["CD"], rel=1e-6)

    def get_CD_at_CL(x, step=0.01):  # The drag at CL = 0.5, by the secant of CL between two angles
        low, high = get_drag(x, sol(alpha) - step), get_drag(x, sol(alpha) + step)
        weight = (0.5 - low["CL"]) / (high["CL"] - low["CL"])
        return low["CD"] + weight * (high["CD"] - low["CD"])

    slope = (get_CD_at_CL(0.3 + 1e-4) - get_CD_at_CL(0.3 - 1e-4)) / 2e-4
    assert sol.sensitivity(spar) == pytest.approx(slope, rel=1e-3)


@pytest.mark.parametrize("analysis", SECTION_MODEL_ANALYSES)
def test_section_model_of_each_strip(analysis):
    """The results of each strip follow the model: those of `AeroBuildup`, and the spanwise loads of the others."""
    airplane = make_wing_and_tail()

    def unsure_tail(airfoil, *, wing_name, **inputs):
        aero = airfoil.get_aero_from_neuralfoil(**inputs)
        return aero | {"analysis_confidence": np.where(wing_name == "Tail", 0.25, aero["analysis_confidence"])}

    def tail_without_lift(airfoil, *, wing_name, **inputs):
        aero = airfoil.get_aero_from_neuralfoil(**inputs)
        return aero | {"CL": np.where(wing_name == "Tail", 0.0, aero["CL"])}

    if analysis is asb.AeroBuildup:
        default, aero = (
            run_with(analysis, airplane, section_model=model)["wing_aero_components"]
            for model in (None, unsure_tail)
        )
        assert aero[1].strip_analysis_confidences == pytest.approx(0.25)
        assert aero[0].strip_analysis_confidences == pytest.approx(default[0].strip_analysis_confidences, rel=1e-12)
        return
    op_point = asb.OperatingPoint(velocity=50, alpha_deg=3)
    options = {"spanwise_resolution": 2}
    model = analysis(airplane, op_point, **options, section_model=tail_without_lift)
    assert model.get_spanwise_loads(wing=1)["CL"] == pytest.approx(0, abs=1e-3)  # The drag tilts with the downwash
    assert np.all(model.get_spanwise_loads(wing=0)["CL"] > 0.1)
    # The stall margin looks up the sections, too: with more drag, the maximum lift stays the same
    loads, default = (
        analysis(airplane, op_point, **options, section_model=m).get_spanwise_loads(include_stall_margin=True)
        for m in (more_drag, None)
    )
    assert loads["CL_max"] == pytest.approx(default["CL_max"], rel=1e-9)


@pytest.mark.parametrize("transition", ["n_crit", "xtr_upper"])
@pytest.mark.parametrize(
    "analysis", [asb.AeroBuildup, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_transition_in_stability_derivatives(analysis, transition):
    """
    The stability derivatives take the transition arguments, and their derivatives by a variable one are exact: through
    NeuralFoil's block, and for `NonlinearLiftingLine` with `opti=`, through its equations. With a tensor, too.
    """
    torch = pytest.importorskip("torch")
    airfoil = asb.Airfoil("naca2412")
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[0.05, 1, 0.1], chord=0.2, airfoil=airfoil),
                ],
            ),
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[1, 0, 0], chord=0.15, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[1, 0.3, 0], chord=0.1, airfoil=airfoil),
                ],
            ),
        ],
        xyz_ref=[0.08, 0, 0],
    )
    options = {} if analysis is asb.AeroBuildup else {"spanwise_resolution": 2}
    x0, step = {"n_crit": (7.0, 1e-3), "xtr_upper": (0.5, 1e-4)}[transition]

    def get_derivatives(x, **kwargs):
        return analysis(
            airplane,
            asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=3),
            **options,
            **kwargs,
            **{transition: x},
        ).run_with_stability_derivatives()

    keys = ["CLa", "Cma", "Cnb"]
    derivatives = get_derivatives(x0)
    assert get_derivatives(9.0 if transition == "n_crit" else 1.0)[
        "Cma"
    ] != pytest.approx(derivatives["Cma"], rel=1e-3)
    slopes = {
        k: (get_derivatives(x0 + step)[k] - get_derivatives(x0 - step)[k]) / 2 / step
        for k in keys
    }

    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    by_tensor = get_derivatives(x)
    for k in keys:
        assert float(by_tensor[k]) == pytest.approx(derivatives[k], rel=1e-10)
        (slope,) = torch.autograd.grad(by_tensor[k], x, retain_graph=True)
        assert float(slope) == pytest.approx(slopes[k], rel=1e-5, abs=1e-8)

    opti = asb.Opti()
    x = opti.variable(init_guess=x0 + 0.1)
    opti.subject_to(x == x0)
    if analysis is asb.NonlinearLiftingLine:  # Its equations go into the problem
        by_variable = get_derivatives(x, opti=opti)
        sol = opti.solve(verbose=False)
        for k in keys:  # To IPOPT's tolerance (1e-8): the vortex strengths are variables there
            assert sol(by_variable[k]) == pytest.approx(derivatives[k], rel=1e-8)
        return
    by_variable = {k: np.gradient_of(lambda x: get_derivatives(x)[k], x) for k in keys}
    sol = opti.solve(verbose=False)
    for k in keys:
        assert sol(by_variable[k]) == pytest.approx(slopes[k], rel=1e-5, abs=1e-8)


def test_airfoil_between_two_cross_sections():
    """
    Halfway between them, each counts in proportion to its chord. An airfoil that both share stays what it is, also
    with its own method.
    """
    airfoil = _get_airfoil_between(
        asb.WingXSec(chord=3, airfoil=asb.Airfoil("naca0006")),
        asb.WingXSec(chord=1, airfoil=asb.Airfoil("naca0018")),
    )
    assert airfoil.max_thickness() == pytest.approx(0.09, abs=1e-3)
    tripped = TrippedAirfoil("naca2412")
    xsecs = [asb.WingXSec(chord=chord, airfoil=tripped) for chord in (1, 2)]
    assert _get_airfoil_between(*xsecs) is tripped


def test_each_airfoil_of_tensors_is_fitted_once_per_run(monkeypatch):
    """As numbers are by a cache: a tensor's fit can't be kept for later runs, which may need derivatives anew."""
    torch = pytest.importorskip("torch")
    from aerosandbox.geometry.airfoil import airfoil as airfoil_module

    calls = []
    fit = airfoil_module._normalize_and_fit
    monkeypatch.setattr(
        airfoil_module, "_normalize_and_fit", lambda x: calls.append(x) or fit(x)
    )

    def make_analysis(convert) -> asb.LiftingLine:
        xsecs = [
            asb.WingXSec(
                xyz_le=[0, y, 0],
                chord=1,
                airfoil=asb.Airfoil(coordinates=convert(asb.Airfoil(name).coordinates)),
            )
            for y, name in ((0, "naca0012"), (2, "naca4412"))
        ]
        return asb.LiftingLine(
            asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)]),
            asb.OperatingPoint(velocity=20, alpha_deg=3),
            spanwise_resolution=2,
        )

    expected = make_analysis(lambda x: x).run()["CL"]
    analysis = make_analysis(torch.tensor)
    for run in (1, 2):
        calls.clear()
        assert float(analysis.run()["CL"]) == pytest.approx(expected, rel=1e-12)
        assert len(calls) == 2


def _wing(chords, ys, zs=None, symmetric=True, airfoil=asb.Airfoil("naca0010"), name="w") -> asb.Wing:
    return asb.Wing(name=name, symmetric=symmetric, xsecs=[
        asb.WingXSec(xyz_le=[0.25 * (chords[0] - c), y, z], chord=c, airfoil=airfoil)
        for c, y, z in zip(chords, ys, zs or [0] * len(ys))
    ])


@pytest.mark.parametrize("wing", [
    _wing([0.3, 0.0], [0, 1]),  # A pointed tip
    _wing([0.0, 0.3], [1, 0]),  # The same, drawn from its tip
    _wing([0.0, 0.2, 0.1], [0, 0, 0], zs=[0, 0.1, 0.3], symmetric=False),  # A fin that starts at a point
    _wing([0.2, 0.16, 0.06, 0.14], [0, 0.25, 0.5, 0.75]),  # Narrow inside, but wider than thick
    _wing([0.2, 0.2, 0.01, 0.01], [0, 1, 1, 1.2]),  # A step down to a narrow outboard part
    _wing([0.2, 0.0], [0, 1], airfoil=asb.KulfanAirfoil(upper_weights=np.zeros(8), lower_weights=np.zeros(8))),
    _wing([0.0, 0.2, 0.1], [0.1, 0.4, 1]),  # The halves apart, a point at each root
])
def test_no_warning_of_the_sections_of_ordinary_wings(wing):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"The sides of|The wing .* narrows")
        asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()


@pytest.mark.parametrize("analysis", [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine])
def test_analyses_warn_of_a_wing_that_narrows_to_nothing(analysis):
    """As the V-tail of Feather's glider (2026), whose root of 0.6 mm joined sections 295 mm long, in one warning."""
    tail = _wing([0.0006, 0.295, 0.2], [0, 0.2, 0.4], zs=[0, 0.17, 0.34], name="vtail")
    with pytest.warns(UserWarning) as caught:
        analysis(asb.Airplane(wings=[tail]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()
    [message] = [str(w.message) for w in caught if "neck" in str(w.message)]
    assert message == (
        "The wing 'vtail' narrows to a chord of 0.6 mm at xsecs[0], where it meets its mirror image, beside parts 30 mm "
        "thick: a neck that can't carry the loads of the parts beside it. Make that chord well over 30 mm."
    )
    pinched = _wing([0.2, 0.001, 0.2, 0.2, 0.0, 0.2], [0, 0.5, 1, 1.5, 1.5, 2])  # Also at a step
    with pytest.warns(UserWarning, match=r"a chord of 1 mm at xsecs\[1\], between parts 2[01] mm thick: .* well over 2[01] mm\. The "
                      r"wing 'w' narrows to a chord of 0 mm at xsecs\[3\] and xsecs\[4\], between parts 2[01] mm thick"):
        analysis(asb.Airplane(wings=[pinched]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()


@pytest.mark.parametrize("analysis", [asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine])
def test_analyses_warn_of_an_airfoil_whose_coordinates_are_not_x_over_c(analysis):
    """
    Of chord 2: the wing reads them as x/c, and NeuralFoil's Reynolds number by them, so the numbers are wrong (in
    AeroBuildup, Cm -0.353 against -0.263; in the lattice, CL 0.229 against 0.667). The database's airfoils are within
    1.0% of x/c (vr8b, the farthest), and silent, as is a flap deflected 45 degrees from 60% (a chord of 0.94 by
    `normalize()`, which would turn its chord line); a shorter chord names `ControlSurface` too.
    """
    def run(airfoil: asb.Airfoil) -> None:
        wing = _wing([0.2, 0.2], [0, 1], airfoil=airfoil)
        analysis(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()

    with pytest.warns(UserWarning, match=r"The airfoil 'naca4412' of the wing 'w' has a chord of 2 and its leading edge at "
                      r"x = \S+ in its coordinates, which a wing reads as x/c, .* give the wing `airfoil.normalize\(\)`"):
        run(asb.Airfoil("naca4412").scale(2, 2))
    with pytest.warns(UserWarning, match=r"a chord of 0.7 .* `airfoil.normalize\(\)` instead, or, if a flap of it is "
                      r"deflected, .* as a `ControlSurface`"):
        run(asb.Airfoil("naca4412").scale(0.7, 0.7))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The airfoil .* reads as x/c")
        run(asb.Airfoil("vr8b"))
        run(asb.Airfoil("naca4412").add_control_surface(deflection_deg=45, hinge_point_x=0.6))


def test_the_cure_of_a_neck_cures_it():
    """
    As the chord of a variable, with a lower bound at the number that the warning gives, and also at the thickness that
    it gives, the bound active at the solution: no warning there. (A bound at the thickness rounded to nearest warned.)
    """
    def solve(lower: float) -> list[str]:
        opti = asb.Opti()
        root = opti.variable(init_guess=0.1, lower=lower)
        tail = _wing([root, 0.303, 0.2], [0, 0.2, 0.4], zs=[0, 0.17, 0.34], name="vtail")
        aero = asb.AeroBuildup(asb.Airplane(wings=[tail]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()
        opti.minimize(aero["D"] + 0.1 * root)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sol = opti.solve(verbose=False)
        assert sol(root) == pytest.approx(lower, abs=1e-6)  # On its bound
        return [str(w.message) for w in caught if "neck" in str(w.message)]

    [message] = solve(0.0)
    assert message.startswith("At the solution: The wing 'vtail' narrows to a chord of ")
    assert message.endswith("beside parts 31 mm thick: a neck that can't carry the loads of the parts beside it. Give that "
                            "chord a lower bound well over 31 mm, such as 61 mm.")
    assert solve(0.061) == solve(0.031) == []


def test_analyses_say_where_the_sides_of_the_airfoils_of_a_wing_cross():
    """
    In one warning for an airfoil, with its cross-sections as a range, and the depth in a length where it is deepest; an
    unnamed airfoil by its place, an unnamed wing by its index. With a wing of numbers, in an `Opti` too, where
    `validity_report()` lists it.
    """
    good = asb.KulfanAirfoil("ag24")
    crossed = asb.KulfanAirfoil(
        "", upper_weights=good.upper_weights, lower_weights=good.lower_weights + np.array([0, 0, 0, 0.05, 0.3, 0.35, 0.3, 0.1]),
        leading_edge_weight=good.leading_edge_weight,
    )
    wing = asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=crossed) for c, y in zip([0.2, 0.19, 0.16, 0.11], [0, 0.3, 0.6, 0.9])
    ])
    text = (
        "The airfoil of the wing 'wings[0]' (xsecs[0] to xsecs[3]) has its lower side above its upper side from x/c = 0.53 to "
        "1.00, by up to 2.6% of the chord (5.2 mm at xsecs[0]), deepest at x/c = 0.71. The analyses' numbers for such a "
        "shape mean nothing. Check its weights."
    )
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3)
    with pytest.warns(UserWarning, match=re.escape(text)):
        aero = asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=10, alpha_deg=alpha)).run()
    opti.subject_to(aero["CL"] == 0.3)
    opti.minimize(aero["CD"])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="At the solution")
        sol = opti.solve(verbose=False)
    assert text in sol.validity_report()["wrong"]


def test_a_sweep_says_each_fault_of_a_wing_with_its_runs():
    """
    A sweep of [sound, crossing, neck, sound] over one wing said only the neck, for both runs. Each finding of the check
    of a wing is said apart, with its own runs, and the `validity_report()` of each run lists its own.
    """
    good = asb.KulfanAirfoil("ag24")
    delta = np.array([0, 0, 0, 0.05, 0.3, 0.35, 0.3, 0.1])
    opti = asb.Opti()
    p = opti.parameter(0.0)
    lower = opti.variable(init_guess=good.lower_weights)
    root = opti.variable(init_guess=0.2)
    airfoil = asb.KulfanAirfoil(
        "opt", upper_weights=good.upper_weights, lower_weights=lower, leading_edge_weight=good.leading_edge_weight
    )
    opti.subject_to([lower == good.lower_weights + delta * p * (2 - p), root == 0.2 - 0.1995 * p * (p - 1) / 2])
    wing = asb.Wing(name="wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=airfoil) for c, y in ((root, 0), (0.2, 0.5), (0.15, 1))
    ])
    opti.minimize(asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=10, alpha_deg=3)).run()["D"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sweep = opti.solve_sweep({p: np.array([0.0, 1.0, 2.0, 0.0])}, verbose=False)
    messages = [str(w.message) for w in caught if "wing 'wing'" in str(w.message)]
    assert len(messages) == 2
    assert messages[0].startswith("At the solution of run 2 of 4: The airfoil 'opt' of the wing 'wing' (xsecs[0] to")
    assert messages[1].startswith("At the solution of run 3 of 4: The wing 'wing' narrows to a chord of 0.5 mm at xsecs[0]")
    assert [len(sweep[i].validity_report()["wrong"]) for i in range(4)] == [0, 1, 1, 0]


def test_analyses_warn_where_coordinates_cross_that_their_fit_smooths_away():
    """The lattices and AeroBuildup read the camber from the coordinates: a crossing of 0.3% of the chord there warns."""
    spiked = asb.Airfoil("naca2412").coordinates.copy()
    upper = asb.Airfoil("naca2412").upper_coordinates()[::-1]
    near = (np.arange(len(spiked)) > len(spiked) // 2) & (spiked[:, 0] > 0.88) & (spiked[:, 0] < 0.92)
    spiked[near, 1] = np.interp(spiked[near, 0], upper[:, 0], upper[:, 1]) + 0.003
    airfoil = asb.Airfoil("spiked", coordinates=spiked)
    text = r"The airfoil 'spiked' .*has its lower side above its upper side .*x/c = 0\.9\d, by (up to )?0\.3% of the chord.* Check its coordinates\."
    with pytest.warns(UserWarning, match=text):
        asb.AeroBuildup(asb.Airplane(wings=[_wing([0.3, 0.2], [0, 1], airfoil=airfoil)]), asb.OperatingPoint(velocity=10)).run()
    with pytest.warns(UserWarning, match=text):
        airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)
