import warnings

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox._version5 import AeroSandboxFutureWarning

with warnings.catch_warnings():  # That this module is gone in AeroSandbox 5.0
    warnings.simplefilter("ignore", AeroSandboxFutureWarning)
    from aerosandbox.aerodynamics.aero_3D.linear_potential_flow import (
        LinearPotentialFlow,
    )

pytestmark = pytest.mark.filterwarnings("ignore:LinearPotentialFlow is under active")

op_point = asb.OperatingPoint(velocity=10, alpha_deg=4, beta_deg=5)


@pytest.fixture
def airplane() -> asb.Airplane:
    """A swept wing and a tail, both flat, and a fuselage."""

    def make_wing(root, tip):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil("naca0012"))
                for xyz_le, chord in (root, tip)
            ],
        )  # fmt: skip

    return asb.Airplane(
        wings=[
            make_wing(([0, 0, 0], 1), ([1, 4, 0], 0.6)),
            make_wing(([5, 0, 0.5], 0.6), ([5.2, 1.2, 0.5], 0.4)),
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.1 * x * (4 - x))
                    for x in [0, 1, 2, 3, 4]
                ]
            )
        ],
    )


def test_warns_that_it_is_unfinished(airplane):
    with pytest.warns(UserWarning, match="not yet ready"):
        LinearPotentialFlow(airplane=airplane, op_point=op_point)


def test_options_and_their_defaults(airplane):
    """
    Options apply to all wings. (Regression test: the constructor used to raise `TypeError: unhashable type: 'Wing'`,
    since it built dicts keyed by Wing/Fuselage objects, which are unhashable.)
    """
    lpf = LinearPotentialFlow(
        airplane, op_point, wing_options={"chordwise_resolution": 5}
    )
    for wing in airplane.wings:
        assert lpf.wing_model[wing] == "vortex_lattice_all_horseshoe"
        assert lpf.wing_options[wing]["chordwise_resolution"] == 5
        assert lpf.wing_options[wing]["spanwise_resolution"] == 10  # The default
    assert lpf.fuselage_model[airplane.fuselages[0]] == "none"
    assert lpf.fuselage_options[airplane.fuselages[0]] == {}

    # Without a model, a component has no elements
    lpf = LinearPotentialFlow(airplane, op_point, wing_model="none")
    assert lpf.discretization == [] and lpf.N_elements == 0


@pytest.mark.parametrize(
    "options, message",
    [
        ({"wing_model": "not_a_real_model"}, "Invalid wing model"),
        ({"fuselage_model": "not_a_real_model"}, "Invalid fuselage model"),
        # Used to raise `TypeError: issubclass() arg 1 must be a class`
        ({"wing_options": {123: {}}}, "`wing_options` must be"),
        ({"fuselage_options": {123: {}}}, "`fuselage_options` must be"),
    ],
)
def test_invalid_options_raise(airplane, options, message):
    with pytest.raises(ValueError, match=message):
        LinearPotentialFlow(airplane, op_point, **options)


def test_vortex_lattice_agrees_with_vortex_lattice_method(airplane):
    """
    The discretization has all that a vortex lattice needs: with no flow through the panels, its vortices make about the
    lift that `VortexLatticeMethod` finds. (There, the control points are not in the middle of a strip, but where the lift
    converges faster. So the wing here has 3% more lift with eight strips, and 4% with three.)
    """
    resolution = {"spanwise_resolution": 8, "chordwise_resolution": 2}
    lpf = LinearPotentialFlow(airplane, op_point, wing_options=resolution)
    vlm = asb.VortexLatticeMethod(airplane, op_point, **resolution)
    vlm.run()

    wing, tail = lpf.discretization
    assert wing.parent_component is airplane.wings[0]
    n = 8 * 2 * 2  # Panels along the span and the chord, on two sides
    assert (wing.start_index, wing.end_index, len(wing)) == (0, n, n)
    assert (tail.start_index, tail.end_index, lpf.N_elements) == (n, 2 * n, 2 * n)
    for elements in (wing, tail):
        assert np.sum(elements.areas) == pytest.approx(elements.parent_component.area())

    points, normals = [
        np.concatenate([getattr(elements, name) for elements in (wing, tail)])
        for name in ("collocation_points", "normal_directions")
    ]
    influences = np.concatenate(
        [
            sum(
                velocity * normals[:, [i]]
                for i, velocity in enumerate(
                    elements.get_induced_velocity_at_points(
                        points, np.ones(n), sum_across_elements=False
                    )
                )
            )
            for elements in (wing, tail)
        ],
        axis=1,
    )
    wind = op_point.compute_freestream_velocity_geometry_axes()
    strengths = np.linalg.solve(influences, -normals @ wind)

    def get_circulations(strengths):
        """Integrate the strengths along the span, on each side of the wing and the tail."""
        legs = np.concatenate([wing.vortex_bound_legs, tail.vortex_bound_legs])
        return np.sum(np.reshape(strengths * legs[:, 1], (4, -1)), axis=1)

    assert get_circulations(strengths) == pytest.approx(
        get_circulations(vlm.vortex_strengths), rel=0.05
    )

    # And no air flows through the panels
    velocities = wind + sum(
        np.stack(elements.get_induced_velocity_at_points(points, x), axis=1)
        for elements, x in ((wing, strengths[:n]), (tail, strengths[n:]))
    )
    assert np.sum(velocities * normals, axis=1) == pytest.approx(0, abs=1e-9)
