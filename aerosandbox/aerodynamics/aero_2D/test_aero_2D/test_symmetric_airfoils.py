"""
A symmetric airfoil gives no lift and no moment at zero angle of attack, in every library. At opposite angles and flap
deflections, lift and moment are opposite, drag the same, and the upper and lower sides swap.

The tolerance is rounding: n eps times the largest lift, where n is the length of the longest sum that the evaluation
makes (Higham's bound for sums, as in `test_aero_3D/test_symmetric_airplanes.py`). NeuralFoil evaluates the airfoil and
its mirror image, and averages the outputs of the first with the flipped ones of the second: two runs of the same
network, whose results differ in the order of their rounding. Its longest sums are the products of a layer with the
outputs of the one before, so n is the number of inputs of its widest layer (92 for "medium"). The post-stall model's
longest sum has three terms. The Kulfan weights of the NACA 0012 are symmetric to rounding, too.
"""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
    airfoil_coefficients_post_stall,
)

EPS = onp.finfo(float).eps
# Angle of attack [deg] and flap deflection [deg]: zero, then pairs of opposite ones
STATES = onp.array([[0, 0], [4, 0], [-4, 0], [2, 6], [-2, -6], [100, 0], [-100, 0]])


def get_widest_layer(model_size: str = "medium") -> int:
    """The number of inputs of NeuralFoil's widest layer: the most terms that one of its sums adds."""
    from neuralfoil.main import (
        _load_model,
    )  # As `_neuralfoil_block` uses NeuralFoil's own parts

    return max(np.shape(weights)[1] for weights, _ in _load_model(model_size).layers)


def neuralfoil(airfoil):
    def f(states):
        rows = []
        for i in range(len(STATES)):
            aero = airfoil.get_aero_from_neuralfoil(
                alpha_deg=states[i, 0],
                Re=3e5,
                mach=0.6,  # With the transonic part
                control_surfaces=[asb.ControlSurface(deflection_deg=states[i, 1])],
            )
            rows.append(
                np.stack(
                    [
                        np.reshape(aero[k], ())
                        for k in ("CL", "CM", "CD", "Cpmin", "Top_Xtr", "Bot_Xtr")
                    ]
                )
            )
        return np.stack(rows, axis=1)

    return f


def post_stall(states):
    """The model has no flaps: these rows are the same as plain ones."""
    CL, CD, CM = airfoil_coefficients_post_stall(
        asb.Airfoil("naca0012"), alpha_deg=states[:, 0]
    )
    return np.stack([CL, CM, CD])


@pytest.mark.parametrize(
    "f, get_n",
    [
        (neuralfoil(asb.KulfanAirfoil("naca0012")), get_widest_layer),
        (neuralfoil(asb.Airfoil("naca0012")), get_widest_layer),
        (post_stall, lambda: 3),
    ],
    ids=["KulfanAirfoil", "Airfoil", "airfoil_coefficients_post_stall"],
)
def test_symmetric_airfoil(f, get_n, in_library):
    rounding = get_n() * EPS
    results = in_library(f, STATES)
    (CL, CM), even = results[:2], results[2:4]
    scale = onp.max(onp.abs(CL))
    assert [CL[0], CM[0]] == pytest.approx([0, 0], abs=rounding * scale)
    for plus, minus in [(1, 2), (3, 4), (5, 6)]:
        assert abs(CL[plus]) > 1e6 * rounding * scale  # Far from rounding
        assert results[:2, minus] == pytest.approx(
            -results[:2, plus], rel=0, abs=rounding * scale
        )
        assert even[:, minus] == pytest.approx(
            even[:, plus], rel=rounding, abs=rounding * scale
        )
        if len(results) > 4:  # The transition points of the upper and lower sides swap
            assert results[4:, minus] == pytest.approx(
                results[5:3:-1, plus], rel=rounding
            )
