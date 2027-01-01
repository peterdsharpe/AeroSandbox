"""
Datcom's charts in `high_lift.py` continue beyond their edges with their value and slope there (Peter Sharpe's rule: C1
where an optimizer differentiates), and inside them give the spline's values to the last bit.
"""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.library.aerodynamics.high_lift as hl
import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import jacobian_of

AIRFOIL = asb.Airfoil("naca23012").to_kulfan_airfoil()

NACA2412 = {  # As `_nose_and_tail()` gives them
    "max_thickness": 0.12,
    "x_thickness": 0.298,
    "max_camber": 0.019,
    "x_camber": 0.428,
    "dy": 3.18,
}


def one_sided_slopes(f, edge: float, h: float) -> tuple[onp.ndarray, onp.ndarray]:
    """The slopes of f just below and just above the edge, by central differences."""
    step = 1e-6 * h
    return tuple((f(x + step / 2) - f(x - step / 2)) / step for x in (edge - step, edge + step))


def Cl_max_of_shape(monkeypatch, Re: float, **shape):
    """`_Cl_max_from_charts()` for an airfoil with this shape, as a function of one of its numbers."""
    (name, _), = [(k, v) for k, v in shape.items() if v is None]

    def f(x):
        monkeypatch.setattr(hl, "_nose_and_tail", lambda airfoil: {**NACA2412, **shape, name: x})
        return hl._Cl_max_from_charts(AIRFOIL, Re)  # Its shape is the one given

    return f


@pytest.mark.parametrize(
    "Re, shape, edge, h",
    [
        (4.5e6, dict(dy=None), 4, 0.5),  # About 15% thick: the edge of the Reynolds chart
        (5e7, dict(dy=None), 4, 0.5),
        (9e6, dict(dy=None, x_thickness=0.35), 5, 0.5),
        (9e6, dict(x_thickness=None, dy=3.5), 0.30, 0.05),  # Where NACA 4- and 5-digit airfoils are
        (9e6, dict(x_thickness=None, dy=2.0), 0.30, 0.05),
        (9e6, dict(max_camber=None, x_thickness=0.4), 0, 0.01),  # The camber factor
        (9e6, dict(max_camber=None, x_thickness=0.4), 0.01, 0.01),
        (9e6, dict(x_camber=None), 0.15, 0.1),
    ],
)
def test_Cl_max_from_charts_is_C1_at_their_edges(monkeypatch, Re, shape, edge, h):
    below, above = one_sided_slopes(Cl_max_of_shape(monkeypatch, Re, **shape), edge, h)
    assert below == pytest.approx(above, rel=1e-3, abs=1e-3)


def test_camber_factor():
    """3 t^2 - 2 t^3 of t = camber / 1%, 0 below 0 and 1 above 1%."""
    t = onp.array([-1, 0, 0.25, 0.5, 1, 2])
    assert hl._smooth_step(t) == pytest.approx([0, 0, 0.15625, 0.5, 1, 1], abs=1e-15)


def increments(device: hl._HighLiftDevice, deflection_deg, chord_fraction, Re=6e6):
    """The increments of `high_lift_airfoil()` stacked: maximum lift, lift, drag (NaN for slats: 0), moment."""
    result = hl.high_lift_airfoil(
        AIRFOIL, device, deflection_deg=deflection_deg, chord_fraction=chord_fraction, Re=Re
    )
    return np.stack([result["delta_Cl_max"], result["delta_Cl_0"], np.nan_to_num(result["delta_Cd"]), result["delta_Cm"]])


EDGES = [  # Device, the coordinate that crosses the edge, the edge, its scale, the other two inputs
    ("split", "deflection_deg", 5, 5, dict(chord_fraction=0.25)),
    ("split", "chord_fraction", 0.1, 0.1, dict(deflection_deg=40)),
    ("split", "chord_fraction", 0.4, 0.1, dict(deflection_deg=40)),
    ("slotted", "chord_fraction", 0.1, 0.1, dict(deflection_deg=30)),
    ("slotted", "chord_fraction", 0.3, 0.1, dict(deflection_deg=30)),  # The curve of the flap chord
    ("slotted", "chord_fraction", 0.4, 0.1, dict(deflection_deg=30)),  # Drag
    ("plain", "chord_fraction", 0.1, 0.1, dict(deflection_deg=30)),
    ("plain", "Re", 1e6, 1e6, dict(deflection_deg=20, chord_fraction=0.25)),
    ("plain", "Re", 1e8, 1e8, dict(deflection_deg=20, chord_fraction=0.25)),
]


@pytest.mark.parametrize("device, name, edge, h, others", EDGES)
def test_flaps_are_C1_at_the_edges_of_the_charts(device, name, edge, h, others):
    below, above = one_sided_slopes(lambda x: increments(device, **others, **{name: x}), edge, h)
    assert below == pytest.approx(above, rel=1e-3, abs=1e-3 / h)


def test_slotted_flap_is_C1_at_15_degrees():
    """The slotted flap's chart begins at 15 degrees of deflection plus the slope of the flap's upper side."""
    edge = 15 - float(hl._nose_and_tail(AIRFOIL)["TE_angle_upper"])
    below, above = one_sided_slopes(lambda x: increments("slotted", x, 0.25), edge, 5)
    assert below == pytest.approx(above, rel=1e-3, abs=1e-4)


def test_reynolds_correction_takes_a_tensor_of_pytorch():
    """A scalar tensor with derivatives (before, NumPy's ones asked it for its values)."""
    torch = pytest.importorskip("torch")
    for dy in (2.7, 4.5):  # Not at a knot of dy, where the curvature jumps
        x = torch.tensor(dy, dtype=torch.float64, requires_grad=True)
        result = hl._reynolds_correction(x, 1e7)
        (slope,) = torch.autograd.grad(result, x)
        h = 1e-6
        assert float(result) == pytest.approx(float(hl._reynolds_correction(dy, 1e7)), rel=1e-14)
        difference = (hl._reynolds_correction(dy + h, 1e7) - hl._reynolds_correction(dy - h, 1e7)) / (2 * h)
        assert float(slope) == pytest.approx(float(difference), rel=1e-6, abs=1e-8)


def test_aspect_ratio_factor_is_C1_at_8_and_goes_to_1():
    alphas = -hl._lift_of_thin_airfoil(onp.array([0.1, 0.2, 0.3, 0.4])) / (2 * onp.pi)

    def factor(aspect_ratio):
        return hl._look_up(
            hl._ASPECT_RATIO_POINTS, hl._ASPECT_RATIO, alphas, aspect_ratio, beyond=hl._BEYOND["aspect ratio"]
        )

    below, above = one_sided_slopes(factor, 8, 2)
    assert below == pytest.approx(above, rel=1e-3, abs=1e-6)
    assert factor(1e9) == pytest.approx(1, abs=1e-6)


def test_charts_are_unchanged_inside():
    """
    On a grid inside each chart, the values of SciPy's not-a-knot cubic spline through it (7b33f6f5's look-up, which held
    the edges), to the last bit; and to rounding where a point beyond an edge in the same vector sends all of them
    through the stacked look-up of the continuations.
    """
    from scipy.interpolate import NdBSpline, make_interp_spline

    def scipy_spline(points, values):
        knots, coefficients = [], onp.asarray(values, float)
        for i, axis in enumerate(points):
            spline = make_interp_spline(onp.asarray(axis, float), coefficients, k=3, axis=i)
            knots.append(spline.t)
            coefficients = onp.moveaxis(spline.c, 0, i)
        return NdBSpline(tuple(knots), coefficients, 3)

    charts = [
        (hl._BASE_POINTS, hl._BASE, "base"),
        (hl._CAMBER_POINTS, hl._CAMBER, "camber"),
        (hl._THICKNESS_POSITION_POINTS, hl._THICKNESS_POSITION, "thickness position"),
        (hl._LIFT_SLOPE_POINTS, hl._LIFT_SLOPE, "lift slope"),
        (hl._PLAIN_FLAP_POINTS, hl._PLAIN_FLAP, None),
        (hl._PLAIN_FLAP_LARGE_POINTS, hl._PLAIN_FLAP_LARGE, "plain flap large"),
        (hl._SPLIT_FLAP_POINTS, hl._SPLIT_FLAP, "split flap"),
        (hl._SLOTTED_FLAP_POINTS, hl._SLOTTED_FLAP, "slotted flap"),
        (hl._PLAIN_FLAP_DRAG_POINTS, hl._PLAIN_FLAP_DRAG, "plain flap drag"),
        (hl._SLOTTED_FLAP_DRAG_POINTS, hl._SLOTTED_FLAP_DRAG, "slotted flap drag"),
        (hl._ASPECT_RATIO_POINTS, hl._ASPECT_RATIO, "aspect ratio"),
        ((hl._FLAP_CHORD_POINTS,), hl._FLAP_CHORD, None),
        ((hl._NOSE_POINTS["leading-edge flap"],), hl._NOSE["leading-edge flap"], "nose leading-edge flap"),
    ]
    for points, values, name in charts:
        grid = [m.ravel() for m in onp.meshgrid(*[onp.linspace(p[0], p[-1], 9) for p in points], indexing="ij")]
        beyond = hl._BEYOND[name] if name and len(points) > 1 else (hl._BEYOND[name],) if name else None
        looked_up = hl._look_up(points, values, *grid, beyond=beyond)
        reference = scipy_spline(points, values)(onp.stack(grid, axis=1))
        # (The last digit can differ, on Macs with Apple's processors: SciPy's compiled code fuses products and sums there)
        assert looked_up == pytest.approx(reference, rel=1e-14, abs=1e-15), name
        with_one_beyond = hl._look_up(
            points, values, *[onp.append(g, p[-1] + 1) for g, p in zip(grid, points)], beyond=beyond
        )
        assert with_one_beyond[:-1] == pytest.approx(reference, rel=1e-13, abs=1e-14), name


@pytest.mark.parametrize("library", ["opti", "torch"])
def test_derivatives_at_the_edges(library):
    """Derivatives of a split flap by its chord and deflection, at and around the charts' edges, equal central differences."""
    points = onp.array([[0.1 - 1e-3, 5 - 0.1], [0.1 + 1e-3, 5 + 0.1], [0.4 + 1e-3, 30], [0.05, 2], [0.25, 5]])

    def f(x):
        return np.stack([increments("split", x[i, 1], x[i, 0]) for i in range(len(points))])

    if library == "opti":
        opti = asb.Opti()
        jacobian = opti.value(jacobian_of(f, opti.parameter(points)))
    else:
        torch = pytest.importorskip("torch")
        jacobian = jacobian_of(f, torch.tensor(points, dtype=torch.float64)).numpy()
    jacobian = onp.reshape(jacobian, (len(points), 4, len(points), 2))
    for j, h in enumerate([1e-7, 1e-5]):
        step = onp.zeros_like(points)
        step[:, j] = h
        differences = (f(points + step) - f(points - step)) / (2 * h)
        exact = onp.stack([jacobian[i, :, i, j] for i in range(len(points))])
        assert exact == pytest.approx(differences, rel=1e-5, abs=1e-8)
