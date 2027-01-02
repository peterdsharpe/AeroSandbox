import functools
import math
from aerosandbox._callers import _user_stacklevel

import numpy as onp
import aerosandbox.numpy as np
from aerosandbox._renamed import old_keywords, renamed_arguments, with_guide
from aerosandbox.common import _float_results, _Results
from aerosandbox.geometry.airfoil.airfoil import (
    Airfoil,
    ModelSize,
    _as_vectors,
    _blend_name,
    _coordinates_of_name,
    _one_shape,
    _takes_batches,
    _warn_if_softness,
)
from aerosandbox.geometry.airfoil.airfoil_families import _add_leading_edge, get_kulfan_parameters
from aerosandbox.modeling.validity import _declare_neuralfoil, _given
from aerosandbox.modeling.splines.hermite import (
    cosine_hermite_patch,
)
import warnings
from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._dispatch import _modules, check_at_solution, hold, untraced
from aerosandbox.numpy.typing import Array, Vectorizable, ArrayLike, Scalar, Vector
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, overload

if TYPE_CHECKING:
    from aerosandbox.geometry import ControlSurface


# Up to this Mach number, the transonic model in `KulfanAirfoil.get_aero_from_neuralfoil()` typically changes the
# coefficients by less than 3e-5, and CM by up to about 1e-3 for airfoils with a very strong suction peak.
_MAX_MACH_WITHOUT_TRANSONIC_EFFECTS = 0.2

# The compressibility model's beta^2, softened (softness 0.5, empirically tuned to data), at Mach 0: dividing by it
# makes beta 1 there
_BETA_SQUARED_AT_MACH_0 = np.softmax(1, -1, softness=0.5)


def _hinged_camber_weights(surf: "ControlSurface", shape: tuple[int, ...] = ()) -> np.ndarray:
    """
    Compute the change in Kulfan parameters that bends an airfoil's camber line at a hinge.

    A deflected control surface adds a triangle to the camber line, with its apex at the hinge.
    This is a least-squares fit of the Kulfan mode shapes to that triangle. As these mode shapes
    are smooth, the fit rounds off the corner, much as the boundary layer does.

    Parameters
    ----------
    surf : ControlSurface
        The control surface.
    shape : tuple[int, ...]
        The shape of the batch, to which its deflection and its hinge point broadcast: the result is given for each of
        its N points, in flat order.

    Returns
    -------
    np.ndarray
        A 9xN array: 8 weights to add to both the `lower_weights` and the `upper_weights`, and 1 to
        add to the `leading_edge_weight`.
    """
    d = np.reshape(np.broadcast_to(surf.deflection_deg, shape), (1, -1))
    h = np.reshape(np.broadcast_to(surf.hinge_point, shape), (1, -1))
    moving_length = 1 - h if surf.trailing_edge else h

    ### Angles of the fixed part and of the moving part of the airfoil to the new chord line
    dx = 1 - moving_length * (1 - np.cosd(d))
    dy = moving_length * np.sind(d)
    fixed_angle = np.arctan2(dy, dx)
    moving_angle = np.radians(d) - fixed_angle
    front_angle, rear_angle = (
        (fixed_angle, moving_angle)
        if surf.trailing_edge
        else (-moving_angle, -fixed_angle)
    )
    x_apex = h * np.cos(front_angle) / (dx**2 + dy**2) ** 0.5

    ### Sample the triangle
    x, fitting_matrix = _camber_fit()
    camber = np.where(x < x_apex, x * np.tan(front_angle), (1 - x) * np.tan(rear_angle))
    return fitting_matrix @ camber


def _split_stations(profile) -> list[Vectorizable]:
    """Split a boundary-layer profile from NeuralFoil into a list with the values at each `nf.bl_x_points`."""
    if len(profile.shape) == 1:  # A single case
        return list(profile)
    return [profile[:, i] for i in range(profile.shape[1])]


def _get_Cp_at_crest(
    side: Literal["upper", "lower"],
    kulfan_parameters: dict[str, Vectorizable],
    alpha: Vectorizable,
    ue_squared: Vectorizable,
) -> Vectorizable:
    """
    Compute the pressure coefficient at the crest of one side of an airfoil: its point that is farthest from the chord
    line, perpendicular to the freestream. (This is an average over the points that are almost as far, weighted as in
    `np.softmax()`.)

    Parameters
    ----------
    side : str
        The side of the airfoil, "upper" or "lower".
    kulfan_parameters : dict[str, Vectorizable]
        The shape of the airfoil, as in `KulfanAirfoil.kulfan_parameters`. Each weight is a number, or a vector.
    alpha : Vectorizable
        Angle of attack [degrees].
    ue_squared : Vectorizable
        The squared edge velocity over the freestream's on this side, at each `nf.bl_x_points` (the last axis), as
        NeuralFoil gives it: the incompressible pressure coefficient is 1 minus this.
    """
    sign = 1 if side == "upper" else -1
    weights = [
        *(kulfan_parameters[f"{side}_weights"][i] for i in range(8)),
        kulfan_parameters["leading_edge_weight"],
    ]
    n = max(np.length(weight) for weight in weights)
    is_scalar = n == 1 and np.ndim(kulfan_parameters["TE_thickness"]) == np.ndim(alpha) == 0 and np.ndim(ue_squared) == 1
    x, modes = _crest_mode_shapes()
    # A row for each airfoil, and a column for each x, also for one airfoil: a vector of x would multiply a column of as
    # many airfoils (32) as an ambiguous pair, which arrays of an optimization refuse
    x = np.reshape(x, (1, -1))
    y = np.transpose(
        modes
        @ np.concatenate(
            [np.reshape(weight * np.ones(n), (1, n)) for weight in weights]
        )
    )
    y = y + sign * x * np.expand_dims(kulfan_parameters["TE_thickness"], -1) / 2

    def by_x(value):  # A column, to go with each x
        return np.expand_dims(value, -1)

    # The heights of the points above the chord line, perpendicular to the freestream, over the softness of the mean
    scale = sign * 0.0005
    scaled = y * by_x(np.cosd(alpha) / scale) - x * by_x(np.sind(alpha) / scale)
    # The weights are exp(scaled) over their sum, in one pass: any shift cancels, so the largest one, which keeps exp()
    # finite, adds no kink
    weights = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    Cp_crest = 1 - np.sum(weights * ue_squared, axis=-1) / np.sum(weights, axis=-1)
    Cp_crest = _unsolved.mark(Cp_crest, [scaled, ue_squared], "np.softmax")
    return Cp_crest[0] if is_scalar else Cp_crest


_OLD_NEURALFOIL = (
    "AeroSandbox needs NeuralFoil 0.4.11 or newer: older ones compute the matrices of CasADi with `aerosandbox.numpy`, "
    "which AeroSandbox 5 changed, and then give wrong numbers without an error. "
    '`pip install --upgrade "neuralfoil>=0.4.11"`'
)


def _runs_block_steps() -> bool:
    """
    Return whether optimizations run NeuralFoil's block steps (`neuralfoil._casadi_block`), whose protocol NeuralFoil
    keeps through 0.4.x. From 0.5 on, they use NeuralFoil's own functions, which are exact, but slower.

    Raise an `ImportError` for NeuralFoil before 0.4.11, which has no such steps (before 0.4.5), or gives wrong numbers for
    the matrices of CasADi, see `_OLD_NEURALFOIL`; also for analyses, so that they agree with optimizations.
    """
    import neuralfoil

    return _judge_neuralfoil(str(neuralfoil.__version__))


@functools.cache
def _judge_neuralfoil(version: str) -> bool:
    """See `_runs_block_steps()`. A 0.4.x is judged by what it has, its steps and its own operations of CasADi; so is a version
    that is no number, as "unknown", and a copy on `sys.path`, which has the version of the installed one."""
    import importlib.util
    import re

    number = re.match(r"(\d+)\.(\d+)", version)
    if number and (int(number[1]), int(number[2])) >= (0, 5):
        return False
    if any(importlib.util.find_spec(f"neuralfoil.{name}") is None for name in ("_casadi_block", "_casadi_arrays")):
        raise ImportError(_OLD_NEURALFOIL)
    return True


def _compute_neuralfoil(inputs: list, model_size: Any, include_boundary_layer: bool, **options) -> Any:
    """NeuralFoil's outputs in one step, for `aerosandbox.numpy._unsolved.Unsolved.__neuralfoil__()`, where the steps run."""
    if not _runs_block_steps():
        return NotImplemented
    from aerosandbox.geometry.airfoil._neuralfoil_block import evaluate_for_neuralfoil

    return evaluate_for_neuralfoil(inputs, model_size, include_boundary_layer, **options)


_unsolved.compute_neuralfoil = _compute_neuralfoil  # How unsolved arrays reach the block


@functools.cache
def _warn_of_neuralfoil_without_block() -> None:
    """Warn, once, that optimizations with NeuralFoil are slower with this NeuralFoil."""
    import neuralfoil

    warnings.warn(
        f"NeuralFoil {neuralfoil.__version__} is newer than this AeroSandbox, which runs NeuralFoil's block steps of 0.4.x "
        "only. So optimizations use NeuralFoil's own formulas: exact, but slower. A newer AeroSandbox runs them again.",
        stacklevel=_user_stacklevel(),
    )


def _evaluate_neuralfoil(
    inputs: list[Vectorizable],
    model_size: ModelSize,
    include_boundary_layer: bool = True,
    include_pressures: bool = True,
) -> dict[str, Vectorizable]:
    """
    Evaluate NeuralFoil, and get the pressure coefficients that the transonic model needs.

    Parameters
    ----------
    inputs : list[Vectorizable]
        The 8 upper and the 8 lower weights, the leading-edge weight, the trailing-edge thickness, the angle of attack
        [degrees], the Reynolds number, `n_crit`, `xtr_upper`, `xtr_lower`, and what the control surfaces add to the weights
        (see `_hinged_camber_weights()`). Each is a number or a vector.
    model_size : str
        The size of the NeuralFoil model.
    include_boundary_layer : bool
        Whether to include "Cpmin", "Cp_crest" and "boundary_layer".
    include_pressures : bool
        Whether to include "Cpmin" and "Cp_crest" with the boundary layer. (`evaluate_neuralfoil_fast()` gives them, too,
        with `pressures=True`.)
    """
    import neuralfoil as nf

    _runs_block_steps()
    alpha, Re, n_crit, xtr_upper, xtr_lower, *camber_weights = inputs[18:]
    kulfan_parameters = dict(
        upper_weights=[inputs[i] + camber_weights[i] for i in range(8)],
        lower_weights=[inputs[8 + i] + camber_weights[i] for i in range(8)],
        leading_edge_weight=inputs[16] + camber_weights[8],
        TE_thickness=inputs[17],
    )
    evaluate = nf.get_aero_from_kulfan_parameters
    if _modules.get("torch") is not None and np.library_of(inputs) is None:
        # Of numbers, as they are, also under `torch.compile()`, which would trace NeuralFoil's NumPy again for each shape
        evaluate = functools.partial(untraced, evaluate)
    nf_aero = evaluate(
        kulfan_parameters=kulfan_parameters,
        alpha=alpha,
        Re=Re,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=model_size,
        include_boundary_layer=include_boundary_layer,
    )
    aero = {key: nf_aero[key] for key in ("analysis_confidence", "CL", "CD", "CM")}
    aero["Top_Xtr"] = nf_aero["transition"]["upper"]
    aero["Bot_Xtr"] = nf_aero["transition"]["lower"]

    if include_boundary_layer and include_pressures:
        # Along the airfoil, at `nf.bl_x_points` (the last axis), the incompressible pressure coefficients are 1 minus these
        ue_squared = {
            side: nf_aero["boundary_layer"][side]["ue_over_vinf"] ** 2
            for side in ("upper", "lower")
        }
        # The soft minimum of 1 - ue^2 (the same, in fewer passes over the stations)
        aero["Cpmin"] = 1 - np.softmax(
            np.concatenate([ue_squared["upper"], ue_squared["lower"]], axis=-1),
            softness=0.01,
            axis=-1,
        )
        aero["Cp_crest"] = np.softmin(
            *(
                _get_Cp_at_crest(side, kulfan_parameters, alpha, ue_squared[side])
                for side in ("upper", "lower")
            ),
            softness=0.01,
        )
    if include_boundary_layer:
        aero["boundary_layer"] = nf_aero["boundary_layer"]

    return aero


_CRESTS: dict = {}  # Of `KulfanAirfoil._crest()` for numbers, the most recently used last


@functools.cache
def _crest_mode_shapes() -> tuple[np.ndarray, np.ndarray]:
    """Return `nf.bl_x_points`, and `_kulfan_mode_shapes()` there."""
    import neuralfoil as nf

    x = np.array(nf.bl_x_points)
    return x, _kulfan_mode_shapes(x)


@functools.cache
def _camber_fit() -> tuple[np.ndarray, np.ndarray]:
    """
    Return x/c locations, and the matrix that fits Kulfan parameters to a camber line given there.
    """
    x = np.cosspace(0, 1, 201)[1:-1]
    return np.reshape(x, (-1, 1)), np.linalg.pinv(_kulfan_mode_shapes(x))


def _exponents(orders: tuple, N1, N2) -> tuple:
    """The exponents a and b of x/c and 1 - x/c in the terms of `KulfanAirfoil._power_terms()`."""
    a, b = [], []
    for n in orders:
        i = np.arange(n + 1)
        a += [N1 + i, np.array([1])]
        b += [N2 + n - i, np.array([n + 1.5])]
    return np.concatenate(a), np.concatenate(b)


@functools.cache
def _powers(x: tuple, orders: tuple, N1: float, N2: float) -> tuple:
    """`_exponents()`, and the matrix of x^a * (1 - x)^b at these x/c."""
    a, b = _exponents(orders, N1, N2)
    column = np.reshape(np.array(x), (-1, 1))
    return a, b, column ** np.reshape(a, (1, -1)) * (1 - column) ** np.reshape(b, (1, -1))


def _relative_derivatives(x: Vectorizable, a: Vectorizable, b: Vectorizable) -> tuple:
    """The first and second derivatives of x^a * (1 - x)^b by x, each over x^a * (1 - x)^b; for x in (0, 1)."""
    y = 1 - x
    p, q = a / x, b / y
    return p - q, (p - q) ** 2 - p / x - q / y


@functools.cache
def _binomials(n: int) -> np.ndarray:
    """Return the binomial coefficients of the Bernstein polynomials of order n."""
    from scipy.special import comb

    return comb(n, np.arange(n + 1))


def _kulfan_mode_shapes(x: np.ndarray) -> np.ndarray:
    """
    Return the height at each x/c (rows) due to a unit value of each Kulfan parameter: the 8 weights
    of a side, and the leading-edge weight (columns).
    """
    modes = [math.comb(7, i) * x ** (i + 0.5) * (1 - x) ** (8 - i) for i in range(8)]
    modes.append(x * (1 - x) ** 8.5)
    return np.stack(modes, axis=1)


def _deflect(control_surfaces: list) -> tuple:
    """
    For `get_aero_from_neuralfoil()`: the vector from the new leading edge to the new trailing edge of the airfoil with its
    control surfaces deflected (y downwards), that from the old leading edge to the new one (y upwards), and what they add
    to the 9 weights of the camber line, each a scalar, or a vector if a deflection or hinge point is one.
    """
    # Vector from the new LE to the new TE (y is downwards-positive):
    dx_chord, dy_chord = 1.0, 0.0
    # Vector from the old LE to the new LE (y is upwards-positive):
    dx_LE, dy_LE = 0.0, 0.0
    camber_weights = np.zeros((9, 1))
    # The shape of the batch of the deflections and hinge points, as in NumPy
    shape = np.broadcast_shapes(
        *[np.shape(x) for surf in control_surfaces for x in (surf.deflection_deg, surf.hinge_point)]
    )

    for surf in control_surfaces:
        sin_d, cos_d = np.sind(surf.deflection_deg), np.cosd(surf.deflection_deg)
        moving_length = 1 - surf.hinge_point if surf.trailing_edge else surf.hinge_point

        dx_chord = dx_chord - moving_length * (1 - cos_d)
        dy_chord = dy_chord + moving_length * sin_d

        if not surf.trailing_edge:
            dx_LE = dx_LE + moving_length * (1 - cos_d)
            dy_LE = dy_LE + moving_length * sin_d

        camber_weights = camber_weights + _hinged_camber_weights(surf, shape)

    camber_weights = [camber_weights[i, 0] if shape == () else np.reshape(camber_weights[i, :], shape) for i in range(9)]
    return dx_chord, dy_chord, dx_LE, dy_LE, camber_weights


class _Taylor2:
    """
    Numbers with their first, second and third derivatives along one input, for the few steps of
    `_get_lift_with_derivatives()` after NeuralFoil: each operation carries them by its own formula, on whole arrays.
    """

    __slots__ = ("d1", "d2", "d3", "value")
    __array_ufunc__ = None  # So that NumPy arrays defer to these operators

    def __init__(self, value, d1, d2, d3=0.0):
        self.value, self.d1, self.d2, self.d3 = value, d1, d2, d3

    @staticmethod
    def _of(x):
        return x if isinstance(x, _Taylor2) else _Taylor2(x, 0.0, 0.0, 0.0)

    def _apply(self, y, dy, ddy, dddy):  # f(self), for f with these derivatives there
        d1, d2 = self.d1, self.d2
        return _Taylor2(y, dy * d1, dy * d2 + ddy * d1 * d1, dy * self.d3 + 3 * ddy * d1 * d2 + dddy * d1 * d1 * d1)

    def __add__(self, other):
        o = self._of(other)
        return _Taylor2(self.value + o.value, self.d1 + o.d1, self.d2 + o.d2, self.d3 + o.d3)

    __radd__ = __add__

    def __neg__(self):
        return _Taylor2(-self.value, -self.d1, -self.d2, -self.d3)

    def __sub__(self, other):
        return self + -self._of(other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, _Taylor2):
            return _Taylor2(self.value * other, self.d1 * other, self.d2 * other, self.d3 * other)
        v, w, o = self.value, other.value, other
        return _Taylor2(
            v * w,
            self.d1 * w + o.d1 * v,
            self.d2 * w + 2 * self.d1 * o.d1 + o.d2 * v,
            self.d3 * w + 3 * self.d2 * o.d1 + 3 * self.d1 * o.d2 + o.d3 * v,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * self._of(other) ** -1.0

    def __rtruediv__(self, other):
        return self**-1.0 * other

    def __pow__(self, p):
        v = self.value
        return self._apply(v**p, p * v ** (p - 1), p * (p - 1) * v ** (p - 2), p * (p - 1) * (p - 2) * v ** (p - 3))

    def sin(self):
        s, c = onp.sin(self.value), onp.cos(self.value)
        return self._apply(s, c, -s, -c)

    def cos(self):
        s, c = onp.sin(self.value), onp.cos(self.value)
        return self._apply(c, -s, -c, s)

    def tanh(self):
        t = onp.tanh(self.value)
        u = 1 - t * t
        return self._apply(t, u, -2 * t * u, u * (6 * t * t - 2))

    @staticmethod
    def softmax(a, b, softness):
        """`np.softmax(a, b, softness=softness)`: softness times log(exp(a / softness) + exp(b / softness))."""
        a, b = _Taylor2._of(a) * (1 / softness), _Taylor2._of(b) * (1 / softness)
        top = onp.fmax(a.value, b.value)
        p, q = onp.exp(onp.maximum(a.value - top, -500)), onp.exp(onp.maximum(b.value - top, -500))
        total = p + q
        p, q = p / total, q / total  # The weights of a and b
        e1, e2 = a.d1 - b.d1, a.d2 - b.d2
        d1 = p * a.d1 + q * b.d1
        d2 = p * a.d2 + q * b.d2 + p * q * e1 * e1
        d3 = p * a.d3 + q * b.d3 + 3 * p * q * e1 * e2 + p * q * (q - p) * e1 * e1 * e1
        return _Taylor2((top + onp.log(total)) * softness, d1 * softness, d2 * softness, d3 * softness)


def _buffet_mach(Cpmin_0: _Taylor2, Cp_crest_0: _Taylor2) -> _Taylor2:
    """The Mach number of buffet in `KulfanAirfoil._get_lift_with_derivatives()`, from the incompressible pressures."""
    T = _Taylor2
    n = len(Cpmin_0.value)
    zero = T(onp.zeros(n), onp.zeros(n), onp.zeros(n), onp.zeros(n))
    Cpmin_0 = -T.softmax(-Cpmin_0, zero, 0.001)
    Cp_crest_0 = -T.softmax(-Cp_crest_0, zero, 0.001)

    def get_sonic_mach(Cp_0):
        return (1.011571026701678 - Cp_0 + 0.6582431351007195 * (-Cp_0) ** 0.6724789439840343) ** -0.5504677038358711

    mach_dd_crest = get_sonic_mach(Cp_crest_0) + 0.05
    mach_vacuum = (2 / (1 + (1 + 4 * Cpmin_0 * Cpmin_0) ** 0.5)) ** 0.5
    mach_dd = -T.softmax(-mach_dd_crest, -mach_vacuum, 0.02)
    return -T.softmax(-(mach_dd + 0.10), -(mach_vacuum * (1 + mach_vacuum**4)), 0.02)


@functools.lru_cache(maxsize=64)
def _buffet_mach_without_suction(n: int) -> _Taylor2:
    """`_buffet_mach()` of n points without suction (where the pressures are left out), the same for every airfoil and
    angle: so computed once for each n, in read-only arrays."""
    zeros = [onp.zeros(n) for _ in range(4)]
    result = _buffet_mach(_Taylor2(*zeros), _Taylor2(*zeros))
    for x in (result.value, result.d1, result.d2, result.d3):
        cast(onp.ndarray, x).flags.writeable = False
    return result


# How far the sides of a Kulfan shape may cross without counting, as a fraction of the chord: how far Kulfan fits of real
# airfoils cross by their error, near a thin trailing edge. Of the 2174 airfoils of the UIUC database, none of whose
# coordinates cross, the fits of 5 cross, by at most 0.079% of the chord (m9), each by at most 0.27 of its largest error
# from the coordinates; the largest errors of all fits have a median of 0.057%, and are below 0.12% for 90% of them. This
# is NeuralFoil's tolerance (`neuralfoil._core.CROSSING_TOLERANCE`), below which its confidence is exactly 1.
_CROSSING_TOLERANCE = 0.001


class _Crossing(NamedTuple):
    """Where the sides of an airfoil cross, as fractions of the chord."""

    depth: float  # How far the lower side is above the upper one, at most
    at: float  # Where it is deepest, in x/c
    start: float  # Where the crossing starts and ends, in x/c: the points next to it, where the sides are apart
    end: float


def _sides_cross(airfoil: Airfoil) -> _Crossing | None:
    """
    Where the sides of an airfoil of numbers cross by more than `_CROSSING_TOLERANCE`, 0.1% of the chord, or None (also
    for an airfoil without coordinates): for the analyses and for checks of geometry. Of a `KulfanAirfoil`, its shape,
    exactly, at 399 points from 1.5e-5 of the chord from each edge. Of coordinates, the deeper of the crossings of their
    Kulfan fit, which NeuralFoil analyzes, and of the coordinates themselves (`_coordinates_cross()`), from which the
    lattices and `AeroBuildup` take the camber. That tolerance is what the fits and NeuralFoil resolve, so it is the
    rule for the analyses; a crossing below it still matters to what is built from the shape, which `mfg.check()` looks
    at.
    """
    kulfan = _kulfan_shape(airfoil)
    if kulfan is None:
        return None
    parameters = [np.get_value(x) for x in kulfan._shape_arrays()]
    of_fit = _crossing(*_thickness_of_values(*parameters, kulfan.N1, kulfan.N2), _CROSSING_TOLERANCE)
    return _deeper(of_fit, None if kulfan is airfoil else _coordinates_cross(airfoil))


def _coordinates_cross(airfoil: Airfoil) -> _Crossing | None:
    """
    Where the coordinates of an airfoil of numbers cross by more than `_CROSSING_TOLERANCE`, normalized as the analyses
    normalize them, at the points of both sides, with the other one joined by straight lines; or None, also without
    coordinates. Between its points, a line may be off the side that it stands for by what its curvature bends it
    (`_joined()`): a crossing counts beyond that, too, so that a coarse sail of no thickness whose sides have points at
    other x is none.
    """
    try:
        coordinates = airfoil._known_coordinates()
    except (AttributeError, ValueError):  # No coordinates
        return None
    if coordinates is None or not np.is_number(coordinates):
        return None
    return _crossing_of_coordinates(onp.asarray(coordinates, dtype=float).tobytes())


@functools.lru_cache(maxsize=256)
def _crossing_of_coordinates(coordinates: bytes) -> _Crossing | None:
    """`_coordinates_cross()` of coordinates, an Nx2 array of float64 given as bytes, since those can be compared."""
    airfoil = _add_leading_edge(Airfoil(coordinates=onp.frombuffer(coordinates).reshape(-1, 2)))
    normalized = airfoil.normalize(return_dict=True)["airfoil"]
    x = onp.unique(normalized.coordinates[:, 0])
    x = x[(x > 0) & (x < 1)]
    if len(x) == 0:
        return None
    sides = (normalized.upper_coordinates()[::-1], normalized.lower_coordinates())
    (upper, upper_error), (lower, lower_error) = (_joined(onp.asarray(side, dtype=float), x) for side in sides)
    return _crossing(x, upper - lower + upper_error + lower_error, _CROSSING_TOLERANCE)


def _joined(side: onp.ndarray, x: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """
    A side of an airfoil, its points in the order of x, joined by straight lines at the points `x`, and how far from the
    side that may be there: (x - a) (b - x) / 2 times its curvature between its points a and b, the larger of their
    second differences. So it is 0 at its own points.
    """
    xs, ys = side[:, 0], side[:, 1]
    with onp.errstate(divide="ignore", invalid="ignore"):  # (Points at the same x: no end to the bound)
        curvature = onp.abs(2 * onp.diff(onp.diff(ys) / onp.diff(xs)) / (xs[2:] - xs[:-2]))
    curvature = onp.pad(onp.nan_to_num(curvature, nan=onp.inf), 1, mode="edge") if len(xs) > 2 else onp.zeros(len(xs))
    k = onp.clip(onp.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    bend = onp.maximum(curvature[k], curvature[k + 1]) * onp.clip((x - xs[k]) * (xs[k + 1] - x), 0, None) / 2
    return onp.interp(x, xs, ys), onp.where(bend > 0, bend, 0.0)  # (Not NaN of 0 times infinity)


def _deeper(*crossings: _Crossing | None) -> _Crossing | None:
    """The deepest of these crossings, or None if there is none."""
    return max((c for c in crossings if c is not None), key=lambda c: c.depth, default=None)


def _kulfan_shape(airfoil: Airfoil) -> "KulfanAirfoil | None":
    """The Kulfan shape that the analyses give NeuralFoil for an airfoil (its fit, for coordinates), or None if unknown."""
    if isinstance(airfoil, KulfanAirfoil):
        return airfoil
    try:
        if not np.is_number(airfoil._known_coordinates()):  # (Such as tensors: fitted by the analysis, in its run)
            return None
        return airfoil._normalize_to_kulfan_airfoil()["airfoil"]
    except (AttributeError, ValueError):  # No coordinates
        return None


@functools.lru_cache(maxsize=16)
def _side_shapes(n: int, N1: float, N2: float) -> tuple[onp.ndarray, onp.ndarray]:
    """
    Points x/c along the chord where checks look at a shape, cosine-spaced from 1.5e-5 to 1 - 1.5e-5 so that they see
    crossings at the edges, and the heights there of a side with `n` weights for each weight and then the leading-edge
    weight, as in `KulfanAirfoil.upper_coordinates()`: an (n + 1, 399) array. Read-only.
    """
    x = (1 - onp.cos(onp.linspace(0, onp.pi, 401)[1:-1])) / 2
    i = onp.arange(n)[:, None]
    bernstein = onp.array([math.comb(n - 1, k) for k in range(n)])[:, None] * x**i * (1 - x) ** (n - 1 - i)
    shapes = onp.concatenate([x**N1 * (1 - x) ** N2 * bernstein, [x * (1 - x) ** (n + 0.5)]])
    for array in (x, shapes):
        array.flags.writeable = False  # (Not `setflags()`, which `torch.compile()` can't trace)
    return x, shapes


def _thickness_of_values(upper, lower, leading_edge_weight, TE_thickness, N1, N2) -> tuple[onp.ndarray, onp.ndarray]:
    """The points of `_side_shapes()` and the local thickness there of the airfoil of these Kulfan parameters (numbers)."""
    upper, lower = (onp.append(onp.ravel(w), leading_edge_weight) for w in (upper, lower))
    x, upper_shapes = _side_shapes(len(upper) - 1, float(N1), float(N2))
    lower_shapes = _side_shapes(len(lower) - 1, float(N1), float(N2))[1]
    return x, upper @ upper_shapes - lower @ lower_shapes + x * TE_thickness


def _crossing(x: onp.ndarray, thickness: onp.ndarray, tolerance: float) -> _Crossing | None:
    """Where the sides cross by more than `tolerance`, from the `thickness` at the points `x`, or None."""
    deepest = int(onp.argmin(thickness))
    if not -thickness[deepest] > tolerance:  # (Also for NaN)
        return None
    apart = onp.flatnonzero(thickness >= 0)
    start = apart[apart < deepest].max(initial=-1) + 1
    end = apart[apart > deepest].min(initial=len(x)) - 1
    return _Crossing(float(-thickness[deepest]), float(x[deepest]), float(x[start]), float(x[end]))


def _crossing_text(crossing: _Crossing, lengths: str = "") -> str:
    """Where the lower side is above the upper one, and by how much, with the depth as `lengths` too, if given."""
    at, start, end = (f"{x:.2f}" for x in crossing[1:])
    lengths = f" ({lengths})" if lengths else ""
    if start == end:
        return f"at x/c = {at}, by {100 * crossing.depth:.2g}% of the chord{lengths}"
    return f"from x/c = {start} to {end}, by up to {100 * crossing.depth:.2g}% of the chord{lengths}, deepest at x/c = {at}"


def _crossing_warning(airfoil: str, where: str, cure: Literal["weights", "coordinates", "fit", "variables"]) -> str:
    """
    The warning that `airfoil`, such as "The airfoil 'x'", crosses there (`_crossing_text()`), and what to do. The cure
    "fit" is for coordinates that don't cross, whose Kulfan fit does.
    """
    if cure == "fit":
        return (
            f"{airfoil}: its Kulfan fit, which NeuralFoil analyzes, crosses {where}, though its coordinates don't: "
            "give more points of its curve."
        )
    return (
        f"{airfoil} has its lower side above its upper side {where}. The analyses' numbers for such a shape mean nothing. "
        + {
            "weights": "Check its weights.",
            "coordinates": "Check its coordinates.",
            "variables": "Add `opti.subject_to(airfoil.sides_apart() > 0)`.",
        }[cure]
    )


def _cure_of(airfoil: Airfoil, kulfan: "KulfanAirfoil") -> Literal["weights", "coordinates", "fit", "variables"]:
    """
    What gave the shape `kulfan` of `airfoil`, which a crossing's warning says to check: "fit" for coordinates of numbers
    that don't cross themselves (`_coordinates_cross()`), so that only their Kulfan fit can.
    """
    if airfoil is not kulfan:
        is_checked = np.is_number(airfoil._known_coordinates())
        return "fit" if is_checked and _coordinates_cross(airfoil) is None else "coordinates"
    return "variables" if np.library_of(kulfan._shape_arrays()) == "unsolved" else "weights"


def _the_airfoil(name: str | None, place: str = "") -> str:
    """ "The airfoil 'x'" for an airfoil named x; without a name, with its `place` instead, if given."""
    name = name if name and name != "Untitled" else place
    return f"The airfoil '{name}'" if name else "The airfoil"


def _crossing_of_airfoil(name: str, N1: float, N2: float, cure, of_coordinates, *values) -> str | None:
    """For `np._dispatch.check_at_solution()`: whether the sides of the airfoil `name` cross, with the values of its
    upper and lower weights, leading-edge weight and trailing-edge thickness, or its coordinates do (`of_coordinates`)."""
    crossing = _deeper(_crossing(*_thickness_of_values(*values, N1, N2), _CROSSING_TOLERANCE), of_coordinates)
    if crossing is None:
        return None
    return _crossing_warning(_the_airfoil(name), _crossing_text(crossing), cure)


class KulfanAirfoil(Airfoil):
    """
    An airfoil defined parametrically, using Kulfan (CST) parameters rather than coordinates.

    See `aerosandbox.geometry.airfoil.airfoil_families.get_kulfan_coordinates()` for references
    on the Kulfan (CST) parameterization.

    The shape has its leading edge at (0, 0) and its trailing edge at (1, 0). Fitted to coordinates, by
    `KulfanAirfoil(name)` or `Airfoil.to_kulfan_airfoil()`, it sits in the axes of `Airfoil.normalize()`: its chord runs
    from the point farthest from the trailing edge to the middle of the trailing edge. If the coordinates draw another
    chord line, as those of cambered NACA airfoils, which start at the mean line's leading edge, the shape is turned
    against them, nose down: by 0.09 degrees for the NACA 2412, 0.18 for the 4412, 0.26 for the 6412 and 0.77 for the
    SC(2)-0714 (a median of 0.03 over 30 airfoils of the database). So at the same angle of attack it has less lift than
    `Airfoil(name)`, whose analyses keep the chord line of its coordinates: at 4 degrees, 2.1% less for the NACA 4412,
    also on a wing in AeroBuildup, the lifting lines and the lattice, and 8.7% less for the SC(2)-0714. For the same
    flow, add `Airfoil(name).normalize(return_dict=True)["rotation_angle_deg"]` to its angle of attack.

    Nothing in the parameters keeps the two sides from crossing, where the lower side is above the upper one, which
    no real airfoil does. NeuralFoil then gives an `analysis_confidence` near 0, and in an optimization its slope
    there may be too small to lead out of it. The analyses warn where they cross by more than 0.1% of the chord, also at a
    solution. So when the weights are variables, keep the sides apart wherever the
    optimizer may go:

    >>> import aerosandbox as asb
    >>> opti = asb.Opti()
    >>> airfoil = asb.KulfanAirfoil(
    ...     upper_weights=opti.variable(init_guess=[0.2] * 8),
    ...     lower_weights=opti.variable(init_guess=[-0.1] * 8),
    ... )
    >>> opti.subject_to(airfoil.sides_apart() > 0)
    """

    lower_weights: Vector
    upper_weights: Vector
    leading_edge_weight: Scalar
    TE_thickness: Scalar = 0.0  # Kulfan parameter; replaces the property of `Airfoil`

    # Whether to return only the coefficients of the forces and the confidence, to save time
    _only_forces: bool = False

    # None, or the parameters as a blend by a variable fraction: (fraction, start, change), so that the 8 upper and lower
    # weights, the leading-edge weight and the trailing-edge thickness are `start[i] + fraction * change[i]`. The changes
    # are numbers. NeuralFoil then needs the derivatives by the fraction only, which is much faster.
    _blend: tuple | None = None

    # The exponents of the class function choose the family of shapes. Formulas such as `area()` and NeuralFoil need them as
    # plain numbers, so they stay so in the trees of JAX and PyTorch.
    _decides_the_model = ("N1", "N2")

    def __init__(
        self,
        name: str = "Untitled",
        lower_weights: ArrayLike | None = None,
        upper_weights: ArrayLike | None = None,
        leading_edge_weight: Scalar = 0.0,
        TE_thickness: Scalar = 0.0,
        N1: float = 0.5,
        N2: float = 1.0,
    ):
        """
        Create a KulfanAirfoil object.

        Parameters
        ----------
        name : str
            Name of the airfoil. If neither `lower_weights` nor `upper_weights` is given, this name
            is also used to try to look up the airfoil (as a NACA airfoil, or from the UIUC
            airfoil database) and fit Kulfan parameters to it.
        lower_weights : ArrayLike | None
            The Kulfan (CST) weights to use for the lower surface. Give both `lower_weights` and
            `upper_weights`, or neither.
        upper_weights : ArrayLike | None
            The Kulfan (CST) weights to use for the upper surface. Give both `lower_weights` and
            `upper_weights`, or neither.
        leading_edge_weight : Scalar
            The strength of the leading-edge camber mode shape of the airfoil.
        TE_thickness : Scalar
            The trailing-edge thickness of the airfoil, in terms of y/c.
        N1 : float
            The shape factor corresponding to the leading edge of the airfoil.
        N2 : float
            The shape factor corresponding to the trailing edge of the airfoil.
        """
        ### Handle the airfoil name
        self.name = name

        if (lower_weights is None) != (upper_weights is None):
            given = "lower_weights" if upper_weights is None else "upper_weights"
            raise ValueError(
                f"Only `{given}` was given: give both `lower_weights` and `upper_weights`, or neither "
                "(to look up the airfoil by its `name`)."
            )

        ### Check to see if the airfoil is a "known" airfoil, based on its name.
        if (
            lower_weights is None and upper_weights is None
        ):  # Try to fall back on parameters from the coordinate airfoil, if it's something from the UIUC database
            try:
                coordinates = _coordinates_of_name(name)
            except UnicodeDecodeError:  # (A file of the database that can't be read)
                coordinates = None

            if coordinates is None:
                raise ValueError(
                    "You must either:\n"
                    "\t* Specify both `lower_weights` and `upper_weights`, at minimum"
                    "\t* Give an airfoil `name` corresponding to an airfoil in the UIUC database, or a NACA airfoil."
                )

            else:
                parameters = get_kulfan_parameters(
                    coordinates=Airfoil(name, coordinates).coordinates,  # (Which starts them on the upper side)
                    n_weights_per_side=8,
                    N1=N1,
                    N2=N2,
                    normalize_coordinates=True,
                    use_leading_edge_modification=True,
                )

                lower_weights = parameters["lower_weights"]
                upper_weights = parameters["upper_weights"]
                leading_edge_weight = parameters["leading_edge_weight"]
                TE_thickness = parameters["TE_thickness"]

        ### Handle the Kulfan parameters
        for side, weights in (("lower_weights", lower_weights), ("upper_weights", upper_weights)):
            # A batch, (n, 8), would be read as 8 weights of n airfoils each
            shape = None if weights is None else np.shape(weights)
            if shape is None or len(shape) != 1:
                error = ValueError(
                    f"`{side}` must be one vector of weights, such as 8 numbers, not of the shape {shape}. "
                    "For a batch of airfoils, run a function of one airfoil with `torch.vmap()` or `jax.vmap()`."
                )
                raise with_guide(error)  # As an array (8, n) of n airfoils in version 4
        _one_shape(leading_edge_weight=leading_edge_weight, TE_thickness=TE_thickness)
        self.lower_weights = lower_weights
        self.upper_weights = upper_weights
        self.leading_edge_weight = leading_edge_weight
        self.TE_thickness = TE_thickness
        self.N1 = N1
        self.N2 = N2

    def __repr__(self) -> str:
        return f"Airfoil {self.name} (Kulfan / CST parameterization)"

    @property
    def kulfan_parameters(self) -> dict[str, Any]:
        """
        Return a dictionary of the Kulfan parameters of this airfoil.
        """
        return {
            "lower_weights": self.lower_weights,
            "upper_weights": self.upper_weights,
            "leading_edge_weight": self.leading_edge_weight,
            "TE_thickness": self.TE_thickness,
        }

    @property
    def coordinates(self) -> Array:
        """
        Return the [x, y] coordinates of this airfoil, as computed from its Kulfan parameters.
        """
        return self.to_airfoil()._known_coordinates()

    @coordinates.setter
    def coordinates(self, value):
        raise TypeError(
            "The coordinates of a `KulfanAirfoil` can't be modified directly, "
            "as they're a function of the Kulfan parameters.\n"
            "Instead, you can either modify the Kulfan parameters directly, or use the "
            "more general (coordinate-parameterized) `asb.Airfoil` class."
        )

    @old_keywords(n_coordinates_per_side="n_points_per_side")
    def to_airfoil(
        self,
        n_points_per_side: int = 200,
        spacing_function_per_side=np.cosspace,
    ) -> Airfoil:
        """
        Convert this KulfanAirfoil to a coordinate-parameterized Airfoil.

        Parameters
        ----------
        n_points_per_side : int
            The number of points to generate per side (upper and lower) of the airfoil, as in `repanel()`. Before
            version 5, this was `n_coordinates_per_side`, which works until version 6.
        spacing_function_per_side
            Determines how to space the points on each side of the airfoil. Can be `np.linspace`
            or `np.cosspace`, or any other function of the call signature `f(a, b, n)` that
            returns a spaced array of `n` points between `a` and `b`.

        Returns
        -------
        Airfoil
            A coordinate-parameterized version of this airfoil.
        """
        x_upper = spacing_function_per_side(1, 0, n_points_per_side)[:-1]
        upper = self.upper_coordinates(x_over_c=x_upper)

        x_lower = spacing_function_per_side(0, 1, n_points_per_side)
        lower = self.lower_coordinates(x_over_c=x_lower)

        return Airfoil(
            name=self.name, coordinates=np.concatenate([upper, lower], axis=0)
        )

    def repanel(
        self,
        n_points_per_side: int = 100,
        spacing_function_per_side=np.cosspace,
    ) -> "Airfoil":
        """
        Return a repaneled, coordinate-parameterized copy of this airfoil.

        Parameters
        ----------
        n_points_per_side : int
            Number of points per side (upper and lower) of the airfoil.
        spacing_function_per_side
            Determines how to space the points on each side of the airfoil. Can be `np.linspace`
            or `np.cosspace`, or any other function of the call signature `f(a, b, n)` that
            returns a spaced array of `n` points between `a` and `b`.

        Returns
        -------
        Airfoil
            A repaneled, coordinate-parameterized copy of this airfoil.
        """
        return self.to_airfoil(
            n_points_per_side=n_points_per_side,
            spacing_function_per_side=spacing_function_per_side,
        )

    @overload
    def normalize(self, return_dict: Literal[False] = False) -> "KulfanAirfoil": ...

    @overload
    def normalize(self, return_dict: Literal[True]) -> dict[str, Any]: ...

    @overload
    def normalize(self, return_dict: bool) -> "KulfanAirfoil | dict[str, Any]": ...

    def normalize(
        self,
        return_dict: bool = False,
    ) -> "KulfanAirfoil | dict[str, Any]":
        """
        Return a copy of the Airfoil with a normalized set of `coordinates`.

        The new coordinates are such that:

        - The leading edge (LE) is at (0, 0)
        - The trailing edge (TE) is at (1, 0)
        - The chord length is equal to 1

        The trailing-edge (TE) point is defined as the midpoint of the line segment connecting
        the first and last coordinate points (the upper- and lower-surface TE points,
        respectively). The TE point is not necessarily one of the original points in the airfoil
        coordinates (`Airfoil.coordinates`); in general, it will not be one of the points if the
        TE thickness is nonzero.

        The leading-edge (LE) point is defined as the coordinate point with the largest Euclidean
        distance from the trailing edge. (In other words, if you were to center a circle on the
        trailing edge and progressively grow it, what's the last coordinate point that it would
        intersect?) The LE point is always one of the original points in the airfoil coordinates.

        The chord is defined as the Euclidean distance between the LE and TE points.

        Coordinate modifications to achieve the constraints described above (LE at origin, TE at
        (1, 0), and chord of 1) are done by means of a translation and rotation.

        Parameters
        ----------
        return_dict : bool
            Determines the output type of the function.

            - If `False` (default), returns a copy of the Airfoil with the new coordinates.
            - If `True`, returns a dictionary with keys:

                - "airfoil": a copy of the Airfoil with the new coordinates

                - "x_translation": the amount by which the airfoil's LE was translated in the
                  x-direction

                - "y_translation": the amount by which the airfoil's LE was translated in the
                  y-direction

                - "scale_factor": the amount by which the airfoil was scaled (if >1, the airfoil
                  had to get bigger)

                - "rotation_angle_deg": the angle (in degrees) by which the airfoil was rotated about
                  the LE. Sign convention is that positive angles rotate the airfoil
                  counter-clockwise.

              All of these values represent the "required change", e.g.:

                - "x_translation" is the amount by which the airfoil's LE had to be translated
                  in the x-direction to get it to the origin.

                - "rotation_angle_deg" is the angle (in degrees) by which the airfoil had to be
                  rotated (CCW).

        Returns
        -------
        KulfanAirfoil | dict[str, Any]
            Depending on the value of `return_dict`, either:

            - A copy of the airfoil with the new coordinates (default), or

            - A dictionary with keys "airfoil", "x_translation", "y_translation",
              "scale_factor", and "rotation_angle_deg". See the documentation for the `return_dict`
              parameter for more information.
        """
        ### A KulfanAirfoil is already normalized by definition, so we essentially just return the same airfoil.
        # (This method serves to overwrite the Airfoil.normalize() method, which is not applicable to KulfanAirfoils.)

        if not return_dict:
            return self.copy()
        else:
            return _Results(
                {
                    "airfoil": self.copy(),
                    "x_translation": 0,
                    "y_translation": 0,
                    "scale_factor": 1,
                    "rotation_angle_deg": 0,
                }
            )

    def _normalize_to_kulfan_airfoil(self) -> dict[str, Any]:
        # As `normalize(return_dict=True)`, but itself: the callers don't change it (see `Airfoil`)
        return {"airfoil": self, "x_translation": 0.0, "y_translation": 0.0, "scale_factor": 1.0, "rotation_angle_deg": 0.0}

    def draw(self, *args, draw_markers=False, **kwargs):
        """
        Draw the airfoil object. See `Airfoil.draw()` for arguments and details.
        """
        return self.to_airfoil().draw(*args, draw_markers=draw_markers, **kwargs)

    def _get_lift_with_derivatives(
        self,
        alpha_deg: np.ndarray,
        Re: np.ndarray,
        mach: np.ndarray,
        model_size: ModelSize = "medium",
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        control_surfaces: list | None = None,
        order: int = 2,
    ) -> tuple:
        """
        The lift coefficient of `get_aero_from_neuralfoil()` (with its 360-degree effects), and its derivatives by the angle
        of attack up to the order 1, 2 or 3 [1/degree, 1/degree^2, 1/degree^3], for numbers, from one run.

        NeuralFoil's block steps carry the derivatives along the angle (`_neuralfoil_block._Taylor`), and the steps after
        them that depend on the angle carry them by their own formulas, in `_Taylor2`: the blend into the lift after
        stall, and, above Mach 0.2, the loss of lift by buffet, which depends on the pressures.
        """
        from aerosandbox.geometry.airfoil import _neuralfoil_block as block

        dx_chord, dy_chord, _, _, camber_weights = _deflect(control_surfaces or [])
        chord = (dx_chord**2 + dy_chord**2) ** 0.5
        alpha = onp.asarray(alpha_deg, float) + np.arctan2d(dy_chord, dx_chord)
        alpha = onp.mod(alpha + 180, 360) - 180
        n = alpha.size
        Re = onp.broadcast_to(Re * chord, (n,)).astype(float)
        mach = onp.broadcast_to(mach, (n,)).astype(float)
        include_pressures = not onp.max(mach, initial=0.0) <= _MAX_MACH_WITHOUT_TRANSONIC_EFFECTS
        columns = [
            *onp.asarray(self.upper_weights, float),
            *onp.asarray(self.lower_weights, float),
            self.leading_edge_weight,
            self.TE_thickness,
            alpha,
            Re,
            n_crit,
            xtr_upper,
            xtr_lower,
            *camber_weights,
            *[0.0] * (1 + block.N_INPUTS),  # No blend
        ]
        X = onp.empty((len(columns), n))
        for i, x in enumerate(columns):
            X[i] = x
        outputs, _ = block._run(
            X.tobytes(),
            n,
            model_size,
            (18,),
            recorder=functools.partial(block._Taylor, order=order),
            pressures=include_pressures,
        )
        T = _Taylor2
        value, d1, d2, d3 = cast(block._TaylorVariable, outputs)
        d2, d3 = onp.broadcast_to(d2, value.shape), onp.broadcast_to(d3, value.shape)
        CL, Cpmin_0, Cp_crest_0 = (T(value[:, i], d1[:, i], d2[:, i], d3[:, i]) for i in (1, 6, 7))

        ### After stall, as in `get_aero_from_neuralfoil()`
        a = T(alpha, onp.ones(n), onp.zeros(n), onp.zeros(n))
        sin, cos = (a * (onp.pi / 180)).sin(), (a * (onp.pi / 180)).cos()
        Cd90 = 2.08 + 8.36e-2 * cos + 4.06e-1 * cos * cos
        CT = (9.00e-2 + -1.78e-1 * cos + -2.98e-1 * cos * cos * cos) * sin * sin
        CL_if_separated = Cd90 * sin * cos + CT * sin
        is_separated = T.softmax(a - 20, -20 - a, 1.0) * (1 / 3)
        weight = (is_separated.tanh() + 1) * 0.5  # Of `np.blend()`
        CL = CL_if_separated * weight + CL * (1 - weight)
        ### Compressibility
        if not include_pressures:  # Then the buffet factor does not depend on the angle
            mach_buffet = _buffet_mach_without_suction(n)
        else:
            Cp_if_separated = -1 - 0.5 * sin * sin
            Cpmin_0 = Cp_if_separated * weight + Cpmin_0 * (1 - weight)
            Cp_crest_0 = Cp_if_separated * weight + Cp_crest_0 * (1 - weight)
            mach_buffet = _buffet_mach(Cpmin_0, Cp_crest_0)
        beta_squared_ideal = 1 - mach**2
        beta = (
            np.softmax(beta_squared_ideal, -beta_squared_ideal, softness=0.5) / _BETA_SQUARED_AT_MACH_0
        ) ** 0.5
        high = np.blend((mach - 1) / 0.1, 1, 0.5)
        weight = ((50 * (mach - mach_buffet)).tanh() + 1) * 0.5
        buffet_factor = weight * high + (1 - weight)
        cla_supersonic_ratio_factor = np.blend((mach - 1) / 0.1, 4 / (2 * onp.pi), 1)
        CL = CL * buffet_factor * (cla_supersonic_ratio_factor / beta * chord)
        return (CL.value, CL.d1, CL.d2, CL.d3)[: order + 1]

    @renamed_arguments
    @_takes_batches
    def get_aero_from_neuralfoil(
        self,
        *,
        alpha_deg: Vectorizable,
        Re: Vectorizable,
        mach: Vectorizable = 0.0,
        n_crit: Vectorizable = 9.0,
        xtr_upper: Vectorizable = 1.0,
        xtr_lower: Vectorizable = 1.0,
        model_size: ModelSize = "medium",
        control_surfaces: list["ControlSurface"] | None = None,
        include_360_deg_effects: bool = True,
    ) -> dict[str, Vectorizable]:
        """
        Compute this airfoil's aerodynamics at given operating conditions using NeuralFoil.

        Parameters
        ----------
        alpha_deg : Vectorizable
            Angle of attack [degrees].
        Re : Vectorizable
            Reynolds number [dimensionless].
        mach : Vectorizable
            Mach number [dimensionless]. "CL", "CM" and "Cpmin" follow the Prandtl-Glauert rule, softened
            towards Mach 1, where the exact rule gives infinite values: at Mach 0.5, they are 1.142 times
            their values at Mach 0 (exact rule: 1.155).
        n_crit : Vectorizable
            Critical amplification factor for boundary-layer transition (e^N method); see
            `Airfoil.get_aero_from_neuralfoil()` for what measurements show.
        xtr_upper : Vectorizable
            Forced transition location on the upper surface, as a fraction of chord (x/c).
        xtr_lower : Vectorizable
            Forced transition location on the lower surface, as a fraction of chord (x/c).
        model_size : str
            The size of the NeuralFoil model to use: "xsmall", "small", "medium", "large", or
            "xlarge". Larger models are slower and more accurate: the mean difference in drag from
            XFoil is 3.9%, 2.3%, 1.6%, 1.1% and 0.9%, at angles of attack from -4 to 12 degrees.
            If an optimization at Reynolds numbers below about 200,000 takes many steps, or ends in
            different designs from different initial guesses, solve it with a smaller model first, and
            start the larger one from that solution. Below a Reynolds number of about 50,000, take
            "small" for that: the lift slopes of "xsmall" are far off there (12% at 30,000).
        control_surfaces : list["ControlSurface"] | None
            Control surfaces to apply to the airfoil before analysis. They bend the camber line of
            the airfoil at the hinge, without a gap. All coefficients still refer to the chord
            length and the quarter-chord point of the undeflected airfoil. Results are good up to
            about 30 degrees of deflection; beyond, look at "analysis_confidence".
        include_360_deg_effects : bool
            Whether to blend in post-stall (360-degree) aerodynamic effects. Past about 20 degrees either way, the
            results blend into those of `airfoil_coefficients_post_stall()`: the same for every airfoil, with a moment
            coefficient of 0.

        Returns
        -------
        dict[str, Vectorizable]
            A dictionary of aerodynamic outputs (e.g., "CL", "CD", "CM", "Cpmin", ...): floats if
            all inputs are scalars, and arrays otherwise. "CD" includes the wave drag, "CD_wave".
            "mach_crit" is the Mach number where the flow first becomes sonic, and "mach_dd" is the
            one where drag diverges (dCD/dM = 0.1). At lift coefficients above about 0.5, "mach_dd"
            can be too high by almost 0.1 (measured on the SC1095 airfoil).
            The boundary layer comes as flat keys `f"{side}_bl_{quantity}_{i}"`, for the sides "upper" and "lower",
            the quantities "theta", "H" and "ue/vinf", and the 32 stations i = 0 to 31 along the chord at
            `neuralfoil.bl_x_points`, such as "upper_bl_ue/vinf_7". These keys stay in all 5.x releases, and more keys
            may appear. An override of this method in a subclass, which the 3D analyses call for its sections, must
            return at least "CL", "CD" and "CM", and may return "CD_wave" (else 0) and "analysis_confidence" (else 1):
            each a number, or an array with a value for each operating point.
        """
        ### Validate inputs
        if (np.length(self.lower_weights) != 8) or (np.length(self.upper_weights) != 8):
            raise NotImplementedError(
                "NeuralFoil is only trained to handle exactly 8 CST coefficients per side."
            )

        if self.N1 != 0.5 or self.N2 != 1.0:
            raise NotImplementedError(
                "NeuralFoil is only trained to handle airfoils with N1 = 0.5 and N2 = 1.0."
            )
        self._check_sides(along=(alpha_deg, Re, mach))

        ### Set up inputs
        given = (alpha_deg, Re, mach)  # As you gave them, for `OptiSol.validity_report()`
        alpha, Re, mach, n_crit, xtr_upper, xtr_lower = (
            _as_vectors(  # `alpha` in degrees
                alpha_deg, Re, mach, n_crit, xtr_upper, xtr_lower
            )
        )

        if control_surfaces is None:
            control_surfaces = []

        ##### Deflect the control surfaces, by bending the camber line of the airfoil
        # The deflected airfoil has a new chord line, from its new leading edge to its new trailing edge. The analysis
        # is done relative to that, and the results are converted back at the end.
        geometric_alpha = alpha

        dx_chord, dy_chord, dx_LE, dy_LE, camber_weights = _deflect(control_surfaces)
        chord = (dx_chord**2 + dy_chord**2) ** 0.5
        alpha = alpha + np.arctan2d(dy_chord, dx_chord)
        alpha = np.mod(alpha + 180, 360) - 180  # Enforce periodicity of alpha
        Re = Re * chord

        ##### Use NeuralFoil to evaluate the incompressible aerodynamics of the airfoil
        # The transonic model below needs the pressures along the airfoil, but these take NeuralFoil up to as long as all
        # else. So, leave them out if only the forces are needed, at Mach numbers that are known to be low.
        include_boundary_layer = (
            not self._only_forces
            or np.is_symbolic(mach)
            or not np.max(mach) <= _MAX_MACH_WITHOUT_TRANSONIC_EFFECTS  # Also for NaN
        )

        inputs = [
            *(self.upper_weights[i] for i in range(8)),
            *(self.lower_weights[i] for i in range(8)),
            *(self.leading_edge_weight, self.TE_thickness),
            *(alpha, Re, n_crit, xtr_upper, xtr_lower),
            *camber_weights,
        ]
        # NeuralFoil as one block of the optimization, which loads CasADi. It also knows the derivatives of numbers.
        library = np.library_of(inputs)
        use_fast = library in ("unsolved", "dual") and _runs_block_steps()
        if library == "unsolved" and not use_fast:
            _warn_of_neuralfoil_without_block()
        if use_fast:
            from aerosandbox.geometry.airfoil._neuralfoil_block import (
                evaluate_neuralfoil_fast,
            )
        nf_aero = {}
        if not (use_fast and self._only_forces):
            nf_aero = _evaluate_neuralfoil(
                inputs, model_size, include_boundary_layer, not use_fast
            )
        if use_fast:  # The same results, except for the boundary layer. (Unused parts of a graph cost no time.)
            if self._blend is None:
                nf_aero |= evaluate_neuralfoil_fast(inputs, model_size, pressures=include_boundary_layer)
            else:
                fraction, start, change = self._blend
                nf_aero |= evaluate_neuralfoil_fast(
                    [*start, *inputs[18:]], model_size, fraction, change, include_boundary_layer
                )

        if library == "unsolved":  # For `OptiSol.validity_report()`
            _declare_neuralfoil(nf_aero, self, *given)

        CL = nf_aero["CL"]
        CD = nf_aero["CD"]
        CM = nf_aero["CM"]
        Top_Xtr = nf_aero["Top_Xtr"]
        Bot_Xtr = nf_aero["Bot_Xtr"]
        # No suction means no transonic effects
        Cpmin_0 = nf_aero["Cpmin"] if include_boundary_layer else 0.0
        Cp_crest_0 = nf_aero["Cp_crest"] if include_boundary_layer else 0.0
        sin_alpha = np.sind(alpha)

        ##### Extend aerodynamic data to 360 degrees (post-stall) using wind tunnel behavior here.
        if include_360_deg_effects:
            from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
                airfoil_coefficients_post_stall,
            )

            CL_if_separated, CD_if_separated, CM_if_separated = (
                airfoil_coefficients_post_stall(airfoil=self, alpha_deg=alpha)
            )
            import aerosandbox.library.aerodynamics as lib_aero

            # These values are set relatively high because NeuralFoil extrapolates quite well past stall
            alpha_stall_positive = 20
            alpha_stall_negative = -20

            # This will be an input to a tanh() sigmoid blend via asb.numpy.blend(), so a value of 1 means the flow is
            # ~90% separated, and a value of -1 means the flow is ~90% attached.
            is_separated = (
                np.softmax(alpha - alpha_stall_positive, alpha_stall_negative - alpha)
                / 3
            )

            CL = np.blend(is_separated, CL_if_separated, CL)
            CD = np.exp(
                np.blend(
                    is_separated,
                    np.log(
                        CD_if_separated
                        + lib_aero.Cf_flat_plate(Re_L=Re, method="turbulent")
                    ),
                    np.log(CD),
                )
            )
            CM = np.blend(is_separated, CM_if_separated, CM)
            """

            Separated Cpmin_0 model is a very rough fit to Figure 3 of:

            Shademan & Naghib-Lahouti, "Effects of aspect ratio and inclination angle on aerodynamic loads of a flat 
            plate", Advances in Aerodynamics. 
            https://www.researchgate.net/publication/342316140_Effects_of_aspect_ratio_and_inclination_angle_on_aerodynamic_loads_of_a_flat_plate

            """
            Cp_if_separated = -1 - 0.5 * sin_alpha**2
            Cpmin_0 = np.blend(is_separated, Cp_if_separated, Cpmin_0)
            Cp_crest_0 = np.blend(is_separated, Cp_if_separated, Cp_crest_0)

        ###### Add compressibility effects

        ### Step 1: compute the critical Mach number and the drag-divergence Mach number
        """
        Below is a function that computes the Mach number at which the flow becomes sonic at a point, from the
        incompressible Cp there.

        It combines a compressibility correction for Cp with the Cp_sonic relation. When the corrected Cp equals 
        Cp_sonic, we have reached the critical Mach number. The correction was meant to be Laitone's rule, but has
        1 + beta in place of beta in its denominator. This makes the result agree with the Karman-Tsien rule to within
        0.002 in Mach number, which is closer to experiments than Laitone's rule.

        This approach does not admit explicit solution for the Cp0 -> M_crit relation, so we instead regress a 
        relationship out using symbolic regression. In effect, this is a curve fit to synthetic data.

        See fits at: /AeroSandbox/studies/MachFitting/CriticalMach/
        """

        def get_sonic_mach(Cp_0: Vectorizable) -> Vectorizable:
            return (
                1.011571026701678
                - Cp_0
                + 0.6582431351007195 * (-Cp_0) ** 0.6724789439840343
            ) ** -0.5504677038358711

        Cpmin_0 = np.softmin(Cpmin_0, 0, softness=0.001)
        Cp_crest_0 = np.softmin(Cp_crest_0, 0, softness=0.001)

        mach_crit = get_sonic_mach(Cpmin_0)

        """
        Drag diverges when the flow at the crest becomes sonic, since only then does the supersonic region reach surfaces 
        that face aft, where its suction is drag. A suction peak ahead of the crest can go supersonic long before that,
        without much drag. See:

            * Nitzberg & Crandall, "A Study of Flow Changes Associated with Airfoil Section Drag Rise at Supercritical 
              Speeds", NACA TN 1813, 1949.

        The increment of 0.05 is the mean for the NACA 0012 (Noonan & Bingham, NASA TP-1701, 1980, Figure 11) and the
        NASA SC(2) supercritical airfoils (Harris, NASA TP-2969, 1990, Figure 29). Here, drag divergence means that 
        dCD/dM = 0.1.
        """
        mach_dd_crest = get_sonic_mach(Cp_crest_0) + 0.05

        """
        Very strong suction peaks are limited by the vacuum instead: the pressure on an airfoil hardly falls below 
        Cp * M^2 = -1, or 70% of a vacuum, at which point the flow separates. See:

            * Mayer, "A Limit Pressure Coefficient and an Estimation of Limit Forces on Airfoils at Supersonic Speeds", 
              NACA RM L8F23, 1948.
            * Smith, "High-Lift Aerodynamics", Journal of Aircraft, Vol. 12, No. 6, 1975.

        With the Prandtl-Glauert rule for Cp, the Mach number where this happens has the explicit solution here.
        """
        mach_vacuum = (2 / (1 + (1 + 4 * Cpmin_0**2) ** 0.5)) ** 0.5

        mach_dd = np.softmin(mach_dd_crest, mach_vacuum, softness=0.02)

        # The Mach number where wave drag begins, such that dCD/dM = 0.1 at `mach_dd` with Lock's fourth-power law. From
        # W.H. Mason's Korn Equation.
        mach_drag_rise = mach_dd - (0.1 / 320) ** (1 / 3)

        # The Mach number where the flow separates and lift drops, either due to shocks (buffet), or due to a suction peak
        # that reaches the vacuum limit (leading-edge stall). The latter matters below a Mach number of about 0.5; in
        # transonic flow, a strong suction peak does not separate the flow by itself, so the factor raises that limit.
        # Both are fitted to the lift of the NACA 0012 at Mach 0.35 to 0.8 (Harris, NASA TM-81927, 1981, Figure 6).
        mach_buffet = np.softmin(
            mach_dd + 0.10, mach_vacuum * (1 + mach_vacuum**4), softness=0.02
        )

        ### Step 2: adjust CL, CD, CM, Cpmin by compressibility effects
        beta_squared_ideal = 1 - mach**2
        beta = (
            np.softmax(beta_squared_ideal, -beta_squared_ideal, softness=0.5)
            / _BETA_SQUARED_AT_MACH_0  # Makes beta = 1 at Mach 0
        ) ** 0.5

        CL = CL / beta
        # CD = CD / beta
        CM = CM / beta

        # Prandtl-Glauert
        Cpmin = Cpmin_0 / beta

        # Karman-Tsien
        # Cpmin = Cpmin_0 / (
        #     beta
        #     + mach ** 2 / (1 + beta) * (Cpmin_0 / 2)
        # )

        # Laitone's rule
        # Cpmin = Cpmin_0 / (
        #         beta
        #         + (mach ** 2) * (1 + (gamma - 1) / 2 * mach ** 2) / (1 + beta) * (Cpmin_0 / 2)
        # )

        ### Step 3: modify CL based on buffet and supersonic considerations
        # Accounts approximately for the lift drop due to buffet.
        buffet_factor = np.blend(
            50 * (mach - mach_buffet),
            np.blend((mach - 1) / 0.1, 1, 0.5),
            1,
        )

        # Accounts for the fact that theoretical CL_alpha goes from 2 * pi (subsonic) to 4 (supersonic),
        # following linearized supersonic flow on a thin airfoil.
        cla_supersonic_ratio_factor = np.blend(
            (mach - 1) / 0.1,
            4 / (2 * np.pi),
            1,
        )
        CL = CL * buffet_factor * cla_supersonic_ratio_factor

        # Step 4: Account for wave drag. The thickness sets it from drag divergence on only, so it is not needed where
        # every Mach number is below that: then, for numbers, also with their derivatives, `np.where()` never takes it.
        is_below_dd = np.library_of([mach, mach_dd]) in (None, "dual") and onp.all(
            np.get_value(mach) < np.get_value(mach_dd)
        )
        t_over_c = 0.0 if is_below_dd else self.max_thickness()

        CD_wave = np.where(
            mach < mach_drag_rise,
            0,
            np.where(
                mach < mach_dd,
                80 * (mach - mach_drag_rise) ** 4,
                np.where(
                    mach < 1.1,
                    cosine_hermite_patch(
                        mach,
                        x_a=mach_dd,
                        x_b=1.1,
                        f_a=80 * (0.1 / 320) ** (4 / 3),
                        f_b=0.8 * t_over_c,
                        dfdx_a=0.1,
                        dfdx_b=-0.8 * t_over_c * 8,
                    ),
                    np.blend(
                        8 * 2 * (mach - 1.1) / (1.2 - 0.8),
                        0.8 * 0.8 * t_over_c,
                        1.2 * 0.8 * t_over_c,
                    ),
                ),
            ),
        )

        # Add the wave drag due to lift of linearized supersonic flow, CL * alpha = CL^2 / CL_alpha. (Post-stall drag
        # includes the drag due to lift already.)
        CL_alpha_supersonic = 4 / beta
        CD_wave = CD_wave + np.blend(
            (mach - 1.1) / 0.1,
            CL**2
            / CL_alpha_supersonic
            * (np.blend(is_separated, 0, 1) if include_360_deg_effects else 1),
            0,
        )

        CD = CD + CD_wave

        # Step 5: If beyond buffet or if separated, move the airfoil aerodynamic center back to x/c = 0.5 (Mach tuck)
        has_aerodynamic_center_shift = (mach - (mach_buffet + 0.02)) / 0.06

        if include_360_deg_effects:
            has_aerodynamic_center_shift = np.softmax(
                is_separated, has_aerodynamic_center_shift, softness=0.1
            )

        CM = CM + np.blend(
            has_aerodynamic_center_shift,
            -0.25 * np.cosd(alpha) * CL - 0.25 * sin_alpha * CD,
            0,
        )

        ##### Convert to the chord length and the moment reference point (0.25, 0) of the undeflected airfoil
        if len(control_surfaces) > 0:
            x = dx_LE + 0.25 * dx_chord - 0.25
            y = dy_LE - 0.25 * dy_chord
            CN = CL * np.cosd(geometric_alpha) + CD * np.sind(geometric_alpha)
            CA = CD * np.cosd(geometric_alpha) - CL * np.sind(geometric_alpha)
            CM = CM * chord**2 + (CA * y - CN * x) * chord
            CL = CL * chord
            CD = CD * chord
            CD_wave = CD_wave * chord

        aero = {
            "analysis_confidence": nf_aero["analysis_confidence"],
            "CL": CL,
            "CD": CD,
            "CM": CM,
            "CD_wave": CD_wave,  # Included in "CD"
        }
        if self._only_forces:
            return _Results(_float_results(aero))

        if include_360_deg_effects:  # Transition after stall, left out above when only the forces are returned
            tanh_of_sin = np.tanh(10 * sin_alpha)
            Top_Xtr = np.blend(is_separated, 0.5 - 0.5 * tanh_of_sin, Top_Xtr)
            Bot_Xtr = np.blend(is_separated, 0.5 + 0.5 * tanh_of_sin, Bot_Xtr)
        aero |= {
            "Cpmin": Cpmin,
            "Top_Xtr": Top_Xtr,
            "Bot_Xtr": Bot_Xtr,
            "mach_crit": mach_crit,
            "mach_dd": mach_dd,
            "Cpmin_0": Cpmin_0,
        }
        for side in ("upper", "lower"):
            for name, key in (
                ("theta", "theta"),
                ("H", "H"),
                ("ue/vinf", "ue_over_vinf"),
            ):
                profile = _split_stations(nf_aero["boundary_layer"][side][key])
                aero |= {
                    f"{side}_bl_{name}_{i}": value for i, value in enumerate(profile)
                }
        return _Results(_float_results(aero))

    def upper_coordinates(
        self,
        x_over_c: Vectorizable = np.linspace(1, 0, 101),
    ) -> np.ndarray:
        """
        Return an Nx2 ndarray of [x, y] coordinates on the upper surface of the airfoil.

        Coordinates are computed analytically from the Kulfan parameters, at the given x/c
        locations.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations at which to compute the upper-surface coordinates.

        Returns
        -------
        np.ndarray
            An Nx2 ndarray of [x, y] coordinates: for an array of x/c, of shape `x_over_c.shape + (2,)`.
        """
        return self._side_coordinates(x_over_c, self.upper_weights, 1)

    def lower_coordinates(
        self,
        x_over_c: Vectorizable = np.linspace(0, 1, 101),
    ) -> np.ndarray:
        """
        Return an Nx2 ndarray of [x, y] coordinates on the lower surface of the airfoil.

        Coordinates are computed analytically from the Kulfan parameters, at the given x/c
        locations.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations at which to compute the lower-surface coordinates.

        Returns
        -------
        np.ndarray
            An Nx2 ndarray of [x, y] coordinates: for an array of x/c, of shape `x_over_c.shape + (2,)`.
        """
        return self._side_coordinates(x_over_c, self.lower_weights, -1)

    def _side_coordinates(self, x_over_c: Vectorizable, weights: Vectorizable, sign: int) -> np.ndarray:
        """
        The [x, y] coordinates of a side at these x/c, with [x, y] along the last axis: of shape `x_over_c.shape + (2,)`,
        and (1, 2) for a number.
        """
        from scipy.special import comb

        x = np.array(x_over_c)
        x = np.reshape(x, np.shape(x) or (1,))
        n = np.length(weights)  # One more than the order of the Bernstein polynomials
        i = np.reshape(np.arange(n), (n,) + (1,) * np.ndim(x))
        S_matrix = comb(n - 1, i) * x**i * (1 - x) ** (n - 1 - i)  # Bernstein polynomial coefficients * weight matrix
        if np.library_of(weights) == "unsolved":  # In an optimization: one product of matrices, fast to differentiate
            S_x = np.reshape(np.reshape(weights, (1, n)) @ np.reshape(S_matrix, (n, -1)), np.shape(x))
        else:  # As 4.x, to the last bit
            S_x = np.sum(np.reshape(weights, np.shape(i)) * S_matrix, axis=0)
        y = x**self.N1 * (1 - x) ** self.N2 * S_x
        y = y + sign * x * self.TE_thickness / 2
        y = y + self.leading_edge_weight * x * (1 - x) ** (n + 0.5)
        return np.stack((x, y), axis=-1)

    def local_camber(
        self,
        x_over_c: Vectorizable = np.linspace(0, 1, 101),
    ) -> Vectorizable:
        """
        Return the local camber of the airfoil at a given point or points.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations to calculate the camber at.

        Returns
        -------
        Vectorizable
            Local camber of the airfoil (y/c).
        """
        upper = self.upper_coordinates(x_over_c=x_over_c)
        lower = self.lower_coordinates(x_over_c=x_over_c)

        if np.ndim(x_over_c) == 0:  # Also a 0-d array, as `Airfoil.local_camber()`
            return (upper[0, 1] + lower[0, 1]) / 2
        else:
            return (upper[..., 1] + lower[..., 1]) / 2

    def local_thickness(
        self,
        x_over_c: Vectorizable = np.linspace(0, 1, 101),
    ) -> Vectorizable:
        """
        Return the local thickness of the airfoil at a given point or points.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations to calculate the thickness at.

        Returns
        -------
        Vectorizable
            Local thickness of the airfoil (y/c).

        To keep the sides from crossing in an optimization, use `sides_apart()`: `local_thickness() > 0` can't see
        crossings close to the edges.
        """
        upper = self.upper_coordinates(x_over_c=x_over_c)
        lower = self.lower_coordinates(x_over_c=x_over_c)

        if np.ndim(x_over_c) == 0:  # Also a 0-d array, as `Airfoil.local_thickness()`
            return upper[0, 1] - lower[0, 1]
        else:
            return upper[..., 1] - lower[..., 1]

    def sides_apart(self) -> Vectorizable:
        """
        Return 101 values that are all positive when the upper side is above the lower one: in an optimization,
        `opti.subject_to(airfoil.sides_apart() > 0)`. A `TE_thickness` that is a variable needs its own bound `>= 0`.

        The first 99 are the local thickness at x/c = 0.01, 0.02, ..., 0.99. Toward the edges, the thickness goes to 0
        whatever its sign, so these can't see a crossing within 1% of the chord from either edge, and optimizers find
        them there. The last two are the leading terms of the thickness near each edge, which keep its sign right
        there:

        - Near the leading edge, the thickness is about `x ** N1 * (upper_weights[0] - lower_weights[0])`; the last but
          one value is this difference of the first weights.
        - Near the trailing edge, it is about `x * TE_thickness + (1 - x) ** N2 * (upper_weights[-1] -
          lower_weights[-1])`; the last value is this at x/c = 0.99, over `0.01 ** N2`. For a sharp trailing edge, it
          is the difference of the last weights; a thick one may have the lower weight larger, as some real airfoils
          do. For `N2 >= 1` (the default is 1), this leading term is concave toward the edge where the difference is
          negative, so a trailing edge that is positive at x/c = 0.99 and at its edge can't cross in between.

        Between the 99 points, the sides could still cross, but with both edges kept, only by tiny amounts (under 1e-7
        of the chord in the tutorial's optimizations).
        """
        upper, lower = self.upper_weights, self.lower_weights
        TE_factor = 0.99 / 0.01**self.N2
        edges = [upper[0] - lower[0], upper[-1] - lower[-1] + TE_factor * self.TE_thickness]
        return np.concatenate([self.local_thickness(np.linspace(0.01, 0.99, 99)), np.stack(edges)])

    def _shape_arrays(self) -> list:
        """The upper and lower weights (each as one array), the leading-edge weight and the trailing-edge thickness."""
        return [
            *(np.stack([w[i] for i in range(len(w))]) if isinstance(w, (list, tuple)) else w
              for w in (self.upper_weights, self.lower_weights)),
            self.leading_edge_weight,
            self.TE_thickness,
        ]

    def _check_sides(self, along: tuple) -> None:
        """
        Warn if the sides cross (`_crossing_of_airfoil()`), by `np._dispatch.check_at_solution()`: with numbers at once, in
        an `Opti` at its solution. `along` are the other inputs of the analysis: if they are unknowns of an `Opti` and the
        shape has values, it keeps the finding for `validity_report()`. For a coordinate airfoil, whose
        `get_aero_from_neuralfoil()` analyzes this, its Kulfan fit, the warning names the coordinates, whose own crossing
        counts too (`_coordinates_cross()`). An
        analysis of a wing checks its cross-sections itself, in one warning for the wing, so its stack of them does
        nothing here.
        """
        given = _given.get()
        airfoil = self if given is None else given[0]
        of_coordinates = None if airfoil is self else _coordinates_cross(airfoil)
        cure = _cure_of(airfoil, self)
        check = functools.partial(_crossing_of_airfoil, airfoil.name, self.N1, self.N2, cure, of_coordinates)
        check_at_solution(check, *self._shape_arrays(), along=along)

    def slope(self, x_over_c: Vectorizable, side: Literal["upper", "lower"]) -> Vectorizable:
        """
        Return the slope dy/dx of a side of the airfoil, exactly, from the Kulfan parameters: with y up, positive where
        the side rises toward the trailing edge.

        It is smooth (C-infinity) for x/c between 0 and 1, and not defined at the edges themselves: give x/c inside, such
        as `np.linspace(0.01, 0.99, 99)`. At the nose, the slope grows without bound, as `1 / sqrt(x/c)` for the round
        nose of `N1 = 0.5`.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations, between 0 and 1.
        side : Literal["upper", "lower"]
            The side.

        Returns
        -------
        Vectorizable
            The slope dy/dx at each x/c.

        Examples
        --------
        >>> import aerosandbox as asb
        >>> airfoil = asb.KulfanAirfoil("naca0012")
        >>> bool(airfoil.slope(0.1, side="upper") > 0 > airfoil.slope(0.9, side="upper"))  # Up, then down again
        True
        """
        return self._derivatives(x_over_c, side)[0]

    def curvature(self, x_over_c: Vectorizable, side: Literal["upper", "lower"]) -> Vectorizable:
        """
        Return the second derivative d^2y/dx^2 of a side of the airfoil, exactly, from the Kulfan parameters: with y up,
        negative where the side bends down, positive where it bends up. It has the sign of the side's curvature, though
        not its size, which is `curvature / (1 + slope ** 2) ** 1.5`.

        So a convex airfoil, which bulges outward on both sides, has a negative curvature on its upper side and a
        positive one on its lower side. A lower side is concave (hollow) where its curvature is negative, and an upper
        side where its curvature is positive.

        It is smooth (C-infinity) for x/c between 0 and 1, and not defined at the edges themselves: give x/c inside, such
        as `np.linspace(0.01, 0.99, 99)`. Toward the nose, it grows without bound, as `(x/c) ** -1.5` for the round nose
        of `N1 = 0.5`.

        A covering film or shrink film bridges a hollow, so that the airfoil it flies is not the one designed. To keep
        the lower side convex in an optimization, constrain it at points: `opti.subject_to(airfoil.curvature(x,
        side="lower") >= 0)`, with x such as `np.linspace(0.01, 0.99, 99)`. Between two points, the side can still be
        hollow, by a little: in the six-point optimization of the airfoil guide, 99 points left a hollow 1e-8 of the
        chord deep, and 25 points one of 4e-6. Choose the points closer where the curvature changes fast, and check the
        solution with many more points, or on a wing with `mfg.check()`, which gives the depth of each hollow under the
        film.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations, between 0 and 1.
        side : Literal["upper", "lower"]
            The side.

        Returns
        -------
        Vectorizable
            The second derivative d^2y/dx^2 at each x/c [1/chord].

        Examples
        --------
        >>> import aerosandbox as asb
        >>> import aerosandbox.numpy as np
        >>> x = np.linspace(0.01, 0.99, 99)
        >>> convex = asb.KulfanAirfoil("naca0012")
        >>> bool(np.all(convex.curvature(x, side="upper") < 0) and np.all(convex.curvature(x, side="lower") > 0))
        True
        >>> aft_loaded = asb.KulfanAirfoil("e387")  # Its lower side is hollow toward the trailing edge
        >>> bool(np.any(aft_loaded.curvature(x, side="lower") < 0))
        True
        """
        return self._derivatives(x_over_c, side)[1]

    def _derivatives(self, x_over_c: Vectorizable, side: Literal["upper", "lower"]) -> tuple:
        """`slope()` and `curvature()` of a side: the derivatives of each term of `_power_terms()`."""
        if side not in ("upper", "lower"):
            raise ValueError(f'`side` must be "upper" or "lower", not {side!r}.')
        c, a, b, constant_slope, powers = self._power_terms((1, 0) if side == "upper" else (0, 1), x_over_c)
        x = np.reshape(np.array(x_over_c), (-1, 1))
        first, second = _relative_derivatives(x, np.reshape(a, (1, -1)), np.reshape(b, (1, -1)))
        slope = (powers * first) @ c + constant_slope
        curvature = (powers * second) @ c
        if np.isscalar(x_over_c):
            return slope[0], curvature[0]
        shape = np.shape(x_over_c)  # Computed as one column of points
        return np.reshape(slope, shape), np.reshape(curvature, shape)

    def max_camber(self, x_over_c_sample: np.ndarray = np.linspace(0, 1, 101)) -> Scalar:
        """
        Return the maximum camber of the airfoil, as a fraction of chord.

        This is the crest of the smooth camber line, found by Newton steps from the highest sample; see
        `max_thickness()`. It is the largest camber, not a signed one: an airfoil with no positive camber, such as a
        symmetric one or one cambered downward, has a largest camber of 0, at its leading and trailing edges. So the
        value has a kink at zero camber (for camber s times a shape, the slope by s is the shape's crest above zero, 0
        below), and its second derivatives grow without bound near it. For an optimization near zero camber, constrain
        `local_camber(x)` at fixed points x instead.

        Parameters
        ----------
        x_over_c_sample : np.ndarray
            Where the camber line is sampled for the start of the Newton steps.

        Returns
        -------
        Scalar
            The maximum camber, as a fraction of chord.
        """
        return self._crest((0.5, 0.5), x_over_c_sample)

    def max_thickness(
        self, x_over_c_sample: np.ndarray = np.linspace(0, 1, 101)
    ) -> Scalar:
        """
        Return the maximum thickness of the airfoil, as a fraction of chord.

        This is the crest of the smooth thickness of the Kulfan parameters: two Newton steps on its slope, from the
        thickest sample, give it to machine precision, and one more gives it exact first and second derivatives, by the
        implicit function theorem. So its derivatives are continuous, also where the thickest sample moves from one point
        to the next, as they are not for the largest of the samples.

        Where two separate crests are equally high, the maximum has a kink, as the larger of two values has. With
        numbers, the samples choose the crest, so that it jumps there instead, by the error of the samples: 1.4e-5 of the
        chord for crests at 6% and 77% of the chord, of an airfoil 3.4% thick. In an optimization, the crest that is the
        highest at the initial guess is held, so that the maximum is smooth, and the `Opti` warns if the samples of
        another one are higher at the solution, where the objective or a constraint uses the maximum; else `sol()` of the
        maximum warns. (Arrays that JAX traces have no values: for them, the samples choose.)

        Parameters
        ----------
        x_over_c_sample : np.ndarray
            Where the thickness is sampled for the start of the Newton steps.

        Returns
        -------
        Scalar
            The maximum thickness, as a fraction of chord.
        """
        return self._crest((1, -1), x_over_c_sample)

    def _crest(self, factors: tuple, x_over_c_sample) -> Scalar:
        """
        Return the largest value of `factors[0] * upper + factors[1] * lower` surface: Newton steps from the largest sample
        to where its slope is zero. If that sample is the first or the last one, return it.

        For numbers, the results are kept for the next calls, by the values of the parameters and the samples.
        """
        inputs = [self.upper_weights, self.lower_weights, self.leading_edge_weight, self.TE_thickness, self.N1, self.N2]
        inputs.append(x_over_c_sample)
        if not np.is_number(inputs):
            return self._crest_steps(factors, x_over_c_sample)
        arrays = [onp.asarray(x, float) for x in inputs]
        key = (factors, *((a.shape, a.tobytes()) for a in arrays))
        value = _CRESTS.pop(key, None)
        if value is None:
            value = self._crest_steps(factors, x_over_c_sample)
        _CRESTS[key] = value
        if len(_CRESTS) > 256:
            _CRESTS.pop(next(iter(_CRESTS)), None)
        return np.copy(value)

    def _crest_steps(self, factors: tuple, x_over_c_sample) -> Scalar:
        """`_crest()`, computed."""
        c, a, b, constant_slope, powers = self._power_terms(factors, x_over_c_sample)
        x = np.reshape(np.array(x_over_c_sample), (-1,))
        values = powers @ c + constant_slope * x
        n = len(x)

        def decide(values):  # The samples of the highest crest: from the largest down to the lowest on each side
            if np.library_of(values) is not None:  # Traced by JAX, or bare symbols of CasADi: all of them
                return 0, n - 1
            v = onp.ravel(values)
            first = last = int(onp.argmax(v))
            while first > 0 and v[first - 1] <= v[first]:
                first -= 1
            while last < n - 1 and v[last + 1] <= v[last]:
                last += 1
            return first, last

        # Held in an optimization, so that the maximum does not jump to another crest where the samples of two are equal
        first, last = hold(
            decide,
            values,
            message="which crest of a Kulfan airfoil is the highest",
            same=lambda held, new, values: held[0] <= int(onp.argmax(values)) <= held[1],
            built_on_args=True,  # The maximum is of these samples
        )
        x, values = x[first : last + 1], values[first : last + 1]
        largest = np.max(values)
        is_largest = values == largest
        # The positions depend on the samples only; the steps take them to the crest, with continuous derivatives
        start = np.sum(np.where(is_largest, x, 0)) / np.sum(is_largest)
        ends = [values[i] < largest for i, end in ((0, first == 0), (-1, last == n - 1)) if end]
        is_inside = ends[0] & ends[1] if len(ends) == 2 else ends[0] if ends else True
        x = np.where(is_inside, start, 0.5)
        low, high = x / 2, (1 + x) / 2  # Only to keep the steps inside the airfoil

        def slopes(x, c, constant_slope):
            terms = c * x**a * (1 - x) ** b
            first, second = _relative_derivatives(x, a, b)
            slope = terms @ first + constant_slope
            curvature = terms @ second
            # No step where the curve is not a crest: there, the slope is divided by an infinite curvature
            return slope, np.where(curvature < 0, curvature, -np.inf)

        # The crest, without derivatives, and then a step that gives it the derivatives by the implicit function theorem.
        # They are exact for the maximum, also the second ones, as its slope is zero there.
        fixed = np.stop_derivatives(c), np.stop_derivatives(constant_slope)
        for _ in range(2):
            slope, curvature = slopes(x, *fixed)
            x = np.fmin(np.fmax(x - slope / curvature, low), high)
        slope, curvature = slopes(x, c, constant_slope)
        x = x - slope / np.stop_derivatives(curvature)
        value = (x**a * (1 - x) ** b) @ c + constant_slope * x
        return np.where(is_inside, value, largest)

    def _power_terms(self, factors: tuple, x_over_c) -> tuple:
        """
        Write `factors[0] * upper + factors[1] * lower` surface as `sum(c * x^a * (1 - x)^b) + constant_slope * x`, for
        x = x/c: the class function times the Bernstein polynomials, Kulfan's leading-edge modification, and the
        trailing-edge thickness. Return c, a, b, constant_slope, and the matrix of `x^a * (1 - x)^b` at `x_over_c`.
        """
        sides = [(f, w) for f, w in zip(factors, (self.upper_weights, self.lower_weights)) if f != 0]
        orders = tuple(np.length(weights) - 1 for _, weights in sides)
        c = np.concatenate(
            [
                np.concatenate(
                    [
                        factor * _binomials(n) * weights,
                        [factor * self.leading_edge_weight],
                    ]
                )
                for (factor, weights), n in zip(sides, orders)
            ]
        )
        try:  # Plain numbers, almost always: the same for every airfoil of this kind
            a, b, powers = _powers(
                tuple(np.ravel(x_over_c).tolist()), orders, self.N1, self.N2
            )
        except (AttributeError, TypeError):
            a, b = _exponents(orders, self.N1, self.N2)
            x = np.reshape(np.array(x_over_c), (-1, 1))
            # The exponents a row: a vector of the 18 terms would go with a column of 18 x as an ambiguous pair, which
            # arrays of an optimization refuse
            powers = x ** np.reshape(a, (1, -1)) * (1 - x) ** np.reshape(b, (1, -1))
        return c, a, b, (factors[0] - factors[1]) * self.TE_thickness / 2, powers

    def LE_radius(self, softness: float | None = None, *, relative_softness: float | None = None):
        """
        Return the leading-edge radius of the airfoil, as a fraction of chord.

        Near the leading edge, a Kulfan (CST) shape is a parabola with a half-thickness of
        `w * sqrt(x)`, where `w` is the mean of the first upper and lower weights. Its radius of
        curvature at the tip is `w ** 2 / 2`.

        Parameters
        ----------
        softness : float | None
            Has no effect, and works until version 6: leave it out.
        relative_softness : float | None
            The name of `softness` before version 5: has no effect, and works until version 6: leave it out.
        """
        _warn_if_softness(softness)
        _warn_if_softness(relative_softness, "relative_softness")
        return ((self.upper_weights[0] - self.lower_weights[0]) / 2) ** 2 / 2

    def TE_angle_deg(self):
        """
        Return the trailing edge angle of the airfoil, in degrees: that between the tangents of the sides there.

        The class function's `(1 - x) ** N2` sets their slopes. With N2 = 1, each side ends at the slope of its last
        weight. With N2 < 1, the sides end vertical, as a round trailing edge does, so the angle is 180 degrees (if the
        last weights have the usual signs). With N2 > 1, they end along the chord, but for the trailing-edge thickness.
        """
        if self.N2 < 1:
            return np.degrees(np.arctan2(self.upper_weights[-1], 0) - np.arctan2(self.lower_weights[-1], 0))
        upper, lower = (self.upper_weights[-1], self.lower_weights[-1]) if self.N2 == 1 else (0, 0)
        return np.degrees(np.arctan(upper - self.TE_thickness / 2) - np.arctan(lower + self.TE_thickness / 2))

    def area(self):
        """
        Return the area of the airfoil, computed analytically from its Kulfan parameters.
        """

        def get_area_of_side(weights):
            from scipy.special import beta, comb

            N = np.length(weights) - 1
            i = np.arange(N + 1)
            area_of_each_mode = comb(N, i) * beta(self.N1 + i + 1, self.N2 + N - i + 1)
            return np.sum(area_of_each_mode * weights)

        return (
            get_area_of_side(self.upper_weights)
            - get_area_of_side(self.lower_weights)
            + (self.TE_thickness / 2)
        )

    def set_TE_thickness(
        self,
        thickness: Scalar = 0.0,
    ) -> "KulfanAirfoil":
        """
        Create a modified copy of the KulfanAirfoil that has a specified trailing-edge thickness.

        Note that the trailing-edge thickness is given nondimensionally (e.g., as a fraction of
        chord).

        Parameters
        ----------
        thickness : Scalar
            The target trailing-edge thickness, given nondimensionally (e.g., as a fraction of
            chord).

        Returns
        -------
        KulfanAirfoil
            The modified KulfanAirfoil.
        """
        return KulfanAirfoil(
            name=self.name,
            lower_weights=self.lower_weights,
            upper_weights=self.upper_weights,
            leading_edge_weight=self.leading_edge_weight,
            TE_thickness=thickness,
            N1=self.N1,
            N2=self.N2,
        ).copy()  # So that it shares no weights with this one

    def scale(
        self,
        scale_x: Scalar = 1.0,
        scale_y: Scalar = 1.0,
    ) -> "KulfanAirfoil":
        """
        Scale a KulfanAirfoil about the origin.

        Parameters
        ----------
        scale_x : Scalar
            Amount to scale in the x-direction. Note: not supported by KulfanAirfoil due to
            inherent limitations of the parameterization; only given here so that argument
            symmetry to Airfoil.scale() is retained. Raises a ValueError if modified, along with
            instructions to use `Airfoil` if needed.
        scale_y : Scalar
            Amount to scale in the y-direction. Scaling by a negative y-value will result in
            `lower_weights` and `upper_weights` being flipped as appropriate.

        Returns
        -------
        KulfanAirfoil
            A copy of the KulfanAirfoil with appropriate scaling applied.
        """
        _one_shape(scale_x=scale_x, scale_y=scale_y)
        if scale_x != 1:
            raise ValueError(
                "\n".join(
                    [
                        "Scaling a KulfanAirfoil in the x-direction is not supported due to inherent limitations of the",
                        "Kulfan parameterization. If you need to scale in the x-direction: "
                        "\t- Convert to an Airfoil first (`KulfanAirfoil.to_airfoil()`)"
                        "\t- Scale it (`Airfoil.scale()`)"
                        "\t- Convert back to a KulfanAirfoil (`Airfoil.to_kulfan_airfoil()`)",
                    ]
                )
            )

        is_flipped = np.less(scale_y, 0)
        lower_weights = np.where(is_flipped, self.upper_weights, self.lower_weights)
        upper_weights = np.where(is_flipped, self.lower_weights, self.upper_weights)

        return KulfanAirfoil(
            name=self.name,
            lower_weights=lower_weights * scale_y,
            upper_weights=upper_weights * scale_y,
            leading_edge_weight=self.leading_edge_weight * scale_y,
            TE_thickness=self.TE_thickness * np.where(is_flipped, -1, 1) * scale_y,
            N1=self.N1,
            N2=self.N2,
        )

    def blend_with_another_airfoil(  # ty: ignore[incompatible-method-override]  # On purpose: blends parameters, so no `n_points_per_side`
        self,
        airfoil: "KulfanAirfoil | Airfoil",
        blend_fraction: Scalar = 0.5,
    ) -> "KulfanAirfoil":
        """
        Blend this airfoil with another airfoil, by blending their Kulfan parameters.

        The result is a KulfanAirfoil whose parameters are linear in `blend_fraction`, for a number, an optimization
        variable, a tensor of PyTorch and an array of JAX alike, so all that is derived from it (coordinates, control
        surfaces, the trailing edge, NeuralFoil, wings) agrees.

        Parameters
        ----------
        airfoil : KulfanAirfoil | Airfoil
            The other airfoil to blend with. If this is a coordinate-parameterized Airfoil, it is first converted to a
            KulfanAirfoil with `to_kulfan_airfoil()`, whose shape sits in the axes of `normalize()`: a blend fraction
            of 1 gives that fit, turned against the Airfoil if its coordinates draw another chord line (0.18 degrees
            nose down for the NACA 4412: 2.1% less lift at 4 degrees). For a blend in the Airfoil's own axes, call
            `airfoil.blend_with_another_airfoil(self, 1 - blend_fraction)`.
        blend_fraction : Scalar
            The fraction of the other airfoil to use when blending. Defaults to 0.5 (50%).

        Returns
        -------
        KulfanAirfoil
            A new airfoil that is a blend of this airfoil and another one.
        """
        if not isinstance(airfoil, KulfanAirfoil):
            try:
                airfoil = airfoil.to_kulfan_airfoil()
            except AttributeError:
                raise TypeError(
                    "The `airfoil` argument should be either a `KulfanAirfoil` or an `Airfoil`.\n"
                    f'You gave an object of type "{type(airfoil)}".'
                )
        _one_shape(blend_fraction=blend_fraction)

        blend_fraction = np.adopt(blend_fraction)  # A tensor, as one with NumPy's arrays
        foil_a = self
        foil_b = airfoil
        a_fraction = 1 - blend_fraction
        b_fraction = blend_fraction

        ### Determine parameters for the blended airfoil
        name = _blend_name(self.name, airfoil.name, blend_fraction)

        blend = KulfanAirfoil(
            name=name,
            lower_weights=a_fraction * foil_a.lower_weights
            + b_fraction * foil_b.lower_weights,
            upper_weights=a_fraction * foil_a.upper_weights
            + b_fraction * foil_b.upper_weights,
            leading_edge_weight=a_fraction * foil_a.leading_edge_weight
            + b_fraction * foil_b.leading_edge_weight,
            TE_thickness=a_fraction * foil_a.TE_thickness
            + b_fraction * foil_b.TE_thickness,
            # Almost always, both are the same. Then, they stay numbers, also for a fraction of PyTorch or JAX. Otherwise,
            # the form a + f (b - a) is exact for fractions outside [0, 1] too, as on the curve of a smooth loft.
            N1=foil_a.N1
            if foil_a.N1 == foil_b.N1
            else foil_a.N1 + b_fraction * (foil_b.N1 - foil_a.N1),
            N2=foil_a.N2
            if foil_a.N2 == foil_b.N2
            else foil_a.N2 + b_fraction * (foil_b.N2 - foil_a.N2),
        )
        if np.library_of(blend_fraction) == "unsolved":  # NeuralFoil then differentiates by the fraction only
            blend._blend = _blend_lines(_get_line(foil_a), _get_line(foil_b), blend_fraction)
        return blend


class _VariableBlend(KulfanAirfoil):
    """
    A blend of two airfoils in their own axes: that of `Airfoil.blend_with_another_airfoil()` by a fraction that depends
    on optimization variables, and of the analyses between two cross-sections of a wing, by any fraction.

    Coordinates can't be variables, so this is a KulfanAirfoil. For analyses, it also keeps what the Kulfan parameters
    of the two airfoils leave out: the exact camber and thickness, and the angle of the chord line. Its aerodynamics are
    in the airfoils' own axes, as those of an `Airfoil` and of a blend by a number: its Kulfan shape sits in the blend of
    their normalized axes, turned by the blend of their turns, which `_normalize_to_kulfan_airfoil()` gives with the shape
    as it sits (`_BlendShape`), as the analyses take it.
    """

    get_aero_from_neuralfoil = Airfoil.get_aero_from_neuralfoil  # Of its shape as it sits, turned back

    _private_data = ("_airfoils", "_blend_fraction", "_blend")

    def __init__(self, a: Airfoil, b: Airfoil, blend_fraction: Scalar):
        self._airfoils = (a, b)
        self._blend_fraction = blend_fraction
        kulfan_a, kulfan_b = (
            airfoil._normalize_to_kulfan_airfoil()["airfoil"] for airfoil in (a, b)
        )
        self._blend = _blend_lines(_get_line(a), _get_line(b), blend_fraction)
        super().__init__(
            name=f"Blend of {a.name} and {b.name}",
            **{
                key: self._blend_values(getattr(kulfan_a, key), getattr(kulfan_b, key))
                for key in kulfan_a.kulfan_parameters
            },
            # Almost always, both are the same. Then, they must stay numbers.
            N1=kulfan_a.N1
            if kulfan_a.N1 == kulfan_b.N1
            else self._blend_values(kulfan_a.N1, kulfan_b.N1),
            N2=kulfan_a.N2
            if kulfan_a.N2 == kulfan_b.N2
            else self._blend_values(kulfan_a.N2, kulfan_b.N2),
        )

    def _blend_values(self, a, b):
        return a + self._blend_fraction * (b - a)

    def local_camber(self, x_over_c=np.linspace(0, 1, 101)):
        return self._blend_values(*(af.local_camber(x_over_c) for af in self._airfoils))

    def local_thickness(self, x_over_c=np.linspace(0, 1, 101)):
        return self._blend_values(
            *(af.local_thickness(x_over_c) for af in self._airfoils)
        )

    def max_camber(self, x_over_c_sample=np.linspace(0, 1, 101)):
        if self._is_one_kulfan_airfoil():
            return super().max_camber(x_over_c_sample)
        # Coordinates: piecewise linear
        return Airfoil.max_camber(self, x_over_c_sample)

    def max_thickness(self, x_over_c_sample=np.linspace(0, 1, 101)):
        if self._is_one_kulfan_airfoil():
            return super().max_thickness(x_over_c_sample)
        # Coordinates: piecewise linear
        return Airfoil.max_thickness(self, x_over_c_sample)

    def _is_one_kulfan_airfoil(self) -> bool:
        """Whether the blend is the KulfanAirfoil of the blended parameters: of two with the same exponents N1, N2."""
        a, b = self._airfoils
        is_kulfan = isinstance(a, KulfanAirfoil) and isinstance(b, KulfanAirfoil)
        return is_kulfan and a.N1 == b.N1 and a.N2 == b.N2

    def _get_lift_with_derivatives(
        self,
        alpha_deg: np.ndarray,
        Re: np.ndarray,
        mach: np.ndarray,
        model_size: ModelSize = "medium",
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
        control_surfaces: list | None = None,
        order: int = 2,
    ) -> tuple:
        """As `KulfanAirfoil._get_lift_with_derivatives()`, in the airfoils' own axes, as `get_aero_from_neuralfoil()`."""
        n = self._normalize_to_kulfan_airfoil()
        return n["airfoil"]._get_lift_with_derivatives(
            alpha_deg + n["rotation_angle_deg"], Re / n["scale_factor"], mach, model_size, n_crit, xtr_upper, xtr_lower,
            control_surfaces, order,
        )

    def _normalize_to_kulfan_airfoil(self) -> dict:
        a, b = (af._normalize_to_kulfan_airfoil() for af in self._airfoils)
        shape = object.__new__(_BlendShape)
        shape.__dict__.update(self.__dict__)
        return {
            key: shape if key == "airfoil" else self._blend_values(a[key], b[key])
            for key in a
        }


class _BlendShape(_VariableBlend):
    """
    The Kulfan shape of a `_VariableBlend` as it sits, in the blend of its airfoils' normalized axes: its normalized
    airfoil, whose aerodynamics are those of a `KulfanAirfoil`. All else is the blend's.
    """

    get_aero_from_neuralfoil = KulfanAirfoil.get_aero_from_neuralfoil
    _get_lift_with_derivatives = KulfanAirfoil._get_lift_with_derivatives
    _normalize_to_kulfan_airfoil = KulfanAirfoil._normalize_to_kulfan_airfoil


def _get_line(airfoil: Airfoil) -> tuple | None:
    """
    Return the Kulfan parameters of an airfoil as (fraction, start, change), see `KulfanAirfoil._blend`. A change of None
    means none. If they are not known as numbers, return None.
    """
    if getattr(airfoil, "_blend", None) is not None:
        return airfoil._blend
    kulfan = airfoil._normalize_to_kulfan_airfoil()["airfoil"]
    parameters = [
        *(kulfan.upper_weights[i] for i in range(8)),
        *(kulfan.lower_weights[i] for i in range(8)),
        kulfan.leading_edge_weight,
        kulfan.TE_thickness,
    ]
    if not np.is_number(parameters):
        return None
    return 0.0, [float(x) for x in parameters], None


def _blend_lines(a: tuple | None, b: tuple | None, fraction: Scalar) -> tuple | None:
    """
    Blend two airfoils, given by `_get_line()`, as (fraction, start, change). This works if both are on one line, such as
    the airfoils between two cross-sections, or if both are numbers. Otherwise, return None.
    """
    if a is None or b is None:
        return None
    if a[2] is None and b[2] is None:
        return fraction, a[1], [y - x for x, y in zip(a[1], b[1])]

    line = a if a[2] is not None else b
    _, start, change = line

    def place(other):
        """The fraction of another airfoil along this line, if it is on it."""
        other_fraction, other_start, other_change = other
        if other_change is not None:
            on_line = np.allclose(other_start, start) and np.allclose(
                other_change, change
            )
            return other_fraction if on_line else None
        for f in (0.0, 1.0):
            if np.allclose(other_start, [x + f * dx for x, dx in zip(start, change)]):
                return f
        return None

    fraction_a, fraction_b = place(a), place(b)
    if fraction_a is None or fraction_b is None:
        return None
    return fraction_a + fraction * (fraction_b - fraction_a), start, change
