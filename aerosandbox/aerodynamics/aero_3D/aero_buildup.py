import contextvars
import copy
import functools
from itertools import pairwise, product

import numpy as onp

from aerosandbox import ExplicitAnalysis
from aerosandbox._renamed import OldMember
from aerosandbox.common import _Default, _runs_on_batches, _are_known_to_be_equal, _vector_components
from aerosandbox.atmosphere import Atmosphere
from aerosandbox.common import AeroSandboxObject
from aerosandbox.modeling.validity import _asking_for
from aerosandbox.geometry import Airplane, ControlSurface, Wing, Fuselage, FuselageXSec
from aerosandbox.geometry._common import (
    fraction_between,
    nonzero,
    square_root,
    stack_attribute,
)
from aerosandbox.performance import OperatingPoint
import aerosandbox.library.aerodynamics as aero
import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import check_at_solution, decides_by_values, hold
from aerosandbox.numpy.typing import Array, ArrayLike, PointLike, Scalar
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
    critical_mach,
    jorgensen_eta,
    fuselage_base_drag_coefficient,
    fuselage_form_factor,
    munk_apparent_mass_factor,
)
from aerosandbox.geometry.airfoil.airfoil import ModelSize, _as_vectors
from aerosandbox.library.aerodynamics import transonic
import aerosandbox.library.aerodynamics as aerolib
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.softmax_scalefree import (
    softmax_scalefree,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import (
    WingStrips,
    _chord_axis,
    _two_halves,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.trefftz_wake import (
    _hat_weights,
    _hinge,
    _impossible_wakes,
    _node_widths,
    _soft_abs,
    _states,
    _touching,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import interpolation_matrix
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _check_section_model,
    _check_sections,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D._results import (
    _ComponentLoads,
    as_vectors,
    get_loads,
)
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _prepares_airplane,
    _StabilityDerivatives,
)
from dataclasses import dataclass, field
from types import SimpleNamespace
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast


def _take_control_surfaces(control_surfaces: list[ControlSurface], indices):
    """Select from control surfaces whose deflections and hinge points are arrays, with one value for each analysis."""
    return [
        ControlSurface(
            deflection_deg=surf.deflection_deg[indices],
            hinge_point=surf.hinge_point[indices],
            trailing_edge=surf.trailing_edge,
        )
        for surf in control_surfaces
    ]


def _analyze_airfoils(
    airfoils: _AirfoilStack,
    indices: np.ndarray,
    alpha_deg: np.ndarray,
    Re: np.ndarray,
    mach: np.ndarray,
    control_surfaces: list[ControlSurface],
    model_size: ModelSize,
    set_sizes: Sequence[int] = (),
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    Analyze many airfoils with NeuralFoil, each at its own operating point. `indices` selects them from the stack.
    `kwargs` are other arguments of `Airfoil.get_aero_from_neuralfoil()`, the same for all.

    `set_sizes`: the analyses are sets of these sizes, one after the other, in each of which an airfoil has each operating
    point once (such as the same operating points at several angles). An airfoil's own method gets each set in its own
    call, as it may take a value for each operating point in its arguments.

    NeuralFoil needs about 10 kB for each analysis, most of it for outputs that are not used here. So for NumPy arrays,
    this takes blocks of analyses that fit into the cache of a processor. CasADi gets one block, for a small graph.
    """
    if airfoils._own_aerodynamics and len(set_sizes) > 1:
        starts = [sum(set_sizes[:i]) for i in range(len(set_sizes))]
        parts = [
            _analyze_airfoils(
                airfoils,
                indices[start : start + size],
                alpha_deg[start : start + size],
                Re[start : start + size],
                mach[start : start + size],
                _take_control_surfaces(control_surfaces, slice(start, start + size)),
                model_size,
                **kwargs,
            )
            for start, size in zip(starts, set_sizes)
            if size > 0
        ]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    n = len(indices)
    is_symbolic = np.is_symbolic(
        [
            alpha_deg,
            Re,
            mach,
            airfoils._normalize_to_kulfan_airfoil(),
            airfoils._normalize_to_kulfan_airfoil()["airfoil"].kulfan_parameters,
            [surf.__dict__ for surf in control_surfaces],
            kwargs,
        ]
    )
    block_size = n if is_symbolic else 2000
    if airfoils._own_aerodynamics:
        # An airfoil's own method needs all operating points in one call. All airfoils have the same number of these.
        n_points = np.sum(indices == indices[0])
        block_size = int(np.ceil(block_size / n_points)) * n_points

    results = []
    for start in range(0, n, block_size):
        block = slice(start, start + block_size)
        aero = airfoils.take(indices[block]).get_aero_from_neuralfoil(
            alpha_deg=alpha_deg[block],
            Re=Re[block],
            mach=mach[block],
            control_surfaces=_take_control_surfaces(control_surfaces, block),
            model_size=model_size,
            **kwargs,
        )
        keys = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")
        results.append({key: aero[key] for key in keys})

    return {key: np.concatenate([r[key] for r in results]) for key in results[0]}


def _lowest_confidence(confidences: list[Scalar | Array]) -> Scalar | Array:
    """
    Return a smooth minimum of the confidences of the strips [-]: never above the lowest one, and at most 0.01 below.

    This is `-s * ln(sum_i exp(-c_i / s))`, with `s = 0.01 / ln(N)` for N strips, of which there are at least two.
    Unlike a minimum, it has no kink where another strip becomes the lowest, so an optimization can constrain it: a
    lower limit on it is one on each strip, too. The 0.01 is the 1% relative softness of `softmax_scalefree`, on the
    range of the confidence from 0 to 1.
    """
    return np.softmin(*confidences, softness=0.01 / np.log(len(confidences)))


def _stack_vector(vector) -> np.ndarray:
    """Turn an [x, y, z] list into an array of shape (n, 3). Each component is a number, or has n values."""
    return np.stack(np.broadcast_arrays(*[np.reshape(x, -1) for x in vector]), axis=1)


def _area_in_yz(wing: Wing) -> Scalar:
    """
    The area of a wing with its spans measured in the y-z plane (both halves of a symmetric one), from its cross-sections;
    for a wing that a frame turned, across its untwisted chord.
    """
    le = stack_attribute(wing.xsecs, "xyz_le")
    chords = stack_attribute(wing.xsecs, "chord")
    if wing._x_axis is None:
        spans = square_root((le[1:, 1] - le[:-1, 1]) ** 2 + (le[1:, 2] - le[:-1, 2]) ** 2)
    else:  # Across the chord of a wing that a frame turned
        spans = square_root(np.sum(wing._project_on_span_plane(le[1:] - le[:-1]) ** 2, axis=1))
    return np.sum(spans * (chords[1:] + chords[:-1]) / 2) * (2 if wing.symmetric else 1)


def _is_wing_on_both_sides(wing: Wing) -> Scalar:
    """
    How much a wing counts as one that spans both sides of the airplane, as a main wing or a horizontal tail, and not as a
    fin: 1 for a symmetric wing, 0 for a wing on one side. A wing given from tip to tip (`Wing._has_two_halves()`) gets
    (dy / l)^2, with (dy, dz) the line from tip to tip in the y-z plane and l its length: exactly 1 for a drawing whose
    halves mirror each other, and 0 for a fin that crosses the plane of symmetry, as `WingStrips` weighs its end plate.
    The rest counts as a fin (`_fins_on_fuselages`).
    """
    if wing.symmetric:
        return 1.0
    has_two_halves = _two_halves(wing)  # By its C-infinity weight, if it is not known to be 0 or 1
    if has_two_halves is False:
        return 0.0
    (_, y_a, z_a), (_, y_b, z_b) = (np.array(wing.xsecs[i].xyz_le) for i in (0, -1))
    weight = (y_b - y_a) ** 2 / nonzero((y_b - y_a) ** 2 + (z_b - z_a) ** 2)
    return weight if has_two_halves is True else has_two_halves * weight


def _may_be_on_both_sides(wing: Wing) -> bool:
    """Whether `_is_wing_on_both_sides` can be more than 0, from the structure of the wing only."""
    return wing.symmetric or wing._has_two_halves() is not False


def _wings_on_both_sides(wings: list[Wing]) -> tuple[Array, Scalar | Array]:
    """
    For wings that may be on both sides (`_may_be_on_both_sides`): the quarter chords of their roots, along each one's
    untwisted chord at the leading edge's height (one row of x, y, z each; the middle of a wing given from tip to tip),
    and how much each counts as one (`_is_wing_on_both_sides`), which is the number 1 if all are symmetric.
    """
    les, offsets = [], []
    for wing in wings:
        if wing.symmetric:
            le, chord = wing.xsecs[0].xyz_le, wing.xsecs[0].chord
        else:
            values = np.stack(
                [np.concatenate([np.array(xsec.xyz_le), np.reshape(xsec.chord, 1)]) for xsec in wing.xsecs]
            )
            root = wing._get_roots_and_tips(values)[0][0]
            le, chord = root[:3], root[3]
        les.append(le)
        offsets.append(_chord_axis(wing) * (0.25 * chord))
    roots = np.stack(les) + np.stack(offsets)
    if all(wing.symmetric for wing in wings):
        return roots, 1.0
    return roots, np.stack([_is_wing_on_both_sides(wing) * np.ones(()) for wing in wings])


def _quarter_chord_line(wing: Wing) -> SimpleNamespace:
    """
    The quarter-chord line of a wing, between its cross-sections along its untwisted chord, and its mirror image if it is
    symmetric, as the segments that `trefftz_wake._touching` reads (`left`, `right`, `chord` of each segment).
    """
    offset = _chord_axis(wing)
    points = np.stack([np.array(xsec.xyz_le) + offset * (0.25 * xsec.chord) for xsec in wing.xsecs])
    chords = np.stack([xsec.chord * np.ones(()) for xsec in wing.xsecs])
    left, right, chord = points[:-1], points[1:], (chords[:-1] + chords[1:]) / 2
    if wing.symmetric:
        mirror = np.array([1.0, -1.0, 1.0])
        left, right = np.concatenate([left, left * mirror], axis=0), np.concatenate([right, right * mirror], axis=0)
        chord = np.concatenate([chord, chord])
    return SimpleNamespace(left=left, right=right, chord=chord, is_bridge=0.0, bridge_row=None)


def _smoothstep(t: ArrayLike) -> Array:
    """0 below 0, 1 above 1, and a cubic in between, with zero slope at both ends (C1)."""
    t = np.clip(t, 0, 1)
    return t**2 * (3 - 2 * t)


def _helmbold(kappa: Array, a: Array) -> tuple[Array, Array]:
    """
    Helmbold's equation for a section of lift slope kappa 2 pi: the 3D factor h = sqrt(1 + (a kappa)^2) - a kappa, with
    a = 2 / (aspect ratio), and g = (1 - h) / kappa, the downwash per unit of the section's load, written without the
    division: a (1 - a kappa / (1 + sqrt(1 + (a kappa)^2))). For any real kappa and a, h > 0 and g is finite, bounded by
    0 and 2 a, and C-infinity: at kappa = 0, h = 1 (a section without a lift slope sheds no wake) and g = a.
    """
    root = np.sqrt(1 + (a * kappa) ** 2)
    return root - a * kappa, a * (1 - a * kappa / (1 + root))


def _ramp(x: ArrayLike, width: Scalar) -> Array:
    """max(x, 0), rounded within +-width by a quadratic, so that it is C1. ramp(x) - ramp(-x) = x."""
    t = np.clip(x, -width, width)
    return (t + width) ** 2 / (4 * width) + np.maximum(x - width, 0)


def _ramp_from_zero(x: ArrayLike, width: Scalar) -> Array:
    """
    max(x, 0), rounded within +-width so that it is C1, and exact at x = 0 as well as beyond +-width: (x + a) / 2, with
    a = |x| (2 t - t^2) and t = min(|x| / width, 1), a soft |x| that is 0 with a slope of 0 at 0, and |x| beyond the
    width. ramp(x) - ramp(-x) = x.
    """
    magnitude = np.abs(x)
    t = np.minimum(magnitude / width, 1)
    return (x + magnitude * (2 * t - t**2)) / 2


def _soft_clip(
    x: ArrayLike, low: Scalar, high: Scalar, width: Scalar = 0.05
) -> Array:
    """Clip x to [low, high], with quadratic corners of the given half-width, so that it is C1."""
    return high - _ramp(high - (low + _ramp(x - low, width)), width)


def _datcom_fin_charts(
    depth_over_span: ArrayLike,
    taper: ArrayLike,
    area_ratio_tail: ArrayLike,
    tail_height: ArrayLike,
    tail_station: ArrayLike,
) -> tuple[Array, Array, Array, Array]:
    """
    Smooth fits of the charts of the USAF DATCOM (1978), Fig. 5.3.1.1-22a to d, for a fin on a body, with the span and
    the area of the fin measured to the axis of the body.

    Parameters
    ----------
    depth_over_span : 2 r_1 / b_v, the depth of the body at the fin over the span of the fin: the inverse of the charts'
        b_v / (2 r_1), which is finite where the body ends in a point (r_1 = 0).
    taper : the taper ratio of the fin.
    area_ratio_tail : S_h / S_v, the area of a horizontal tail over that of the fin.
    tail_height : z_h / b_v, the height of the horizontal tail on the fin (0 on the axis of the body, 1 at the tip).
    tail_station : x / c_v, from the leading edge of the fin at the height of the tail to the tail's aerodynamic center.

    Returns
    -------
    (A_v(B) / A_v, K_H, A_v(HB) / A_v(B), k): the gain of the aspect ratio due to the body (Fig. 22a), the factor of the
    tail's effect (22c), the gain due to the horizontal tail (22b), and the empirical factor of the lift slope (22d). Fit
    to the digitized charts within 0.035 (22a at taper 0.6 or less), 0.04 (22a at taper 1, above b_v / 2 r_1 = 0.75),
    0.0075 (22c) and 0.0175 (22b), where the charts' own reading uncertainty is about 0.02.
    """
    u = depth_over_span

    def rational(a: float, b: float, c: float, d: float, e: float) -> Array:
        return 1 + (a * u + b * u**2) / (1 + c * u + d * u**2 + e * u**4)

    tapered = rational(-0.25931, 2.12009, -3.54379, 5.16095, 1.78623)
    straight = rational(-0.36865, 2.82585, -1.46629, 0.70814, 9.15638)
    blend = _soft_clip((taper - 0.6) / 0.4, 0, 1)  # The chart interpolates linearly in the taper ratio
    aspect_ratio_gain_body = tapered + blend * (straight - tapered)

    s = area_ratio_tail
    K_H = (1.3005 * s + 2.8939 * s**2) / (1 + 1.4012 * s + 2.1958 * s**2)

    # The chart is drawn for tail heights from 0 to 1, and stations from 0.5 to 0.8.
    z = _soft_clip(tail_height, 0, 1)
    xc = _soft_clip(tail_station, 0.5, 0.8) - 0.65
    aspect_ratio_gain_tail = (
        1.1769 - 0.8407 * z + 0.1063 * z**2 + 1.6119 * z**3 - 2.4219 * z**4 + 2.0687 * z**5
        + xc * (1 - z) * (0.8036 - 1.0192 * z + 1.0005 * z**2)
    )

    # Fig. 22d is piecewise linear, from 0.75 at 2 to 1 at 3.5; here with a smooth step, within 0.02 of it:
    # smoothstep((1 / u - 2) / 1.5), without dividing by u, which is 0 at a pointed tail. The maximum acts only where the
    # argument is above 1 on both of its sides (u < 1 / 3.5), where the step is 1 with all its derivatives.
    k = 0.75 + 0.25 * _smoothstep((1 - 2 * u) / (1.5 * np.maximum(u, 1 / 3.5)))
    return aspect_ratio_gain_body, K_H, aspect_ratio_gain_tail, k


def _evaluate_once(atmosphere: Atmosphere) -> Atmosphere:
    """Return an atmosphere that already knows what an analysis asks it for many times."""
    atmosphere = atmosphere.copy()
    for name in ("density", "dynamic_viscosity", "speed_of_sound"):
        value = getattr(atmosphere, name)()
        setattr(atmosphere, name, lambda value=value: value)
    return atmosphere


def _in_frame_order(airplane: Airplane) -> Airplane:
    """
    Return the airplane with each wing whose frames run against the order of its cross-sections
    (`Wing._is_turned_over()`) given in the other order (`Wing._reversed()`). Positive twist is nose-up whatever the order
    of a wing's cross-sections, so this is the same wing; the strips, the wake and the fins take a wing from its first
    cross-section to its last, and a symmetric wing from its root. So a wing gives the same results in either order,
    and a left panel is the left half of a symmetric wing.

    A symmetric wing whose given half lies on the left (`_given_on_left()`) is given by its right half first
    (`_other_half()`, the same wing), so that it comes from its root: else a V whose halves cross the plane of symmetry
    (dihedral past 90 degrees) would be reversed into a symmetric wing given from its tip, a jump at 90 degrees.
    """
    wings = [_other_half(wing) if _given_on_left(wing) else wing for wing in airplane.wings]
    turned_over = [wing._is_turned_over() for wing in wings]
    if not any(turned_over) and all(a is b for a, b in zip(wings, airplane.wings)):
        return airplane
    airplane = copy.copy(airplane)
    airplane.wings = [wing._reversed() if t else wing for wing, t in zip(wings, turned_over)]
    return airplane


def _has_steps(nodes: Array) -> bool:
    """
    Whether the nodes of an interpolation are not all in ascending order and apart: a step of the drawing, such as two
    cross-sections of a fuselage at one station, where what is interpolated jumps. From the values of the geometry: in
    an optimization, held from the initial guess (`np._dispatch.hold()`), as a wing's stepped chord is a fact of its
    drawing (`Wing._section_has_span()`). Without values (JAX's tracing, or a bare symbol of CasADi), no steps.
    """
    return hold(
        lambda d: np.library_of(d) is None and bool(onp.any(onp.asarray(d, dtype=float) <= 0)),
        nodes[1:] - nodes[:-1],
        message="whether two neighbouring cross-sections of a fuselage are at one station (a step)",
    )


def _along_stations(x: Array, nodes: Array) -> Array:
    """
    Matrix W with which W @ values interpolates through (nodes, values) at each x, keeping the value of the nearest end
    beyond them: as the quarter-chord line of a wing is interpolated, linearly with the kink at each node rounded
    (`_hat_weights` with `clamp`), so that it is C-infinity in x and in the nodes (Peter, 2026-12-27: no kinks) and exact
    at the nodes and in the middle half of equal intervals. Where the drawing has a step (`_has_steps()`), linearly
    (`interpolation_matrix`), as a wing's stepped chord is: what is interpolated jumps there anyway.
    """
    if _has_steps(nodes):
        return interpolation_matrix(x, nodes)
    return _hat_weights(x, nodes, clamp=True)


def _given_on_left(wing: Wing) -> bool:
    """Whether the given half of a symmetric wing lies on the left (its first and last cross-sections' y sum to less
    than 0), from the values of the geometry: in an optimization, held from the initial guess (`np._dispatch.hold()`),
    as `Wing._span_sign()` is. Both halves give the same wing, so the results are the same on either side. Without
    values (JAX's tracing, or a bare symbol of CasADi), the right half."""
    if not wing.symmetric:
        return False
    return hold(
        lambda y: np.library_of(y) is None and bool(y < 0),
        wing.xsecs[0].xyz_le[1] + wing.xsecs[-1].xyz_le[1],
        message=f"whether the symmetric wing '{wing.name}' is given by its left half",
    )


def _other_half(wing: Wing) -> Wing:
    """The same symmetric wing, given by its other half: the cross-sections mirrored in y, in the same order, with the
    deflections of control surfaces that are not symmetric negated (`wing_strips._mirror`)."""
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import _mirror

    new = wing.copy()
    for xsec in new.xsecs:
        xsec.xyz_le = xsec.xyz_le * np.array([1, -1, 1])
        xsec.control_surfaces = [_mirror(surface) for surface in xsec.control_surfaces]
    if new._x_axis is not None:
        new._x_axis = new._x_axis * np.array([1, -1, 1])
    given, new._span_sign_given = new._span_sign_given, None
    if given is not None:  # The mirror changes the sign of the wing's own sections; the given one changes with it
        own = copy.copy(wing)
        own._span_sign_given = None
        new._span_sign_given = given * new._span_sign() * own._span_sign()
    return new


def _onset_flow(
    speed: Scalar | Array, direction: Sequence, added: Sequence
) -> tuple[Array, list]:
    """
    Return the speed [m/s] and the direction (x, y, z, in geometry axes) of the wind that meets a point: the freestream, of
    `speed` along `direction`, plus the `added` velocity of `added_velocity` there [m/s].

    The speed is a sum of squares, along the freestream and across it, which can't round below zero where the field
    cancels the freestream. The added number keeps it smooth where the air stands still, as in a hover in a slipstream.
    With a field of zero, these are `speed` and `direction`, bit for bit above 1e-7 m/s, as the square root of a square
    is exact.
    """
    along = sum(np.multiply(a, d) for a, d in zip(added, direction))
    across = [np.add(a, -np.multiply(along, d)) for a, d in zip(added, direction)]
    onset_speed = np.sqrt((speed + along) ** 2 + sum(x**2 for x in across) + 1e-30)
    return onset_speed, [
        np.multiply(d, speed / onset_speed) + a / onset_speed
        for d, a in zip(direction, added)
    ]


def _two_halves_states(wings: list[Wing]) -> list[tuple[Scalar, list[Wing]]] | None:
    """
    The states of the wings given from tip to tip whose end lies near the plane of symmetry (`_two_halves`' weight w,
    from 1% to 2% of the chord), each by its weight (`_states`): a wing on one side, by 1 - w, and a wing of two halves,
    by w, as copies of the wings with that answer of `Wing._has_two_halves()` given. The two have different strips (the
    middle cross-section that `_split_middle_section` adds) and wakes, so a wing in one structure with w in its
    formulas jumped where its end crossed the plane, by 0.35% in CD (struct27, N4). None where every wing is in the
    state that its own structure gives. Without values (a bare symbol of CasADi), the structure is the wing's own, with
    w in its formulas (`_two_halves`).
    """
    choices: list[list[tuple[Scalar, bool | None]]] = []
    for wing in wings:
        weight = _two_halves(wing) if wing._has_two_halves() is True and wing._has_two_halves_given is None else False
        choices.append([(1.0, None)] if isinstance(weight, bool) else [(1 - weight, False), (weight, True)])
    states = _states(choices)
    if len(states) == 1 and False not in states[0][1]:
        return None
    of_states = []
    for c, given in states:
        copies = []
        for wing, answer in zip(wings, given):
            if answer is not None:
                wing = wing.copy()
                wing._has_two_halves_given = answer
            copies.append(wing)
        of_states.append((c, copies))
    return of_states


def _blended_components(states: list[tuple[Scalar, list]]) -> list:
    """
    The wings' components from their analyses in each state of their structure (`_states`: the pairs of halves,
    `WingStrips.pair_states`; a wing's end near the plane of symmetry, `_two_halves_states`), each by its weight c (they
    add up to 1): every value of each component is the sum of c times that state's. Of a wing whose states have other
    strips, the strips are those of all states, the loads of each (forces, induced drags and turns) by its state's c,
    so that their sums and moments are the blend's.
    """

    def blend(values: list) -> object:
        first = values[0]
        if first is None or isinstance(first, (str, OperatingPoint)) or all(v is first for v in values):
            return first
        if isinstance(first, (list, tuple)):
            return type(first)(blend([v[k] for v in values]) for k in range(len(first)))
        return sum(c * v for (c, _), v in zip(states, values))

    def of_all_strips(key: str, values: list) -> object:
        if values[0] is None:
            return None
        if key == "_added_velocities":
            return np.concatenate(values, axis=0)
        strips: list = []
        for (c, _), of_state in zip(states, values):
            if key == "_sectional_loads":
                strips += [(c * F, xyz) for F, xyz in of_state]
            else:
                strips += [c * x for x in of_state] if key in ("_sectional_D_induced", "_induced_turns") else list(of_state)
        return strips

    components = []
    for parts in zip(*(of_state for _, of_state in states)):
        component = copy.copy(parts[0])
        other_strips = len({len(part._sectional_loads) for part in parts}) > 1
        for key in vars(component):
            values = [getattr(part, key) for part in parts]
            sectional = key.startswith("_sectional_") or key in ("_added_velocities", "_induced_turns")
            setattr(component, key, of_all_strips(key, values) if other_strips and sectional else blend(values))
        components.append(component)
    return components


# Of a run of `AeroBuildup.run()`: of each state of the wings' structure that it analyzes, the names of its wings, the wing
# of each strip, and the loads and its wake's R, TR and owners, for the check of their energy (`_impossible_wakes`)
_wakes_of_run: contextvars.ContextVar[list | None] = contextvars.ContextVar("_wakes_of_run", default=None)


def _sum_induced_drag(
    D: list,
    sectional_loads: list,
    drag_direction_g,
    speed: Scalar | Array | None = None,
    added_velocities: Array | None = None,
    turns: list | None = None,
) -> tuple:
    """
    Return the induced drag of a component, given for each section, and its force and moment in geometry axes.

    With `added_velocities`, the added velocity at each section, of shape (n, 3) [m/s], each section's drag is along the
    wind that it meets: the freestream, of `speed` along `drag_direction_g`, plus the added velocity. This adds the
    changes of the directions, so that a field of zero changes nothing, bit for bit. `turns` are the changes of the rest
    of the induced force of each section that come with these directions (`AeroComponentResults._induced_turns`), or
    None.
    """
    D = np.stack(D)
    xyz = [np.stack([xyz[..., i] for _, xyz in sectional_loads]) for i in range(3)]
    arms = [np.sum(D * x, axis=0) for x in xyz]
    D_total = np.sum(D, axis=0)
    F_g = [D_total * x for x in drag_direction_g]
    M_g = np.cross(arms, drag_direction_g, manual=True)
    if added_velocities is not None:
        shape = (-1,) + (1,) * (np.ndim(D) - 1)  # Sections, and then operating points
        _, directions = _onset_flow(
            speed,
            drag_direction_g,
            [np.reshape(added_velocities[:, i], shape) for i in range(3)],
        )
        changes = [np.add(x, -d) for x, d in zip(directions, drag_direction_g)]
        F_g = [f + np.sum(D * x, axis=0) for f, x in zip(F_g, changes)]
        M_g = [
            m + np.sum(D * x, axis=0)
            for m, x in zip(M_g, np.cross(xyz, changes, manual=True))
        ]
    if turns is not None:
        F_turns, M_turns = _sum_turns(turns, sectional_loads)
        F_g = [f + t for f, t in zip(F_g, F_turns)]
        M_g = [m + t for m, t in zip(M_g, M_turns)]
    return D_total, F_g, M_g


def _sum_turns(turns: list, sectional_loads: list) -> tuple[list, list]:
    """The force and moment in geometry axes of a wing's `AeroComponentResults._induced_turns`, as lists of x, y, z."""
    xyz = [np.stack([xyz[..., i] for _, xyz in sectional_loads]) for i in range(3)]
    turns = [np.stack([turn[..., i] for turn in turns]) for i in range(3)]
    return [np.sum(t, axis=0) for t in turns], [np.sum(x, axis=0) for x in np.cross(xyz, turns, manual=True)]


class AeroBuildup(_StabilityDerivatives, ExplicitAnalysis):
    """
    A fast estimate of the aerodynamic forces and moments on a whole airplane, built up from its parts, with friction.

    It works at any angle of attack and sideslip, takes arrays of operating points, and can be used inside an
    optimization.

    What it includes:

    - Wings: lift, profile drag, wave drag and pitching moment of each section, from the airfoil's aerodynamics
      (NeuralFoil) at the local flow angle, Reynolds number and Mach number, corrected for the finite span. Control
      surfaces, sweep, dihedral (including V-tails), and roll, pitch and yaw rates. In rotation, each section's force
      gets omega . C / |u| along its local flow u, C being its pitching moment: a section in steady rotation gives the
      air no power through its moment (F . u = omega . C, by the Kirchhoff-Lamb theorem, Lamb's Hydrodynamics ch. VI;
      in thin-airfoil theory a drag of (q c / U) Cm). Without it, turns and loops would get power that no flow pays
      for. 'D_profile' includes this drag, so in rotation it can be negative.
    - Induced drag: of each wing, and of the wings on each other, from the flow in the Trefftz plane of a wake that
      carries the loads of the strips, so twist, taper and control surfaces change it.
    - The flow that wings induce on each other, such as the downwash of the wing on the tail. A tailplane acts as an end
      plate for a fin on it.
    - Fuselages: lift and moments from slender-body theory with viscous crossflow; friction, base and wave drag. A
      fuselage also acts as an end plate for a fin that starts or ends on its surface, and in sideslip, its crossflow
      changes the flow at the wings.

    What it leaves out:

    - The maximum lift: the peak of its lift curve is not that of the airplane, and flaps barely raise it. For a twin
      of about 2600 kg, it was 1.74 clean and 1.77 with 30 degrees of flap, where `high_lift_wing()` gives 1.23 and
      1.99. For the stall speed, use `high_lift_wing()` and `Cl_max_airfoil()`.
    - The distribution of lift within each section of a wing (between two cross-sections), so each wing should have a few
      sections if it has twist, taper or partial-span control surfaces.
    - The shape of the load on a planform whose chords narrow and widen again along the span: the strips' loads stay
      near those of strip theory, though the span efficiency is right. To choose such chords, use `LiftingLine` or
      `VortexLatticeMethod`.
    - The pitch damping (`Cmq`) of swept wings is too large, by up to 16% (aspect ratio 4, 40 degrees of sweep).
    - An accurate pitching moment of flaps and elevons on swept wings: on a flying wing with 30 degrees of sweep,
      elevons on the inner half of the span change `Cm` 26% more than in AVL. To trim flying wings, use
      `VortexLatticeMethod(include_profile_drag=True)`.
    - An accurate `Cnb` for airplanes with a fuselage: for the four airplanes that we compared with measurements, it was
      53% too low to 28% too high.
    - Control surfaces at Reynolds numbers of about 1e5 can be far off, since the lift curve of a deflected airfoil is
      far from straight near zero lift there: 1 degree of rudder on a fin alone with a NACA 0012 airfoil gets 0.01 of
      the side force that `LiftingLine` gives it at Re 7.5e4 and 0.17 at 1.5e5 (5 degrees: 0.8 to 0.9), and with
      "xsmall", the opposite sign at 7.5e4. Check them with `LiftingLine`.
    - A symmetric `Wing` whose root leaves a gap is analyzed as if a fuselage carried lift across the gap. With that
      fuselage, its neutral point is about 2% of the chord from that of the same wing drawn through. With nothing in a
      gap of 10% to 40% of the chord, the neutral point comes out 12% to 20% of the chord too far forward; draw each
      side as its own `Wing`.
    - A wing that folds back almost onto itself loses lift: a diamond whose two parts meet at 4 to 14 degrees gets 5% to
      10% too little, drawn as one `Wing` or as two. C-wings, box wings and rings drawn as one `Wing` are within 5% of a
      vortex lattice.
    - Surfaces within a few percent of a chord of each other (two fins side by side, a fin whose root lifts off a tail)
      act as one plate when they touch, and as separate surfaces coupled by their wakes beyond about 2% of a chord. In
      between, the results change steeply: a fin whose root lifts from 1.2% to 1.8% of the tail's chord off the tail
      loses 13% of its side force. A converged vortex lattice shows the same fall closer to contact: 14% within 0.5% of
      a chord. A biplane, or a slotted flap drawn as its own `Wing`, is within a few percent of a vortex
      lattice. A winglet drawn as its own `Wing` and set 2% to 50% of its chord off the wing's tip gives the wing 41% to
      67% too little rolling moment in sideslip; draw it touching the tip.
    - A single fin away from the middle of a tailplane gets 15% to 20% too little side force, compared with a vortex
      lattice.
    - Propulsors, ground effect, and interference drag. Slipstreams and gusts can be given as `added_velocity`. The
      slipstreams of two inboard propellers add too much lift: 43% where a vortex lattice gives 31%.
    - In an optimization, some facts of the drawing (a step in a wing's chord or in a fuselage, which end of a fin is
      its root, whether close fins on a tail share a vertex) are decided at the initial guess, and held while the
      optimizer moves the geometry. Under `jax.jit()`, the geometry has no values, so `run()` raises a `ValueError` at
      the first such fact: compile `jax.jit(np.hold_at(f, *reference))`, which decides them at the arguments
      `reference` of one design.

    `VortexLatticeMethod`, `LiftingLine` and `AVL` solve for the distribution of lift.

    Notes
    -----
    Known faults (the guide "AeroBuildup", section "Known limitations"):

    - A C-wing whose upper part is low gets too little lift: drawn as one `Wing` or as three, which are analyzed alike,
      below a height of 0.7 of its chord, its CL is 2% to 7% under a vortex lattice's.
    - A C-wing whose main part has a cross-section within about 3% of a chord of its tip differs, drawn as three
      `Wing`s against one, by up to 0.6% in CL at heights of its upper part of 2% to 4% of its chord.
    - A box wing drawn as three `Wing`s differs from one drawn as one `Wing` (its `Cl` -0.0026 against -0.0101). Draw
      it as one `Wing`.
    - A notched V-tail differs by 2.7% in CD, drawn with a cross-section added at the notch or without.
    - A wing drawn with more cross-sections on the same surface differs by up to 1.1% in `Clp` (a tapered wing in six
      sections against one; `CLa` 0.4%) with NeuralFoil's "small" and larger networks, and by 0.04% with "xsmall".
    - Two exactly vertical fins whose roots are within 0.8% of a chord of each other have one wrong value at exactly 0
      degrees of splay (CY and `Cl` 7% off, `Cn` of the other sign). An accepted exception to smoothness.
    - A biplane at exactly zero gap has a kink, as thin plates have: CL rises by 0.19% per 0.1% of a chord of gap,
      either way. An accepted exception to smoothness.
    - A fin on a tail drawn as two halves is off within 2% of its chord of the joint (`Cn` up to 10%) and just beyond
      the tip (`Cl` 2.7%). Draw the tail as one symmetric `Wing`.
    - Two halves with a gap at the root have a bump in `Cm` as the gap closes, 1.27 times the change of `Cm` between
      the ends of a scan of the gap.
    - Where a fin lifts off its tail, or a winglet moves off a tip, CD has smooth bumps (up to 0.8% of CD), unchecked.
    - A fin standing at the root of a wing with 20 to 45 degrees of dihedral: its side force does not go to zero with
      its height (at 45 degrees, CY 1.4e-4 at a height of 0.2% of the chord, 9.5e-4 at 20%), unchecked.
    - A wing and a tail drawn on each other with different airfoils give absurd results without a warning (CD 0.68,
      where the wing alone has 0.016): their loads are opposite, their wakes cancel, and the induced drag stays above 0.
    - Wings with dihedral, or in sideslip, depend on their absolute size a little (sections that do not depend on the
      Reynolds number, scaled by 1e-2 or 1e2: up to 0.5% in CD and 5% in CY); the cause is not known.
    - A fin on a tail whose span goes to zero keeps its junction with it: CY 2.5% off the airplane without the tail.
    - Close fins on a tail stop sharing a vertex between 2% and 4% of a chord apart: twin fins' CL up to 0.8% further
      from a vortex lattice's.
    - A tandem whose rear root is off the plane of symmetry gets 5% to 8% less CL at a gap of 2% of a chord than at
      10% and beyond, unchecked against a vortex lattice.
    - Low-Reynolds chords: a wing with pinched tips comes out ahead of one with filled tips, where a nonlinear lifting
      line puts it behind.
    - Static margins below a Reynolds number of about 5e5: each strip's angle of attack comes from a lifting line that
      is linear to first order in the airfoils' departure from their linear range. Where the section moment bends across
      a laminar separation bubble, each degree of angle moves a wing's Cm slope by about 0.5 per radian. On six small
      airplanes at Re 2e4 to 5e5, the margin over +-1 degree is 0.015 of the chord from `NonlinearLiftingLine`'s
      (median; up to 0.105, either way; 4.6: 0.031 and 0.14), and on a glider at Re 2e4 to 3e4 it is 0.064 against
      0.049. Check margins there with `NonlinearLiftingLine` as the `analysis` of `Trim`.
    - The highest lift of a wing is too high: by 11% to 28% of the measurements of seven wings of NACA TN 1270, and by
      12% on a rectangular NACA 2412 wing at Re 2.6e5 against `NonlinearLiftingLine` (1.35 at 19.75 degrees against
      1.21 at 16), where the stall also comes later. The lift that stalled strips lose lowers the downwash, and
      each strip answers that with the slope of the linear load, where a stalled airfoil's own slope is near zero:
      that makes the highest lift 2% to 8% higher than where the strips' loads came from the linear lifting line
      alone, the most at low Reynolds numbers.
    - Past the stall, on that wing: at 20 and 30 degrees, the lift is 44% and 19% higher than `NonlinearLiftingLine`'s
      (with a tail, 47% and 22%); from 45 to 180 degrees, it is within 0.15 of its lift coefficient (with a tail, 0.25),
      and the pitching moment of the wing with a tail within 0.4.
    - Where wings fold back close to themselves (a C-wing whose upper part lies within about 2% of a chord of its tip,
      or a box wing with a small gap), the lifting line has poles: finite, absurd lift and drag. `run()` warns where the
      induced drag of a group of wings from their own wake is below zero, as an `Opti` does at its solution; in the
      known scans, that is 75 of 261 bad samples, and those whose lift alone is off, or that are NaN, go without one.
    - Choices held in an optimization are exact within their margins, with a warning after a solve that ends beyond
      them, but can be far off between the initial guess and the solution. Under `jax.jit(np.hold_at(...))`, nothing
      warns beyond them: one case just beyond was 1.8e-8 off, and further beyond, a held choice can be far off.

    Examples
    --------
    >>> import aerosandbox as asb
    >>> wing = asb.Wing(
    ...     symmetric=True,
    ...     xsecs=[
    ...         asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")),
    ...         asb.WingXSec(xyz_le=[0.05, 1, 0.1], chord=0.1, airfoil=asb.Airfoil("sd7037")),
    ...     ],
    ... )
    >>> analysis = asb.AeroBuildup(  # This sets up the analysis, but doesn't execute calculation
    ...     airplane=asb.Airplane(wings=[wing], xyz_ref=[0.05, 0, 0]),
    ...     op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
    ... )
    >>> aero = analysis.run()  # This executes the actual aero analysis.
    >>> lift_to_drag = aero["L"] / aero["D"]
    >>> # Same, but also gets stability derivatives:
    >>> aero = analysis.run_with_stability_derivatives()
    >>> neutral_point = aero["x_np"]  # [m]
    """

    # Members of version 4 that are private since 5.0: the old names work until version 6, with a `DeprecationWarning`
    wing_aerodynamics = OldMember("_wing_aerodynamics")
    fuselage_aerodynamics = OldMember("_fuselage_aerodynamics")
    _takes_batches_of_geometry = True

    # The geometry of the wings, if it is already known. Only set for the copies that compute the stability derivatives.
    _wing_strips: WingStrips | None = None

    # The transition of NeuralFoil, for analyses that were saved before AeroSandbox 5.0, which do not have these
    n_crit = 9.0
    xtr_upper = 1.0
    xtr_lower = 1.0
    added_velocity = None
    section_model = None

    default_analysis_specific_options = {
        Fuselage: dict(
            E_wave_drag=2.5,  # Wave drag efficiency factor
            # Defined by Raymer, "Aircraft Design: A Conceptual Approach", 2nd Ed. Chap. 12.5.9 "Supersonic Parasite Drag".
            # Notated there as "E_WD".
            #
            # Various recommendations:
            #   * For a perfect Sears-Haack body, 1.0
            #   * For a clean aircraft with smooth volume distribution (e.g., BWB), 1.2
            #   * For a "more typical supersonic...", 1.8 - 2.2
            #   * For a "poor supersonic design", 2.5 - 3.0
            #   * The F-15 has E_WD = 2.9.
            nose_fineness_ratio=3,  # Fineness ratio (length / diameter) of the nose section of the fuselage.
            # Impacts wave drag calculations, among other things.
        ),
    }

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: PointLike | Sequence[Any] | None = None,
        *,
        model_size: ModelSize = "small",
        include_wave_drag: bool = True,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
        section_model: Callable[..., dict] | None = None,
    ):
        """
        Initialize a new AeroBuildup analysis as an object.

        Note: to run the analysis, you need to first instantiate the object, then call the .run()
        method.

        Parameters
        ----------
        airplane : Airplane
            The airplane to analyze.
        op_point : OperatingPoint
            The operating point to analyze at. Note that this can be vectorized (i.e., attributes
            of the OperatingPoint object can be arrays, in which case AeroBuildup analysis will be
            vectorized).
        xyz_ref : PointLike | Sequence[Any] | None
            The reference point for the aerodynamic forces and moments. This is the point about
            which the moments are taken, and the point at which the forces are applied. Defaults
            to `airplane.xyz_ref`, which is the origin unless you set it.
            For several loading states, a batch that broadcasts with the operating point: points of shape
            (..., 3), such as (2, 1, 3), or [x, y, z] with arrays, as `mass_props.xyz_cg` gives them. (An array of
            shape (3, 3) is an error, as version 4 read it otherwise: give three points as `list(points.T)`.)
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics: "xsmall", "small"
            (the default, as in `LiftingLine` and `BladeElementMomentum`), "medium", "large", or
            "xlarge". Larger models are slower and closer to XFoil. "xsmall", the default of version
            4, is the fastest, but below a Reynolds number of about 50,000 its lift slopes are far off
            (12% from XFoil's at 30,000, against 2% with "small"): on a small glider at 50,000, its
            neutral point is 4.8% of the chord from that with "xlarge", against 0.1% with "small".
            "medium" is worth it where drag must be right to a few percent: an airfoil's drag is then
            3.1% from XFoil's on average (2.7% at Reynolds numbers of 30,000 to 100,000), against 3.7%
            with "small", for 1.1 to 1.7 times the time per iteration of an optimization; its
            neutral points are no closer to those of "xlarge". Static margins with larger models
            follow XFoil's nonlinear lift of thin tails at low Reynolds numbers, so they can be
            farther from those of AVL.
        include_wave_drag : bool
            Whether to include wave drag in the analysis. Defaults to True.
        n_crit : Scalar
            The e^N criterion of transition of the boundary layer on the wings, for NeuralFoil; fuselages do not use
            it. 9 is the default of XFoil and NeuralFoil. XFoil's manual suggests 12-14 for a sailplane, 9 for an
            average wind tunnel, and 4-8 for a dirty one. Lower values give earlier transition. This adds drag,
            except at low Reynolds numbers, where it can shorten laminar separation bubbles. Fitted to measured
            transition, smooth unswept wings above a Reynolds number of 1 million give about 7 to 8.5 on this scale; see
            `Airfoil.get_aero_from_neuralfoil()`.
        xtr_upper : Scalar
            Where transition is forced on the upper surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        xtr_lower : Scalar
            Where transition is forced on the lower surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
            An airfoil with its own `get_aero_from_neuralfoil()` receives `n_crit`, `xtr_upper` and `xtr_lower`
            only where they differ from NeuralFoil's defaults, so that methods that set their own trip keep working.
        added_velocity : Callable[[np.ndarray], np.ndarray] | None
            The velocity of the air relative to the airplane in addition to the freestream and the rotation, such as
            in the slipstream of a propeller (see `asb.PropellerSlipstream`), in a gust, or in the wake of another
            airplane: a function that takes points, an array of shape (..., 3) in geometry axes [m], and returns the
            added velocity there, in the same shape, in geometry axes [m/s]. (The freestream at a small angle of
            attack is about [velocity, 0, 0]; an upwash has a positive z.) It is the same for all operating points of a
            batch. Each strip of a wing meets it where it meets the rotation of `op_point`: at its aerodynamic center
            (its angle of attack, sideslip and dynamic pressure follow), at its three-quarter chord point, and at the
            ends of its trailing legs. Its Reynolds number and Mach number follow the wind that it meets without the
            rotation, as before; its wake leaves along that wind, and its induced drag acts along it. A fuselage meets
            the mean of the field along its axis, and its crossflow at the wings takes the field at their strips. So a
            uniform field gives the same loads as the same change of the freestream, to rounding, and the rotation acts
            like the field `lambda points: -np.cross([-p, q, -r], points - xyz_ref)`, except in the Reynolds and Mach
            numbers and in the direction of the induced drag, which follow the freestream, and in the drag on the
            sections' moments, which only a rotation of the airplane gives. The wakes, which give the
            downwash on the other wings, keep their geometry, and the coefficients, the wind axes and `D_profile` are
            those of `op_point`. The stability derivatives hold the field fixed. The incidence that the field adds is
            spread along the span by the wake's lifting line, as other incidences are: by its load shape for the loads
            equal on both sides, and by its whole response for the opposite ones. Slipstreams are rough: behind a
            propeller near static thrust (8 m/s, 10 N, on a wing of 2 m span), the wing's lift rises by 13%, as in
            `LiftingLine` (12%) and `VortexLatticeMethod` (15%), but the other side's tip loses 1.7% of its lift, where
            they add 0.2 to 0.9%, and the swirl gives 1.1 to 2 times their thrust (with two propellers turning opposite
            ways, the lift rises by 43%, against their 24 to 31%, and the swirl gives 0.4 to 0.8 of their thrust). For
            slipstreams, use `VortexLatticeMethod` or `LiftingLine`. With a field, both sides of the airplane are
            analyzed, as it need not be symmetric, so the airfoils of the wings cost twice as much in symmetric flight,
            and the field is called once, at four points of each strip. The derivatives are exact, also by the
            variables of an `Opti` and the tensors of PyTorch or JAX that the function contains; write it with the
            functions of `aerosandbox.numpy`, such as `np.add()` and `np.multiply()`, since arrays of NumPy and tensors
            don't mix in `+` and `*`. By default, there is none.
        section_model : Callable[..., dict] | None
            Your own aerodynamics of the wings' sections, in place of NeuralFoil's: a function
            `section_model(airfoil, *, alpha_deg, Re, mach, **inputs)` that returns a dict with "CL", "CD" and "CM", the
            coefficients of each section about the quarter chord of its airfoil [-], and optionally "CD_wave" (else 0) and
            "analysis_confidence" (else 1): each a number or an array of shape (N,). It gets the sections of all wings and
            operating points in one or a few calls, with any number N of sections in any order: the inputs are arrays of
            shape (N,), and `airfoil` stands for the N airfoils, of which only `airfoil.get_aero_from_neuralfoil(**inputs)`
            works, which evaluates NeuralFoil for all of them in one call, in which an airfoil with its own
            `get_aero_from_neuralfoil()` still counts. `inputs` holds `control_surfaces`, a list of `ControlSurface`s whose
            `deflection_deg` and `hinge_point` are arrays of shape (N,), which a function that doesn't pass them on to
            NeuralFoil must apply itself; `wing_name`, an array of the names of the sections' wings, so that
            `wing_name == "Wing"` is a mask; `chord`, an array of the sections' chords [m]; and `model_size`, `n_crit`,
            `xtr_upper` and `xtr_lower` as given here, which may also be arrays of shape (N,) when passed on to
            NeuralFoil. Later versions may give more inputs, so the function must take `**inputs`. Other
            results are kept, but not used. Write it with the functions of `aerosandbox.numpy`, so that it takes numbers,
            the variables of an `Opti` and tensors. See "Your own airfoil data" in the guide "Airfoil polars". By default,
            the sections' airfoils give their aerodynamics by `get_aero_from_neuralfoil()`.
            Experimental: may change in any 5.x release.
        """
        super().__init__()

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.added_velocity = added_velocity
        _check_section_model(section_model)
        self.section_model = section_model
        self.model_size = model_size
        self.include_wave_drag = include_wave_drag
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

    def __repr__(self):
        return (
            self.__class__.__name__
            + "(\n\t"
            + "\n\t".join(
                [
                    f"airplane={self.airplane}",
                    f"op_point={self.op_point}",
                    f"xyz_ref={self.xyz_ref}",
                ]
            )
            + "\n)"
        )

    @dataclass(
        eq=False
    )  # Uses the `__eq__()` of AeroSandboxObject, which can compare arrays
    class AeroComponentResults(_ComponentLoads, AeroSandboxObject):
        """
        Hold the aerodynamic forces and moments computed on a single airplane component.
        """

        _private_data = (  # What files hold; see `AeroSandboxObject`
            "_added_velocities", "_count", "_induced_turns", "_sectional_loads", "_sectional_circulations",
            "_sectional_alphas_zero_lift_deg", "_sectional_analysis_confidences", "_sectional_D_induced", "_D_induced",
        )  # fmt: skip
        # The lists of version 4, with an entry for each strip, which files and pickles of earlier versions hold: the
        # arrays instead, indexed as the lists were, would give a point of a batch. See `aerosandbox._renamed`.
        _old_names = {
            "sectional_loads": ("_sectional_loads", "`strip_F_g` and `strip_positions`"),
            "sectional_alphas_zero_lift": ("_sectional_alphas_zero_lift_deg", "private"),
            "sectional_alphas_zero_lift_deg": ("_sectional_alphas_zero_lift_deg", "private"),
            **{
                f"sectional_{name}": (f"_sectional_{name}", f"`strip_{name}`, an array with the strips last")
                for name in ("circulations", "analysis_confidences", "D_induced")
            },
        }

        s_ref: float  # Reference area [m^2]
        c_ref: float  # Reference chord [m]
        b_ref: float  # Reference span [m]
        op_point: OperatingPoint
        F_g: np.ndarray  # The force in geometry axes [N], of shape (..., 3)
        M_g: (
            np.ndarray
        )  # The moment about `xyz_ref` in geometry axes [Nm], of shape (..., 3)
        span_effective: float
        # The effective span of the component's Trefftz-plane wake, used for induced drag calculations. For symmetric
        # wings, this is the span of the flat wing with the same induced drag at the same vertical force. [m]
        oswalds_efficiency: float  # The inviscid part of Oswald's efficiency factor [-]
        _sectional_loads: list[tuple[np.ndarray, np.ndarray]]
        # The force of each strip [N], and its point of application relative to `xyz_ref` [m], in geometry axes, each of
        # shape (..., 3). A wing has two strips per section, inner and outer; if it is symmetric, each strip on the right side
        # comes before its mirror image on the left.
        # If it is given from tip to tip without a cross-section in the middle, its middle section counts as two.
        _sectional_circulations: list = field(default_factory=list)
        # For wings, the bound circulation of each strip [m^2/s], in the same order
        _sectional_alphas_zero_lift_deg: list = field(default_factory=list)
        # For wings, the zero-lift angle of attack of the airfoil of each strip [deg], in the same order
        D_wave: float | np.ndarray = 0.0  # The wave drag [N], which `D` includes
        _D_induced: float | np.ndarray = 0.0
        # For a fuselage with `include_induced_drag=True`, the induced drag [N] that `F_g` includes
        analysis_confidence: float | np.ndarray = 1.0
        # For wings, the lowest confidence of NeuralFoil in any of the airfoil analyses [-], as a smooth minimum over the
        # strips: never above the lowest strip's, and at most 0.01 below it. A lower limit on it in an optimization is one
        # on every strip; constraining `strip_analysis_confidences` instead is exact.
        _sectional_analysis_confidences: list = field(default_factory=list)
        # For wings, the confidence of NeuralFoil in the analysis of each strip's airfoil [-], in the order of
        # `_sectional_loads`
        _sectional_D_induced: list = field(default_factory=list)
        # For wings, the induced drag of each strip [N], in the order of `_sectional_loads`. This includes the drag due to
        # the wakes of the other wings of the airplane.
        _added_velocities: np.ndarray | None = None
        # With `added_velocity`, its value at each strip [m/s], in the order of `_sectional_loads`, of shape (n, 3); for a
        # fuselage, its mean along the axis. The induced drag of each is along the freestream plus this.
        _induced_turns: list | None = None
        # For wings with `added_velocity`, the change of each strip's induced force other than its drag, as its wake leaves
        # along the freestream plus the field instead of the freestream [N], in the order of `_sectional_loads`

        # The results of each strip, as one array each, are experimental: their strips, how many and in which order, may
        # change in any 5.x release. Strips are those of `strip_positions`, along the last axis (the axis before xyz).

        def _of_strips(self, values: list, name: str) -> Array:
            if not values:
                raise AttributeError(f"`{name}` is a result of wings only.")
            return np.stack(np.broadcast_arrays(*values), axis=-1)

        @property
        def strip_positions(self) -> Array:
            """
            Where the force of each strip acts, relative to `xyz_ref`, in geometry axes [m], of shape (..., n_strips, 3).

            Experimental: its names, arguments and results may change in any 5.x release.

            A wing has two strips per section, inner and outer; if it is symmetric, each strip on the right side comes
            before its mirror image on the left. A fuselage has one. Each `strip_...` result has the strips in this
            order, along its last axis (before xyz).
            """
            return np.stack(
                np.broadcast_arrays(*(xyz for _, xyz in self._sectional_loads)), axis=-2
            )

        @property
        def strip_F_g(self) -> Array:
            """
            The force of each strip in geometry axes [N], of shape (..., n_strips, 3), as in `strip_positions`, without
            the induced drag (`strip_D_induced`, along the freestream). Their sum is `F_g` of the wing's results.

            Experimental: its names, arguments and results may change in any 5.x release.
            """
            return np.stack(
                np.broadcast_arrays(*(F for F, _ in self._sectional_loads)), axis=-2
            )

        @property
        def strip_circulations(self) -> Array:
            """
            The bound circulation of each strip of a wing [m^2/s], of shape (..., n_strips), as in `strip_positions`.

            Experimental: its names, arguments and results may change in any 5.x release.
            """
            return self._of_strips(self._sectional_circulations, "strip_circulations")

        @property
        def strip_D_induced(self) -> Array:
            """
            The induced drag of each strip of a wing [N], of shape (..., n_strips), as in `strip_positions`, with the
            drag due to the wakes of the other wings of the airplane.

            Experimental: its names, arguments and results may change in any 5.x release.
            """
            return self._of_strips(self._sectional_D_induced, "strip_D_induced")

        @property
        def strip_analysis_confidences(self) -> Array:
            """
            The confidence of NeuralFoil in the analysis of each strip's airfoil [-], from 0 to 1, of shape
            (..., n_strips), as in `strip_positions`. A lower limit on each, in an optimization, is exact; on
            `analysis_confidence`, their smooth minimum, it is slightly stricter.

            Experimental: its names, arguments and results may change in any 5.x release.
            """
            return self._of_strips(
                self._sectional_analysis_confidences, "strip_analysis_confidences"
            )

        def __repr__(self):
            F_w = self.F_w
            M_b = self.M_b
            return (
                self.__class__.__name__
                + "(\n\t"
                + "\n\t".join(
                    [
                        f"L={-F_w[..., 2]},",
                        f"Y={F_w[..., 1]},",
                        f"D={-F_w[..., 0]},",
                        f"l_b={M_b[..., 0]},",
                        f"m_b={M_b[..., 1]},",
                        f"n_b={M_b[..., 2]},",
                        f"span_effective={self.span_effective}, oswalds_efficiency={self.oswalds_efficiency},",
                    ]
                )
                + "\n)"
            )

    @_runs_on_batches()
    @_prepares_airplane
    @decides_by_values("AeroBuildup")
    def run(
        self,
    ) -> dict[str, Any]:
        """
        Compute the aerodynamic forces and moments on the airplane.

        Returns
        -------
        dict[str, Any]
            A dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes
            - 'D_profile', the drag [N] except for the induced drag: friction, pressure and wave drag, and in
              rotation the drag on the sections' moments (see above), which can make it negative
            - 'D_induced', the induced drag [N]
            - 'D_wave', the wave drag of wings and fuselages [N], which 'D_profile' includes
            - 'analysis_confidence', the lowest confidence [-] that NeuralFoil has in the analysis of any
              airfoil on the airplane, from 0 to 1. If it is low, a part of the airplane is probably
              stalled, or outside of the range that NeuralFoil was trained on. It is a smooth minimum over
              the strips of all wings: never above the lowest strip's confidence, and at most 0.01 below it,
              so a lower limit on it in an optimization is one on every strip. Constraining the confidence of
              each strip is exact: `wing_aero_components[i].strip_analysis_confidences`.
            - 'wing_aero_components' and 'fuselage_aero_components', lists with the forces and
              moments on each wing and fuselage

            Nondimensional values are nondimensionalized using reference values in the
            AeroBuildup.airplane object.

            Data types:

            - The "L", "Y", "D", "l_b", "m_b", "n_b", "CL", "CY", "CD", "Cl", "Cm", and "Cn"
              keys are:

                - floats if the OperatingPoint object is not vectorized (i.e., if all
                  attributes of OperatingPoint are floats, not arrays).

                - arrays if the OperatingPoint object is vectorized (i.e., if any attribute
                  of OperatingPoint is an array).

            - The "F_g", "F_b", "F_w", "M_g", "M_b", and "M_w" keys are always lists, which
              will contain either floats or arrays, again depending on whether the
              OperatingPoint object is vectorized or not.
        """

        ### Compute the forces on each component, with an atmosphere whose properties are known already
        analysis = copy.copy(self)
        analysis.op_point = copy.copy(self.op_point)
        analysis.op_point.atmosphere = _evaluate_once(self.op_point.atmosphere)
        _check_sections(self.airplane.wings, self.op_point)  # As given: its cross-sections in their order
        analysis.airplane = _in_frame_order(self.airplane)
        wakes: list = []
        token = _wakes_of_run.set(wakes)
        try:
            wing_aero_components = analysis._wings_aerodynamics(
                list(analysis.airplane.wings), strips=self._wing_strips
            )
        finally:
            _wakes_of_run.reset(token)
        if wakes:  # Warns where the wake's energy is below zero: with numbers now, in an `Opti` at its solution
            check_at_solution(
                functools.partial(_impossible_wakes, [layout for layout, _ in wakes]),
                *[x for _, arrays in wakes for x in arrays],
            )
        fuselage_aero_components = [
            analysis._fuselage_aerodynamics(fuselage=fuse, include_induced_drag=False)
            for fuse in self.airplane.fuselages
        ]

        aero_components = wing_aero_components + fuselage_aero_components
        for component in aero_components:
            component.op_point = self.op_point

        ### Sum up the forces
        F_g_wings = [
            sum([comp.F_g[..., i] for comp in wing_aero_components]) for i in range(3)
        ]
        F_g_total = [
            sum([comp.F_g[..., i] for comp in fuselage_aero_components], F_g_wings[i])
            for i in range(3)
        ]
        M_g_total = [
            sum([comp.M_g[..., i] for comp in aero_components]) for i in range(3)
        ]
        # With `added_velocity`, the change of the wings' induced forces from the direction of their wakes, before the
        # fuselages take the wings' lift for their induced drag
        for comp in wing_aero_components:
            if comp._induced_turns is not None:
                F_turns, M_turns = _sum_turns(comp._induced_turns, comp._sectional_loads)
                F_g_wings = [a + b for a, b in zip(F_g_wings, F_turns)]
                F_g_total = [a + b for a, b in zip(F_g_total, F_turns)]
                M_g_total = [a + b for a, b in zip(M_g_total, M_turns)]

        ##### Add in the induced drag
        dynamic_pressure = analysis.op_point.dynamic_pressure()

        drag_direction_g = self.op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )
        D_profile = np.dot(F_g_total, drag_direction_g, manual=True)

        # The part of a force that is normal to the freestream
        def get_lift(F_g, direction=drag_direction_g):
            drag = np.dot(F_g, direction, manual=True)
            return [F_g[i] - drag * direction[i] for i in range(3)]

        # Of each section. For the wings, it includes the drag that they cause on each other.
        sectional_D_induced = [c._sectional_D_induced for c in wing_aero_components]
        # The fuselages add their lift to the wake with the largest span
        if len(fuselage_aero_components) > 0:
            wake = softmax_scalefree(
                np.array(
                    [
                        comp.span_effective**2 * comp.oswalds_efficiency
                        for comp in aero_components
                    ]
                ),
                counts=[getattr(comp, "_count", 1.0) for comp in aero_components],
            )

            def get_drag_per_lift_squared_and_lift(dynamic_pressure, direction):
                D_per_lift_squared = 1 / (nonzero(dynamic_pressure) * np.pi * wake)
                lift = [
                    total + wings
                    for total, wings in zip(
                        get_lift(F_g_total, direction), get_lift(F_g_wings, direction)
                    )
                ]
                return D_per_lift_squared, lift

            D_per_lift_squared, lift = get_drag_per_lift_squared_and_lift(
                dynamic_pressure, drag_direction_g
            )
            for component in fuselage_aero_components:
                added = component._added_velocities
                if added is not None:  # Of the wind that the fuselage meets
                    speed, direction = _onset_flow(
                        analysis.op_point.velocity,
                        drag_direction_g,
                        [added[0, i] for i in range(3)],
                    )
                    D_per_lift_squared, lift = get_drag_per_lift_squared_and_lift(
                        0.5 * analysis.op_point.atmosphere.density() * speed**2,
                        direction,
                    )
                sectional_D_induced.append(
                    [
                        np.dot(np.unstack(F_g, axis=-1), lift, manual=True)
                        * D_per_lift_squared
                        for F_g, _ in component._sectional_loads
                    ]
                )

        D_induced = 0
        for component, D in zip(aero_components, sectional_D_induced):
            D, F_g, M_g = _sum_induced_drag(
                D,
                component._sectional_loads,
                drag_direction_g,
                analysis.op_point.velocity,
                component._added_velocities,
            )
            D_induced = D_induced + D
            F_g_total = [a + b for a, b in zip(F_g_total, F_g)]
            M_g_total = [a + b for a, b in zip(M_g_total, M_g)]

        ##### Add the lowest confidence of any of the airfoil analyses, over the strips of all wings at once
        analysis_confidence = 1.0
        if len(wing_aero_components) > 0:
            analysis_confidence = _lowest_confidence(
                [
                    c
                    for comp in wing_aero_components
                    for c in comp._sectional_analysis_confidences
                ]
            )

        return get_loads(
            analysis.op_point,
            F_g_total,
            M_g_total,
            self.airplane,
            D_profile=D_profile,
            D_induced=D_induced,
            D_wave=sum([comp.D_wave for comp in aero_components]),
            analysis_confidence=analysis_confidence,
            wing_aero_components=wing_aero_components,
            fuselage_aero_components=fuselage_aero_components,
        )

    def _fins_on_fuselages(
        self, wing: Wing, fuselage_xsecs: list
    ) -> tuple[Scalar, list[tuple], list[Scalar]]:
        """
        Model a wing on one side, such as a fin, on the fuselages by the method of the USAF DATCOM (1978), Sec. 5.3.1.1
        (Eq. 5.3.1.1-a and b): its panel is extended to the axis of the fuselage, and the fuselage and a horizontal tail
        act as end plates, which raise the aspect ratio of that panel to

            A_eff = (A_v(B) / A_v) A_v (1 + K_H (A_v(HB) / A_v(B) - 1)),

        with the charts of Fig. 5.3.1.1-22 (see `_datcom_fin_charts`). The lift slope at A_eff applies to the area of the
        extended panel, times the factor k of Fig. 22d. The strips of the fin are its exposed part: they get the aspect
        ratio A_eff, and the lift of the part inside of the fuselage is carried over to them, in proportion. That part of
        their lift acts at the centroid of the part inside of the fuselage, so that the rolling moment of the fin acts
        where the gain of the fuselage is, near the root: the whole force acts at the mean aerodynamic chord of the
        extended panel, as in DATCOM's Eq. 5.6.2.1-a.

        `fuselage_xsecs` has the cross-sections of each fuselage, from `Fuselage._stack_xsecs()`.

        The root (the end that is closer to the axis of the fuselage) belongs on the surface of the fuselage. The effect
        fades out for a root that does not touch the fuselage, which includes one behind its tail, over the largest radius
        of the fuselage, so that it stays smooth on a pointed tail.

        Returns
        -------
        (end_plate_factor, carried_over, ends_outside): the factor on the aspect ratio of the exposed fin; for each fuselage, a tuple
        (weight, y and z of its axis at the fin, y and z of the unit vector toward the tip, the height of the centroid of
        the part inside, the area of that part over the exposed area, k), from which `_get_wing_strips` makes the gain of
        each strip, 1 + sum(weight (k (1 + carried) - 1)), and the correction of its moment; and how far the first and
        the last cross-sections of the fin lie outside of the fuselages (1 outside, 0 deep inside, `AirplaneWake`; also for a
        wing given from tip to tip, whose ends are its tips).
        """
        xsecs_fin = wing.xsecs
        # The ends of the fin, from the leading edge along the untwisted chord (as the cross-sections are drawn)
        chord_axis = _chord_axis(wing)
        end_le = [np.array(xsecs_fin[i].xyz_le) for i in (0, -1)]
        end_chords = [xsecs_fin[i].chord for i in (0, -1)]
        exposed_area = nonzero(_area_in_yz(wing))
        # Horizontal tails: the quarter chord of the root of each wing on both sides, and its area
        tails = [w for w in self.airplane.wings if w is not wing and _may_be_on_both_sides(w)]
        tail_centers, tail_present = _wings_on_both_sides(tails) if tails else (np.zeros((1, 3)), 0.0)
        tail_present = tail_present * np.ones(max(len(tails), 1))
        tail_areas = np.stack([_area_in_yz(w) for w in tails] or [np.zeros(())])
        # How far each end of the fin lies on each tail's quarter-chord line, as `AirplaneWake` joins them (`_junctions`):
        # there the wake's lifting line has the tail's end plate already, and keeps it where the junction is outside of
        # the fuselages. Of each tail, its direction in the y-z plane, from the root of its first half to the tip.
        end_points = [le + chord_axis * (0.25 * c) for le, c in zip(end_le, end_chords)]
        touches, tail_directions = [], []
        for tail in tails if fuselage_xsecs else []:
            line = _quarter_chord_line(tail)
            touches.append([_touching(p, c, line) for p, c in zip(end_points, end_chords)])
            span_yz = line.right[len(tail.xsecs) - 2, 1:] - line.left[0, 1:]
            tail_directions.append(span_yz / nonzero(square_root(np.sum(span_yz**2))))

        end_plate_factor = 1.0
        carried_over = []
        ends_outside = [1.0, 1.0]  # Of the first and last cross-sections
        for xsecs in fuselage_xsecs:
            # Interpolate the center (y, z) and the size of the fuselage at the mid-chord of both ends of the fin
            x, y, z = xsecs.xyz_c.T
            columns = [y, z, xsecs.width, xsecs.height]
            if xsecs.xyz_up is not None:
                # A frame rolled the fuselage: its height is along the up direction of each cross-section, and its width
                # across it. In the plane of the crossflow, as (y, z):
                up = xsecs.xyz_up[:, 1:] / nonzero(
                    square_root(np.sum(xsecs.xyz_up[:, 1:] ** 2, axis=1))
                )[:, None]
                columns += [up[:, 0], up[:, 1]]
            values = np.stack(columns, axis=1)
            mid = [le + chord_axis * (0.5 * c) for le, c in zip(end_le, end_chords)]
            at_ends = _along_stations(np.stack([m[0] for m in mid]), x) @ values
            at_end = [at_ends[0], at_ends[1]]
            distances = [
                (m[1] - a[0]) ** 2 + (m[2] - a[1]) ** 2 for m, a in zip(mid, at_end)
            ]
            # The root is the end that is closer to the axis: held from the values (`np._dispatch.hold()`), as which end
            # of a wing is its root (`_root_gap`), so that it has no jump where both are equally far
            first_is_root = hold(
                lambda a, b: a <= b,
                distances[0],
                distances[1],
                message=f"which end of the fin '{wing.name}' is its root, the one nearer the axis of a fuselage",
            )

            def pick(first: ArrayLike, last: ArrayLike, root: bool = True) -> Array:
                return np.where(first_is_root == root, first, last)

            root = pick(mid[0], mid[1])
            tip = pick(mid[0], mid[1], root=False)
            y, z, width, height, *up_at_root = pick(at_end[0], at_end[1])
            c_root, c_tip = pick(*end_chords), pick(*end_chords, root=False)
            x_le_root = pick(end_le[0][0], end_le[1][0])
            x_le_tip = pick(end_le[0][0], end_le[1][0], root=False)

            # The radius is the extent of the fuselage in the direction of the tip
            dy, dz = tip[1] - y, tip[2] - z
            tip_distance = square_root(dy**2 + dz**2)
            # Along the width and the height of the fuselage: at the root, and at each cross-section
            if xsecs.xyz_up is None:
                along_width, along_height = dy, dz
                along_widths, along_heights = dy, dz
            else:
                up_length = nonzero(square_root(up_at_root[0] ** 2 + up_at_root[1] ** 2))
                up_y, up_z = up_at_root[0] / up_length, up_at_root[1] / up_length
                along_width, along_height = dy * up_z - dz * up_y, dy * up_y + dz * up_z
                along_widths = dy * up[:, 1] - dz * up[:, 0]
                along_heights = dy * up[:, 0] + dz * up[:, 1]
            radius = square_root(
                (width / 2 * along_width) ** 2 + (height / 2 * along_height) ** 2
            ) / nonzero(tip_distance)

            def radius_at(values: Array) -> Array:
                """The extent of the fuselage toward the tip, at the cross-section of one end of the fin."""
                _, _, w, h, *up_here = values
                if xsecs.xyz_up is None:
                    a_w, a_h = dy, dz
                else:
                    n = nonzero(square_root(up_here[0] ** 2 + up_here[1] ** 2))
                    a_w, a_h = dy * up_here[1] / n - dz * up_here[0] / n, dy * up_here[0] / n + dz * up_here[1] / n
                return square_root((w / 2 * a_w) ** 2 + (h / 2 * a_h) ** 2) / nonzero(tip_distance)
            # The largest extent of the fuselage toward the tip, over which the attachment fades. `square_root()` has no 0/0 at
            # a cross-section of radius 0 that is a formula of a variable (a pointed nose or tail). (A maximum over this
            # fuselage's own cross-sections: a tie within one part stays exact, by Peter's ruling on exact distances at
            # ties, 2026-12-27)
            radius_max = np.max(
                square_root(xsecs.width**2 * along_widths**2 + xsecs.height**2 * along_heights**2)
            ) / (2 * nonzero(tip_distance))

            # The gap has a part normal to the axis, and a part ahead of the nose or behind the tail
            # (Rounded within 1% of the root's chord, the branch's tolerance for a point on a line, by `_soft_abs`: a fin
            # drawn from the axis, as most are, is then no kink where its root crosses the axis, and exact there)
            root_distance = _soft_abs(square_root((root[1] - y) ** 2 + (root[2] - z) ** 2), 0.01 * c_root)
            gap_squared = (
                np.maximum(root_distance - radius, 0) ** 2
                + np.maximum(x[0] - root[0], 0) ** 2
                + np.maximum(root[0] - x[-1], 0) ** 2
            )
            weight = (1 - np.minimum(gap_squared / nonzero(radius_max) ** 2, 1)) ** 2
            # How deep each end of the fin lies inside of the fuselage: smoothstep(1 - d / r) of its distance d from the
            # axis and the fuselage's extent r there, 0 on the surface and beyond, and fading ahead of the nose and behind
            # the tail as the attachment does (`AirplaneWake`: a junction with another wing there is the fuselage's)
            inside_here = []
            for e, (m, a) in enumerate(zip(mid, at_end)):
                off_ends = np.maximum(x[0] - m[0], 0) ** 2 + np.maximum(m[0] - x[-1], 0) ** 2
                along = (1 - np.minimum(off_ends / nonzero(radius_max) ** 2, 1)) ** 2
                # (r - d) / r, without dividing the distance by a radius of 0 (a pointed tail): then it is -d, outside
                extent = radius_at(a)
                depth = (extent - square_root(distances[e])) / nonzero(extent)
                inside_here.append(along * _smoothstep(depth))
                ends_outside[e] = ends_outside[e] * (1 - inside_here[e])

            # The panel extended to the axis, with the chord extrapolated linearly
            exposed_span = nonzero(tip_distance - root_distance)
            chord_slope = (c_tip - c_root) / exposed_span  # per height
            c_axis = c_root - chord_slope * root_distance
            area = exposed_area + root_distance * (c_root + c_axis) / 2
            aspect_ratio = tip_distance**2 / area

            # Horizontal tails on the fin: wings on both sides whose root's quarter chord is on the fin's chord (all at once)
            height_on_fin = ((tail_centers[:, 1] - y) * dy + (tail_centers[:, 2] - z) * dz) / nonzero(tip_distance)
            fraction = (height_on_fin - root_distance) / exposed_span
            x_le = x_le_root + fraction * (x_le_tip - x_le_root)
            chord = c_root + fraction * (c_tip - c_root)
            tail_height = height_on_fin / nonzero(tip_distance)
            tail_station = (tail_centers[:, 0] - x_le) / nonzero(chord)
            on_fin = (
                _smoothstep((tail_station + 0.5) / 0.5)
                * _smoothstep((2 - tail_station) / 0.5)
                * _smoothstep((tail_height + 0.25) / 0.25)
                * _smoothstep((1.25 - tail_height) / 0.25)
                * tail_present
            )
            depth_over_span = 2 * radius / nonzero(tip_distance)  # 0 at a pointed tail, where the fin meets no body
            gain_body, K_H, gain_tail, k = _datcom_fin_charts(
                depth_over_span,
                c_tip / nonzero(c_axis),
                tail_areas / area,
                tail_height,
                tail_station,
            )
            # The wake's lifting line has the end plate of every tail on the fin, joined to it or not, except where it leaves
            # out a junction inside of a fuselage, by inside (n_fin . t_tail)^2 J (`AirplaneWake`: such a junction is the
            # fuselage's), J the junction's weight and inside how far the fin has an end inside of this fuselage that joins a
            # tail. DATCOM's tail term counts for that part only, or the end plate of a T-tail on a fin on a body counts twice
            # (Riley, NACA TN 2907: R 1.65 against the measured 1.21).
            if tails:
                fin_y, fin_z = dy / nonzero(tip_distance), dz / nonzero(tip_distance)
                joins = [1 - np.prod(1 - np.stack(of_end)) for of_end in zip(*touches)]  # Of each end, on any tail
                inside_junctions = 1 - (1 - inside_here[0] * joins[0]) * (1 - inside_here[1] * joins[1])
                junction = np.stack([1 - (1 - t[0]) * (1 - t[1]) for t in touches])
                share = 1 - np.stack([(fin_y * d[0] + fin_z * d[1]) ** 2 for d in tail_directions])
                left_out_of_wake = junction * inside_junctions * share
            else:
                left_out_of_wake = 0.0
            tail_effect = np.sum(on_fin * K_H * (gain_tail - 1) * left_out_of_wake)
            aspect_ratio_effective = gain_body * aspect_ratio * (1 + tail_effect)
            exposed_aspect_ratio = exposed_span**2 / exposed_area
            # On a body much larger than the fin (b_v / 2 r_1 -> 1/2), the panel measured to the axis, and with it the fin's
            # side force, grows without bound, while the body becomes a wall: the fin is then a panel of twice its span in a
            # reflection plane (aspect ratio 2 A, no lift carried over, k = 1). DATCOM's method holds where its charts
            # vary, b_v / 2 r_1 >= 2 (Fig. 22d's k is constant below), and fades into the wall below that.
            # (smoothstep((b_v / 2 r_1 - 0.5) / 1.5), without dividing by r_1, as `_datcom_fin_charts`' k: the maximum acts
            # only where the step is 1 on both of its sides)
            datcom = _smoothstep((1 - 0.5 * depth_over_span) / (1.5 * np.maximum(depth_over_span, 0.5)))
            aspect_ratio_effective = datcom * aspect_ratio_effective + (1 - datcom) * 2 * exposed_aspect_ratio
            k = datcom * k + (1 - datcom)
            end_plate_factor = end_plate_factor + weight * (
                aspect_ratio_effective / exposed_aspect_ratio - 1
            )
            # The centroid of the part inside of the fuselage, from the axis
            h_carried = root_distance * (c_axis + 2 * c_root) / nonzero(3 * (c_axis + c_root))
            carried_over.append(
                (weight, y, z, dy / nonzero(tip_distance), dz / nonzero(tip_distance), h_carried,
                 datcom * (area / exposed_area - 1), k)
            )

        return end_plate_factor, carried_over, ends_outside

    def _wing_aerodynamics(
        self,
        wing: Wing,
        include_induced_drag: bool = True,
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a wing in isolation.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        Parameters
        ----------
        wing : Wing
            A Wing object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the wing.
        """
        component = self._wings_aerodynamics([wing])[0]
        if include_induced_drag:
            drag_direction_g = self.op_point.convert_axes(
                -1, 0, 0, from_axes="wind", to_axes="geometry"
            )
            _, F_g, M_g = _sum_induced_drag(
                component._sectional_D_induced,
                component._sectional_loads,
                drag_direction_g,
                self.op_point.velocity,
                component._added_velocities,
                component._induced_turns,
            )
            component.F_g = component.F_g + as_vectors(F_g)
            component.M_g = component.M_g + as_vectors(M_g)
        return component

    def _get_wing_strips(self, wings: list[Wing], pair_force: dict | None = None) -> WingStrips | None:
        """Compute the geometry that `_wings_aerodynamics()` needs; with `pair_force`, in that state of the pairs of halves
        (`WingStrips.pair_states`). Where a pair is partly the halves of one wing, the strips have `states`: of each state,
        its weight and its strips."""
        if len(wings) == 0:
            return None
        fuselage_xsecs = [fuselage._stack_xsecs() for fuselage in self.airplane.fuselages]
        # A wing given from tip to tip counts as a wing on both sides, by `_is_wing_on_both_sides`, and the rest as a fin.
        fins = [None if wing.symmetric else self._fins_on_fuselages(wing, fuselage_xsecs) for wing in wings]
        # A half of a wing drawn as two (`WingStrips.pair_totals`, t) counts as a wing on both sides by t, and as a fin by 1 - t
        halves, junctions = WingStrips.pair_totals(wings, pair_force) if fuselage_xsecs else ([0.0] * len(wings), [])
        self._junctions_of_halves = [(wings[i], end, w) for i, end, w in junctions]
        fins = [
            fin if fin is None or _are_known_to_be_equal(t, 0.0)
            else (1 + (1 - t) * (fin[0] - 1), [(weight * (1 - t), *rest) for weight, *rest in fin[1]], fin[2])
            for fin, t in zip(fins, halves)
        ]
        self._halves = {id(wing): t for wing, t in zip(wings, halves) if not _are_known_to_be_equal(t, 0.0)}
        strips = WingStrips(
            wings,
            end_plate_factors=[None if fin is None else fin[0] for fin in fins],
            ends_outside=[None if fin is None else fin[2] for fin in fins],
            pair_force=pair_force,
            section_model=self.section_model,
        )
        if len(strips.pair_states) > 1:
            # Each state's strips; the analysis keeps the pairs' own weights (for the fuselages, `_wings_on_fuselage`)
            natural = self._halves, self._junctions_of_halves
            strips.states = [(c, self._get_wing_strips(wings, pair_force=state)) for c, state in strips.pair_states]
            self._halves, self._junctions_of_halves = natural
            return strips
        # `WingStrips` weighs the end plate of a wing from tip to tip by itself; here, the lift carried over and the sidewash.
        fins = [
            fin if fin is None or wing._has_two_halves() is False
            else (fin[0], [(weight * (1 - _is_wing_on_both_sides(wing)), *rest) for weight, *rest in fin[1]], fin[2])
            for fin, wing in zip(fins, wings)
        ]
        # The gain of the lift of each strip of a fin, with the lift of its part inside of the fuselage carried over. That
        # part acts at its own centroid (`_fins_on_fuselages`): the moment of the force of each strip gets a correction.
        gains, offsets = [], []
        for fin, columns in zip(fins, strips.slices):
            n = columns.stop - columns.start
            gain, offset = np.ones(n), np.zeros((n, 3))
            if fin is not None:
                _, y, z = (strips.aerodynamic_center[columns, i] for i in range(3))
                for weight, y_axis, z_axis, e_y, e_z, h_carried, carried, k in fin[1]:
                    gain = gain + weight * (k * (1 + carried) - 1)
                    height = (y - y_axis) * e_y + (z - z_axis) * e_z
                    share = weight * carried / (1 + carried)
                    offset = offset + (share * (h_carried - height))[:, None] * np.stack(
                        [0 * e_y, e_y, e_z]
                    )[None, :]
            gains.append(gain)
            offsets.append(offset)
        strips.lift_gain = np.concatenate(gains)
        strips.carried_lift_offset = np.concatenate(offsets, axis=0)
        # The sidewash at a fin due to the height of the wing on its fuselage: DATCOM's Eq. 5.4.1-a has
        # (1 + d sigma / d beta) q_v / q = 0.724 + 3.06 (S_v / S) / (1 + cos(sweep)) + 0.4 z_w / d + 0.009 A. The other terms
        # add up to about 1 (0.99 and 1.03 for the mid-wing models of NACA TN 2504 and Report 1049, whose measured fin
        # effectiveness does not change with the wing), and AeroBuildup computes the wing's own sidewash from its wake; so
        # only the part of the wing's height is added, as a lateral flow of 0.4 z_w / d_max times that of the freestream.
        sidewash = []
        wings_on_fuselages = (  # Once per fuselage, for all fins
            [self._wings_on_fuselage(xsecs) for xsecs in fuselage_xsecs]
            if any(fin is not None for fin in fins)
            else []
        )
        for fin, columns in zip(fins, strips.slices):
            value = 0.0
            if fin is not None:
                for wings_on_fuselage, (weight, *_) in zip(wings_on_fuselages, fin[1]):
                    if wings_on_fuselage is not None:
                        attachment, _, height_ratio, _ = wings_on_fuselage
                        value = value + weight * np.sum(attachment * 0.4 * height_ratio)
            sidewash.append(value * np.ones(columns.stop - columns.start))
        strips.fin_sidewash = np.concatenate(sidewash)
        strips.body_crossflow = self._crossflow_of_fuselages(wings, strips, fuselage_xsecs)
        return strips

    def _wings_on_fuselage(self, xsecs: FuselageXSec) -> tuple | None:
        """
        For the wings on both sides (symmetric, or given from tip to tip) that touch a fuselage, arrays with a value for each: (attachment, z_w / (d / 2),
        z_w / d_max, root), with z_w the height of the quarter chord of its root below the axis of the fuselage, d the
        height of the fuselage there, d_max its largest height, and root that point on the plane of symmetry (one row of
        x, y, z for each wing). The attachment is 1 for a root within the fuselage, and fades out up to 1.5 half heights
        from the axis, and over a half height ahead of the nose or behind the tail (USAF DATCOM, 1978, Sec. 5.2.1.1 and
        5.4.1). `xsecs` are those of the fuselage, from `Fuselage._stack_xsecs()`. None if there are no such wings.
        A wing given from tip to tip counts in proportion to `_is_wing_on_both_sides`, through its attachment.
        All wings are computed together, which keeps CasADi graphs small.
        """
        # A wing drawn as two halves (`WingStrips.pair_totals`) counts once, by its weight w, at its junction, in the order
        # of its first half. Its pairs come from `_get_wing_strips()`, or, for the fuselages alone (as `LiftingLine` takes
        # them), from the geometry, as `run()` finds them: else its halves counted as fins here, and not as a wing.
        all_wings, junctions = list(self.airplane.wings), getattr(self, "_junctions_of_halves", None)
        if junctions is None:
            all_wings = list(_in_frame_order(self.airplane).wings)
            junctions = [(all_wings[i], end, w) for i, end, w in WingStrips.pair_totals(all_wings)[1]]
        wings = [wing for wing in all_wings if _may_be_on_both_sides(wing)]
        pairs: dict = {}  # Of the first half of each pair: its end at the junction, and w (one entry per pair)
        for wing, end, w in junctions:
            pairs.setdefault(id(wing), []).append((int(end), w))
        if pairs:
            wings = [wing for wing in all_wings if _may_be_on_both_sides(wing) or id(wing) in pairs]
        if not wings:
            return None
        xyz_c, heights = xsecs.xyz_c, xsecs.height
        # (A maximum over this fuselage's own cross-sections, DATCOM's d_max: a tie within one part stays exact, by Peter's
        # ruling on exact distances at ties, 2026-12-27)
        height_max = np.max(heights)
        if pairs:
            roots, weights = [], []
            for wing in wings:
                if id(wing) in pairs:
                    for end, w in pairs[id(wing)]:
                        roots.append(np.array(wing.xsecs[end].xyz_le) + _chord_axis(wing) * (0.25 * wing.xsecs[end].chord))
                        weights.append(w * np.ones(()))
                else:
                    r, on = _wings_on_both_sides([wing])
                    roots.append(r[0])
                    weights.append(on * np.ones(()) if isinstance(on, float) else on[0])
            root, on_both_sides = np.stack(roots), np.stack(weights)
        else:
            root, on_both_sides = _wings_on_both_sides(wings)
        root_x, root_z = root[:, 0], root[:, 2]
        values = np.stack([xyz_c[:, 2], heights], axis=1)
        z_axis, height = (_along_stations(root_x, xyz_c[:, 0]) @ values).T
        ratio = (z_axis - root_z) / nonzero(height / 2)  # Positive below the axis
        gap_squared = (
            np.maximum(xyz_c[0, 0] - root_x, 0) ** 2
            + np.maximum(root_x - xyz_c[-1, 0], 0) ** 2
        )
        # smoothstep((1.5 - (ratio^2 + 1e-6)^0.5) / 0.5), with numerator and denominator times height / 2, so that a
        # height of 0 (a root at or behind a pointed tail) gives 0, the limit from ahead of it, not a ratio over 1 m
        attachment = (1 - np.minimum(gap_squared / nonzero(height_max / 2) ** 2, 1)) ** 2 * _smoothstep(
            (0.75 * height - square_root((z_axis - root_z) ** 2 + 1e-6 * (height / 2) ** 2)) / nonzero(0.25 * height)
        )
        if not isinstance(on_both_sides, float):
            attachment = on_both_sides * attachment
        point = np.stack([root_x, 0 * root_x, root_z], axis=1)
        return attachment, ratio, (z_axis - root_z) / nonzero(height_max), point

    def _crossflow_of_fuselages(
        self, wings: list[Wing], strips: WingStrips, fuselage_xsecs: list
    ) -> Array:
        """
        The flow that each fuselage adds at the strips of wings on both sides in sideslip (in proportion to
        `_is_wing_on_both_sides`): that of a circle of radius R (with
        R^2 = width height / 4) in the plane normal to its axis, in the crossflow v_y. With zeta = (y + i z) relative to
        the axis, it is u - i w = -v_y R^2 / zeta^2. On a wing above or below the axis, this is an upwash on one side and
        a downwash on the other: the effect of the wing's height on the rolling moment (DATCOM, Eq. 5.2.2.1-c).

        Each strip gets the mean of the field over its span. The part of a strip that is inside of the fuselage stands
        for the lift that the fuselage carries over from the wing. There, the field is that of the point's image in the
        circle, zeta* = R^2 / conj(zeta) (as in Milne-Thomson's circle theorem): R^2 / zeta*^2 = conj(zeta)^2 / R^2. It is
        a field of the point alone (not of the strip that samples it), equal to the outside field on the surface, smooth
        inside, and zero on the axis, where the carried-over part of an antisymmetric load vanishes; on a level wing at a
        height z, its upwash -2 v_y y z / R^2 falls linearly from the junction to the plane of symmetry of the fuselage.
        So the mean over a strip is C1 in all
        inputs: as a strip's end, or a junction, moves through the surface, and as the strip's line becomes tangent to
        it, since the fields inside and outside agree there. Fins get none:
        their end plates contain the effect (`_fins_on_fuselages`). The field fades out ahead of the nose and behind the
        tail over the largest radius.

        Returns, for each strip, the (real, imaginary) parts of the mean of R^2 / zeta^2 summed over the fuselages: the
        velocity is then (0, -v_y real, v_y imaginary).
        """
        weights = [getattr(self, "_halves", {}).get(id(wing), _is_wing_on_both_sides(wing)) for wing in wings]
        on_both_sides = np.concatenate(
            [w * np.ones(sl.stop - sl.start) for w, sl in zip(weights, strips.slices)]
            if any(not isinstance(w, float) for w in weights)
            else [np.full(sl.stop - sl.start, w) for w, sl in zip(weights, strips.slices)]
        )
        x, y, z = (strips.aerodynamic_center[:, i] for i in range(3))
        dy, dz = strips.quarter_chord_direction[:, 1], strips.quarter_chord_direction[:, 2]
        d_length = square_root(dy**2 + dz**2)
        dy, dz = dy / nonzero(d_length), dz / nonzero(d_length)
        s = strips.span / 2

        def mul(a: tuple[Array, Array], b: tuple[Array, Array]) -> tuple[Array, Array]:
            return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]

        def inverse(a: tuple[Array, Array], tiny: Scalar) -> tuple[Array, Array]:
            size = a[0] ** 2 + a[1] ** 2 + tiny
            return a[0] / size, -a[1] / size

        total = (0 * x, 0 * x)
        for xsecs in fuselage_xsecs:  # From `Fuselage._stack_xsecs()`
            xf, yf, zf = xsecs.xyz_c.T
            values = np.stack([yf, zf, xsecs.width * xsecs.height / 4], axis=1)
            yc, zc, R2 = (_along_stations(x, xf) @ values).T
            # (A maximum over this fuselage's own cross-sections: a tie within one part stays exact, by Peter's ruling on
            # exact distances at ties, 2026-12-27)
            R2_max = np.max(values[:, 2])
            gap_squared = np.maximum(xf[0] - x, 0) ** 2 + np.maximum(x - xf[-1], 0) ** 2
            attachment = (1 - np.minimum(gap_squared / nonzero(R2_max), 1)) ** 2
            R2 = on_both_sides * attachment * R2
            tiny = (1e-6 * R2_max) ** 2

            # The strip runs from p - s d to p + s d; its line is inside of the fuselage from t = -p.d - root to -p.d + root
            py, pz = y - yc, z - zc
            p_dot_d = py * dy + pz * dz
            discriminant = np.maximum(p_dot_d**2 - (py**2 + pz**2) + R2, 0)
            root = square_root(discriminant)
            low = np.clip(-p_dot_d - root, -s, s)
            high = np.clip(-p_dot_d + root, -s, s)

            def point(t: ArrayLike) -> tuple[Array, Array]:
                return py + t * dy, pz + t * dz

            # The integral of 1 / zeta^2 along the strip, outside of the fuselage: from -s to low, and from high to s,
            # as (t_2 - t_1) / (zeta_1 zeta_2) for each.
            first = inverse(mul(point(-s), point(low)), tiny)
            second = inverse(mul(point(high), point(s)), tiny)
            # Inside, R^2 times the mean of conj(zeta)^2 / R^4 from low to high, with conj(zeta) = conj(p) + t conj(d):
            # conj(p)^2 + conj(p) conj(d) (low + high) + conj(d)^2 (low^2 + low high + high^2) / 3, over R^2
            # (0 for a fuselage of no size, R^2 = 0)
            p_bar, d_bar = (py, -pz), (dy, -dz)
            pd_bar = mul(p_bar, d_bar)
            p2_bar, d2_bar = mul(p_bar, p_bar), mul(d_bar, d_bar)
            moments = (low + high, (low**2 + low * high + high**2) / 3)
            inside = [
                (p2 + pd * moments[0] + d2 * moments[1]) * R2 / nonzero(R2**2)
                for p2, pd, d2 in zip(p2_bar, pd_bar, d2_bar)
            ]
            mean = [
                ((high - low) * i + R2 * ((low + s) * a + (s - high) * b)) / nonzero(2 * s)
                for i, a, b in zip(inside, first, second)
            ]
            total = (total[0] + mean[0], total[1] + mean[1])
        return np.stack(total, axis=1)

    def _wings_aerodynamics(
        self, wings: list[Wing], strips: WingStrips | None = None
    ) -> list[AeroComponentResults]:
        """
        Estimate the aerodynamic forces and moments on wings that influence each other, without the induced drag, which is
        given for each strip instead.

        This works on cases: one for each strip of the wings and each operating point, with all operating points of the
        first strip first. All of these are analyzed together, in one array, which keeps CasADi graphs small.
        """
        if len(wings) == 0:
            return []

        op_point = self.op_point
        if strips is None:
            states = _two_halves_states(wings)
            if states is not None:  # A blend of the analyses of each state of the wings' structure, by its weight
                return _blended_components([(c, self._wings_aerodynamics(of_state)) for c, of_state in states])
            strips = self._get_wing_strips(wings)
        strips = cast(WingStrips, strips)  # As there are wings
        if len(strips.pair_states) > 1:  # A blend of the analyses of each state of the pairs of halves, by its weight
            return _blended_components([(c, self._wings_aerodynamics(wings, s)) for c, s in strips.states])
        density = op_point.atmosphere.density()
        mach = op_point.mach()
        Re_per_length = op_point.reynolds(1)
        velocity_g = op_point.convert_axes(  # Points backwards (with relative wind)
            x_from=-op_point._get_airspeed(wings),
            y_from=0,
            z_from=0,
            from_axes="wind",
            to_axes="geometry",
        )
        rotation_g = op_point.convert_axes(
            op_point.p, op_point.q, op_point.r, from_axes="body", to_axes="geometry"
        )
        dynamic_pressure = nonzero(op_point.dynamic_pressure())

        ##### Set up the cases
        deflections = [
            value
            for surfs in strips.control_surfaces
            for surf in surfs
            for value in (surf.deflection_deg, surf.hinge_point)
        ]
        n_deflections = max((np.length(x) for x in deflections), default=1)
        xyz_ref = _vector_components(self.xyz_ref)
        inputs = [density, mach, *velocity_g, *rotation_g, *xyz_ref]
        _as_vectors(*inputs, *deflections)  # Checks that these are not grids
        n_points = max(n_deflections, *(np.length(x) for x in inputs))
        is_scalar = not any(np.ndim(x) > 0 for x in [*inputs, *deflections])
        # From here on, vectors are arrays, whose last axis is [x, y, z].
        velocity_g, rotation_g, xyz_ref = map(
            _stack_vector, (velocity_g, rotation_g, xyz_ref)
        )
        strip_of_case = np.repeat(np.arange(strips.n_strips), n_points)
        point_of_case = np.tile(np.arange(n_points), strips.n_strips)

        def of_strips(values):
            """Go from one value for each strip to one for each case."""
            return values[strip_of_case]

        def of_points(values):
            """Go from one value for each operating point to one for each case."""
            return values if np.length(values) == 1 else values[point_of_case]

        def dot(a, b):
            return np.sum(a * b, axis=1)

        def length(vectors):
            """Compute the lengths. The added number keeps the derivatives finite at zero, also in single precision."""
            return np.sqrt(dot(vectors, vectors) + 1e-30)

        def table(values):
            """Go from one value for each case to an array with a row for each operating point, and a column for each strip."""
            return np.reshape(
                values, (n_points, strips.n_strips, *np.shape(values)[1:]), order="F"
            )

        def influence(matrix, values):
            """Multiply the values of all strips at each operating point with a matrix."""
            return np.reshape(table(values) @ matrix.T, -1, order="F")

        def on_other_side(values):
            """Go from the values of all cases to those at the mirrored strips."""
            if strips.other_side is None:
                return values[mirrored_cases]
            return influence(strips.other_side, values)

        ##### Find the airfoil analyses that are needed. In symmetric flow, both sides of the airplane are the same.
        is_symmetric_point = np.ones(n_points, dtype=bool) & strips.is_symmetric
        for x in (op_point.beta_deg, op_point.p, op_point.r):
            is_symmetric_point = is_symmetric_point & (
                np.equal(x, 0) if np.is_number(x) else False
            )
        if self.added_velocity is not None:  # It may differ between the sides
            is_symmetric_point = np.zeros(n_points, dtype=bool)
        is_symmetric_case = is_symmetric_point[point_of_case]
        mirrored_cases = strips.mirror[strip_of_case] * n_points + point_of_case
        is_one_sided = mirrored_cases == np.arange(len(mirrored_cases))
        analyze = (strips.side[strip_of_case] == 1) | ~is_symmetric_case
        # A fin has no lift then, so the first pass below can skip it.
        analyze_in_first_pass = analyze & ~(is_one_sided & is_symmetric_case)

        control_surfaces = _stack_control_surfaces(strips.control_surfaces, n_points)

        ##### With `added_velocity`, find the speed of the wind that each strip meets at its aerodynamic center, without
        # the rotation. Its Reynolds number, Mach number and dynamic pressure follow that, as they follow the freestream.
        Re_per_length_of_cases = of_points(Re_per_length)
        added_velocities = None
        if self.added_velocity is not None:
            # The field is also taken where the rotation acts besides the aerodynamic center (below): at the
            # three-quarter chord point, and at both ends of the trailing legs on the wing, at the middle of their length
            # from the quarter chord to the trailing edge. One call, for all of these points.
            n = strips.n_strips
            center = strips.aerodynamic_center
            legs = center + (0.375 * strips.chord)[:, None] * strips.xg
            half_vortex = (0.5 * strips.span / strips.cos_sweep)[:, None] * strips.bound_vortex_direction
            field = self.added_velocity(
                np.concatenate(
                    [center, center + (0.5 * strips.chord)[:, None] * strips.xg, legs - half_vortex, legs + half_vortex],
                    axis=0,
                )
            )
            added_velocities = field[:n]
            added = of_strips(added_velocities)
            added_at_three_quarter_chord = of_strips(field[n : 2 * n] - added_velocities)
            added_across_legs = of_strips(field[3 * n :] - field[2 * n : 3 * n])
            # As the strips' drag direction below, so that with a field of zero their wakes' turns are 0, bit for bit
            freestream_direction = of_points(velocity_g) / of_points(length(velocity_g))[:, None]
            onset_speed, onset_direction = _onset_flow(
                of_points(np.reshape(op_point.velocity, -1)),
                [freestream_direction[:, i] for i in range(3)],
                [added[:, i] for i in range(3)],
            )
            Re_per_length_of_cases = (
                of_points(density)
                * onset_speed
                / of_points(op_point.atmosphere.dynamic_viscosity())
            )

        ##### The lift slope of each strip's section, as a fraction kappa of thin-airfoil theory's 2 pi, and its lift at
        # alpha = 0. In one call of NeuralFoil, at Mach 0: the lift at alpha = 0 of each group of strips with the same airfoil
        # and flaps, and of each with the same clean airfoil at +-5 degrees, whose secant is kappa.
        # The lifting line (below) is an equation for the whole load of a section, Cl / (2 pi) = kappa (alpha - w) + Cl(0) /
        # (2 pi), so kappa is the slope of the section's linear range, a secant across it, and not the tangent at one angle:
        # at low Reynolds numbers, laminar separation bends the lift curve within a degree or two of zero lift, where the
        # tangent can be 2 to 3 times the secant, or negative (S1223 at Re 2e4). +-5 degrees spans these features while
        # staying in attached flow, the range that the linear lifting line describes.
        Re = Re_per_length
        # One point is enough if the Reynolds number and the deflections are the same at all points.
        n_zero_lift = (
            n_points
            if np.length(Re) > 1 or n_deflections > 1 or strips.needs_all_points
            else 1
        )
        if self.added_velocity is not None:  # The Reynolds numbers follow the field
            n_zero_lift = n_points

        def Re_of_groups(group_of_strip: np.ndarray, chord: Array) -> Array:
            """The Reynolds number of each group of strips at each point, first all points of the first group."""
            n_groups = len(chord)
            Re = Re_per_length
            if np.length(Re) > 1:
                Re = Re[np.tile(np.arange(n_zero_lift), n_groups)]
            # With `added_velocity`, by the mean change over the strips of each group
            if self.added_velocity is not None:
                is_member = group_of_strip == np.arange(n_groups)[:, None]
                Re = Re + np.reshape(
                    table(Re_per_length_of_cases - of_points(Re_per_length))
                    @ (is_member / np.sum(is_member, axis=1, keepdims=True)).T,
                    -1,
                    order="F",
                )
            return np.maximum(Re * chord[np.repeat(np.arange(n_groups), n_zero_lift)], 1)

        secant_deg = 5.0
        n_groups, n_slopes = len(strips.zero_lift_strips), len(strips.slope_strips)
        n_at_zero = n_groups * n_zero_lift
        Re_of_slopes = Re_of_groups(strips.slope_group, strips.slope_chord)
        slope = f"the lift slope of AeroBuildup's sections (a secant over +-{secant_deg:g} deg) and their zero lift"
        with _asking_for(slope):  # Not of a state flown, for `validity_report()`
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=np.concatenate(
                    [np.repeat(strips.zero_lift_strips, n_zero_lift), np.tile(np.repeat(strips.slope_strips, n_zero_lift), 2)]
                ).astype(int),
                alpha_deg=np.concatenate(
                    [np.zeros(n_at_zero), np.repeat(np.array([-secant_deg, secant_deg]), n_slopes * n_zero_lift)]
                ),
                Re=np.concatenate(
                    [Re_of_groups(strips.zero_lift_group, strips.zero_lift_chord), Re_of_slopes, Re_of_slopes]
                    if n_groups > 0
                    else [Re_of_slopes, Re_of_slopes]
                ),
                mach=np.zeros(n_at_zero + 2 * n_slopes * n_zero_lift),
                control_surfaces=_stack_control_surfaces(
                    [strips.control_surfaces[i] for i in strips.zero_lift_strips] + [[]] * (2 * n_slopes),
                    n_zero_lift,
                ),
                model_size=self.model_size,
                set_sizes=(n_at_zero, n_slopes * n_zero_lift, n_slopes * n_zero_lift),
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
        CL_at_zero = np.zeros(n_zero_lift)  # For strips without camber
        if n_groups > 0:
            CL_at_zero = np.concatenate([airfoil_aero["CL"][:n_at_zero], CL_at_zero])
        n_at_secant = n_slopes * n_zero_lift
        CL_below, CL_above = (airfoil_aero["CL"][n_at_zero + k * n_at_secant : n_at_zero + (k + 1) * n_at_secant] for k in (0, 1))
        kappa = ((CL_above - CL_below) / (2 * np.pi * np.radians(2 * secant_deg)))[
            strips.slope_group[strip_of_case] * n_zero_lift + point_of_case % n_zero_lift
        ]
        # Thick or cambered sections at Reynolds numbers of 1e5 or less can have kappa <= 0, where laminar separation
        # reverses the lift near zero angle. So the lifting line below takes the sections' loads, and never divides by kappa.
        lift_at_zero = (
            CL_at_zero[strips.zero_lift_group[strip_of_case] * n_zero_lift + point_of_case % n_zero_lift] / (2 * np.pi)
        )
        # The angle of zero load of the sections' lift below (an output only)
        alpha_zero_lift = -np.arctan2d(2 * lift_at_zero, kappa) / 2

        ##### Compute the velocity that each strip sees, without the influence of the wings.
        xg, yg, zg = map(of_strips, (strips.xg, strips.yg, strips.zg))
        xyz = of_strips(strips.aerodynamic_center) - of_points(xyz_ref)
        vel_vector_g = of_points(velocity_g) + np.cross(xyz, of_points(rotation_g))
        if self.added_velocity is not None:
            vel_vector_g = np.add(vel_vector_g, added)
        speed = length(vel_vector_g)
        vel_dir_g = vel_vector_g / speed[:, None]
        # In a rotation, the flow normal to a strip varies along its chord, which is as if its airfoil had a camber. By
        # thin-airfoil theory, the lift is then that at the angle of attack of the three-quarter chord point (Pistolesi),
        # and the camber adds a moment about the quarter chord of -pi / 4 times the difference in angle of attack between
        # the two points (Katz and Plotkin, Low-Speed Aerodynamics, Sec. 5.3: A_1 of a linear camber slope). On a swept
        # strip, too, the point is at three quarters of the streamwise chord, at the strip's own span station, as in
        # Weissinger's method and in vortex lattices (AVL). (The section normal to the quarter-chord line would take a
        # pitch rate's effect by cos^2(sweep) only, and a roll rate's at a station (c / 2) sin(sweep) cos(sweep) inboard of
        # the strip. AVL's lift of the chordwise part of a pitch rate follows the streamwise chord within 2% at 40 degrees
        # of sweep.)
        velocity_of_rate_at_three_quarter_chord = np.cross(
            (of_strips(strips.chord) / 2)[:, None] * xg, of_points(rotation_g)
        )
        if self.added_velocity is not None:  # And of the field, as it is there
            velocity_of_rate_at_three_quarter_chord = np.add(
                velocity_of_rate_at_three_quarter_chord, added_at_three_quarter_chord
            )

        def magnitude_normal_to(vector, axis):
            return length(vector - dot(vector, axis)[:, None] * axis)

        mach = of_points(mach)
        if self.added_velocity is not None:
            mach = onset_speed / of_points(op_point.atmosphere.speed_of_sound())
        mach_normal = mach * magnitude_normal_to(
            vel_dir_g, of_strips(strips.quarter_chord_direction)
        )
        # NeuralFoil takes the logarithm of this, which is 0 at zero airspeed.
        Re = np.maximum(Re_per_length_of_cases * of_strips(strips.chord), 1)

        # Each strip's incidence to the x axis, in the plane of its airfoil [deg] (its twist)
        incidence_of_strips = of_strips(np.arctan2d(strips.zg[:, 0], strips.xg[:, 0]))

        ##### Find the self-downwash, which makes the lift slope of a finite wing smaller than that of its airfoils, by
        # AR_3D_factor. This is a tuned heuristic for attached flow. At low aspect ratios, it leaves out the lift of the
        # vortices that form over the leading edges and the tips: measured delta wings have 23% to 32% more lift at an
        # aspect ratio of 1, and about twice as much at 0.5.
        # Most of this factor is a downwash, which increases alpha_{CL_max}. The rest is a slight decrease in CL_max.
        # The loads that are equal on both sides of a wing, and those that are opposite, shed different wakes.
        # Where wings touch, the lifting line's ratio of each one's load in the group to its load alone (`AirplaneWake`)
        # The factor of the loads equal on both sides is the lifting line's own (`AirplaneWake`: the Weissinger solve of
        # each wing alone, lift of a uniform incidence over strip theory's, which is within 1% of converged lifting-surface
        # theory, where the formula above is 2 to 8% high), with the formula's changes with the Mach number and with
        # the fuselages' end plates, which the lifting line leaves out. The opposite loads take the lifting line's response
        # (`AirplaneWake.response_opposite`), with the formula's factor at their Mach number over that at Mach 0.
        def formula(aspect_ratio, mach, eta: Array | float = 1.0):
            return aerolib.CL_over_Cl(
                aspect_ratio=of_strips(aspect_ratio),
                mach=mach,
                sweep_deg=of_strips(strips.sweep_deg),
                Cl_is_compressible=True,
                eta=eta,
            )

        formula_equal, formula_opposite = formula(strips.AR_equal, mach), formula(strips.AR_opposite, mach)
        AR_3D_factor = (
            of_strips(strips.wake.F_lifting_line * strips.wake.F_ratio_equal)
            * formula_equal
            / formula(strips.AR_equal / strips.end_plate_used, 0.0)
        )
        AR_3D_factor_opposite = formula_opposite * of_strips(strips.wake.F_ratio_opposite)
        AR_3D_factor_opposite_0 = formula(strips.AR_opposite, 0.0) * of_strips(strips.wake.F_ratio_opposite)
        # These factors are those of sections of thin-airfoil theory's slope 2 pi, which the wake's lifting line assumes
        # when it takes the strips' loads back to incidences (`angle_like`). A strip takes its 3D factor F as L = F / Q on
        # its incidence and Q on its airfoil's lift; at 2 pi, Q is the factor of CL_max. For a section of slope kappa 2 pi,
        # the lift of the loads equal on both sides is F = F_2pi H(kappa) / H(1): the formula's change with kappa (DATCOM's
        # eta, at the aspect ratio that includes sweep and Mach number), which is Helmbold's equation. A
        # section without a slope sheds no wake, so its incidence is the geometric one: each L goes from its value at 2 pi
        # to 1 at kappa = 0 by Helmbold's equation, and Q = F / L carries the rest of F, all of it at kappa = 0. So the
        # downwash per unit of load, (1 - L) / kappa, is finite and smooth for any kappa, also where kappa <= 0, and the
        # linear range keeps the formula's change with kappa.
        lift_ratio = formula(strips.AR_equal, mach, kappa) / formula_equal
        CL_max_factor_2pi = AR_3D_factor**0.2

        def toward(value_at_one: Array) -> tuple[Array, Array]:
            """A factor that is 1 at kappa = 0 and the given value at kappa = 1, by Helmbold's equation, and (1 - it) /
            kappa."""
            return _helmbold(kappa, (1 / value_at_one - value_at_one) / 2)

        lift_per_alpha_lift, downwash_per_load = toward(AR_3D_factor / CL_max_factor_2pi)
        CL_max_factor = AR_3D_factor * lift_ratio / lift_per_alpha_lift
        # The opposite loads take the lifting line's response K (`analyze_airfoils`), by the same rule
        lift_per_alpha_lift_opposite, downwash_per_load_opposite = toward(AR_3D_factor_opposite / CL_max_factor_2pi)
        lift_ratio_opposite = lift_per_alpha_lift_opposite * CL_max_factor / AR_3D_factor_opposite
        # The load per incidence sigma = kappa F / F_2pi of each response, 1 at kappa = 1, and the weight of its spread
        # (`analyze_airfoils`)
        load_per_incidence, load_per_incidence_opposite = kappa * lift_ratio, kappa * lift_ratio_opposite
        spread_weight = 2 * lift_ratio / (1 + load_per_incidence**2)
        spread_weight_opposite = 2 * lift_ratio_opposite / (1 + load_per_incidence_opposite**2)

        def downwashes(load: Array, equal: Array, spread_equal: Array, speed_in_plane: Array) -> tuple:
            """The downwash of the loads equal and of those opposite on both sides (`analyze_airfoils`), given the load,
            its part equal on both sides and the spread of that part, and their parts that the lifting line does not
            spread. Linear in the loads."""
            unspread_equal = equal - spread_equal
            unspread_equal = spread_weight * (
                unspread_equal + (load_per_incidence - 1) * influence(strips.wake.spread_equal, unspread_equal)
            )
            downwash_equal = downwash_per_load * equal + lift_per_alpha_lift * unspread_equal
            circulation = speed_in_plane * (load - kappa * downwash_equal)
            # The opposite loads take the lifting line's response K (`AirplaneWake.response_opposite`) to the opposite part of
            # the strips' circulation per unit of their speed, a load, by the same rule as the equal loads, with K / F_0
            # in place of Lambda
            # (Zero in symmetric flow, where the strips of one side take the loads of the other: then a known zero, so that
            # what follows from it leaves the graph)
            opposite = (circulation - on_other_side(circulation)) / (speed_in_plane + on_other_side(speed_in_plane))
            opposite = opposite * ~is_symmetric_case
            unspread_opposite = opposite - influence(strips.wake.response_opposite, opposite) / AR_3D_factor_opposite_0
            unspread_opposite = spread_weight_opposite * (
                unspread_opposite
                + (load_per_incidence_opposite - 1)
                * influence(strips.wake.response_opposite, unspread_opposite)
                / AR_3D_factor_opposite_0
            )
            downwash_opposite = downwash_per_load_opposite * opposite + lift_per_alpha_lift_opposite * unspread_opposite
            return downwash_equal + downwash_opposite, unspread_equal, unspread_opposite

        def analyze_airfoils(velocity_from_wings_g, analyze: np.ndarray, cross_wash_g: Array | None = None) -> dict:
            """
            Analyze the airfoil of each strip at its angle of attack.

            Parameters
            ----------
            velocity_from_wings_g : np.ndarray | float
                The velocity that other wings induce on the strips [m/s], or zero. It changes the angle of attack. The
                forces keep their direction relative to the freestream, since the induced drag is computed separately,
                from the flow in the Trefftz plane.
            analyze : np.ndarray
                For each case, whether to analyze it. The others get the results of the other side of the airplane, or
                zeros if that is not analyzed either.
            cross_wash_g : np.ndarray | None
                The velocity of the load that joined wings induce on each other (`AirplaneWake.cross`), or None. It
                is a load of the lifting line's shape already, so it keeps each strip's own 3D factor: the lifting
                line does not spread it again (below).
            """
            alpha_vel_g = (
                vel_vector_g
                + velocity_from_wings_g
                + velocity_of_rate_at_three_quarter_chord
            )
            if cross_wash_g is not None:
                alpha_vel_g = alpha_vel_g + cross_wash_g

            # The angle of attack is that of the flow in the plane of the airfoil (normal to the span), by the
            # independence principle: the spanwise flow changes neither the angle nor the pressures, so the forces scale
            # with the square of the normal velocity. This is continuous at any attitude: a flow from behind is at 90 to
            # 270 degrees.
            # (As a fraction of the local speed; the angle needs no normalized velocity.) At rest, the velocity and so both
            # arguments of the arctangent are zero, where its derivatives are 0 / 0. The added 1e-30 / |v| [m/s] (that of
            # `length`, so 1e-15 at rest) keeps them finite and as small as in a normalized velocity; it changes the angle
            # by 1e-30 / |v|^2 of a radian.
            local_speed = length(alpha_vel_g)
            velocity_in_plane = magnitude_normal_to(alpha_vel_g, yg) / local_speed
            alpha = np.arctan2d(
                dot(alpha_vel_g, zg), dot(alpha_vel_g, xg) + 1e-30 / local_speed
            )
            alpha = np.where(alpha < -90, alpha + 360, alpha)

            # The lift of the airfoil as a load, Cl / (2 pi) of its linear range, kappa alpha + Cl(0) / (2 pi), made valid
            # at any angle of attack with a period of 180 degrees: kappa sin(2 alpha) / 2 + Cl(0) / (2 pi) cos(2 alpha)
            # [deg]. At alpha = 0 it is the section's own Cl(0), with the slope kappa. No zero-lift angle enters it, which
            # would be infinite where kappa = 0.
            def load_at(alpha: Array) -> tuple[Array, Array]:
                """The load, and cos(2 alpha)"""
                cos = np.cosd(2 * alpha)
                return np.degrees(kappa * np.sind(2 * alpha) / 2 + lift_at_zero * cos), cos

            load, cos_spread = load_at(alpha)
            # The load that the lifting line spreads (below) leaves the cross load out
            load_spread = load
            if cross_wash_g is not None:
                alpha_vel_spread = alpha_vel_g - cross_wash_g
                alpha_spread = np.arctan2d(
                    dot(alpha_vel_spread, zg), dot(alpha_vel_spread, xg) + 1e-30 / length(alpha_vel_spread)
                )
                alpha_spread = np.where(alpha_spread < -90, alpha_spread + 360, alpha_spread)
                load_spread, cos_spread = load_at(alpha_spread)

            # A load that varies along the span, equal on both sides (twist, camber, flaps, pitch rate, other wings'
            # wash) is spread by the lifting line's load shape Lambda; a uniform one keeps each strip's own 3D factor
            # (`trefftz_wake._spread`). The opposite loads get the lifting line's response, below.
            # The lifting line takes the load at its own panels. The part of the operating point (freestream, rates,
            # other wings' wash) is linear along a straight section, and is interpolated linearly between the strips.
            # The part of the ruled surface (the strip's incidence to the x axis and its Cl(0), to first order in the
            # load) has a load c alpha that is linear along a section, and is interpolated by its load (`trefftz_wake`).
            # So the lifting line spreads the same load however many cross-sections draw the same surface.
            # The downwash of a load l is w = G l + L u, with G = (1 - L) / kappa and
            # u = (F / F_2pi) n (d + (sigma - 1) Lambda d), d = l - Lambda l, n = 2 / (1 + sigma^2), where
            # sigma = kappa F / F_2pi is the load per incidence. So the effective load is L P l, with
            # P = I - (2 sigma / (1 + sigma^2)) (I - Lambda) (I + (sigma - 1) Lambda): I where kappa = 0 (a section
            # without a lift slope sheds no wake), Lambda at kappa = 1, and a uniform load keeps L. In a mode of Lambda
            # of eigenvalue mu, P = 1 - (2 sigma / (1 + sigma^2)) (1 - mu) (1 + (sigma - 1) mu), which is never
            # negative; its narrow limit (1 - sigma)^2 / (1 + sigma^2) touches 0 at kappa = 1. Its slope at kappa = 1
            # is that of the linear lifting line, (I + kappa D)^-1, for narrow loads (orders mu^0 and mu^1); the rest,
            # of order mu^2, is the uniform load's difference between Helmbold's law and the elementary lifting line.
            # The wake takes the part u.
            equal = (load + on_other_side(load)) / 2
            equal_spread = equal if cross_wash_g is None else (load_spread + on_other_side(load_spread)) / 2
            ruled = cos_spread * (kappa * incidence_of_strips + np.degrees(lift_at_zero))
            ruled = (ruled + on_other_side(ruled)) / 2
            spread_equal = influence(strips.wake.spread_equal, equal_spread)
            spread_equal = spread_equal + influence(strips.wake.spread_ruled, ruled)
            if cross_wash_g is not None:  # The cross load's own part keeps each strip's own 3D factor
                spread_equal = spread_equal + (equal - equal_spread)
            # The circulation is proportional to the velocity in the plane of the airfoil. Sweep in sideslip does not
            # change that, but only the lift for a given circulation, so the sideslip factor is left out here.
            speed_in_plane = speed * velocity_in_plane
            downwash, unspread_equal, unspread_opposite = downwashes(load, equal, spread_equal, speed_in_plane)
            alpha = alpha - downwash

            cases = np.flatnonzero(analyze)
            analysis_of_case = np.full(len(analyze), len(cases))  # The zero added below
            analysis_of_case[cases] = np.arange(len(cases))
            analysis_of_case = np.where(
                analyze, analysis_of_case, analysis_of_case[mirrored_cases]
            )
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=strip_of_case[cases],
                alpha_deg=alpha[cases],
                Re=Re[cases],
                mach=mach_normal[cases] * self.include_wave_drag,
                control_surfaces=_take_control_surfaces(control_surfaces, cases),
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            airfoil_aero = {
                key: np.concatenate([values, np.zeros(1)])[analysis_of_case]
                for key, values in airfoil_aero.items()
            }
            # The airfoils' own lift at these angles differs from the linear load there, kappa alpha + Cl(0) / (2 pi),
            # most at low Reynolds numbers, where laminar separation bends the lift curve, and near the stall. The wake
            # carries the load that the sections carry, so the difference sheds wake as well: its downwash, by the same
            # linear lifting line, changes the angles by -w and the lift by -w times the linear load's own slope, kappa
            # in attached flow and less with cos 2 alpha beyond (with kappa itself, a wing at 45 degrees had 1.6 times
            # its lift). So the load that sheds the wake is the airfoils' own, to first order in the difference, without
            # another analysis of the airfoils; with linear airfoils, the difference is zero. (The profile drag and the
            # moment stay those at the analyzed angle.) A NACA 0012 tail's elevator at Re 1.2e5 gets 0.61 of a converged
            # `LiftingLine`'s moment instead of 0.20, but at Re 0.6e5 0.76 instead of 0.95.
            # The linear load is that at Mach 0: at the airfoils' Mach number, it is larger by Prandtl and Glauert's
            # 1 / beta, with beta as the 3D factor's formula takes it (`aerolib.CL_over_Cl`), which already has that in
            # its downwash, relative to its value at Mach 0.
            mach_of_airfoils = mach_normal * self.include_wave_drag
            beta = (
                np.softmax(1 - mach_of_airfoils**2, mach_of_airfoils**2 - 1, hardness=3.0) / np.softmax(1.0, -1.0, hardness=3.0)
            ) ** 0.5
            is_analyzed = analyze | analyze[mirrored_cases]
            difference = (np.degrees(airfoil_aero["CL"] / (2 * np.pi)) - load_at(alpha)[0] / beta) * is_analyzed
            equal_difference = (difference + on_other_side(difference)) / 2
            downwash, unspread_equal_difference, unspread_opposite_difference = downwashes(
                difference, equal_difference, influence(strips.wake.spread_equal, equal_difference), speed_in_plane
            )
            slope = kappa * np.cosd(2 * alpha) - 2 * lift_at_zero * np.sind(2 * alpha)
            airfoil_aero["CL"] = airfoil_aero["CL"] - 2 * np.pi * slope * np.radians(downwash * is_analyzed)
            unspread_equal = unspread_equal + unspread_equal_difference
            unspread_opposite = unspread_opposite + unspread_opposite_difference
            # The lift coefficient of the circulation, Gamma = 0.5 V_in_plane c CL_airfoil, as a fraction of 0.5 V c,
            # with V the whole local velocity. The lift itself, and the effect of sweep in sideslip on it, follow from
            # the Kutta-Joukowski theorem below. The moment coefficient is of the dynamic pressure of the whole velocity.
            airfoil_aero["CL_of_circulation"] = (
                airfoil_aero["CL"]
                * CL_max_factor
                * velocity_in_plane
                * of_strips(strips.lift_gain)
            )
            airfoil_aero["velocity_in_plane"] = velocity_in_plane
            # The wake takes the strips' loads before the spread (`angle_like`), since its own lifting-line solve
            # spreads them: this is the difference of the circulation / F, in thin-airfoil theory (`get_circulation`).
            # Zero where the airfoils are not analyzed.
            airfoil_aero["circulation_unspread"] = (unspread_equal + unspread_opposite) * speed_in_plane * (
                of_strips(np.pi**2 / 180 * strips.area / strips.span * strips.lift_gain)
                * (analyze | analyze[mirrored_cases])
            )
            airfoil_aero["CM"] = (
                airfoil_aero["CM"] * velocity_in_plane**2
                - np.pi
                / 4
                * dot(velocity_of_rate_at_three_quarter_chord, zg)
                / speed
                * velocity_in_plane
            )
            return airfoil_aero

        def get_circulation(airfoil_aero):
            return (
                0.5
                * speed
                * of_strips(strips.area / strips.span)
                * airfoil_aero["CL_of_circulation"]
            )

        ##### The crossflow around the fuselages, on the strips of wings on both sides (`_crossflow_of_fuselages`)
        velocity_from_wings_g = 0.0
        if self.airplane.fuselages:
            crossflow = of_strips(strips.body_crossflow)
            v_y = of_points(velocity_g)[:, 1]
            if self.added_velocity is not None:  # Of the wind that the strip meets, without the rotation
                v_y = np.add(v_y, added[:, 1])
            velocity_from_wings_g = np.stack(
                [
                    0 * crossflow[:, 0] * v_y,
                    v_y * (of_strips(strips.fin_sidewash) - crossflow[:, 0]),
                    v_y * crossflow[:, 1],
                ],
                axis=1,
            )

        ##### Analyze the airfoils. If there are several wings, first find the velocities that they induce on each other
        # (e.g., the downwash on the tail), which follow from the lift without these velocities.
        wake = strips.wake

        def angle_like(circulation: Array) -> Array:
            """Circulation / F: the part of the load that the 3D factor of each strip took off, split into the loads
            that are equal and opposite on both sides."""
            mirrored = on_other_side(circulation)
            return (circulation + mirrored) / (2 * AR_3D_factor) + (
                circulation - mirrored
            ) / (2 * AR_3D_factor_opposite) * ~is_symmetric_case  # (Zero in symmetric flow, as in `downwashes()`)

        cross_wash_g = None
        if len(wings) > 1 and np.any(analyze_in_first_pass):
            first = analyze_airfoils(velocity_from_wings_g, analyze_in_first_pass)
            circulation = influence(strips.coupling, get_circulation(first))
            wash = np.concatenate(
                [table(circulation), table(angle_like(circulation) + first["circulation_unspread"])],
                axis=1,
            ) @ wake.wash
            velocity_from_wings_g = (
                velocity_from_wings_g + np.reshape(wash, -1, order="F")[:, None] * zg
            )
            if wake.cross is not None:
                # The load that joined wings induce on each other (the tail's reaction to a fin's side force), from the
                # flow at the strips that the airfoils see below (`AirplaneWake`: thin-airfoil strip loads of its y and z
                # components), as the normal velocity that gives it with each strip's own 3D factor: 2D circulation /
                # (pi c), the inverse of Gamma = pi c V alpha. (The coupled circulation above estimates the velocities on
                # other wings; it is no estimate of a strip's own load: behind a wing in a roll, it had the tail's
                # antisymmetric load reversed.)
                flow = vel_vector_g + velocity_from_wings_g + velocity_of_rate_at_three_quarter_chord
                # With the strip's own incidence (toe, twist: `AirplaneWake`) and the load of its camber and flaps: the
                # normal velocity v . z of thin-airfoil theory, and Cl(0) / (2 pi) of the velocity along the chord, v . x
                normal_velocity = dot(flow, zg) + lift_at_zero * dot(flow, xg)
                induced = (
                    influence(wake.cross[0], flow[:, 1])
                    + influence(wake.cross[1], flow[:, 2])
                    + influence(wake.cross[2], normal_velocity)
                )
                cross_wash_g = (angle_like(induced) / (np.pi * of_strips(strips.chord)))[:, None] * zg
        airfoil_aero = analyze_airfoils(velocity_from_wings_g, analyze, cross_wash_g)

        ##### Go to dimensional quantities using the area.
        qS = 0.5 * of_points(density) * speed**2 * of_strips(strips.area)
        # The profile drag, by the independence principle (Jones, NACA TN 1402 and Report 863): the flow in the plane of
        # the airfoil, at the dynamic pressure nu^2 q (nu = |v - (v . y) y| / |v|, `velocity_in_plane`), does not depend
        # on the flow along the span. NeuralFoil gives no split of its CD, so the part up to that of a flat plate with
        # turbulent boundary layers on both sides, CD_t = 2 * 0.074 Re^-0.2 (Prandtl; Schlichting, Boundary-Layer
        # Theory), counts as the drag of attached flow, CD_a, and the excess as the pressure drag of separated flow, CD_p
        # (CD_p = (x + r) / 2 and CD_t - CD_a = (r - x) / 2, with x = CD - CD_t and r = sqrt(x^2 + w^2), a C1 corner
        # of a quarter of CD_t). The attached flow has CD_a at nu^2 q, and the flow along the span, whose long run makes
        # its boundary layers turbulent, the friction CD_t at (1 - nu^2) q; both act along the flow. So in attached flow
        # the drag of a yawed section changes little with the yaw, as measured (Hoerner, Fluid-Dynamic Drag, 1965,
        # p. 3-12). The pressure drag acts in the plane of the airfoil, at nu^2 q: the crossflow principle (Hoerner,
        # p. 3-11). Where the flow is normal to the span (nu = 1), this is CD along the freestream, as before. Everything
        # that depends on the angle in the airfoil's plane fades out with nu^2 as the flow turns spanwise, which keeps
        # the drag C1 there.
        # With the pressure part a = q S nu CD_p per unit of the in-plane velocity v - (v . y) y, whose length is nu
        # (taken as that of the local flow), the force is q S (CD_t - nu^2 (CD_t - CD_a)) v + a (v - (v . y) y).
        CD_turbulent = 0.148 * Re**-0.2
        excess = airfoil_aero["CD"] - CD_turbulent
        root = np.sqrt(excess**2 + (0.25 * CD_turbulent) ** 2)
        nu = airfoil_aero["velocity_in_plane"]
        D_pressure_per_nu = qS * nu * 0.5 * (root + excess)
        D_friction = qS * (CD_turbulent - nu**2 * 0.5 * (root - excess))
        M = qS * airfoil_aero["CM"] * of_strips(strips.chord)
        circulation = get_circulation(airfoil_aero)

        ##### The lift is the force on the bound vortex of the strip, by the Kutta-Joukowski theorem: rho Gamma cross(V, s),
        # normal to both the local freestream and the vortex s, which runs along the quarter-chord line, from left to
        # right. rho Gamma |V| |s| is q S CL / cos(sweep), where CL is that of the airfoil in the flow normal to the strip.
        # So spanwise flow does not tilt the lift, and in sideslip, the lift of a swept strip changes by
        # cos(sweep - sideslip) / cos(sweep). On a swept strip, the force leans along the span. This holds for flow from
        # behind, too.
        bound_vortex = of_strips(strips.bound_vortex_direction)
        lift_per_V = qS * airfoil_aero["CL_of_circulation"]  # rho Gamma |V| |s| cos(sweep)
        L_per_V_s = lift_per_V / of_strips(strips.cos_sweep)  # rho Gamma |V| |s|

        ##### The trailing vortices of a strip leave its bound vortex along the chord, and become free at the trailing
        # edge. Up to there, they carry a force like the bound vortex, rho Gamma cross(V, l), as in a vortex lattice (and
        # AVL). On both sides of the strip, these forces are opposite, so they add a couple:
        # rho Gamma l cross(s, cross(V, x)), with s the bound vortex, x the chord direction, and l the mean length of the
        # legs on the wing, from the center of pressure to the trailing edge. rho Gamma |V| |s| l is the pitching moment
        # about the trailing edge, divided by cos(sweep). In sideslip, this is most of the rolling moment of a wing that
        # grows with its lift.
        # Where the chord changes along the span, so does the length of the legs, which leaves a net force on each strip,
        # rho Gamma (dl/ds) cross(V, x). And the line of the centers of pressure is swept against the quarter-chord line
        # by (x_cp / c - 1/4) dc/ds, which tilts the force on the bound vortex by as much. Both together are
        # rho Gamma |V| |s| 0.75 (dc/ds) cross(V / |V|, x): the pitching moment of the airfoil cancels.
        leg_couple = L_per_V_s * 0.75 * of_strips(strips.chord) + M / of_strips(
            strips.cos_sweep
        )
        # With the force on the bound vortex, this is rho Gamma |V| |s| cross(V / |V|, s + 0.75 (dc/ds) x), along the
        # geometry-only axis a = (s + 0.75 (dc/ds) x) / cos(sweep) of each strip (`WingStrips.induced_force_axis`).
        induced_force_axis = of_strips(strips.induced_force_axis)
        F_lift = lift_per_V[:, None] * np.cross(vel_dir_g, induced_force_axis)
        # In a rotation, the two legs of a strip see velocities that differ by cross(s, omega) per unit of span, so the
        # forces on them no longer cancel: rho Gamma l |s| cross(cross(s, omega), x) = rho Gamma l |s| (omega (s . x) -
        # s (omega . x)). In a roll, this is a side force.
        omega = of_points(rotation_g)
        F_legs = (leg_couple / speed)[:, None] * (
            of_strips(strips.bound_vortex_dot_chord)[:, None] * omega
            - dot(omega, xg)[:, None] * bound_vortex
        )
        # So the legs' couple does no work in a rotation: F_legs . u = omega . (their couple below). Neither may the
        # airfoil's pitching moment C = M p, about the pitch axis p: a section in steady rotation gives the air no power
        # (F . u = omega . C, Lamb's Hydrodynamics ch. VI), so its force has omega . C / |u| along its flow u.
        D_moment = M * dot(omega, of_strips(strips.pitch_axis)) / speed
        if self.added_velocity is not None:
            # The field's velocities at the two legs differ by Delta v, which is cross(s, omega) |s| in a rotation, so the
            # force is rho Gamma l cross(Delta v, x), with |s| = span / cos(sweep), the length of the bound vortex
            F_legs = F_legs + (leg_couple / speed * of_strips(strips.cos_sweep / strips.span))[:, None] * np.cross(
                added_across_legs, xg
            )

        ##### Compute the induced drag of each strip, in the Trefftz plane, from the load that the wake carries. The wake
        # follows from the circulation, not from the lift: with rotation, the local speed of a strip changes its lift but
        # not its circulation, and so does sweep in sideslip.
        airspeed = of_points(length(velocity_g))
        loads = np.concatenate(
            [table(circulation), table(angle_like(circulation) + airfoil_aero["circulation_unspread"])],
            axis=1,
        )
        if wake.of_groups is None:
            D_panels = 0.5 * (loads @ wake.R.T) * (loads @ wake.TR.T)
            D_strips = D_panels @ wake.owners
        else:  # Per group of touching wings, without the zeros of R and owners
            n_r = np.shape(wake.owners)[1]
            parts = [
                (0.5 * (loads[:, np.concatenate([strips, strips + n_r])] @ R.T) * (loads @ TR.T)) @ owners
                for strips, R, TR, owners in wake.of_groups
            ]
            order = np.concatenate([strips for strips, *_ in wake.of_groups])
            D_strips = np.concatenate(parts, axis=1)[:, np.argsort(order)]
        if (wakes_of_run := _wakes_of_run.get()) is not None:
            names = [wing.name or f"wings[{i}]" for i, wing in enumerate(wings)]
            wing_of = onp.concatenate([onp.full(s.stop - s.start, i) for i, s in enumerate(strips.slices)])
            wakes_of_run.append(((names, wing_of), (loads, wake.R, wake.TR, wake.owners)))
        D_induced = of_points(density) * np.reshape(D_strips, -1, order="F")

        ##### The induced drag is the force that the velocity w induced by the wake makes on the vortices of the strip: on
        # the bound vortex, rho Gamma cross(w, s) per length, and on the trailing legs over the chord, whose length
        # changes by 0.75 dc/ds along the span (the taper force above has the freestream only), rho Gamma (0.75 dc/ds)
        # cross(w, x). The wake is a sheet that leaves along t and spans along the span axis y, so w is along their
        # normal m = cross(t, y) / |t|. As in a vortex lattice (and AVL), the wake leaves in the plane of the chord and
        # the normal, at the angle of attack but not swung by the sideslip: t = d - (d . y) y, with d the freestream
        # direction. D_induced, from the wake in the Trefftz plane, is rho Gamma |w| per unit of span, so the force is
        # (D / cos(sweep)) cross(s + 0.75 (dc/ds) x, m) = D (d - y (a . d)) / |t|, with a = (s + 0.75 (dc/ds) x) / cos(sweep),
        # since x . y = 0 and s . y = cos(sweep). On a straight strip, this is D along t: in sideslip, the side force
        # D beta. On a swept one, it leans toward the root by D tan(sweep): the downwash takes away a part of the
        # leading-edge suction that the lift above has at the freestream's angle of attack, and the legs' force along the
        # span loses the downwash likewise. Its component along d is added later as the induced drag; here is the rest.
        # In a flow along the span, t vanishes, and D_induced with it, as |t|^2, so the added number keeps it finite.
        drag_direction_g = of_points(velocity_g) / airspeed[:, None]
        span_axis = of_strips(strips.span_axis)
        span_dot_drag = dot(drag_direction_g, span_axis)
        wake_direction = drag_direction_g - span_dot_drag[:, None] * span_axis
        D_per_wake = D_induced / length(wake_direction)
        # The term along the span axis (= +-y) also takes away the part of the profile drag's pressure part that is along
        # the span, - a (v . y) y (see above), with its scalars combined first.
        F_induced_side = (D_per_wake - D_induced)[:, None] * drag_direction_g - (
            D_per_wake * dot(induced_force_axis, drag_direction_g)
            + D_pressure_per_nu * dot(vel_dir_g, span_axis)
        )[:, None] * span_axis
        # With `added_velocity`, the wake of each strip leaves along the wind that it meets without the rotation, d', as its
        # induced drag acts along d' (`_sum_induced_drag`). The change of the rest of the induced force from d to d' is
        # added there with the induced drag, so that the rotation acts on it as before, with the freestream's direction.
        induced_turns = None
        if self.added_velocity is not None:

            def induced_side(direction: Array) -> Array:
                per_wake = D_induced / length(direction - dot(direction, span_axis)[:, None] * span_axis)
                return (per_wake - D_induced)[:, None] * direction - (
                    per_wake * dot(induced_force_axis, direction)
                )[:, None] * span_axis

            induced_turns = induced_side(np.stack(onset_direction, axis=1)) - induced_side(drag_direction_g)

        ##### Compute the force and moment vectors in geometry axes. The drag is aligned with the freestream. The pitching
        # moment of the airfoil is about the spanwise axis of its strip, at any angle of attack and sideslip. The couple
        # of the trailing vortices is cross(s, cross(V, x)) = V (s . x) - x (s . V).
        F_g = (
            F_lift
            + (D_friction + D_pressure_per_nu + D_moment)[:, None] * vel_dir_g
            + F_legs
            + F_induced_side
        )
        M_g = (
            np.cross(xyz, F_g)
            + np.cross(
                of_strips(strips.carried_lift_offset),
                L_per_V_s[:, None] * np.cross(vel_dir_g, bound_vortex),  # The force on the bound vortex
            )
            + M[:, None] * of_strips(strips.pitch_axis)
            + leg_couple[:, None]
            * (
                of_strips(strips.bound_vortex_dot_chord)[:, None] * vel_dir_g
                - dot(bound_vortex, vel_dir_g)[:, None] * xg
            )
        )

        ##### Split everything by wing
        F_g, M_g, xyz, circulation, D_induced, alpha_zero_lift, D_wave, confidence = [
            table(x)
            for x in (
                F_g,
                M_g,
                xyz,
                circulation,
                D_induced,
                alpha_zero_lift,
                qS * airfoil_aero["CD_wave"],
                airfoil_aero["analysis_confidence"],
            )
        ]
        if induced_turns is not None:
            induced_turns = table(induced_turns)

        def finish(values):
            """Give numbers for one operating point, unless it was given as an array."""
            return values[0] if is_scalar else values

        def by_strip(values):
            # The x, y and z of each, also for one operating point, where `.T` would not work for tensors
            return list(np.moveaxis(finish(values), -1, 0))

        components = []
        for columns, span_effective, oswalds_efficiency in zip(
            strips.slices, strips.spans_effective, strips.oswalds_efficiencies
        ):
            confidences = by_strip(confidence[:, columns])
            components.append(
                self.AeroComponentResults(
                    s_ref=self.airplane.s_ref,
                    c_ref=self.airplane.c_ref,
                    b_ref=self.airplane.b_ref,
                    op_point=op_point,
                    F_g=finish(np.sum(F_g[:, columns], axis=1)),
                    M_g=finish(np.sum(M_g[:, columns], axis=1)),
                    span_effective=span_effective,
                    oswalds_efficiency=oswalds_efficiency,
                    _sectional_loads=[
                        (finish(F_g[:, i]), finish(xyz[:, i]))
                        for i in range(columns.start, columns.stop)
                    ],
                    _sectional_D_induced=by_strip(D_induced[:, columns]),
                    _sectional_circulations=by_strip(circulation[:, columns]),
                    _sectional_alphas_zero_lift_deg=by_strip(
                        alpha_zero_lift[:, columns]
                    ),
                    D_wave=finish(np.sum(D_wave[:, columns], axis=1)),
                    analysis_confidence=_lowest_confidence(confidences),
                    _sectional_analysis_confidences=confidences,
                    _added_velocities=None
                    if added_velocities is None
                    else added_velocities[columns],
                    _induced_turns=None
                    if induced_turns is None
                    else [finish(induced_turns[:, i]) for i in range(columns.start, columns.stop)],
                )
            )
        for component, count in zip(components, strips.counts):
            component._count = count  # Where the components' spans are compared (`run`)
        return components

    def _fuselage_aerodynamics(
        self, fuselage: Fuselage, include_induced_drag: bool = True
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a fuselage in isolation.

        Assumes:

        * The fuselage is a body of revolution aligned with the x_b axis.

        * The angle between the nose and the freestream is less than 90 degrees.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        The inviscid forces are from slender-body theory, corrected for the finite length of the
        fuselage (Munk) and for the flow separation on its tail (Hopkins, NACA RM A51C14, 1951).

        Uses methods from Jorgensen, Leland Howard. "Prediction of Static Aerodynamic
        Characteristics for Slender Bodies Alone and with Lifting Surfaces to Very High Angles of
        Attack". NASA TR R-474. 1977.

        Parameters
        ----------
        fuselage : Fuselage
            A Fuselage object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the fuselage.
        """
        ##### Alias a few things for convenience
        op_point = self.op_point
        length = fuselage.length()
        length_along_body = sum(
            np.linalg.norm(b.xyz_c - a.xyz_c) for a, b in pairwise(fuselage.xsecs)
        )
        if np.is_number([length, length_along_body]) and length_along_body > 2 * length:
            raise ValueError(
                f"The fuselage '{fuselage.name}' folds back on itself: its cross-sections run over "
                f"{length_along_body:.3g} m, but its ends are only {length:.3g} m apart. `AeroBuildup` can only "
                "analyze a body that runs from its nose to its tail. For a duct, such as a nacelle that is drawn with "
                "its inner side, leave out the cross-sections of the inner side."
            )
        Re_per_length = op_point.reynolds(1)
        mach = op_point.mach()
        fuse_options = self.get_options(fuselage)

        ##### Compute general fuselage properties
        q = op_point.dynamic_pressure()
        volume = fuselage.volume()
        fineness_ratio = fuselage.fineness_ratio()
        eta = jorgensen_eta(fineness_ratio)

        xsecs = fuselage._stack_xsecs()
        span_effective = softmax_scalefree(np.concatenate([xsecs.width, xsecs.height]))
        oswalds_efficiency = 0.95

        ##### Compute the inviscid aerodynamics using slender body theory
        # From here on, the first axis is the operating points, and the second one the cross-sections or the sections. For
        # vectors, the last axis is [x, y, z].
        rho_V_squared = op_point.atmosphere.density() * op_point.velocity**2
        velocity_direction = op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )
        # The rotation rates, in radians per unit of distance flown
        rotation_g = op_point.convert_axes(
            *[rate / nonzero(op_point.velocity) for rate in (op_point.p, op_point.q, op_point.r)],
            from_axes="body",
            to_axes="geometry",
        )
        added_velocities = None
        if self.added_velocity is not None:
            # The fuselage meets the freestream plus the mean of the field along its axis, weighted by length
            xyz_c = xsecs.xyz_c
            lengths = square_root(np.sum((xyz_c[1:] - xyz_c[:-1]) ** 2, axis=1))
            added = np.sum(
                np.multiply(
                    (lengths / nonzero(np.sum(lengths)))[:, None],
                    self.added_velocity((xyz_c[1:] + xyz_c[:-1]) / 2),
                ),
                axis=0,
            )
            added_velocities = np.reshape(added, (1, 3))
            velocity, velocity_direction = _onset_flow(
                op_point.velocity, velocity_direction, [added[i] for i in range(3)]
            )
            density = op_point.atmosphere.density()
            Re_per_length = density * velocity / op_point.atmosphere.dynamic_viscosity()
            mach = velocity / op_point.atmosphere.speed_of_sound()
            q = 0.5 * density * velocity**2
            rho_V_squared = density * velocity**2
        inputs = [
            rho_V_squared,
            mach,
            q,
            Re_per_length,
            *velocity_direction,
            *_vector_components(self.xyz_ref),
            *rotation_g,
        ]
        is_scalar = not any(np.ndim(x) > 0 for x in inputs)
        rho_V_squared, mach, q, Re_per_length, *vectors = [
            x[:, None]
            for x in np.broadcast_arrays(*[np.reshape(x, -1) for x in inputs])
        ]
        velocity_direction = np.stack(vectors[:3], axis=2)
        xyz_ref = np.stack(vectors[3:6], axis=2)
        rotation_g = np.stack(vectors[6:], axis=2)

        def dot(a, b):
            return np.sum(a * b, axis=-1)

        xyz_c = xsecs.xyz_c
        xsec_areas = xsecs.xsec_area()
        sect_vectors = xyz_c[1:] - xyz_c[:-1]
        sect_midpoints = (xyz_c[1:] + xyz_c[:-1]) / 2
        sect_lengths = square_root(dot(sect_vectors, sect_vectors))
        # The axis of each section: the direction of the sum of its vector and its neighbours' (the section's own
        # direction on a straight body, and defined at a section of zero length between two that have one)
        padded = np.concatenate([0 * sect_vectors[:1], sect_vectors, 0 * sect_vectors[:1]], axis=0)
        axis_vectors = padded[:-2] + padded[1:-1] + padded[2:]
        axis_lengths = square_root(dot(axis_vectors, axis_vectors))
        sect_directions = np.where(
            (axis_lengths == 0)[:, None],
            np.array([[1, 0, 0]]),
            axis_vectors / nonzero(axis_lengths)[:, None],
        )

        # The mean area, if the width and the height vary linearly. For cross-sections of the same proportions, the last
        # term is the square root of the product of the areas, but it is smooth at zero, too.
        widths, heights = xsecs.width, xsecs.height
        shape_factors = xsecs._area_shape_factor()
        sect_areas = (
            xsec_areas[:-1]
            + xsec_areas[1:]
            + (shape_factors[:-1] * shape_factors[1:]) ** 0.5
            * (widths[:-1] * heights[1:] + widths[1:] * heights[:-1])
            / 2
        ) / 3

        # For all pairs of operating points and sections. The flow at each section, as a fraction of the airspeed,
        # includes that of the rotation, so that slender-body theory (the force per length is rho V d(S w)/dx, with w
        # the local crossflow) and the crossflow drag below give the damping of the body.
        sect_directions = sect_directions[None, :, :]
        local_flow = velocity_direction + np.cross(
            sect_midpoints[None, :, :] - xyz_ref, rotation_g
        )
        along_axis = dot(sect_directions, local_flow)[..., None]
        force_directions = along_axis * local_flow - sect_directions
        moment_directions = np.cross(local_flow, sect_directions)

        ### Find the part of the fuselage where the flow follows slender-body theory. Behind it, the flow separates from
        # the contracting tail, so that the tail does not make the down-force that this theory predicts. From: Hopkins, "A
        # Semiempirical Method for Calculating the Pitching Moment of Bodies of Revolution at Low Mach Numbers", NACA RM
        # A51C14, 1951, Eq. 4. The station of the steepest contraction is replaced here by the mean station of the
        # contraction, which is smooth. If the fuselage contracts only partly (an open base), the effect is in proportion.
        sect_ends = np.cumsum(sect_lengths)
        sect_starts = sect_ends - sect_lengths
        body_length = sect_ends[-1]
        area_changes = xsec_areas[1:] - xsec_areas[:-1]
        # The absolute values are smooth, so that an optimizer can pass through and end at a cylinder.
        smoothing = 0.01 * (xsec_areas[1:] + xsec_areas[:-1]) / 2
        absolute_area_changes = square_root(
            area_changes**2 + (smoothing * sect_lengths / body_length) ** 2
        )
        contractions = (absolute_area_changes - area_changes) / 2
        expansions = (absolute_area_changes + area_changes) / 2
        # This is written without a division by the contraction, which is zero for a cylinder.
        attached_length = body_length - (
            (1 - 0.378) * body_length * np.sum(contractions)
            - 0.527 * np.sum(contractions * (sect_starts + sect_lengths / 2))
        ) / nonzero(xsec_areas[0] + np.sum(expansions))
        # The part of each section that is ahead of this station: (hinge(L - start) - hinge(L - end)) / length, with the
        # hinge of `_hat_weights` at each cross-section between two sections (`_hinge`, within `_node_widths`), so that
        # the interpolation below at the end of attached flow is that of a wing's quarter-chord line, C-infinity where
        # that end passes a cross-section. That end lies inside the fuselage, between 0.378 and 1 of its length (the sum
        # of the contractions is positive, from the `smoothing`, and none is behind the length), so the first and the
        # last cross-sections need no rounding. Where a section has no length (`_has_steps()`), the drawing steps there,
        # and it is linear, as a wing's stepped chord is.
        stations = np.concatenate([sect_starts[:1], sect_ends])
        if np.length(sect_lengths) == 1 or _has_steps(stations):
            attached_fractions = fraction_between(attached_length, sect_starts, sect_ends)
        else:
            beyond = _hinge(attached_length - sect_ends[:-1], _node_widths(stations)[1:-1])
            attached_fractions = (
                np.concatenate([np.reshape(attached_length - sect_starts[0], 1), beyond])
                - np.concatenate([beyond, np.zeros(1)])
            ) / sect_lengths

        def area_times_direction_at_end_of_attached_flow(directions):
            # The direction at each cross-section is the mean of those of the sections on both sides
            directions = np.concatenate(
                [directions[:, :1], directions, directions[:, -1:]], axis=1
            )
            values = xsec_areas[:, None] * (directions[:, :-1] + directions[:, 1:]) / 2
            return values[:, 0] + np.sum(
                attached_fractions[:, None] * (values[:, 1:] - values[:, :-1]), axis=1
            )

        ### Correction for the finite length of the fuselage
        potential_flow_factor = rho_V_squared * munk_apparent_mass_factor(
            # The fineness ratio of an ellipsoid of revolution with the same length and volume
            (np.pi / 6 * length**3 / nonzero(volume)) ** 0.5
        )

        # Drela, Flight Vehicle Aerodynamics Eq. 6.77
        F_g = potential_flow_factor * area_times_direction_at_end_of_attached_flow(
            force_directions
        )

        # Drela, Flight Vehicle Aerodynamics Eq. 6.78, with a part for an open tail, and one for the shape
        moment_of_open_tail = (
            -attached_length
            * area_times_direction_at_end_of_attached_flow(moment_directions)
        )
        moment_of_shape = np.sum(
            (sect_areas * sect_lengths * attached_fractions)[:, None]
            * moment_directions,
            axis=1,
        )
        M_g = potential_flow_factor * (moment_of_open_tail + moment_of_shape)
        M_g = M_g + np.cross(xyz_c[0] - xyz_ref[:, 0], F_g)

        ### A wing above or below the axis raises the side force of the fuselage in sideslip, by the factor K_i of the
        # USAF DATCOM (1978), Eq. 5.2.1.1-a and Fig. 5.2.1.1-7: 1 + 0.85 (high wing) or 1 + 0.5 (low wing) times
        # z_w / (d / 2). The added force acts at the wing's root.
        wings_on_fuselage = self._wings_on_fuselage(xsecs)
        if wings_on_fuselage is not None:
            attachment, ratio, _, roots = wings_on_fuselage
            # 0.85 max(-ratio, 0) + 0.5 max(ratio, 0), rounded within +-0.1 (`_ramp_from_zero`), with ramp(x) - ramp(-x)
            # = x. The rounding keeps K_i = 1 at a mid wing (ratio 0), as DATCOM's figure has it; `_ramp` gave it 1.034
            # there. The attachment is zero beyond 1.5 half heights, so no upper limit is needed.
            gains = attachment * (1.35 * _ramp_from_zero(-ratio, 0.1) + 0.5 * ratio)
            # The gains of the wings compound: each one raises the side force with the gains of those before it. In
            # geometry only, the share of each wing in the added force, their sum, and the sum of the shares times the
            # roots, where the added forces act.
            shares = gains * np.concatenate([np.ones(1), np.cumprod(1 + gains)[:-1]])
            gain, moment_arm = np.sum(shares), np.sum(shares[:, None] * roots, axis=0)
            # They are added below, after the other forces, to the components that they change only. So the lift and the
            # drag do not depend on them in CasADi graphs, where the components of an array are computed together.
            side_force = F_g[..., 1]
            arm = moment_arm - gain * xyz_ref[:, 0]  # The moment is cross(arm, [0, side_force, 0]).

        ##### Now, need to add in viscous aerodynamics from profile drag sources
        ### Base Drag
        base_drag_coefficient = fuselage_base_drag_coefficient(mach=mach)
        drag_base = base_drag_coefficient * fuselage.area_base() * q

        ### Skin friction drag
        form_factor = fuselage_form_factor(
            fineness_ratio=fineness_ratio,
            ratio_of_corner_radius_to_body_width=0.5,
        )
        C_f_ideal = (
            # From the same study as the `fuselage_form_factor` function above. This is done on purpose
            # as the form factor in this particular paper is a fit that correlates best using this precise
            # definition of C_f_ideal.
            3.46 * np.log10(np.maximum(Re_per_length * length, 1)) - 5.6
        ) ** -2
        C_f = C_f_ideal * form_factor
        drag_skin = C_f * fuselage.area_wetted() * q

        ### Wave drag
        S_ref = 1  # Does not matter here, just for accounting.

        if self.include_wave_drag:
            sears_haack_drag_area = transonic.sears_haack_drag_from_volume(
                volume=volume, length=length
            )  # Units of area
            sears_haack_C_D_wave = sears_haack_drag_area / S_ref

            C_D_wave = transonic.approximate_CD_wave(
                mach=mach,
                mach_crit=critical_mach(
                    fineness_ratio_nose=fuse_options["nose_fineness_ratio"]
                ),
                CD_wave_at_fully_supersonic=fuse_options["E_wave_drag"]
                * sears_haack_C_D_wave,
            )
        else:
            C_D_wave = 0

        drag_wave = C_D_wave * q * S_ref

        ### Sum up the profile drag
        drag_profile = drag_base + drag_skin + drag_wave

        drag_moment_arm = (xyz_c[0] + xyz_c[-1]) / 2 - xyz_ref[:, 0]
        drag_profile_g = drag_profile * velocity_direction[:, 0]
        F_g = F_g + drag_profile_g
        M_g = M_g + np.cross(drag_moment_arm, drag_profile_g)

        ##### Now, we need to add in the viscous aerodynamics from crossflow sources
        # The flow across the axis of each section, as a fraction of the airspeed
        crossflow = local_flow - along_axis * sect_directions
        # Its magnitude has a kink at zero, where a cylinder has an infinite drag coefficient. So the smallest value
        # is 1e-4, which is an angle of 0.006 degrees.
        crossflow_speed = (dot(crossflow, crossflow) + 1e-8) ** 0.5
        radius = square_root(sect_areas / np.pi)
        C_d = aerolib.Cd_cylinder(  # Replace with 1.20 from Jorgensen Table 1 if this isn't working well
            Re_D=crossflow_speed * Re_per_length * 2 * radius,
            mach=crossflow_speed * mach,
        )
        force = rho_V_squared * eta * C_d * radius * sect_lengths * crossflow_speed
        force = force[..., None] * crossflow
        moment = np.cross(sect_midpoints - xyz_ref, force)
        F_g = F_g + np.sum(force, axis=1)
        M_g = M_g + np.sum(moment, axis=1)

        ### Add the side force of the wings on the fuselage (above)
        if wings_on_fuselage is not None:
            F_g = np.stack([F_g[..., 0], F_g[..., 1] + gain * side_force, F_g[..., 2]], axis=-1)
            M_g = np.stack(
                [M_g[..., 0] - arm[..., 2] * side_force, M_g[..., 1], M_g[..., 2] + arm[..., 0] * side_force], axis=-1
            )

        ### Compute the induced drag, if relevant
        if include_induced_drag:
            direction = velocity_direction[:, 0]
            lift = F_g - dot(F_g, direction)[:, None] * direction
            D_induced = dot(lift, lift)[:, None] / (
                nonzero(q) * np.pi * span_effective**2 * oswalds_efficiency
            )
            F_g = F_g + D_induced * direction
            M_g = M_g + D_induced * np.cross(drag_moment_arm, direction)

        def finish(values):
            """Give numbers for one operating point, unless it was given as an array."""
            return values[0] if is_scalar else values

        F_g = finish(F_g)
        return self.AeroComponentResults(
            s_ref=self.airplane.s_ref,
            c_ref=self.airplane.c_ref,
            b_ref=self.airplane.b_ref,
            op_point=op_point,
            F_g=F_g,
            M_g=finish(M_g),
            span_effective=span_effective,
            oswalds_efficiency=oswalds_efficiency,
            _sectional_loads=[(F_g, finish(drag_moment_arm))],
            D_wave=finish(drag_wave[:, 0]),
            _D_induced=finish(D_induced[:, 0]) if include_induced_drag else 0.0,
            _added_velocities=added_velocities,
        )


if __name__ == "__main__":
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(alpha_deg=0, beta_deg=1),
    ).run()

    fig, ax = plt.subplots(2, 2)
    alpha = np.linspace(-20, 20, 1000)
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(velocity=10, alpha_deg=alpha, beta_deg=0),
    ).run()

    plt.sca(ax[0, 0])
    plt.plot(alpha, aero["CL"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[0, 1])
    plt.plot(alpha, aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_D$")
    p.set_ticks(5, 1, 0.05, 0.01)
    plt.ylim(bottom=0)

    plt.sca(ax[1, 0])
    plt.plot(alpha, aero["Cm"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_m$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[1, 1])
    plt.plot(alpha, aero["CL"] / aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L/C_D$")
    p.set_ticks(5, 1, 10, 2)

    p.show_plot("`asb.AeroBuildup` Aircraft Aerodynamics")

    Beta, Alpha = np.meshgrid(np.linspace(-90, 90, 200), np.linspace(-90, 90, 200))
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(
            velocity=10, alpha_deg=Alpha.flatten(), beta_deg=Beta.flatten()
        ),
    ).run()

    def show():
        p.set_ticks(15, 5, 15, 5)
        p.equal()
        p.show_plot(
            "`asb.AeroBuildup` Aircraft Aerodynamics",
            r"Sideslip angle $\beta$ [deg]",
            r"Angle of Attack $\alpha$ [deg]",
        )

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CL"].reshape(Alpha.shape),
        colorbar_label="Lift Coefficient $C_L$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"])))
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CD"].reshape(Alpha.shape),
        colorbar_label="Drag Coefficient $C_D$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        z_log_scale=True,
        cmap="YlOrRd",
        alpha=0.6,
    )
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        (aero["CL"] / aero["CD"]).reshape(Alpha.shape),
        levels=15,
        colorbar_label="$C_L / C_D$ [-]",
        linelabels_format=lambda x: f"{x:.0f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"] / aero["CD"])))
    show()
