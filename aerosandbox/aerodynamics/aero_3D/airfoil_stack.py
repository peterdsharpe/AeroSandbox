import copy
import functools
import math
from aerosandbox._callers import _user_stacklevel
import inspect
import warnings
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as onp
import aerosandbox.numpy as np
from aerosandbox.common import _are_known_to_be_equal
from aerosandbox.geometry._common import share
from aerosandbox.geometry import Airfoil, ControlSurface, KulfanAirfoil, Wing, WingXSec
from aerosandbox.geometry.wing import _plane_of_symmetry_tolerance
from aerosandbox.geometry.airfoil.kulfan_airfoil import (
    _CROSSING_TOLERANCE,
    _VariableBlend,
    _crossing,
    _coordinates_cross,
    _crossing_text,
    _crossing_warning,
    _cure_of,
    _deeper,
    _kulfan_shape,
    _the_airfoil,
    _thickness_of_values,
)
from aerosandbox.numpy._dispatch import check_at_solution


def _check_sections(wings: Sequence[Wing], op_point: Any = None) -> None:
    """
    Warn, for each wing, where the sides of the airfoils of its cross-sections cross and where it narrows to a neck
    (`_problems_of_wing()`), by `np._dispatch.check_at_solution()`: with numbers at once, in an `Opti` at its solution.
    For the analyses, which read these cross-sections, at the `op_point`: if that holds unknowns of an `Opti`, the `Opti`
    also keeps what it found in wings of numbers, for `validity_report()`. They blend the Kulfan parameters between
    cross-sections, in which the thickness is linear, so a blend of two airfoils whose sides don't cross is one whose
    sides don't either.
    """
    along = None if op_point is None else [vars(op_point), vars(op_point.atmosphere)]
    for k, wing in enumerate(wings):
        n = len(wing.xsecs)
        if n < 2:  # No wing to analyze
            continue
        airfoils: dict[int, tuple | None] = {}  # Each distinct airfoil once: its index, words, cure, Kulfan shape, itself
        of_xsecs = []  # The index of the airfoil of each cross-section, or None if its shape is not known
        for xsec in wing.xsecs:
            if id(xsec.airfoil) not in airfoils:
                kulfan = _kulfan_shape(xsec.airfoil)
                if kulfan is not None and kulfan is not xsec.airfoil:  # Coordinates of numbers, normalized already
                    _warn_if_not_x_over_c(xsec.airfoil, wing.name, k)
                index = sum(entry is not None for entry in airfoils.values())  # Among those whose shape is known
                airfoils[id(xsec.airfoil)] = None if kulfan is None else (
                    index, _the_airfoil(xsec.airfoil.name), _cure_of(xsec.airfoil, kulfan), kulfan, xsec.airfoil
                )
            of_xsecs.append(None if (entry := airfoils[id(xsec.airfoil)]) is None else entry[0])
        known = [entry for entry in airfoils.values() if entry is not None]
        layout = (
            wing.name if wing.name and wing.name != "Untitled" else f"wings[{k}]",
            bool(wing.symmetric),
            [wing._section_has_span(i) for i in range(n - 1)],
            of_xsecs,
            [  # Of coordinates, also where they cross themselves: known now
                (words, cure, kulfan.N1, kulfan.N2, None if airfoil is kulfan else _coordinates_cross(airfoil))
                for _, words, cure, kulfan, airfoil in known
            ],
            [np.library_of(xsec.chord) == "unsolved" for xsec in wing.xsecs],  # Of each chord, whether it is a variable
        )
        arrays = [
            *(xsec.chord for xsec in wing.xsecs),
            *(xsec.xyz_le[1] for xsec in wing.xsecs),
            *(x for *_, kulfan, _ in known for x in kulfan._shape_arrays()),
        ]
        check_at_solution(functools.partial(_problems_of_wing, layout), *arrays, along=along)


def _warn_if_not_x_over_c(airfoil: Airfoil, wing_name: str | None, k: int) -> None:
    """
    Warn if the coordinates of an airfoil are not x/c, as a wing and its analyses read them, but with a chord other than 1
    or the leading edge elsewhere: a chord above 1.05 or below 0.8, or a leading edge more than 0.05 off x = 0. Then
    NeuralFoil takes the Reynolds number by a length of 1 of the coordinates, while the analyses give it by the chord of
    the wing, and the lattice reads its camber at the wrong x/c. (The database's airfoils, given as x/c, have chords
    within 1.0% of 1; a flap deflected by `add_control_surface()` shortens the chord that `normalize()` finds, to 0.94
    at 45 degrees from 60% of the chord, so it is silent.)
    """
    normalization = airfoil._normalize_to_kulfan_airfoil()  # Kept from `_kulfan_shape()`
    chord, x_le = 1 / float(normalization["scale_factor"]), -float(normalization["x_translation"])
    if chord > 1.05 or abs(x_le) > 0.05:  # Scaled or moved
        cure = "give the wing `airfoil.normalize()` instead"
    elif chord < 0.8:  # Short: such as a flap deflected far, where `normalize()` would turn the chord line
        cure = (
            "give the wing `airfoil.normalize()` instead, or, if a flap of it is deflected, the airfoil without the "
            "deflection and the flap as a `ControlSurface` of the wing's cross-section"
        )
    else:
        return
    wing = wing_name if wing_name and wing_name != "Untitled" else f"wings[{k}]"
    warnings.warn(
        f"{_the_airfoil(airfoil.name)} of the wing '{wing}' has a chord of {chord:.3g} and its leading edge at "
        f"x = {x_le:.3g} in its coordinates, which a wing reads as x/c, from 0 to 1, so its numbers are wrong: {cure}.",
        stacklevel=_user_stacklevel(),
    )


def _length(meters: float, up: bool = False) -> str:
    """
    A length, in mm to 2 digits below 0.1 m, else in m to 3, and "0 mm" below 0.01 mm; with `up`, rounded up, so never
    below `meters`.
    """
    value, unit, digits = (meters * 1e3, "mm", 2) if abs(meters) < 0.1 else (meters, "m", 3)
    if abs(value) < 0.01:  # (Of mm)
        value = 0.01 if up and value > 0 else 0.0
    if up and value > 0:
        step = 10.0 ** (math.floor(math.log10(value)) + 1 - digits)
        value = math.ceil(round(value / step, 6)) * step
    return f"{float(f'{value:.{digits}g}'):g} {unit}"


def _listed(items: list) -> str:
    return ", ".join(map(str, items[:-1])) + " and " * (len(items) > 1) + str(items[-1])


def _places(indices: list[int]) -> str:
    """Cross-sections of a wing by their indices, as "xsecs[0] to xsecs[3] and xsecs[5]"."""
    runs: list[list[int]] = []  # Of consecutive indices
    for i in indices:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return _listed([
        word for run in runs
        for word in ([f"xsecs[{run[0]}] to xsecs[{run[-1]}]"] if len(run) > 2 else [f"xsecs[{i}]" for i in run])
    ])


def _problems_of_wing(layout: tuple, *values) -> dict[tuple, str]:
    """
    For `np._dispatch.check_at_solution()`: what is wrong with the cross-sections of a wing, with the values of their
    chords, the y of their leading edges and the Kulfan parameters of each of their airfoils (`_check_sections()`): a
    text for each finding, by its kind, ("crossing", the index of the airfoil) or ("neck", its cross-sections).

    - The sides of an airfoil cross by more than NeuralFoil's tolerance (`kulfan_airfoil._sides_cross()`), in its Kulfan
      shape or in its coordinates.
    - A neck: the wing narrows, at a place with wing on both sides, to a chord smaller than the thickness of the wing on
      each side. The place is a cross-section inside, with those joined to it by sections without span (a step), or the
      root of a symmetric wing that meets its mirror image there (the end nearer the plane of symmetry, within 0.1% of
      the largest chord of it, as `Wing._root_cut()` takes it). The thickness on a side is that at the far end of the
      section with span there. So a pointed tip is no neck, nor is a wing drawn from its tip, nor a narrow outboard
      part.
      The warning gives that thickness rounded up, so that a chord of at least the number that it prints is no neck.
    """
    name, symmetric, has_span, of_xsecs, shapes, variable = layout
    n = len(of_xsecs)
    if any(onp.size(v) != 1 for v in values[: 2 * n]):  # (A chord or a place that is not one number)
        return {}
    chords, ys = (onp.array([float(onp.ravel(v)[0]) for v in values[i * n : (i + 1) * n]]) for i in range(2))
    largest, crossings = [], []  # Of each airfoil: its largest thickness, and where its sides cross
    for j, (_, _, N1, N2, of_coordinates) in enumerate(shapes):
        x, t = _thickness_of_values(*values[2 * n + 4 * j : 2 * n + 4 * j + 4], N1, N2)
        largest.append(onp.max(t))
        crossings.append(_deeper(_crossing(x, t, _CROSSING_TOLERANCE), of_coordinates))
    thickness = onp.array([onp.nan if j is None else chords[i] * largest[j] for i, j in enumerate(of_xsecs)])
    found: dict[tuple, str] = {}
    for j, crossing in enumerate(crossings):
        if crossing is None:
            continue
        at = [i for i, of in enumerate(of_xsecs) if of == j]
        widest = max(at, key=lambda i: chords[i])  # Where it is deepest
        depth = _length(crossing.depth * chords[widest]) + f" at xsecs[{widest}]" * (len(at) > 1)
        airfoil, cure = shapes[j][:2]
        of_wing = f"{airfoil} of the wing '{name}' ({_places(at)})"
        found["crossing", j] = _crossing_warning(of_wing, _crossing_text(crossing, depth), cure)

    ### Necks
    for neck in _necks(chords, ys, thickness, has_span, symmetric):
        station, before, after = neck.station, neck.before, neck.after
        if neck.at_root:
            sides = f"where it meets its mirror image, beside parts {_length(before, up=True)} thick"
        else:
            thick = dict.fromkeys(_length(t, up=True) for t in (before, after))
            sides = f"between parts {' and '.join(thick)} thick"
        beside = min(before, after)
        over = _length(beside, up=True)
        cure = (
            f"Give that chord a lower bound well over {over}, such as {_length(2 * beside, up=True)}."
            if any(variable[i] for i in station)
            else f"Make that chord well over {over}."
        )
        found["neck", tuple(station)] = (
            f"The wing '{name}' narrows to a chord of {_length(neck.chord)} at {_places(station)}, {sides}: a neck that "
            f"can't carry the loads of the parts beside it. {cure}"
        )
    return found


class _Neck(NamedTuple):
    """A place where a wing narrows to a neck (`_necks()`)."""

    station: list[int]  # Its cross-sections: one, or those joined by sections without span
    chord: float  # The least of their chords [m]
    before: float  # The thickness of the wing on each side [m]
    after: float
    at_root: bool  # Whether it is the root that meets the wing's mirror image


def _necks(chords: onp.ndarray, ys: onp.ndarray, thickness: onp.ndarray, has_span: list[bool], symmetric: bool) -> list[_Neck]:
    """
    The necks of a wing (see `_problems_of_wing()`), from the chords, the y of the leading edges and the thickness (chord
    times the largest thickness of the Kulfan shape) of its cross-sections, whether each section has span, and whether
    it is symmetric. The one rule for the analyses' warning and for `asb.review()`.
    """
    n = len(chords)
    stations: list[list[int]] = []  # The cross-sections at each place along the span
    for i in range(n):
        if i > 0 and not has_span[i - 1]:
            stations[-1].append(i)
        else:
            stations.append([i])
    root = None  # The place that meets its mirror image
    with onp.errstate(invalid="ignore"):
        tolerance = _plane_of_symmetry_tolerance(onp.abs(chords))  # Where `Wing._root_cut()` cuts a root onto the plane
        if symmetric and len(stations) > 1 and not onp.all(onp.abs(ys) < tolerance):
            end = stations[-1] if abs(ys[-1]) < abs(ys[0]) else stations[0]
            root = end if abs(ys[end[0]]) < tolerance else None
    necks = []
    for station in stations:
        before = float(thickness[station[0] - 1]) if station[0] > 0 else None
        after = float(thickness[station[-1] + 1]) if station[-1] < n - 1 else None
        if station is root:  # Its mirror image is beside it, as thick as the wing on its other side
            before = after = after if before is None else before
        if before is None or after is None:
            continue
        chord = float(onp.min(chords[station]))
        if chord < onp.minimum(before, after):  # (Not where a thickness is not known, NaN)
            necks.append(_Neck(station, chord, before, after, station is root))
    return necks


def _has_own_aerodynamics(airfoil: Airfoil) -> bool:
    """
    Return whether an airfoil has its own `get_aero_from_neuralfoil()`.

    Users write one, in a subclass or on the instance, to change the results of NeuralFoil: for
    example, to trip the boundary layer or to add drag.
    """
    method = getattr(
        airfoil.get_aero_from_neuralfoil, "__func__", airfoil.get_aero_from_neuralfoil
    )
    return method not in (
        Airfoil.get_aero_from_neuralfoil,
        KulfanAirfoil.get_aero_from_neuralfoil,
    )


def _check_section_model(section_model: Callable | None) -> None:
    """Raise an error if `section_model`, the argument of the analyses, can't take the inputs of later versions."""
    if section_model is None:
        return
    if not callable(section_model) or not any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(section_model).parameters.values()
    ):
        raise TypeError(
            "`section_model` must be a function `section_model(airfoil, *, alpha_deg, Re, mach, **inputs)` that takes "
            "`**inputs`, since later versions of AeroSandbox can give it more inputs."
        )


def _refuse_held_tensors(analysis, aero: dict) -> dict:
    """
    Return `aero`, the results of the `section_model` of a lifting-line analysis for its sections, whose inputs are
    numbers: the arrays that the function holds, such as unknowns of an `Opti`, show in them, as they do nowhere else.
    The solvers work with numbers, so tensors of PyTorch or JAX there raise an error.
    """
    library = np.library_of(aero)
    if library in ("torch", "jax"):
        raise TypeError(
            f"The `section_model` of this {type(analysis).__name__} holds tensors of {library}, such as the weights of a "
            "network, but its solver works with numbers. Hold NumPy arrays there instead, give the tensors in the "
            "airplane or the operating point, or use `AeroBuildup`, which takes them."
        )
    return aero


_NEURALFOIL_DEFAULTS = {"n_crit": 9, "xtr_upper": 1, "xtr_lower": 1}


def _without_default_transition(kwargs: dict) -> dict:
    """
    Leave out the transition arguments that are numbers equal to NeuralFoil's defaults (not tensors or variables).

    An airfoil's own `get_aero_from_neuralfoil()` gets the rest, so that one that sets its own trip, as in
    `super().get_aero_from_neuralfoil(**kwargs, xtr_upper=0.1)`, keeps working.
    """
    return {
        k: v
        for k, v in kwargs.items()
        if not (
            k in _NEURALFOIL_DEFAULTS
            and np.is_number(v)
            and np.ndim(v) == 0
            and v == _NEURALFOIL_DEFAULTS[k]
        )
    }


def _get_airfoil_between(
    xsec_a: WingXSec, xsec_b: WingXSec, span_fraction=0.5
) -> Airfoil:
    """
    Return the airfoil between two cross-sections of a wing, for analyses.

    As in `Wing.subdivide_sections()`, each airfoil counts in proportion to its chord, but this blends their Kulfan
    parameters, which NeuralFoil takes. So, numbers and optimization variables give the same results.
    """
    a, b = xsec_a.airfoil, xsec_b.airfoil
    if _are_known_to_be_equal(a, b):
        return a
    weight_a = (1 - span_fraction) * xsec_a.chord
    weight_b = span_fraction * xsec_b.chord
    airfoil = _VariableBlend(a, b, share(weight_b, weight_a + weight_b, span_fraction))  # (Two chords of zero: as if equal)
    if (
        _has_own_aerodynamics(a) or _has_own_aerodynamics(b)
    ) and not _has_own_aerodynamics(airfoil):
        warnings.warn(
            "The `get_aero_from_neuralfoil()` that you wrote for an airfoil is ignored between two "
            "cross-sections with different airfoils, since the blend of the two does not have it. Use "
            "the same airfoil object, or a subclass of `Airfoil`, for both.",
            stacklevel=_user_stacklevel(),
        )
    return airfoil


def _get_airfoils_of_strips(wing, ratio: int, spacing_function) -> list[Airfoil]:
    """
    Return the airfoil in the middle of each section with a span, from root to tip, of the wing after
    `wing.subdivide_sections(ratio, spacing_function)`, or of the wing itself if `ratio` is 1. (Of a placed smooth wing,
    whose sections are 4 pieces of each of its curve's, `subdivide_sections()` splits its curve's: the middles of
    those pieces. Those of its own sections went to the first strips, so a smooth wing of different airfoils got the
    root's airfoils along its span: `LiftingLine`'s CL 17% low.)
    """
    if ratio > 1 and getattr(wing, "_curve", None) is not None:
        wing, ratio = wing._subdivided(ratio, spacing_function, planes=False), 1
    fractions = spacing_function(0, 1, ratio + 1) if ratio > 1 else np.array([0.0, 1.0])
    middles = (fractions[:-1] + fractions[1:]) / 2
    return [
        _get_airfoil_between(a, b, middle)
        for i, (a, b) in enumerate(pairwise(wing.xsecs))
        if wing._section_has_span(i)
        for middle in middles
    ]


class _KulfanAirfoilStack(KulfanAirfoil):
    """Several normalized airfoils, stored as one with an array for each Kulfan parameter."""

    _only_forces = True

    def __init__(self, airfoils: list[KulfanAirfoil]):
        # Not `KulfanAirfoil.__init__()`, which takes the weights of one airfoil: here, each weight is a row of all
        self.name = "Airfoil stack"
        self.lower_weights = [np.array([af.lower_weights[i] for af in airfoils]) for i in range(8)]
        self.upper_weights = [np.array([af.upper_weights[i] for af in airfoils]) for i in range(8)]
        self.leading_edge_weight = np.array([af.leading_edge_weight for af in airfoils])
        self.TE_thickness = np.array([af.TE_thickness for af in airfoils])
        self.N1, self.N2 = 0.5, 1.0
        if any(af._blend is not None for af in airfoils):
            blends = [
                af._blend
                or (
                    0.0,
                    # Indexed, not unpacked, since they can be optimization variables. Only the changes must be numbers.
                    [
                        *(af.upper_weights[i] for i in range(8)),
                        *(af.lower_weights[i] for i in range(8)),
                        af.leading_edge_weight,
                        af.TE_thickness,
                    ],
                    [0.0] * 18,
                )
                for af in airfoils
            ]
            self._blend = (
                np.array([fraction for fraction, _, _ in blends]),
                [np.array([start[i] for _, start, _ in blends]) for i in range(18)],
                [np.array([change[i] for _, _, change in blends]) for i in range(18)],
            )
        distinct_airfoils = {id(af): af for af in airfoils}
        max_thicknesses = {k: af.max_thickness() for k, af in distinct_airfoils.items()}
        self._max_thickness = np.array([max_thicknesses[id(af)] for af in airfoils])

    def to_kulfan_airfoil(self, *args, **kwargs) -> "_KulfanAirfoilStack":
        return self

    def _check_sides(self, along: tuple) -> None:
        """Nothing: the analysis checked the cross-sections of each wing (`_check_sections()`)."""

    def max_thickness(self, x_over_c_sample: np.ndarray = np.linspace(0, 1, 101)) -> np.ndarray:
        """The maximum thickness of each airfoil, computed in `__init__()` at the default samples."""
        return self._max_thickness

    def take(self, indices: np.ndarray) -> "_KulfanAirfoilStack":
        """See `_AirfoilStack.take()`."""
        new = copy.copy(self)
        new.lower_weights = [w[indices] for w in self.lower_weights]
        new.upper_weights = [w[indices] for w in self.upper_weights]
        new.leading_edge_weight = self.leading_edge_weight[indices]
        new.TE_thickness = self.TE_thickness[indices]
        new._max_thickness = self._max_thickness[indices]
        if self._blend is not None:
            fraction, start, change = self._blend
            new._blend = (
                fraction[indices],
                [x[indices] for x in start],
                [x[indices] for x in change],
            )
        return new


class _AirfoilStack(Airfoil):
    """
    Several airfoils, whose aerodynamics are evaluated together, in one call of NeuralFoil.

    For the N sections of a wing, this is much faster than N calls, most of all if the inputs are
    CasADi types. The results are the same, but only "CL", "CD", "CM", "CD_wave" and "analysis_confidence".

    Airfoils with their own `get_aero_from_neuralfoil()` are evaluated by that, one at a time. NeuralFoil
    may not be able to handle them, so it gets a stand-in, whose results are not used.
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("_indices",)

    def __init__(
        self,
        airfoils: list[Airfoil],
        section_model: Callable | None = None,
        section_inputs: dict[str, Any] | None = None,
    ):
        """
        Stack airfoils.

        Parameters
        ----------
        airfoils : list[Airfoil]
            The N airfoils.
        section_model : Callable | None
            The `section_model` of the analysis, which then gives the results of `get_aero_from_neuralfoil()`.
        section_inputs : dict[str, Any] | None
            Inputs of the `section_model` with a value for each airfoil, such as "wing_name" and "chord".
        """
        self._section_model = section_model
        self._section_inputs = section_inputs or {}
        self._indices = np.arange(len(airfoils))  # In this list, see `take()`
        self._airfoils = airfoils  # For the names in `OptiSol.validity_report()`
        self._own_aerodynamics = {
            i: af for i, af in enumerate(airfoils) if _has_own_aerodynamics(af)
        }
        if self._own_aerodynamics:
            stand_in = Airfoil("naca0012")
            airfoils = [
                stand_in if i in self._own_aerodynamics else af
                for i, af in enumerate(airfoils)
            ]

        ### Normalize each distinct airfoil only once, since fitting Kulfan parameters is slow
        normalizations = {}
        for af in airfoils:
            if id(af) not in normalizations:
                normalization = af._normalize_to_kulfan_airfoil()
                self._validate(normalization["airfoil"])
                normalizations[id(af)] = normalization
        normalizations = [normalizations[id(af)] for af in airfoils]

        def stack(key):
            return np.array([n[key] for n in normalizations])

        self.name = "Airfoil stack"
        self._normalization: dict[str, Any] = {  # As `Airfoil._normalize_to_kulfan_airfoil()`
            "airfoil": _KulfanAirfoilStack([n["airfoil"] for n in normalizations]),
            "x_translation": stack("x_translation"),
            "y_translation": stack("y_translation"),
            "scale_factor": stack("scale_factor"),
            "rotation_angle_deg": stack("rotation_angle_deg"),
        }

    @staticmethod
    def _validate(airfoil: KulfanAirfoil) -> None:
        """Raise an error if NeuralFoil can't handle this airfoil."""
        if (
            np.length(airfoil.lower_weights) != 8
            or np.length(airfoil.upper_weights) != 8
            or airfoil.N1 != 0.5
            or airfoil.N2 != 1.0
        ):
            raise NotImplementedError(
                "NeuralFoil is only trained to handle Kulfan airfoils with 8 weights per side, "
                "N1 = 0.5 and N2 = 1.0."
            )

    def _normalize_to_kulfan_airfoil(self) -> dict[str, Any]:
        return self._normalization

    def take(self, indices: np.ndarray) -> "_AirfoilStack":
        """Return a stack with the airfoils at these indices, which can repeat (e.g., for many operating points)."""
        new = copy.copy(self)
        new._normalization = {
            k: v.take(indices) if k == "airfoil" else v[indices]
            for k, v in self._normalization.items()
        }
        new._indices = self._indices[indices]
        return new

    def _get_lift_with_derivatives(self, alpha_deg, Re, mach, **kwargs) -> tuple | None:
        """
        For numbers: the lift coefficient of `get_aero_from_neuralfoil()`, and its derivatives by the angle of attack up to
        `order` (1 to 3, in `kwargs`; 2 by default), from one run (see `KulfanAirfoil._get_lift_with_derivatives()`). None if some airfoils have their own
        method.
        """
        if self._own_aerodynamics or self._section_model is not None:
            return None
        n = self._normalization
        return n["airfoil"]._get_lift_with_derivatives(
            alpha_deg + n["rotation_angle_deg"], Re / n["scale_factor"], mach, **kwargs
        )

    def get_aero_from_neuralfoil(
        self, *, alpha_deg, Re, mach=0.0, control_surfaces=None, **kwargs
    ) -> dict[str, np.ndarray]:
        """
        See `Airfoil.get_aero_from_neuralfoil()`.

        An array has a value for each airfoil. The arguments in `kwargs` are the same for all of them.
        If some airfoils have their own method, this returns only the results that all of them have.
        With a `section_model`, these are its results, with "CD_wave" 0 and "analysis_confidence" 1 if it has none.
        """
        for key in ("wing_name", "chord"):  # Inputs of the `section_model`, which it may pass on
            kwargs.pop(key, None)
        if self._section_model is not None:
            plain = copy.copy(self)  # Whose `get_aero_from_neuralfoil()` the model can call
            plain._section_model = None
            n = len(self._indices)
            aero: dict[str, Any] = self._section_model(
                plain,
                alpha_deg=alpha_deg,
                Re=Re,
                mach=mach,
                control_surfaces=control_surfaces,
                **{key: value[self._indices] for key, value in self._section_inputs.items()},
                **kwargs,
            )
            for key in ("CL", "CD", "CM"):
                if key not in aero:
                    raise ValueError(f"The `section_model` must return {key!r}.")
            aero = {"CD_wave": 0.0, "analysis_confidence": 1.0, **aero}
            sectional = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")
            for key in sectional:
                if np.shape(aero[key]) not in ((), (1,), (n,)):
                    raise ValueError(
                        f"The `section_model` returned {key!r} of shape {np.shape(aero[key])} for {n} sections: it "
                        f"must be a number or an array of shape (1,) or ({n},)."
                    )
            return aero | {  # Other results as they are
                key: np.multiply(aero[key], np.ones(n))
                for key in sectional
                if np.shape(aero[key]) != (n,)
            }

        aero = super().get_aero_from_neuralfoil(
            alpha_deg=alpha_deg,
            Re=Re,
            mach=mach,
            control_surfaces=control_surfaces,
            **kwargs,
        )
        if len(self._own_aerodynamics) == 0:
            return aero

        def evaluate(airfoil, cases):
            """Call the own method of an airfoil. Values that are equal are one number, as it may expect that."""

            def take(values):
                if np.length(values) > 1:
                    values = values[cases]
                if np.is_number(values) and (
                    len(cases) == 1 or np.all(values == np.max(values))
                ):
                    return float(np.max(values))
                return values

            surfaces = [
                ControlSurface(
                    deflection_deg=take(surf.deflection_deg),
                    hinge_point=take(surf.hinge_point),
                    trailing_edge=surf.trailing_edge,
                )
                for surf in ([] if control_surfaces is None else control_surfaces)
            ]
            return airfoil.get_aero_from_neuralfoil(
                alpha_deg=take(alpha_deg),
                Re=take(Re),
                mach=take(mach),
                control_surfaces=[
                    surf
                    for surf in surfaces
                    if not np.is_number(surf.deflection_deg)
                    or np.any(surf.deflection_deg != 0)
                ],
                **_without_default_transition(
                    {k: take(v) if k in _NEURALFOIL_DEFAULTS else v for k, v in kwargs.items()}
                ),
            )

        def evaluate_checked(airfoil, cases, one_at_a_time=True):
            """`evaluate()`, whose results are checked."""
            try:
                own_aero = evaluate(airfoil, cases)
            except (TypeError, ValueError):
                if len(cases) == 1 or not one_at_a_time or np.is_symbolic([alpha_deg, Re, mach]):
                    raise
                # The method may take only numbers, as in `if alpha_deg > 10`. Then call it for one case at a time.
                results = [evaluate(airfoil, cases[[k]]) for k in range(len(cases))]
                own_aero = {
                    key: np.concatenate([np.atleast_1d(r[key]) for r in results])
                    for key in results[0]
                }

            for key in ("CL", "CD", "CM"):
                if key not in own_aero:
                    raise ValueError(
                        f"The `get_aero_from_neuralfoil()` of the airfoil {airfoil.name!r} must return {key!r}."
                    )
            for key, value in own_aero.items():
                if key in aero and np.length(value) not in (1, len(cases)):
                    raise ValueError(
                        f"The `get_aero_from_neuralfoil()` of the airfoil {airfoil.name!r} returned "
                        f"{np.length(value)} values of {key!r} for {len(cases)} operating point(s). For several "
                        f"values, give as many operating points, such as `alpha_deg=np.full({np.length(value)}, 3.0)`."
                    )
            return {"CD_wave": 0.0, "analysis_confidence": 1.0, **own_aero}

        n = len(self._indices)
        own_results = []
        sections_of = {}  # Of each airfoil object with its own method: first one call for all of them, with arrays
        for i, airfoil in self._own_aerodynamics.items():
            sections_of.setdefault(id(airfoil), (airfoil, []))[1].append(i)
        for airfoil, sections in sections_of.values():
            cases = np.flatnonzero(np.isin(self._indices, sections))
            if len(sections) > 1 and len(cases) > 0:
                try:
                    own_results.append((cases, evaluate_checked(airfoil, cases, one_at_a_time=False)))
                    continue
                except (TypeError, ValueError):  # Such as with a value of its own for each operating point
                    pass
            for i in sections:  # Else one call for each section, as before AeroSandbox 5.0
                cases = np.flatnonzero(self._indices == i)
                if len(cases) > 0:
                    own_results.append((cases, evaluate_checked(airfoil, cases)))

        ### Put these in the place of the others
        index = np.arange(n)
        length = n
        for cases, _ in own_results:
            index[cases] = length + np.arange(len(cases))
            length += len(cases)
        return {
            key: np.concatenate(
                [values * np.ones(n)]
                + [
                    own_aero[key] * np.ones(len(cases))
                    for cases, own_aero in own_results
                ]
            )[index]
            for key, values in aero.items()
            if all(key in own_aero for _, own_aero in own_results)
        }


def _stack_control_surfaces(
    control_surfaces: list[list[ControlSurface]],
    n_op_points: int = 1,
) -> list[ControlSurface]:
    """
    Turn the control surfaces of N sections into a list for `_AirfoilStack`.

    Parameters
    ----------
    control_surfaces : list[list[ControlSurface]]
        For each section, its control surfaces.
    n_op_points : int
        The number of operating points. Deflections and hinge points can be different at each of
        these, if they are arrays.

    Returns
    -------
    list[ControlSurface]
        Control surfaces whose deflections and hinge points are arrays, with one value for each
        section and operating point: first all operating points of the first section. A section with
        fewer surfaces than others gets zero deflections.
    """

    def stack(values):
        return np.concatenate([value * np.ones(n_op_points) for value in values])

    stacked = []
    for trailing_edge in (True, False):
        none = ControlSurface(deflection_deg=0)
        surfaces = [
            [s for s in surfs if s.trailing_edge == trailing_edge]
            for surfs in control_surfaces
        ]
        for i in range(max(len(surfs) for surfs in surfaces)):
            slot = [surfs[i] if i < len(surfs) else none for surfs in surfaces]
            stacked.append(
                ControlSurface(
                    deflection_deg=stack([surf.deflection_deg for surf in slot]),
                    hinge_point=stack([surf.hinge_point for surf in slot]),
                    trailing_edge=trailing_edge,
                )
            )
    return stacked


def _stack_control_surfaces_of_points(
    control_surfaces: list[list[ControlSurface]],
    n_op_points: int,
) -> list[ControlSurface]:
    """
    `_stack_control_surfaces()`, but in the order of `np.tile()`: all N sections of the first operating point, then all of
    the next, as the lifting lines stack their sections. A deflection that is a vector has one value for each point,
    as the analyses that take a batch of deflections get it (`_takes_batches_of_deflections`). Where `n_op_points` is a
    multiple of their length, the points repeat, as the samples of the maximum lift repeat them.
    """

    surfaces = [surface for surfs in control_surfaces for surface in surfs]
    if all(np.ndim(s.deflection_deg) == 0 and np.ndim(s.hinge_point) == 0 for s in surfaces):
        return _stack_control_surfaces(control_surfaces * n_op_points)  # The same for each point
    n_points = max(np.length(x) for s in surfaces for x in (s.deflection_deg, s.hinge_point) if np.ndim(x) > 0)

    def point_after_point(x):  # The stack has all points of a section after each other
        x = np.reshape(np.transpose(np.reshape(x, (len(control_surfaces), n_points))), -1)
        return np.concatenate([x] * (n_op_points // n_points))

    return [
        ControlSurface(
            deflection_deg=point_after_point(surface.deflection_deg),
            hinge_point=point_after_point(surface.hinge_point),
            trailing_edge=surface.trailing_edge,
        )
        for surface in _stack_control_surfaces(control_surfaces, n_points)
    ]
