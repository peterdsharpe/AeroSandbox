import copy
import inspect
import warnings
from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.common import are_known_to_be_equal
from aerosandbox.geometry import Airfoil, ControlSurface, KulfanAirfoil, WingXSec
from aerosandbox.geometry.airfoil.kulfan_airfoil import _VariableBlend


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


def _probe_section_model(analysis) -> dict | None:
    """
    Return the results of the `section_model` of a lifting-line analysis for one section of each wing, at plain numbers:
    the arrays that the function holds, such as unknowns of an `Opti`, show in them, as they do nowhere else. None if the
    analysis has no model. The solvers work with numbers, so tensors of PyTorch or JAX that it holds raise an error.
    """
    if analysis.section_model is None:
        return None
    names = [wing.name for wing in analysis.airplane.wings]
    n = len(names)
    stand_in = KulfanAirfoil("Stand-in", lower_weights=-0.1 * onp.ones(8), upper_weights=0.15 * onp.ones(8))
    results = _AirfoilStack([stand_in] * n, analysis.section_model, names).get_aero_from_neuralfoil(
        alpha_deg=onp.full(n, 2.0),
        Re=onp.full(n, 1e6),
        mach=onp.zeros(n),
        control_surfaces=[],
        n_crit=analysis.n_crit,
        xtr_upper=analysis.xtr_upper,
        xtr_lower=analysis.xtr_lower,
    )
    if np.library_of(results) in ("torch", "jax"):
        raise TypeError(
            f"The `section_model` of this {type(analysis).__name__} holds tensors of {np.library_of(results)}, but its solver "
            "works with numbers. Give the tensors in the airplane or the operating point, or use `AeroBuildup`."
        )
    return results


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
    if are_known_to_be_equal(a, b):
        return a
    weight_a = (1 - span_fraction) * xsec_a.chord
    weight_b = span_fraction * xsec_b.chord
    airfoil = _VariableBlend(a, b, weight_b / (weight_a + weight_b + 1e-100))
    if (
        _has_own_aerodynamics(a) or _has_own_aerodynamics(b)
    ) and not _has_own_aerodynamics(airfoil):
        warnings.warn(
            "The `get_aero_from_neuralfoil()` that you wrote for an airfoil is ignored between two "
            "cross-sections with different airfoils, since the blend of the two does not have it. Use "
            "the same airfoil object, or a subclass of `Airfoil`, for both.",
            stacklevel=3,
        )
    return airfoil


def _get_airfoils_of_strips(wing, ratio: int, spacing_function) -> list[Airfoil]:
    """
    Return the airfoil in the middle of each section with a span, from root to tip, of the wing after
    `wing.subdivide_sections(ratio, spacing_function)`, or of the wing itself if `ratio` is 1.
    """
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
        super().__init__(
            name="Airfoil stack",
            lower_weights=[
                np.array([af.lower_weights[i] for af in airfoils]) for i in range(8)
            ],
            upper_weights=[
                np.array([af.upper_weights[i] for af in airfoils]) for i in range(8)
            ],
            leading_edge_weight=np.array([af.leading_edge_weight for af in airfoils]),
            TE_thickness=np.array([af.TE_thickness for af in airfoils]),
        )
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

    def to_kulfan_airfoil(self, **kwargs) -> "_KulfanAirfoilStack":
        return self

    def max_thickness(self) -> np.ndarray:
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

    _section_model: Callable | None = None
    _wing_names: onp.ndarray | None = None

    def __init__(
        self,
        airfoils: list[Airfoil],
        section_model: Callable | None = None,
        wing_names: list[str] | None = None,
    ):
        """
        Stack airfoils.

        Parameters
        ----------
        airfoils : list[Airfoil]
            The N airfoils.
        section_model : Callable | None
            The `section_model` of the analysis, which then gives the results of `get_aero_from_neuralfoil()`.
        wing_names : list[str] | None
            The name of the wing of each airfoil, which the `section_model` gets as `wing_name`.
        """
        self._section_model = section_model
        self._wing_names = None if wing_names is None else onp.asarray(wing_names)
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
        self._normalization = {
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

    def _normalize_to_kulfan_airfoil(self) -> dict:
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
        kwargs.pop("wing_name", None)  # An input of the `section_model`, which it may pass on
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
                wing_name=None if self._wing_names is None else self._wing_names[self._indices],
                **kwargs,
            )
            for key in ("CL", "CD", "CM"):
                if key not in aero:
                    raise ValueError(f"The `section_model` must return {key!r}.")
            aero = {"CD_wave": 0.0, "analysis_confidence": 1.0, **aero}
            sectional = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")
            for key in sectional:
                if np.length(aero[key]) not in (1, n):
                    raise ValueError(
                        f"The `section_model` returned {np.length(aero[key])} values of {key!r} for {n} sections."
                    )
            return aero | {  # Other results as they are
                key: np.multiply(aero[key], np.ones(n))
                for key in sectional
                if np.length(aero[key]) == 1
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

        n = len(self._indices)
        own_results = []
        for i, airfoil in self._own_aerodynamics.items():
            cases = np.flatnonzero(self._indices == i)
            if len(cases) == 0:
                continue

            try:
                own_aero = evaluate(airfoil, cases)
            except (TypeError, ValueError):
                if len(cases) == 1 or np.is_symbolic([alpha_deg, Re, mach]):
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
            own_results.append(
                (cases, {"CD_wave": 0.0, "analysis_confidence": 1.0, **own_aero})
            )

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
