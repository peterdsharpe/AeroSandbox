import copy

import aerosandbox.numpy as np
from aerosandbox.geometry import Airfoil, ControlSurface, KulfanAirfoil


class _KulfanAirfoilStack(KulfanAirfoil):
    """Several normalized airfoils, stored as one with an array for each Kulfan parameter."""

    def __init__(self, airfoils: list[KulfanAirfoil], camber_scales: np.ndarray):
        lower_weights = [
            np.array([af.lower_weights[i] for af in airfoils]) for i in range(8)
        ]
        upper_weights = [
            np.array([af.upper_weights[i] for af in airfoils]) for i in range(8)
        ]
        # To scale the camber alone, shift both surfaces by the same amount.
        shifts = [
            (camber_scales - 1) * (lower + upper) / 2
            for lower, upper in zip(lower_weights, upper_weights)
        ]
        super().__init__(
            name="Airfoil stack",
            lower_weights=[w + shift for w, shift in zip(lower_weights, shifts)],
            upper_weights=[w + shift for w, shift in zip(upper_weights, shifts)],
            leading_edge_weight=camber_scales
            * np.array([af.leading_edge_weight for af in airfoils]),
            TE_thickness=np.array([af.TE_thickness for af in airfoils]),
        )
        self._max_thickness = np.array([af.max_thickness() for af in airfoils])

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
        return new


class _AirfoilStack(Airfoil):
    """
    Several airfoils, whose aerodynamics are evaluated together, in one call of NeuralFoil.

    For the N sections of a wing, this is much faster than N calls, most of all if the inputs are
    CasADi types. The results are the same.
    """

    def __init__(
        self, airfoils: list[Airfoil], camber_scales: np.ndarray | None = None
    ):
        """
        Stack airfoils.

        Parameters
        ----------
        airfoils : list[Airfoil]
            The N airfoils.
        camber_scales : np.ndarray | None
            Factors, by which to scale the camber of each airfoil, but not its thickness. By
            default, 1.
        """
        if camber_scales is None:
            camber_scales = np.ones(len(airfoils))

        ### Normalize each distinct airfoil only once, since fitting Kulfan parameters is slow
        normalizations = {}
        for af in airfoils:
            if id(af) not in normalizations:
                normalization = af.normalize(return_dict=True)
                if not isinstance(af, KulfanAirfoil):
                    normalization["airfoil"] = normalization[
                        "airfoil"
                    ].to_kulfan_airfoil(
                        n_weights_per_side=8,
                        normalize_coordinates=False,  # No need to redo this
                    )
                self._validate(normalization["airfoil"])
                normalizations[id(af)] = normalization
        normalizations = [normalizations[id(af)] for af in airfoils]

        def stack(key):
            return np.array([n[key] for n in normalizations])

        self.name = "Airfoil stack"
        self._normalization = {
            "airfoil": _KulfanAirfoilStack(
                [n["airfoil"] for n in normalizations], camber_scales=camber_scales
            ),
            "x_translation": stack("x_translation"),
            "y_translation": stack("y_translation") * camber_scales,
            "scale_factor": stack("scale_factor"),
            "rotation_angle": stack("rotation_angle") * camber_scales,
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

    def normalize(self, return_dict: bool = False):
        if return_dict:
            return self._normalization
        return self._normalization["airfoil"]

    def take(self, indices: np.ndarray) -> "_AirfoilStack":
        """Return a stack with the airfoils at these indices, which can repeat (e.g., for many operating points)."""
        new = copy.copy(self)
        new._normalization = {
            k: v.take(indices) if k == "airfoil" else v[indices]
            for k, v in self._normalization.items()
        }
        return new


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
        none = ControlSurface(deflection=0)
        surfaces = [
            [s for s in surfs if s.trailing_edge == trailing_edge]
            for surfs in control_surfaces
        ]
        for i in range(max(len(surfs) for surfs in surfaces)):
            slot = [surfs[i] if i < len(surfs) else none for surfs in surfaces]
            stacked.append(
                ControlSurface(
                    deflection=stack([surf.deflection for surf in slot]),
                    hinge_point=stack([surf.hinge_point for surf in slot]),
                    trailing_edge=trailing_edge,
                )
            )
    return stacked
