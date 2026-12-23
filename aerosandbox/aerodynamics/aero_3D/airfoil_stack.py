import aerosandbox.numpy as np
from aerosandbox.geometry import Airfoil, ControlSurface, KulfanAirfoil


class _KulfanAirfoilStack(KulfanAirfoil):
    """Several normalized airfoils, stored as one with an array for each Kulfan parameter."""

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
        self._max_thickness = np.array([af.max_thickness() for af in airfoils])

    def to_kulfan_airfoil(self, **kwargs) -> "_KulfanAirfoilStack":
        return self

    def max_thickness(self) -> np.ndarray:
        return self._max_thickness


class _AirfoilStack(Airfoil):
    """
    Several airfoils, whose aerodynamics are evaluated together, in one call of NeuralFoil.

    For the N sections of a wing, this is much faster than N calls, most of all if the inputs are
    CasADi types. The results are the same.
    """

    def __init__(self, airfoils: list[Airfoil]):
        """
        Stack airfoils.

        Parameters
        ----------
        airfoils : list[Airfoil]
            The N airfoils.
        """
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
            "airfoil": _KulfanAirfoilStack([n["airfoil"] for n in normalizations]),
            "x_translation": stack("x_translation"),
            "y_translation": stack("y_translation"),
            "scale_factor": stack("scale_factor"),
            "rotation_angle": stack("rotation_angle"),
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


def _stack_control_surfaces(
    control_surfaces: list[list[ControlSurface]],
) -> list[ControlSurface]:
    """
    Turn the control surfaces of N sections into a list for `_AirfoilStack`.

    Parameters
    ----------
    control_surfaces : list[list[ControlSurface]]
        For each section, its control surfaces.

    Returns
    -------
    list[ControlSurface]
        Control surfaces whose deflections and hinge points are arrays, with one value for each
        section. A section with fewer surfaces than others gets zero deflections.
    """
    none = ControlSurface(deflection=0)
    n_surfaces = max(len(surfs) for surfs in control_surfaces)
    padded = [[*s, *[none] * (n_surfaces - len(s))] for s in control_surfaces]
    return [
        ControlSurface(
            deflection=np.array([surfs[i].deflection for surfs in padded]),
            hinge_point=np.array([surfs[i].hinge_point for surfs in padded]),
        )
        for i in range(n_surfaces)
    ]
