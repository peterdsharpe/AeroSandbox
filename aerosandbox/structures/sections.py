import itertools
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from typing import Any

import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject, _Default
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.wing import _airfoil_key, _cached
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.structures.buckling import (
    thin_walled_tube_crippling_buckling_critical_load,
)


def _signs(x: Vectorizable) -> tuple[Vectorizable, ...]:
    """
    The cases of a load that the section must carry. A load that is a plain number or a NumPy array
    gives one, its magnitude: each stress rises with the magnitude of each load, and the magnitude
    of a number has no kink in the variables. A load that can carry derivatives (an unknown of an
    `Opti`, or a PyTorch or JAX array) gives two, the load and its negative, each smooth where the
    load changes sign; so the number of cases is the same under tracing, as by `jax.jit()`.
    """
    if np.is_number(x):
        return (np.abs(x),)
    # As the attributes of objects: so that a tensor of PyTorch works with NumPy arrays
    x = np.adopt(x)
    return x, -x


def _is_zero(x: Vectorizable) -> bool:
    """
    Whether a load is a plain number or NumPy array that is zero everywhere. Then the cases that differ only in what it
    multiplies are the same, and are given once: the points of a section at which its stress is largest, and in a
    square, the two signs of a shear that adds to it. Otherwise, each would be the same row twice in an optimization.
    """
    return np.is_number(x) and not np.any(x)


def _cases(f, *alternatives) -> list[Vectorizable]:
    """Give `f(*choice)` for each choice of one of the alternatives for each argument: the cases of a stress."""
    return [f(*choice) for choice in itertools.product(*alternatives)]


def _stack(cases: list[Vectorizable]) -> Vectorizable:
    """Stack the cases along a new last axis."""
    return np.stack(np.broadcast_arrays(*cases), axis=-1)


# (Without `eq=False`, `==` would fail for arrays.)
@dataclass(eq=False)
class Material(AeroSandboxObject):
    """
    A material, isotropic by default.

    Attributes
    ----------
    elastic_modulus : float
        The elastic modulus along the span, E [Pa].
    shear_modulus : float
        The shear modulus, G [Pa].
    density : float
        The density [kg/m^3].
    axial_strength : float
        The allowable stress along the span, in tension, and in compression unless
        `compressive_strength` is given [Pa]. Safety factors are up to you.
    shear_strength : float
        The allowable shear stress [Pa].
    transverse_modulus : float | None
        The elastic modulus across the span, for buckling [Pa]. By default, the same as along it: it
        then follows `elastic_modulus`.
    poissons_ratio : float
        Poisson's ratio, for buckling: the strain across the span due to stress along the span [-].
    compressive_strength : float | None
        The allowable compressive stress along the span [Pa], by keyword; by default (None), it
        follows `axial_strength`. Pultruded carbon and balsa are much weaker in compression than in
        tension. Where a section knows the sign of a stress, it divides by the strength of that sign;
        where it does not (`TubeSection`, `BoxSection`, `IBeamSection`, which are symmetric, and
        `SkinSection`, which takes both sides for either sign), by the lower of the two. Experimental:
        its name and meaning may change in any 5.x release.

    Examples
    --------
    Aluminum 7075-T6, with yield strengths:

    >>> aluminum = Material(
    >>>     elastic_modulus=71e9, shear_modulus=27e9, density=2810,
    >>>     axial_strength=460e6, shear_strength=270e6, poissons_ratio=0.33,
    >>> )
    """

    elastic_modulus: float
    shear_modulus: float
    density: float
    axial_strength: float
    shear_strength: float
    transverse_modulus: _Default[float] = _Default(lambda self: self.elastic_modulus)  # Given, or None: the elastic modulus
    poissons_ratio: float = 0.3
    _: KW_ONLY
    compressive_strength: _Default[float] = _Default(lambda self: self.axial_strength)  # Given, or None: axial_strength

    @property
    def _weaker_axial_strength(self):
        """The lower of the strengths in tension and compression, for stresses whose sign is not known."""
        given = self.__dict__.get("compressive_strength")
        return self.axial_strength if given is None else np.fmin(self.axial_strength, given)

    @property
    def _poissons_ratio_squared(self) -> float:
        """The product of the two Poisson's ratios. Their ratio is that of the two moduli."""
        return self.poissons_ratio**2 * self.transverse_modulus / self.elastic_modulus

    def _get_plate_buckling_stresses(
        self, width: Vectorizable, thickness: Vectorizable
    ) -> dict[str, Vectorizable]:
        """
        Get the stresses at which a long plate buckles, with its sides along the span [Pa].

        The plies are taken to be spread evenly through the thickness. For an isotropic material, these
        are those of `plate_buckling_critical_load()`.

        Parameters
        ----------
        width : Vectorizable
            The width of the plate [m].
        thickness : Vectorizable
            Its thickness [m].

        Returns
        -------
        dict[str, Vectorizable]
            With both sides simply supported:

            - 'compression' and 'shear' : from Stroud and Agranoff, "Minimum-Mass Design of Filamentary
              Composite Panels Under Combined Loads", NASA TN D-8257, 1976, Table III, Eqs. 24 to 27.
            - 'bending' : the largest stress, for bending in the plane of the plate. For an isotropic
              plate, this is 23.9 / 4 times that in compression (Timoshenko and Gere, "Theory of Elastic
              Stability", 2nd ed., 1961, Section 9.6). For laminates, we use the same ratio.

            With one side simply supported and the other one free:

            - 'compression_with_free_side' : 12 * D66 / width^2, as a force per width. The plate then
              twists without bending.
        """
        # The bending stiffnesses are D11 = Q11 * thickness^3 / 12, etc.
        Q11 = self.elastic_modulus / (1 - self._poissons_ratio_squared)
        Q22 = self.transverse_modulus / (1 - self._poissons_ratio_squared)
        Q12 = self.poissons_ratio * Q22
        Q66 = self.shear_modulus

        theta = np.sqrt(Q11 * Q22) / (Q12 + 2 * Q66)
        shear = np.where(
            theta > 1,
            (Q11 * Q22**3) ** 0.25 * (8.125 + 5.045 / theta),
            np.sqrt(Q22 * (Q12 + 2 * Q66)) * (11.7 + 0.532 * theta + 0.938 * theta**2),
        )
        compression = 2 * np.pi**2 * (np.sqrt(Q11 * Q22) + Q12 + 2 * Q66)
        return {
            name: coefficient / 12 * (thickness / width) ** 2
            for name, coefficient in {
                "compression": compression,
                "bending": 23.9 / 4 * compression,
                "shear": 4 * shear,
                "compression_with_free_side": 12 * Q66,
            }.items()
        }

    @property
    def _shell_buckling_modulus(self) -> float:
        """
        The modulus of the isotropic tube that buckles at the same axial stress.

        For an orthotropic shell, E is replaced by the geometric mean of the two moduli, times a
        factor of at most 1 for a low shear modulus (Vinson and Sierakowski, "The Behavior of
        Structures Composed of Composite Materials", 2nd ed., 2002, Chapter 5).
        """
        mean_modulus = np.sqrt(self.elastic_modulus * self.transverse_modulus)
        shear_ratio = (
            2
            * self.shear_modulus
            * (1 + np.sqrt(self._poissons_ratio_squared))
            / mean_modulus
        )
        return mean_modulus * np.sqrt(np.fmin(1, shear_ratio))


def laminate(
    fraction_0: float,
    fraction_45: float,
    allowable_strain: float,
    E1: float = 126e9,
    E2: float = 11e9,
    G12: float = 6.6e9,
    nu12: float = 0.28,
    density: float = 1600.0,
) -> Material:
    """
    Get the equivalent material of a laminate of unidirectional plies, such as carbon fiber.

    The plies lie along the span (0 degrees), at 45 and -45 degrees in equal numbers, and across the
    span (90 degrees), and are spread evenly through the thickness. The stiffnesses follow from
    classical laminate theory (e.g., Jones, "Mechanics of Composite Materials", 2nd ed., 1999,
    Chapter 4). The default ply is AS4/3501-6 carbon/epoxy, with the stiffnesses in Table 1 of
    Soden, Hinton and Kaddour, "Lamina properties, lay-up configurations and loading conditions for a
    range of fibre-reinforced composite laminates", Composites Science and Technology 58, 1998.

    Parameters
    ----------
    fraction_0 : float
        The fraction of the plies that lie along the span. These carry bending. [-]
    fraction_45 : float
        The fraction of the plies that lie at 45 or -45 degrees. These carry shear and torsion. The
        plies that remain lie at 90 degrees. [-]
    allowable_strain : float
        The largest strain in the fibers [-]. Undamaged coupons of carbon fiber break at about 0.010
        to 0.015, but designs use much less, often 0.003 to 0.005, to allow for impact damage, holes,
        heat and moisture.
    E1, E2, G12 : float
        The elastic moduli of a ply along and across its fibers, and its shear modulus [Pa].
    nu12 : float
        The Poisson's ratio of a ply: the strain across the fibers due to stress along them [-].
    density : float
        The density [kg/m^3].

    Returns
    -------
    Material
        The equivalent material. The shear strength is that at which the fibers at 45 degrees reach
        the allowable strain, where the strain along the fibers is half of the shear strain.

    Examples
    --------
    >>> laminate(fraction_0=0.6, fraction_45=0.3, allowable_strain=0.004)
    """
    fraction_90 = 1 - fraction_0 - fraction_45
    if not np.is_symbolic([fraction_0, fraction_45]) and (
        np.any(np.fmin(np.fmin(fraction_0, fraction_45), fraction_90) < -1e-9)
    ):
        raise ValueError(
            "`fraction_0` and `fraction_45` must not be negative, nor add up to more than 1."
        )

    ### Stiffnesses of a ply
    nu21 = nu12 * E2 / E1
    Q11 = E1 / (1 - nu12 * nu21)
    Q22 = E2 / (1 - nu12 * nu21)
    Q12 = nu12 * Q22
    Q66 = G12

    ### Average over the plies. Those at 45 and -45 degrees cancel each other's coupling terms.
    Qxx_45 = (Q11 + Q22 + 2 * Q12) / 4 + Q66
    Qxy_45 = (Q11 + Q22 + 2 * Q12) / 4 - Q66
    Qss_45 = (Q11 + Q22 - 2 * Q12) / 4

    Axx = fraction_0 * Q11 + fraction_90 * Q22 + fraction_45 * Qxx_45
    Ayy = fraction_0 * Q22 + fraction_90 * Q11 + fraction_45 * Qxx_45
    Axy = (fraction_0 + fraction_90) * Q12 + fraction_45 * Qxy_45
    Ass = (fraction_0 + fraction_90) * Q66 + fraction_45 * Qss_45

    elastic_modulus = Axx - Axy**2 / Ayy

    return Material(
        elastic_modulus=elastic_modulus,
        shear_modulus=Ass,
        density=density,
        axial_strength=elastic_modulus * allowable_strain,
        shear_strength=Ass * 2 * allowable_strain,
        transverse_modulus=Ayy - Axy**2 / Axx,
        poissons_ratio=Axy / Ayy,
    )


class _Section(AeroSandboxObject):
    """
    A cross-section of a spar or a wing. Its dimensions can be arrays, with one value per station.

    Attributes
    ----------
    area : Vectorizable
        The area of the material [m^2].
    mass_per_length : Vectorizable
        The mass per length [kg/m].
    EI, EI_chordwise : Vectorizable
        The stiffness in up-and-down and in fore-and-aft bending [N m^2].
    GJ : Vectorizable
        The stiffness in torsion [N m^2].

    These follow the dimensions and materials: they are computed from them where they are read, and can't be set.
    """

    _derived_in_old_versions = ("area", "mass_per_length", "EI", "EI_chordwise", "GJ")

    def _get_properties(self) -> dict[str, Vectorizable]:
        """Compute the area, the mass per length and the stiffnesses, and what the stresses need, from the inputs."""
        raise NotImplementedError

    @property
    def area(self) -> Vectorizable:
        """The area of the material [m^2]."""
        return self._get_properties()["area"]

    @property
    def mass_per_length(self) -> Vectorizable:
        """The mass per length [kg/m]."""
        return self._get_properties()["mass_per_length"]

    @property
    def EI(self) -> Vectorizable:
        """The stiffness in up-and-down bending [N m^2]."""
        return self._get_properties()["EI"]

    @property
    def EI_chordwise(self) -> Vectorizable:
        """The stiffness in fore-and-aft bending [N m^2]."""
        return self._get_properties()["EI_chordwise"]

    @property
    def GJ(self) -> Vectorizable:
        """The stiffness in torsion [N m^2]."""
        return self._get_properties()["GJ"]

    def get_stresses(
        self,
        bending_moment: Vectorizable = 0.0,
        shear: Vectorizable = 0.0,
        torque: Vectorizable = 0.0,
        chordwise_bending_moment: Vectorizable = 0.0,
    ) -> dict[str, Vectorizable]:
        """
        Compute the largest stresses in the section, under given loads.

        Parameters
        ----------
        bending_moment : Vectorizable
            The moment in up-and-down bending [Nm].
        shear : Vectorizable
            The vertical shear force [N].
        torque : Vectorizable
            The torque [Nm].
        chordwise_bending_moment : Vectorizable
            The moment in fore-and-aft bending [Nm].

        Returns
        -------
        dict[str, Vectorizable]
            The magnitudes of the largest stresses along the span and of the largest shear stresses
            [Pa]. The keys depend on the type of section. Each is the largest of several cases, so
            it has a kink where two cases are equal, e.g., where a moment that can carry
            derivatives changes sign: for reports, not for constraints. For constraints, use
            `get_failure_indices()`.
        """
        return {
            key: np.max(_stack(cases), axis=-1)
            for key, cases in self._get_stress_cases(
                self._get_properties(),
                bending_moment,
                shear,
                torque,
                chordwise_bending_moment,
            ).items()
        }

    def _get_stress_cases(
        self, p, bending_moment, shear, torque, chordwise_bending_moment
    ) -> dict[str, list[Vectorizable]]:
        """
        Compute the stresses of `get_stresses()` in each case: for each case of each load that
        `_signs()` gives, and at each point of the section where the largest stress can be. Each
        case is smooth. `p` is `_get_properties()`.
        """
        raise NotImplementedError

    def get_failure_indices(
        self,
        bending_moment: Vectorizable = 0.0,
        shear: Vectorizable = 0.0,
        torque: Vectorizable = 0.0,
        chordwise_bending_moment: Vectorizable = 0.0,
    ) -> dict[str, Vectorizable]:
        """
        Compute how close the section is to each way of failing, under given loads.

        Each index must be at most 1. To include a safety factor, multiply the loads by it. The
        parameters are those of `get_stresses()`.

        Each index has a last axis more than the loads and the dimensions: one entry for each case,
        that is, for each point of the section where the largest stress can be, and for each case of
        each load: one per load that is a plain number or a NumPy array (by its magnitude); two (the
        load and its negative) per load that can carry derivatives: an unknown of an `Opti`, or a
        PyTorch or JAX array (a section must carry a moment that changes sign both ways). No case
        comes twice: a load that is a plain number or NumPy array that is zero everywhere, such as
        the default 0, leaves out the cases that differ only in what it multiplies (the points of a
        `SkinSection` that a moment bends, its skin and its webs that the torque twists), and in a
        buckling index, which squares the shear, the second sign of a shear that adds to it. (An
        array of torques with some zero elements keeps two equal cases there.) Each
        entry is smooth, so in an optimization, constrain all of them: `opti.subject_to(index <= 1)`.
        The index of the worst case, for reports, is `np.max(index, axis=-1)`; it has a kink where
        two cases are equal, such as where a moment that can carry derivatives changes sign, so it
        is not for constraints.

        Returns
        -------
        dict[str, Vectorizable]
            The stresses divided by the strengths, and an index for each buckling mode. The keys
            depend on the type of section. In all buckling formulas, the walls are taken to be long.
        """
        raise NotImplementedError


class TubeSection(_Section):
    """
    A round tube.

    Attributes
    ----------
    area, mass_per_length, EI, EI_chordwise, GJ : Vectorizable
        The area [m^2], mass per length [kg/m], and stiffnesses [N m^2].

    Examples
    --------
    >>> aluminum = Material(
    >>>     elastic_modulus=71e9, shear_modulus=27e9, density=2810,
    >>>     axial_strength=460e6, shear_strength=270e6, poissons_ratio=0.33,
    >>> )
    >>> section = TubeSection(diameter=0.1, wall_thickness=1e-3, material=aluminum)
    >>> section.EI, section.GJ, section.mass_per_length
    >>> section.get_failure_indices(bending_moment=1000, torque=200)
    """

    def __init__(
        self,
        diameter: Vectorizable,
        wall_thickness: Vectorizable,
        material: Material,
    ):
        """
        Define a tube.

        Parameters
        ----------
        diameter : Vectorizable
            The mean of the inner and outer diameter [m], as in `TubeSparBendingStructure`.
        wall_thickness : Vectorizable
            The wall thickness [m].
        material : Material
            The material.
        """
        self.diameter = diameter
        self.wall_thickness = wall_thickness
        self.material = material

    def _get_properties(self):
        material = self.material
        area = np.pi * self.diameter * self.wall_thickness
        moment_of_inertia = area * (self.diameter**2 + self.wall_thickness**2) / 8
        EI = material.elastic_modulus * moment_of_inertia
        return {
            "area": area,
            "mass_per_length": material.density * area,
            "EI": EI,
            "EI_chordwise": EI,
            "GJ": material.shear_modulus * 2 * moment_of_inertia,
        }

    def _get_stress_cases(
        self, p, bending_moment, shear, torque, chordwise_bending_moment
    ):
        outer_radius = (self.diameter + self.wall_thickness) / 2
        moment_of_inertia = p["EI"] / self.material.elastic_modulus
        # Bounded derivatives at zero moment: the floor is a strain of 2^-26 (the square root of the precision of float64:
        # 1 kPa in aluminum), at any size and in either precision. The squares are of stresses, which stay normal in float32.
        per_moment = outer_radius / moment_of_inertia
        axial = np.sqrt(
            (np.adopt(bending_moment) * per_moment) ** 2
            + (np.adopt(chordwise_bending_moment) * per_moment) ** 2
            + (2.0**-26 * self.material.elastic_modulus) ** 2
        )
        # Torsion and the vertical shear add at one side of the tube, and subtract at the other
        return {
            "axial": [axial],
            "shear": _cases(
                lambda T, V: (
                    T * outer_radius / (2 * moment_of_inertia) + 2 * V / p["area"]
                ),
                _signs(torque),
                _signs(shear),
            ),
        }

    def get_failure_indices(
        self, bending_moment=0.0, shear=0.0, torque=0.0, chordwise_bending_moment=0.0
    ):
        p = self._get_properties()
        stresses = self._get_stress_cases(
            p, bending_moment, shear, torque, chordwise_bending_moment
        )
        material = self.material
        radius = self.diameter / 2
        # The thinner the wall, the earlier real tubes buckle. For thin walls, the lower bound on test
        # data in NASA SP-8007, "Buckling of Thin-Walled Circular Cylinders", 1968, Eqs. 4 and 5, is
        # below the recommended value of the function.
        thin_wall_factor = 1 - 0.901 * (
            1 - np.exp(-np.sqrt(radius / self.wall_thickness) / 16)
        )
        axial_buckling_stress = (
            thin_walled_tube_crippling_buckling_critical_load(
                elastic_modulus=material._shell_buckling_modulus,
                wall_thickness=self.wall_thickness,
                radius=radius,
            )
            / p["area"]
            * np.fmin(1, 0.605 / 0.3 * thin_wall_factor)
        )
        # Torsion of a long tube: NASA SP-8007, Eqs. 27 and 28. Shorter tubes hold more. The tube
        # becomes oval, which bends its wall around the tube, and stretches it a bit along the tube. So
        # in a laminate, both moduli matter, but the transverse one matters most: minimizing Donnell's
        # equation for long waves gives these exponents.
        shear_buckling_stress = (
            0.67
            * (material.elastic_modulus * material.transverse_modulus**3) ** 0.25
            / (3 * np.sqrt(2) * (1 - material._poissons_ratio_squared) ** 0.75)
            * (self.wall_thickness / radius) ** 1.5
        )
        return {
            "axial_strength": _stack(
                [axial / material._weaker_axial_strength for axial in stresses["axial"]]
            ),
            "shear_strength": _stack(
                [shear / material.shear_strength for shear in stresses["shear"]]
            ),
            # The interaction is linear, as for axial compression and torsion in NASA SP-8007, Eq. 32
            "buckling": _stack(
                _cases(
                    lambda axial, shear: (
                        axial / axial_buckling_stress + shear / shear_buckling_stress
                    ),
                    stresses["axial"],
                    stresses["shear"],
                )
            ),
        }


class _CapsAndWebsSection(_Section):
    """Two horizontal caps, connected by one web (an I-beam) or two (a box)."""

    _n_webs: int
    # If given; see `__init__()`
    web_material = _Default(lambda self: self.cap_material)

    def __init__(
        self,
        width: Vectorizable,
        height: Vectorizable,
        cap_thickness: Vectorizable,
        web_thickness: Vectorizable,
        cap_material: Material,
        web_material: Material | None = None,
    ):
        """
        Define the section.

        Parameters
        ----------
        width : Vectorizable
            The width of the caps, that is, of the whole section [m].
        height : Vectorizable
            The height of the whole section, with the caps [m].
        cap_thickness : Vectorizable
            The thickness of each cap [m]. In an optimization, bound it to less than half of the
            height.
        web_thickness : Vectorizable
            The thickness of each web [m].
        cap_material : Material
            The material of the caps, e.g., a laminate with most plies along the span.
        web_material : Material | None
            The material of the webs, e.g., a laminate with most plies at 45 degrees. By default,
            that of the caps.
        """
        self.width = width
        self.height = height
        self.cap_thickness = cap_thickness
        self.web_thickness = web_thickness
        self.cap_material = cap_material
        self.web_material = web_material

    def _get_properties(self):
        width, height = self.width, self.height
        cap_thickness, web_thickness = self.cap_thickness, self.web_thickness
        cap_material, web_material = self.cap_material, self.web_material
        n = self._n_webs
        E_cap, E_web = cap_material.elastic_modulus, web_material.elastic_modulus
        web_height = height - 2 * cap_thickness

        # The webs of a box are flush with the sides of its caps
        web_offset = (width - web_thickness) / 2 if n == 2 else 0
        return {
            "area": 2 * width * cap_thickness + n * web_height * web_thickness,
            "mass_per_length": (
                cap_material.density * 2 * width * cap_thickness
                + web_material.density * n * web_height * web_thickness
            ),
            "EI": (
                E_cap * width * (height**3 - web_height**3) / 12
                + E_web * n * web_thickness * web_height**3 / 12
            ),
            "EI_chordwise": E_cap * 2 * cap_thickness * width**3 / 12
            + (
                E_web
                * n
                * web_height
                * web_thickness
                * (web_thickness**2 / 12 + web_offset**2)
            ),
            "GJ": self._get_GJ(),
        }

    def _get_GJ(self) -> Vectorizable:
        raise NotImplementedError

    def _get_shear_stresses_from_torsion(self, p, torque: Vectorizable):
        """Get the shear stress in the caps and in the webs [Pa]. `p` is `_get_properties()`."""
        raise NotImplementedError

    def _get_web_strains(self, p, bending_moment, chordwise_bending_moment):
        """
        Get the cases of the largest strains along the webs: from up-and-down bending, which bends
        each web in its own plane, and from fore-and-aft bending, which compresses the whole of one
        web of a box.
        """
        web_height = self.height - 2 * self.cap_thickness
        return (
            [M / p["EI"] * web_height / 2 for M in _signs(bending_moment)],
            [
                M / p["EI_chordwise"] * self.width / 2
                for M in _signs(chordwise_bending_moment)
            ]
            if self._n_webs == 2
            else [0],
        )

    def _get_stress_cases(
        self, p, bending_moment, shear, torque, chordwise_bending_moment
    ):
        E_cap = self.cap_material.elastic_modulus
        E_web = self.web_material.elastic_modulus
        web_height = self.height - 2 * self.cap_thickness

        # The shear stress in the webs is largest at the middle (V * Q / (I * t), with moduli)
        EQ = (
            E_cap
            * self.width
            * self.cap_thickness
            * (self.height - self.cap_thickness)
            / 2
            + E_web * self._n_webs * self.web_thickness * web_height**2 / 8
        )
        # At the corners of the caps, and, in the webs, where torsion and vertical shear add or subtract
        return {
            "cap_axial": _cases(
                lambda M, M_chordwise: (
                    E_cap
                    * (
                        M / p["EI"] * self.height / 2
                        + M_chordwise / p["EI_chordwise"] * self.width / 2
                    )
                ),
                _signs(bending_moment),
                _signs(chordwise_bending_moment),
            ),
            "web_axial": _cases(
                lambda bending, compression: E_web * (bending + compression),
                *self._get_web_strains(p, bending_moment, chordwise_bending_moment),
            ),
            "cap_shear": [
                self._get_shear_stresses_from_torsion(p, T)[0] for T in _signs(torque)
            ],
            "web_shear": _cases(
                lambda T, V: (
                    self._get_shear_stresses_from_torsion(p, T)[1]
                    + V * EQ / (p["EI"] * self._n_webs * self.web_thickness)
                ),
                _signs(torque),
                _signs(shear),
            ),
        }

    def get_failure_indices(
        self, bending_moment=0.0, shear=0.0, torque=0.0, chordwise_bending_moment=0.0
    ):
        p = self._get_properties()
        stresses = self._get_stress_cases(
            p, bending_moment, shear, torque, chordwise_bending_moment
        )

        ### Buckling. The stresses combine as in Eqs. 23 and 28 of NASA TN D-8257; see `Material`.
        # Squares need one sign of each case.
        if self._n_webs == 2:  # The webs support the caps at both sides
            critical = self.cap_material._get_plate_buckling_stresses(
                width=self.width, thickness=self.cap_thickness
            )
            cap_buckling = [
                axial / critical["compression"]
                + (stresses["cap_shear"][0] / critical["shear"]) ** 2
                for axial in stresses["cap_axial"]
            ]
        else:  # The web supports each half of a cap at one side
            critical = self.cap_material._get_plate_buckling_stresses(
                width=self.width / 2, thickness=self.cap_thickness
            )
            cap_buckling = [
                axial / critical["compression_with_free_side"]
                for axial in stresses["cap_axial"]
            ]

        E_web = self.web_material.elastic_modulus
        critical = self.web_material._get_plate_buckling_stresses(
            width=self.height - 2 * self.cap_thickness, thickness=self.web_thickness
        )
        bending_strains, compression_strains = self._get_web_strains(
            p, bending_moment, chordwise_bending_moment
        )
        web_buckling = _cases(
            lambda compression, web_shear: (
                E_web * compression / critical["compression"]
                + (E_web * bending_strains[0] / critical["bending"]) ** 2
                + (web_shear / critical["shear"]) ** 2
            ),
            compression_strains,
            # Torsion with each sign of the shear, which are the same where either is zero (`_is_zero`)
            stresses["web_shear"][: 1 if _is_zero(torque) or _is_zero(shear) else 2],
        )

        def divide(cases, strength):
            return _stack([case / strength for case in cases])

        return {
            "cap_axial_strength": divide(
                stresses["cap_axial"], self.cap_material._weaker_axial_strength
            ),
            "web_axial_strength": divide(
                stresses["web_axial"], self.web_material._weaker_axial_strength
            ),
            "cap_shear_strength": divide(
                stresses["cap_shear"], self.cap_material.shear_strength
            ),
            "web_shear_strength": divide(
                stresses["web_shear"], self.web_material.shear_strength
            ),
            "cap_buckling": _stack(cap_buckling),
            "web_buckling": _stack(web_buckling),
        }


class BoxSection(_CapsAndWebsSection):
    """
    A rectangular box, with a cap at the top and the bottom, and a web at the front and the back.

    Bending and vertical shear are those of a solid section with two materials, and torsion follows
    Bredt's formula for thin-walled cells.

    Attributes
    ----------
    area, mass_per_length, EI, EI_chordwise, GJ : Vectorizable
        The area [m^2], mass per length [kg/m], and stiffnesses [N m^2].

    Examples
    --------
    >>> section = BoxSection(
    >>>     width=0.1, height=0.05, cap_thickness=2e-3, web_thickness=1e-3,
    >>>     cap_material=laminate(fraction_0=0.8, fraction_45=0.2, allowable_strain=0.004),
    >>>     web_material=laminate(fraction_0=0, fraction_45=1, allowable_strain=0.004),
    >>> )
    >>> section.get_failure_indices(bending_moment=1000, shear=500)["cap_buckling"]
    """

    _n_webs = 2

    def _get_enclosed_area(self):
        return (self.width - self.web_thickness) * (self.height - self.cap_thickness)

    def _get_GJ(self):
        flexibility = 2 * (self.width - self.web_thickness) / (
            self.cap_thickness * self.cap_material.shear_modulus
        ) + 2 * (self.height - self.cap_thickness) / (
            self.web_thickness * self.web_material.shear_modulus
        )
        return 4 * self._get_enclosed_area() ** 2 / flexibility

    def _get_shear_stresses_from_torsion(self, p, torque):
        shear_flow = torque / (2 * self._get_enclosed_area())
        return shear_flow / self.cap_thickness, shear_flow / self.web_thickness


class IBeamSection(_CapsAndWebsSection):
    """
    An I-beam: a cap at the top and the bottom, and a web between them.

    An open section like this is very soft in torsion, so the wing's skin must carry the torque.

    Attributes
    ----------
    area, mass_per_length, EI, EI_chordwise, GJ : Vectorizable
        The area [m^2], mass per length [kg/m], and stiffnesses [N m^2].

    Examples
    --------
    >>> aluminum = Material(
    >>>     elastic_modulus=71e9, shear_modulus=27e9, density=2810,
    >>>     axial_strength=460e6, shear_strength=270e6, poissons_ratio=0.33,
    >>> )
    >>> section = IBeamSection(
    >>>     width=0.05, height=0.05, cap_thickness=2e-3, web_thickness=1e-3, cap_material=aluminum
    >>> )
    """

    _n_webs = 1

    def _get_GJ(self):
        web_height = self.height - 2 * self.cap_thickness
        return (
            self.cap_material.shear_modulus * 2 * self.width * self.cap_thickness**3
            + self.web_material.shear_modulus * web_height * self.web_thickness**3
        ) / 3

    def _get_shear_stresses_from_torsion(self, p, torque):
        twist_rate = torque / p["GJ"]
        return (
            twist_rate * self.cap_material.shear_modulus * self.cap_thickness,
            twist_rate * self.web_material.shear_modulus * self.web_thickness,
        )


class SkinSection(_Section):
    """
    A closed cell, formed by the skin of an airfoil: the whole airfoil, or a part of it, such as a
    D-box in front of the spar.

    The walls are thin. Torsion follows Bredt's formula for a single cell, and the stresses are those
    of bending and torsion; the vertical shear is left to the spar.

    To combine a skin with a spar, add their stiffnesses and masses. Each then carries a share of the
    bending moment in proportion to its `EI`, and a share of the torque in proportion to its `GJ`.

    Attributes
    ----------
    area, mass_per_length, EI, EI_chordwise, GJ : Vectorizable
        The area of the material [m^2], mass per length [kg/m], and stiffnesses [N m^2].
    enclosed_area : Vectorizable
        The area inside the cell [m^2].

    Examples
    --------
    A D-box, with a skin of 0.5 mm:

    >>> aluminum = Material(
    >>>     elastic_modulus=71e9, shear_modulus=27e9, density=2810,
    >>>     axial_strength=460e6, shear_strength=270e6, poissons_ratio=0.33,
    >>> )
    >>> section = SkinSection(
    >>>     airfoil=asb.Airfoil("naca2412"), chord=1.0, skin_thickness=0.5e-3, material=aluminum,
    >>>     x_over_c_end=0.3,
    >>> )
    """

    _derived_in_old_versions = (
        "enclosed_area",
        "_z_distances",
        "_x_distances",
        "_z_max",
        "_x_max",
    )

    def __init__(
        self,
        airfoil: Airfoil,
        chord: Vectorizable,
        skin_thickness: Vectorizable,
        material: Material,
        x_over_c_start: float = 0.0,
        x_over_c_end: float = 1.0,
        web_thickness: Vectorizable | None = None,
        panel_width: Vectorizable | None = None,
    ):
        """
        Define the cell.

        Parameters
        ----------
        airfoil : Airfoil
            The airfoil. Unlike the other parameters, its shape can't be an optimization variable.
        chord : Vectorizable
            The chord of the airfoil [m].
        skin_thickness : Vectorizable
            The thickness of the skin [m].
        material : Material
            The material of the skin and the webs.
        x_over_c_start, x_over_c_end : float
            Where along the chord the cell starts and ends, as fractions of the chord. Unless this is
            at the leading or the trailing edge, there is a vertical web there.
        web_thickness : Vectorizable | None
            The thickness of these webs [m]. By default, that of the skin.
        panel_width : Vectorizable | None
            The distance between the lines that hold the skin, such as stringers, for buckling [m].
            By default, the whole length of the cell along the chord. The curvature of the skin is
            ignored, which is on the safe side. The webs are not checked for buckling.
        """
        if not 0 <= x_over_c_start < x_over_c_end <= 1:
            raise ValueError(
                "`x_over_c_start` and `x_over_c_end` must be between 0 and 1, in this order."
            )

        self.airfoil = airfoil
        self.chord = chord
        self.skin_thickness = skin_thickness
        self.material = material
        self.x_over_c_start = x_over_c_start
        self.x_over_c_end = x_over_c_end
        self.web_thickness = web_thickness
        self.panel_width = panel_width

    # If given; see `__init__()`
    web_thickness = _Default(lambda self: self.skin_thickness)
    panel_width = _Default(
        lambda self: (self.x_over_c_end - self.x_over_c_start) * self.chord
    )

    def __getattr__(self, name: str) -> Any:
        if name in ("x_over_c_start", "x_over_c_end"):
            raise AttributeError(
                "This SkinSection is from a file or pickle of AeroSandbox before 5.0, which did not keep "
                "`x_over_c_start` and `x_over_c_end`. Make the section again.",
                name=name,
                obj=self,
            )
        return super().__getattr__(name)

    @property
    def enclosed_area(self) -> Vectorizable:
        """The area inside the cell [m^2]."""
        return self._get_properties()["enclosed_area"]

    def _get_unit_cell(self) -> Sequence:
        """
        Get the integrals over the walls of the cell for a chord of 1: the length of the skin, its first
        and second moments (x and z), the same for the webs, the area inside the cell, the highest and
        the lowest z, and the first and the last x. Kept while the airfoil and the ends of the cell are
        numbers (see `wing._cached()`).
        """
        airfoil, x_over_c_start, x_over_c_end = (
            self.airfoil,
            self.x_over_c_start,
            self.x_over_c_end,
        )

        def compute() -> list:
            ### Draw the cell. Its walls run around it: along the top, down the rear web, along the
            ### bottom, and up the front web.
            x = x_over_c_start + (x_over_c_end - x_over_c_start) * np.cosspace(
                0, 1, 101
            )
            airfoil_x = np.concatenate(
                [
                    airfoil.upper_coordinates()[::-1, 0],
                    airfoil.lower_coordinates()[:, 0],
                ]
            )
            x = np.clip(x, np.min(airfoil_x), np.max(airfoil_x))
            top = np.stack(
                [x, airfoil.local_camber(x) + airfoil.local_thickness(x) / 2], 1
            )
            bottom = np.stack(
                [x, airfoil.local_camber(x) - airfoil.local_thickness(x) / 2], 1
            )

            def get_wall_integrals(*lines):
                """Get the length of some lines, and the first and second moments along them."""
                starts = np.concatenate([line[:-1] for line in lines])
                ends = np.concatenate([line[1:] for line in lines])
                lengths = np.linalg.norm(ends - starts, axis=1)
                first = np.sum(lengths[:, None] * (starts + ends) / 2, axis=0)
                second = np.sum(
                    lengths[:, None] * (starts**2 + starts * ends + ends**2) / 3,
                    axis=0,
                )
                return [np.sum(lengths), first[0], first[1], second[0], second[1]]

            return [
                *get_wall_integrals(top, bottom),
                *get_wall_integrals(
                    np.stack([top[0], bottom[0]]), np.stack([top[-1], bottom[-1]])
                ),
                np.trapezoid(top[:, 1] - bottom[:, 1], x),
                np.max(top[:, 1]),
                np.min(bottom[:, 1]),
                x[0],
                x[-1],
            ]

        key = _airfoil_key(airfoil)
        if key is not None and np.is_number([x_over_c_start, x_over_c_end]):
            key = ("skin_cell", key, float(x_over_c_start), float(x_over_c_end))
        else:
            key = None
        return _cached(key, compute)

    def _get_properties(self):
        cell = self._get_unit_cell()
        skin_length, skin_first, skin_second = cell[0], cell[1:3], cell[3:5]
        web_length, web_first, web_second = cell[5], cell[6:8], cell[8:10]
        enclosed_area, z_top, z_bottom, x_front, x_back = cell[10:15]
        chord, skin_thickness = self.chord, self.skin_thickness
        web_thickness, material = self.web_thickness, self.material

        ### Integrate over the walls
        area = chord * (skin_length * skin_thickness + web_length * web_thickness)

        def get_second_moment(axis):
            """Get the moment of inertia, and the centroid [m]."""
            first = chord**2 * (
                skin_first[axis] * skin_thickness + web_first[axis] * web_thickness
            )
            second = chord**3 * (
                skin_second[axis] * skin_thickness + web_second[axis] * web_thickness
            )
            centroid = first / area
            return second - first * centroid, centroid

        moment_of_inertia, z_centroid = get_second_moment(1)
        chordwise_moment_of_inertia, x_centroid = get_second_moment(0)
        enclosed_area = chord**2 * enclosed_area
        return {
            "area": area,
            "mass_per_length": material.density * area,
            "EI": material.elastic_modulus * moment_of_inertia,
            "EI_chordwise": material.elastic_modulus * chordwise_moment_of_inertia,
            "GJ": (
                4
                * enclosed_area**2
                * material.shear_modulus
                / chord
                / (skin_length / skin_thickness + web_length / web_thickness)
            ),
            "enclosed_area": enclosed_area,
            # The distances from the centroid to the farthest points: the highest and the lowest, and
            # the front and the back
            "z_distances": (z_top * chord - z_centroid, z_centroid - z_bottom * chord),
            "x_distances": (x_back * chord - x_centroid, x_centroid - x_front * chord),
        }

    def _get_stress_cases(
        self, p, bending_moment, shear, torque, chordwise_bending_moment
    ):
        E = self.material.elastic_modulus
        return {
            "axial": _cases(
                lambda M, z, M_chordwise, x: (
                    E * (M / p["EI"] * z + M_chordwise / p["EI_chordwise"] * x)
                ),
                _signs(bending_moment),
                p["z_distances"][: 1 if _is_zero(bending_moment) else 2],  # Without the moment, all points are the same
                _signs(chordwise_bending_moment),
                p["x_distances"][: 1 if _is_zero(chordwise_bending_moment) else 2],
            ),
            "shear": _cases(  # In the skin and in the webs, which are the same zero without torsion
                lambda T, thickness: T / (2 * p["enclosed_area"]) / thickness,
                _signs(torque),
                (self.skin_thickness, self.web_thickness)[: 1 if _is_zero(torque) else 2],
            ),
        }

    def get_failure_indices(
        self, bending_moment=0.0, shear=0.0, torque=0.0, chordwise_bending_moment=0.0
    ):
        stresses = self._get_stress_cases(
            self._get_properties(),
            bending_moment,
            shear,
            torque,
            chordwise_bending_moment,
        )
        critical = self.material._get_plate_buckling_stresses(
            width=self.panel_width, thickness=self.skin_thickness
        )
        return {
            "axial_strength": _stack(
                [axial / self.material._weaker_axial_strength for axial in stresses["axial"]]
            ),
            "shear_strength": _stack(
                [shear / self.material.shear_strength for shear in stresses["shear"]]
            ),
            # As for compression and shear together in NASA TN D-8257, Eq. 28. Squares need one sign. Only the skin's
            # shear, the first case: the webs are not checked for buckling.
            "buckling": _stack(
                _cases(
                    lambda axial, shear: (
                        axial / critical["compression"]
                        + (shear / critical["shear"]) ** 2
                    ),
                    stresses["axial"],
                    stresses["shear"][:1],
                )
            ),
        }
