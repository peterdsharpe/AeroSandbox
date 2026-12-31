import aerosandbox.numpy as np
from aerosandbox.atmosphere.atmosphere import Atmosphere
from aerosandbox.numpy.typing import Vectorizable


class UniformFluid(Atmosphere):
    """
    Any fluid with known properties, for use wherever an `Atmosphere` is: water, the air on Mars,
    or a wind tunnel at its own pressure and temperature.

    It has no altitude and no temperature, so what needs those raises an error, such as
    `OperatingPoint.energy_altitude()` and `OperatingPoint.total_temperature()`.

    Examples
    --------
    A hydrofoil in sea water at 15 degrees Celsius, 1 meter below the surface:

    >>> import aerosandbox as asb
    >>> water = asb.UniformFluid(
    ...     density=1026,
    ...     dynamic_viscosity=1.22e-3,
    ...     speed_of_sound=1507,
    ...     pressure=101325 + 1026 * 9.81 * 1,
    ... )
    >>> op_point = asb.OperatingPoint(atmosphere=water, velocity=10, alpha_deg=3)
    >>> foil = asb.Wing(
    ...     symmetric=True,
    ...     xsecs=[
    ...         asb.WingXSec(xyz_le=[0, y, 0], chord=0.12, airfoil=asb.Airfoil("naca0012"))
    ...         for y in [0, 0.5]
    ...     ],
    ... )
    >>> lift = asb.AeroBuildup(asb.Airplane(wings=[foil]), op_point).run()["L"]

    Water cavitates where its pressure falls below the vapor pressure. To check this, compare the
    lowest pressure coefficient on the airfoil with the one at which the water boils:

    >>> aero = asb.Airfoil("naca0012").get_aero_from_neuralfoil(
    ...     alpha_deg=op_point.alpha_deg, Re=op_point.reynolds(0.12), mach=op_point.mach()
    ... )
    >>> vapor_pressure = 1700  # Pa, for sea water at 15 degrees Celsius
    >>> Cp_cavitation = (vapor_pressure - water.pressure()) / op_point.dynamic_pressure()
    >>> bool(aero["Cpmin"] < Cp_cavitation)  # Does it cavitate?
    False
    """

    _private_data = ("_density", "_dynamic_viscosity", "_speed_of_sound", "_pressure")  # See `AeroSandboxObject`
    _vectorized_attributes = (
        "_density",
        "_dynamic_viscosity",
        "_speed_of_sound",
        "_pressure",
    )

    def __init__(
        self,
        density: Vectorizable,
        dynamic_viscosity: Vectorizable,
        speed_of_sound: Vectorizable,
        pressure: Vectorizable,
    ):
        """
        Initialize a new UniformFluid.

        Parameters
        ----------
        density : Vectorizable
            Density [kg/m^3].
        dynamic_viscosity : Vectorizable
            Dynamic viscosity (mu) [kg/(m*s)]. This is the kinematic viscosity times the density.
        speed_of_sound : Vectorizable
            Speed of sound [m/s].
        pressure : Vectorizable
            Static pressure, absolute (not relative to the ambient air) [Pa].
        """
        for name, value in {
            "density": density,
            "dynamic_viscosity": dynamic_viscosity,
            "speed_of_sound": speed_of_sound,
            "pressure": pressure,
        }.items():
            if not np.is_symbolic(value) and not np.all(np.array(value) > 0):
                raise ValueError(f"`{name}` must be positive, but got {value}.")

        self._density = density
        self._dynamic_viscosity = dynamic_viscosity
        self._speed_of_sound = speed_of_sound
        self._pressure = pressure

    def __repr__(self) -> str:
        return (
            f"UniformFluid (density: {self._density} kg/m^3, "
            f"dynamic viscosity: {self._dynamic_viscosity} kg/(m*s), "
            f"speed of sound: {self._speed_of_sound} m/s, pressure: {self._pressure} Pa)"
        )

    @property
    def altitude(self):
        """A UniformFluid has no altitude, so this raises an error."""
        raise AttributeError(
            "A `UniformFluid` has no altitude. Use `asb.Atmosphere` for what needs one."
        )

    def density_altitude(self, method=None):
        """
        A UniformFluid has no altitude, so this raises an error.
        """
        return self.altitude

    def temperature(self):
        """
        A UniformFluid has no temperature, so this raises an error.
        """
        raise NotImplementedError(
            "A `UniformFluid` has no temperature. Use `asb.Atmosphere` for what needs one."
        )

    def pressure(self) -> Vectorizable:
        """
        Return the pressure, in Pascals.
        """
        return self._pressure

    def density(self) -> Vectorizable:
        """
        Return the density, in kg/m^3.
        """
        return self._density

    def speed_of_sound(self) -> Vectorizable:
        """
        Return the speed of sound, in m/s.
        """
        return self._speed_of_sound

    def dynamic_viscosity(self) -> Vectorizable:
        """
        Return the dynamic viscosity (mu), in kg/(m*s).
        """
        return self._dynamic_viscosity

    def ratio_of_specific_heats(self) -> Vectorizable:
        """
        Return the isentropic exponent, density * speed_of_sound^2 / pressure, unitless.

        This follows from the definition of the speed of sound. For a perfect gas, it is the ratio
        of specific heats (gamma). For a liquid it is not (it is about 23,000 for water at 1 atm),
        but it makes isentropic relations, such as `OperatingPoint.total_pressure()`, right for
        liquids, too: there, the total pressure is the static plus the dynamic pressure.
        """
        return self._density * self._speed_of_sound**2 / self._pressure
