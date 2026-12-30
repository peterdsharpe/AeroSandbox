import copy
from aerosandbox.common import AeroSandboxObject, _user_stacklevel
from aerosandbox.modeling.validity import declare_domain
import aerosandbox.numpy as np
from aerosandbox.atmosphere._isa_atmo_functions import (
    altitude_from_density_isa,
    pressure_isa,
    temperature_isa,
)
from aerosandbox.atmosphere._diff_atmo_functions import (
    pressure_differentiable,
    temperature_differentiable,
)
import aerosandbox.tools.units as u
import warnings
from typing import Literal
from aerosandbox.numpy.typing import Vectorizable

### Define constants
gas_constant_universal = 8.31432
"""The universal gas constant [J/(mol*K)]."""

molecular_mass_air = 28.9644e-3
"""The molecular mass of air [kg/mol]."""

gas_constant_air = gas_constant_universal / molecular_mass_air
"""The specific gas constant of air [J/(kg*K)]."""

effective_collision_diameter = 0.365e-9
"""The effective collision diameter of an air molecule [m]."""


### Define the Atmosphere class
class Atmosphere(AeroSandboxObject):
    r"""
    Model an atmosphere, computing atmospheric properties as a function of altitude.

    By default, this is a smooth curve through the International Standard Atmosphere, for use in optimizations. With
    `method="isa"`, it is that standard itself, whose layers have kinks at their boundaries: not for optimizations.
    """

    # Where the model holds, for its warning
    _decides_the_model = ("_valid_altitude_range",)

    _vectorized_attributes = ("altitude", "temperature_deviation")

    def __init__(
        self,
        altitude: Vectorizable = 0.0,  # meters
        method: Literal["differentiable", "isa"] = "differentiable",
        temperature_deviation: Vectorizable = 0.0,  # Kelvin
    ):
        """
        Initialize a new Atmosphere.

        Parameters
        ----------
        altitude : Vectorizable
            Flight altitude, in meters. This is assumed to be a geopotential altitude above MSL.
            Valid from -5 to 80 km; you get a warning outside of this range (except for
            optimization variables, which have no value yet: for those, see
            `OptiSol.validity_report()`). Far above it, the results are useless:
            at 150 km, the real density is more than 20 times higher.
        method : Literal["differentiable", "isa"]
            Method of atmosphere modeling to use. Either:

            * "differentiable" - a C2-continuous fit to the International Standard Atmosphere;
              useful for optimization. The error is largest around the altitudes where the slope
              of the ISA's temperature jumps, such as at 11 km. Largest errors relative to the ISA:

              * 0 to 18 km: 1.0 K in temperature, 0.5% in density, 0.01% in pressure
              * 0 to 80 km: 1.7 K in temperature, 0.6% in density, 0.1% in pressure
            * "isa" - the International Standard Atmosphere, exactly reproduced. Its layers
              have kinks at their boundaries: at 11 km, for instance, the slope of the
              temperature jumps from -6.5 K/km to zero, and so do the slopes of the density and
              the speed of sound. An optimizer that moves an altitude across one gets derivatives
              that jump there. In optimizations, use the default, "differentiable".
        temperature_deviation : Vectorizable
            A deviation from the temperature model, in Kelvin (or equivalently, Celsius). This
            is useful for modeling the impact of temperature on density altitude, for example.
        """
        if method.lower() not in ("differentiable", "isa"):
            raise ValueError(
                f"Bad value of `method`: {method!r}. Valid options are 'differentiable' or 'isa'."
            )

        self.altitude = altitude
        self.method = method
        self.temperature_deviation = temperature_deviation
        self._valid_altitude_range = (-5000, 80000)

        if not np.is_symbolic(altitude):
            lower, upper = self._valid_altitude_range
            values = np.array(altitude)
            if np.any(np.logical_or(values < lower, values > upper)):
                warnings.warn(
                    f"The atmosphere model is only valid from {lower / 1e3:g} to {upper / 1e3:g} km, but got "
                    f"altitudes from {np.min(values) / 1e3:g} to {np.max(values) / 1e3:g} km. "
                    "Outside of this range, the results are extrapolated.",
                    stacklevel=_user_stacklevel(),
                )
        else:
            declare_domain(
                "Atmosphere",
                {"altitude": (altitude, *self._valid_altitude_range)},
                source="Its docstring: valid from -5 to 80 km",
            )

    def __repr__(self) -> str:
        try:
            altitude_string = (
                f"altitude: {self.altitude:.0f} m ({self.altitude / u.foot:.0f} ft)"
            )
        except (ValueError, TypeError):
            altitude_string = f"altitude: {self.altitude} m"

        return f"Atmosphere ({altitude_string}, method: '{self.method}')"

    def __getitem__(self, index) -> "Atmosphere":
        """
        Index one item from each attribute of an Atmosphere instance.

        Returns a new Atmosphere instance.

        Parameters
        ----------
        index
            The index that is being called; e.g.,:

            >>> atmosphere = Atmosphere(altitude=np.linspace(0, 10e3, 11))
            >>> first_atmosphere = atmosphere[0]

        Returns
        -------
        Atmosphere
            A new Atmosphere instance, where each attribute is subscripted at the given value,
            if possible.
        """
        self_length = len(self)

        def get_item_of_attribute(a):
            if hasattr(a, "__len__") and hasattr(a, "__getitem__"):
                if len(a) == 1:
                    return a[0]
                elif len(a) == self_length:
                    return a[index]
                else:
                    try:
                        return a[index]
                    except IndexError:
                        raise IndexError(
                            f"A state variable could not be indexed; it has length {len(a)} while the "
                            f"parent has length {self_length}."
                        )
            else:
                return a

        new_instance = copy.copy(self)
        for name in self._vectorized_attributes:
            setattr(new_instance, name, get_item_of_attribute(getattr(self, name)))

        return new_instance

    def __len__(self):
        length = 1
        for name in self._vectorized_attributes:
            lv = np.length(getattr(self, name))
            if lv != 1:
                if length == 1:
                    length = lv
                elif length == lv:
                    pass
                else:
                    raise ValueError(
                        "State variables are appear vectorized, but of different lengths!"
                    )
        return length

    def __array__(self, dtype="O"):
        """
        Allow NumPy array creation without infinite recursion in __len__ and __getitem__.
        """
        return np.fromiter([self], dtype=dtype).reshape(())

    ### The two primary state variables, pressure and temperature, go here!

    def pressure(self) -> Vectorizable:
        """
        Return the pressure, in Pascals.

        Returns
        -------
        Vectorizable
            Pressure [Pa].
        """
        if self.method.lower() == "isa":
            return pressure_isa(self.altitude)
        elif self.method.lower() == "differentiable":
            return pressure_differentiable(self.altitude)
        else:
            raise ValueError(
                f"Bad value of `method`: {self.method!r}. Valid options are 'differentiable' or 'isa'."
            )

    def temperature(self) -> Vectorizable:
        """
        Return the temperature, in Kelvin.

        Returns
        -------
        Vectorizable
            Temperature [K].
        """
        if self.method.lower() == "isa":
            return temperature_isa(self.altitude) + self.temperature_deviation
        elif self.method.lower() == "differentiable":
            return (
                temperature_differentiable(self.altitude) + self.temperature_deviation
            )
        else:
            raise ValueError(
                f"Bad value of `method`: {self.method!r}. Valid options are 'differentiable' or 'isa'."
            )

    ### Everything else in this class is a derived quantity; all models of derived quantities go here.

    def density(self) -> Vectorizable:
        """
        Return the density, in kg/m^3.

        Returns
        -------
        Vectorizable
            Density [kg/m^3].
        """
        rho = self.pressure() / (self.temperature() * gas_constant_air)

        return rho

    def density_altitude(
        self, method: Literal["approximate", "exact"] = "approximate"
    ) -> Vectorizable:
        """
        Return the density altitude, in meters.

        See https://en.wikipedia.org/wiki/Density_altitude

        Parameters
        ----------
        method : Literal["approximate", "exact"]
            Method to use for the calculation. One of:

            * "exact": The altitude at which the International Standard Atmosphere has the
              density of this atmosphere.
            * "approximate" (default): The same. The approximation that this used to be, from the
              National Weather Service, is the exact solution for the troposphere (up to 11 km).

        Returns
        -------
        Vectorizable
            The density altitude [m].
        """
        if method.lower() not in ("approximate", "exact"):
            raise ValueError(
                f"Bad value of `method`: {method!r}. Valid options are 'approximate' or 'exact'."
            )

        return altitude_from_density_isa(self.density())

    def speed_of_sound(self) -> Vectorizable:
        """
        Return the speed of sound, in m/s.

        Returns
        -------
        Vectorizable
            Speed of sound [m/s].
        """
        temperature = self.temperature()
        return (self.ratio_of_specific_heats() * gas_constant_air * temperature) ** 0.5

    def dynamic_viscosity(self) -> Vectorizable:
        """
        Return the dynamic viscosity (mu), in kg/(m*s).

        Based on Sutherland's Law, citing `https://www.cfd-online.com/Wiki/Sutherland's_law`.

        Returns
        -------
        Vectorizable
            Dynamic viscosity [kg/(m*s)].

        Notes
        -----
        According to Rathakrishnan, E. (2013). Theoretical aerodynamics. John Wiley & Sons.:
        This relationship is valid from 0.01 to 100 atm, and between 0 and 3000K.

        According to White, F. M., & Corfield, I. (2006). Viscous fluid flow
        (Vol. 3, pp. 433-434). New York: McGraw-Hill.:
        The error is no more than approximately 2% for air between 170K and 1900K.
        """

        # Sutherland constants
        C1 = 1.458e-6  # kg/(m*s*sqrt(K))
        S = 110.4  # K

        # Sutherland equation
        temperature = self.temperature()
        mu = C1 * temperature**1.5 / (temperature + S)

        return mu

    def kinematic_viscosity(self) -> Vectorizable:
        """
        Return the kinematic viscosity (nu), in m^2/s.

        Definitional.

        Returns
        -------
        Vectorizable
            Kinematic viscosity [m^2/s].
        """
        return self.dynamic_viscosity() / self.density()

    def ratio_of_specific_heats(self) -> float:
        """
        Return the ratio of specific heats (gamma) of air, unitless.

        Currently modeled as a constant 1.4, which is a good approximation near
        standard temperatures. (Its temperature dependence is not yet modeled.)

        Returns
        -------
        float
            Ratio of specific heats (gamma) [unitless].
        """
        return 1.4  # TODO model temperature variation

    # def thermal_velocity(self):
    #     """
    #     Returns the thermal velocity (mean particle speed)
    #     Returns:
    #
    #     """
    #
    def mean_free_path(self) -> Vectorizable:
        """
        Return the mean free path of an air molecule, in meters.

        To find the collision radius, assumes "a hard-sphere gas that has the same viscosity
        as the actual gas being considered".

        Returns
        -------
        Vectorizable
            Mean free path [m].

        References
        ----------
        Vincenti, W. G. and Kruger, C. H. (1965). Introduction to physical gas dynamics.
        Krieger Publishing Company. p. 414.
        """
        return (
            self.dynamic_viscosity()
            / self.pressure()
            * np.sqrt(
                np.pi
                * gas_constant_universal
                * self.temperature()
                / (2 * molecular_mass_air)
            )
        )

    def knudsen(self, length: Vectorizable) -> Vectorizable:
        """
        Compute the Knudsen number for a given reference length.

        Parameters
        ----------
        length : Vectorizable
            Reference length [m].

        Returns
        -------
        Vectorizable
            Knudsen number [unitless].
        """
        return self.mean_free_path() / length


if __name__ == "__main__":
    # Make AeroSandbox Atmosphere
    altitude = np.linspace(0, 100e3, 1000)

    atmo_diff = Atmosphere(altitude=altitude)
    atmo_isa = Atmosphere(altitude=altitude, method="isa")

    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots(1, 3, figsize=(7, 4), sharey=True)
    for atmo in [atmo_isa, atmo_diff]:
        label = f"{atmo.method}"
        fmt = "-" if atmo.method == "isa" else "--"
        alpha = 0.8
        ax[0].semilogx(
            atmo.pressure() / 101325,
            altitude / u.foot,
            fmt,
            label=label,
            alpha=alpha,
        )
        ax[0].set_xlabel("Pressure [atm]")
        ax[0].set_xlim(left=0)
        ax[1].plot(
            atmo.temperature() - 273.15,
            altitude / u.foot,
            fmt,
            label=label,
            alpha=alpha,
        )
        ax[1].set_xlabel("Temperature [$^\\circ$C]")
        ax[1].set_xlim(right=20)

        ax[2].semilogx(
            atmo.density(),
            altitude / u.foot,
            fmt,
            label=label,
            alpha=alpha,
        )
        ax[2].set_xlabel(r"Density [$\rm kg/m^3$]")
        ax[2].set_xlim(left=0)

    for a in ax:
        a.set_ylim(altitude.min() / u.foot, altitude.max() / u.foot)
    ax[0].set_ylabel("Altitude [ft]")
    plt.legend(title="Method")
    p.show_plot("Atmosphere", rotate_axis_labels=False, legend=False)

    fig, ax = plt.subplots(1, 2, sharey=True)
    ax[0].plot(
        ((atmo_diff.pressure() - atmo_isa.pressure()) / atmo_isa.pressure()) * 100,
        altitude / 1e3,
    )
    ax[0].set_xlabel("Pressure, Relative Error [%]")
    ax[1].plot(
        atmo_diff.temperature() - atmo_isa.temperature(),
        altitude / 1e3,
    )
    ax[1].set_xlabel("Temperature, Absolute Error [K]")

    ax[0].set_ylabel("Altitude [km]")
    p.show_plot(
        "AeroSandbox Atmosphere vs. ISA Atmosphere",
    )
