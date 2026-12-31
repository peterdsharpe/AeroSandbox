from aerosandbox.common import AeroSandboxObject
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.tools.string_formatting import eng_string
from typing import Literal

from aerosandbox._renamed import module_getattr
from aerosandbox.atmosphere.atmosphere import gas_constant_universal


class PerfectGas(AeroSandboxObject):
    """
    An ideal, calorically perfect gas, with its state and the processes that change it.

    Specifically, this gas:

    * Has PV = nRT (ideal)
    * Has constant heat capacities C_V, C_P (independent of temperature and pressure).
    * Is in thermodynamic equilibrium
    * Is not chemically reacting
    * Has internal energy and enthalpy purely as functions of temperature
    """

    def __init__(
        self,
        pressure: Vectorizable = 101325,
        temperature: Vectorizable = 273.15 + 15,
        specific_heat_constant_pressure: float = 1004.685,
        specific_heat_constant_volume: float = 717.632,
        molecular_mass: float = 28.9644e-3,
        effective_collision_diameter: float = 0.365e-9,
    ):
        """
        Initialize a new PerfectGas.

        Parameters
        ----------
        pressure : Vectorizable
            Pressure of the gas, in Pascals.
        temperature : Vectorizable
            Temperature of the gas, in Kelvin.
        specific_heat_constant_pressure : float
            Specific heat at constant pressure, also known as C_p. In J/kg-K. The defaults are for
            air: C_p = 7/2 * R and C_v = 5/2 * R, as in the US Standard Atmosphere (1976). If you
            change them, keep C_p - C_v = R, with the gas constant R = 8.31432 / molecular_mass.
        specific_heat_constant_volume : float
            Specific heat at constant volume, also known as C_v. In J/kg-K.
        molecular_mass : float
            Molecular mass of the gas, in kg/mol.
        effective_collision_diameter : float
            Effective collision diameter of a molecule, in meters.
        """
        self.pressure: Vectorizable = pressure
        self.temperature: Vectorizable = temperature
        self.specific_heat_constant_pressure = specific_heat_constant_pressure
        self.specific_heat_constant_volume = specific_heat_constant_volume
        self.molecular_mass = molecular_mass
        self.effective_collision_diameter = effective_collision_diameter

    def __repr__(self) -> str:
        def f(val, unit):
            return eng_string(val, unit=unit, format="%.6g")

        try:
            return f"Gas (P = {f(self.pressure, 'Pa')}, T = {self.temperature:.6g} K, ρ = {self.density:.6g} kg/m^3, Pv^gamma = {self.pressure * self.specific_volume**self.ratio_of_specific_heats: .6g})"
        except (
            ValueError,
            TypeError,
            RuntimeError,
        ):  # Occurs for array-valued or symbolic (CasADi) gas states
            return f"Gas (P = {self.pressure} Pa, T = {self.temperature} K)"

    @property
    def density(self):
        """
        Return the density of the gas, in kg/m^3.
        """
        return self.pressure / (self.temperature * self.specific_gas_constant)

    @property
    def speed_of_sound(self):
        """
        Return the speed of sound in the gas, in m/s.
        """
        return (
            self.ratio_of_specific_heats * self.specific_gas_constant * self.temperature
        ) ** 0.5

    @property
    def specific_gas_constant(self):
        """
        Return the specific gas constant of the gas, in J/(kg*K).
        """
        return gas_constant_universal / self.molecular_mass

    @property
    def ratio_of_specific_heats(self):
        """
        Return the ratio of specific heats (gamma) of the gas, unitless.
        """
        return self.specific_heat_constant_pressure / self.specific_heat_constant_volume

    def specific_enthalpy_change(self, start_temperature, end_temperature):
        """
        Return the change in specific enthalpy due to a given temperature change.

        This is the change in specific enthalpy that would occur from a given temperature
        change via a thermodynamic process.

        Parameters
        ----------
        start_temperature
            Starting temperature [K].
        end_temperature
            Ending temperature [K].

        Returns
        -------
        Vectorizable
            The change in specific enthalpy, in J/kg.
        """
        return self.specific_heat_constant_pressure * (
            end_temperature - start_temperature
        )

    def specific_internal_energy_change(self, start_temperature, end_temperature):
        """
        Return the change in specific internal energy due to a given temperature change.

        This is the change in specific internal energy that would occur from a given
        temperature change via a thermodynamic process.

        Parameters
        ----------
        start_temperature
            Starting temperature [K].
        end_temperature
            Ending temperature [K].

        Returns
        -------
        Vectorizable
            The change in specific internal energy, in J/kg.
        """
        return self.specific_heat_constant_volume * (
            end_temperature - start_temperature
        )

    @property
    def specific_volume(self):
        """
        Return the specific volume, often denoted `v`.

        (Note the lowercase; "V" is often the volume of a specific amount of gas, and this
        presents a potential point of confusion.)
        """
        return 1 / self.density

    @property
    def specific_enthalpy(self):
        """
        Return the specific enthalpy, often denoted `h`.

        Enthalpy here is in units of J/kg.
        """
        return self.specific_enthalpy_change(
            start_temperature=0, end_temperature=self.temperature
        )

    @property
    def specific_internal_energy(self):
        """
        Return the specific internal energy, often denoted `u`.

        Internal energy here is in units of J/kg.
        """
        return self.specific_internal_energy_change(
            start_temperature=0, end_temperature=self.temperature
        )

    def process(
        self,
        process: Literal[
            "isobaric",
            "isochoric",
            "isothermal",
            "isentropic",
            "polytropic",
            "isenthalpic",
        ] = "isentropic",
        new_pressure: Vectorizable | None = None,
        new_temperature: Vectorizable | None = None,
        new_density: Vectorizable | None = None,
        enthalpy_addition_at_constant_pressure: Vectorizable | None = None,
        enthalpy_addition_at_constant_volume: Vectorizable | None = None,
        polytropic_n: float | None = None,
        inplace=False,
    ) -> "PerfectGas":
        """
        Put this gas under a thermodynamic process.

        Equations here: https://en.wikipedia.org/wiki/Ideal_gas_law

        You must specify exactly one of the following arguments: `new_pressure`,
        `new_temperature`, `new_density`, `enthalpy_addition_at_constant_pressure`,
        `enthalpy_addition_at_constant_volume`.

        Parameters
        ----------
        process : {"isobaric", "isochoric", "isothermal", "isentropic", "polytropic", "isenthalpic"}
            Type of process. One of:

            * "isobaric"
            * "isochoric"
            * "isothermal"
            * "isentropic"
            * "polytropic"
            * "isenthalpic" (accepted, but not yet implemented; raises NotImplementedError)

            The `process` must be specified.
        new_pressure : Vectorizable | None
            The new pressure after the process [Pa].
        new_temperature : Vectorizable | None
            The new temperature after the process [K].
        new_density : Vectorizable | None
            The new density after the process [kg/m^3].
        enthalpy_addition_at_constant_pressure : Vectorizable | None
            Enthalpy addition at constant pressure [J/kg].
        enthalpy_addition_at_constant_volume : Vectorizable | None
            Enthalpy addition at constant volume [J/kg].
        polytropic_n : float | None
            If you specified the process type to be "polytropic", you must provide the
            polytropic index `n` to be used here. (Reminder: PV^n = constant)
        inplace : bool
            Specifies whether to return the result in-place or to allocate a new PerfectGas
            object in memory for the result.

        Returns
        -------
        PerfectGas
            If `inplace` is False (default), returns a new PerfectGas object that represents
            the gas after the change.

            If `inplace` is True, this gas object is modified in-place, and it (`self`) is
            returned.
        """

        pressure_specified = new_pressure is not None
        temperature_specified = new_temperature is not None
        density_specified = new_density is not None
        enthalpy_at_pressure_specified = (
            enthalpy_addition_at_constant_pressure is not None
        )
        enthalpy_at_volume_specified = enthalpy_addition_at_constant_volume is not None

        number_of_conditions_specified = (
            pressure_specified
            + temperature_specified
            + density_specified
            + enthalpy_at_pressure_specified
            + enthalpy_at_volume_specified
        )

        if number_of_conditions_specified != 1:
            raise ValueError(
                "You must specify exactly one of the following arguments:\n"
                + "\n".join(
                    [
                        "\t* `new_pressure`",
                        "\t* `new_temperature`",
                        "\t* `new_density`",
                        "\t* `enthalpy_addition_at_constant_pressure`",
                        "\t* `enthalpy_addition_at_constant_volume`",
                    ]
                )
            )

        if enthalpy_addition_at_constant_pressure is not None:
            new_temperature = (
                self.temperature
                + enthalpy_addition_at_constant_pressure
                / self.specific_heat_constant_pressure
            )
        elif enthalpy_addition_at_constant_volume is not None:
            new_temperature = (
                self.temperature
                + enthalpy_addition_at_constant_volume
                / self.specific_heat_constant_volume
            )

        if enthalpy_at_pressure_specified or enthalpy_at_volume_specified:
            ### An enthalpy addition to a calorically perfect gas is equivalent to
            ### specifying the new temperature, so treat it as such from here on.
            temperature_specified = True

        if new_pressure is not None:
            P_ratio = new_pressure / self.pressure
        elif new_temperature is not None:
            T_ratio = new_temperature / self.temperature
        elif new_density is not None:
            V_ratio = 1 / (new_density / self.density)

        if process == "isobaric":
            new_pressure = self.pressure

            if pressure_specified:
                raise ValueError(
                    "Can't specify pressure change for an isobaric process!"
                )

            elif density_specified:
                new_temperature = self.temperature * V_ratio

            elif temperature_specified:
                pass

        elif process == "isochoric":
            if pressure_specified:
                new_temperature = self.temperature * P_ratio

            elif density_specified:
                raise ValueError(
                    "Can't specify density change for an isochoric process!"
                )

            elif temperature_specified:
                new_pressure = self.pressure * T_ratio

        elif process == "isothermal":
            new_temperature = self.temperature

            if pressure_specified:
                pass

            elif density_specified:
                new_pressure = self.pressure / V_ratio

            elif temperature_specified:
                raise ValueError(
                    "Can't specify temperature change for an isothermal process!"
                )

        elif process == "isentropic":
            gam = self.ratio_of_specific_heats

            if pressure_specified:
                new_temperature = self.temperature * P_ratio ** ((gam - 1) / gam)

            elif density_specified:
                new_pressure = self.pressure * V_ratio**-gam
                new_temperature = self.temperature * V_ratio ** (1 - gam)

            elif temperature_specified:
                new_pressure = self.pressure * T_ratio ** (gam / (gam - 1))

        elif process == "polytropic":
            if polytropic_n is None:
                raise ValueError(
                    "If the process is polytropic, then the polytropic index `n` must be specified."
                )

            n = polytropic_n

            if pressure_specified:
                new_temperature = self.temperature * P_ratio ** ((n - 1) / n)

            elif density_specified:
                new_pressure = self.pressure * V_ratio**-n
                new_temperature = self.temperature * V_ratio ** (1 - n)

            elif temperature_specified:
                new_pressure = self.pressure * T_ratio ** (n / (n - 1))

        elif process == "isenthalpic":
            raise NotImplementedError("Isenthalpic process is not yet implemented.")
        else:
            raise ValueError(
                f"{process=!r} is not a valid option. "
                f"Valid options are: 'isobaric', 'isochoric', 'isothermal', 'isentropic', 'polytropic', 'isenthalpic'."
            )

        if inplace:
            self.pressure = new_pressure
            self.temperature = new_temperature
            return self

        else:
            return PerfectGas(
                pressure=new_pressure,
                temperature=new_temperature,
                specific_heat_constant_pressure=self.specific_heat_constant_pressure,
                specific_heat_constant_volume=self.specific_heat_constant_volume,
                molecular_mass=self.molecular_mass,
                effective_collision_diameter=self.effective_collision_diameter,
            )


__getattr__ = module_getattr(
    globals(),
    {"universal_gas_constant": "aerosandbox.atmosphere.atmosphere.gas_constant_universal"},
)


if __name__ == "__main__":
    ### Carnot
    g = []

    g.append(PerfectGas(pressure=100e3, temperature=300))
    g.append(g[-1].process("isothermal", new_density=0.5))
    g.append(g[-1].process("isentropic", new_density=0.25))
    g.append(g[-1].process("isothermal", new_density=0.58))
    g.append(g[-1].process("isentropic", new_temperature=300))

    for i in range(len(g)):
        print(f"After Process {i}: {g[i]}")
