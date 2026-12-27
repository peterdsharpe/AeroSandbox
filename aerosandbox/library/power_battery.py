"""
Welcome to the AeroSandbox battery library!

A lithium-ion cell is modeled as an equivalent circuit (Thevenin's): an open-circuit voltage that depends on the state
of charge, a series resistance, and zero or more pairs of a resistance and a capacitance in parallel ("RC pairs"), all
in series. The resistances depend on the temperature (Arrhenius), and the temperature follows a lumped heat balance.

The class you're probably looking for is `BatteryCell`, and the example cell `LG_M50`.
"""

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject
from aerosandbox.numpy.typing import Vectorizable

GAS_CONSTANT = 8.31446261815324  # [J/(mol K)], exact since the SI redefinition of 2019


# (Without `eq=False`, `==` would fail for arrays.)
@dataclass(eq=False, kw_only=True)
class BatteryCell(AeroSandboxObject):
    """
    A lithium-ion cell, as an equivalent circuit with a temperature.

    The circuit, with the current I positive in discharge (Horton, Chapman and Leader, "Comparison and Application of
    Battery Modeling Methods for Conceptual Electric Aircraft", AIAA Aviation 2024, NTRS 20240007449, Eqs. 1 and 2):

        V = U(s, T) - I R_0(T) - sum_k v_k

        ds/dt = -I / Q

        dv_k/dt = I / C_k - v_k / (R_k(T) C_k)

    where s is the state of charge, T the temperature, and v_k the voltage across RC pair k. The open-circuit voltage
    is U(s, T) = U(s) + (T - T_ref) dU/dT(s). Each resistance follows Arrhenius' law:

        R(T) = R(T_ref) exp[E_a / R_gas (1 / T - 1 / T_ref)]

    The cell's temperature is lumped (Horton et al., Eq. 12), with the heat of Bernardi, Pawlikowski and Newman (J.
    Electrochem. Soc. 132, 1985), irreversible and reversible:

        m c_p dT/dt = q - hA (T - T_ambient),    q = I (U - V) - I T dU/dT

    I (U - V) = I^2 R_0 + I sum_k v_k: the RC pairs heat the cell too, while the current flows. (So the energy that
    their capacitors take up counts as heat then, and not when it is released after the current stops.)

    This neglects hysteresis, aging, self-discharge, coulombic losses, the dependence of the resistances on the current
    (Butler-Volmer), the steep drop of the voltage near the end of a discharge at high currents, the difference in
    temperature between the core and the skin, and radiation. Charging (a negative current, as in regeneration)
    follows the same equations.

    No value is limited: state of charge, temperature and voltage are what the equations give, also outside of the
    cell's limits. In an optimization, write the limits as constraints, such as `voltage >= 2.5`,
    `0 <= state_of_charge <= 1`, and `temperature <= 273.15 + 60`.

    Attributes
    ----------
    capacity : Vectorizable
        The charge between empty and full, Q [C]. (1 A h is 3600 C.)
    open_circuit_voltage : Callable[[Vectorizable], Vectorizable]
        The open-circuit voltage U at the reference temperature [V], as a function of the state of charge [-]. Write it
        with `aerosandbox.numpy`, as a smooth function, so that it works in optimizations and gives exact derivatives;
        see `open_circuit_voltage_LG_M50()`.
    series_resistance : Vectorizable
        R_0 at the reference temperature [ohm].
    activation_energy : Vectorizable
        E_a, for all resistances [J/mol].
    reference_temperature : Vectorizable
        T_ref, at which the resistances and the open-circuit voltage are given [K].
    heat_capacity : Vectorizable
        That of the cell, m c_p [J/K].
    rc_resistances : Sequence[Vectorizable]
        The resistance of each RC pair at the reference temperature, R_k [ohm]. None by default.
    rc_capacitances : Sequence[Vectorizable]
        The capacitance of each RC pair, C_k [F], one for each resistance. The time constant of a pair is R_k C_k.

        With the trapezoidal rule of `Opti.constrain_derivative()`, the voltage of a pair with a time constant much
        shorter than the time steps oscillates from step to step. Add the resistance of such a pair to the series
        resistance instead: at time scales well above its time constant, it acts as one.
    entropic_coefficient : Callable[[Vectorizable], Vectorizable] | None
        The change of the open-circuit voltage with temperature, dU/dT [V/K], as a function of the state of charge. By
        default, none, so there is no reversible heat.

    Examples
    --------
    One cell of the LG M50 at 1C (5 A), half charged, cooled as in a thermal chamber:

    >>> environment = dict(ambient_temperature=298.15, heat_conductance=0.1)
    >>> states = dict(state_of_charge=0.5, temperature=298.15, rc_voltages=[0.02])
    >>> cell = LG_M50.performance(current=5, **states, **environment)
    >>> voltage, heat = cell["voltage"], cell["heat"]

    A pack of 3 cells in series ("3s") and 2 in parallel ("2p") has 3 times the voltage of a cell, and 2 times its
    current. The open-circuit voltage and the series resistance do not depend on the current, so get them first, and
    give them to `motor_propeller_battery_performance()`, here for one of the four motors of a quadcopter in hover:

    >>> from aerosandbox.library.propulsion_electric import motor_propeller_battery_performance
    >>> n_series, n_parallel, n_motors = 3, 2, 4
    >>> at_rest = LG_M50.performance(current=0, **states, **environment)
    >>> motor = motor_propeller_battery_performance(
    ...     propeller=asb.Propeller.from_diameter_and_pitch(diameter=0.254, pitch=0.114),
    ...     op_point=asb.OperatingPoint(velocity=0),
    ...     kv=920,
    ...     resistance=0.12,
    ...     no_load_current=0.5,
    ...     thrust=1.2 * 9.81 / n_motors,
    ...     battery_voltage=n_series * (at_rest["open_circuit_voltage"] - 0.02),
    ...     battery_resistance=n_motors * n_series / n_parallel * at_rest["series_resistance"],
    ... )
    >>> cell = LG_M50.performance(
    ...     current=n_motors * motor["battery current"] / n_parallel, **states, **environment
    ... )

    Then `n_series * cell["voltage"]` is `motor["battery voltage"]`. In a mission, each state of the cell is one
    variable per time and a call to `opti.constrain_derivative()`, such as
    `opti.constrain_derivative(cell["state_of_charge_rate"], state_of_charge, time)`, and likewise
    `"temperature_rate"` and `"rc_voltage_rates"`. Give the temperature a `scale=` of about 300, and the RC voltages
    one of about 0.05.
    """

    capacity: Vectorizable
    open_circuit_voltage: Callable[[Vectorizable], Vectorizable]
    series_resistance: Vectorizable
    activation_energy: Vectorizable
    reference_temperature: Vectorizable
    heat_capacity: Vectorizable
    rc_resistances: Sequence[Vectorizable] = ()
    rc_capacitances: Sequence[Vectorizable] = ()
    entropic_coefficient: Callable[[Vectorizable], Vectorizable] | None = None

    def __post_init__(self):
        if len(self.rc_resistances) != len(self.rc_capacitances):
            raise ValueError(
                "Give one capacitance for each resistance of an RC pair, in `rc_capacitances`."
            )

    def performance(
        self,
        current: Vectorizable,
        state_of_charge: Vectorizable,
        temperature: Vectorizable,
        rc_voltages: Sequence[Vectorizable] = (),
        *,
        ambient_temperature: Vectorizable,
        heat_conductance: Vectorizable,
    ) -> dict[str, Any]:
        """
        Compute the voltage, the heat, and the rates of change of the states of the cell.

        Parameters
        ----------
        current : Vectorizable
            The current I [A], positive in discharge.
        state_of_charge : Vectorizable
            s, from 0 (empty) to 1 (full) [-].
        temperature : Vectorizable
            That of the cell, T [K].
        rc_voltages : Sequence[Vectorizable]
            The voltage across each RC pair, v_k [V], positive in discharge. One for each pair.
        ambient_temperature : Vectorizable
            That of the surroundings, T_ambient [K].
        heat_conductance : Vectorizable
            That from the cell to its surroundings, hA [W/K]. It depends on how the cell is installed and cooled, so it
            is not one of the cell's attributes.

        Returns
        -------
        dict[str, Any]
            With arrays as values if any input is an array:

            - "voltage" : at the cell's terminals, V [V]
            - "power" : that the cell gives, V I [W]
            - "heat" : that the cell makes, q [W]
            - "open_circuit_voltage" : U(s, T) [V]
            - "series_resistance" : R_0(T) [ohm]
            - "state_of_charge_rate" : ds/dt [1/s]
            - "temperature_rate" : dT/dt [K/s]
            - "rc_voltage_rates" : dv_k/dt for each RC pair, a list [V/s]
        """
        if len(rc_voltages) != len(self.rc_resistances):
            raise ValueError(
                f"This cell has {len(self.rc_resistances)} RC pairs, so give as many `rc_voltages`, "
                f"not {len(rc_voltages)}."
            )
        arrhenius = np.exp(
            self.activation_energy
            / GAS_CONSTANT
            * (1 / temperature - 1 / self.reference_temperature)
        )
        series_resistance = self.series_resistance * arrhenius

        entropic_coefficient = (
            0
            if self.entropic_coefficient is None
            else self.entropic_coefficient(state_of_charge)
        )
        open_circuit_voltage = (
            self.open_circuit_voltage(state_of_charge)
            + (temperature - self.reference_temperature) * entropic_coefficient
        )
        voltage = open_circuit_voltage - current * series_resistance - sum(rc_voltages)
        heat = (
            current * (open_circuit_voltage - voltage)
            - current * temperature * entropic_coefficient
        )
        return {
            "voltage": voltage,
            "power": voltage * current,
            "heat": heat,
            "open_circuit_voltage": open_circuit_voltage,
            "series_resistance": series_resistance,
            "state_of_charge_rate": -current / self.capacity,
            "temperature_rate": (
                heat - heat_conductance * (temperature - ambient_temperature)
            )
            / self.heat_capacity,
            "rc_voltage_rates": [
                (current - v / (resistance * arrhenius)) / capacitance
                for v, resistance, capacitance in zip(
                    rc_voltages, self.rc_resistances, self.rc_capacitances
                )
            ],
        }


def open_circuit_voltage_LG_M50(state_of_charge: Vectorizable) -> Vectorizable:
    """
    The open-circuit voltage of an LG M50 cell (INR21700-M50; NMC 811 and graphite with SiOx) at 25 C.

    It is the difference of the potentials of the electrodes, as fitted by Chen et al., "Development of Experimental
    Techniques for Parameterization of Multi-scale Lithium-ion Battery Models", J. Electrochem. Soc. 167, 080534
    (2020), in the form of PyBaMM's `Chen2020.py` (https://github.com/pybamm-team/PyBaMM, BSD-3-Clause license,
    copyright (c) 2018, the PyBaMM team). The stoichiometries of the electrodes go linearly with the state of charge,
    between their limits in Chen et al.'s Table VII: from 0.0279 (empty) to 0.9014 (full) in the negative electrode,
    and from 0.9084 to 0.2661 in the positive one.

    Both fits are smooth for all states of charge. They give 2.50 V at a state of charge of 0, and 4.19 V at 1. Against
    the measured potentials of the electrodes (in PyBaMM, between these stoichiometries), the fit of the graphite has
    an RMS error of 10 mV, and is up to 0.10 V off near empty; that of the NMC, 3 mV and up to 9.5 mV
    (`studies/BatteryCellFits/make_fit.py`).

    Parameters
    ----------
    state_of_charge : Vectorizable
        From 0 (empty) to 1 (full) [-].

    Returns
    -------
    Vectorizable
        The open-circuit voltage [V].

    Examples
    --------
    >>> open_circuit_voltage_LG_M50(0.5)
    """
    x = 0.0279 + (0.9014 - 0.0279) * state_of_charge
    y = 0.9084 + (0.2661 - 0.9084) * state_of_charge
    return _positive_electrode_potential_LG_M50(y) - _negative_electrode_potential_LG_M50(x)


def _negative_electrode_potential_LG_M50(x: Vectorizable) -> Vectorizable:
    """The potential of the graphite electrode [V], from its stoichiometry x; Chen et al. (2020), via PyBaMM."""
    return (
        1.9793 * np.exp(-39.3631 * x)
        + 0.2482
        - 0.0909 * np.tanh(29.8538 * (x - 0.1234))
        - 0.04478 * np.tanh(14.9159 * (x - 0.2769))
        - 0.0205 * np.tanh(30.4444 * (x - 0.6103))
    )


def _positive_electrode_potential_LG_M50(y: Vectorizable) -> Vectorizable:
    """The potential of the NMC 811 electrode [V], from its stoichiometry y; Chen et al. (2020), via PyBaMM."""
    return (
        -0.8090 * y
        + 4.4875
        - 0.0428 * np.tanh(18.5138 * (y - 0.5542))
        - 17.7326 * np.tanh(15.7890 * (y - 0.3117))
        + 17.5842 * np.tanh(15.9308 * (y - 0.3120))
    )


LG_M50 = BatteryCell(
    capacity=5.002 * 3600,
    open_circuit_voltage=open_circuit_voltage_LG_M50,
    series_resistance=0.03927,
    rc_resistances=[0.0251],
    rc_capacitances=[2.268e4],  # A time constant of 570 s
    activation_energy=16.33e3,
    reference_temperature=298.15,
    heat_capacity=118.6,
)
"""
An LG M50 cell (INR21700-M50, 5 A h; NMC 811 and graphite with SiOx), fitted to measured discharges.

The open-circuit voltage is `open_circuit_voltage_LG_M50()`. The other numbers are fitted in
`studies/BatteryCellFits/make_fit.py` to three cells of Chen et al. (Zenodo, doi:10.5281/zenodo.4032561, CC BY 4.0),
discharged at C/2, 1C and 1.5C at about 27 C, from full to 2.5 V, with voltage and skin temperature. In Chen's chamber,
the heat conductance from the cell was 0.064 W/K; it belongs to the installation, so give your own to `performance()`.

- On these runs, the voltage's RMS error is 20 mV (13 mV over the first 90% of each discharge, 15 to 43 mV over its
  last 10%, where the voltage drops steeply), and the temperature rise at the end is within 5 K of 7 to 32 K.
- Held out, the same cells at C/10: 22 to 28 mV, or 10 mV over the first 90%. Near empty, the fit of the open-circuit
  voltage is up to 0.1 V off.
- The activation energy comes from the warming within these runs, by up to 28 K. Fitted, instead, to another LG M50 at
  5, 25 and 35 C (Catenaro and Onori, Mendeley Data, doi:10.17632/kxsbr4x3j2.2, CC BY 4.0), it is 13.3 kJ/mol, so
  take it as uncertain by about 3 kJ/mol.
- That other cell, held out, is 190 mV off (RMS of its runs at 1 to 3C), and 340 mV off at 5C. At 1C, its voltage
  drops by about 25 milliohms times the current more in the first 10 s, and it gives 4.5% less charge. Cells of the same
  type can differ this much: for an accurate model, fit your own cells, as the study does.

Not modeled, and so not fitted: the reversible heat (`entropic_coefficient`), and the steeper drop of the voltage
near empty at high currents.
"""
