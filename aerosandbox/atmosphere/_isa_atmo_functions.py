import aerosandbox.numpy as np
from pathlib import Path

### Define constants
gas_constant_universal = 8.31432  # J/(mol*K); universal gas constant
molecular_mass_air = 28.9644e-3  # kg/mol; molecular mass of air
gas_constant_air = (
    gas_constant_universal / molecular_mass_air
)  # J/(kg*K); gas constant of air
g = 9.80665  # m/s^2, standard gravitational acceleration (g_0 per U.S. Standard Atmosphere 1976 / ISO 2533)

### Read ISA table data
isa_base_altitude, isa_lapse_rate, isa_base_temperature = np.loadtxt(
    Path(__file__).parent.absolute() / "isa_data/isa_table.csv",
    delimiter=",",
    skiprows=1,  # Columns: base altitude [m], lapse rate [K/km], base temperature [C]
    unpack=True,
)
isa_lapse_rate = isa_lapse_rate / 1000
isa_base_temperature = isa_base_temperature + 273.15


### Calculate pressure at each ISA level programmatically using the barometric pressure equation with linear temperature.
def barometric_formula(
    P_b,
    T_b,
    L_b,
    h,
    h_b,
):
    """
    Compute the pressure at altitude `h` within an atmospheric layer of linear temperature lapse.

    The barometric pressure equation, from here:
    https://en.wikipedia.org/wiki/Barometric_formula

    Parameters
    ----------
    P_b
        Pressure at the base of the layer, in Pa.
    T_b
        Temperature at the base of the layer, in K.
    L_b
        Temperature lapse rate, in K/m.
    h
        Altitude, in m.
    h_b
        Altitude at the base of the layer, in m.

    Returns
    -------
    Pressure at altitude `h`, in Pa.
    """
    T = T_b + L_b * (h - h_b)
    T = np.fmax(T, 1)  # Keep temperature nonnegative, no matter the inputs.
    if L_b != 0:
        return P_b * (T / T_b) ** (-g / (gas_constant_air * L_b))
    else:
        return P_b * np.exp(
            np.clip(-g * (h - h_b) / (gas_constant_air * T_b), -500, 500)
        )


isa_pressure = [101325.0]  # Pascals
for i in range(len(isa_base_altitude) - 1):
    isa_pressure.append(
        barometric_formula(
            P_b=isa_pressure[i],
            T_b=isa_base_temperature[i],
            L_b=isa_lapse_rate[i],
            h=isa_base_altitude[i + 1],
            h_b=isa_base_altitude[i],
        )
    )


def pressure_isa(altitude):
    """
    Compute the pressure at a given altitude based on the International Standard Atmosphere.

    Uses the Barometric formula, as implemented here:
    https://en.wikipedia.org/wiki/Barometric_formula

    The ISA is a set of layers, each with a constant lapse rate. At their boundaries (e.g., 11 km),
    the slope of the temperature jumps, and so does the curvature of the pressure. In optimizations
    that may move an altitude across one, use the C2-continuous fit instead,
    `Atmosphere(method="differentiable")`, the default.

    Parameters
    ----------
    altitude
        Geopotential altitude [m].

    Returns
    -------
    Pressure [Pa].
    """
    pressure = 0 * altitude  # Initialize the pressure to all zeros.

    for i in range(len(isa_base_altitude)):
        pressure = np.where(
            altitude > isa_base_altitude[i],
            barometric_formula(
                P_b=isa_pressure[i],
                T_b=isa_base_temperature[i],
                L_b=isa_lapse_rate[i],
                h=altitude,
                h_b=isa_base_altitude[i],
            ),
            pressure,
        )

    ### Add lower bound case
    pressure = np.where(
        altitude <= isa_base_altitude[0],
        barometric_formula(
            P_b=isa_pressure[0],
            T_b=isa_base_temperature[0],
            L_b=isa_lapse_rate[0],
            h=altitude,
            h_b=isa_base_altitude[0],
        ),
        pressure,
    )

    return pressure


def temperature_isa(altitude):
    """
    Compute the temperature at a given altitude based on the International Standard Atmosphere.

    The ISA is a set of layers, each with a constant lapse rate. At their boundaries (e.g., 11 km),
    the slope of the temperature jumps: a kink. In optimizations that may move an altitude across
    one, use the C2-continuous fit instead, `Atmosphere(method="differentiable")`, the default.

    Parameters
    ----------
    altitude
        Geopotential altitude [m].

    Returns
    -------
    Temperature [K].
    """
    temp = 0 * altitude  # Initialize the temperature to all zeros.

    for i in range(len(isa_base_altitude)):
        temp = np.where(
            altitude > isa_base_altitude[i],
            (altitude - isa_base_altitude[i]) * isa_lapse_rate[i]
            + isa_base_temperature[i],
            temp,
        )

    ### Add lower bound case
    temp = np.where(
        altitude <= isa_base_altitude[0],
        (altitude - isa_base_altitude[0]) * isa_lapse_rate[0] + isa_base_temperature[0],
        temp,
    )

    return temp


def altitude_from_density_isa(density):
    """
    Compute the altitude at which the International Standard Atmosphere has a given density.

    Inverts the barometric formula in each layer. With temperature T = T_b + L_b * (h - h_b) and
    density rho = P / (R * T), it becomes rho / rho_b = (T / T_b) ** (-g / (R * L_b) - 1), or
    rho / rho_b = exp(-g * (h - h_b) / (R * T_b)) in a layer of constant temperature.

    The ISA is a set of layers, each with a constant lapse rate. At their boundaries (e.g., 11 km),
    the slope of the temperature jumps, and so does that of the altitude by density: a kink. In
    optimizations that may move a density across one, use the C2-continuous fit instead,
    `Atmosphere(method="differentiable")`, the default.

    Parameters
    ----------
    density
        Density [kg/m^3].

    Returns
    -------
    Geopotential altitude [m].
    """
    altitude = 0 * density  # Initialize the altitude to all zeros.

    for i in range(len(isa_base_altitude)):
        T_b = isa_base_temperature[i]
        L_b = isa_lapse_rate[i]
        density_b = isa_pressure[i] / (gas_constant_air * T_b)
        density_ratio = density / density_b

        if L_b != 0:
            exponent = -1 / (g / (gas_constant_air * L_b) + 1)
            height_in_layer = T_b / L_b * (density_ratio**exponent - 1)
        else:
            height_in_layer = -gas_constant_air * T_b / g * np.log(density_ratio)

        altitude = np.where(
            np.logical_or(
                density < density_b, i == 0
            ),  # The lowest layer has no lower bound.
            isa_base_altitude[i] + height_in_layer,
            altitude,
        )

    return 1.0 * altitude  # The factor turns the 0D array of a scalar into a float.


if __name__ == "__main__":
    pressure_isa(-50e3)
