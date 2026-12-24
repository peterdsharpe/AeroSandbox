import aerosandbox.numpy as np
from aerosandbox.modeling.interpolation import InterpolatedModel
from aerosandbox.atmosphere._isa_atmo_functions import (
    pressure_isa,
    temperature_isa,
)

# Define the altitudes of knot points

altitude_knot_points = np.array(
    [
        0,
        5e3,
        8e3,
        10e3,
        10.5e3,
        11.5e3,
        12e3,
        14e3,
        18e3,
        22e3,
        30e3,
        34e3,
        45e3,
        49e3,
        53e3,
        69e3,
        73e3,
        77e3,
        83e3,
        87e3,
    ]
    + list(87e3 + np.geomspace(5e3, 2000e3, 11))
    + list(0 - np.geomspace(5e3, 5000e3, 11))
)

altitude_knot_points = np.sort(np.unique(altitude_knot_points))

temperature_knot_points = temperature_isa(altitude_knot_points)
pressure_knot_points = pressure_isa(altitude_knot_points)

# creates interpolated model for temperature and pressure
interpolated_temperature = InterpolatedModel(
    x_data_coordinates=altitude_knot_points,
    y_data_structured=temperature_knot_points,
)
interpolated_log_pressure = InterpolatedModel(
    x_data_coordinates=altitude_knot_points,
    y_data_structured=np.log(pressure_knot_points),
)


def _evaluate(model, altitude):
    """Evaluate a 1D InterpolatedModel, which takes only vectors, at altitudes of any shape."""
    if np.is_casadi_type(altitude) or np.ndim(altitude) < 2:
        return model(altitude)
    altitude = np.array(altitude)
    return model(altitude.reshape(-1)).reshape(altitude.shape)


def pressure_differentiable(altitude):
    """
    Compute the pressure at a given altitude with a differentiable model.

    Parameters
    ----------
    altitude
        Geopotential altitude [m].

    Returns
    -------
    Pressure [Pa].
    """
    return np.exp(_evaluate(interpolated_log_pressure, altitude))


def temperature_differentiable(altitude):
    """
    Compute the temperature at a given altitude with a differentiable model.

    Parameters
    ----------
    altitude
        Geopotential altitude [m].

    Returns
    -------
    Temperature [K].
    """
    return _evaluate(interpolated_temperature, altitude)
