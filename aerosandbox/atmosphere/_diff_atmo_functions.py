"""
The default atmosphere: a C2-continuous fit to the International Standard Atmosphere (ISA), cubic splines through its
temperature and the logarithm of its pressure at some altitudes, the knots. `isa_data/differentiable_fit.csv` holds these
values, and the coefficients of the splines as SciPy fits them, once (`test_the_stored_fit_is_that_of_the_isa` tells how),
so that the atmosphere needs no SciPy, which takes longer to load than AeroSandbox.
"""

from pathlib import Path

import aerosandbox.numpy as np
from aerosandbox.modeling.interpolation import InterpolatedModel
from aerosandbox.numpy.interpolate import _store_fit

(
    altitude_knot_points,
    temperature_knot_points,
    log_pressure_knot_points,
    temperature_coefficients,
    log_pressure_coefficients,
) = np.loadtxt(Path(__file__).parent / "isa_data/differentiable_fit.csv", delimiter=",", skiprows=1, unpack=True)

# creates interpolated model for temperature and pressure
interpolated_temperature = InterpolatedModel(
    x_data_coordinates=altitude_knot_points,
    y_data_structured=temperature_knot_points,
)
interpolated_log_pressure = InterpolatedModel(
    x_data_coordinates=altitude_knot_points,
    y_data_structured=log_pressure_knot_points,
)
_store_fit(altitude_knot_points, temperature_knot_points, temperature_coefficients)
_store_fit(altitude_knot_points, log_pressure_knot_points, log_pressure_coefficients)


def _evaluate(model, altitude):
    """Evaluate a 1D InterpolatedModel, which takes only vectors, at altitudes of any shape."""
    if np.ndim(altitude) < 2:
        return model(altitude)
    altitude = np.asarray(altitude)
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
