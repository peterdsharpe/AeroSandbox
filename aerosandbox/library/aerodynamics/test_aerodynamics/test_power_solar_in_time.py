"""
`solar_flux()` in time where the sun crosses the horizontal and the geometric horizon of a high observer: the diffuse
light and the airmass are means over the sun's disk there, so the flux is C^1, as optimizations that sample it in time
need.
"""

from typing import Any

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.library.power_solar as power_solar
from aerosandbox.library.power_solar import (
    declination_angle_deg,
    solar_energy_per_day,
    solar_flux,
)


def time_of_elevation(latitude_deg: float, day_of_year: float, elevation_deg: float) -> float:
    """The time after solar noon [s] at which the sun sets through the given true elevation."""
    declination = onp.radians(declination_angle_deg(day_of_year))
    latitude = onp.radians(latitude_deg)
    cosine = (onp.sin(onp.radians(elevation_deg)) - onp.sin(declination) * onp.sin(latitude)) / (
        onp.cos(declination) * onp.cos(latitude)
    )
    return float(86400 / (2 * onp.pi) * onp.arccos(cosine))


# At sunset at 30 m, the disk crosses the horizontal and the geometric horizon, 0.18 deg below it, at once.
SWITCHES: dict[str, tuple[dict[str, Any], float | None]] = {
    "sunset, sea level, panel facing north": (
        dict(latitude_deg=40, day_of_year=172, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=0), 0.0
    ),
    "geometric horizon, 15 km, panel facing west": (
        dict(latitude_deg=40, day_of_year=172, altitude=15e3, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=270),
        None,
    ),
    "geometric horizon, 30 m, panel facing west": (
        dict(latitude_deg=40, day_of_year=172, altitude=30.0, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=270),
        None,
    ),
}


def time_of_switch(place: dict, elevation_deg: float | None) -> float:
    if elevation_deg is None:  # The geometric horizon
        elevation_deg = -float(power_solar._dip_of_horizon_deg(place["altitude"]))
    return time_of_elevation(place["latitude_deg"], place["day_of_year"], elevation_deg)


@pytest.mark.parametrize("name", SWITCHES)
def test_flux_is_smooth_in_time_where_the_sun_crosses_a_horizon(name):
    """
    One-sided slopes in time agree. With a point sun, they jumped: at sunset on the panel facing north, from -0.049 to
    -0.036 W/m^2/s (the diffuse light ended with a kink); at the geometric horizon of 15 km, from -0.030 to -0.0003
    (below it, the lowest point of the ray stayed at the ground).
    """
    place, elevation = SWITCHES[name]
    t, h = time_of_switch(place, elevation), 1e-3
    flux = lambda time: float(solar_flux(time=time, **place))
    left, right = (flux(t) - flux(t - h)) / h, (flux(t + h) - flux(t)) / h
    assert left < 0
    assert right == pytest.approx(left, rel=1e-4)


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_flux_has_exact_derivatives_where_the_sun_crosses_a_horizon(library, request):
    """Derivatives in time, latitude and altitude at the switches equal central differences, in each library."""
    from aerosandbox.numpy._dispatch import gradient_of

    if library == "torch":
        torch = pytest.importorskip("torch")
    elif library == "jax":
        jax = pytest.importorskip("jax")
        before = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        request.addfinalizer(lambda: jax.config.update("jax_enable_x64", before))

    for name, (place, elevation) in SWITCHES.items():
        x0 = onp.array([time_of_switch(place, elevation), place["latitude_deg"], place.get("altitude", 100.0)])
        others = {k: v for k, v in place.items() if k not in ("latitude_deg", "altitude")}

        def flux(x):
            return solar_flux(time=x[0], latitude_deg=x[1], altitude=x[2], **others)

        x, like = x0, None
        if library == "opti":
            like = asb.Opti().variable(onp.zeros(3))
        elif library == "torch":
            x = torch.tensor(x0)
        else:
            x = jax.numpy.asarray(x0)
        steps = onp.diag([1e-3, 1e-6, 1e-3])
        differences = [(flux(x0 + step) - flux(x0 - step)) / (2 * step[i]) for i, step in enumerate(steps)]
        gradient = onp.asarray(np.get_value(gradient_of(flux, x, like=like)), dtype=float)
        assert gradient == pytest.approx(differences, rel=1e-4, abs=1e-9), name  # Differences, by rounding of R + h


def test_flux_away_from_the_sun_s_disk_is_that_of_a_point_sun(monkeypatch):
    """
    Farther than the sun's radius (16') from the horizontal and from the geometric horizon, the flux is the same, bit
    for bit, as with a point sun, and within 1 W/m^2 of it nearer.
    """
    rng = onp.random.default_rng(0)
    n = 20_000
    place: dict[str, Any] = dict(
        latitude_deg=rng.uniform(-80, 80, n),
        day_of_year=rng.uniform(0, 365, n),
        time=rng.uniform(-43200, 43200, n),
        altitude=onp.where(rng.uniform(size=n) < 0.2, 0.0, rng.uniform(0, 25e3, n)),
        panel_azimuth_angle_deg=rng.uniform(0, 360, n),
        panel_tilt_angle_deg=rng.uniform(0, 180, n),
    )
    elevation = power_solar.solar_elevation_angle_deg(
        latitude_deg=place["latitude_deg"], day_of_year=place["day_of_year"], time=place["time"]
    )
    dip = power_solar._dip_of_horizon_deg(place["altitude"])
    near = (onp.abs(elevation) < power_solar._SUN_RADIUS) | (onp.abs(elevation + dip) < power_solar._SUN_RADIUS)
    flux = solar_flux(**place)
    monkeypatch.setattr(power_solar, "_rounding_of_ramp_by_sun", lambda u: 0 * u)
    flux_of_point_sun = solar_flux(**place)
    assert onp.array_equal(flux[~near], flux_of_point_sun[~near])
    assert onp.sum(near) > 50
    assert onp.abs(flux - flux_of_point_sun)[near].max() < 1


@pytest.mark.parametrize(
    "place",
    [
        # The sun's center dips to 0.1 deg below the horizontal at midnight: the diffuse light, from its upper part
        dict(latitude_deg=90 - 23.44 - 0.1, day_of_year=172, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=0),
        # The sun lingers within its radius of the geometric horizon (-4.97 deg), down to -5.22 deg
        dict(
            latitude_deg=79.25, day_of_year=250.09, altitude=24291.6, panel_tilt_angle_deg=77, panel_azimuth_angle_deg=3.7
        ),
    ],
)
def test_solar_energy_per_day_is_the_integral_where_the_sun_lingers_near_a_horizon(place):
    time = onp.linspace(-43200, 43200, 200_001)
    sampled = onp.trapezoid(solar_flux(time=time, **place), time)
    assert solar_energy_per_day(**place) == pytest.approx(sampled, rel=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])
