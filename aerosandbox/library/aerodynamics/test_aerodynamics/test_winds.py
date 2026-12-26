from pathlib import Path

import numpy as np
import pytest

from aerosandbox.library import winds


def test_wind_speed_conus_summer_99_against_data():
    """
    The data that the model was fitted to, `library/datasets/winds_conus_summer`: up to 48 km, 26 to
    49 degrees north, and 70 m/s.
    """
    folder = Path(winds.__file__).parent / "datasets" / "winds_conus_summer"
    altitudes, latitudes, wind_speeds = [
        np.load(folder / f"{name}.npy")
        for name in ["altitudes", "latitudes", "wind_99_vs_latitudes_altitudes"]
    ]
    error = (
        winds.wind_speed_conus_summer_99(
            np.reshape(altitudes, (-1, 1)), latitude_deg=np.reshape(latitudes, (1, -1))
        )
        - wind_speeds
    )
    assert np.mean(error) == pytest.approx(0, abs=0.2)
    assert np.sqrt(np.mean(error**2)) < 2.7
    assert np.max(np.abs(error)) < 17

    # Value of version 4.3
    assert winds.wind_speed_conus_summer_99(12e3, latitude_deg=38) == pytest.approx(
        45.253533, rel=1e-6
    )


def test_wind_speed_world_95_has_the_known_winds():
    """
    The jet stream near the tropopause is stronger in winter, and moves towards the pole in summer.
    At 30 km, strong winds circle the pole in its winter only, and it is calmer in summer. This
    fails if latitudes or months are flipped.
    """
    january, july = 15, 200

    def wind_speed(altitude, latitude, day_of_year):
        return winds.wind_speed_world_95(
            altitude, latitude_deg=latitude, day_of_year=day_of_year
        )

    assert wind_speed(12e3, 30, january) > 2 * wind_speed(12e3, 30, july)
    assert wind_speed(12e3, 45, july) > wind_speed(12e3, 30, july)
    assert wind_speed(12e3, -30, july) > wind_speed(12e3, -30, january)
    assert wind_speed(12e3, 45, january) > wind_speed(20e3, 45, january)
    assert wind_speed(30e3, 60, january) > 5 * wind_speed(30e3, 60, july)
    assert wind_speed(30e3, -60, july) > 5 * wind_speed(30e3, -60, january)

    points = np.array([[12e3, 30, 15], [20e3, -45, 200], [30e3, 60, 300]])
    wind_speeds = wind_speed(*points.T)
    assert np.shape(wind_speeds) == (3,)
    for speed, point in zip(wind_speeds, points):
        assert speed == pytest.approx(wind_speed(*point))


def test_wind_speed_world_95_day_of_year_wraps_smoothly():
    """The seasonal model is periodic; Dec 31 and Jan 0 should roughly agree."""
    wind_end_of_year = winds.wind_speed_world_95(
        altitude=12000, latitude_deg=45, day_of_year=365
    )
    wind_start_of_year = winds.wind_speed_world_95(
        altitude=12000, latitude_deg=45, day_of_year=0
    )
    assert wind_end_of_year == pytest.approx(wind_start_of_year, rel=0.05)


def test_tropopause_altitude():
    """
    About 17 km in the tropics, and 8 to 12 km near the poles (between them, it is lower in winter).
    It is the same at both ends of the year.
    """
    assert winds.tropopause_altitude(latitude_deg=0, day_of_year=100) == pytest.approx(
        17e3, abs=1e3
    )
    assert winds.tropopause_altitude(latitude_deg=80, day_of_year=100) == pytest.approx(
        10e3, abs=2e3
    )
    assert (
        winds.tropopause_altitude(latitude_deg=35, day_of_year=15)
        < winds.tropopause_altitude(latitude_deg=35, day_of_year=200) - 2e3
    )
    assert winds.tropopause_altitude(
        latitude_deg=-35, day_of_year=200
    ) < winds.tropopause_altitude(latitude_deg=-35, day_of_year=15)
    assert winds.tropopause_altitude(latitude_deg=45, day_of_year=365) == pytest.approx(
        winds.tropopause_altitude(latitude_deg=45, day_of_year=0), rel=1e-3
    )

    latitudes, days = np.array([0.0, 45.0, 70.0]), np.array([0.0, 180.0, 300.0])
    altitudes = winds.tropopause_altitude(latitude_deg=latitudes, day_of_year=days)
    assert np.shape(altitudes) == (3,)
    for altitude, latitude, day in zip(altitudes, latitudes, days):
        assert altitude == pytest.approx(
            winds.tropopause_altitude(latitude_deg=latitude, day_of_year=day)
        )

    # A node of the data (`strat-height-monthly.csv`, row 26, January)
    assert winds.tropopause_altitude(
        latitude_deg=80 / 49, day_of_year=365 / 24
    ) == pytest.approx(17773.16)


def test_wind_speed_world_95_below_the_data():
    """
    The data start at 9,126 m. Altitudes below that give NaN, and an error if there are no others.
    A single altitude used to give NaN too, without a warning.
    """
    for altitude in [0, 9000.0, np.array([0.0, 5000.0])]:
        with pytest.raises(ValueError, match="9126 m"):
            winds.wind_speed_world_95(altitude, latitude_deg=40, day_of_year=100)

    wind_speeds = winds.wind_speed_world_95(
        np.linspace(0, 20000, 5), latitude_deg=40, day_of_year=200
    )
    assert list(np.isnan(wind_speeds)) == [True, True, False, False, False]


def test_wind_speed_world_95_against_data():
    """A node of the data, `library/datasets/winds_and_tropopause_global`."""
    assert winds.wind_speed_world_95(
        altitude=11771.443, latitude_deg=41.0, day_of_year=365 / 24
    ) == pytest.approx(74.545, abs=0.01)


if __name__ == "__main__":
    pytest.main([__file__])
