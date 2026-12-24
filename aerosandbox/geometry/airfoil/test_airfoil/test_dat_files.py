import aerosandbox as asb
import aerosandbox.numpy as np
import pytest
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_coordinates_from_raw_dat,
)


def test_dat_file_in_lednicer_format(tmp_path):
    """The Lednicer format has the numbers of points first, and then each surface from the leading edge."""
    airfoil = asb.Airfoil("e387")
    upper = airfoil.upper_coordinates()[::-1]
    lower = airfoil.lower_coordinates()

    lines = [f"{x:.7f} {y:.7f}" for x, y in [*upper, *lower]]
    lines.insert(len(upper), "")
    path = tmp_path / "e387_lednicer.dat"
    path.write_text(
        "\n".join(["E387", f"{len(upper)}. {len(lower)}.", "", *lines]) + "\n"
    )

    read = asb.Airfoil(name="E387", coordinates=path)
    np.testing.assert_allclose(read.coordinates, airfoil.coordinates, atol=1e-6)


@pytest.mark.parametrize("title", ["64 215", "0 12"])
@pytest.mark.parametrize("lednicer", [False, True])
def test_dat_file_with_a_title_of_two_numbers(title, lednicer):
    """Such a title was read as the first point of the airfoil, without an error."""
    airfoil = asb.Airfoil("naca2412")
    lines = [f"{x} {y}" for x, y in airfoil.coordinates]
    if lednicer:
        upper = airfoil.upper_coordinates()[::-1]
        lower = airfoil.lower_coordinates()
        lines = [f"{x} {y}" for x, y in [(len(upper), len(lower)), *upper, *lower]]

    np.testing.assert_allclose(
        get_coordinates_from_raw_dat([title, *lines]), airfoil.coordinates
    )
    np.testing.assert_allclose(get_coordinates_from_raw_dat(lines), airfoil.coordinates)


if __name__ == "__main__":
    pytest.main([__file__])
