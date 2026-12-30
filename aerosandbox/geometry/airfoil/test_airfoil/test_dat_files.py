import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Array
import pytest
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_coordinates_from_raw_dat,
)


def coordinates_of(airfoil: asb.Airfoil) -> Array:
    """The coordinates of an airfoil that has them."""
    assert airfoil.coordinates is not None
    return airfoil.coordinates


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
    np.testing.assert_allclose(coordinates_of(read), coordinates_of(airfoil), atol=1e-6)


@pytest.mark.parametrize("title", ["64 215", "0 12"])
@pytest.mark.parametrize("lednicer", [False, True])
def test_dat_file_with_a_title_of_two_numbers(title, lednicer):
    """Such a title was read as the first point of the airfoil, without an error."""
    airfoil = asb.Airfoil("naca2412")
    lines = [f"{x} {y}" for x, y in coordinates_of(airfoil)]
    if lednicer:
        upper = airfoil.upper_coordinates()[::-1]
        lower = airfoil.lower_coordinates()
        lines = [f"{x} {y}" for x, y in [(len(upper), len(lower)), *upper, *lower]]

    np.testing.assert_allclose(
        get_coordinates_from_raw_dat([title, *lines]), airfoil.coordinates
    )
    np.testing.assert_allclose(get_coordinates_from_raw_dat(lines), coordinates_of(airfoil))


@pytest.mark.parametrize("extension", ["", ".dat"])
def test_written_file_gives_the_same_airfoil(tmp_path, extension):
    """The name of a file can be given with or without its extension."""
    airfoil = asb.Airfoil("e387")
    text = airfoil.write_dat(tmp_path / "foil.dat")
    assert (tmp_path / "foil.dat").read_text() == text
    assert text.splitlines()[0] == "e387"
    assert airfoil.write_dat(include_name=False) == text.partition("\n")[2]

    read = asb.Airfoil("From a file", coordinates=str(tmp_path / "foil") + extension)
    np.testing.assert_allclose(coordinates_of(read), coordinates_of(airfoil), atol=1e-6)


def test_solidworks_curve(tmp_path):
    """Each line of a `.sldcrv` file has x, y, and z."""
    airfoil = asb.Airfoil("e387")
    text = airfoil.write_sldcrv(tmp_path / "foil.sldcrv")
    points = np.loadtxt(tmp_path / "foil.sldcrv")
    assert text == (tmp_path / "foil.sldcrv").read_text()
    np.testing.assert_allclose(points[:, :2], coordinates_of(airfoil), atol=1e-6)
    assert np.all(points[:, 2] == 0)
