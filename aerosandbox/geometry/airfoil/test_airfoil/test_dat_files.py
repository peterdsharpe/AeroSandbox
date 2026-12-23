import aerosandbox as asb
import aerosandbox.numpy as np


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


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
