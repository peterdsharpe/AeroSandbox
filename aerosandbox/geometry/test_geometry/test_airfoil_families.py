from aerosandbox.geometry.airfoil.airfoil_families import (
    get_NACA_coordinates,
    get_UIUC_coordinates,
    get_kulfan_coordinates,
    get_kulfan_parameters,
)
import aerosandbox.numpy as np
import pytest


def test_get_NACA_coordinates():
    coords = get_NACA_coordinates(name="naca4408", n_points_per_side=100)
    assert len(coords) == 199


def test_get_UIUC_coordinates():
    coords = get_UIUC_coordinates(
        name="dae11",
    )
    assert len(coords) != 0


def test_get_kulfan_coordinates_default_not_mutated():
    """
    Using the deprecated `enforce_continuous_LE_radius` kwarg used to write into the module-level
    default `lower_weights` array, corrupting all subsequent calls that rely on the default.
    """
    before = get_kulfan_coordinates()

    with pytest.warns(DeprecationWarning) as record:
        get_kulfan_coordinates(
            upper_weights=0.35 * np.ones(8),
            enforce_continuous_LE_radius=True,
        )
    assert record[0].filename == __file__  # Python only shows it if it is in user code

    after = get_kulfan_coordinates()

    assert np.allclose(before, after)


def test_get_kulfan_coordinates_caller_array_not_mutated():
    lower_weights = -0.3 * np.ones(8)
    lower_weights_original = lower_weights.copy()

    with pytest.warns(DeprecationWarning):
        get_kulfan_coordinates(
            lower_weights=lower_weights,
            upper_weights=0.35 * np.ones(8),
            enforce_continuous_LE_radius=True,
        )

    assert np.allclose(lower_weights, lower_weights_original)


@pytest.mark.parametrize(
    "x, n_weights_per_side",
    [
        (np.array([1, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05, 0.025, 0]), 8),
        (np.cosspace(1, 0, 8), 8),
        (np.cosspace(1, 0, 100), 12),
        (np.cosspace(1, 0, 100), 40),
    ],
    ids=["19 points", "15 points", "12 weights", "40 weights"],
)
def test_get_kulfan_parameters_does_not_overfit(x, n_weights_per_side):
    """
    With about as many weights as points, the fit went through all points, but swung wildly in between: a NACA 4412 with
    19 points got a weight of 14,704. It should have about the shape of the airfoil, and weights of about its size.
    """
    from aerosandbox.geometry.airfoil import Airfoil

    airfoil = Airfoil("naca4412").repanel(100).normalize()
    upper = np.interp(x, *airfoil.upper_coordinates()[::-1].T)
    lower = np.interp(x, *airfoil.lower_coordinates().T)
    coordinates = np.concatenate(
        [
            np.stack([x, upper], axis=1),
            np.stack([x, lower], axis=1)[-2::-1],
        ]
    )

    parameters = get_kulfan_parameters(
        coordinates, n_weights_per_side=n_weights_per_side
    )
    for key in ("lower_weights", "upper_weights", "leading_edge_weight"):
        assert np.max(np.abs(parameters[key])) < 1.5

    fit = Airfoil(coordinates=get_kulfan_coordinates(**parameters))
    x = np.linspace(0.05, 0.95, 50)
    for method in ("local_thickness", "local_camber"):
        assert getattr(fit, method)(x) == pytest.approx(
            getattr(airfoil, method)(x), abs=0.01
        )


def test_get_kulfan_parameters_without_normalization():
    """
    The spline of `repanel()` can move the leading edge to an x of about -1e-5, whose square root is NaN. This gave the
    error "SVD did not converge".
    """
    from aerosandbox.geometry.airfoil import Airfoil

    airfoil = Airfoil("ag10").normalize().repanel(50)
    assert airfoil.x().min() < 0
    parameters = get_kulfan_parameters(airfoil.coordinates, normalize_coordinates=False)
    fit = Airfoil(coordinates=get_kulfan_coordinates(**parameters))
    x = np.linspace(0, 1, 50)
    assert fit.local_thickness(x) == pytest.approx(
        airfoil.local_thickness(x), abs=0.002
    )

    with pytest.raises(ValueError, match="normalize_coordinates=True"):
        get_kulfan_parameters(2 * airfoil.coordinates, normalize_coordinates=False)


def test_get_kulfan_parameters_opti_method():
    """
    get_kulfan_parameters(method="opti") used to crash with NameError (unimported `asb`).
    Check that it runs, and that the fitted parameters reconstruct the original airfoil closely.
    """
    from aerosandbox.geometry.airfoil import Airfoil

    af = Airfoil("naca2412").normalize()

    parameters = get_kulfan_parameters(
        coordinates=af.coordinates,
        method="opti",
    )

    af_reconstructed = Airfoil(
        name="Reconstructed",
        coordinates=get_kulfan_coordinates(**parameters),
    )

    x = np.linspace(0.01, 0.99, 21)
    assert (
        np.max(np.abs(af_reconstructed.local_thickness(x) - af.local_thickness(x)))
        < 5e-3
    )
    assert np.max(np.abs(af_reconstructed.local_camber(x) - af.local_camber(x))) < 5e-3


if __name__ == "__main__":
    pytest.main()
