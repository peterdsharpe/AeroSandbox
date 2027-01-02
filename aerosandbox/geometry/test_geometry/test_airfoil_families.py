import math

import pytest

import aerosandbox.numpy as np
from aerosandbox.geometry.airfoil import Airfoil, KulfanAirfoil
from aerosandbox.geometry.airfoil.airfoil_families import (
    _with_points_on_straight_edges,
    get_kulfan_coordinates,
    get_kulfan_parameters,
    get_NACA_coordinates,
)


def test_NACA_airfoil_from_a_name_or_numbers():
    by_name = get_NACA_coordinates("naca4408", n_points_per_side=50)
    by_numbers = get_NACA_coordinates(
        max_camber=0.04, camber_loc=0.4, thickness=0.08, n_points_per_side=50
    )
    assert by_name.shape == (99, 2)
    assert by_name == pytest.approx(by_numbers)

    for kwargs in [dict(name="naca4408", thickness=0.1), dict(max_camber=0.1)]:
        with pytest.raises(ValueError, match="specify"):
            get_NACA_coordinates(**kwargs)


def test_deprecated_continuous_LE_radius():
    """
    This makes the first lower weight the opposite of the first upper one. It used to write that into the array of the
    caller, and into the default weights of all later calls.
    """
    before = get_kulfan_coordinates()
    lower_weights = -0.3 * np.ones(8)
    with pytest.warns(DeprecationWarning) as record:
        coordinates = get_kulfan_coordinates(
            lower_weights=lower_weights,
            upper_weights=0.35 * np.ones(8),
            enforce_continuous_LE_radius=True,
        )
        get_kulfan_coordinates(
            upper_weights=0.35 * np.ones(8), enforce_continuous_LE_radius=True
        )
    assert record[0].filename == __file__  # Python only shows it if it is in user code
    assert coordinates == pytest.approx(
        get_kulfan_coordinates(np.array([-0.35] + 7 * [-0.3]), 0.35 * np.ones(8))
    )
    assert np.all(lower_weights == -0.3)
    assert np.all(get_kulfan_coordinates() == before)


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


def test_leading_edge_between_two_points():
    """
    The points of this airfoil miss its nose, which has the weights 0.15 and -0.15. With the nearest point as the leading
    edge, the first weights were 0.08 and -0.23, the angle of attack was off by 0.06 degrees, and drag by 1.8%.
    """
    s = np.linspace(1, -1, 60)
    s = s + 0.01 * (1 - s**2)
    assert np.min(np.abs(s)) > 0.005  # The nose is at s = 0
    coordinates = np.stack([s**2, 0.15 * s * (1 - s**2)], axis=1)
    airfoil = Airfoil(coordinates=coordinates)

    fit = get_kulfan_parameters(coordinates)
    assert fit["upper_weights"] == pytest.approx(0.15, abs=0.01)
    assert fit["lower_weights"] == pytest.approx(-0.15, abs=0.01)
    assert airfoil.normalize().n_points() == 60  # Users only get their own points

    exact = KulfanAirfoil(
        upper_weights=0.15 * np.ones(8), lower_weights=-0.15 * np.ones(8)
    )
    aero, exact_aero = (
        af.get_aero_from_neuralfoil(alpha_deg=5, Re=1e6) for af in (airfoil, exact)
    )
    assert aero["CL"] == pytest.approx(exact_aero["CL"], rel=1e-3)
    assert aero["CD"] == pytest.approx(exact_aero["CD"], rel=3e-3)


@pytest.mark.parametrize("n_points_per_side", [20, 200])
def test_leading_edge_at_a_point(n_points_per_side):
    """
    Coordinates made of Kulfan parameters give these back, also if the nose is much rounder above than below. A parabola
    through the points around the nose has the same curvature on both sides, so it misses this leading edge.
    """
    parameters = dict(
        upper_weights=np.linspace(0.3, 0.2, 8),
        lower_weights=np.linspace(-0.1, 0.05, 8),
        leading_edge_weight=0.1,
        TE_thickness=0.002,
    )
    airfoil = KulfanAirfoil(**parameters).to_airfoil(n_points_per_side)
    fit = get_kulfan_parameters(airfoil.rotate(0.1).coordinates)
    for key, value in parameters.items():
        assert fit[key] == pytest.approx(value, abs=1e-6), key


def test_outline_with_a_gap():
    """Without the last 5% of the lower side, lift was 19% off, without a warning."""
    airfoil = Airfoil("naca2412")
    coordinates = airfoil.coordinates
    is_missing = (coordinates[:, 0] > 0.95) & (np.arange(len(coordinates)) > 200)
    with pytest.raises(ValueError, match="far apart along the chord"):
        Airfoil(coordinates=coordinates[~is_missing]).to_kulfan_airfoil()


def on_edges(outline: np.ndarray, n_points: int = 400) -> np.ndarray:
    """The same outline, given by about `n_points` points on its straight edges."""
    lengths = np.linalg.norm(np.diff(outline, axis=0), axis=1)
    counts = np.maximum(n_points * lengths / np.sum(lengths), 1).astype(int)
    edges = [
        a + np.arange(n)[:, None] / n * (b - a)
        for a, b, n in zip(outline[:-1], outline[1:], counts)
    ]
    return np.concatenate([*edges, outline[-1:]])


@pytest.mark.parametrize(
    "outline",
    [
        [[1, 0.01], [0, 0.01], [0, -0.01], [1, -0.01], [1, 0.01]],
        [[1, 0.025], [0, 0.025], [0, -0.025], [1, -0.025]],
        [[1, 0.12], [0, 0.12], [0, -0.12], [1, -0.12]],
        [
            [1, 0],
            [0.75, 0.025],
            [0.5, 0.05],
            [0.25, 0.025],
            [0, 0],
            [0.25, -0.025],
            [0.5, -0.05],
            [0.75, -0.025],
            [1, 0],
        ],
        [[1, 0.025], [0, 0], [1, -0.025]],
        [
            [1, 0.01],
            [0.5, 0.06],
            [0, 0.01],
            [0, -0.01],
            [0.5, 0.04],
            [1, -0.01],
            [1, 0.01],
        ],
        [
            [1, -0.081],
            [0.75, 0.01],
            [0, 0.01],
            [0, -0.01],
            [0.75, -0.01],
            [1, -0.101],
            [1, -0.081],
        ],
        np.concatenate([get_NACA_coordinates("naca2412", 100)[:100], [[1, 0.0028]]]),
    ],
    ids=[
        "plate 2%, closed",
        "plate 5%",
        "box 24%",
        "diamond",
        "wedge",
        "cambered plate",
        "flap of 20 degrees, closed",
        "flat bottom",
    ],
)
def test_fit_of_the_edges_between_few_points(outline):
    """
    The fit took the points alone, and the weights were free between them: a flat plate 2% thick, given by its corners, got
    a thickness of 231% of its chord. It should be the fit of the same outline given by many points. A closed outline with
    a square trailing edge, the first of these, had its trailing edge at a corner. Given by stations, as by 6 on each
    long edge, a plate 5% thick was fitted 13% thick. A box 24% thick or more, given by many points, raised an error: its
    chord runs from a corner of its nose, so that the other corner of its trailing edge lies behind it. (The diamond was
    nearly right before: 10.0% thick by its corners, against 9.3%.)
    """
    outline = np.array(outline, dtype=float)
    x = np.linspace(0, 1, 101)
    lengths = np.linalg.norm(np.diff(outline, axis=0), axis=1)
    stations = on_edges(
        outline, n_points=int(6 * np.sum(lengths) / np.min(lengths[lengths > 0.1]))
    )
    reference = Airfoil(coordinates=on_edges(outline)).to_kulfan_airfoil()
    for coordinates in (outline, stations):
        fit = Airfoil(coordinates=coordinates).to_kulfan_airfoil()
        for side in ("upper_coordinates", "lower_coordinates"):
            assert getattr(fit, side)(x) == pytest.approx(
                getattr(reference, side)(x), abs=0.005
            )


def test_fit_of_few_points_of_a_curve():
    """
    The fit follows straight edges only where the points say that the shape is drawn as a polygon. A smooth airfoil
    given by a few points of its curve keeps the fit of its points, at any spacing, also with flat or straight parts
    drawn by a few points on one line, which would outweigh the few points of its nose: these are from 4 to 16 points a
    side of airfoils whose fits were worse by more than 0.05 in the lift coefficient where the fit took all edges of a
    side with a long edge, or all edges of points on one line.
    """
    for name in (
        "naca2412",
        "naca0021",
        "mi-strut1",
        "s1046",
        "goe508",
        "goe692",
        "sc20010",
        "rhodesg34",
        "clarky",
    ):
        coordinates = Airfoil(name).coordinates
        nose = np.argmin(coordinates[:, 0])
        for k in (4, 5, 6, 8, 11, 16):
            at = np.concatenate(
                [np.linspace(0, nose, k), np.linspace(nose, len(coordinates) - 1, k)]
            )
            points = coordinates[np.unique(np.round(at).astype(int))]
            assert len(_with_points_on_straight_edges(points)) == len(points), (name, k)
    e423 = Airfoil("e423").to_kulfan_airfoil()
    for x in (
        np.cosspace(0, 1, 7),
        np.linspace(0, 1, 7),
        np.array([0, 0.025, 0.1, 0.3, 0.6, 0.9, 1]),
    ):
        points = np.concatenate(
            [e423.upper_coordinates(x[::-1]), e423.lower_coordinates(x[1:])]
        )
        assert len(_with_points_on_straight_edges(points)) == len(points)


def test_fit_of_a_plate_at_any_spacing():
    """
    A plate 5% thick given by 9 stations a side, at x = x_cos ** p, has one fit for every spacing, that of the plate. The
    fit of the points alone was 6.4% to 12.1% thick, by the spacing. From p = 0.77 to 0.85, a rule that looks for long
    edges can find them on one side only: that side is then fitted as a polygon and the other one not, with a lift
    coefficient of +0.09 at 0 degrees.
    """
    x_cos, x = (1 - np.cos(np.linspace(0, np.pi, 9))) / 2, np.linspace(0, 1, 101)
    corners = np.array([[1, 0.025], [0, 0.025], [0, -0.025], [1, -0.025]])
    reference = Airfoil(coordinates=on_edges(corners)).to_kulfan_airfoil()
    for p in (0.5, 0.77, 0.8, 0.85, 1.0, 2.0):
        stations = x_cos**p
        sides = [
            np.stack([stations[::-1], np.full(9, 0.025)], 1),
            np.stack([stations, np.full(9, -0.025)], 1),
        ]
        plate = np.concatenate(sides)
        fit = Airfoil(coordinates=plate).to_kulfan_airfoil()
        for side in ("upper_coordinates", "lower_coordinates"):
            assert getattr(fit, side)(x) == pytest.approx(
                getattr(reference, side)(x), abs=0.005
            ), p


def test_fit_of_a_flap_given_by_stations_off_their_lines():
    """
    A plate 2% thick with a flap of 20 degrees, given by 10 stations a side that are 3e-4 off its lines, so that they
    don't lie on them to their 4 decimals: their fit leaves the outline by more than its thickness, so it follows the
    straight edges, as for fewer points. The fit of the points alone was 3.3% thick, with a lift coefficient of 1.10 at
    0 degrees, against 1.22 for the outline (Re = 500,000).
    """
    d = 0.25 * math.tan(math.radians(20))
    corners = np.array(
        [
            [1, 0.01 - d],
            [0.75, 0.01],
            [0, 0.01],
            [0, -0.01],
            [0.75, -0.01],
            [1, -0.01 - d],
        ]
    )
    stations = np.union1d(
        np.round((1 - np.cos(np.linspace(0, np.pi, 8))) / 2, 4), [0.5, 0.75]
    )
    jitter = 3e-4 * (-1.0) ** np.arange(len(stations))
    sides = [
        np.stack(
            [
                stations,
                np.round(
                    np.interp(stations, [0, 0.75, 1], corners[[2, 1, 0], 1]) + jitter, 4
                ),
            ],
            1,
        )[::-1],
        np.stack(
            [
                stations,
                np.round(np.interp(stations, [0, 0.75, 1], corners[3:, 1]) - jitter, 4),
            ],
            1,
        ),
    ]
    fit = Airfoil(coordinates=np.concatenate(sides)).to_kulfan_airfoil()
    reference = Airfoil(coordinates=on_edges(corners)).to_kulfan_airfoil()
    x = np.linspace(0, 1, 101)
    for side in ("upper_coordinates", "lower_coordinates"):
        assert getattr(fit, side)(x) == pytest.approx(
            getattr(reference, side)(x), abs=0.005
        )


@pytest.mark.parametrize("n_points", [0, 400])
def test_closed_trailing_edge(n_points):
    """
    A closed outline that ends on a straight face between two corners has that face as its trailing edge, as an open one
    has, also where the face is given by many points, slanted by 40 degrees, or at the end of a flap. Before, the chord
    of a closed outline went to the corner where it ends: a closed box 12% thick, given by 400 points, had a lift
    coefficient of -0.70 at 0 degrees, against 0.16 open, and a closed plate 2% thick had -0.45. A face slanted by 40
    degrees raised an error, and so did an open box 24% thick given by 400 points.
    """

    def outline(t: float, slant: float = 0.0, flap: float = 0.0) -> np.ndarray:
        d = 0.25 * math.tan(math.radians(flap))
        return np.array(
            [
                [1, t / 2 - d],
                *([[0.75, t / 2]] if flap else []),
                [0, t / 2],
                [0, -t / 2],
                *([[0.75, -t / 2]] if flap else []),
                [1 + t * math.tan(math.radians(slant)), -t / 2 - d],
                [1, t / 2 - d],
            ]
        )

    x = np.linspace(0, 1, 101)
    boxes, slanted = (
        [outline(t) for t in (0.12, 0.24)],
        [outline(0.02, slant) for slant in (-20, 12, 40)],
    )
    for closed in (*boxes, *slanted, outline(0.02, flap=20)):
        opened = closed[:-1]
        if n_points:
            closed, opened = on_edges(closed, n_points), on_edges(opened, n_points)
        fits = [Airfoil(coordinates=c).to_kulfan_airfoil() for c in (closed, opened)]
        for side in ("upper_coordinates", "lower_coordinates"):
            assert getattr(fits[0], side)(x) == pytest.approx(
                getattr(fits[1], side)(x), abs=0.002
            )
    # Slanted by 45 degrees or more, the face's upper corner turns by no more than 45 degrees, so the face is no trailing
    # edge, and its lower corner lies behind the one that the outline ends at. This raised an error before too, but it
    # said to use `normalize_coordinates=True`, which was already on.
    for slant in (45, 60):
        closed = outline(0.02, slant)
        with pytest.raises(ValueError, match="Start its outline at its trailing edge"):
            Airfoil(
                coordinates=on_edges(closed, n_points) if n_points else closed
            ).to_kulfan_airfoil()


def test_polar_of_a_flat_plate():
    """
    A flat plate 2% thick, given by its corners, had a lift coefficient of 4.06 at 4 degrees, not near 2 pi alpha. It is
    symmetric: at 0 degrees, its lift coefficient is near 0, as of the same outline given by 400 points (-0.01). (Its
    chord runs from a corner of its nose, the point farthest from the trailing edge, 0.5 degrees off its axis.)
    """
    plate = Airfoil(
        coordinates=[[1, 0.01], [0, 0.01], [0, -0.01], [1, -0.01], [1, 0.01]]
    )
    CL = plate.get_aero_from_neuralfoil(alpha_deg=np.array([0.0, 4.0]), Re=5e5)["CL"]
    assert CL[0] == pytest.approx(0, abs=0.02)
    assert CL[1] == pytest.approx(2 * np.pi * np.radians(4), rel=0.2)


def test_get_kulfan_parameters_without_normalization():
    """
    The spline of `repanel()` can move the leading edge to an x of about -1e-5, whose square root is NaN. This gave the
    error "SVD did not converge".
    """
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


@pytest.mark.parametrize("use_leading_edge_modification", [True, False])
def test_both_fitting_methods_find_the_same_parameters(use_leading_edge_modification):
    """
    Kulfan parameters come back from coordinates made of them. (The "opti" method crashed with a NameError.)
    """
    parameters = dict(
        lower_weights=np.array([-0.18, -0.1, -0.12, -0.05]),
        upper_weights=np.array([0.2, 0.25, 0.2, 0.3]),
        leading_edge_weight=0.1 * use_leading_edge_modification,
        TE_thickness=0.01,
    )
    coordinates = get_kulfan_coordinates(**parameters, n_points_per_side=200)
    for method, tolerance in [("least_squares", 1e-3), ("opti", 5e-3)]:
        fit = get_kulfan_parameters(
            coordinates,
            n_weights_per_side=4,
            normalize_coordinates=False,
            use_leading_edge_modification=use_leading_edge_modification,
            method=method,
        )
        for key, value in parameters.items():
            assert fit[key] == pytest.approx(value, abs=tolerance), (method, key)
