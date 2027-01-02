"""
Tests of `mass_properties()` of wings, fuselages, and airplanes.
"""

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.geometry.polygon import Polygon

attributes = [
    *("mass", "x_cg", "y_cg", "z_cg"),
    *("Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz"),
]


def to_array(mass_props: asb.MassProperties) -> np.ndarray:
    return np.array([float(getattr(mass_props, a)) for a in attributes])


def from_second_moments(mass, center, second_moments) -> asb.MassProperties:
    """
    Converts the central second moments of mass (S = integral of r * r^T dm) to MassProperties.
    """
    inertia = np.trace(second_moments) * np.eye(3) - second_moments
    return asb.MassProperties(
        mass,
        *center,
        *(inertia[i, i] for i in range(3)),
        *(inertia[i, j] for i, j in [(0, 1), (1, 2), (0, 2)]),
    )


def from_samples(points, masses) -> asb.MassProperties:
    """
    Computes the mass properties of a set of point masses.
    """
    mass = np.sum(masses)
    center = masses @ points / mass
    r = points - center
    return from_second_moments(mass, center, (r * masses.reshape(-1, 1)).T @ r)


def assert_close(actual, expected, rel) -> None:
    """
    Compares mass properties. Tolerances are relative to the mass, to the size of the body (as given
    by its inertia), and to its largest moment of inertia.
    """
    actual, expected = to_array(actual), to_array(expected)
    inertia = np.max(expected[4:7])
    scale = np.array(
        [expected[0], *[(inertia / expected[0]) ** 0.5] * 3, *[inertia] * 6]
    )
    assert np.max(np.abs(actual - expected) / scale) < rel


def make_body(*xsecs, **kwargs) -> asb.Fuselage:
    """
    Makes a body along the x-axis, from (x, width, height) tuples.
    """
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], width=width, height=height, **kwargs)
            for x, width, height in xsecs
        ]
    )


def make_wing(*xsecs, **kwargs) -> asb.Wing:
    """
    Makes a wing from (xyz_le, chord, twist, airfoil) tuples.
    """
    return asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist_deg=twist, airfoil=airfoil)
            for xyz_le, chord, twist, airfoil in xsecs
        ],
        **kwargs,
    )


naca0012 = asb.Airfoil("naca0012")
naca4412 = asb.Airfoil("naca4412")
sd7037 = asb.Airfoil("sd7037")
box = asb.Airfoil("box", np.array([[1, 0.1], [0, 0.1], [0, -0.1], [1, -0.1]]))

wings = {
    "twist_taper_sweep": make_wing(
        ([1, 0, 0], 1, 3, naca4412), ([1.3, 2, 0], 0.5, -5, naca4412)
    ),
    "glider": make_wing(
        ([0, 0, 0], 0.2, 2, sd7037),
        ([0.02, 1, 0.1], 0.15, 0, sd7037),
        ([0.05, 1.4, 0.4], 0.08, -5, naca0012),
        symmetric=True,
    ),
    "winglet": make_wing(
        ([0, 0, 0], 1, 0, naca4412),
        ([0, 2, 0], 1, 0, naca4412),
        ([0.5, 2.2, 1.5], 0.5, 0, naca4412),
    ),
    "fin": make_wing(([5, 0, 0], 1, 0, naca0012), ([6, 0, 1.5], 0.5, 0, naca0012)),
}


### Closed forms


def test_solid_bodies_match_closed_forms():
    """
    Compares solids with their closed forms, from
    https://en.wikipedia.org/wiki/List_of_moments_of_inertia. Round outlines have 360 straight
    edges, so their area is 0.005% low, and their inertia up to 0.01%.
    """
    ### A box of 3 x 0.8 x 0.5 m
    solid = make_body((0, 0.8, 0.5), (3, 0.8, 0.5), shape=1e4)
    expected = asb.mass_properties_of_rectangular_prism(20 * 1.2, 3, 0.8, 0.5)
    expected.x_cg = 1.5
    assert_close(solid.mass_properties(density=20), expected, rel=1e-3)

    ### A cylinder with a radius of 0.5 m, and a length of 3 m
    solid = make_body((0, 1, 1), (3, 1, 1))
    mass = 20 * np.pi / 4 * 3
    I_transverse = mass * (3 * 0.5**2 + 3**2) / 12
    expected = asb.MassProperties(
        mass, 1.5, 0, 0, mass * 0.5**2 / 2, I_transverse, I_transverse
    )
    assert_close(solid.mass_properties(density=20), expected, rel=1.1e-4)

    ### A cone with a radius of 0.5 m, and a length of 3 m, in both directions
    mass = 20 * np.pi / 4 * 3 / 3
    I_transverse = mass * (3 / 20 * 0.5**2 + 3 / 80 * 3**2)
    expected = asb.MassProperties(
        mass, 2.25, 0, 0, 0.3 * mass * 0.5**2, I_transverse, I_transverse
    )
    solid = make_body((0, 0, 0), (3, 1, 1))
    assert_close(solid.mass_properties(density=20), expected, rel=1.1e-4)
    solid = make_body((3, 1, 1), (0, 0, 0))
    assert_close(solid.mass_properties(density=20), expected, rel=1.1e-4)

    ### An ellipsoid with semi-axes of 1, 0.5, and 0.3 m, from 60 sections
    theta = np.linspace(0, np.pi, 61)
    solid = make_body(*[(-np.cos(t), np.sin(t), 0.6 * np.sin(t)) for t in theta])
    expected = asb.mass_properties_of_ellipsoid(
        20 * 4 / 3 * np.pi * 0.15, radius_x=1, radius_y=0.5, radius_z=0.3
    )
    assert_close(solid.mass_properties(density=20), expected, rel=3e-3)


def test_skins_match_closed_forms():
    """
    Compares skins with their closed forms: open tubes, cones, spheres (of 60 sections), and a box of six plates.
    """
    ### A tube with a radius of 0.5 m, and a length of 3 m
    mass = 0.4 * np.pi * 3
    I_transverse = mass * (6 * 0.5**2 + 3**2) / 12
    expected = asb.MassProperties(
        mass, 1.5, 0, 0, mass * 0.5**2, I_transverse, I_transverse
    )
    skin = make_body((0, 1, 1), (3, 1, 1)).mass_properties(areal_density=0.4)
    assert_close(skin, expected, rel=1e-9)

    ### A cone without its base. (The mass is distributed like that of a flat triangle.)
    mass = 0.4 * np.pi * 0.5 * (3**2 + 0.5**2) ** 0.5
    I_transverse = mass * (0.5**2 / 4 + 3**2 / 18)
    expected = asb.MassProperties(
        mass, 2, 0, 0, mass * 0.5**2 / 2, I_transverse, I_transverse
    )
    skin = make_body((0, 0, 0), (3, 1, 1)).mass_properties(areal_density=0.4)
    assert_close(skin, expected, rel=1e-9)

    ### A sphere with a radius of 0.5 m
    theta = np.linspace(0, np.pi, 61)
    sphere = make_body(*[(-np.cos(t) / 2, np.sin(t), np.sin(t)) for t in theta])
    mass = 0.4 * np.pi
    expected = asb.MassProperties(mass, 0, 0, 0, *[2 / 3 * mass * 0.5**2] * 3)
    assert_close(sphere.mass_properties(areal_density=0.4), expected, rel=2e-3)

    ### A box of 3 x 0.8 x 0.5 m, with flat ends
    skin = make_body(
        *[(0, 0, 0), (0, 0.8, 0.5), (3, 0.8, 0.5), (3, 0, 0)], shape=np.inf
    ).mass_properties(areal_density=0.4)
    size = np.array([3, 0.8, 0.5])
    mass, second_moments = 0, np.zeros(3)
    for normal in range(3):
        mass_of_pair = 0.4 * 2 * np.prod(size) / size[normal]
        mass += mass_of_pair
        second_moments += (
            mass_of_pair * size**2 * np.where(np.arange(3) == normal, 1 / 4, 1 / 12)
        )
    expected = from_second_moments(mass, [1.5, 0, 0], np.diag(second_moments))
    assert_close(skin, expected, rel=1e-9)


def test_swept_wing_with_dihedral_matches_closed_form():
    """
    A wing with a rectangular airfoil, sweep and dihedral is a parallelepiped with the edges e_i
    (along the chord, the span, and the thickness). Its second moments are m / 12 * sum(e_i * e_i^T).
    """
    span_vector = np.array([0.5, 2, 1.5])
    wing = make_wing(([4, 1, 2], 1, 0, box), ([4.5, 3, 3.5], 1, 0, box))
    edges = np.array([[1, 0, 0], span_vector, [0, -0.2 * 0.6, 0.2 * 0.8]])
    mass = 20 * 1 * 0.2 * 2.5
    solid = from_second_moments(
        mass, [4, 1, 2] + (edges[0] + edges[1]) / 2, mass / 12 * edges.T @ edges
    )
    assert_close(wing.mass_properties(density=20), solid, rel=1e-12)

    ### The spar is a rod through the quarter chord
    mass = 0.3 * np.linalg.norm(span_vector)
    spar = from_second_moments(
        mass,
        np.array([4.25, 1, 2]) + span_vector / 2,
        mass / 12 * np.outer(span_vector, span_vector),
    )
    assert_close(wing.mass_properties(linear_density=0.3), spar, rel=1e-12)

    ### All parts at once
    assert_close(
        wing.mass_properties(density=20, areal_density=0.4, linear_density=0.3),
        solid + wing.mass_properties(areal_density=0.4) + spar,
        rel=1e-12,
    )

    ### Both sides
    wing.symmetric = True
    both = wing.mass_properties(density=20)
    assert both.mass == pytest.approx(2 * solid.mass)
    assert both.y_cg == both.Ixy == both.Iyz == 0
    assert both.Ixz == pytest.approx(
        2 * solid.Ixz
    )  # As x_cg and z_cg are the same on both sides
    assert both.Ixx == pytest.approx(2 * (solid.Ixx + solid.mass * solid.y_cg**2))


def test_tapered_wing_of_constant_thickness():
    """
    A tail cut from a 6 mm sheet, with a tapered chord, so that its airfoils differ. Its closed form is
    that of a trapezoidal plate. (With splines through the 4 points of each airfoil, the mass was 7.4
    times too high.) The corners of airfoils that differ in thickness do not connect exactly to each
    other, so this is only accurate to 0.2%.
    """

    def sheet(thickness):
        t = thickness / 2
        return asb.Airfoil("sheet", np.array([[1, t], [0, t], [0, -t], [1, -t]]))

    t, b, c0, c1 = 0.006, 0.3, 0.2, 0.1
    wing = make_wing(
        ([0, 0, 0], c0, 0, sheet(t / c0)), ([0, b, 0], c1, 0, sheet(t / c1))
    )

    ### Integrate over the span, by quadrature that is exact for polynomials (here, of degree 3)
    eta, weights = np.polynomial.legendre.leggauss(4)
    eta, weights = (eta + 1) / 2, weights / 2
    chord, y = c0 + (c1 - c0) * eta, b * eta
    dm = 30 * t * b * chord * weights
    mass, x_cg, y_cg = sum(dm), sum(dm * chord / 2) / sum(dm), sum(dm * y) / sum(dm)
    assert mass == pytest.approx(0.0081)
    Sxx = sum(dm * chord**2 / 3) - mass * x_cg**2
    Syy = sum(dm * y**2) - mass * y_cg**2
    Sxy = sum(dm * y * chord / 2) - mass * x_cg * y_cg
    expected = from_second_moments(
        mass,
        [x_cg, y_cg, 0],
        np.array([[Sxx, Sxy, 0], [Sxy, Syy, 0], [0, 0, mass * t**2 / 12]]),
    )
    assert_close(wing.mass_properties(density=30), expected, rel=2e-3)

    ### The skin: top and bottom, the front, and the back edge
    area = 2 * b * (c0 + c1) / 2 + t * b + t * (b**2 + (c0 - c1) ** 2) ** 0.5
    skin = wing.mass_properties(areal_density=1)
    assert skin.mass == pytest.approx(area, rel=5e-3)


@pytest.mark.parametrize("name", ["plate", "diamond"])
def test_airfoils_with_corners(name):
    """
    Lofts airfoils with corners to the same airfoil at half the thickness. The thickness is linear
    along the span, so the volume is that at the mean thickness. (With splines, it was up to 18 times
    too high.)
    """
    coordinates = {
        "plate": [[1, 0.01], [0, 0.01], [0, -0.01], [1, -0.01]],
        "diamond": [[1, 0], [0.5, 0.03], [0, 0], [0.5, -0.03]],
    }[name]
    thick = asb.Airfoil(name, np.array(coordinates))
    thin = asb.Airfoil(name, np.array(coordinates) * np.array([1, 0.5]))
    wing = make_wing(([0, 0, 0], 1, 0, thick), ([0, 2, 0], 1, 0, thin))
    assert wing.mass_properties(density=1).mass == pytest.approx(
        2 * 0.75 * thick.area(), rel=2e-3
    )


def test_airfoils_with_vertical_edges_joined_to_another():
    """
    A plate, whose nose is a vertical edge between two points of the least x, lofted to a NACA airfoil: where their
    points are joined at the same x/c, each keeps its own outline exactly, its nose too (see `_chart._PointsChart`).
    """
    coordinates = [[1, 0.01], [0, 0.01], [0, -0.01], [1, -0.01]]
    airfoils = [asb.Airfoil("plate", np.array(coordinates)), asb.Airfoil("naca2412")]
    wing = make_wing(([0, 0, 0], 1, 0, airfoils[0]), ([0, 2, 0], 1, 0, airfoils[1]))
    for airfoil, outline in zip(airfoils, wing._outline_coordinates()):
        points, outline = np.asarray(airfoil.coordinates), np.asarray(outline)
        assert np.all(np.any(np.all(np.abs(points[:, None] - outline[None]) < 1e-15, axis=2), axis=1))  # All its points
        if airfoil.name == "plate":  # And more on its lines (the NACA airfoil's nose, between two of its points)
            assert asb.Airfoil("joined", outline).area() == pytest.approx(airfoil.area(), rel=1e-12)


@pytest.mark.parametrize("hooked_first", [True, False])
def test_airfoil_whose_x_steps_back_joined_to_another(hooked_first):
    """
    A side that turns back in x (a hook near the nose, or a vertical step) has no x/c at which to join another airfoil:
    the error names the wing, the cross-sections, the airfoil and the cure. Alone (scaled, twisted, or with a step in
    its chord), it works: its points join themselves, by straight lines.
    """
    hook = np.array(asb.Airfoil("naca0012").coordinates)
    le = int(np.argmin(hook[:, 0]))
    hook[le - 4, 0] = hook[le - 2, 0] * 0.5
    stepped = asb.Airfoil("stepped", np.array([[1, 0.01], [0.5, 0.01], [0.5, 0.06], [0.02, 0.06], [0, 0], [1, 0]]))
    for odd in (asb.Airfoil("hooked", hook), stepped):
        airfoils = [odd, asb.Airfoil("naca2412").repanel(400)]
        if not hooked_first:
            airfoils = airfoils[::-1]
        wing = make_wing(*(([0.05 * i, 0.5 * i, 0], 1 - 0.1 * i, 0, a) for i, a in enumerate(airfoils)))
        with pytest.raises(ValueError, match=rf"'Untitled' joins different airfoils between cross-sections 0 and 1.*"
                                             rf"airfoil '{odd.name}' \(of cross-section {0 if hooked_first else 1}\)"
                                             r" turns back in x.*to_kulfan_airfoil"):
            wing.volume()
        alone = make_wing(([0, 0, 0], 1, 0, odd), ([0.1, 1, 0], 0.5, 0, odd), ([0.1, 1, 0], 0.4, -5, odd))
        own = asb.Airfoil("own", np.asarray(odd.coordinates)).area()
        assert alone.volume() == pytest.approx(own * (1 + 0.5 + 0.25) / 3, rel=1e-12)  # Of its polygon: no x/c
        alone.xsecs.append(asb.WingXSec([0.1, 1.5, 0.1], 0.3, twist_deg=-8, airfoil=odd))
        assert alone.volume() > 0 and alone.mesh_body()[0].shape[1] == 3


def test_thin_airfoil_has_a_mass():
    """The check for a mass of zero compares with the scale of the terms that cancel, not with the volume's."""
    thin = asb.Airfoil("thin", np.array([[1, 0], [0.5, 5e-7], [0, 0], [0.5, -5e-7]]))
    wing = make_wing(([0, 0, 0], 1, 0, thin), ([0, 1, 0], 1, 0, thin))
    assert wing.mass_properties(density=1).mass == pytest.approx(thin.area(), rel=1e-6)


def test_mass_agrees_with_volumes_and_areas():
    """
    `volume()` and `area()` are exact for wings without twist and with one airfoil, except for the
    slope of the skin.
    """
    wing = make_wing(([0, 0, 0], 1, 0, sd7037), ([0.2, 3, 0], 0.5, 0, sd7037))
    assert wing.mass_properties(density=1).mass == pytest.approx(wing.volume())
    assert wing.mass_properties(areal_density=1).mass == pytest.approx(
        wing.area("wetted"), rel=2e-3
    )
    body = make_body((0, 0.5, 0.3), (2, 0.1, 0.9))
    assert body.mass_properties(density=1).mass == pytest.approx(
        body.volume(), rel=6e-5
    )


### Independent numerical integration


def test_fuselage_matches_random_points():
    """
    Integrates a body with changing width, height, and center (but upright cross-sections) with
    random points. With 200,000 points, the standard deviation of the mass is 0.3%.
    """
    ### At x = 0 and x = 2: [center y, center z, width, height]
    start, stop = np.array([0.1, 0.2, 1.0, 0.4]), np.array([-0.2, 0.5, 0.3, 0.8])
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, y_c, z_c], width=width, height=height, shape=3.5)
            for x, (y_c, z_c, width, height) in [(0, start), (2, stop)]
        ]
    )
    low, high = np.array([0, -0.4, 0]), np.array([2, 0.6, 0.9])
    n = 200_000
    points = np.random.default_rng(0).uniform(low, high, size=(n, 3))
    x, y, z = points.T
    y_c, z_c, width, height = [
        a + (b - a) * x / 2 for a, b in zip(start, stop, strict=True)
    ]
    is_inside = (
        np.abs((y - y_c) / (width / 2)) ** 3.5 + np.abs((z - z_c) / (height / 2)) ** 3.5
        < 1
    )
    expected = from_samples(
        points[is_inside], np.full(is_inside.sum(), 20 * np.prod(high - low) / n)
    )
    assert_close(fuselage.mass_properties(density=20), expected, rel=1e-2)


def test_wing_matches_quadrature_along_the_span():
    """
    Integrates a wing with twist, taper, sweep, and two airfoils. In between, the outline is the average of those of
    the cross-sections, so all moments are polynomials along the span, for which Gauss quadrature is exact.
    """

    def outline(x_le, chord, twist, airfoil):
        x, z = airfoil.coordinates.T * chord
        c, s = np.cosd(twist), np.sind(twist)
        return np.stack([x_le + c * x + s * z, c * z - s * x], axis=1)

    root = outline(0, 1, 8, naca4412)
    tip = outline(0.4, 0.5, -4, naca0012)

    masses, centers, second_moments = [], [], 0
    for eta, weight in zip(*np.polynomial.legendre.leggauss(4)):
        eta = (eta + 1) / 2
        section = Polygon((1 - eta) * root + eta * tip)
        x, z = section.centroid()
        dy = 2 * weight / 2
        masses.append(20 * section.area() * dy)
        centers.append([x, 2 * eta, z])
        Sxx, Szz, Sxz = section.Iyy(), section.Ixx(), section.Ixy()
        second_moments = second_moments + 20 * dy * np.array(
            [[Sxx, 0, Sxz], [0, 0, 0], [Sxz, 0, Szz]]
        )
    masses, centers = np.array(masses), np.array(centers)
    center = masses @ centers / np.sum(masses)
    r = centers - center
    second_moments = second_moments + (r * masses[:, None]).T @ r
    expected = from_second_moments(np.sum(masses), center, second_moments)

    wing = make_wing(([0, 0, 0], 1, 8, naca4412), ([0.4, 2, 0], 0.5, -4, naca0012))
    assert_close(wing.mass_properties(density=20), expected, rel=1e-3)


@pytest.mark.parametrize("name", wings.keys())
def test_wings_match_mesh(name):
    """
    Compares wings with a fine surface mesh, for the solid (by trimesh) and the skin (by placing a
    third of the mass of each triangle at the middle of each edge, which is exact).
    """
    trimesh = pytest.importorskip("trimesh")
    wing = wings[name]

    mesh = trimesh.Trimesh(*wing.mesh_body(method="tri", chordwise_resolution=200))
    inertia = mesh.moment_inertia
    expected = from_second_moments(
        mesh.volume, mesh.center_mass, np.trace(inertia) / 2 * np.eye(3) - inertia
    )
    assert_close(wing.mass_properties(density=1), expected, rel=3e-3)

    points, faces = wing.mesh_body(
        method="tri", chordwise_resolution=200, mesh_tips=False
    )
    a, b, c = [points[faces[:, i]] for i in range(3)]
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    expected = from_samples(
        np.concatenate([(a + b) / 2, (b + c) / 2, (c + a) / 2]), np.tile(areas / 3, 3)
    )
    assert_close(wing.mass_properties(areal_density=1), expected, rel=3e-3)


@pytest.mark.parametrize("name", wings.keys())
def test_wings_match_CAD(name):
    """
    Compares wings with the solids that CadQuery makes of them, with the mass properties that
    OpenCASCADE computes. (Those solids have splines as airfoils, with a trailing edge of at least
    0.01% of the chord.)
    """
    pytest.importorskip("cadquery")
    from cadquery import Shape
    from OCP.BRepGProp import BRepGProp  # ty: ignore[missing-module-member]  # OCP's stub lacks it
    from OCP.GProp import GProp_GProps  # ty: ignore[missing-module-member]  # OCP's stub lacks it

    expected = []
    for part in (
        asb.Airplane(wings=[wings[name]])
        .generate_cadquery_geometry(minimum_airfoil_TE_thickness=1e-4)
        .children
    ):
        assert isinstance(part.obj, Shape)  # Each part is a solid
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(part.obj.wrapped, properties, 1e-9)  # Adaptive
        center = properties.CentreOfMass()
        inertia = properties.MatrixOfInertia()  # Lengths are in millimeters
        expected.append(
            asb.MassProperties(
                properties.Mass() / 1e9,
                *(x / 1e3 for x in (center.X(), center.Y(), center.Z())),
                *(
                    inertia.Value(i, j) / 1e15
                    for i, j in [(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (1, 3)]
                ),
            )
        )
    assert_close(wings[name].mass_properties(density=1), sum(expected), rel=0.01)


### Invariance, sums, and errors


def test_position_does_not_matter():
    """
    Moving a body moves its center of gravity, and nothing else.
    """
    fuselage = make_body((0, 0, 0), (1, 0.4, 0.3), (3, 0.1, 0.2), shape=3)
    for body in [*wings.values(), fuselage]:
        densities = {"density": 20, "areal_density": 0.4, "linear_density": 0.3}
        mass_props = body.mass_properties(**densities)
        moved = body.translate([100, 0, -50]).mass_properties(**densities)
        moved.x_cg -= 100
        moved.z_cg += 50
        assert_close(moved, mass_props, rel=1e-9)
        assert mass_props.is_physically_possible()


def test_airplane_is_the_sum_of_its_parts():
    fuselage = make_body((0, 0, 0), (1, 0.4, 0.3), (5, 0.1, 0.2))
    airplane = asb.Airplane(wings=[wings["glider"], wings["fin"]], fuselages=[fuselage])
    densities = {"density": 20, "areal_density": 0.4, "linear_density": 0.3}
    assert_close(
        airplane.mass_properties(**densities),
        wings["glider"].mass_properties(**densities)
        + wings["fin"].mass_properties(**densities)
        + fuselage.mass_properties(**densities),
        rel=1e-12,
    )


def test_step_in_chord():
    """
    A wing with a step in chord is the sum of its two parts.
    """
    inner = [([0, 0, 0], 1, 0, naca0012), ([0, 2, 0], 1, 0, naca0012)]
    outer = [([0.25, 2, 0], 0.5, 0, naca0012), ([0.25, 4, 0], 0.5, 0, naca0012)]
    assert_close(
        make_wing(*inner, *outer).mass_properties(density=20),
        make_wing(*inner).mass_properties(density=20)
        + make_wing(*outer).mass_properties(density=20),
        rel=1e-12,
    )


def test_errors():
    with pytest.raises(ValueError, match="Wing 'Untitled' has a mass of zero"):
        wings["fin"].mass_properties()

    plate = asb.Airfoil("plate", np.array([[1, 0], [0.5, 0.05], [0, 0], [0.5, 0.05]]))
    wing = make_wing(([1, 0, 0], 1, 3, plate), ([1, 1, 0], 1, 3, plate))
    with pytest.raises(ValueError, match="areal_density"):
        wing.mass_properties(density=20)
    assert wing.mass_properties(density=20, areal_density=0.4).mass == pytest.approx(
        0.4 * plate.perimeter()  # Both sides of the plate
    )

    with pytest.raises(ValueError, match="at least 2 cross-sections"):
        asb.Fuselage(name="Pod").mass_properties(density=20)
    with pytest.raises(ValueError, match="no wings, fuselages or volumes"):
        asb.Airplane(s_ref=1, c_ref=1, b_ref=1).mass_properties(density=20)


def test_material_densities():
    """
    The tables are in SI units, and work as inputs: a foam wing with a covering film.
    """
    from aerosandbox.library import mass_structural as ms

    assert all(10 < density < 8000 for density in ms.material_densities.values())
    assert ms.material_densities["aluminum 6061"] == pytest.approx(2700, rel=0.01)  # Of the commonest metals, too
    assert all(0.01 < density < 0.1 for density in ms.material_areal_densities.values())
    wing = wings["glider"]
    mass_props = wing.mass_properties(
        density=ms.material_densities["EPS foam"],
        areal_density=ms.material_areal_densities["MonoKote film"],
    )
    assert mass_props.mass == pytest.approx(
        20 * wing.volume() + 0.061 * wing.area("wetted"), rel=0.01
    )


### Derivatives


def make_airplane(x) -> asb.Airplane:
    """
    An airplane that depends on 9 numbers.
    """
    kulfan_airfoil = asb.KulfanAirfoil("naca2412")
    kulfan_airfoil.upper_weights = kulfan_airfoil.upper_weights * x[7]
    return asb.Airplane(
        wings=[
            make_wing(
                ([0, 0.05, 0], x[0], x[1], naca4412),
                ([x[2], x[3], x[4]], x[5], 2, naca4412),
                ([0.4, 2 * x[3], 3 * x[4]], 0, 2, naca4412),  # A pointed tip
                symmetric=True,
            ),
            make_wing(
                ([3, 0, 0], x[0], 0, kulfan_airfoil), ([3, 0, x[3]], x[5], 0, naca0012)
            ),
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0),  # A pointed nose
                    asb.FuselageXSec(
                        xyz_c=[x[2], 0, x[4]], width=x[5], height=0.2, shape=x[6]
                    ),
                    asb.FuselageXSec(xyz_c=[2, 0, 0], radius=x[8]),
                    asb.FuselageXSec(xyz_c=[2, 0, 0], radius=0),  # A flat tail
                ]
            )
        ],
        s_ref=1,
        c_ref=1,
        b_ref=1,
    )


def test_derivatives():
    """
    With CasADi types, the results are the same as with NumPy, the gradients match finite
    differences, and the second derivatives (which IPOPT uses) are finite.
    """
    import casadi as cas

    def get_results(x):
        """The first 9 are for the geometry, and the last 3 are the densities."""
        return make_airplane(x).mass_properties(x[9], x[10], x[11])

    x = cas.MX.sym("x", 12)
    x0 = np.array([0.3, 3, 0.2, 1, 0.1, 0.2, 3, 1, 0.15, 20, 0.4, 0.1])
    mass_props = get_results(x)
    outputs = cas.vertcat(*[getattr(mass_props, a) for a in attributes])
    function = cas.Function("f", [x], [outputs, cas.jacobian(outputs, x)])
    values, jacobian = [output.full() for output in function(x0)]
    assert np.allclose(values.flatten(), to_array(get_results(x0)), atol=1e-12)

    step = 1e-5
    finite_differences = np.stack(
        [
            (to_array(get_results(x0 + dx)) - to_array(get_results(x0 - dx)))
            / (2 * step)
            for dx in step * np.eye(12)
        ],
        axis=1,
    )
    assert np.allclose(jacobian, finite_differences, rtol=1e-6, atol=1e-7)

    hessian = cas.Function("H", [x], [cas.hessian(mass_props.Iyy, x)[0]])
    assert np.all(np.isfinite(hessian(x0).full()))


def test_optimization():
    """
    Finds the taper of a foam wing with a given area and span that has the lowest Ixx for its mass
    (a tip chord at its lower limit), and where a battery has to be for a given center of gravity.
    """
    opti = asb.Opti()
    tip_chord = opti.variable(init_guess=0.2, lower=0.1, upper=0.3)
    x_battery = opti.variable(init_guess=0)
    wing = make_wing(
        ([0, 0, 0], 0.4 - tip_chord, 0, sd7037),
        ([0, 1, 0], tip_chord, 0, sd7037),
        symmetric=True,
    )
    wing_mass_props = wing.mass_properties(density=30, areal_density=0.1)
    total = wing_mass_props + asb.MassProperties(mass=0.2, x_cg=x_battery)
    opti.subject_to(total.x_cg == 0.06)
    opti.minimize(wing_mass_props.Ixx / wing_mass_props.mass)
    sol = opti.solve(verbose=False)

    assert sol(tip_chord) == pytest.approx(0.1, abs=1e-4)
    wing_mass_props = sol(wing).mass_properties(density=30, areal_density=0.1)
    total = wing_mass_props + asb.MassProperties(mass=0.2, x_cg=sol(x_battery))
    assert total.x_cg == pytest.approx(0.06)
