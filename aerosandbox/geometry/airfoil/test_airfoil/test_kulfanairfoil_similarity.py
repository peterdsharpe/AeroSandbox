import aerosandbox as asb
import pytest


def test_roundtrip_conversion_similarity():
    for name in [
        "dae11",
        "rae2822",
        "naca0012",
    ]:
        af = asb.Airfoil(name)
        kaf = af.to_kulfan_airfoil()
        kaf_a = kaf.to_airfoil()

        similarity = af.jaccard_similarity(kaf_a)
        print(f"Airfoil: {name}, Similarity: {similarity}")

        assert similarity > 0.995


def test_TE_angle():
    kaf = asb.KulfanAirfoil("naca4412")
    af = kaf.to_airfoil()

    assert kaf.TE_angle() == pytest.approx(af.TE_angle(), rel=0.1)


def test_TE_angle_of_thick_trailing_edge():
    kaf = asb.KulfanAirfoil("naca4412").set_TE_thickness(0.05)
    af = kaf.to_airfoil(n_coordinates_per_side=400)

    assert kaf.TE_angle() == pytest.approx(af.TE_angle(), abs=0.01)


@pytest.mark.parametrize(
    "name, LE_radius",
    [
        ("naca0012", 0.0158),
        ("naca4412", 0.0158),
        ("naca23012", 0.0158),
        ("naca23021", 0.0485),
    ],
)
def test_LE_radius_matches_published_values(name, LE_radius):
    """See Abbott & von Doenhoff, "Theory of Wing Sections", Appendix II."""
    kaf = asb.KulfanAirfoil(name)
    assert kaf.LE_radius() == pytest.approx(LE_radius, rel=0.1)


def test_LE_radius():
    kaf = asb.KulfanAirfoil("naca4412")
    af = kaf.to_airfoil()

    assert kaf.LE_radius() == pytest.approx(af.LE_radius(), rel=0.1)


def test_area():
    kaf = asb.KulfanAirfoil("naca4412")
    af = kaf.to_airfoil()

    assert kaf.area() == pytest.approx(af.area(), rel=0.01)


if __name__ == "__main__":
    test_roundtrip_conversion_similarity()
    pytest.main([__file__])
