import itertools
import warnings

import aerosandbox as asb
import numpy as onp
import pytest


def test_eq_with_shape_mismatched_array_attributes():
    """
    Comparing two AeroSandbox objects whose array attributes have different
    shapes should return False, not raise a ValueError.

    (With NumPy 2.x, `==` on non-broadcastable arrays raises ValueError.)
    """
    mp1 = asb.MassProperties(mass=onp.array([1.0, 2.0, 3.0]))
    mp2 = asb.MassProperties(mass=onp.array([1.0, 2.0]))

    assert (mp1 == mp2) is False
    assert (mp2 == mp1) is False
    assert (mp1 != mp2) is True


def test_eq_with_equal_and_unequal_array_attributes():
    mp1 = asb.MassProperties(mass=onp.array([1.0, 2.0]))
    mp2 = asb.MassProperties(mass=onp.array([1.0, 2.0]))
    mp3 = asb.MassProperties(mass=onp.array([1.0, 3.0]))

    assert mp1 == mp2
    assert mp1 != mp3


def test_array_protocol_accepts_copy_keyword():
    """
    NumPy 2.0's `__array__` protocol requires `dtype` and `copy` keyword
    arguments; without them, NumPy emits a DeprecationWarning (which will
    eventually become a TypeError).
    """
    mp = asb.MassProperties(mass=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Any DeprecationWarning -> failure
        arr = onp.asarray(mp)
        arr_copied = onp.asarray(mp, copy=True)

    for a in [arr, arr_copied]:
        assert a.shape == ()
        assert a.dtype == onp.dtype("O")
        assert a[()] is mp

    ### A no-copy conversion is impossible, and should say so per the protocol:
    with pytest.raises(ValueError):
        onp.asarray(mp, copy=False)


def test_len_error_message_for_mismatched_vectorized_lengths():
    mp = asb.MassProperties(
        mass=onp.array([1.0, 2.0, 3.0]),
        x_cg=onp.array([0.0, 1.0]),
    )
    with pytest.raises(ValueError, match="State variables appear vectorized"):
        len(mp)


def test_generate_possible_set_of_point_masses_roundtrip():
    """
    Regression test for the internal length-scale estimate (radius of
    gyration is sqrt(I / m), not sqrt(I) / m): the generated point masses
    must recombine into the original mass properties, including for masses
    far from 1 kg.
    """
    mp = asb.MassProperties(
        mass=500.0,
        x_cg=1.0,
        y_cg=-0.5,
        z_cg=0.25,
        Ixx=20.0,
        Iyy=30.0,
        Izz=40.0,
        Ixy=1.0,
        Iyz=-2.0,
        Ixz=3.0,
    )
    point_masses = mp.generate_possible_set_of_point_masses()

    for pm in point_masses:
        assert pm.is_point_mass()

    assert mp.allclose(sum(point_masses), rtol=1e-4, atol=1e-6)


def random_point_masses(rng, kind: str) -> asb.MassProperties:
    """
    Creates the mass properties of 6 random point masses in space, in a plane, or on a line.
    """
    dimensions = {"space": 3, "plane": 2, "line": 1}[kind]
    points = rng.normal(size=3) * 5 + rng.normal(size=(6, dimensions)) @ rng.normal(
        size=(dimensions, 3)
    )
    return sum(
        asb.MassProperties(mass=mass, x_cg=x, y_cg=y, z_cg=z)
        for mass, (x, y, z) in zip(rng.uniform(0.1, 2, size=6), points)
    )


@pytest.mark.parametrize("kind", ["space", "plane", "line"])
def test_real_bodies_are_physically_possible(kind):
    """
    Plates and rods are on the edge of what is possible (e.g., Ixx + Iyy = Izz for a plate), so
    round-off must not matter. (Before, 24% of plates and 68% of rods were called impossible.)
    Every such body can also be replaced by a set of point masses.
    """
    rng = onp.random.default_rng(0)
    for _ in range(30):
        mp = random_point_masses(rng, kind)
        assert mp.is_physically_possible()

        point_masses = mp.generate_possible_set_of_point_masses()
        assert all(pm.is_point_mass() for pm in point_masses)
        assert mp.allclose(sum(point_masses), rtol=1e-6, atol=1e-6)


def test_impossible_bodies():
    for inertias in [(1, 1, 2.01), (-0.01, 1, 1)]:
        mp = asb.MassProperties(mass=1, **dict(zip(["Ixx", "Iyy", "Izz"], inertias)))
        assert not mp.is_physically_possible()
        with pytest.raises(ValueError, match="not physically possible"):
            mp.generate_possible_set_of_point_masses()


def test_iteration():
    """
    Iterating over a MassProperties object ends. (Before, it did not for a scalar one.)
    """
    scalar = asb.MassProperties(mass=3)
    assert [mp.mass for mp in itertools.islice(scalar, 10)] == [3]
    assert [mp.mass for mp in asb.MassProperties(mass=onp.array([1, 2]))] == [1, 2]
    with pytest.raises(IndexError):
        asb.MassProperties(mass=3)[1]


def test_AVL_mass_file(tmp_path):
    """
    All ten numbers are in the mass file, in the order and with the signs that AVL expects, on a
    line that fits into the 128 characters that AVL 3.40 reads. (Before, AVL read Iyz as 0.)
    """
    x = 1.2345678e-5  # A number that takes many characters
    mp = asb.MassProperties(
        mass=x, x_cg=-x, y_cg=-x, z_cg=-x, Ixx=x, Iyy=2 * x, Izz=x, Ixy=x, Ixz=x, Iyz=x
    )
    mp.export_AVL_mass_file(tmp_path / "airplane.mass")
    line = (tmp_path / "airplane.mass").read_text().rstrip().split("\n")[-1]

    assert len(line) <= 128
    # In AVL's order: mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz. AVL's products of inertia have
    # the opposite sign.
    assert [float(value) for value in line.split()] == pytest.approx(
        [x, -x, -x, -x, x, 2 * x, x, -x, -x, -x], rel=1e-5
    )


def test_shape_mass_properties_helpers_are_exported():
    """
    The mass_properties_of_* helpers should be importable from
    aerosandbox.weights and from the top-level aerosandbox namespace,
    just like their sibling mass_properties_from_radius_of_gyration.
    """
    import aerosandbox.weights

    for name in [
        "mass_properties_from_radius_of_gyration",
        "mass_properties_of_ellipsoid",
        "mass_properties_of_sphere",
        "mass_properties_of_rectangular_prism",
        "mass_properties_of_cube",
    ]:
        assert callable(getattr(asb, name))
        assert callable(getattr(aerosandbox.weights, name))

    mp = asb.mass_properties_of_sphere(mass=2.0, radius=3.0)
    assert mp.Ixx == pytest.approx(0.4 * 2.0 * 3.0**2)


if __name__ == "__main__":
    pytest.main([__file__])
