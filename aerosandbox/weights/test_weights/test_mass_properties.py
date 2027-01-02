import functools
import itertools
import warnings

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb


def get_exact_inertia(masses, points, about):
    """Get the inertia tensor of point masses from its definition, sum(m * (|r|^2 * identity - r * r^T))."""
    return sum(
        m * (onp.dot(r, r) * onp.eye(3) - onp.outer(r, r))
        for m, r in zip(masses, points - onp.asarray(about))
    )


def test_adding_and_subtracting():
    """The sum of point masses has the properties that follow from their definition. Subtracting is the opposite."""
    rng = onp.random.default_rng(0)
    masses, points = rng.uniform(0.1, 2, size=7), rng.normal(size=(7, 3)) + [3, 0, -1]

    def add_up(selected):
        return sum(
            asb.MassProperties(mass=m, x_cg=x, y_cg=y, z_cg=z)
            for m, (x, y, z) in zip(masses[selected], points[selected])
        )

    total = add_up(slice(None))
    xyz_cg = masses @ points / masses.sum()
    assert total.mass == pytest.approx(masses.sum())
    assert total.xyz_cg == pytest.approx(xyz_cg)
    assert total.inertia_tensor == pytest.approx(
        get_exact_inertia(masses, points, about=xyz_cg)
    )
    about = [1.0, 2.0, -3.0]
    assert total.get_inertia_tensor_about_point(*about) == pytest.approx(
        get_exact_inertia(masses, points, about)
    )
    assert total.inv_inertia_tensor() @ total.inertia_tensor == pytest.approx(
        onp.eye(3), abs=1e-12
    )

    # Bodies, not only points
    front, rear = add_up(slice(0, 3)), add_up(slice(3, None))
    assert total.allclose(front + rear)
    assert front.allclose(total - rear)
    assert not front.allclose(rear)

    # A multiple is a stack of the same bodies at the same place
    assert (2 * front).allclose(front + front)
    assert (front * 3 / 3).allclose(front)
    assert (-front).mass == -front.mass
    with pytest.raises(TypeError, match="other MassProperties"):
        front + 1


def test_sums_with_no_mass():
    """
    A sum of two parts of no mass, as of two empty tanks, has its center of gravity at the mean of theirs: the limit
    where both masses vanish alike. So an airplane with a batch of fuel masses that starts at 0 has finite values and
    derivatives in any order of addition, with numbers, arrays and tensors, and with an `Opti`'s unknowns of the
    places. (It was a ZeroDivisionError, or NaN.) Masses of opposite sign, whose sum has no center of gravity, and
    unknown masses have the plain formula.
    """
    empty = asb.MassProperties(mass=0, x_cg=3)
    body = asb.MassProperties(mass=2, x_cg=1, Ixx=1, Iyy=2, Izz=3)
    assert (empty + empty + body).allclose(body)
    assert (empty + asb.MassProperties(mass=0.0, x_cg=4, Iyy=1)).x_cg == 3.5
    assert sum([asb.MassProperties()], start=asb.MassProperties()).mass == 0
    assert (body + asb.MassProperties(mass=3, x_cg=0.7)).x_cg == (2 * 1 + 3 * 0.7) / 5  # Exactly
    other = asb.MassProperties(mass=2, x_cg=3)
    for wrong in [lambda: body - body, lambda: (body - other) + other]:
        with pytest.raises(ZeroDivisionError):
            wrong()
    others = asb.MassProperties(mass=onp.array([1.0, 2.0]), x_cg=3)
    opti = asb.Opti()
    place, mass = opti.variable(1.0), opti.variable(0.0, lower=0)
    with onp.errstate(invalid="ignore", divide="ignore"):
        assert onp.isnan(((body - others) + others).x_cg).tolist() == [False, True]
        known = empty + asb.MassProperties(mass=onp.zeros(2), x_cg=place)  # Known masses, an unknown place
        assert asb.numpy.get_value(known.x_cg).tolist() == [2.0, 2.0]  # At the initial guess
        unknown = empty + asb.MassProperties(mass=mass, x_cg=place)  # The plain formula, NaN at the initial guess
        assert onp.isnan(asb.numpy.get_value(unknown.x_cg))

    def airplane(fuel):
        tanks = [asb.MassProperties(mass=fuel / 2, x_cg=2.2, y_cg=y, z_cg=0.1) for y in (-3, 3)]
        return sum([*tanks, asb.MassProperties(mass=500, x_cg=2.0, Ixx=1000, Iyy=2000, Izz=2500)])

    fuel = onp.array([0.0, 50.0])
    full = airplane(fuel)
    assert full.x_cg == pytest.approx((1000 + fuel * 2.2) / (500 + fuel))
    assert full.Ixx == pytest.approx(1000 + fuel * 9.01 - (500 + fuel) * full.z_cg**2)

    # The derivatives by the fuel at none, of the center of gravity and of the inertia: the tanks are 0.2 m aft and 3 m
    # to the side
    expected = [0.2 / 500, 9.01]
    torch = pytest.importorskip("torch")
    x = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    for name, slope in zip(("x_cg", "Ixx"), expected):
        (gradient,) = torch.autograd.grad(getattr(airplane(x), name).sum(), x)
        assert gradient.numpy() == pytest.approx([slope, slope])


def test_arrays_and_casadi():
    """The same numbers, whether the inputs are arrays or CasADi variables."""

    def compute(mass, x_cg):
        wing = asb.MassProperties(mass=mass, x_cg=x_cg, y_cg=0.5, Ixx=3, Ixz=0.1)
        engine = asb.MassProperties(mass=2, x_cg=-1, z_cg=0.3, Iyy=4)
        both = wing + engine
        return [getattr(both, name) for name in ("mass", "x_cg", "Ixx", "Iyy", "Ixz")]

    masses, positions = onp.array([1.0, 5.0]), onp.array([2.0, 3.0])
    results = compute(masses, positions)
    symbols = cas.MX.sym("mass"), cas.MX.sym("x_cg")
    function = cas.Function("f", symbols, compute(*symbols))
    for i in range(2):
        expected = [float(value) for value in function(masses[i], positions[i])]
        assert [value[i] for value in results] == pytest.approx(expected)
        assert compute(masses[i], positions[i]) == pytest.approx(expected)


def test_no_mass_gives_a_warning():
    with pytest.warns(UserWarning, match="zero mass"):
        assert asb.MassProperties(x_cg=1).mass == 0
    with warnings.catch_warnings():  # Nothing at all, as the start of a sum, is no mistake
        warnings.simplefilter("error")
        parts = [asb.MassProperties(mass=1, x_cg=1), asb.MassProperties(mass=3, x_cg=2)]
        assert sum(parts, start=asb.MassProperties()).x_cg == pytest.approx(1.75)


def test_repr():
    text = repr(asb.MassProperties(mass=1.5, x_cg=0.25, Ixy=-3))
    for part in ["Mass :            1.5", "0.25", "-3"]:
        assert part in text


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
    with pytest.raises(ValueError, match="don.t broadcast together"):
        len(mp)


def random_point_masses(rng, kind: str) -> asb.MassProperties:
    """
    Creates the mass properties of 6 random point masses in space, in a plane, or on a line.
    """
    dimensions = {"space": 3, "plane": 2, "line": 1}[kind]
    points = rng.normal(size=3) * 5 + rng.normal(size=(6, dimensions)) @ rng.normal(
        size=(dimensions, 3)
    )
    return functools.reduce(
        lambda a, b: a + b,
        (
            asb.MassProperties(mass=mass, x_cg=x, y_cg=y, z_cg=z)
            for mass, (x, y, z) in zip(rng.uniform(0.1, 2, size=6), points)
        ),
    )


@pytest.mark.parametrize("kind", ["space", "plane", "line"])
def test_real_bodies_are_physically_possible(kind):
    """
    Plates and rods are on the edge of what is possible (e.g., Ixx + Iyy = Izz for a plate), so
    round-off must not matter. (Before, 24% of plates and 68% of rods were called impossible.)
    Every such body can also be replaced by a set of point masses, also if it weighs far more than 1 kg.
    """
    rng = onp.random.default_rng(0)
    for _ in range(30):
        mp = random_point_masses(rng, kind) * 500
        assert mp.is_physically_possible()

        point_masses = mp.generate_possible_set_of_point_masses()
        assert all(pm.is_point_mass() for pm in point_masses)
        assert mp.allclose(functools.reduce(lambda a, b: a + b, point_masses), rtol=1e-6, atol=1e-6)


def test_rods_along_the_axes_are_physically_possible():
    for inertias in itertools.permutations((0, 1, 1)):
        rod = asb.MassProperties(mass=1, **dict(zip(["Ixx", "Iyy", "Izz"], inertias)))
        assert rod.is_physically_possible()


def test_impossible_bodies():
    for inertias in [
        *itertools.permutations((1, 1, 2.01)),
        *itertools.permutations((-0.01, 1, 1)),
    ]:
        mp = asb.MassProperties(mass=1, **dict(zip(["Ixx", "Iyy", "Izz"], inertias)))
        assert not mp.is_physically_possible()
        with pytest.raises(ValueError, match="not physically possible"):
            mp.generate_possible_set_of_point_masses()

    # Also of tensors (it raised)
    torch = pytest.importorskip("torch")
    mass = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    both = asb.MassProperties(mass=mass, x_cg=mass, Ixx=1.0, Iyy=1.0, Izz=1.0) + asb.MassProperties(
        mass=3.0, x_cg=2.0, Ixx=1.0, Iyy=1.0, Izz=1.0
    )
    assert both.is_physically_possible()
    assert not (-both).is_physically_possible()


def test_iteration():
    """
    Iterating over a MassProperties object ends. (Before, it did not for a scalar one.)
    """
    scalar = asb.MassProperties(mass=3)
    assert [mp.mass for mp in itertools.islice(scalar, 10)] == [3]
    assert [mp.mass for mp in asb.MassProperties(mass=onp.array([1, 2]))] == [1, 2]
    with pytest.raises(IndexError):
        asb.MassProperties(mass=3)[1]

    # An array of length 1 counts as a single value
    mp = asb.MassProperties(mass=onp.array([1, 2, 3]), x_cg=onp.array([5]), Ixx=6)
    assert len(mp) == 3
    assert (mp[-1].mass, mp[-1].x_cg, mp[-1].Ixx) == (3, 5, 6)
    assert list(mp[:2].mass) == [1, 2]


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


def test_shapes():
    """
    Compare with the formulas for solid bodies, e.g., from Meriam, Kraige and Bolton, "Engineering Mechanics: Dynamics",
    Table D/4. Also, 24 bricks make a larger brick.
    """
    ellipsoid = asb.mass_properties_of_ellipsoid(5, radius_x=1, radius_y=2, radius_z=3)
    assert ellipsoid.inertia_tensor == pytest.approx(onp.diag([13, 10, 5]))
    sphere = asb.mass_properties_of_sphere(mass=2, radius=3)
    assert sphere.inertia_tensor == pytest.approx(2 / 5 * 2 * 3**2 * onp.eye(3))
    prism = asb.mass_properties_of_rectangular_prism(12, 2, 3, 4)
    assert prism.inertia_tensor == pytest.approx(onp.diag([25, 20, 13]))
    cube = asb.mass_properties_of_cube(mass=6, side_length=2)
    assert cube.inertia_tensor == pytest.approx(4 * onp.eye(3))
    assert cube.xyz_cg == (0, 0, 0)

    def make_brick(x, y, z):
        brick = asb.mass_properties_of_cube(mass=0.5, side_length=1)
        brick.x_cg, brick.y_cg, brick.z_cg = x - 0.5, y - 1, z - 1.5
        return brick

    bricks = sum(
        make_brick(*i) for i in itertools.product(range(2), range(3), range(4))
    )
    assert bricks.allclose(prism)

    body = asb.mass_properties_from_radius_of_gyration(
        mass=2,
        **dict(x_cg=1, y_cg=2, z_cg=3),
        **dict(radius_of_gyration_x=4, radius_of_gyration_y=5, radius_of_gyration_z=6),
    )
    assert body.xyz_cg == (1, 2, 3)

    ### A rod along y is a body with a radius of gyration of length / sqrt(12) about x and z
    rod = asb.mass_properties_of_rod(mass=3, start=[1, -1, 2], end=[1, 3, 2])
    assert rod.allclose(
        asb.mass_properties_from_radius_of_gyration(
            mass=3,
            **dict(x_cg=1, y_cg=1, z_cg=2),
            **dict(radius_of_gyration_x=4 / 12**0.5, radius_of_gyration_z=4 / 12**0.5),
        )
    )
    ### A slanted one: m / 12 * (L^2 * identity - d d^T), and, with the signs of the products, many points along it
    start, end = onp.array([0.5, -1, 2]), onp.array([2.5, 1, -1])
    rod = asb.mass_properties_of_rod(mass=2, start=start, end=end)
    d = end - start
    assert rod.inertia_tensor == pytest.approx(
        2 / 12 * (d @ d * onp.eye(3) - onp.outer(d, d))
    )
    n = 1000
    points = [asb.MassProperties(2 / n, *(start + (i + 0.5) / n * d)) for i in range(n)]
    points = sum(points[1:], points[0])
    assert rod.allclose(points, rtol=1e-5)
    ### Three rods: ends of shape (3, 3), points with x, y and z last, or lists [x, y, z] of arrays, as in 4.x
    starts, ends = onp.stack([start, start + 1, start - 1]), onp.stack([end, end, end + 2])
    for batch in (asb.mass_properties_of_rod(mass=2, start=starts, end=ends),
                  asb.mass_properties_of_rod(mass=2, start=list(starts.T), end=list(ends.T))):
        for i in range(3):
            assert batch[i].allclose(asb.mass_properties_of_rod(mass=2, start=starts[i], end=ends[i]))
    assert body.inertia_tensor == pytest.approx(onp.diag([32, 50, 72]))


def test_inertia_tensors_of_a_batch_have_the_batch_first():
    """A batch, with some inertias numbers and others arrays (a ValueError in 4.6), gives (..., 3, 3), each its own."""
    Ixx = onp.array([1.0, 2.0, 3.0, 4.0])
    batch = asb.MassProperties(mass=Ixx.copy(), x_cg=0.5, Ixx=Ixx, Iyy=5.0, Izz=6.0, Ixz=0.1 * Ixx)
    singles = [
        asb.MassProperties(mass=i + 1.0, x_cg=0.5, Ixx=I, Iyy=5.0, Izz=6.0, Ixz=0.1 * I)
        for i, I in enumerate(Ixx)
    ]
    for get in (
        lambda m: m.inertia_tensor,
        lambda m: m.inv_inertia_tensor(),
        lambda m: m.get_inertia_tensor_about_point(1.0, 2.0, -3.0),
    ):
        assert onp.shape(get(batch)) == (4, 3, 3)
        assert get(batch) == pytest.approx(onp.array([get(m) for m in singles]))
        assert onp.shape(get(singles[0])) == (3, 3)
    assert onp.shape(batch.get_inertia_tensor_about_point(x=onp.zeros((2, 1)))) == (2, 4, 3, 3)
    with pytest.raises(TypeError, match="components x, y and z"):  # Was about a list minus a float
        batch.get_inertia_tensor_about_point([1.0, 2.0, -3.0])
    assert isinstance(batch.xyz_cg, tuple)
    # A batch is physically possible if each of its objects is (was an error)
    assert asb.MassProperties(mass=1.0, Ixx=onp.array([2.0, 3.0]), Iyy=5.0, Izz=6.0).is_physically_possible()
    assert not asb.MassProperties(mass=1.0, Ixx=onp.array([2.0, 12.0]), Iyy=5.0, Izz=6.0).is_physically_possible()

    opti = asb.Opti()
    Iyy = opti.variable(init_guess=[5.0, 6.0])
    tensor = asb.MassProperties(mass=1.0, Ixx=1.0, Iyy=Iyy, Izz=6.0).inertia_tensor
    assert tensor.shape == (2, 3, 3)
    assert opti.initial()(tensor)[1, 1, 1] == pytest.approx(6.0)
