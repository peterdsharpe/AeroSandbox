import itertools
from typing import Literal
import warnings

import casadi as cas
import numpy as onp
import pytest
from scipy.spatial.transform import Rotation

import aerosandbox as asb
import aerosandbox.numpy as np


def test_default_atmospheres_are_not_shared():
    ### Regression test: the default Atmosphere used to be a single shared
    ### instance evaluated at import time, so mutating one OperatingPoint's
    ### atmosphere silently corrupted all other default-constructed instances.
    op1 = asb.OperatingPoint()
    op2 = asb.OperatingPoint()

    assert op1.atmosphere is not op2.atmosphere

    op1.atmosphere.altitude = 10000
    assert op2.atmosphere.altitude == 0


def test_default_atmosphere_is_sea_level():
    for op in [
        asb.OperatingPoint(),
        asb.OperatingPoint(atmosphere=None),
    ]:
        assert op.atmosphere.altitude == 0
        assert op.atmosphere.pressure() == pytest.approx(101325, rel=1e-3)


def test_a_number_as_the_atmosphere_raises_an_error():
    """`asb.OperatingPoint(30)` flew at 1 m/s in an atmosphere of 30: the first argument is the atmosphere."""
    with pytest.raises(TypeError, match="`velocity=30`"):
        asb.OperatingPoint(30)  # ty: ignore[invalid-argument-type]  # On purpose
    assert asb.OperatingPoint(asb.Atmosphere(altitude=0), 30).velocity == 30


def test_indicated_airspeed():
    """
    By definition, this is the airspeed that has the same impact pressure at sea level in the standard atmosphere.
    """
    altitude = np.array([0, 0, 3000, 10668, 10668])
    mach = np.array([0.2, 0.95, 0.3, 0.78, 0.9])
    atmosphere = asb.Atmosphere(altitude=altitude, method="isa")
    op_point = asb.OperatingPoint(atmosphere, mach * atmosphere.speed_of_sound())
    airspeed = op_point.indicated_airspeed()

    ### At sea level, it is the true airspeed.
    assert airspeed[:2] == pytest.approx(op_point.velocity[:2], rel=1e-9)

    ### Elsewhere, the impact pressures are the same.
    at_sea_level = asb.OperatingPoint(
        asb.Atmosphere(altitude=0, method="isa"), airspeed
    )
    assert (
        at_sea_level.total_pressure() - at_sea_level.atmosphere.pressure()
    ) == pytest.approx(op_point.total_pressure() - atmosphere.pressure())

    ### Mach 0.78 at 35,000 ft is 264.4 knots, by hand from the standard atmosphere and the isentropic relations. The
    ### previous formula, for incompressible flow, gave 269.7 knots.
    assert airspeed[3] / 0.514444 == pytest.approx(264.4, abs=0.1)


def test_indicated_airspeed_gradient():
    def derivative(velocity):
        v = cas.MX.sym("v")
        op_point = asb.OperatingPoint(asb.Atmosphere(altitude=5000), v)
        gradient = cas.gradient(op_point.indicated_airspeed(), v)
        return float(cas.Function("gradient", [v], [gradient])(velocity))

    def airspeed(velocity):
        return asb.OperatingPoint(
            asb.Atmosphere(altitude=5000), velocity
        ).indicated_airspeed()

    assert derivative(200) == pytest.approx(
        (airspeed(200.01) - airspeed(199.99)) / 0.02, rel=1e-6
    )
    assert np.isfinite(derivative(0))  # Used to be NaN
    assert airspeed(0) == pytest.approx(0)


def test_array_conversion_without_warning():
    """NumPy 2 passes `copy` to `__array__()`, and warns if that does not accept it."""
    op_point = asb.OperatingPoint(velocity=np.array([1, 2]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert onp.array(op_point).item() is op_point


def test_convert_axes():
    """
    All conversions agree with rotation matrices from SciPy, for arrays too. The body axes point forward, right, and
    down; the geometry axes aft, right, and up. The airplane moves along the x-axis of the wind axes, which has the
    components (cos(alpha) * cos(beta), sin(beta), sin(alpha) * cos(beta)) in body axes, and the lift is normal to the
    y-axis of the body. (Etkin and Reid, "Dynamics of Flight")
    """
    alphas, betas = np.array([10, -35, 90]), np.array([-20, 5, 0])
    op_points = asb.OperatingPoint(alpha_deg=alphas, beta_deg=betas)

    all_axes: list[Literal["geometry", "body", "wind", "stability"]] = [
        "geometry",
        "body",
        "wind",
        "stability",
    ]
    vector = np.array([1.0, 2.0, 3.0])
    for i, (alpha, beta) in enumerate(zip(alphas, betas)):
        to_body = dict(
            body=np.eye(3),
            geometry=np.diag([-1, 1, -1]),
            stability=Rotation.from_euler("Y", -alpha, degrees=True).as_matrix(),
            wind=Rotation.from_euler("YZ", [-alpha, beta], degrees=True).as_matrix(),
        )
        direction = [
            np.cosd(alpha) * np.cosd(beta),
            np.sind(beta),
            np.sind(alpha) * np.cosd(beta),
        ]
        assert to_body["wind"][:, 0] == pytest.approx(direction, abs=1e-12)
        for a, b in itertools.product(all_axes, repeat=2):
            result = [
                np.broadcast_to(x, 3)[i] for x in op_points.convert_axes(*vector, a, b)
            ]
            expected = to_body[b].T @ to_body[a] @ vector
            assert result == pytest.approx(expected, abs=1e-12), (a, b)

        op_point = op_points[i]
        matrix = op_point.compute_rotation_matrix_wind_to_geometry()
        assert matrix == pytest.approx(
            to_body["geometry"].T @ to_body["wind"], abs=1e-12
        )

    # For a batch, a matrix for each point, first
    matrices = op_points[:2].compute_rotation_matrix_wind_to_geometry()
    assert matrices.shape == (2, 3, 3)
    for i in range(2):
        assert matrices[i] == pytest.approx(op_points[i].compute_rotation_matrix_wind_to_geometry(), abs=1e-12)

    # Straight up at an angle of attack of 90 degrees, the airplane falls on its belly, so the air comes from below
    op_point = asb.OperatingPoint(alpha_deg=90, velocity=7)
    assert op_point.compute_freestream_velocity_geometry_axes() == pytest.approx(
        np.array([0, 0, 7]), abs=1e-12
    )
    with pytest.raises(ValueError, match=r"from_axes|to_axes"):
        op_point.convert_axes(1, 2, 3, from_axes="earth", to_axes="body")  # ty: ignore[invalid-argument-type]  # Not axes of AeroSandbox, on purpose
    with pytest.raises(ValueError, match=r"from_axes|to_axes"):
        op_point.convert_axes(1, 2, 3, from_axes="body", to_axes="earth")  # ty: ignore[invalid-argument-type]  # Not axes of AeroSandbox, on purpose


def test_velocity_due_to_rotation():
    """
    What a point of the airplane feels is minus the cross product of the rates and its position. So a roll to the right
    (p > 0) lets the right wing, which moves down, feel air from below, and a pull-up (q > 0) the tail as well; a yaw to
    the right (r > 0) lets the left wing feel more headwind.
    """
    right_wing, left_wing, tail = np.eye(3)[1], -np.eye(3)[1], np.eye(3)[0]
    points = np.stack([right_wing, left_wing, tail])

    def get_velocities(**rates):
        op_point = asb.OperatingPoint(**rates)
        return op_point.compute_rotation_velocity_geometry_axes(points)

    # The velocities of the air, in geometry axes: aft, right, up
    up, aft, right = np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, 1, 0])
    assert get_velocities(p=2) == pytest.approx(np.stack([2 * up, -2 * up, 0 * up]))
    assert get_velocities(q=2) == pytest.approx(np.stack([0 * up, 0 * up, 2 * up]))
    assert get_velocities(r=2) == pytest.approx(
        np.stack([-2 * aft, 2 * aft, 2 * right])
    )


def test_batches_as_long_as_the_points_or_xyz_in_opti():
    """
    In an `Opti`, a batch of as many rates as the points, and one of 3 speeds at fixed angles, give the velocities of
    numbers: a column of the batch and a vector of the points (or of x, y, z) of the same length would be an ambiguous
    pair, which arrays of an optimization refuse.
    """
    points = np.reshape(np.arange(9.0), (3, 3))
    rates = np.array([0.1, -0.2, 0.3])
    for axis in range(3):  # A batch of p, q or r

        def get_velocities(batch):
            p, q, r = (batch if i == axis else 0.0 for i in range(3))
            return asb.OperatingPoint(p=p, q=q, r=r).compute_rotation_velocity_geometry_axes(points)

        opti = asb.Opti()
        velocities = get_velocities(opti.parameter(rates))
        assert np.shape(velocities) == (3, 3, 3)
        assert opti.value(velocities) == pytest.approx(get_velocities(rates), abs=1e-14)

    speeds = np.array([10.0, 20.0, 30.0])
    expected = asb.OperatingPoint(velocity=speeds, alpha_deg=5).compute_freestream_velocity_geometry_axes()
    opti = asb.Opti()
    velocities = asb.OperatingPoint(
        velocity=opti.parameter(speeds), alpha_deg=5
    ).compute_freestream_velocity_geometry_axes()
    assert np.shape(velocities) == (3, 3)
    assert opti.value(velocities) == pytest.approx(expected, abs=1e-12)


def test_derived_quantities():
    """
    At Mach 2 and sea level. Total over static values are from NACA Report 1135, "Equations, Tables, and Charts for
    Compressible Flow", 1953, Table I: p/p_t = 0.1278 and T/T_t = 0.55556. The Reynolds number, for a viscosity of
    1.7894e-5 kg/(m s), and the speed of sound, 340.294 m/s, are from the U.S. Standard Atmosphere, 1976.
    """
    atmosphere = asb.Atmosphere(altitude=0, method="isa")
    op_point = asb.OperatingPoint(atmosphere, velocity=2 * 340.294)
    assert op_point.mach() == pytest.approx(2, rel=1e-5)
    assert op_point.dynamic_pressure() == pytest.approx(0.7 * 2**2 * 101325, rel=1e-5)
    assert op_point.total_pressure() == pytest.approx(101325 / 0.1278, rel=5e-4)
    assert op_point.total_temperature() == pytest.approx(288.15 / 0.55556, rel=1e-5)
    assert op_point.reynolds(0.5) == pytest.approx(
        1.225 * 2 * 340.294 * 0.5 / 1.7894e-5, rel=1e-4
    )
    assert op_point.equivalent_airspeed() == pytest.approx(op_point.velocity)


def test_equivalent_airspeed_and_energy_altitude():
    """At 20,000 ft, the density ratio is 0.5328 (U.S. Standard Atmosphere, 1976)."""
    atmosphere = asb.Atmosphere(altitude=6096, method="isa")
    op_point = asb.OperatingPoint(atmosphere, velocity=100)
    assert op_point.equivalent_airspeed() == pytest.approx(100 * 0.5328**0.5, rel=1e-4)
    # The height from which one falls to a speed of 100 m/s is 100^2 / (2 * 9.81) = 509.7 m
    assert op_point.energy_altitude() == pytest.approx(6096 + 509.7, abs=0.1)


def test_indexing():
    op_points = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=np.linspace(0, 100, 11)),
        velocity=np.linspace(30, 70, 11),
        alpha_deg=np.array([3.0]),
        beta_deg=1,
    )
    assert len(op_points) == 11
    for i in (0, 1, -1, slice(2, 5)):
        op_point = op_points[i]
        assert op_point.atmosphere == op_points.atmosphere[i]
        assert np.all(op_point.velocity == op_points.velocity[i])
        assert np.all(op_point.alpha_deg == 3) and op_point.beta_deg == 1
    assert op_points[1].velocity == 34

    with pytest.raises(ValueError, match="`velocity` \\(3,\\), `alpha_deg` \\(2,\\)"):
        len(asb.OperatingPoint(velocity=np.ones(3), alpha_deg=np.ones(2)))


class _MyMassProperties(asb.MassProperties):
    pass


# Objects of each class that can be a batch, with two of their inputs `a` and `b`, by name
BATCHES = {
    "OperatingPoint": (lambda a, b: asb.OperatingPoint(velocity=a, alpha_deg=b), "velocity", "alpha_deg"),
    "Atmosphere": (lambda a, b: asb.Atmosphere(altitude=a, temperature_deviation=b), "altitude", "temperature_deviation"),
    "MassProperties": (lambda a, b: _MyMassProperties(mass=a, x_cg=b), "mass", "x_cg"),
    "Dynamics": (
        lambda a, b: asb.DynamicsRigidBody3DBodyEuler(
            mass_props=asb.MassProperties(mass=a), w_b=b, added_mass=onp.arange(36.0).reshape(6, 6)
        ),
        "mass_props.mass",
        "w_b",
    ),
}


def _get(obj, name: str):
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("kind", BATCHES)
def test_items_of_batches_are_copies(kind):
    """
    Items are copies, as NumPy gives them: a write into an input after `[i]` leaves them as they were, also in an `Opti`,
    where they raised a `StalePartError` about an `A[0]` that the user never wrote.
    """
    make, first, _ = BATCHES[kind]
    a = onp.array([20.0, 21.0, 22.0])
    items = make(a, onp.array([1.0, 2.0, 3.0]))[:2]  # (A part, where `[0]` of a vector is a copy anyway)
    a[0] = 30.0
    assert onp.all(_get(items, first) == [20.0, 21.0])
    opti = asb.Opti()
    x = opti.variable(init_guess=20.0, shape=3)
    a = x * 1.0
    items = make(a, onp.array([1.0, 2.0, 3.0]))[:2]
    a[0] = 30.0
    opti.minimize(np.sum(a**2))
    sol = opti.solve(verbose=False)
    assert sol(_get(items, first)) == pytest.approx(sol(x)[:2])


@pytest.mark.parametrize("kind", BATCHES)
def test_items_of_batches_are_those_of_numpy(kind):
    """
    The inputs of a batch broadcast together, and `[i]` selects items as NumPy does, `len()` and iteration along the
    first axis. (Before, `MassProperties`, `Atmosphere` and the dynamics took each input's first axis: of a grid, their
    items were on its diagonal, or an error.) A subclass, its own attributes, and one added mass for all items stay.
    """
    make, first, second = BATCHES[kind]
    a, b = onp.array([[10.0], [12.0]]), onp.array([1.0, 2.0, 3.0])
    A, B = onp.broadcast_arrays(a, b)
    batch = make(a, b)
    batch.label = "mine"
    assert len(batch) == len(list(batch)) == 2
    for index in (0, -1, slice(1, None), (1, 2), (..., 0), onp.array([False, True]), [1, 0, 1], (slice(None), [0, 2])):
        item = batch[index]
        assert type(item) is type(batch) and item.label == "mine"
        for got, expected in zip(onp.broadcast_arrays(_get(item, first), _get(item, second)), (A[index], B[index])):
            assert got.shape == expected.shape and onp.all(got == expected)
    assert all(item == batch[i] for i, item in enumerate(batch))
    if kind == "Dynamics":
        assert onp.all(batch[1, 2].added_mass == onp.arange(36.0).reshape(6, 6))
        batch.added_mass = onp.broadcast_to(onp.arange(2.0)[:, None, None, None], (2, 1, 6, 6))  # One for each row
        assert onp.all(batch[..., 0].added_mass == onp.arange(2.0)[:, None, None])
        added = batch[:, [0, 2]].added_mass
        assert added is not None and onp.shape(added) == (2, 2, 6, 6)


@pytest.mark.parametrize("kind", BATCHES)
def test_an_index_outside_of_a_batch_raises(kind):
    """For every library; JAX takes the nearest item of an array without an error (`MassProperties` raised before)."""
    jnp = pytest.importorskip("jax.numpy")
    make = BATCHES[kind][0]
    for library in (onp, jnp):
        batch = make(library.array([[10.0], [12.0]]), library.array([1.0, 2.0, 3.0]))
        assert float(_get(batch[-2, 2], BATCHES[kind][2])) == 3
        for index in (2, -3, (0, 3), (..., -4), (0, 0, 0)):
            with pytest.raises(IndexError):
                batch[index]


@pytest.mark.parametrize("kind", BATCHES)
def test_an_object_without_a_batch_is_one_item(kind):
    """
    `len()` is 1 and iteration gives the object once; `[0]` and `[-1]` give it, and `[...]` and `[()]`, as of a 0-d array in
    NumPy; other indices raise, also `[:]`. (Before, iterating over an `Atmosphere` or dynamics never ended, and an
    `OperatingPoint` had no `[0]`, which 4.6 had.)
    """
    single = BATCHES[kind][0](10.0, 1.0)
    assert len(single) == len(list(itertools.islice(single, 3))) == 1
    assert single[0] == single[-1] == single[...] == single[()] == next(iter(single)) == single
    for index in (1, -2, slice(None), None, True, (0,)):
        with pytest.raises(IndexError):
            single[index]


def test_state_as_a_vector():
    """Deprecated, since a 5.x release may add state variables: by name, the state needs no position."""
    op_point = asb.OperatingPoint(velocity=2, alpha_deg=3, r=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert op_point.get_new_instance_with_state({"velocity": 2}) == op_point
    with pytest.warns(DeprecationWarning, match=r"`unpack_state\(\)` is deprecated.*\{\"velocity\": 30\}"):
        state = op_point.unpack_state()
    assert state == (op_point.atmosphere, 2, 3, 0, 0, 0, 7)
    with pytest.warns(DeprecationWarning, match=r"a sequence in `get_new_instance_with_state\(\)` is deprecated"):
        assert op_point.get_new_instance_with_state(state) == op_point
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="differing number of elements"):
        op_point.pack_state([1, 2, 3])
    assert "alpha_deg: 3" in repr(op_point)
