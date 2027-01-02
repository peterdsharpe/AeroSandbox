import pytest
import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas


def test_directions():
    """A positive angle turns x to y, y to z, and z to x."""
    x, y, z = np.eye(3)
    for axis, before, after in [("x", y, z), ("y", z, x), ("z", x, y)]:
        assert np.rotation_matrix_3D(np.pi / 2, axis) @ before == pytest.approx(after)
    assert np.rotation_matrix_2D(np.pi / 2) @ [1, 0] == pytest.approx([0, 1])

    with pytest.raises(ValueError, match="`x`, `y`, or `z`"):
        np.rotation_matrix_3D(1, "w")


def test_euler_angles():
    """First roll, then pitch, then yaw, about the axes that do not move."""
    roll, pitch, yaw = 1, 2, 3
    assert np.rotation_matrix_from_euler_angles(roll, pitch, yaw) == pytest.approx(
        np.rotation_matrix_3D(yaw, "z")
        @ np.rotation_matrix_3D(pitch, "y")
        @ np.rotation_matrix_3D(roll, "x")
    )

    symbols = cas.MX.sym("angles", 3)
    symbolic = np.rotation_matrix_from_euler_angles(symbols[0], symbols[1], symbols[2])
    assert cas.Function("f", [symbols], [symbolic])([roll, pitch, yaw]).full() == (
        pytest.approx(np.rotation_matrix_from_euler_angles(roll, pitch, yaw))
    )


def test_validity_checker():
    assert np.is_valid_rotation_matrix(np.rotation_matrix_3D(angle=1, axis=[2, 3, 4]))

    assert not np.is_valid_rotation_matrix(np.diag([1, 1, -1]))  # A reflection
    assert not np.is_valid_rotation_matrix(np.diag([1, 1, 1 + 1e-6]))
    assert not np.is_valid_rotation_matrix(np.diag([2, 0.5, 1]))  # Has determinant 1
    shear = np.array([[1, 0.1, 0], [0, 1, 0], [0, 0, 1]])  # Has determinant 1
    assert not np.is_valid_rotation_matrix(shear)


@pytest.mark.parametrize("axis", ["x", "y", "z", np.array([1, 2, 3])])
def test_rotation_matrix_3D_vectorized(axis):
    """A batch of angles comes first, and each matrix last, so that `R @ v[..., None]` turns a vector for each angle."""
    angles = np.array([0.1, 0.2])
    result = np.rotation_matrix_3D(angles, axis)
    assert result.shape == (2, 3, 3)
    vectors = np.array([[1.0, 2, 3], [4, 5, 6]])
    turned = (result @ vectors[..., None])[..., 0]
    for i, angle in enumerate(angles):
        assert result[i] == pytest.approx(np.rotation_matrix_3D(angle, axis))
        assert turned[i] == pytest.approx(np.rotation_matrix_3D(angle, axis) @ vectors[i])


def test_batches_of_axes_and_of_euler_angles():
    """Axes of shape (..., 3), broadcast with the angles; the shape (3, N) of AeroSandbox 4 raises an error."""
    axes = np.array([[[1.0, 0, 0], [0, 2, 0]], [[0, 0, 3], [1, 1, 1]]])  # (2, 2, 3)
    result = np.rotation_matrix_3D(np.array([0.3, 0.4]), axes)
    assert result.shape == (2, 2, 3, 3)
    assert result[1, 0] == pytest.approx(np.rotation_matrix_3D(0.3, "z"))  # The angles broadcast with the last axis
    with pytest.raises(ValueError, match="moveaxis"):
        np.rotation_matrix_3D(0.1, np.ones((3, 5)))
    # A list is one axis [x, y, z], whose components may be arrays of a batch, as in AeroSandbox 4: also for a batch of 3,
    # which an array of shape (3, 3) would give as three axes. A list of lists of three could be either, and raises.
    for n in (5, 3):
        angles, axes = np.linspace(0.1, 0.5, n), np.array([[1.0, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 0], [0, 1, 1]])[:n]
        assert np.rotation_matrix_3D(angles, list(axes.T)) == pytest.approx(np.rotation_matrix_3D(angles, axes), abs=1e-15)
    with pytest.raises(ValueError, match="list"):
        np.rotation_matrix_3D(0.1, [[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    opti = asb.Opti()
    v = opti.variable(init_guess=np.array([1.0, 2.0]))
    assert opti.value(np.rotation_matrix_3D(0.3, [0 * v, 0 * v, v])) == pytest.approx(
        np.stack([np.rotation_matrix_3D(0.3, "z")] * 2)
    )

    roll, pitch, yaw = np.array([0.1, 0.2]), np.array([[0.3], [0.4], [0.5]]), 0.6
    result = np.rotation_matrix_from_euler_angles(roll, pitch, yaw)
    assert result.shape == (3, 2, 3, 3)
    assert result[2, 1] == pytest.approx(np.rotation_matrix_from_euler_angles(0.2, 0.5, 0.6))
    assert np.rotation_matrix_2D(np.array([0.1, 0.2, 0.3])).shape == (3, 2, 2)
    for batch in [(1,), (3,), (2, 4)]:  # Each matrix of a batch of numbers is the one of its own angles
        a = np.linspace(0.1, 1.3, int(np.prod(batch))).reshape(batch)
        for f in (
            np.rotation_matrix_2D,
            lambda a: np.rotation_matrix_3D(a, "x"),  # With the constants 0 and 1
            lambda a: np.rotation_matrix_3D(a, [1.0, 2.0, 3.0]),
            lambda a: np.rotation_matrix_from_euler_angles(a, 0.2, 2 * a),  # One angle a number
        ):
            result = f(a)
            assert result.shape == batch + np.shape(f(0.5))
            for i in np.ndindex(batch):
                assert result[i] == pytest.approx(f(a[i]), rel=1e-15, abs=1e-15)

    # The same for variables and tensors, and a list of components for `as_array=False`
    opti = asb.Opti()
    angle = opti.variable(init_guess=np.array([0.1, 0.2]))
    assert np.shape(np.rotation_matrix_3D(angle, "x")) == (2, 3, 3)
    assert np.shape(np.rotation_matrix_3D(0.1, "x", as_array=False)[1][1]) == ()
    torch = pytest.importorskip("torch")
    tensor = np.rotation_matrix_from_euler_angles(torch.tensor([0.1, 0.2]), 0.3, 0.4)
    assert tuple(tensor.shape) == (2, 3, 3)
    assert tensor[1].numpy() == pytest.approx(np.rotation_matrix_from_euler_angles(0.2, 0.3, 0.4), abs=1e-6)
