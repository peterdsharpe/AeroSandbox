import pytest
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
    """An array of angles used to work for a vector axis, but not for a named one."""
    angles = np.array([0.1, 0.2])
    result = np.rotation_matrix_3D(angles, axis)
    assert result.shape == (3, 3, 2)
    for i, angle in enumerate(angles):
        assert result[:, :, i] == pytest.approx(np.rotation_matrix_3D(angle, axis))
