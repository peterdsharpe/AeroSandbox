import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_dyn_indexing():
    # Test indexing of a simple Dynamics object
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1),
        x_e=np.arange(10) ** 2,
        u_e=2 * np.arange(10),
    )

    d0 = dyn[0]
    d1 = dyn[1]
    dn1 = dyn[-1]
    dn2 = dyn[-2]
    dslice = dyn[2:5]

    assert d0.x_e == 0
    assert d0.u_e == 0
    assert d1.x_e == 1
    assert d1.u_e == 2
    assert dn1.x_e == 81
    assert dn1.u_e == 18
    assert dn2.x_e == 64
    assert dn2.u_e == 16
    assert all(dslice.x_e == [4, 9, 16])
    assert all(dslice.u_e == [4, 6, 8])


def test_dyn_indexing_keeps_forces():
    """The forces used to be zero after indexing."""
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=2),
        x_e=np.zeros(3),
        u_e=np.ones(3),
    )
    dyn.add_force(Fx=np.array([2, 4, 6]))
    assert [d.state_derivatives()["u_e"] for d in dyn] == [1, 2, 3]
    assert all(dyn[1:].state_derivatives()["u_e"] == [2, 3])

    dyn = asb.DynamicsRigidBody3DBodyEuler(
        mass_props=asb.MassProperties(mass=1, Ixx=1, Iyy=2, Izz=3), q=np.ones(3)
    )
    dyn.add_moment(Mx=np.arange(3))
    dyn.hz_b = 5
    assert all(
        dyn[2].state_derivatives()[k] == v[2]
        for k, v in dyn.state_derivatives().items()
        if np.length(v) == 3
    )
    assert dyn[2].Mx_b == 2
    assert dyn[2].hz_b == 5


class _Glider(asb.DynamicsPointMass2DCartesian):
    """A user's subclass, with attributes of its own that are not inputs of the batch."""

    def __init__(self, drag_area: float = 0.1, **state):
        super().__init__(**state)
        self._drag_area = drag_area  # Stored under another name than the argument's
        self.polar = np.array([0.02, 0.05])
        self.controls = ["elevator", "flap"]


def test_attributes_of_a_subclass_are_not_in_the_batch():
    """The inputs are those of the nearest class of AeroSandbox. (Before, `len()` counted the subclass's lists.)"""
    single, path = _Glider(), _Glider(x_e=np.arange(5.0), u_e=10.0)
    assert len(single) == len(list(single)) == 1
    assert len(path) == len(list(path)) == 5
    item = path[3]
    assert type(item) is _Glider and item.x_e == 3 and item.controls == ["elevator", "flap"]
    assert all(item.polar == [0.02, 0.05]) and item._drag_area == 0.1


def test_new_state_with_a_typo():
    """Unknown names used to be ignored."""
    dyn = asb.DynamicsPointMass2DCartesian(u_e=1)
    assert dyn.get_new_instance_with_state({"u_e": 2, "alpha_deg": 3}).alpha_deg == 3
    assert dyn.get_new_instance_with_state([1, 2, 3, 4]).w_e == 4
    with pytest.raises(ValueError, match="no state variable 'ue'"):
        dyn.get_new_instance_with_state({"ue": 2})

    op_point = asb.OperatingPoint(velocity=10)
    assert op_point.get_new_instance_with_state({"alpha_deg": 3}).alpha_deg == 3
    with pytest.raises(ValueError, match="no state variable 'alhpa'"):
        op_point.get_new_instance_with_state({"alhpa": 3})


def test_state_as_a_vector():
    """`unpack_state()` and `pack_state()` are inverse to each other. A vector of the wrong length is an error."""
    dyn = asb.DynamicsPointMass2DSpeedGamma(x_e=1, z_e=2, speed=3, gamma=4)
    assert dyn.unpack_state() == (1, 2, 3, 4)
    assert dyn.pack_state([5, 6, 7, 8]) == dict(x_e=5, z_e=6, speed=7, gamma=8)
    assert dyn.pack_state() == dyn.state
    with pytest.raises(ValueError, match="differing number of elements"):
        dyn.pack_state([1, 2, 3])


def test_states_of_different_lengths_raise_an_error():
    dyn = asb.DynamicsPointMass1DHorizontal(x_e=np.zeros(3), u_e=np.zeros(4))
    with pytest.raises(ValueError, match="don.t broadcast together"):
        len(dyn)


def test_repr():
    dyn = asb.DynamicsPointMass2DCartesian(x_e=12.5)
    dyn.add_force(Fz=-3.25)
    text = repr(dyn)
    for part in ["DynamicsPointMass2DCartesian", "x_e: 12.5", "Fz_e: -3.25"]:
        assert part in text


def test_array_conversion():
    """NumPy 2 passes `copy` to `__array__()`, and warns if that does not accept it."""
    dyn = asb.DynamicsPointMass1DHorizontal(x_e=np.arange(10), u_e=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        array = onp.array(dyn)
    assert array.shape == ()
    assert array.item() is dyn
    assert dyn.__array__(dtype="O", copy=True).item() is dyn
