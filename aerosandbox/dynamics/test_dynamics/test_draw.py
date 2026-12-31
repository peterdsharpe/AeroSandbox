from typing import TypedDict

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

pv = pytest.importorskip("pyvista")

# These tests do not render anything. Still, without a display, VTK before 9.4 aborts the process.
if pv.vtk_version_info < (9, 4):
    pytest.skip("Needs VTK 9.4 to work without a display", allow_module_level=True)

rod = pv.Line([0, 0, 0], [1, 0, 0])  # Along the x-axis of the body


def get_rods(plotter):
    """Get where the rods start, and their vectors from start to end, in Earth axes."""
    points = np.array([mesh.points for mesh in plotter.meshes if mesh.n_points == 2])
    return points[:, 0], points[:, 1] - points[:, 0]


def make_flight(n_points):
    """A climb to the north-east, with speeds as arrays."""
    return asb.DynamicsPointMass3DCartesian(
        mass_props=asb.MassProperties(mass=1),
        x_e=np.linspace(0, 100, n_points),
        y_e=np.linspace(0, 10, n_points),
        z_e=np.linspace(0, -50, n_points),
        u_e=10,
        v_e=1,
        w_e=-5,
    )


class DrawOptions(TypedDict):
    draw_axes: bool
    draw_global_axes: bool
    draw_global_grid: bool
    draw_trajectory_line: bool
    draw_altitude_drape: bool
    draw_ground_plane: bool
    draw_wingtip_ribbon: bool


nothing_else = DrawOptions(
    draw_axes=False,
    draw_global_axes=False,
    draw_global_grid=False,
    draw_trajectory_line=False,
    draw_altitude_drape=False,
    draw_ground_plane=False,
    draw_wingtip_ribbon=False,
)


def test_vehicles():
    """The vehicles are where the trajectory says, with their center of gravity there, to scale, and point forward."""
    time = np.linspace(0, 1, 9)
    dyn = asb.DynamicsRigidBody3DBodyEuler(
        mass_props=asb.MassProperties(mass=1, x_cg=-0.25),  # In geometry axes
        x_e=3 * time,
        y_e=4 * time,
        z_e=-10,
        u_b=5,
        theta=0.4 * time,
        psi=np.arctan2(4, 3),
    )
    plotter = dyn.draw(rod, n_vehicles_to_draw=3, show=False, **nothing_else)
    assert len(plotter.meshes) == 3
    start, direction = get_rods(plotter)

    # By default, all vehicles together are half as long as the trajectory, which is 5 m long
    length = 5 / 2 / 3
    assert np.linalg.norm(direction, axis=1) == pytest.approx(length)
    assert "0.83x scale" in plotter.title
    theta = np.array([0, 0.2, 0.4])
    expected = np.stack([0.6 * np.cos(theta), 0.8 * np.cos(theta), -np.sin(theta)], 1)
    assert direction == pytest.approx(length * expected, abs=1e-6)
    center = np.array([[0, 0, -10], [1.5, 2, -10], [3, 4, -10]])
    assert start + 0.25 * direction == pytest.approx(center, abs=1e-6)
    assert plotter.camera.up == (0, 0, -1)

    plotter = dyn.draw(rod, scale_vehicle_model=2, show=False, **nothing_else)
    start, direction = get_rods(plotter)
    assert len(start) == 10
    assert np.linalg.norm(direction, axis=1) == pytest.approx(2)


def test_airplane_as_vehicle():
    """The nose of the airplane points forward, its right wing to the right, and its fin up."""

    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le, chord=1, airfoil=asb.Airfoil("naca0010"))
                    for xyz_le in ([0, 0, 0], tip)
                ]
            )
            for tip in ([0, 5, 0], [4, 0, 2])
        ]
    )
    dyn = asb.DynamicsPointMass1DHorizontal(asb.MassProperties(mass=1), u_e=1)
    plotter = dyn.draw(airplane, n_vehicles_to_draw=1, show=False, **nothing_else)
    (vehicle,) = plotter.meshes
    assert np.array(vehicle.bounds) == pytest.approx(
        [-5, 0, -0.05, 5, -2, 0.05], abs=0.01
    )


def test_trajectory():
    """The line follows the trajectory, the ribbon has the span of the vehicle, and the drape reaches the ground."""
    dyn = make_flight(6)
    options = nothing_else | dict(
        vehicle_model=pv.Box((-1, 1, -3, 2, 0, 1)), scale_vehicle_model=2, show=False
    )
    vehicles = len(dyn.draw(**options).meshes)

    def draw(name):
        return dyn.draw(**options | {f"draw_{name}": True}).meshes[vehicles:]

    (line,) = draw("trajectory_line")
    assert line.points[[0, -1]] == pytest.approx(np.array([[0, 0, 0], [100, 10, -50]]))
    (drape,) = draw("altitude_drape")
    assert np.array(drape.bounds) == pytest.approx([0, 100, 0, 10, -50, 0])
    (ground,) = draw("ground_plane")
    assert np.array(ground.bounds) == pytest.approx([0, 100, 0, 10, 0, 0])
    left, right, ribbon = draw("wingtip_ribbon")
    to_the_right = np.array([-1, 10, 0]) / 101**0.5
    assert left.points[0] == pytest.approx(-6 * to_the_right)
    assert right.points[0] == pytest.approx(4 * to_the_right)
    assert ribbon.n_cells == 5


@pytest.mark.parametrize("n_points", [1, 2, 4])
def test_short_trajectories(n_points):
    """
    With all defaults. Trajectories with 1 to 3 points used to crash, since the degree of the spline was too high, and
    longer ones with NumPy 2, when finding the scale.
    """
    dyn = make_flight(n_points)
    plotter = dyn.draw(show=False)
    # 10 vehicles with 3 axes each, and for more than 1 point also a line, a drape, the ground, and 3 for the ribbon
    assert len(plotter.meshes) == (40 if n_points == 1 else 46)


def test_wingtip_ribbon_in_a_level_turn():
    """In a level turn without bank, the z-component of the span is one number, and the others are arrays."""
    dyn = asb.DynamicsPointMass3DSpeedGammaTrack(
        asb.MassProperties(mass=1), x_e=np.arange(6), speed=10, track=np.arange(6) / 5
    )
    dyn.draw(rod, show=False)


@pytest.mark.parametrize("bank", [0, np.radians(60)])
def test_draw_shows_the_angle_of_attack(bank):
    """Point masses used to be drawn along their flight path, as if `alpha` were zero."""
    alpha = 10
    dyn = asb.DynamicsPointMass3DSpeedGammaTrack(
        mass_props=asb.MassProperties(mass=1),
        speed=10,
        gamma=np.radians(-3),
        alpha_deg=alpha,
        bank=bank,
    )
    plotter = dyn.draw(vehicle_model=rod, show=False, **nothing_else)
    direction = get_rods(plotter)[1][0]
    expected = -np.sind(3) * np.cosd(alpha) + np.cosd(3) * np.sind(alpha) * np.cos(bank)
    assert -direction[2] == pytest.approx(expected, abs=1e-6)  # z points down


def test_vehicle_model_from_a_file(tmp_path):
    """A path used to crash, since the mesh was read but not used."""
    dyn = make_flight(3)
    path = tmp_path / "rod.vtp"
    rod.save(path)
    plotter = dyn.draw(str(path), show=False, **nothing_else)
    assert len(get_rods(plotter)[0]) == 10

    with pytest.raises(ValueError, match="vehicle_model"):
        dyn.draw(vehicle_model="not_a_real_file.stl", show=False)
    with pytest.raises(TypeError, match="vehicle_model"):
        dyn.draw(vehicle_model=3, show=False)
    with pytest.raises(NotImplementedError, match="pyvista"):
        dyn.draw(backend="plotly")
