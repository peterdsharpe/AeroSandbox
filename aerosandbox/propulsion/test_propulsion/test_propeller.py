import importlib.util

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
import pytest


def test_from_diameter_and_pitch():
    propeller = asb.Propeller.from_diameter_and_pitch(
        diameter=10 * u.inch, pitch=5 * u.inch, n_blades=3, name="10x5x3"
    )
    assert propeller.radius == pytest.approx(5 * u.inch)
    assert propeller.n_blades == 3
    assert propeller.name == "10x5x3"

    # Compare with the measured APC Thin Electric 10x5 of the UIUC Propeller Database (apce_10x5_geom.txt)
    r_over_R = [0.3, 0.5, 0.7, 0.8]
    np.testing.assert_allclose(
        np.interp(
            r_over_R,
            [xsec.radius / propeller.radius for xsec in propeller.xsecs],
            [xsec.chord / propeller.radius for xsec in propeller.xsecs],
        ),
        [0.189, 0.194, 0.145, 0.112],
        rtol=0.2,
    )
    np.testing.assert_allclose(
        np.interp(
            r_over_R,
            [xsec.radius / propeller.radius for xsec in propeller.xsecs],
            [xsec.twist_deg for xsec in propeller.xsecs],
        ),
        [29.25, 18.46, 14.09, 12.84],
        atol=1.5,
    )


# Wind tunnel data from the UIUC Propeller Database, https://m-selig.ae.illinois.edu/props/propDB.html
# Columns: name; diameter [inches]; pitch [inches]; rpm; static CT, CP; advance ratio at about half of that for the
# best efficiency; CT, CP there.
measured_propellers = [
    ("apce_9x4.5", 9, 4.5, 6913, 0.1012, 0.0392, 0.233, 0.0808, 0.0405),
    ("apce_11x8", 11, 8, 5013, 0.1058, 0.0522, 0.292, 0.0953, 0.0519),
    ("apcsf_10x4.7", 10, 4.7, 6023, 0.1278, 0.0520, 0.217, 0.0965, 0.0475),
    ("apcsp_9x7", 9, 7, 6018, 0.1120, 0.0586, 0.293, 0.1029, 0.0611),
    ("grsn_10x7", 10, 7, 6018, 0.1302, 0.0588, 0.291, 0.1071, 0.0615),
    ("kyosho_11x7", 11, 7, 5004, 0.1113, 0.0477, 0.293, 0.0946, 0.0538),
    ("mas_9x5", 9, 5, 6803, 0.0828, 0.0398, 0.235, 0.0588, 0.0400),
    ("ancf_12x8", 12, 8, 5038, 0.1112, 0.0413, 0.282, 0.0861, 0.0425),
]


def test_from_diameter_and_pitch_against_wind_tunnel():
    """
    Propellers of the same size differ, so `from_diameter_and_pitch` can only be right on average. These 8 are a sample;
    its docstring gives the errors for 77. The worst are the slow-flyer propellers (apcsf, gwssf), with thin wide blades,
    and the smallest one (gwsdd_5x4.3), where thrust comes out 30 to 50% too low.
    """
    errors = []
    for _, diameter, pitch, rpm, CT_0, CP_0, J, CT, CP in measured_propellers:
        aero = asb.BladeElementMomentum(
            asb.Propeller.from_diameter_and_pitch(diameter * u.inch, pitch * u.inch),
            asb.OperatingPoint(
                velocity=np.array([0, J]) * rpm / 60 * diameter * u.inch
            ),
            rpm=rpm,
        ).run()
        errors.append(
            np.concatenate([aero["CT"] / [CT_0, CT] - 1, aero["CP"] / [CP_0, CP] - 1])
        )
    errors = np.array(errors)

    assert np.all(np.median(np.abs(errors), axis=0) < 0.2)
    assert np.all(np.abs(np.median(errors, axis=0)) < 0.12)
    assert np.all(np.abs(errors) < 0.55)


def test_propeller_in_airplane():
    """
    A Propeller is a Propulsor, so an Airplane can hold, move, and draw it.
    """
    propeller = asb.Propeller.from_diameter_and_pitch(
        diameter=0.3, pitch=0.2, xyz_c=[-0.1, 0, 0]
    )
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, y, 0], airfoil=asb.Airfoil("naca2412"))
                    for y in [0, 5]
                ],
            )
        ],
        propulsors=[propeller, propeller.translate([0, 1, 0])],
    )
    assert isinstance(airplane.propulsors[1], asb.Propeller)
    np.testing.assert_allclose(airplane.propulsors[1].xyz_c, [-0.1, 1, 0])
    assert propeller.xsec_area() == pytest.approx(np.pi * 0.15**2)
    airplane.draw_wireframe(show=False)
    airplane.draw_three_view(show=False)


@pytest.mark.parametrize("rotation", ["right", "left"])
def test_propeller_blades(rotation):
    """Its blades are lofted as wings are: the first along the disk's z-axis, the leading edges ahead in the sense of
    rotation, the trailing edges downstream (pitched by `twist_deg`), the upper sides toward the thrust."""
    propeller = asb.Propeller.from_diameter_and_pitch(0.25, 0.12, n_blades=3, rotation=rotation, xyz_c=[-0.1, 0, 0])
    points, faces = propeller.mesh_body()
    assert faces.shape[1] == 4
    n = (len(points) - 120) // 3  # The points of each blade, then those of the hub (two rings of 60)
    blade = points[:n]
    tip = propeller.xsecs[-1]
    assert blade[:, 2].max() == pytest.approx(tip.radius, rel=1e-3) and np.abs(blade[:, 1]).max() < max(x.chord for x in propeller.xsecs)
    # Seen from behind (looking along the thrust, -x), "right" turns clockwise: the top blade moves toward +y
    moves = 1 if rotation == "right" else -1
    section = blade.reshape(-1, len(propeller.xsecs), 3)[:, -1]  # (point, xsec, xyz): the tip's
    nose, tail = section[np.argmax(moves * section[:, 1])], section[np.argmin(moves * section[:, 1])]
    assert tail[0] - nose[0] == pytest.approx(tip.chord * np.sind(tip.twist_deg), rel=0.02)  # Downstream, +x
    assert moves * (nose[1] - tail[1]) == pytest.approx(tip.chord * np.cosd(tip.twist_deg), rel=0.02)
    # The other blades are the first turned by 120 and 240 degrees about the axis
    np.testing.assert_allclose(np.linalg.norm(points[: 3 * n, 1:], axis=1).reshape(3, -1), np.linalg.norm(blade[:, 1:], axis=1)[None].repeat(3, 0), atol=1e-12)
    # The hub (drawn, not designed): a closed cylinder as deep as the roots, out to their outer corners
    hub, root = points[3 * n :], blade.reshape(-1, len(propeller.xsecs), 3)[:, 0]
    corners = np.linalg.norm(root[:, 1:], axis=1).max()
    assert corners > propeller.xsecs[0].radius
    np.testing.assert_allclose(np.linalg.norm(hub[:, 1:], axis=1), corners, rtol=1e-12)
    assert hub[:, 0].min() == pytest.approx(root[:, 0].min(), abs=1e-12) and hub[:, 0].max() == pytest.approx(root[:, 0].max(), abs=1e-12)
    r0, propeller.xsecs[0].radius = propeller.xsecs[0].radius, 0  # Blades from the axis: no hub
    assert propeller._hub() is None and len(propeller.mesh_body()[0]) == 3 * n
    propeller.xsecs[0].radius = r0
    # draw() and the three-view show the blades; a plain propulsor stays a disk
    if importlib.util.find_spec("pyvista") is not None:
        airplane = asb.Airplane(propulsors=[propeller, asb.Propulsor(xyz_c=[1, 0, 0], radius=0.1)])
        assert airplane.draw(show=False).n_cells == len(faces) + 29
    if importlib.util.find_spec("cadquery") is not None:  # In the CAD, hub and blades are one valid solid
        import cadquery as cq

        (part,) = asb.Airplane(propulsors=[propeller]).generate_cadquery_geometry().children
        shape = part.obj
        assert part.name == "propulsor" and isinstance(shape, cq.Shape) and shape.isValid() and len(shape.Solids()) == 1


def test_propeller_needs_xsecs():
    with pytest.raises(ValueError, match="from_diameter_and_pitch"):
        asb.Propeller()
    with pytest.raises(ValueError, match="at least two"):
        asb.Propeller(
            xsecs=[
                asb.PropellerXSec(
                    0.1, 0.01, twist_deg=10, airfoil=asb.Airfoil("naca4412")
                )
            ]
        )
