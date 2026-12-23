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
            [xsec.twist for xsec in propeller.xsecs],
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
    Propellers of the same size differ, so `from_diameter_and_pitch` can only be right on average. These 8 are every
    third of the 24 propellers that it was compared with. For all 24, the median errors are 11% and 9% for the static CT
    and CP, and 17% and 15% at half of the best advance ratio. The worst are the slow-flyer propellers (apcsf, gwssf),
    with thin wide blades, and the smallest one (gwsdd_5x4.3), where thrust comes out 30 to 50% too low.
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


def test_propeller_needs_xsecs():
    with pytest.raises(ValueError, match="from_diameter_and_pitch"):
        asb.Propeller()
    with pytest.raises(ValueError, match="at least two"):
        asb.Propeller(xsecs=[asb.PropellerXSec(0.1, 0.01, 10, asb.Airfoil("naca4412"))])


if __name__ == "__main__":
    pytest.main([__file__])
