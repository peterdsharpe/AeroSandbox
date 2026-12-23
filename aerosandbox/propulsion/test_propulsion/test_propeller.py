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
    ("apce_10x5", 10, 5, 6018, 0.0983, 0.0374, 0.241, 0.0814, 0.0397),
    ("apce_10x7", 10, 7, 6020, 0.1126, 0.0510, 0.290, 0.0964, 0.0534),
    ("apce_11x8", 11, 8, 5013, 0.1058, 0.0522, 0.292, 0.0953, 0.0519),
    ("apce_14x12", 14, 12, 3005, 0.0909, 0.0631, 0.272, 0.0941, 0.0557),
    ("apce_17x12", 17, 12, 3008, 0.0908, 0.0528, 0.284, 0.0889, 0.0481),
    ("apcsf_10x4.7", 10, 4.7, 6023, 0.1278, 0.0520, 0.217, 0.0965, 0.0475),
    ("apcsf_11x7", 11, 7, 5009, 0.1618, 0.0786, 0.314, 0.1230, 0.0747),
    ("apcsp_10x6", 10, 6, 6026, 0.1140, 0.0503, 0.263, 0.0977, 0.0523),
    ("apcsp_9x7", 9, 7, 6018, 0.1120, 0.0586, 0.293, 0.1029, 0.0611),
    ("grcp_10x8", 10, 8, 5014, 0.1046, 0.0587, 0.321, 0.0922, 0.0590),
    ("grcsp_10x6", 10, 6, 5011, 0.1230, 0.0558, 0.294, 0.1031, 0.0585),
    ("grsn_10x7", 10, 7, 6018, 0.1302, 0.0588, 0.291, 0.1071, 0.0615),
    ("gwsdd_9x5", 9, 5, 6041, 0.1033, 0.0393, 0.186, 0.0817, 0.0385),
    ("gwssf_10x4.7", 10, 4.7, 4998, 0.1345, 0.0563, 0.199, 0.1035, 0.0512),
    ("kyosho_11x7", 11, 7, 5004, 0.1113, 0.0477, 0.293, 0.0946, 0.0538),
    ("ma_11x6", 11, 6, 6011, 0.0954, 0.0364, 0.219, 0.0797, 0.0383),
    ("mae_10x7", 10, 7, 5009, 0.1342, 0.0625, 0.315, 0.1088, 0.0685),
    ("mas_9x5", 9, 5, 6803, 0.0828, 0.0398, 0.235, 0.0588, 0.0400),
    ("mas_11x7", 11, 7, 5020, 0.0974, 0.0428, 0.237, 0.0738, 0.0444),
    ("ancf_10x5", 10, 5, 6003, 0.0952, 0.0322, 0.211, 0.0772, 0.0331),
    ("ancf_12x8", 12, 8, 5038, 0.1112, 0.0413, 0.282, 0.0861, 0.0425),
    ("ancf_15x8", 15, 8, 4970, 0.0981, 0.0320, 0.260, 0.0768, 0.0334),
    ("gwsdd_5x4.3", 5, 4.3, 8044, 0.1493, 0.0743, 0.284, 0.1161, 0.0697),
]


def test_from_diameter_and_pitch_against_wind_tunnel():
    """
    Propellers of the same size differ, so `from_diameter_and_pitch` can only be right on average. For these 24, the
    median errors are 11% and 9% for the static CT and CP, and 17% and 15% at half of the best advance ratio. The
    worst are the slow-flyer propellers (apcsf, gwssf), with thin wide blades, and the smallest one (gwsdd_5x4.3), where
    thrust comes out 30 to 50% too low.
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
    print(np.median(np.abs(errors), axis=0), np.median(errors, axis=0))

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
