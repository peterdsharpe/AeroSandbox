"""
Tests of `asb.Airplane.from_OpenVSP()` and `asb.Airplane.export_OpenVSP()`.

OpenVSP 3.57.1 wrote `sample_airplanes/openvsp_sample.vsp3.gz` with `openvsp_sample.vspscript`, and the numbers here
are those that it printed for it.
"""

import gzip
import warnings

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.geometry.test_geometry.test_airplane_readers import samples


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> tuple[asb.Airplane, str]:
    """The airplane in the sample file, and the warning that comes with it."""
    path = tmp_path_factory.mktemp("openvsp") / "sample.vsp3"
    path.write_bytes(gzip.decompress((samples / "openvsp_sample.vsp3.gz").read_bytes()))
    with pytest.warns(UserWarning) as record:
        airplane = asb.Airplane.from_OpenVSP(path)
    assert len(record) == 1
    return airplane, str(record[0].message)


def test_read_a_model_of_OpenVSP(sample):
    airplane, message = sample
    wing, fin = airplane.wings
    fuselage, pod, other_pod = airplane.fuselages
    (propeller,) = airplane.propulsors

    assert wing.symmetric and not fin.symmetric
    assert wing.area() == pytest.approx(15.6, rel=1e-3)
    assert wing.span() == pytest.approx(13, rel=1e-3)
    assert fin.area() == pytest.approx(1.26, rel=1e-6)
    assert wing.xsecs[-1].xyz_le == pytest.approx(
        [3.40351, 6.45568, 0.938013], abs=1e-3
    )
    assert fin.xsecs[-1].xyz_le == pytest.approx([7.48029, 0, 1.8], abs=1e-5)
    assert [xsec.airfoil.name for xsec in wing.xsecs] == [
        *("NACA 2415", "NACA 65-312", "NACA 23012", "CST")
    ]
    assert [xsec.twist_deg for xsec in wing.xsecs] == pytest.approx(
        [3, 2, 0, -2], abs=0.01
    )

    ### Volumes from OpenVSP's mesh. Its wetted areas include the closed ends of the wing.
    assert wing.volume() == pytest.approx(1.65926, rel=0.005)
    assert fin.volume() == pytest.approx(0.07978, rel=0.01)
    assert fuselage.volume() == pytest.approx(5.76017, rel=0.02)
    assert fuselage.area_wetted() == pytest.approx(23.4121, rel=0.02)
    assert pod.volume() == pytest.approx(0.426835, rel=0.005)
    assert pod.area_wetted() == pytest.approx(3.20956, rel=0.005)

    ### The boxes around the bodies
    points = np.array([xsec.xyz_c for xsec in fuselage.xsecs])
    assert points[[0, -1], 0] == pytest.approx([0, 8])
    assert max(xsec.width for xsec in fuselage.xsecs) == pytest.approx(1.2, rel=1e-3)
    assert max(xsec.height for xsec in fuselage.xsecs) == pytest.approx(1.4, rel=1e-3)
    assert pod.xsecs[0].xyz_c == pytest.approx([1.8, 2.5, -0.2])
    assert other_pod.xsecs[-1].xyz_c == pytest.approx([3.8, -2.5, -0.2])
    assert max(xsec.width for xsec in pod.xsecs) == pytest.approx(
        2.83333 - 2.16667, rel=1e-3
    )

    assert propeller.xyz_c == pytest.approx([-0.2, 0, 0])
    assert propeller.xyz_normal == pytest.approx([-1, 0, 0])
    assert propeller.radius == pytest.approx(0.9)
    assert "'Propeller': the blades of a propeller; read as a disk." in message


def test_scale(tmp_path):
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec([0, 0, 0], chord=2, airfoil=asb.Airfoil("naca2412")),
                    asb.WingXSec([1, 5, 1], chord=1, airfoil=asb.Airfoil("naca2412")),
                ],
            )
        ]
    )
    airplane.export_OpenVSP(tmp_path / "feet.vsp3")
    in_feet = asb.Airplane.from_OpenVSP(tmp_path / "feet.vsp3", scale=0.3048)
    assert in_feet.wings[0].area() == pytest.approx(
        airplane.wings[0].area() * 0.3048**2
    )
    assert in_feet.wings[0].xsecs[1].xyz_le == pytest.approx(
        np.array([1, 5, 1]) * 0.3048
    )


def test_round_trip(tmp_path):
    """Write an airplane, and read it back: wings, a fin, a V-tail, fuselages, and propulsors."""
    foil = asb.Airfoil("naca2412")
    elevator = asb.ControlSurface(name="Elevator")
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec([0, 0, 0], chord=1.6, twist_deg=2, airfoil=asb.Airfoil("rae2822")),
                    asb.WingXSec([0.2, 3, 0.2], chord=1.2, twist_deg=1, airfoil=foil),
                    asb.WingXSec([0.6, 5, 0.6], chord=0.6, twist_deg=-2, airfoil=foil),
                    asb.WingXSec([0.8, 5.2, 1.2], chord=0.3, airfoil=foil),  # A winglet
                ],
            ),
            asb.Wing(
                name="V-tail",
                symmetric=True,
                xsecs=[
                    asb.WingXSec([5, 0, 0], chord=1, twist_deg=1, airfoil=asb.Airfoil("naca0010"), control_surfaces=[elevator]),
                    asb.WingXSec([5.5, 1.2, 1], chord=0.5, airfoil=asb.Airfoil("naca0010")),
                ],
            ),
            asb.Wing(
                name="Fin",
                xsecs=[
                    asb.WingXSec([5, 0, 0], chord=1, airfoil=asb.Airfoil("naca0010")),
                    asb.WingXSec([5.6, 0, 1.2], chord=0.5, airfoil=asb.Airfoil("naca0010")),
                ],
            ),
        ],
        fuselages=[
            asb.Fuselage(
                name="Fuselage",
                xsecs=[
                    asb.FuselageXSec([-1, 0, 0], radius=0),
                    asb.FuselageXSec([-0.5, 0, 0.1], width=0.6, height=0.8, shape=3),
                    asb.FuselageXSec([2, 0, 0.2], [1, 0, 0.1], width=0.8, height=0.9, shape=2.5),
                    asb.FuselageXSec([6, 0, 0.3], radius=0.1),
                ],
            ),
        ],
        propulsors=[
            asb.Propulsor(name="Front", xyz_c=[-1.1, 0, 0], radius=0.8),
            asb.Propulsor(name="Rotor", xyz_c=[2, 3, 1], xyz_normal=[0.2, 0, 1], radius=1, length=0.2),
        ],
    )  # fmt: skip
    with pytest.warns(UserWarning) as record:
        airplane.export_OpenVSP(tmp_path / "airplane.vsp3")
    (message,) = (str(w.message) for w in record)
    assert "'V-tail': control surfaces; left out." in message
    assert "'Rotor': the length of a propulsor; written as a disk." in message

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = asb.Airplane.from_OpenVSP(tmp_path / "airplane.vsp3")

    for before, after in zip(airplane.wings, back.wings, strict=True):
        assert after.name == before.name and after.symmetric == before.symmetric
        assert after.area() == pytest.approx(before.area(), rel=1e-9)
        assert after.volume() == pytest.approx(before.volume(), rel=1e-4)
        for a, b in zip(before.xsecs, after.xsecs, strict=True):
            assert b.xyz_le == pytest.approx(a.xyz_le, abs=1e-9)
            assert b.chord == pytest.approx(a.chord)
            assert b.twist_deg == pytest.approx(a.twist_deg, abs=1e-9)
            assert b.airfoil.name == a.airfoil.name
            assert b.airfoil.max_thickness() == pytest.approx(
                a.airfoil.max_thickness(), rel=1e-3
            )
            assert b.airfoil.max_camber() == pytest.approx(
                a.airfoil.max_camber(), abs=1e-4
            )

    (before,), (after,) = airplane.fuselages, back.fuselages
    assert after.volume() == pytest.approx(before.volume(), rel=0.002)
    for a, b in zip(before.xsecs, after.xsecs, strict=True):
        assert b.xyz_c == pytest.approx(a.xyz_c, abs=1e-9)
        assert [b.width, b.height] == pytest.approx([a.width, a.height], abs=1e-9)
        if a.width > 0:  # A point takes the shape of the next cross-section
            assert b.shape == pytest.approx(a.shape, rel=0.01)
        assert b.xyz_normal / np.linalg.norm(b.xyz_normal) == pytest.approx(a.xyz_normal / np.linalg.norm(a.xyz_normal))  # fmt: skip

    for a, b in zip(airplane.propulsors, back.propulsors, strict=True):
        assert b.xyz_c == pytest.approx(a.xyz_c, abs=1e-12)
        assert b.xyz_normal == pytest.approx(
            a.xyz_normal / np.linalg.norm(a.xyz_normal)
        )
        assert b.radius == pytest.approx(a.radius)


def test_errors(tmp_path):
    path = tmp_path / "airplane.vsp3"
    path.write_text("<?xml version='1.0'?><explane />")
    with pytest.raises(ValueError, match="is not an OpenVSP model"):
        asb.Airplane.from_OpenVSP(path)
    path.write_text("Not XML")
    with pytest.raises(ValueError, match="is not an OpenVSP model"):
        asb.Airplane.from_OpenVSP(path)

    path.write_text(
        "<Vsp_Geometry><Vehicle><Geom><ParmContainer><Name>Wing</Name></ParmContainer>"
        "<GeomBase><TypeName>Wing</TypeName></GeomBase><WingGeom><XSecSurf><XSec /></XSecSurf></WingGeom>"
        "</Geom></Vehicle></Vsp_Geometry>"
    )
    with pytest.raises(
        ValueError, match="the part 'Wing' has no parameter 'X_Rotation'"
    ):
        asb.Airplane.from_OpenVSP(path)

    foil = asb.Airfoil("naca0012")
    for wing in (
        asb.Wing(name="Plank", xsecs=[asb.WingXSec([0, 0, 0], airfoil=foil)]),
        asb.Wing(name="Plank", xsecs=[asb.WingXSec([0, 0, 0], airfoil=foil)] * 2),
    ):
        with pytest.raises(
            ValueError, match="The wing 'Plank' needs two cross-sections"
        ):
            asb.Airplane(wings=[wing]).export_OpenVSP(path)
    step = asb.Wing(
        name="Step",
        xsecs=[
            asb.WingXSec([x, y, 0], airfoil=foil)
            for x, y in [(0, 0), (0, 2), (0.5, 2), (0.8, 5)]
        ],
    )
    with pytest.warns(
        UserWarning,
        match="'Step': steps in the leading edge; written with a small span",
    ):
        asb.Airplane(wings=[step]).export_OpenVSP(path)
    fuselage = asb.Fuselage(name="Ball", xsecs=[asb.FuselageXSec(radius=1)])
    with pytest.raises(
        ValueError, match="The fuselage 'Ball' needs two cross-sections"
    ):
        asb.Airplane(fuselages=[fuselage]).export_OpenVSP(path)

    chord = asb.Opti().variable(init_guess=1)
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec([0, 0, 0], chord=chord, airfoil=foil),
                    asb.WingXSec([0, 1, 0], chord=1, airfoil=foil),
                ]
            )
        ]
    )
    with pytest.raises(Exception, match="known only after `opti.solve\\(\\)`"):
        airplane.export_OpenVSP(path)
