"""Tests of the scripts for OpenVSP. They read the parameters back, and rebuild the shape as OpenVSP does."""

import re

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.geometry.openvsp_io.asb_to_openvsp.fuselage_vspscript_generator import (
    generate_fuselage,
)
from aerosandbox.geometry.openvsp_io.asb_to_openvsp.propulsor_vspscript_generator import (
    generate_propulsor,
)
from aerosandbox.geometry.openvsp_io.asb_to_openvsp.wing_vspscript_generator import (
    generate_wing,
)


def _get_parm_vals(script: str, parm: str) -> dict[str, float]:
    """
    Extracts `SetParmVal( fid, "<parm>", "<group>", <value> );` entries from a
    VSPScript string, returning a dict of {group: value}.
    """
    pattern = re.compile(
        r'SetParmVal\(\s*\w+,\s*"' + re.escape(parm) + r'",\s*"(\w+)",\s*([^)]+?)\s*\);'
    )
    return {group: float(value) for group, value in pattern.findall(script)}


def make_fuselage() -> asb.Fuselage:
    return asb.Fuselage(
        name="Fuse",
        xsecs=[
            asb.FuselageXSec(
                xyz_c=[xi, 0, 0.05 * xi**2],
                width=0.5,
                height=0.4,
                shape=2,
            )
            for xi in [0.0, 0.5, 2.0]
        ],
    )


def test_fuselage_loc_percents_at_origin():
    fuse = make_fuselage()
    script = generate_fuselage(fuse, include_main=False)

    x_percents = _get_parm_vals(script, "XLocPercent")
    y_percents = _get_parm_vals(script, "YLocPercent")
    z_percents = _get_parm_vals(script, "ZLocPercent")

    length = 2.0
    for i, xsec in enumerate(fuse.xsecs):
        assert x_percents[f"XSec_{i}"] == pytest.approx(xsec.xyz_c[0] / length)
        assert y_percents[f"XSec_{i}"] == pytest.approx(0.0)
        assert z_percents[f"XSec_{i}"] == pytest.approx(xsec.xyz_c[2] / length)


def test_fuselage_loc_percents_translated():
    """
    The fuselage's overall translation is already applied via the
    X/Y/Z_Rel_Location parameters, so the per-section *LocPercent values must
    be relative to the first cross-section (not absolute), or the offset gets
    double-counted.
    """
    translation = [5.0, 1.0, 2.0]
    fuse = make_fuselage().translate(translation)
    script = generate_fuselage(fuse, include_main=False)

    ### The overall translation should show up in the Rel_Location parameters...
    for axis, offset in zip("XYZ", translation):
        assert f'SetParmVal( fid, "{axis}_Rel_Location", "XForm", {offset} );' in script

    ### ...and therefore must NOT also show up in the *LocPercent parameters.
    script_untranslated = generate_fuselage(make_fuselage(), include_main=False)
    for parm in ["XLocPercent", "YLocPercent", "ZLocPercent"]:
        assert _get_parm_vals(script, parm) == pytest.approx(
            _get_parm_vals(script_untranslated, parm)
        )


def test_fuselage_zero_length_raises():
    fuse = asb.Fuselage(
        name="Disk",
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], width=0.5, height=0.5, shape=2),
            asb.FuselageXSec(xyz_c=[0, 0, 0], width=1.0, height=1.0, shape=2),
        ],
    )
    with pytest.raises(ValueError):
        generate_fuselage(fuse)


def _get_propulsor_rotations(xyz_normal) -> tuple[float, float]:
    """
    Generates the VSPScript for a Propulsor with the given normal, and parses
    out the (y_rot_deg, z_rot_deg) values that were written to the script.
    """
    script = generate_propulsor(
        asb.Propulsor(xyz_normal=np.array(xyz_normal, dtype=float), radius=0.5),
        include_main=False,
    )
    return (
        _get_parm_vals(script, "Y_Rel_Rotation")["XForm"],
        _get_parm_vals(script, "Z_Rel_Rotation")["XForm"],
    )


def _propulsor_normal_from_rotations(y_rot_deg: float, z_rot_deg: float) -> np.ndarray:
    """
    Reconstructs the direction that the propulsor's default normal [-1, 0, 0]
    points after applying the y- and z-rotations written to the VSPScript.
    """
    rot = np.rotation_matrix_3D(
        angle=np.radians(y_rot_deg), axis="y"
    ) @ np.rotation_matrix_3D(angle=np.radians(z_rot_deg), axis="z")
    return rot @ np.array([-1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "normal",
    [
        *([-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]),
        *([1, 1, 1], [-0.3, 0.2, -0.9]),
        # An earlier version, which solved this with an optimizer, could give a wrong direction here
        *([0.45, -0.31, 0.84], [0.44, 0.32, 0.84]),
    ],
)
def test_propulsor_rotations(normal):
    """The rotations about y and z turn a disk that points forward to the normal vector of the propulsor."""
    normal = np.array(normal) / np.linalg.norm(np.array(normal))
    assert _propulsor_normal_from_rotations(
        *_get_propulsor_rotations(normal)
    ) == pytest.approx(normal, abs=1e-6)


def make_wing() -> asb.Wing:
    """A wing with sweep, taper, twist, dihedral, and a vertical winglet."""
    return asb.Wing(
        name="Main Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=xyz, chord=c, twist=twist, airfoil=asb.Airfoil(name))
            for xyz, c, twist, name in [
                ([1, 0.2, 0.1], 1.1, 3, "naca4412"),
                ([1.5, 3, 0.4], 0.8, 1, "naca2412"),
                ([1.9, 3, 1.4], 0.3, -2, "naca0010"),
            ]
        ],
    )


def test_wing():
    """
    OpenVSP chains the sections along the span: each has a span, a sweep of its leading edge, and a dihedral, in degrees.
    """
    wing = make_wing()
    script = generate_wing(wing, include_main=False)

    def get(parm):
        values = _get_parm_vals(script, parm)
        return [values[f"XSec_{i}"] for i in range(1, len(wing.xsecs))]

    point = np.array(
        [_get_parm_vals(script, f"{axis}_Rel_Location")["XForm"] for axis in "XYZ"]
    )
    points = [point]
    for span, sweep, dihedral in zip(
        get("Span"), get("Sweep"), get("Dihedral"), strict=True
    ):
        point = point + span * np.array(
            [np.tand(sweep), np.cosd(dihedral), np.sind(dihedral)]
        )
        points.append(point)
    assert np.stack(points) == pytest.approx(
        np.stack([xsec.xyz_le for xsec in wing.xsecs])
    )
    assert get("Root_Chord") == [1.1, 0.8]
    assert get("Tip_Chord") == [0.8, 0.3]
    twists = _get_parm_vals(script, "Twist")
    assert [twists[f"XSec_{i}"] for i in range(3)] == [3, 1, -2]
    # Both are at the leading edge
    for parm in ("Twist_Location", "Sweep_Location"):
        assert set(_get_parm_vals(script, parm).values()) == {0}
    assert _get_parm_vals(script, "Sym_Planar_Flag") == {"Sym": 2}

    ### The points of each airfoil: the upper and then the lower side, both from the leading edge
    sides = [
        np.array(re.findall(r"vec3d\((\S+), (\S+), 0\.0\)", block), dtype=float)
        for block in re.findall(r"array<vec3d> \w+ = \{(.*?)\}", script, re.DOTALL)
    ]
    assert len(sides) == 2 * len(wing.xsecs)
    for xsec, upper, lower in zip(wing.xsecs, sides[0::2], sides[1::2]):
        assert upper[::-1] == pytest.approx(xsec.airfoil.upper_coordinates(), abs=1e-7)
        assert lower == pytest.approx(xsec.airfoil.lower_coordinates(), abs=1e-7)

    wing.symmetric = False
    script = generate_wing(wing)
    assert _get_parm_vals(script, "Sym_Planar_Flag") == {"Sym": 0}
    with pytest.raises(ValueError, match="at least 2"):
        generate_wing(asb.Wing(xsecs=wing.xsecs[:1]))


def test_whole_airplane(tmp_path):
    """The script has each component, in a block of its own, inside of one main function."""
    airplane = asb.Airplane(
        wings=[make_wing()],
        fuselages=[make_fuselage()],
        propulsors=[asb.Propulsor(name="Rotor", radius=0.5)],
    )
    path = tmp_path / "airplane.vspscript"
    script = airplane.export_OpenVSP_vspscript(path)
    assert path.read_text() == script
    assert re.findall(r'Add \w+ "(.*?)"', script) == ["Main Wing", "Fuse", "Rotor"]
    assert script.count("void main()") == 1
    for opening, closing in ("{}", "()"):
        assert script.count(opening) == script.count(closing)
    assert _get_parm_vals(script, "Diameter") == {"Design": 1}
