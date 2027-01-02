import aerosandbox.numpy as np
from aerosandbox.geometry.wing import Wing, WingXSec
from aerosandbox.geometry.airfoil.airfoil import Airfoil
from aerosandbox.geometry.openvsp_io.asb_to_openvsp import _utilities


def generate_wing(wing: Wing, include_main=True) -> str:
    """
    Generate a VSPScript file for a Wing object.

    Parameters
    ----------
    wing : Wing
        The Wing object to generate a VSPScript file for.
    include_main
        If True, wraps the script in a main() function via `_utilities.wrap_script()`.

    Returns
    -------
    str
        A VSPScript file as a string.
    """
    wing = wing._in_file_axes("OpenVSP")
    script = ""

    script += f"""\
//==== Add Wing {_utilities.quote(wing.name)} ====//
string wid = AddGeom("WING");
SetGeomName( wid, {_utilities.quote(wing.name)} );
ChangeXSecShape( GetXSecSurf( wid, 0 ), 0, XS_FILE_AIRFOIL );
ChangeXSecShape( GetXSecSurf( wid, 1 ), 1, XS_FILE_AIRFOIL );

"""

    script += """//==== Generate Blank Wing Sections ====//\n"""
    if len(wing.xsecs) < 2:
        raise ValueError("Wings must have at least 2 cross sections.")
    else:
        for i in range(len(wing.xsecs) - 1):
            script += f"""\
InsertXSec( wid, 1, XS_FILE_AIRFOIL ); // WingXSecs {i} to {i + 1}
"""

    xyz_le = np.stack([xsec.xyz_le for xsec in wing.xsecs], axis=0)
    dx_le, dy_le, dz_le = np.diff(xyz_le, axis=0).T
    dyz_le = np.sqrt(dy_le**2 + dz_le**2)
    sweep_le = np.arctan2d(dx_le, dyz_le)

    # A section without a span (a step in the wing) has no direction, so it takes that of its neighbor
    sections = [i for i in range(len(dyz_le)) if wing._section_has_span(i)]
    if not sections:
        raise ValueError(
            f"Wing '{wing.name}' has no span: its cross-sections must differ in y or z."
        )
    directions = np.arctan2d(dz_le[sections], dy_le[sections])
    # In the script, 170 and -170 degrees must not have a mean of 0
    directions = np.unwrap(directions, period=360)
    directions = directions[
        np.maximum(np.searchsorted(sections, range(len(dyz_le)), side="right") - 1, 0)
    ]
    # OpenVSP keeps the root in the plane y = 0 and stretches it to fit there, so that a vertical fin would vanish. So,
    # the wing starts out flat, and is then turned as a whole. (OpenVSP's limit for this angle is 180 degrees.)
    dihedrals = directions - directions[0]

    script += f"""\
//===== Cut The Original Section =====//
CutXSec( wid, 1 );

//==== Set Overall Wing Options and First Section ====//
SetParmVal( wid, "X_Rel_Location", "XForm", {wing.xsecs[0].xyz_le[0]} );
SetParmVal( wid, "Y_Rel_Location", "XForm", {wing.xsecs[0].xyz_le[1]} );
SetParmVal( wid, "Z_Rel_Location", "XForm", {wing.xsecs[0].xyz_le[2]} );
SetParmVal( wid, "X_Rel_Rotation", "XForm", {directions[0]} );
SetParmVal( wid, "Twist", "XSec_0", {wing.xsecs[0].twist_deg} );
SetParmVal( wid, "Twist_Location", "XSec_0", 0.0 );
SetParmVal( wid, "Sym_Ancestor", "Sym", 0.0 ); // Global Origin
SetParmVal( wid, "Sym_Planar_Flag", "Sym", {"2.0" if wing.symmetric else "0.0"} ); // 0 = None, 2 = XZ sym.
SetParmVal( wid, "RotateAirfoilMatchDideralFlag", "WingGeom", 1.0 ); // sic, typo from OpenVSP
Update();

"""

    script += """//==== Set Wing Section Options ====//\n"""
    for i, (xsec_a, xsec_b) in enumerate(zip(wing.xsecs[:-1], wing.xsecs[1:])):
        script += f"""\
// ASB Section {i}, VSP Section {i + 1} (ASB XSecs {i} to {i + 1})
SetParmVal( wid, "Root_Chord", "XSec_{i + 1}", {xsec_a.chord} );
SetParmVal( wid, "Tip_Chord", "XSec_{i + 1}", {xsec_b.chord} );
SetParmVal( wid, "Span", "XSec_{i + 1}", {dyz_le[i]});
SetParmVal( wid, "Sweep", "XSec_{i + 1}", {sweep_le[i]} );
SetParmVal( wid, "Sweep_Location", "XSec_{i + 1}", 0.0 );
SetParmVal( wid, "Twist", "XSec_{i + 1}", {xsec_b.twist_deg} );
SetParmVal( wid, "Twist_Location", "XSec_{i + 1}", 0.0 );
SetParmVal( wid, "Dihedral", "XSec_{i + 1}", {dihedrals[i]} );
SetParmVal( wid, "SectTess_U", "XSec_{i + 1}", 10 );
Update();

"""

    script += """\
//==== Set Airfoils ====//
"""

    # The points of all airfoils at the same x/c (see `aerosandbox.geometry._chart`), as many on each. OpenVSP draws
    # smooth curves through them, so airfoils with corners, such as flat plates, need many points: 100 on each side
    from aerosandbox.geometry import _chart

    charts = wing._charts()
    if any(any(chart.linear) for chart in charts):
        outlines = _chart.spaced(charts, 100)
    else:
        outlines = wing._outline_coordinates()
    for i in range(len(wing.xsecs)):
        outline = np.asarray(outlines[i], dtype=float)
        le = int(np.argmin(outline[:, 0]))  # (The first of a nose of two points)
        upper = outline[: le + 1][::-1]  # VSP wants front to back order
        lower = outline[le + (1 if _chart.has_nose(charts) else 0) :]

        up_pnt_vecs = ", ".join([f"vec3d({p[0]:.8g}, {p[1]:.8g}, 0.0)" for p in upper])
        lo_pnt_vecs = ", ".join([f"vec3d({p[0]:.8g}, {p[1]:.8g}, 0.0)" for p in lower])

        script += f"""\
{{
    array<vec3d> up_pnt_vec = {{
        {up_pnt_vecs}
    }};
    array<vec3d> lo_pnt_vec = {{
        {lo_pnt_vecs}
    }};
    string xsec_surf = GetXSecSurf( wid, {i} );
    xsec_surf = GetXSecSurf( wid, {i} );
    string xsec = GetXSec( xsec_surf, {i} );
    SetParmVal( wid, "ThickChord", "XSecCurve_{i}", 0.5 ); // This is a hack that triggers VSP to update the curve
    SetParmVal( wid, "ThickChord", "XSecCurve_{i}", 1.0 );
    SetAirfoilPnts( xsec, up_pnt_vec, lo_pnt_vec );
    Update();
}}
"""

    script += """\
SetParmVal( wid, "Tess_W", "Shape", 100 );
Update();
"""

    if include_main:
        script = _utilities.wrap_script(script)

    return script


if __name__ == "__main__":
    wing = Wing(
        name="Main Wing",
        xsecs=[
            WingXSec(
                xyz_le=[1, 0, 0],
                chord=1.1,
                twist_deg=-20,
                airfoil=Airfoil(name="dae11"),
            ),
            WingXSec(
                xyz_le=[1, 2, 0],
                chord=0.9,
                twist_deg=40,
                airfoil=Airfoil(name="NACA4412"),
            ),
            WingXSec(
                xyz_le=[2, 5, 0],
                chord=0.5,
                twist_deg=0,
                airfoil=Airfoil(name="NACA3412"),
            ),
            WingXSec(
                xyz_le=[2, 10, 5],
                chord=0.25,
                twist_deg=0,
                airfoil=Airfoil(name="NACA2412"),
            ),
        ],
    )
    print(generate_wing(wing))

    with open("test.vspscript", "w") as f:
        f.write(generate_wing(wing))
