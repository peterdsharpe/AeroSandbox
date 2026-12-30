import warnings
from typing import Literal

from scipy.spatial.transform import Rotation

import aerosandbox.numpy as np
from aerosandbox.geometry.fuselage import Fuselage, FuselageXSec
from aerosandbox.geometry.openvsp_io.asb_to_openvsp import _utilities


def generate_fuselage(
    fuselage: Fuselage,
    include_main=True,
    continuity_type: Literal["C0", "C1", "C2"] = "C0",
) -> str:
    """
    Generate a VSPScript file for a Fuselage object.

    Parameters
    ----------
    fuselage : Fuselage
        The Fuselage object to generate a VSPScript file for.
    include_main
        If True, wraps the script in a main() function via `_utilities.wrap_script()`.
    continuity_type : str
        The curve continuity to enforce at each cross-section. One of "C0" (straight lines between the cross-sections,
        as in AeroSandbox), "C1", or "C2". Smooth curves can fold over where cross-sections are close to each other.

    Returns
    -------
    str
        A VSPScript file as a string.
    """
    script = ""

    script += f"""\
//==== Add Fuselage {_utilities.quote(fuselage.name)} ====//
string fid = AddGeom("FUSELAGE");
SetGeomName( fid, {_utilities.quote(fuselage.name)} );
ChangeXSecShape( GetXSecSurf( fid, 0 ), 0, XS_SUPER_ELLIPSE );
ChangeXSecShape( GetXSecSurf( fid, 4 ), 4, XS_SUPER_ELLIPSE );

"""

    script += """//==== Generate Blank Fuselage Sections ====//\n"""
    if len(fuselage.xsecs) < 2:
        raise ValueError("Fuselages must have at least 2 cross sections.")
    else:
        script += """\
SetParmVal( fid, "XLocPercent", "XSec_3", 1.0 ); // Causes all sections to be generated at x/L = 1, so they don't conflict
        """
        for i in range(len(fuselage.xsecs) - 1):
            script += f"""\
InsertXSec( fid, 3, XS_SUPER_ELLIPSE ); // FuselageXSecs {i} to {i + 1}
"""

    # XSec locations are given relative to the origin, as a fraction of the length: from 0 to 1 in x, and from -1 to 1 in
    # y and z. Usually, the origin is the first cross-section, and the length is that along x.
    centers = np.stack([xsec.xyz_c for xsec in fuselage.xsecs], axis=0)
    origin = np.array([np.min(centers[:, 0]), centers[0, 1], centers[0, 2]])
    length = float(np.max(np.abs(centers - origin))) or 1.0
    fractions = (centers - origin) / length
    x_fractions = fractions[:, 0]
    is_in_order = x_fractions[-1] == 1 and np.all(np.diff(x_fractions) >= 0)

    script += f"""\
//===== Cut The Original Section =====//
CutXSec( fid, 0 );
CutXSec( fid, 0 );
CutXSec( fid, 0 );
CutXSec( fid, 0 );

//==== Set Overall Fuselage Options and First Section ====//
SetParmVal( fid, "X_Rel_Location", "XForm", {origin[0]} );
SetParmVal( fid, "Y_Rel_Location", "XForm", {origin[1]} );
SetParmVal( fid, "Z_Rel_Location", "XForm", {origin[2]} );
SetParmVal( fid, "Length", "Design", {length} );
SetParmVal( fid, "OrderPolicy", "Design", {"0.0" if is_in_order else "2.0"} ); // 0 = Monotonic in x, 2 = Free
Update();

"""
    # TODO symmetry here

    script += """//==== Set Fuselage Section Options ====//\n"""
    if continuity_type == "C0":
        continuity_type_string = "0.0"
    elif continuity_type == "C1":
        continuity_type_string = "1.0"
    elif continuity_type == "C2":
        continuity_type_string = "2.0"
    else:
        raise ValueError("Continuity type must be 'C0', 'C1', or 'C2'.")

    for i, frame in enumerate(zip(*fuselage._compute_frames())):
        # For vertical ones, the angles are not unique, which gives a warning. Any of them are right.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            x_rotation, y_rotation, z_rotation = Rotation.from_matrix(
                np.stack(frame, axis=1)
            ).as_euler("XYZ", degrees=True)
        script += f"""\
// ASB Section {i}, VSP Section {i}
SetParmVal( fid, "XLocPercent", "XSec_{i}", {fractions[i, 0]} );
SetParmVal( fid, "YLocPercent", "XSec_{i}", {fractions[i, 1]} );
SetParmVal( fid, "ZLocPercent", "XSec_{i}", {fractions[i, 2]} );
SetParmVal( fid, "XRotate", "XSec_{i}", {x_rotation} );
SetParmVal( fid, "YRotate", "XSec_{i}", {y_rotation} );
SetParmVal( fid, "ZRotate", "XSec_{i}", {z_rotation} );
SetParmVal( fid, "SectTess_U", "XSec_{i}", 10 );
ResetXSecSkinParms( GetXSec( GetXSecSurf( fid, 0 ), {i} ) ); // No fixed slopes
SetParmVal( fid, "AllSym", "XSec_{i}", 1.0 );
SetParmVal( fid, "ContinuityTop", "XSec_{i}", {continuity_type_string} );
Update();

"""

    script += """\
//==== Set Shapes ====//
"""

    for i in range(len(fuselage.xsecs)):
        xsec = fuselage.xsecs[i]
        script += f"""\
{{
    string xsec_surf = GetXSecSurf( fid, {i} );
    xsec_surf = GetXSecSurf( fid, {i} );
    string xsec = GetXSec( xsec_surf, {i} );
    SetParmVal( fid, "Super_Width", "XSecCurve_{i}", {xsec.width} );
    SetParmVal( fid, "Super_Height", "XSecCurve_{i}", {xsec.height} );
    SetParmVal( fid, "Super_M", "XSecCurve_{i}", {xsec.shape} );
    SetParmVal( fid, "Super_N", "XSecCurve_{i}", {xsec.shape} );
    Update();
}}
"""

    script += """\
SetParmVal( fid, "Tess_W", "Shape", 100 );
Update();
    """

    if include_main:
        script = _utilities.wrap_script(script)

    return script


if __name__ == "__main__":
    import aerosandbox as asb
    import aerosandbox.numpy as np

    af = asb.Airfoil("ls013")
    x = np.linspace(0, 1, 10)

    fuse = Fuselage(
        name="Fuse",
        xsecs=[
            FuselageXSec(
                xyz_c=[xi, 0, 0.05 * xi**2],
                width=2 * af.local_thickness(xi),
                height=af.local_thickness(xi),
                shape=4,
            )
            for xi in x
        ],
    )
    print(generate_fuselage(fuse))

    with open("test.vspscript", "w") as f:
        f.write(generate_fuselage(fuse))
