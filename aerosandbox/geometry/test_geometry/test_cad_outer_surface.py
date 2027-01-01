"""Tests of the shared CAD loft of the outer surface (`aerosandbox.geometry._cad`)."""

import numpy as np
import pytest

import aerosandbox as asb

cq = pytest.importorskip("cadquery")

from aerosandbox.geometry._cad import adaptive_volume, wing_surface  # noqa: E402
from cadquery import Shape  # noqa: E402


def make_airplane() -> asb.Airplane:
    return asb.Airplane(
        wings=[
            asb.Wing(
                name="Main",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0], chord=1.0, twist_deg=3, airfoil=asb.Airfoil("naca2412"),
                        control_surfaces=[asb.ControlSurface("flap", deflection_deg=10, hinge_point=0.75)],
                    ),
                    asb.WingXSec(xyz_le=[0.3, 2, 0.2], chord=0.6, twist_deg=-1, airfoil=asb.Airfoil("naca2412")),
                    asb.WingXSec(xyz_le=[0.7, 3, 0.6], chord=0.3, twist_deg=-4, airfoil=asb.Airfoil("naca0012")),
                ],
            ),
            asb.Wing(
                name="Fin",
                xsecs=[
                    asb.WingXSec(xyz_le=[4, 0, 0], chord=0.5, airfoil=asb.Airfoil("naca0010")),
                    asb.WingXSec(xyz_le=[4.3, 0, 1], chord=0.3, airfoil=asb.Airfoil("naca0010")),
                ],
            ),
        ],
        fuselages=[
            asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(-1, 0), (0, 0.3), (3, 0.2), (4.5, 0)]])
        ],
    )


def small_wing() -> asb.Wing:
    """The main wing of `make_airplane()`, with fewer points (40 per side), for speed."""
    wing = make_airplane().parts[0]
    for xsec in wing.xsecs:
        xsec.airfoil = xsec.airfoil.repanel(n_points_per_side=40)
    return wing


def test_faceted_is_the_straight_loft():
    """
    Its volume is that of the polygons of the airfoils' points on the skin (`wing.volume()` is that of the curves through
    them, a little more); the mirror image is a mirrored solid (positive volume, opposite CG y).
    """
    from aerosandbox.geometry.wing import _faceted_volumes

    def faceted(wing):
        return float(np.sum(_faceted_volumes(np.asarray(wing._skin_outlines()[0], dtype=float))))

    wing = small_wing()
    assert 0 < wing.volume() / 2 / faceted(wing) - 1 < 1e-3
    surface = wing_surface(wing, "faceted")
    assert surface.tolerance_mm == 0 and surface.thickened == []
    right, left = surface.solids
    assert right.isValid() and left.isValid()
    assert adaptive_volume(right) * 1e-9 == pytest.approx(faceted(wing), rel=1e-9)
    assert adaptive_volume(left, 1e-3) * 1e-9 == pytest.approx(faceted(wing), rel=1e-3)
    assert left.Center().y == pytest.approx(-right.Center().y, rel=1e-9) and right.Center().y > 0
    # A sharp trailing edge is a corner of the polygons, and a loft from it to a thick one is valid, too
    wing.xsecs[2].airfoil = wing.xsecs[2].airfoil.set_TE_thickness(0)
    (right, _) = wing_surface(wing, "faceted").solids
    assert right.isValid()
    assert adaptive_volume(right) * 1e-9 == pytest.approx(faceted(wing), rel=1e-9)


def test_spline_reports_its_tolerance_and_thickening():
    """The splines' largest distance from AeroSandbox's skin [mm]: small, but large where the skin of a root with
    dihedral is cut by the plane of symmetry and the splines are not."""
    wing = make_airplane().parts[0]  # With all the airfoils' points (on fewer, the splines bulge more)
    wing.xsecs[1].xyz_le = [0.3, 2, 0]
    surface = wing_surface(wing, "spline")
    assert surface.tolerance_mm is not None and 0 < surface.tolerance_mm < 0.05
    assert surface.thickened == [] and surface.volume_change_mm3 == 0
    wing = small_wing()
    surface = wing_surface(wing, "spline")
    assert surface.tolerance_mm is not None and surface.tolerance_mm > 1  # About 6 mm past y = 0, 1.2 mm off the skin
    assert wing_surface(wing, "spline", measure=False).tolerance_mm is None
    wing.xsecs[2].airfoil = wing.xsecs[2].airfoil.set_TE_thickness(0)
    surface = wing_surface(wing, "spline")
    (edge,) = surface.thickened
    assert edge.xsec == 2 and edge.added_mm == pytest.approx(0.001 * 0.3 * 1000)
    assert edge.point_mm[1] == pytest.approx(3000, rel=0.01)
    assert surface.volume_change_mm3 is not None and 0 < surface.volume_change_mm3 < 1e-3 * 0.3 * 0.3 * 0.5 * 1e9
    assert all(solid.isValid() for solid in surface.solids)


def test_spline_through_a_section_of_no_thickness():
    """Where a thick wing has a cross-section of a chord but no thickness, its spline surface, too, is two solids that
    end in that edge (ruled faces of splines, as a loft's, where it was faceted), of about the faceted volume."""
    wing = small_wing()
    wing.xsecs[1].airfoil = asb.KulfanAirfoil("plate", lower_weights=[0] * 8, upper_weights=[0] * 8, leading_edge_weight=0, TE_thickness=0)
    for surface in ("faceted", "spline"):
        (right, _) = wing_surface(wing, surface, measure=False).solids
        solids = right.Solids()
        assert len(solids) == 2 and all(solid.isValid() for solid in solids)
        if surface == "faceted":
            volume = adaptive_volume(right)
        else:
            assert {face.geomType() for face in right.Faces()} >= {"BSPLINE"} and len(right.Faces()) < 20
            assert adaptive_volume(right) == pytest.approx(volume, rel=2e-3)


def test_generate_cadquery_geometry_unchanged():
    """
    The volumes of the parts, as before the shared loft (AeroSandbox 5.0 at 8dd5213a), but the main wing's: its splines
    go through its different airfoils' points at the same x/c (see `_chart`), 2.8e-5 more.
    The fuselage's pointed ends are vertices since 2027-01-01, where they were ellipses 0.1 mm across (31422 mm^3 more).
    """
    assembly = make_airplane().generate_cadquery_geometry()
    volumes = {}
    for child in assembly.children:
        assert isinstance(child.obj, Shape)  # Each part is a solid
        volumes[child.name] = adaptive_volume(child.obj)
    assert volumes == pytest.approx(
        {
            "Main": 126994647.44446954,
            "Main_1": 126994647.44446954,
            "Fin": 11189694.528070532,
            "fuselage": 753982234.2690854,
        },
        rel=1e-9,
    )
