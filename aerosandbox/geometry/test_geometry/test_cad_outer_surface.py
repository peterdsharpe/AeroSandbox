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
    """
    The spline surface is AeroSandbox's surface, the airfoils' curves joined at the same x/c (the B-spline surfaces
    ruled between their cubic Hermite curves), cut at the root by the plane of symmetry as the skin: its volume is
    `volume()` to 1e-9, and its largest distance from the curves is a rounding error, but where a trailing edge is
    thickened. (The loft of OpenCASCADE joined the splines by its own parameter, 0.4% less volume where the airfoils
    differ, and the root of a wing with dihedral reached 6 mm past y = 0.)
    """
    wing = make_airplane().parts[0]  # With all the airfoils' points (on fewer, the splines bulge more)
    wing.xsecs[1].xyz_le = [0.3, 2, 0]
    surface = wing_surface(wing, "spline")
    assert surface.tolerance_mm is not None and 0 < surface.tolerance_mm < 1e-3
    assert surface.thickened == [] and surface.volume_change_mm3 == 0
    assert sum(adaptive_volume(s) for s in surface.solids) * 1e-9 == pytest.approx(wing.volume(), rel=1e-9)
    wing = small_wing()
    surface = wing_surface(wing, "spline")
    assert surface.tolerance_mm is not None and surface.tolerance_mm < 1e-3
    assert surface.solids[0].BoundingBox().ymin == pytest.approx(0, abs=1e-6)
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
    end in that edge, of the volume of `volume()`."""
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
            assert adaptive_volume(right) * 1e-9 == pytest.approx(wing.volume() / 2, rel=1e-9)


def test_generate_cadquery_geometry_unchanged():
    """
    The volumes of the parts, as before the shared loft (AeroSandbox 5.0 at 8dd5213a), but the wings': their spline
    surfaces are the airfoils' curves joined at the same x/c (see `_chart`), as `volume()` is (the main wing's 2.7e-4
    less than OpenCASCADE's loft of them, with its flap's hinge a corner; the fin's 7e-9; since 2027-01-02, the main
    wing's 5.5e-5 more: the nose of naca2412 is the least x of the parabola through its three points there, and its
    spline has no limiter).
    The fuselage's pointed ends are vertices since 2027-01-01, where they were ellipses 0.1 mm across (31422 mm^3 more);
    since 2027-01-02 it is its straight surface, of B-splines at the same angle, 4.6e-9 below `volume()` (before, 3.4e-9).
    """
    assembly = make_airplane().generate_cadquery_geometry()
    volumes = {}
    for child in assembly.children:
        assert isinstance(child.obj, Shape)  # Each part is a solid
        volumes[child.name] = adaptive_volume(child.obj)
    assert volumes == pytest.approx(
        {
            "Main": 126967916.50207362,
            "Main_1": 126967916.50207362,
            "Fin": 11189694.447051914,
            "fuselage": 753982233.3802962,
        },
        rel=1e-9,
    )
