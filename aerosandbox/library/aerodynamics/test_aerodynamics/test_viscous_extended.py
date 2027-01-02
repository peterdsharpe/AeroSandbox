import warnings
from typing import Literal

import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics import viscous
from aerosandbox.library.aerodynamics.viscous import Cd_cylinder, Cf_flat_plate


def test_Cd_cylinder_against_measurements():
    """
    From creeping flow to past the drag crisis. Medians of the measurements collected in Panton, "Incompressible
    Flow", 4th Ed., as digitized in `studies/CylinderDragFits` (at 1e3, there is only one).
    """
    Re_D, Cd, tolerance = np.array(
        [
            (1, 11.8, 0.05),
            (10, 3.07, 0.05),
            (1e2, 1.33, 0.05),
            (1e3, 0.97, 0.1),
            (1e4, 1.11, 0.06),
            (1e5, 1.14, 0.05),
            (10**5.7, 0.294, 0.06),
            (1e6, 0.345, 0.06),
            (10**6.5, 0.69, 0.15),
            (1e7, 0.74, 0.12),
        ]
    ).T
    model = Cd_cylinder(Re_D)
    assert np.all(np.abs(model / Cd - 1) < tolerance)
    assert Cd_cylinder(-Re_D) == pytest.approx(model)

    # Without the drag crisis
    subcritical = Cd_cylinder(Re_D, subcritical_only=True)
    assert subcritical[:6] == pytest.approx(model[:6], rel=0.01)
    assert np.all(subcritical[6:] > 1.1)


def test_Cd_cylinder_against_mach_number():
    """
    Medians of the measurements in Jorgensen, NASA TR R-474, 1977, Fig. 1, as digitized in the same study, for
    a cylinder below the drag crisis.
    """
    mach = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 4.0])
    Cd = np.array([1.20, 1.24, 1.32, 1.58, 1.75, 1.99, 1.68, 1.53, 1.42, 1.29])
    assert Cd_cylinder(1e5, mach=mach) == pytest.approx(Cd, rel=0.11)
    # The same as without any Mach number
    assert Cd_cylinder(1e5, mach=mach, include_mach_effects=False) == pytest.approx(
        Cd_cylinder(1e5), rel=1e-3
    )


def test_Cd_cylinder_at_rest():
    """Drag is Cd times Re^2, times a constant. It must be finite, and vanish, at rest."""
    for Re_D in [0, 1e-10]:
        Cd = Cd_cylinder(Re_D)
        assert np.isfinite(Cd)
        assert Cd * Re_D**2 == pytest.approx(0, abs=1e-6)


def test_Cf_flat_plate_methods():
    """
    At a Reynolds number of 1e6. Blasius' solution, and the turbulent and mixed formulas: Cengel & Cimbala,
    "Fluid Mechanics", Table 10-4. Schlichting, "Boundary Layer Theory", 7th Ed., p. 644: 0.02666 * Re^-0.139.
    """
    for method, Cf in {
        "blasius": 0.001328,
        "turbulent": 0.004669,
        "hybrid-cengel": 0.002927,
        "hybrid-schlichting": 0.003907,
    }.items():
        assert Cf_flat_plate(1e6, method=method) == pytest.approx(Cf, rel=1e-3)
        assert Cf_flat_plate(-1e6, method=method) == pytest.approx(Cf, rel=1e-3)

    with pytest.raises(ValueError, match="hybrid-cengel"):
        Cf_flat_plate(1e6, method="laminar")  # ty: ignore[invalid-argument-type]  # Not a method, on purpose


def test_Cf_flat_plate_falls_with_reynolds_number():
    """The default model is convex on logarithmic scales, as it says, without the rise at transition."""
    Cf = Cf_flat_plate(np.geomspace(1e3, 1e9, 50))
    assert np.all(np.diff(Cf) < 0)
    assert np.all(np.diff(np.log(Cf), n=2) > -1e-9)


@pytest.mark.parametrize("Re_D", [1e5, 3e5, 1e6])
@pytest.mark.parametrize("mach, Cd", [(1.0, 2.1), (1.49, 1.50), (2.9, 1.34)])
def test_Cd_cylinder_supersonic(Re_D, mach, Cd):
    """
    Gowen & Perkins, "Drag of Circular Cylinders for a Wide Range of Reynolds Numbers and Mach
    Numbers", NACA TN 2960, 1953: no effect of the Reynolds number at supersonic speeds, for Re_D
    from 1e5 to 1e6. The drag crisis of subsonic flow used to stay, which gave 0.3.
    """
    assert Cd_cylinder(Re_D, mach=mach) == pytest.approx(Cd, rel=0.1)


def test_Cd_cylinder_drag_crisis_stays_at_low_mach():
    """Same source: from about 1.2 to about 0.3, below Mach 0.4."""
    for mach in [0.0, 0.3]:
        assert Cd_cylinder(1e5, mach=mach) == pytest.approx(1.2, rel=0.1)
        assert Cd_cylinder(5e5, mach=mach) == pytest.approx(0.3, rel=0.1)
    assert Cd_cylinder(1e6, mach=0.3) == pytest.approx(
        Cd_cylinder(1e6) * Cd_cylinder(1e4, mach=0.3) / Cd_cylinder(1e4), rel=0.01
    )


def test_Cl_flat_plate():
    """Thin-airfoil theory. Only the deprecated `Re_c` gives a warning, which points at the caller."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert viscous.Cl_flat_plate(alpha_deg=5) == pytest.approx(
            2 * np.pi * np.radians(5)
        )
    with pytest.warns(DeprecationWarning, match="Re_c") as record:
        viscous.Cl_flat_plate(alpha_deg=5, Re_c=1e6)
    assert record[0].filename == __file__


@pytest.mark.parametrize("Re_L", [1e6, 1e7, 1e8, 1e9])
def test_Cf_flat_plate_against_prandtl_schlichting(Re_L):
    """
    Prandtl & Schlichting's formula for turbulent flow, 0.455 / log10(Re)^2.58 (Schlichting,
    "Boundary Layer Theory", 7th Ed., Eq. 21.16), less 1700 / Re for the laminar run (Eq. 21.16a).
    The default model used to be 9% too high at Re = 1e9.
    """
    expected = 0.455 / np.log10(Re_L) ** 2.58 - 1700 / Re_L
    assert Cf_flat_plate(Re_L) == pytest.approx(
        expected, rel=0.06 if Re_L > 1e6 else 0.5
    )


def test_Cf_flat_plate_hybrids_tend_to_their_branches():
    """Far from the transition, the hybrid models agree with the models that they blend."""
    hybrids: list[
        tuple[
            Literal["hybrid-sharpe-convex", "hybrid-sharpe-nonconvex"],
            Literal["hybrid-schlichting", "hybrid-cengel"],
        ]
    ] = [
        ("hybrid-sharpe-convex", "hybrid-schlichting"),
        ("hybrid-sharpe-nonconvex", "hybrid-cengel"),
    ]
    for method, turbulent in hybrids:
        assert Cf_flat_plate(1e3, method=method) == pytest.approx(
            Cf_flat_plate(1e3, method="blasius"), rel=1e-3
        )
        assert Cf_flat_plate(1e9, method=method) == pytest.approx(
            Cf_flat_plate(1e9, method=turbulent), rel=3e-3
        )


def test_Cd_flat_plate_normal():
    """Hoerner, "Fluid Dynamic Drag": 1.98 for an infinite plate. The model uses 2.2, from LES."""
    assert viscous.Cd_flat_plate_normal() == pytest.approx(1.98, rel=0.12)


def test_fuselage_upsweep_drag_area():
    """Raymer, 5th Ed., Eq. 12.36: 3.83 u^2.5 A_max, e.g., with 0.2 radians and 10 m^2."""
    assert viscous.fuselage_upsweep_drag_area(0.2, 10) == pytest.approx(0.685, abs=1e-3)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(
    "airfoil, Cl, Cd",
    [("2412", 0.717, 0.00702), ("e216", 1.221, 0.00877), ("rae2822", 0.617, 0.0100)],
)
def test_deprecated_airfoil_fits_against_xfoil(airfoil, Cl, Cd):
    """XFoil 6.99, at 4 degrees, a Reynolds number of 1e6, Mach 0, and n_crit = 9."""
    Cl_fit = getattr(viscous, f"Cl_{airfoil}")
    Cd_fit = getattr(viscous, f"Cd_profile_{airfoil}")
    assert Cl_fit(alpha_deg=4.0, Re_c=1e6) == pytest.approx(Cl, rel=0.03)
    assert Cd_fit(alpha_deg=4.0, Re_c=1e6) == pytest.approx(Cd, rel=0.06)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_deprecated_fits_stay_the_same():
    """Values of version 4.3, in laminar and in turbulent flow."""
    for airfoil, alpha, Re, Cl, Cd in [
        ("2412", -3, 3e4, -0.123162, 0.0251517),
        ("2412", 9, 3e5, 1.178742, 0.0184246),
        ("e216", -3, 3e4, -0.233204, 0.0285072),
        ("e216", 9, 3e5, 1.534906, 0.0239065),
        ("rae2822", -3, 3e4, -0.213927, 0.0248686),
        ("rae2822", 9, 3e5, 1.042937, 0.0419786),
    ]:
        assert getattr(viscous, f"Cl_{airfoil}")(
            alpha_deg=alpha, Re_c=Re
        ) == pytest.approx(Cl, rel=1e-5)
        assert getattr(viscous, f"Cd_profile_{airfoil}")(
            alpha_deg=alpha, Re_c=Re
        ) == pytest.approx(Cd, rel=1e-5)
    assert viscous.Cd_wave_e216(0.3, 0.75) == pytest.approx(0.0452862, rel=1e-5)
    assert viscous.Cd_wave_rae2822(0.7, 0.78) == pytest.approx(0.0194933, rel=1e-5)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_deprecated_wave_drag_fits():
    """
    RAE 2822 in the wind tunnel (Cook et al., AGARD AR-138, 1979): at Mach 0.73 and CL = 0.75, the
    airfoil is just past the start of its drag rise, with some tens of counts of wave drag.
    """
    assert viscous.Cd_wave_rae2822(CL=0.75, mach=0.6) == 0
    assert 0.001 < viscous.Cd_wave_rae2822(CL=0.75, mach=0.73) < 0.005
    assert viscous.Cd_wave_rae2822(CL=0.75, mach=0.80) > 0.02

    # The thick, highly cambered Eppler 216 starts its drag rise earlier.
    assert viscous.Cd_wave_e216(CL=0.75, mach=0.6) == 0
    assert viscous.Cd_wave_e216(CL=0.75, mach=0.73) > 0.01

    # Simple sweep theory: at 30 degrees, Mach and CL normal to the wing count.
    cos = np.cosd(30)
    assert viscous.Cd_wave_rae2822(0.5, 0.9, sweep_deg=30) == pytest.approx(
        viscous.Cd_wave_rae2822(0.5 / cos**2, 0.9 * cos)
    )
