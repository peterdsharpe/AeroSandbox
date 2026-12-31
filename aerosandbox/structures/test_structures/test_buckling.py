from typing import Literal

import casadi as cas
import pytest

import aerosandbox.numpy as np
from aerosandbox.structures.buckling import (
    column_buckling_critical_load,
    plate_buckling_critical_load,
    thin_walled_tube_crippling_buckling_critical_load,
)

ColumnEnds = Literal[
    "pin-pin", "pin-clamp", "clamp-pin", "clamp-clamp", "clamp-free", "free-clamp"
]
PlateSides = Literal["clamp-clamp", "pin-pin", "pin-free", "free-pin", "free-free"]


def test_column_buckling():
    """
    Compare with Euler's formula, P = pi^2 * E * I / (K * L)^2. In theory, the effective length factor K is 1 for pinned
    ends, 1/2 for clamped ones, 2 for a free end, and 0.699 for one pinned and one clamped end (pi / x, with
    x = tan(x) = 4.4934). The recommended values for design are those of the AISC's "Steel Construction Manual".
    """
    E, I, L = 200e9, 1e-8, 2.0
    pinned = 4934.8  # [N]; = pi^2 * 2000 / 4
    cases: list[tuple[list[ColumnEnds], float, float]] = [
        (["pin-pin"], 1, 1.0),
        (["pin-clamp", "clamp-pin"], np.pi / 4.4934, 0.8),
        (["clamp-clamp"], 1 / 2, 0.65),
        (["clamp-free", "free-clamp"], 2, 2.1),
    ]
    for ends, K, K_recommended in cases:
        for boundary_condition_type in ends:
            theory = column_buckling_critical_load(
                E, I, L, boundary_condition_type, use_recommended_design_values=False
            )
            assert theory == pytest.approx(pinned / K**2, rel=3e-3)
            design = column_buckling_critical_load(E, I, L, boundary_condition_type)
            assert design == pytest.approx(pinned / K_recommended**2, rel=1e-4)

    with pytest.raises(ValueError, match="boundary_condition_type"):
        column_buckling_critical_load(E, I, L, "free-free")  # ty: ignore[invalid-argument-type]  # Not for columns, on purpose


def test_crippling_of_tubes():
    """
    An aluminum can: E = 70 GPa, with a radius of 33 mm and a wall of 0.1 mm. In theory, it buckles at a stress of
    E * t / r / sqrt(3 * (1 - nu^2)), which is 0.605 * E * t / r for nu = 0.3: 128.3 MPa, times the area of 20.73 mm^2.
    Raymer's value for design is 0.3 instead of 0.605.
    """
    can = (70e9, 1e-4, 0.033)  # The elastic modulus, the wall thickness and the radius
    theory = thin_walled_tube_crippling_buckling_critical_load(
        *can, use_recommended_design_values=False
    )
    assert theory == pytest.approx(128.3e6 * 20.73e-6, rel=1e-3)
    design = thin_walled_tube_crippling_buckling_critical_load(*can)
    assert design == pytest.approx(theory * 0.3 / 0.605)


def test_plate_buckling():
    """
    Compare with NACA TN 3781 ("Handbook of Structural Stability, Part I: Buckling of Flat Plates", Gerard and Becker,
    1957), Eq. 1 and Table 7: for E = 70 GPa, nu = 0.3, t = 2 mm, b = 200 mm, and simply supported sides, by hand,

        sigma_cr = 4.00 * pi^2 * 70e9 / (12 * (1 - 0.09)) * (0.002 / 0.2)^2 = 2.5307e7 Pa
        P_cr = sigma_cr * (0.2 * 0.002) = 1.0123e4 N

    For other sides, the coefficient is 6.98 (clamped) or 0.425 (one simply supported, one free) instead of 4.00. A
    previous version had the factor of pi^2 / (12 * (1 - nu^2)) twice, which gave results 9.5% too low.
    """
    plate = (1.0, 0.2, 0.002)  # The length, the width and the wall thickness
    coefficients: list[tuple[PlateSides, float]] = [
        ("pin-pin", 4.00),
        ("clamp-clamp", 6.98),
        ("pin-free", 0.425),
        ("free-pin", 0.425),
    ]
    for sides, coefficient in coefficients:
        load = plate_buckling_critical_load(
            *plate, 70e9, poissons_ratio=0.3, side_boundary_condition_type=sides
        )
        assert load == pytest.approx(10122.7 * coefficient / 4, rel=1e-4)

    # The default is clamped sides, and the Poisson's ratio of aluminum; and it takes CasADi's types
    load = plate_buckling_critical_load(*plate, cas.MX(70e9))
    assert float(cas.evalf(load)) == pytest.approx(
        10122.7 * 6.98 / 4 * (1 - 0.3**2) / (1 - 0.33**2), rel=1e-4
    )

    with pytest.raises(ValueError, match="side_boundary_condition_type"):
        plate_buckling_critical_load(*plate, 70e9, side_boundary_condition_type="clamp-pin")  # ty: ignore[invalid-argument-type]  # Not for plates, on purpose


def test_plate_buckling_free_free_is_a_wide_column():
    """
    With both sides free, a plate buckles as a column, so its load depends on the length. "free-free"
    used to give the load for one pinned and one free side: 1076 N for this plate.

    pi^2 * E * I / L^2, with I = b * t^3 / 12 = 1.3333e-10 m^4, gives 92.1 N.
    """

    def load(length):
        return plate_buckling_critical_load(
            length=length,
            width=0.2,
            wall_thickness=0.002,
            elastic_modulus=70e9,
            side_boundary_condition_type="free-free",
        )

    assert load(1) == pytest.approx(92.1, rel=1e-3)
    assert load(2) == pytest.approx(92.1 / 4, rel=1e-3)
