import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.structures import (
    BoxSection,
    CantileverBeam,
    IBeamSection,
    Material,
    SkinSection,
    TubeSection,
    laminate,
)

aluminum = Material(
    elastic_modulus=71e9,
    shear_modulus=27e9,
    density=2810,
    axial_strength=460e6,
    shear_strength=270e6,
    poissons_ratio=0.33,
)


def test_tube():
    """Compare with the exact formulas for a hollow circle."""
    section = TubeSection(diameter=0.1, wall_thickness=0.01, material=aluminum)
    I = np.pi / 64 * (0.11**4 - 0.09**4)
    assert section.area == pytest.approx(np.pi / 4 * (0.11**2 - 0.09**2))
    assert section.EI == pytest.approx(71e9 * I)
    assert section.GJ == pytest.approx(27e9 * 2 * I)

    stresses = section.get_stresses(
        bending_moment=300, chordwise_bending_moment=400, torque=700
    )
    assert stresses["axial"] == pytest.approx(500 * 0.055 / I)
    assert stresses["shear"] == pytest.approx(700 * 0.055 / (2 * I))


def test_box_and_I_beam():
    """
    Compare with the exact formulas for a hollow rectangle, and with Bredt's formula for torsion,
    J = 2 t (b h)^2 / (b + h) for a wall of thickness t. In shear, the largest stress in the web of an
    I-beam is V Q / (I t) (Hibbeler, "Mechanics of Materials", Section 7.2).
    """
    b, h, t = 0.1, 0.05, 1e-3
    dimensions = dict(
        width=b, height=h, cap_thickness=t, web_thickness=t, cap_material=aluminum
    )
    box = BoxSection(**dimensions)
    I = (b * h**3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12
    assert box.EI == pytest.approx(71e9 * I)
    assert box.EI_chordwise == pytest.approx(
        71e9 * (h * b**3 - (h - 2 * t) * (b - 2 * t) ** 3) / 12
    )
    assert box.area == pytest.approx(b * h - (b - 2 * t) * (h - 2 * t))
    assert box.mass_per_length == pytest.approx(2810 * box.area)
    b_mid, h_mid = b - t, h - t
    assert box.GJ == pytest.approx(
        27e9 * 2 * t * (b_mid * h_mid) ** 2 / (b_mid + h_mid)
    )
    stresses = box.get_stresses(bending_moment=1000, torque=100)
    assert stresses["cap_axial"] == pytest.approx(1000 * h / 2 / I)
    assert stresses["web_shear"] == pytest.approx(100 / (2 * b_mid * h_mid * t))

    beam = IBeamSection(**dimensions)
    I = (b * h**3 - (b - t) * (h - 2 * t) ** 3) / 12
    assert beam.EI == pytest.approx(71e9 * I)
    Q = b * t * (h - t) / 2 + t * (h / 2 - t) ** 2 / 2
    assert beam.get_stresses(shear=1000)["web_shear"] == pytest.approx(
        1000 * Q / (I * t)
    )
    assert beam.GJ < box.GJ / 100


def test_skin():
    """
    Compare a skin on a circle with the formulas for a tube, and a skin on an airfoil with the
    airfoil's own area and perimeter.
    """
    angles = np.linspace(0, 2 * np.pi, 401)
    circle = asb.Airfoil(
        name="circle",
        coordinates=np.stack([0.5 + 0.5 * np.cos(angles), 0.5 * np.sin(angles)], 1),
    )
    skin = SkinSection(circle, chord=0.1, skin_thickness=1e-3, material=aluminum)
    tube = TubeSection(diameter=0.1, wall_thickness=1e-3, material=aluminum)
    assert skin.area == pytest.approx(tube.area, rel=1e-3)
    assert skin.EI == pytest.approx(tube.EI, rel=3e-3)
    assert skin.EI_chordwise == pytest.approx(tube.EI, rel=3e-3)
    assert skin.GJ == pytest.approx(tube.GJ, rel=3e-3)

    airfoil = asb.Airfoil("naca2412")
    skin = SkinSection(airfoil, chord=2.0, skin_thickness=1e-3, material=aluminum)
    assert skin.area == pytest.approx(2.0 * airfoil.perimeter() * 1e-3, rel=5e-3)
    assert skin.enclosed_area == pytest.approx(4.0 * airfoil.area(), rel=5e-3)

    # A D-box, and that the material doesn't depend on where the axes are
    nose = SkinSection(
        airfoil, 2.0, skin_thickness=1e-3, material=aluminum, x_over_c_end=0.3
    )
    assert 0.2 * skin.GJ < nose.GJ < skin.GJ
    shifted = SkinSection(
        airfoil.translate(0, 0.5), 2.0, skin_thickness=1e-3, material=aluminum
    )
    assert shifted.EI == pytest.approx(skin.EI, rel=1e-3)


def test_laminate():
    """
    Compare with the published stiffnesses of a quasi-isotropic laminate of T300/5208, for which
    Tsai and Hahn, "Introduction to Composite Materials", 1980, give E = 69.7 GPa, G = 26.9 GPa and
    nu = 0.30, from E1 = 181, E2 = 10.3, G12 = 7.17 GPa and nu12 = 0.28.
    """
    ply = dict(E1=181e9, E2=10.3e9, G12=7.17e9, nu12=0.28)
    material = laminate(0.25, 0.5, allowable_strain=0.004, **ply)
    assert material.elastic_modulus == pytest.approx(69.7e9, rel=2e-3)
    assert material.transverse_modulus == pytest.approx(69.7e9, rel=2e-3)
    assert material.shear_modulus == pytest.approx(26.9e9, rel=2e-3)
    assert material.poissons_ratio == pytest.approx(0.296, abs=3e-3)

    # Plies in one direction only
    material = laminate(1, 0, allowable_strain=0.004, **ply)
    assert material.elastic_modulus == pytest.approx(181e9)
    assert material.transverse_modulus == pytest.approx(10.3e9)
    assert material.shear_modulus == pytest.approx(7.17e9)
    assert material.poissons_ratio == pytest.approx(0.28)

    with pytest.raises(ValueError, match="add up"):
        laminate(0.7, 0.5, allowable_strain=0.004)


def test_buckling_of_isotropic_material():
    """For an isotropic material, the buckling stresses are those of the classical formulas."""
    material = Material(
        elastic_modulus=70e9,
        shear_modulus=70e9 / 2 / 1.3,
        density=2700,
        axial_strength=1e9,
        shear_strength=1e9,
        poissons_ratio=0.3,
    )
    assert material._plate_buckling_modulus == pytest.approx(70e9)
    assert material._shell_buckling_modulus == pytest.approx(70e9)

    # Caps of a box: sigma = 4 pi^2 E / (12 (1 - nu^2)) (t / b)^2
    box = BoxSection(0.1, 0.05, 1e-3, 1e-3, material)
    critical_stress = 4 * np.pi**2 * 70e9 / (12 * 0.91) * (1e-3 / 0.1) ** 2
    moment = critical_stress * box.EI / 70e9 / 0.025
    indices = box.get_failure_indices(bending_moment=moment)
    assert indices["cap_buckling"] == pytest.approx(1)

    # A tube: sigma = 0.3 E t / r
    tube = TubeSection(0.1, 1e-3, material)
    moment = 0.3 * 70e9 * 1e-3 / 0.05 * tube.EI / 70e9 / 0.0505
    indices = tube.get_failure_indices(bending_moment=moment)
    assert indices["buckling"] == pytest.approx(1)


def test_size_spar_in_optimization():
    """
    Size the walls of a carbon tube, a box and a skin, with the weight of the spar itself. The
    optimum must be on a limit at the root, and gradients must be finite at the tip, which has no load.
    """
    y = np.linspace(0, 5, 20)
    material = laminate(0.6, 0.4, allowable_strain=0.004)

    def make_tube(t):
        return TubeSection(0.08 - 0.01 * y, t, material)

    def make_box(t):
        return BoxSection(0.08, 0.06, t, 1e-3, material)

    def make_skin(t):
        return SkinSection(asb.Airfoil("naca0012"), 0.6, t, material, panel_width=0.02)

    for make_section in [make_tube, make_box, make_skin]:
        opti = asb.Opti()
        t = opti.variable(
            init_guess=1e-3 * np.ones(20), lower_bound=0.3e-3, upper_bound=10e-3
        )
        section = make_section(t)
        beam = CantileverBeam(
            y=y,
            EI=section.EI,
            GJ=section.GJ,
            force_per_length=800,
            torque_per_length=20,
            mass_per_length=section.mass_per_length,
            load_factor=4,
        )
        indices = section.get_failure_indices(
            bending_moment=beam.bending_moment, torque=beam.torque, shear=beam.shear
        )
        opti.subject_to([index <= 1 for index in indices.values()])
        opti.minimize(np.trapezoid(section.mass_per_length, y))
        sol = opti.solve(verbose=False)
        root_indices = {k: np.array(sol(v))[0] for k, v in indices.items()}
        assert max(root_indices.values()) == pytest.approx(1, abs=1e-4)
        assert sol(t)[-1] == pytest.approx(0.3e-3, rel=1e-2)
