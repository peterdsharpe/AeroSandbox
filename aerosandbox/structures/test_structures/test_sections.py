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
from aerosandbox.structures.buckling import plate_buckling_critical_load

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
    indices = section.get_failure_indices(bending_moment=300, torque=700)
    assert indices["axial_strength"] == pytest.approx(300 * 0.055 / I / 460e6)
    assert indices["shear_strength"] == pytest.approx(stresses["shear"] / 270e6)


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
    aft = box.get_stresses(chordwise_bending_moment=1000)
    assert aft["cap_axial"] == pytest.approx(1000 * b / 2 / (box.EI_chordwise / 71e9))
    assert aft["web_axial"] == pytest.approx(aft["cap_axial"])

    beam = IBeamSection(**dimensions)
    I = (b * h**3 - (b - t) * (h - 2 * t) ** 3) / 12
    assert beam.EI == pytest.approx(71e9 * I)
    Q = b * t * (h - t) / 2 + t * (h / 2 - t) ** 2 / 2
    assert beam.get_stresses(shear=1000)["web_shear"] == pytest.approx(
        1000 * Q / (I * t)
    )
    assert beam.GJ < box.GJ / 100

    # In torsion, the thickest wall of an open section has the largest shear stress, T t / J (Section 5.6)
    beam = IBeamSection(**dimensions | dict(web_thickness=3 * t))
    J = (2 * b * t**3 + (h - 2 * t) * (3 * t) ** 3) / 3
    assert beam.GJ == pytest.approx(27e9 * J)
    stresses = beam.get_stresses(torque=1)
    assert stresses["web_shear"] == pytest.approx(3 * t / J)
    assert stresses["cap_shear"] == pytest.approx(t / J)
    assert beam.get_stresses(chordwise_bending_moment=1)["web_axial"] == 0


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
    for load in ["bending_moment", "chordwise_bending_moment", "torque"]:
        stresses, expected = [x.get_stresses(**{load: 100}) for x in (skin, tube)]
        for key in ["axial", "shear"]:
            assert stresses[key] == pytest.approx(expected[key], rel=0.015, abs=1)

    airfoil = asb.Airfoil("naca2412")
    skin = SkinSection(airfoil, chord=2.0, skin_thickness=1e-3, material=aluminum)
    assert skin.area == pytest.approx(2.0 * airfoil.perimeter() * 1e-3, rel=5e-3)
    assert skin.enclosed_area == pytest.approx(4.0 * airfoil.area(), rel=5e-3)

    # A D-box, and that the material doesn't depend on where the axes are
    nose = SkinSection(
        airfoil, 2.0, skin_thickness=1e-3, material=aluminum, x_over_c_end=0.3
    )
    assert 0.2 * skin.GJ < nose.GJ < skin.GJ
    for start, end in [(-0.1, 1), (0, 1.1), (0.5, 0.5)]:
        with pytest.raises(ValueError, match="between 0 and 1"):
            SkinSection(
                *(airfoil, 2.0, 1e-3, aluminum), x_over_c_start=start, x_over_c_end=end
            )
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
    assert material.axial_strength == pytest.approx(181e9 * 0.004)

    with pytest.raises(ValueError, match="add up"):
        laminate(0.7, 0.5, allowable_strain=0.004)


isotropic = Material(
    elastic_modulus=70e9,
    shear_modulus=70e9 / 2 / 1.3,
    density=2700,
    axial_strength=1e9,
    shear_strength=1e9,
    poissons_ratio=0.3,
)


def compute_buckling_stress_by_ritz(material, thickness, width, load):
    """
    Compute the stress at which a long plate with simply supported sides buckles, by the Ritz method.

    The shape is the real part of exp(i k x) * sum(c_m * sin(m pi y / width)), with the best k.
    """
    nu_squared = material._poissons_ratio_squared
    D11, D22 = [
        E * thickness**3 / 12 / (1 - nu_squared)
        for E in (material.elastic_modulus, material.transverse_modulus)
    ]
    D3 = material.poissons_ratio * D22 + 2 * material.shear_modulus * thickness**3 / 12
    m = np.arange(1, 13) * np.pi / width
    y = (np.arange(400) + 0.5) / 400 * width
    sines, cosines = np.sin(np.outer(y, m)), np.cos(np.outer(y, m)) * m

    def get_critical_stress(k):
        stiffness = np.diag(D11 * k**4 + 2 * D3 * k**2 * m**2 + D22 * m**4) / 2
        if load == "shear":
            product = sines.T @ cosines / 400
            work = 1j * k * (product - product.T)
        else:  # Bending: the stress varies from 1 to -1 across the width
            work = k**2 * (sines * (1 - 2 * y / width)[:, None]).T @ sines / 400
        return 1 / np.max(np.linalg.eigvals(np.linalg.solve(stiffness, work)).real)

    return (
        min(get_critical_stress(k) for k in np.geomspace(1, 12, 120) / width)
        / thickness
    )


@pytest.mark.parametrize("fractions", [None, (0, 1), (0.6, 0.4), (0.8, 0.2), (1, 0)])
def test_plate_buckling(fractions):
    """
    Compare the buckling stresses of long plates, isotropic or laminates, with a Ritz solution, and for
    an isotropic one also with `plate_buckling_critical_load()`.
    """
    material = (
        isotropic if fractions is None else laminate(*fractions, allowable_strain=0.004)
    )
    t, width = 1e-3, 0.05
    stresses = material._get_plate_buckling_stresses(width=width, thickness=t)
    for load, tolerance in [("shear", 0.015), ("bending", 0.06)]:
        ritz = compute_buckling_stress_by_ritz(material, t, width, load)
        assert stresses[load] == pytest.approx(ritz, rel=tolerance)

    if fractions is None:
        for key, sides in [
            ("compression", "pin-pin"),
            ("compression_with_free_side", "pin-free"),
        ]:
            load = plate_buckling_critical_load(
                1.0, width, t, 70e9, 0.3, side_boundary_condition_type=sides
            )
            assert stresses[key] == pytest.approx(load / (width * t), rel=3e-3)


def test_buckling_of_sections():
    """
    Under the moment that brings a wall to its buckling stress, the index is 1. All walls are isotropic,
    with sigma = 4 pi^2 E / (12 (1 - nu^2)) (t / b)^2 in compression, and 5.35 instead of 4 in shear.
    """
    b, h, t = 0.1, 0.05, 1e-3
    box = BoxSection(b, h, t, t, isotropic)
    unit_stress = np.pi**2 * 70e9 / (12 * 0.91) * t**2

    # Bending up buckles a cap
    moment = 4 * unit_stress / b**2 * box.EI / 70e9 / (h / 2)
    indices = box.get_failure_indices(bending_moment=moment)
    assert indices["cap_buckling"] == pytest.approx(1)

    # Bending aft compresses a whole web
    moment = 4 * unit_stress / (h - 2 * t) ** 2 * box.EI_chordwise / 70e9 / (b / 2)
    indices = box.get_failure_indices(chordwise_bending_moment=moment)
    assert indices["web_buckling"] == pytest.approx(1)

    # A torque shears the caps, which are wider than the webs
    shear_stress = 5.35 * unit_stress / b**2
    torque = shear_stress * 2 * t * (b - t) * (h - t)
    indices = box.get_failure_indices(torque=torque)
    assert indices["cap_buckling"] == pytest.approx(1, rel=0.01)

    # A vertical force shears the web of an I-beam
    beam = IBeamSection(b, h, t, t, isotropic)
    force = 5.35 * unit_stress / (h - 2 * t) ** 2
    force /= beam.get_stresses(shear=1)["web_shear"]
    indices = beam.get_failure_indices(shear=force)
    assert indices["web_buckling"] == pytest.approx(1, rel=0.01)

    # Compression counts linearly, but shear and bending with their squares (NASA TN D-8257, Eqs. 23 and 28)
    twist = dict(torque=0.5 * torque)
    alone = box.get_failure_indices(**twist)["web_buckling"]
    indices = box.get_failure_indices(chordwise_bending_moment=0.5 * moment, **twist)
    assert indices["web_buckling"] == pytest.approx(0.5 + alone)
    assert box.get_failure_indices(torque=torque)["web_buckling"] == pytest.approx(
        4 * alone
    )


def test_buckling_of_tubes():
    """
    For thick walls, the axial buckling stress is Raymer's 0.3 E t / r. For thin ones, it is the lower
    bound on test data in NASA SP-8007, Eqs. 4 and 5: 0.6 * gamma * E * t / r. In torsion, Eqs. 27 and 28 give
    0.67 * E / (3 sqrt(2) (1 - nu^2)^0.75) * (t / r)^1.5.
    """
    for r_over_t, gamma_term in [(50, 0.3), (1000, 0.605 * 0.224)]:
        r = 0.05
        t = r / r_over_t
        tube = TubeSection(2 * r, t, isotropic)
        stress = gamma_term * 70e9 / r_over_t
        moment = stress / tube.get_stresses(bending_moment=1)["axial"]
        indices = tube.get_failure_indices(bending_moment=moment)
        assert indices["buckling"] == pytest.approx(1, rel=5e-3)

        stress = 0.67 * 70e9 / (3 * np.sqrt(2) * 0.91**0.75) * r_over_t**-1.5
        torque = stress / tube.get_stresses(torque=1)["shear"]
        indices = tube.get_failure_indices(torque=torque)
        assert indices["buckling"] == pytest.approx(1, rel=1e-3)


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
