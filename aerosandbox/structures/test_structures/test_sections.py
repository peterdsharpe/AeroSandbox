import itertools
from typing import Literal, TypedDict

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


class CapsAndWebs(TypedDict):
    """The dimensions and the material of a box or an I-beam."""

    width: float
    height: float
    cap_thickness: float
    web_thickness: float
    cap_material: Material


def get_worst_cases(section, **loads):
    """The failure index of the worst case, for each way to fail."""
    return {
        k: np.max(v, axis=-1) for k, v in section.get_failure_indices(**loads).items()
    }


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
    indices = get_worst_cases(section, bending_moment=300, torque=700)
    assert indices["axial_strength"] == pytest.approx(300 * 0.055 / I / 460e6)
    assert indices["shear_strength"] == pytest.approx(stresses["shear"] / 270e6)
    # Weaker in compression: a symmetric tube's largest compression is its largest tension
    weak = TubeSection(diameter=0.1, wall_thickness=0.01, material=Material(71e9, 27e9, 2810, 460e6, 270e6, compressive_strength=230e6))
    assert get_worst_cases(weak, bending_moment=300)["axial_strength"] == pytest.approx(300 * 0.055 / I / 230e6)

    # The spar of an insect, 0.2 mm across, at 1.7 MPa: its stress was 1.4 times as large, from a fixed floor of 1e-6 N m
    section = TubeSection(diameter=2e-4, wall_thickness=2e-5, material=aluminum)
    I = np.pi / 64 * (2.2e-4**4 - 1.8e-4**4)
    assert section.get_stresses(bending_moment=1e-6)["axial"] == pytest.approx(1e-6 * 1.1e-4 / I)

    # In single precision, the same floor, a strain of 2^-26: 1 kPa without load (with float32's own precision, 24 MPa)
    torch = pytest.importorskip("torch")
    floor = 2.0**-26 * 71e9
    for moment in (0.0, 1e-9, 1e-6):
        stress = section.get_stresses(bending_moment=torch.tensor(moment))["axial"]
        assert stress.dtype == torch.float32
        assert float(stress) == pytest.approx(((moment * 1.1e-4 / I) ** 2 + floor**2) ** 0.5, rel=1e-5)


def test_box_and_I_beam():
    """
    Compare with the exact formulas for a hollow rectangle, and with Bredt's formula for torsion,
    J = 2 t (b h)^2 / (b + h) for a wall of thickness t. In shear, the largest stress in the web of an
    I-beam is V Q / (I t) (Hibbeler, "Mechanics of Materials", Section 7.2).
    """
    b, h, t = 0.1, 0.05, 1e-3
    dimensions = CapsAndWebs(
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
    thick_web: CapsAndWebs = {**dimensions, "web_thickness": 3 * t}
    beam = IBeamSection(**thick_web)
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
            # (Without bending, the tube's axial stress is its floor, a strain of 2^-26: 1 kPa)
            floor = 2.0**-26 * aluminum.elastic_modulus
            assert stresses[key] == pytest.approx(expected[key], rel=0.015, abs=1 + floor)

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

    # Plies of an isotropic material make an isotropic laminate, whatever the lay-up
    for fractions in [(1, 0), (0, 1), (0.25, 0.5), (0.1, 0.3)]:
        material = laminate(*fractions, allowable_strain=0.004, E1=70e9, E2=70e9, G12=70e9 / 2.6, nu12=0.3)
        assert material.elastic_modulus == pytest.approx(70e9) and material.transverse_modulus == pytest.approx(70e9)
        assert material.shear_modulus == pytest.approx(70e9 / 2.6) and material.poissons_ratio == pytest.approx(0.3)


def test_sheets_turned_at_a_grain():
    """
    An isotropic sheet keeps its moduli at every grain; an orthotropic one turned by 90 degrees swaps them; at 45
    degrees, Jones' Eq. 2.98: 1 / G = 2 (2 / E1 + 2 / E2 + 4 nu12 / E1 - 1 / G12) s^2 c^2 + (s^4 + c^4) / G12.
    """
    from aerosandbox.structures._built_up import _turned

    for grain in (0.0, 10.0, 30.0, 45.0, 60.0, 90.0, 135.0):
        m = _turned(isotropic, grain)
        assert m.elastic_modulus == pytest.approx(70e9) and m.transverse_modulus == pytest.approx(70e9)
        assert m.shear_modulus == pytest.approx(70e9 / 2.6) and m.poissons_ratio == pytest.approx(0.3)
    balsa = Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9, poissons_ratio=0.3, compressive_strength=10e6)
    m = _turned(balsa, 90.0)
    assert (m.elastic_modulus, m.transverse_modulus, m.shear_modulus) == pytest.approx((0.05e9, 3e9, 0.1e9))
    assert m.poissons_ratio == pytest.approx(0.3 * 0.05 / 3) and m.compressive_strength == 10e6
    shear = 1 / (2 * (2 / 3e9 + 2 / 0.05e9 + 4 * 0.3 / 3e9 - 1 / 0.1e9) / 4 + 0.5 / 0.1e9)
    assert _turned(balsa, 45.0).shear_modulus == pytest.approx(shear)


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
        cases: list[tuple[str, Literal["pin-pin", "pin-free"]]] = [
            ("compression", "pin-pin"),
            ("compression_with_free_side", "pin-free"),
        ]
        for key, sides in cases:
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
    indices = get_worst_cases(box, bending_moment=moment)
    assert indices["cap_buckling"] == pytest.approx(1)

    # Bending aft compresses a whole web
    moment = 4 * unit_stress / (h - 2 * t) ** 2 * box.EI_chordwise / 70e9 / (b / 2)
    indices = get_worst_cases(box, chordwise_bending_moment=moment)
    assert indices["web_buckling"] == pytest.approx(1)

    # A torque shears the caps, which are wider than the webs
    shear_stress = 5.35 * unit_stress / b**2
    torque = shear_stress * 2 * t * (b - t) * (h - t)
    indices = get_worst_cases(box, torque=torque)
    assert indices["cap_buckling"] == pytest.approx(1, rel=0.01)

    # A vertical force shears the web of an I-beam
    beam = IBeamSection(b, h, t, t, isotropic)
    force = 5.35 * unit_stress / (h - 2 * t) ** 2
    force /= beam.get_stresses(shear=1)["web_shear"]
    indices = get_worst_cases(beam, shear=force)
    assert indices["web_buckling"] == pytest.approx(1, rel=0.01)

    # Compression counts linearly, but shear and bending with their squares (NASA TN D-8257, Eqs. 23 and 28)
    twist = dict(torque=0.5 * torque)
    alone = get_worst_cases(box, **twist)["web_buckling"]
    indices = get_worst_cases(box, chordwise_bending_moment=0.5 * moment, **twist)
    assert indices["web_buckling"] == pytest.approx(0.5 + alone)
    assert get_worst_cases(box, torque=torque)["web_buckling"] == pytest.approx(
        4 * alone
    )

    # The skin of a cell buckles in shear as a plate as wide as the cell. Its webs are not checked for buckling: a
    # thinner one, which has more shear stress, leaves the skin's index as it is (it squared the ratio of thicknesses)
    for web_thickness in [None, t / 5]:
        skin = SkinSection(
            asb.Airfoil("naca0012"), 1, t, isotropic, x_over_c_end=0.3, web_thickness=web_thickness
        )
        shear_stress = 500 / (2 * skin.enclosed_area * t)
        assert skin.get_failure_indices(torque=500)["buckling"] == pytest.approx(
            [(shear_stress / (5.35 * unit_stress / 0.3**2)) ** 2], rel=0.01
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
        indices = get_worst_cases(tube, bending_moment=moment)
        assert indices["buckling"] == pytest.approx(1, rel=5e-3)

        stress = 0.67 * 70e9 / (3 * np.sqrt(2) * 0.91**0.75) * r_over_t**-1.5
        torque = stress / tube.get_stresses(torque=1)["shear"]
        indices = get_worst_cases(tube, torque=torque)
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
            init_guess=1e-3 * np.ones(20), lower=0.3e-3, upper=10e-3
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
        root_indices = {k: np.max(sol(v)[0]) for k, v in indices.items()}
        assert max(root_indices.values()) == pytest.approx(1, abs=1e-4)
        assert sol(t)[-1] == pytest.approx(0.3e-3, rel=1e-2)


def test_known_loads_give_one_case():
    """
    A load that is a plain number or a NumPy array gives one case, its magnitude, and one that can
    carry derivatives gives two, the load and its negative. The worst case is the same.
    """
    loads = dict(
        bending_moment=-300, shear=200, torque=-50, chordwise_bending_moment=100
    )
    sections = [
        TubeSection(0.1, 2e-3, aluminum),
        BoxSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        IBeamSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        SkinSection(asb.Airfoil("naca2412"), 0.5, 1e-3, aluminum, 0.1, 0.4, 2e-3),
    ]
    for section in sections:
        known = section.get_failure_indices(**loads)
        opti = asb.Opti()
        variables = {k: opti.variable(init_guess=v) for k, v in loads.items()}
        for some in [variables, loads | {"torque": variables["torque"]}]:
            indices = opti.initial()(section.get_failure_indices(**some))
            for name, cases in indices.items():
                assert np.max(cases) == pytest.approx(np.max(known[name]), rel=1e-12)

    # Torsion and shear add at one side of a tube: one case for each case of each of them
    def count(**loads):
        return np.shape(sections[0].get_failure_indices(**loads)["shear_strength"])[-1]

    assert count(torque=-50, shear=np.array(200.0)) == 1
    assert count(torque=variables["torque"], shear=variables["shear"]) == 2 * 2
    assert count(torque=variables["torque"], shear=200) == 2 * 1
    torch = pytest.importorskip("torch")
    assert count(torque=torch.tensor(-50.0), shear=torch.tensor(200.0)) == 2 * 2


def test_no_case_comes_twice():
    """
    No two cases of an index are the same function: a load that is a plain zero leaves out the cases that differ only in
    what it multiplies, and, in a square of the shear, the second sign of a shear that adds to it. Two equal rows made
    the spar of the guide "Laminates and load factors" take 84 iterations instead of 31.
    """
    sections = [
        TubeSection(0.1, 2e-3, aluminum),
        BoxSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        IBeamSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        SkinSection(asb.Airfoil("naca2412"), 0.5, 1e-3, aluminum, 0.1, 0.4, 2e-3),
    ]
    points = [300.0, 200, 50, 100], [-170.0, 130, -20, 60]
    names = ("bending_moment", "shear", "torque", "chordwise_bending_moment")
    opti = asb.Opti()
    variables = {k: opti.variable(init_guess=0.0) for k in names}

    def at(point, x):
        for k, v in zip(names, point):
            opti.set_initial(variables[k], v)
        return np.atleast_1d(opti.initial()(x))

    for section in sections:
        for is_variable in itertools.product([False, True], repeat=4):
            loads = {k: variables[k] if b else 0.0 for k, b in zip(names, is_variable)}
            indices = section.get_failure_indices(**loads)
            for name in indices:
                values = np.stack([at(point, indices[name]) for point in points])
                for i, j in itertools.combinations(range(values.shape[1]), 2):
                    assert not np.allclose(values[:, i], values[:, j], rtol=1e-12, atol=0), (section, name, loads, i, j)

    # The spar of that guide: the bending moment and the shear vary, without torsion
    box = sections[1]
    M, V, T = (variables[k] for k in names[:3])
    assert np.shape(box.get_failure_indices(M, V)["web_buckling"])[-1] == 1
    assert np.shape(box.get_failure_indices(M, V, T)["web_buckling"])[-1] == 2
    assert np.shape(box.get_failure_indices(M, V, torque=np.zeros(3))["web_buckling"])[-1] == 1


def test_tensor_loads_with_dimensions_of_numpy():
    """Loads of PyTorch work with the dimensions of a section as NumPy arrays, which PyTorch refuses in `ndarray + tensor`."""
    torch = pytest.importorskip("torch")
    loads = dict(
        bending_moment=np.array([300.0, -200, 0]),
        shear=np.array([200.0, 0, -100]),
        torque=np.array([-50.0, 20, 0]),
        chordwise_bending_moment=np.array([0.0, 100, -50]),
    )
    for section in [
        TubeSection(0.1, 2e-3 * np.ones(3), aluminum),
        BoxSection(0.1, 0.05, 2e-3, 1e-3 * np.ones(3), aluminum),
    ]:
        known = get_worst_cases(section, **loads)
        for key in loads:
            tensor = torch.tensor(loads[key], requires_grad=True)
            indices = get_worst_cases(section, **(loads | {key: tensor}))
            for name, index in indices.items():
                assert np.get_value(index) == pytest.approx(known[name], rel=1e-12)


def test_loads_of_pandas_with_variables():
    """Loads from pandas, such as columns of a table of load cases, together with loads that are variables."""
    pd = pytest.importorskip("pandas")
    moment, torque = np.array([300.0, -200, 0]), np.array([-50.0, 20, 0])
    for section in [
        TubeSection(0.1, 2e-3, aluminum),
        BoxSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
    ]:
        known = get_worst_cases(section, bending_moment=moment, torque=torque)
        opti = asb.Opti()
        for loads in [
            dict(bending_moment=pd.Series(moment), torque=opti.variable(torque)),
            dict(bending_moment=opti.variable(moment), torque=pd.Series(torque)),
        ]:
            indices = opti.initial()(get_worst_cases(section, **loads))
            for name, index in indices.items():
                assert index == pytest.approx(known[name], rel=1e-12)


def test_failure_indices_are_smooth_where_a_load_changes_sign():
    """
    Each case of a failure index is smooth where a load changes sign, and the worst case is the
    largest stress over the strength. A load and its opposite give the same cases.
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    skin = SkinSection(asb.Airfoil("naca2412"), 0.5, 1e-3, aluminum, 0.1, 0.4, 2e-3)
    sections = [
        TubeSection(0.1, 2e-3, aluminum),
        BoxSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        IBeamSection(0.1, 0.05, 2e-3, 1e-3, aluminum),
        skin,
    ]
    loads = dict(bending_moment=300, shear=200, torque=50, chordwise_bending_moment=100)
    for section in sections:
        indices = section.get_failure_indices(**loads)
        stresses = section.get_stresses(**loads)
        for stress in stresses.values():
            assert np.ndim(stress) == 0
        for key in loads:
            opposite = section.get_failure_indices(**(loads | {key: -loads[key]}))
            for name, cases in indices.items():
                assert np.shape(cases) == (len(cases),)
                assert sorted(opposite[name]) == pytest.approx(sorted(cases))

            def get_cases(x, key=key):
                return np.concatenate(
                    list(section.get_failure_indices(**(loads | {key: x})).values())
                )

            left, right = jacobian_of(get_cases, -1e-6), jacobian_of(get_cases, 1e-6)
            slope = np.max(get_cases(loads[key])) / loads[key]  # Of the cases' size
            assert left == pytest.approx(right, abs=1e-6 * slope)

    material = skin.material
    assert np.max(skin.get_failure_indices(**loads)["shear_strength"]) == (
        stresses["shear"] / material.shear_strength
    )


##### The section of a built-up wing from its members (`aerosandbox.structures._built_up`)

# Feather's root airfoil (Kulfan parameters), chord [m] and spar's x/c
_FEATHER_KULFAN = (
    np.array([0.06902734, 0.36013002, -0.19176369, 0.41187882, -0.03964196, 0.15223998, 0.13885759, 0.13366122]),
    np.array([-0.06902734, 0.37549227, -0.88174026, 1.49987148, -0.84241402, 0.18563885, 0.41006429, -0.21268086]),
    -0.1401579640946181,
    0.0008679640806596008,
)
_FEATHER_CHORD, _FEATHER_X_SPAR = 0.20987661344479835, 0.3185834766155563


def _feather_members(x_spar, skin=(80e6 / 0.037, 80e6), cap=(140e9, 5e9), web=(0.015 * 80e6 / 0.037, 80e6), t_skin=0.0254 / 64, layers=1):
    """A D-box (1/64 in), a web (1/32 in, its modulus along the span given) and 0.3 x 3 mm caps, as the FE reference's."""
    from aerosandbox.structures import _built_up as b

    material = lambda E, G: Material(E, G, 100, 1e9, 1e9)
    members = [
        b._Cover("D-box", t_skin, 100, material(*skin), (0.0, x_spar)),
        b._Web("web", x_spar, 0.0254 / 32, material(*web), 100, grain_deg=0.0),
    ]
    if cap is not None:
        members.append(b._Cap("cap", x_spar, layers * 0.3e-3, 3e-3, material(*cap), 1500))
    return members


@pytest.mark.parametrize(
    "case, reference",
    [  # A 2-D finite-element reference of the exact polygons: Saint-Venant warping and flexure (lane "structure", 2027-01-01)
        ("naca2412 cell", dict(EI=282004.08763995377, GJ=353237.718101547, x_sc=0.27438593389110205, mass=5.6346433440962596)),
        ("naca2412 D-box", dict(EI=117937.82380261688, GJ=118899.83189653058, x_sc=0.18707730260069302, mass=2.1131662435787306)),
        ("Feather, one material", dict(EI=56.84243657073847, GJ=52.47545158826957, x_sc=0.03706937330550271)),
        # Free to bend fore and aft, its sheets leaning with the camber, it bends as EI - EI_product^2 / EI_chordwise
        ("Feather", dict(EI=2.996160200340711, GJ=0.15868969559348325, x_sc=0.045351418140751464, EI_free=1.676077502258883)),
        # Carbon caps 1.2 mm thick: their own torsion is 7% of GJ (Saint-Venant's rectangle)
        ("Feather, 4 cap layers", dict(EI=3.7426201264583057, GJ=0.174257622750567, x_sc=0.05033886554938633, x_sc_tol=0.006)),
        # An optimizer's airfoil, whose lower side turns within 0.01 mm of the nose (8 points per piece gave GJ +3%)
        ("sharp nose", dict(EI=3.108402770333882, GJ=0.13993511100279055, x_sc=0.04732441089073777)),
    ],
)
def test_built_up_section_against_finite_elements(case, reference):
    from aerosandbox.structures import _built_up as b

    if case.startswith("naca2412"):
        airfoil = asb.KulfanAirfoil("naca2412")
        kulfan = (airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight, airfoil.TE_thickness)
        end = 0.98 if case.endswith("cell") else 0.3
        members = [b._Cover("skin", 1e-3, 2810, aluminum, (0.0, end)), b._Web("web", end, 1e-3, aluminum, 2810, 0.0)]
        chord = 1.0
    elif case.startswith("Feather,") and case.endswith("layers"):
        kulfan, chord, members = _FEATHER_KULFAN, _FEATHER_CHORD, _feather_members(_FEATHER_X_SPAR, layers=4)
    elif case == "Feather":
        kulfan, chord, members = _FEATHER_KULFAN, _FEATHER_CHORD, _feather_members(_FEATHER_X_SPAR)
    elif case == "sharp nose":
        kulfan = (
            np.array([0.14086420, 0.03391433, 0.60776953, -1.07921190, 1.83275049, -1.39651727, 0.84069132, -0.05400388]),
            np.array([0.00178262, 0.05509561, -0.10902105, 0.11067446, 0.72264757, -0.71718962, 0.56160600, 0.01700174]),
            *_FEATHER_KULFAN[2:],
        )
        chord, x_spar = _FEATHER_CHORD, 0.2692477750214038
        balsa = Material(80e6 / 0.037, 80e6, 96, 1e9, 1e9, transverse_modulus=0.015 * 80e6 / 0.037)
        members = [
            b._Cover("sealer", 4e-6, 1000, None, (0.0, x_spar)),
            b._Cover("D-box", 0.37677291638803123e-3, 96, balsa, (0.0, x_spar)),
            b._Cap("cap", x_spar, 0.3e-3, 3e-3, Material(140e9, 5e9, 1550, 1e9, 1e9), 1550),
            b._Web("web", x_spar, 0.6297390837245015e-3, balsa, 96),
        ]
    else:
        kulfan, chord = _FEATHER_KULFAN, _FEATHER_CHORD
        members = _feather_members(_FEATHER_X_SPAR, (71e9, 27e9), None, (71e9, 27e9))
    s = b._section(kulfan, chord, members)
    assert s["EI_level"] == pytest.approx(reference["EI"], rel=0.005)  # About the level axis
    assert s["EI"] == pytest.approx(s["EI_level"] - s["EI_product"] ** 2 / s["EI_chordwise_level"], rel=1e-12)
    if "EI_free" in reference:
        assert s["EI"] == pytest.approx(reference["EI_free"], rel=0.005)
    assert s["GJ"] == pytest.approx(reference["GJ"], rel=0.01)
    assert s["x_shear_center"] == pytest.approx(reference["x_sc"], abs=reference.get("x_sc_tol", 0.003) * chord)
    if "mass" in reference:
        assert s["mass_per_length"] == pytest.approx(reference["mass"], rel=0.002)


def test_built_up_section_shear_and_torque_against_finite_elements():
    """
    The naca2412 D-box of the finite-element reference above: its skins' shear stress along their mid-lines under a shear
    of 1 N up at the web (x/c 0.3) and a torque of 0.2 N m about it, nose up and nose down, and without it, at points of
    each skin; as the margins read it (the buckling row's stresses at any point), the torque taken about the shear center.
    The reference: Trefftz's flexure and Saint-Venant's warping on the exact polygons, one twist rate for the torque that
    the loads leave about the shear center (lane "sections", 2027-01-02). With the torque's flow of the wrong sign, the
    two signs of the torque swapped their stresses (5948 and 986 Pa at the upper nose).
    """
    import numpy as onp

    from aerosandbox.structures import _built_up as b

    reference = {  # [Pa] along the wall, aft on either side; of (V, T)
        ("upper", 0.02): (5947.9, -985.7, 2481.1), ("upper", 0.1): (4067.5, -2863.9, 601.8),
        ("upper", 0.2): (777.6, -6154.7, -2688.6), ("upper", 0.28): (-2099.0, -9031.8, -5565.4),
        ("lower", 0.02): (-5888.0, 1044.4, -2421.8), ("lower", 0.1): (-4004.2, 2927.5, -538.3),
        ("lower", 0.2): (-830.9, 6100.1, 2634.6), ("lower", 0.28): (2012.2, 8944.3, 5478.3),
    }  # fmt: skip
    airfoil = asb.KulfanAirfoil("naca2412")
    kulfan = (airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight, airfoil.TE_thickness)
    members = [b._Cover("skin", 1e-3, 2810, aluminum, (0.0, 0.3)), b._Web("web", 0.3, 1e-3, aluminum, 2810, 0.0)]
    s = b._section(kulfan, 1.0, members)
    section = s["section"]
    a, bb = (onp.asarray(v) for v in section._piece_ends)
    for side in ("upper", "lower"):
        row = next(r for r in s["margins"] if r["member"] == f"skin ({side})" and r["mode"] == "buckling")
        here = [q for q, (sd, _) in enumerate(section.pieces) if sd == side]
        for (side_, x), taus in reference.items():
            if side_ != side:
                continue
            q = next(i for i, p in enumerate(here) if a[p] <= x <= bb[p])
            theta = onp.zeros((len(here), 1))
            theta[q, 0] = onp.arccos(1 - 2 * (x - a[here[q]]) / (bb[here[q]] - a[here[q]]))
            _, _, shear, torque = row["at"](theta)
            for (V, T), tau in zip(((1.0, 0.2), (1.0, -0.2), (1.0, 0.0)), taus):
                T_sc = T - V * (0.3 - s["x_shear_center"])  # As `margins()` takes it (the line at the web)
                here_tau = V * float(onp.asarray(shear)[q, 0]) + T_sc * float(onp.asarray(torque)[q, 0])
                assert abs(here_tau) == pytest.approx(abs(tau), rel=0.03, abs=100), (side, x, V, T)


def test_built_up_section_is_cut_where_its_inset_crosses_itself():
    """
    At a thin tip (Feather's root airfoil at 91 mm, as the walls' tests' planform) a D-box of 0.7 mm is deeper than its
    nose's radius, so its inset would cross itself there, and its points' arcs turned negative (negative EA and shear
    flexibility, which made the walls' model indefinite). It is cut there, as the parts' faces are: no arc below 0, and
    EI, GJ and the shear center smooth in the thickness where the cut begins (at about 0.64 mm).
    """
    import numpy as onp

    from aerosandbox.structures import _built_up as b

    thicknesses = onp.linspace(0.55e-3, 0.75e-3, 21)
    values = []
    for t in thicknesses:
        s = b._section(_FEATHER_KULFAN, 0.0913, _feather_members(_FEATHER_X_SPAR, t_skin=t))
        section = s["section"]
        assert min(float(onp.min(onp.asarray(ds))) for _, _, ds, _, _, _ in section._layers) >= 0
        assert float(onp.min(onp.asarray(section._walls["ds"]))) >= 0
        values.append([s["EI"], s["GJ"], s["x_shear_center"]])
    values = onp.asarray(values, dtype=float)
    first, second = onp.diff(values, axis=0), onp.diff(values, 2, axis=0)
    assert onp.all(onp.abs(second) <= 0.2 * onp.max(onp.abs(first), axis=0))  # (No kink: a kink's is as large as a step)


def test_built_up_section_derivatives():
    """Exact derivatives by the spar's place, the skin's thickness and the chord, against central differences."""
    from aerosandbox.numpy._dispatch import jacobian_of
    from aerosandbox.structures import _built_up as b

    def get(x):
        s = b._section(_FEATHER_KULFAN, x[2], _feather_members(x[0], t_skin=x[1]))
        return np.stack([s[k] for k in ("EI", "GJ", "x_shear_center", "mass_per_length", "EI_chordwise")])

    x = np.array([_FEATHER_X_SPAR, 0.0254 / 64, _FEATHER_CHORD])
    exact = jacobian_of(get, x)
    for k in range(3):
        h = 1e-6 * x[k]
        step = np.eye(3)[k] * h
        central = (get(x + step) - get(x - step)) / (2 * h)
        assert np.all(np.abs(exact[:, k] - central) <= 1e-5 * np.abs(central) + 1e-9 * np.abs(get(x)) / x[k])


def test_built_up_section_in_optimization():
    """Unknowns of an `Opti` give the numbers' results, and the choices of the places are held."""
    from aerosandbox.structures import _built_up as b

    opti = asb.Opti()
    x_spar = opti.variable(init_guess=_FEATHER_X_SPAR)
    chord = opti.variable(init_guess=_FEATHER_CHORD * np.array([1.0, 0.7, 0.4]))
    s = b._section(_FEATHER_KULFAN, chord, _feather_members(x_spar))
    numbers = b._section(_FEATHER_KULFAN, _FEATHER_CHORD * np.array([1.0, 0.7, 0.4]), _feather_members(_FEATHER_X_SPAR))
    for key in ("EI", "GJ", "x_shear_center", "mass_per_length"):
        assert opti.value(s[key], opti.initial()) == pytest.approx(numbers[key], rel=1e-12)


def test_built_up_section_margins_by_hand():
    """
    The modes against the textbooks, on an aluminum I-beam in a NACA 0012 (no skins), a closed skin, and a panel:
    beam theory at the caps' outer fibers, the web's shear flow at mid-height (V Q / I), Hetenyi's 2 sqrt(k EI), Bredt's
    T / (2 A) and a square plate's 4 pi^2 D / (b^2 t).
    """
    from aerosandbox.structures import _built_up as b

    airfoil = asb.KulfanAirfoil("naca0012")
    kulfan = (airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight, airfoil.TE_thickness)
    chord, h_cap, w_cap, t_web = 0.3, 2e-3, 20e-3, 1e-3
    members = [b._Cap("cap", 0.3, h_cap, w_cap, aluminum, 2810), b._Web("web", 0.3, t_web, aluminum, 2810, grain_deg=0.0)]
    s = b._BuiltUp(b._Surface(*kulfan), chord, members)
    r = b._results(s)
    rows = {(row["member"], row["mode"]): row for row in r["margins"]}
    cap = s._caps[id(members[0]), "upper"]
    web = s._webs[0]
    # Beam theory: positive bending compresses the upper cap's outer fiber, E M (z - z_na) / EI, at its corners
    outer = float(cap["Z"] + h_cap / 2)
    assert float(np.min(rows["cap (upper)", "strength"]["stress"])) == pytest.approx(-71e9 * (outer - float(s.z_na)) / float(s.EI), rel=1e-3)
    # Shear flow at the web's mid-height: V / I times the first moment of the cap and the web's upper half, E-weighted
    h = float(web["h"])
    Q = float(cap["A"]) * (float(cap["Z"]) - float(s.z_na)) + t_web * (h / 2) ** 2 / 2
    assert abs(float(rows["web", "shear strength"]["shear"])) * t_web == pytest.approx(71e9 * Q / float(s.EI), rel=1e-6)
    # Hetenyi: the cap on the web as an elastic foundation, k = E t / (h / 2)
    k = 71e9 * t_web / (h / 2)
    assert float(rows["cap (upper)", "buckling on the web"]["critical"]) == pytest.approx(2 * (k * 71e9 * w_cap * h_cap**3 / 12) ** 0.5, rel=1e-9)
    # Bredt: a closed skin of 1 mm, its shear flow per unit torque 1 / (2 A) of the area its mid-line encloses; and the
    # wall's own (Saint-Venant) torsion, G t per GJ, on both faces: 73,464 Pa per N m on one (70,436 + 3,028), 67,408 on the other
    t = 1e-3
    s = b._BuiltUp(b._Surface(*kulfan), chord, [b._Cover("skin", t, 2810, aluminum, (0.0, 1.0))])
    row = next(row for row in b._results(s)["margins"] if row["member"] == "skin (upper)" and row["mode"] == "shear strength")
    x = np.cos(np.linspace(np.pi, 0, 2001)) / 2 + 0.5
    enclosed = np.trapezoid(airfoil.local_thickness(x), x) * chord**2 - t * 2.04 * chord / 2  # Less half the wall, about
    faces, own = np.abs(np.asarray(row["torque"])), 27e9 * t / float(s.GJ)
    assert np.max(faces) == pytest.approx(1 / (2 * enclosed * t) + own, rel=0.01)
    assert np.min(faces) == pytest.approx(1 / (2 * enclosed * t) - own, rel=0.01)
    # A square panel between ribs, in compression along the span: 4 pi^2 D / (b^2 t)
    s.pitch = 0.1
    isotropic = Material(71e9, 71e9 / (2 * 1.33), 2810, 460e6, 270e6, poissons_ratio=0.33)
    compression, _ = s._panel(isotropic, 0.1, 1e-3)
    D = 71e9 * 1e-3**3 / (12 * (1 - 0.33**2))
    assert float(compression) == pytest.approx(4 * np.pi**2 * D / (0.1**2 * 1e-3), rel=1e-9)


def test_built_up_section_covers_are_read_where_their_strain_is_largest():
    """
    Feather's root: free to bend fore and aft, its neutral axis tilts, and the D-box's largest compression lies on the
    upper side near x/c 0.11, 2.7 times that at its crest (where it was read): each point of a cover has its rows. Films
    have none: their tension is not modeled.
    """
    from aerosandbox.structures import _built_up as b

    def upper_strength(n_points):
        r = b._section(_FEATHER_KULFAN, _FEATHER_CHORD, _feather_members(_FEATHER_X_SPAR), n_points=n_points)
        return next(row for row in r["margins"] if row["member"] == "D-box (upper)" and row["mode"] == "strength")["stress"]

    stress, fine = upper_strength(8), upper_strength(64)
    assert np.min(stress) == pytest.approx(np.min(fine), rel=0.01)
    s = b._BuiltUp(b._Surface(*_FEATHER_KULFAN), _FEATHER_CHORD, _feather_members(_FEATHER_X_SPAR))
    # Its ends and where it runs parallel to the neutral axis: the extremes of 20,001 points along its mid-line
    (a, b_), upper = s._piece_ends, [p for p, (side, _) in enumerate(s.pieces) if side == "upper" and s.mask[0, p]]
    x = np.concatenate([np.linspace(max(a[p], 1e-14), b_[p], 20001) for p in upper])
    z, dz, _ = s.surface.at(x[None, :], np.array([True]))
    r_ = np.sqrt(1 + dz[0] ** 2)
    d = float(s.depth[0][upper[0]])
    det = s.EI * s.EI_chordwise - s.EI_product**2
    dense = 80e6 / 0.037 * (s.EI_product * (_FEATHER_CHORD * x + d * dz[0] / r_ - s.x_na) - s.EI_chordwise * (_FEATHER_CHORD * z[0] - d / r_ - s.z_na)) / det
    assert np.min(stress) == pytest.approx(np.min(dense), rel=1e-6) and np.max(stress) == pytest.approx(np.max(dense), rel=2e-5)  # (The nose's point at 1e-12)
    X, Z = s._layers[0][0], s._layers[0][1]
    upper = [p for p, (side, _) in enumerate(s.pieces) if side == "upper" and s.mask[0, p]]
    crest = np.unravel_index(np.argmax(Z[upper, :]), Z[upper, :].shape)
    Xc, Zc = X[upper, :][crest], Z[upper, :][crest]
    det = s.EI * s.EI_chordwise - s.EI_product**2
    at_crest = 80e6 / 0.037 * (s.EI_product * (Xc - s.x_na) - s.EI_chordwise * (Zc - s.z_na)) / det
    assert np.min(stress) / at_crest > 2.5
    # Buckling: its compression over its critical stress, which grows with the local curvature, is largest where 20,001
    # points have it, on each side and for each sign of the bending moment; under shear and torque too, its index (the
    # shear peaking elsewhere), against the same points with their own shear
    r = b._results(s)
    material = Material(80e6 / 0.037, 80e6, 100, 1e9, 1e9)
    mean = np.sqrt(material.elastic_modulus * material.transverse_modulus)
    for side in ("upper", "lower"):
        row = next(row for row in r["margins"] if row["member"] == f"D-box ({side})" and row["mode"] == "buckling")
        here = [p for p, (sd, _) in enumerate(s.pieces) if sd == side and s.mask[0, p]]
        width = float(np.sum(s._layers[0][2][here, :]))
        sigma = float(s._panel(material, width, 0.0254 / 64)[0])
        A, B = mean * width**2 / (4 * np.pi**2), 0.3 * 0.0254 / 64 * mean / np.sqrt(3)
        x = np.concatenate([np.linspace(max(a[p], 1e-14), b_[p], 20001) for p in here])
        z, dz, ddz = s.surface.at(x[None, :], np.array([side == "upper"]))
        sign, r_ = (1.0 if side == "upper" else -1.0), np.sqrt(1 + dz[0] ** 2)
        d = float(s.depth[0][here[0]])
        X, Z = _FEATHER_CHORD * x + d * sign * dz[0] / r_, _FEATHER_CHORD * z[0] - d * sign / r_
        compression = -80e6 / 0.037 * (s.EI_product * (X - s.x_na) - s.EI_chordwise * (Z - s.z_na)) / det
        k = ddz[0] / r_**3 / _FEATHER_CHORD
        dense = compression / (sigma + A * B * k**2 / (A * np.abs(k) + B))
        scale = 1e-4 * np.max(np.abs(dense))  # (Two steps from starts a quarter of the piece apart)
        assert np.max(b._buckled(row, 1.0, 0.0, 0.0)) == pytest.approx(np.max(dense), abs=scale)
        assert np.max(b._buckled(row, -1.0, 0.0, 0.0)) == pytest.approx(-np.min(dense), abs=scale)
        theta = np.linspace(0, np.pi, 20001) + np.asarray(row["zero"])
        compression, critical, shear, torque = row["at"](theta)
        for M, V, T in ((1.0, 40.0, 0.0), (1.0, -40.0, 0.5), (-1.0, 40.0, -0.5)):
            index = M * compression / critical + ((V * shear + T * torque) / row["shear_critical"]) ** 2
            assert np.max(b._buckled(row, M, V, T)) == pytest.approx(np.max(index), rel=1e-2)  # (The bar: 1% at most below)
    mylar = Material(4e9, 4e9 / 2.6, 1390, 1e8, 5e7)
    members = [*_feather_members(_FEATHER_X_SPAR), b._Cover("film", 7.5e-6, 1390, mylar, (_FEATHER_X_SPAR, 1.0), film=True)]
    rows = b._section(_FEATHER_KULFAN, _FEATHER_CHORD, members)["margins"]
    assert not [row for row in rows if row["member"].startswith("film")]
