import functools
import warnings

import pytest
from scipy.spatial.transform import Rotation

import aerosandbox as asb
from aerosandbox import _data_format
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.structures import CantileverBeam
from aerosandbox.structures.aeroelasticity import _get_rotation_matrix

symmetric_airfoil = asb.Airfoil("naca0012")


def test_rotation_matrix():
    """
    By Cayley's formula, elements of the beam turn by 2 * arctan(angle / 2). This is always a pure rotation, also about
    all three axes at once.
    """
    vector = np.array([0.3, -0.5, 0.7])
    angle = np.linalg.norm(vector)
    expected = Rotation.from_rotvec(vector / angle * 2 * np.arctan(angle / 2))
    assert _get_rotation_matrix(vector) == pytest.approx(expected.as_matrix())


def make_wing(semispan, chord, sweep=0.0, x_over_c=0.0, airfoil=symmetric_airfoil):
    """Make a wing of constant chord, whose axis at `x_over_c` starts at the origin."""
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(sweep) - x_over_c * chord, y, 0],
                chord=chord,
                airfoil=airfoil,
            )
            for y in (0, semispan)
        ],
    )


@pytest.mark.parametrize(
    "load, sideways, shortening, bends_up",
    [(10, 0.81061, 0.55500, True), (2, 0.49346, 0.16064, False)],
)
def test_large_deflection(load, sideways, shortening, bends_up):
    """
    Hang a weight at the tip of a cantilever, without air loads. The published exact solution, by
    elliptic integrals, is in Table 1 of Mattiasson, "Numerical results from large deflection beam and
    frame problems analysed by means of elliptic integrals", International Journal for Numerical Methods
    in Engineering 17, 1981. For P L^2 / (EI) = 2, the tip moves sideways by 0.49346 L and inboard by
    0.16064 L; for 10, by 0.81061 L and 0.55500 L.

    One wing bends up, and the other one aft: at an angle of attack of 90 degrees, down is aft.
    """
    stiffness = dict(EI=1) if bends_up else dict(EI=1e6, EI_chordwise=1)
    aero = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[make_wing(1, 0.2, x_over_c=0.3)]),
        op_point=asb.OperatingPoint(velocity=1e-3, alpha_deg=0 if bends_up else 90),
        **stiffness,
        GJ=1 if bends_up else 1e6,
        axis_x_over_c=0.3,
        point_masses=[asb.MassProperties(mass=load, y_cg=1)],
        load_factor=-1 if bends_up else 1,  # So that the first weight pulls up
        g=1,
        min_strips_per_wing=24,
        chordwise_resolution=1,
    ).run()
    tip = aero["deformed_airplane"].wings[0].xsecs[-1].xyz_le
    aft, up = tip[0] + 0.3 * 0.2, aero["heave"][-1]
    assert (up if bends_up else aft) == pytest.approx(sideways, rel=1e-3)
    assert (aft if bends_up else up) == pytest.approx(0, abs=1e-5)
    assert 1 - tip[1] == pytest.approx(shortening, rel=2e-3)
    assert aero["twist_deg"][-1] == pytest.approx(0, abs=1e-4)
    moments = [aero[key][0] for key in ("bending_moment", "chordwise_bending_moment")][
        :: 1 if bends_up else -1
    ]
    assert moments == pytest.approx([load * (1 - shortening), 0], rel=2e-3, abs=1e-4)


def test_divergence_speed_and_twist_of_slender_wing():
    """
    For a uniform wing under strip theory, the dynamic pressure at divergence is (Bisplinghoff, Ashley
    and Halfman, "Aeroelasticity", 1955, Section 8-3)

        q_D = (pi / (2 L))^2 * GJ / (e c a)

    with the semispan L, the distance e c / c from the aerodynamic center to the elastic axis, and the
    lift slope per length c a = 2 pi c. Below it, at an angle of attack alpha, the tip twists by
    alpha * (1 / cos(pi / 2 * sqrt(q / q_D)) - 1). At an aspect ratio of 400, the vortex lattice is
    close to strip theory.
    """
    L, c, e, GJ = 200.0, 1.0, 0.15, 1e6
    q_D = (np.pi / (2 * L)) ** 2 * GJ / (e * c * 2 * np.pi * c)
    V_D = np.sqrt(2 * q_D / 1.225)

    def analyze(alpha, velocity):
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[make_wing(L, c, x_over_c=0.25 + e)]),
            op_point=asb.OperatingPoint(velocity=velocity, alpha_deg=alpha),
            EI=1e12,
            GJ=GJ,
            axis_x_over_c=0.25 + e,
            chordwise_resolution=2,
        )

    assert analyze(1, 1).get_divergence_speed() == pytest.approx(V_D, rel=0.01)

    twist = analyze(0.1, 0.7 * V_D).run()["twist_deg"][-1]
    assert twist == pytest.approx(0.1 * (1 / np.cos(np.pi / 2 * 0.7) - 1), rel=0.03)

    with pytest.raises(RuntimeError, match="diverges"):
        analyze(1, 1.05 * V_D).run()


def make_pazy_wing(alpha, velocity, **kwargs):
    """
    The Pazy wing, a benchmark for large deflections: a cantilever of 0.55 m with a chord of 0.1 m, a
    NACA 0018 airfoil, an aluminum spar and a plastic skin.

    The stiffnesses are those of the beam model by Riso and Cesnik, "Equivalent Beam Distributions of
    the Pazy Wing", University of Michigan, 2020 (from https://github.com/ngoiz/pazy-model, with skin).
    """
    y = 0.03825 * np.array([0, 1, 4, 5, 8, 9, 12, 13, 14, 14.375])
    GJ = [7.99, 7.99, 7.99, 7.10, 7.10, 7.11, 7.11, 7.76, 13.4, 19.1]
    EI = [5.24, 5.09, 4.93, 4.93, 4.93, 4.93, 4.94, 4.97, 5.15, 5.30]
    axis = 0.441
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[-axis * 0.1, y_i, 0], chord=0.1, airfoil=asb.Airfoil("naca0018")
            )
            for y_i in y
        ],
    )
    return asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=velocity, alpha_deg=alpha),
        EI=EI,
        GJ=GJ,
        EI_chordwise=3300,
        axis_x_over_c=axis,
        g=0,
        **{"chordwise_resolution": 4, **kwargs},
    )


@pytest.mark.parametrize(
    "alpha, velocity, measured, sharpy",
    [(5, 50, 0.1575, 0.1530), (7, 55, 0.2551, 0.2320)],
)
def test_pazy_wing_in_wind_tunnel(alpha, velocity, measured, sharpy):
    """
    Compare the tip deflection [m] of the Pazy wing, up to 46% of its span, with measurements in
    the Technion's wind tunnel, and with the nonlinear aeroelastic code SHARPy, with the same
    stiffnesses. Both are from https://github.com/ngoiz/pazy-aepw3-results (03_StaticAeroelastic).

    The measured wing bends 6 to 12% more, and 3 to 10% more than in SHARPy. With weights at its tip, the
    difference is about as large.

    The results along the wing have one value for each cross-section, as the inputs do.
    """
    analysis = make_pazy_wing(alpha, velocity)
    aero = analysis.run()
    assert aero["heave"][-1] == pytest.approx(sharpy, rel=0.03)
    assert aero["heave"][-1] == pytest.approx(measured, rel=0.12)

    wing = analysis.airplane.wings[0]
    for key in ["y", "heave", "twist_deg", "shear", "bending_moment", "torque"]:
        assert len(aero[key]) == len(wing.xsecs)
    assert aero["y"] == pytest.approx([xsec.xyz_le[1] for xsec in wing.xsecs])


def test_natural_frequencies():
    """
    Compare with the closed forms for a uniform cantilever: 3.516 sqrt(EI / m) / L^2 and
    22.03 sqrt(EI / m) / L^2 in bending, and pi / (2 L) sqrt(GJ / I) in torsion.
    """
    L, EI, GJ, m, I = 5.0, 1e5, 4e4, 8.0, 0.5
    _, frequencies = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[make_wing(L, 1, x_over_c=0.4)]),
        op_point=asb.OperatingPoint(velocity=20),
        EI=EI,
        GJ=GJ,
        axis_x_over_c=0.4,
        mass_per_length=m,
        pitch_inertia_per_length=I,
    )._make_flutter_model()
    exact = [
        3.516 * np.sqrt(EI / m) / L**2,
        np.pi / (2 * L) * np.sqrt(GJ / I),
        22.03 * np.sqrt(EI / m) / L**2,
    ]
    assert frequencies[:3] == pytest.approx(exact, rel=0.02)


def test_smooth_wing_gets_the_strips_it_asks_for():
    """
    A smooth wing, given by 3 cross-sections, is divided along its curve into as many strips as asked for (and at
    least its 4 pieces per section), and takes a stiffness for each cross-section given. Its shape is straight here,
    so it vibrates as the straight wing does.
    """

    def analysis(loft, resolution):
        wing = asb.Wing(
            symmetric=True,
            loft=loft,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=symmetric_airfoil)
                for y in (0, 2.5, 5)
            ],
        )
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[wing]),
            op_point=asb.OperatingPoint(velocity=20),
            EI=[1e5, 1e5, 1e5],
            GJ=4e4,
            axis_x_over_c=0.4,
            mass_per_length=8.0,
            pitch_inertia_per_length=0.5,
            min_strips_per_wing=resolution,
        )

    for resolution, strips in ((16, 16), (2, 8)):
        beam = analysis("smooth", resolution)._make_beam()
        assert beam.n == strips and beam.xsecs == [0, strips // 2, strips]
    smooth, straight = (analysis(loft, 16)._make_flutter_model()[1] for loft in ("smooth", "straight"))
    assert smooth[:3] == pytest.approx(straight[:3], rel=1e-9)

    # The options after `axis_x_over_c` are given by name only, with an error that names them
    airplane, op_point = asb.Airplane(wings=[make_wing(5, 1)]), asb.OperatingPoint(velocity=20)
    with pytest.raises(TypeError, match="give `EI_chordwise`, `mass_per_length`, .* by name"):
        asb.AeroelasticAnalysis(airplane, op_point, 1e5, 4e4, 0.4, None, 8.0)
    # The name of `min_strips_per_wing` until version 5, which means another thing in the other analyses
    kwargs = dict(EI=1e5, GJ=4e4, axis_x_over_c=0.4)
    with pytest.warns(DeprecationWarning, match="is now `min_strips_per_wing`"):
        old = asb.AeroelasticAnalysis(airplane, op_point, spanwise_resolution=2, **kwargs)
    assert old.min_strips_per_wing == 2
    assert old._make_beam().n == asb.AeroelasticAnalysis(airplane, op_point, min_strips_per_wing=2, **kwargs)._make_beam().n
    # The flexible wing by itself or its name, as everywhere, or by its index, as in 4.6
    main, tail = make_wing(5, 1), make_wing(1, 0.5).translate([3, 0, 0])
    tail.name = "Tail"
    tailed = asb.Airplane(wings=[tail, main], main_wing=main)
    for wing in (main, "Untitled", tailed.wings[1]):
        assert asb.AeroelasticAnalysis(tailed, op_point, wing=wing, **kwargs).wing == 1
    with pytest.raises(ValueError, match=r"`wing` must be one wing.*or by its index in `airplane.wings`.*\['Tail', 'Untitled'\]"):
        asb.AeroelasticAnalysis(tailed, op_point, wing="Wing", **kwargs)
    # Files and pickles of 4.6 store it by its old name
    text = _data_format.dumps(old, {}).replace('"min_strips_per_wing"', '"spanwise_resolution"')
    assert '"spanwise_resolution"' in text
    loaded, _ = _data_format.loads(text)
    assert loaded.min_strips_per_wing == 2 and "spanwise_resolution" not in vars(loaded)
    copy = type(old).__new__(type(old))
    copy.__setstate__({"spanwise_resolution" if k == "min_strips_per_wing" else k: v for k, v in vars(old).items()})
    assert copy.min_strips_per_wing == 2


@pytest.mark.parametrize("sweep", [0, 40])
def test_vibration_in_slow_air(sweep):
    """
    Air makes the first bending mode of a slender wing slower and damps it, and only the flow normal to the wing counts
    ("simple sweep theory"). So with the semichord b and the airspeed V, both times cos(sweep), a meter of the wing moves
    a mass of pi * rho * b^2 with it, and the damping force is pi * rho * V * b times its velocity: half of that in steady
    flow, since the wing vibrates too fast for the wake to matter (Theodorsen's function is 1/2).
    """
    L, EI, m, V = 50.0, 1e6, 2.0, 0.01
    wing = make_wing(L * np.cosd(sweep), 1, sweep, x_over_c=0.5)
    get_eigenvalues, _ = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=20),
        EI=EI,
        GJ=1e9,  # Hardly twists
        axis_x_over_c=0.5,
        mass_per_length=m,
        mass_x_over_c=0.5,
        chordwise_resolution=1,
    )._make_flutter_model()
    eigenvalues = get_eigenvalues(V)
    eigenvalue = min(eigenvalues[eigenvalues.imag > 1e-3], key=abs)

    b, V_normal = 0.5 * np.cosd(sweep), V * np.cosd(sweep)
    mass = m + np.pi * 1.225 * b**2
    assert eigenvalue.imag == pytest.approx(3.516 * np.sqrt(EI / mass) / L**2, rel=3e-3)
    damping = np.pi * 1.225 * V_normal * b
    assert -eigenvalue.real == pytest.approx(damping / (2 * mass), rel=0.02)


def test_flutter_of_goland_wing():
    """
    The wing of Goland, "The Flutter of a Uniform Cantilever Wing", Journal of Applied Mechanics 12(4),
    1945, with the usual data in SI units. The inertia in pitch, 8.64 kg m, is about the elastic axis.

    Published flutter speeds are 136 to 141 m/s with 2D aerodynamics, and 164 to 165 m/s with 3D ones
    (collected in Stoican et al., Romanian Journal of Technical Sciences: Applied Mechanics, 2026,
    Table 2). In 2D, it diverges at sqrt((pi / 2 L)^2 GJ / (e c a) * 2 / rho) = 252 m/s.
    """
    semispan, chord, axis = 6.096, 1.8288, 0.33
    analyze = functools.partial(
        asb.AeroelasticAnalysis,
        airplane=asb.Airplane(wings=[make_wing(semispan, chord, x_over_c=axis)]),
        op_point=asb.OperatingPoint(velocity=100),
        EI=9.77e6,
        GJ=0.987e6,
        axis_x_over_c=axis,
        mass_per_length=35.71,
        mass_x_over_c=axis + 0.1,
        pitch_inertia_per_length=8.64 - 35.71 * (0.1 * chord) ** 2,
        chordwise_resolution=2,
    )
    get_eigenvalues, _ = analyze()._make_flutter_model()

    def get_least_stable(velocity):
        eigenvalues = get_eigenvalues(velocity, is_2D=True)
        return eigenvalues[np.argmax(eigenvalues.real)]

    assert get_least_stable(136).real < 0
    assert get_least_stable(141).real > 0

    def diverges(velocity):
        eigenvalues = get_eigenvalues(velocity, is_2D=True)
        return np.any((np.abs(eigenvalues.imag) < 1e-6) & (eigenvalues.real > 1e-3))

    V_D = np.sqrt(
        (np.pi / (2 * semispan)) ** 2
        * 0.987e6
        / ((axis - 0.25) * chord * 2 * np.pi * chord)
        * 2
        / 1.225
    )
    assert not diverges(0.99 * V_D)
    assert diverges(1.01 * V_D)

    # In 3D, our result is 7% low, on the safe side. The number of strips hardly matters.
    speed = analyze(min_strips_per_wing=16).get_flutter_speed()
    assert speed == pytest.approx(0.93 * 164.5, rel=0.01)
    analyze = functools.partial(analyze, min_strips_per_wing=4)
    assert analyze().get_flutter_speed() == pytest.approx(speed, rel=0.04)

    # A small inertia in pitch raises it, but not without limit
    speeds = [
        analyze(pitch_inertia_per_length=x).get_flutter_speed() for x in (1e-2, 1e-4)
    ]
    assert speeds[0] == pytest.approx(speeds[1], rel=1e-2)


def test_flutter_of_pazy_wing():
    """
    Compare with the nonlinear code SHARPy, which has a 3D unsteady vortex lattice, for the wing at zero
    angle of attack: 65.0 m/s (https://github.com/ngoiz/pazy-aepw3-results, 05_StraightWingFlutter).
    There, too, are the frequencies in vacuum: 4.67, 30.7 and 43.4 Hz.

    The masses are those of the beam model in https://github.com/ngoiz/pazy-model, with a rod at the tip.
    The damping falls very slowly with speed for this wing, so its flutter speed is hard to predict.
    """
    analysis = make_pazy_wing(
        alpha=0,
        velocity=20,
        chordwise_resolution=2,
        mass_per_length=0.5407,
        mass_x_over_c=0.45,
        pitch_inertia_per_length=2.87e-4,
        point_masses=[
            asb.MassProperties(mass=0.0219, x_cg=0.0043, y_cg=0.5498, Iyy=1.22e-4),
            asb.MassProperties(mass=0.0099, x_cg=-0.0008, y_cg=0.5307, Iyy=0.35e-5),
        ],
    )
    _, frequencies = analysis._make_flutter_model()
    assert frequencies[:3] / (2 * np.pi) == pytest.approx([4.67, 30.7, 43.4], rel=0.04)
    assert analysis.get_flutter_speed() == pytest.approx(65, rel=0.03)


def test_fast_vibrations_do_not_grow():
    """
    Regression test: the apparent mass and the first part of the lift must balance, or else modes of
    high frequency gain energy at any airspeed. This wing seemed to flutter at 2.3 m/s, not at 41 m/s.
    """
    semispan, chord, taper, axis = 5.882, 1.677, 0.708, 0.331
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(4) - axis * c, y, 0],
                chord=c,
                airfoil=symmetric_airfoil,
            )
            for y, c in [(0, chord), (semispan, taper * chord)]
        ],
    )
    speed = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=20),
        EI=2.851e5,
        GJ=1.787e4,
        axis_x_over_c=axis,
        mass_per_length=25.55,
        mass_x_over_c=0.363,
        pitch_inertia_per_length=2.171,
        min_strips_per_wing=8,
        chordwise_resolution=2,
    ).get_flutter_speed()
    assert speed == pytest.approx(41, rel=0.03)


def test_flutter_with_point_masses():
    """
    Regression test: a point mass between two elements moves as one body. When each element carried a
    part of it, there was extra inertia, and this wing with two heavy pods fluttered at 96 m/s with 8
    strips, but at 64 m/s with 9.
    """
    semispan, chord, taper, axis = 1.04, 0.108, 0.965, 0.252
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(0.41) - axis * c, y, y * np.tand(12.4)],
                chord=c,
                airfoil=symmetric_airfoil,
            )
            for y, c in [(0, chord), (semispan, taper * chord)]
        ],
    )
    pods = [
        asb.MassProperties(
            mass=0.0867,
            x_cg=-0.0178,
            y_cg=0.709,
            z_cg=0.122,
            Ixx=1.03e-6,
            Iyy=4.41e-5,
            Izz=1.305e-4,
        ),
        asb.MassProperties(
            mass=0.1079,
            x_cg=-0.0447,
            y_cg=0.5262,
            z_cg=0.072,
            Ixx=5.46e-5,
            Iyy=2.397e-4,
            Izz=2.344e-4,
        ),
    ]
    speeds = [
        asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[wing]),
            op_point=asb.OperatingPoint(velocity=20),
            EI=18.03,
            GJ=1.214,
            axis_x_over_c=axis,
            mass_per_length=0.0571,
            mass_x_over_c=0.532,
            pitch_inertia_per_length=2.53e-5,
            point_masses=pods,
            min_strips_per_wing=n,
            chordwise_resolution=1,
        ).get_flutter_speed()
        for n in (8, 9)
    ]
    assert speeds[0] == pytest.approx(speeds[1], rel=0.03)


def test_point_masses_at_root_and_tip():
    """
    With dihedral, a mass below the root or above the tip lies a bit beyond the ends of the wing. It
    still counts, but one on the left half does not.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0.1 * y], chord=0.5, airfoil=symmetric_airfoil)
            for y in (0, 5)
        ],
    )

    def analyze(point_masses):
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[wing]),
            op_point=asb.OperatingPoint(velocity=30, alpha_deg=2),
            EI=1e4,
            GJ=1e4,
            axis_x_over_c=0.3,
            point_masses=point_masses,
            chordwise_resolution=1,
        ).run()

    root_shear = analyze([])["shear"][0]
    for y, z in [(0, -0.1), (5, 0.6)]:
        mass = asb.MassProperties(mass=1, x_cg=0.1, y_cg=y, z_cg=z)
        change = analyze([mass])["shear"][0] - root_shear
        assert change == pytest.approx(-9.81, rel=0.05)

    for y in (-0.1, 7):
        with pytest.raises(ValueError, match="not on the flexible wing"):
            analyze([asb.MassProperties(mass=1, y_cg=y)])


def test_flutter_needs_masses():
    """
    Without a mass, its location along the chord, or an inertia, there is an error. A mass far forward
    prevents flutter, which is why wings carry balance weights.
    """
    analyze = functools.partial(
        asb.AeroelasticAnalysis,
        airplane=asb.Airplane(wings=[make_wing(5, 1, x_over_c=0.4)]),
        op_point=asb.OperatingPoint(velocity=20),
        EI=1e5,
        GJ=5e4,
        axis_x_over_c=0.4,
        min_strips_per_wing=4,
        chordwise_resolution=1,
    )
    for kwargs in [
        dict(mass_x_over_c=0.45),
        dict(mass_x_over_c=0.45, mass_per_length=10, pitch_inertia_per_length=0),
    ]:
        with pytest.raises(ValueError, match="needs a mass"):
            analyze(**kwargs).get_flutter_speed()
    with pytest.raises(ValueError, match="give `mass_x_over_c`"):
        analyze(mass_per_length=10).get_flutter_speed()

    aft = analyze(mass_per_length=10, mass_x_over_c=0.5).get_flutter_speed()
    middle = analyze(mass_per_length=10, mass_x_over_c=0.4).get_flutter_speed()
    forward = analyze(mass_per_length=10, mass_x_over_c=0.25).get_flutter_speed()
    assert aft < middle < forward


def test_small_deflections_agree_with_beam():
    """
    A stiff wing deforms like a `CantileverBeam` under the loads from `get_spanwise_loads()`, and the
    loads at its root are those of the vortex lattice, minus the weight.
    """
    wing = make_wing(4, 0.5, x_over_c=0.35, airfoil=asb.Airfoil("naca2412"))
    wing = wing.subdivide_sections(24)
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=4)
    EI, GJ = 1e7, 1e7
    aero = asb.AeroelasticAnalysis(
        airplane=airplane,
        op_point=op_point,
        EI=EI,
        GJ=GJ,
        axis_x_over_c=0.35,
        mass_per_length=3,
        mass_x_over_c=0.45,
        point_masses=[asb.MassProperties(mass=5, x_cg=-0.3, y_cg=2)],
        load_factor=2,
        chordwise_resolution=4,
    ).run()

    vlm = asb.VortexLatticeMethod(
        airplane, op_point, spanwise_resolution=1, chordwise_resolution=4
    )
    loads = vlm.get_spanwise_loads(axis_x_over_c=0.35)
    y = np.concatenate([[0], loads["y"], [4]])
    beam = CantileverBeam(
        y=y,
        EI=EI,
        GJ=GJ,
        force_per_length=np.interp(y, loads["y"], loads["F_g_per_span"][:, 2]),
        torque_per_length=np.interp(y, loads["y"], loads["torque_per_span"])
        + 2 * 9.81 * 3 * 0.1 * 0.5,
        point_torques={2: -2 * 9.81 * 5 * 0.3},
        mass_per_length=3,
        point_masses={2: 5},
        load_factor=2,
    )
    assert aero["heave"][-1] == pytest.approx(beam.heave[-1], rel=0.02)
    assert aero["twist_deg"][-1] == pytest.approx(beam.twist_deg[-1], rel=0.02)

    weight = 2 * 9.81
    assert aero["bending_moment"][0] == pytest.approx(
        loads["root_bending_moment"] - weight * (3 * 4 * 2 + 5 * 2), rel=1e-2
    )
    assert aero["torque"][0] == pytest.approx(
        loads["root_torque"] + weight * (3 * 4 * 0.05 - 5 * 0.3), rel=1e-2
    )
    assert aero["shear"][0] == pytest.approx(
        loads["root_shear"] - weight * (3 * 4 + 5), rel=1e-2
    )
    assert aero["shear"][-1] == pytest.approx(0, abs=1e-6)

    # Fore and aft, there is the drag, and a part of the weight, which is not normal to the chord
    aft = np.trapezoid(np.interp(y, loads["y"], loads["F_g_per_span"][:, 0]) * y, y)
    aft += weight * np.sind(4) * (3 * 4 * 2 + 5 * 2)
    assert aero["chordwise_bending_moment"][0] == pytest.approx(aft, rel=2e-2)


def test_sweep():
    """
    Bending a swept-back wing up turns its nose down, which reduces its lift. With forward sweep, it is
    the other way around, and such a wing diverges early. (Bisplinghoff, Ashley and Halfman, 1955,
    Section 8-4)

    The divergence speed, which is from a linearized model, agrees with how the twist grows in `run()`, by
    Southwell's method: twist ~ q / (1 - q / q_D), so q / twist falls linearly with q, to zero at q_D.
    """

    def analyze(sweep, velocity=20, alpha=3):
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[make_wing(5, 1, sweep)]),
            op_point=asb.OperatingPoint(velocity=velocity, alpha_deg=alpha),
            EI=3e4,
            GJ=3e4,
            axis_x_over_c=0.4,
            min_strips_per_wing=8,
            chordwise_resolution=2,
        )

    results = {}
    for sweep in [-20, 0, 20]:
        analysis = analyze(sweep)
        twist = analysis.run()["twist_deg"][-1]
        results[sweep] = twist, analysis.get_divergence_speed()

    assert results[-20][0] > results[0][0] > 0 > results[20][0]
    assert results[-20][1] < 0.6 * results[0][1]
    assert results[20][1] == np.inf

    V_D = results[-20][1]
    velocity = V_D * np.array([0.85, 0.95])
    twist = np.array(
        [analyze(-20, V, alpha=0.01).run()["twist_deg"][-1] for V in velocity]
    )
    q = velocity**2
    y = q / twist
    assert q[0] + y[0] * (q[1] - q[0]) / (y[0] - y[1]) == pytest.approx(
        V_D**2, rel=2e-3
    )


def test_place_in_space_does_not_matter():
    """Moving the whole airplane changes nothing. Nor does the number of cross-sections."""
    wing = make_wing(5, 1, sweep=10)
    airplane = asb.Airplane(wings=[wing], s_ref=10, c_ref=1, b_ref=10)
    results = []
    for wing, xyz_ref in [
        (wing, [0, 0, 0]),
        (wing.translate([3, 0, -2]), [3, 0, -2]),
        (wing.subdivide_sections(4), [0, 0, 0]),
    ]:
        airplane = airplane.copy()
        airplane.wings = [wing]
        point = asb.MassProperties(
            mass=20, x_cg=xyz_ref[0] - 0.5, y_cg=2.2, z_cg=xyz_ref[2]
        )
        aero = asb.AeroelasticAnalysis(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=30, alpha_deg=3),
            EI=3e4,
            GJ=3e4,
            axis_x_over_c=0.4,
            point_masses=[point],
            xyz_ref=xyz_ref,
            chordwise_resolution=2,
        ).run()
        results.append(
            [aero[k] for k in ["CL", "CD", "Cm"]]
            + [aero["heave"][-1], aero["twist_deg"][-1], aero["torque"][0]]
        )
    assert results[1] == pytest.approx(results[0], rel=1e-6)
    assert results[2] == pytest.approx(results[0], rel=1e-6)


def test_fin():
    """A swept wing at an angle of attack and the same wing as a fin in sideslip behave the same."""

    def analyze(op_point, make_point):
        wing = asb.Wing(
            xsecs=[
                asb.WingXSec(
                    xyz_le=make_point(0.2 * s, s),
                    chord=1 - 0.05 * s,
                    airfoil=symmetric_airfoil,
                )
                for s in (0, 2.5, 5)
            ]
        )
        engine = make_point(0.3, 2)
        analysis = asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[wing], s_ref=5, c_ref=1, b_ref=5),
            op_point=op_point,
            EI=2e4,
            GJ=2e4,
            EI_chordwise=1e6,
            axis_x_over_c=0.4,
            mass_per_length=4,
            mass_x_over_c=0.5,
            point_masses=[
                asb.MassProperties(
                    mass=5, x_cg=engine[0], y_cg=engine[1], z_cg=engine[2]
                )
            ],
            g=0,
            min_strips_per_wing=6,
            chordwise_resolution=1,
        )
        aero = analysis.run()
        return [
            aero["twist_deg"][-1],
            aero["bending_moment"][0],
            aero["chordwise_bending_moment"][0],
            aero["torque"][0],
            aero["shear"][0],
            analysis.get_flutter_speed(),
        ]

    flat = analyze(asb.OperatingPoint(velocity=30, alpha_deg=4), lambda x, s: [x, s, 0])
    fin = analyze(asb.OperatingPoint(velocity=30, beta_deg=4), lambda x, s: [x, 0, s])
    assert fin == pytest.approx(flat, rel=1e-6)


def test_in_optimization():
    """
    With `opti`, the equations join a larger problem: here, the angle of attack for a given lift, with
    variables in the geometry and the stiffness. The result agrees with the analysis on its own, and
    the sensitivity of the twist to the stiffness with finite differences.
    """

    def get_kwargs(chord, stiffness):
        wing = make_wing(3, chord, x_over_c=0.4)
        return dict(
            airplane=asb.Airplane(wings=[wing], s_ref=6, c_ref=1, b_ref=6),
            EI=stiffness * np.array([1.0, 0.5]) * 1e4,
            GJ=stiffness * np.array([1.0, 0.5]) * 1e4,
            axis_x_over_c=0.4,
            mass_per_length=stiffness,
            min_strips_per_wing=3,
            chordwise_resolution=2,
        )

    opti = asb.Opti()
    alpha = opti.variable(init_guess=3)
    chord = opti.variable(init_guess=0.9)
    stiffness = opti.parameter(1.0)
    aero = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=alpha),
        opti=opti,
        **get_kwargs(chord, stiffness),
    ).run()
    opti.subject_to([aero["L"] == 1000, chord == 1])
    twist = aero["twist_deg"][-1]
    sol = opti.solve(verbose=False)

    alone = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=sol(alpha)),
        **get_kwargs(1.0, 1.0),
    ).run()
    for key in ["L", "CD", "Cm"]:
        assert alone[key] == pytest.approx(sol(aero[key]), rel=1e-6)
    for key in ["heave", "twist_deg", "bending_moment", "torque"]:
        assert alone[key] == pytest.approx(sol(aero[key]), rel=1e-5, abs=1e-6)

    ### `analyze()` solves for its rotations with the design held, as the analysis alone does at the initial guesses
    at_guess = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=3), **get_kwargs(0.9, 1.0)
    ).run()
    assert opti.analyze()(aero["L"]) == pytest.approx(at_guess["L"], rel=1e-6)

    ### Gradient: with the implicit function theorem, d(twist)/d(stiffness) at given lift
    import casadi as cas

    residuals = opti.g
    f = cas.Function(
        "f",
        [opti.x, opti.p],
        [
            cas.gradient(twist, stiffness)
            - cas.jacobian(residuals, stiffness).T
            @ cas.solve(cas.jacobian(residuals, opti.x).T, cas.gradient(twist, opti.x))
        ],
    )
    gradient = float(f(sol(opti.x), 1.0))

    def solve(value):
        sol = opti.solve(parameter_mapping={stiffness: value}, verbose=False)
        return sol(twist)

    step = 1e-3
    assert gradient == pytest.approx(
        (solve(1 + step) - solve(1 - step)) / (2 * step), rel=1e-3
    )

    ### Without the argument `opti`, the analysis finds the problem of the variables in its inputs
    analysis = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=alpha),
        **get_kwargs(1.0, 1.0),
    )
    assert analysis.opti is opti


def test_with_trim():
    """`asb.Trim` can use this analysis: level flight with a flexible wing."""
    tail = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[4, y, 0.5],
                chord=0.5,
                airfoil=symmetric_airfoil,
                control_surfaces=[asb.ControlSurface(name="Elevator", hinge_point=0.6)],
            )
            for y in (0, 1)
        ],
    )
    airplane = asb.Airplane(
        wings=[make_wing(5, 1, x_over_c=0.4), tail], s_ref=10, c_ref=1, b_ref=10
    )
    mass = 80.0
    trim = asb.Trim(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=20),
        mass_props=asb.MassProperties(mass=mass, x_cg=0),
        controls=["Elevator"],
        analysis=functools.partial(
            asb.AeroelasticAnalysis,
            EI=2e4,
            GJ=1e4,
            axis_x_over_c=0.4,
            mass_per_length=2,
            min_strips_per_wing=6,
            chordwise_resolution=2,
        ),
    )
    assert trim.aero["L"] == pytest.approx(mass * 9.81, rel=1e-4)
    assert trim.aero["Cm"] == pytest.approx(0, abs=1e-5)
    assert trim.aero["twist_deg"][-1] > 0.1
    assert trim.aero["heave"][-1] > 0.1
    with pytest.raises(NotImplementedError, match="AeroelasticAnalysis has no derivatives.*alpha_step_deg=2"):
        trim.static_margin
    assert np.isfinite(trim.get_static_margin(alpha_step_deg=2))  # A secant needs none


def test_save(tmp_path):
    """An analysis can be saved as data, and loaded again, also after its results were computed."""
    analysis = asb.AeroelasticAnalysis(
        airplane=asb.Airplane(wings=[make_wing(5, 1)]),
        op_point=asb.OperatingPoint(velocity=30, alpha_deg=3),
        **dict(EI=3e4, GJ=3e4, axis_x_over_c=0.4),
        **dict(min_strips_per_wing=3, chordwise_resolution=1),
    )
    CL = analysis.run()["CL"]
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.run()["CL"] == pytest.approx(CL)


def test_bad_input():
    airplane = asb.Airplane(wings=[make_wing(5, 1)])
    analyze = functools.partial(
        asb.AeroelasticAnalysis,
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=3),
        axis_x_over_c=0.4,
        EI=1e4,
        GJ=1e4,
        min_strips_per_wing=6,
        chordwise_resolution=1,
    )
    with pytest.raises(ValueError, match="`EI` must be"):
        analyze(EI=np.ones(5))
    with pytest.raises(ValueError, match="not on the flexible wing"):
        analyze(point_masses=[asb.MassProperties(mass=1, y_cg=-2)])
    with pytest.raises(RuntimeError, match="too soft"):
        analyze(EI=0.1, GJ=1e9).run()


def test_left_wing_is_the_mirror_image_of_the_right_one():
    """A left wing, given from its root, deforms and carries its loads as the right one, with the same signs."""

    def analyze(side):
        wing = asb.Wing(
            xsecs=[
                asb.WingXSec(
                    [0.1 * y, side * y, 0.05 * y], 0.3 - 0.1 * y, twist_deg=2 - y, airfoil=asb.Airfoil("naca4412")
                )
                for y in (0, 1.2)
            ]
        )
        aero = asb.AeroelasticAnalysis(
            asb.Airplane(wings=[wing], s_ref=0.3, c_ref=0.25, b_ref=1.2),
            asb.OperatingPoint(velocity=20, alpha_deg=3),
            EI=200.0,
            GJ=50.0,
            axis_x_over_c=0.3,
            min_strips_per_wing=4,
            chordwise_resolution=2,
        ).run()
        assert aero["bending_moment"][0] > 0 and aero["shear"][0] > 0  # Up
        return np.concatenate(
            [np.atleast_1d(aero[k]) for k in ("CL", "heave", "twist_deg", "shear", "bending_moment", "torque")]
        )

    assert analyze(-1) == pytest.approx(analyze(1), rel=1e-6, abs=1e-9)


def test_symmetric_wing_given_from_the_tip():
    """
    It is clamped at its root, as the same wing given from the root, and its results run from the root, too; on either
    side. (In earlier 5.0 builds, a wing drawn on the left from its root was clamped at its tip.) With a gap at its root,
    the root is its first cross-section, its tip, by the rule: that warns.
    """

    def analyze(order, side=1, gap=0.0, run=True):
        wing = asb.Wing(
            name="Tip first",
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    [0.1 * y, side * (y + gap), 0.05 * y], 0.3 - 0.1 * y, twist_deg=2 - y, airfoil=asb.Airfoil("naca4412")
                )
                for y in (0, 0.6, 1.2)
            ][::order],
        )
        aero = asb.AeroelasticAnalysis(
            asb.Airplane(wings=[wing], s_ref=0.6, c_ref=0.25, b_ref=2.4),
            asb.OperatingPoint(velocity=20, alpha_deg=3),
            EI=np.array([300.0, 200.0, 100.0])[::order],  # For each cross-section, as given
            GJ=50.0,
            axis_x_over_c=0.3,
            min_strips_per_wing=4,
            chordwise_resolution=2,
        )
        if not run:
            return None
        aero = aero.run()
        return np.concatenate(
            [np.atleast_1d(aero[k]) for k in ("CL", "heave", "twist_deg", "shear", "bending_moment", "torque")]
        )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        expected = analyze(1)
        for order, side in [(-1, 1), (1, -1), (-1, -1)]:
            assert analyze(order, side) == pytest.approx(expected, rel=1e-6, abs=1e-9), (order, side)
        analyze(1, gap=0.2, run=False)
    assert not [w for w in record if "Draw it from its root" in str(w.message)]
    for gap in (0.2, asb.Opti().variable(init_guess=0.2)):  # In an optimization, at the initial guess
        with pytest.warns(UserWarning, match="'Tip first' is its first cross-section.*`AeroelasticAnalysis` clamps it"):
            analyze(-1, gap=gap, run=False)


def test_a_batch_of_operating_points():
    """
    A grid of angles of attack by speeds, (2, 2), gives single points, one after the other: with numbers, in an
    optimization, and with PyTorch and JAX, whose gradients are those of single points. Divergence and flutter take one
    point.
    """
    kwargs = dict(
        airplane=asb.Airplane(wings=[make_wing(3, 1, x_over_c=0.4)]),
        EI=2e4,
        GJ=1e4,
        axis_x_over_c=0.4,
        mass_per_length=2,
        min_strips_per_wing=3,
        chordwise_resolution=2,
    )
    alpha, velocity = np.array([[2.0], [4.0]]), np.array([20.0, 30.0])

    def run(alpha, velocity, **more):
        op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=alpha)
        return asb.AeroelasticAnalysis(op_point=op_point, **kwargs, **more).run()

    grid = run(alpha, velocity)
    assert np.shape(grid["CL"]) == (2, 2)
    assert np.shape(grid["twist_deg"]) == (2, 2, 2)  # One for each cross-section
    for i, j in np.ndindex(2, 2):
        point = run(alpha[i, 0], velocity[j])
        for key in ("CL", "CD", "twist_deg", "heave", "bending_moment"):
            assert np.array_equal(grid[key][i, j], point[key]), key

    opti = asb.Opti()
    angle = opti.variable(init_guess=np.zeros((2, 1)))
    aero = run(angle, velocity, opti=opti)
    opti.subject_to(angle == alpha)
    sol = opti.solve(verbose=False)
    assert sol(aero["CL"]) == pytest.approx(grid["CL"], rel=1e-6)
    assert sol(aero["twist_deg"]) == pytest.approx(grid["twist_deg"], rel=1e-5)

    torch = pytest.importorskip("torch")
    angles = torch.tensor(alpha, requires_grad=True)
    (gradient,) = torch.autograd.grad(run(angles, velocity)["CL"].sum(), angles)
    for i in range(2):
        angle = torch.tensor(alpha[i, 0], requires_grad=True)
        CL = sum(run(angle, V)["CL"] for V in velocity)
        assert float(gradient[i, 0]) == pytest.approx(
            float(torch.autograd.grad(CL, angle)[0]), rel=1e-9
        )

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        jax_gradient = jax.grad(lambda a: jax.numpy.sum(run(a, velocity)["CL"]))(
            jax.numpy.asarray(alpha)
        )
    assert [float(g) for g in jax_gradient.ravel()] == pytest.approx(
        gradient.numpy().ravel(), rel=1e-9
    )

    analysis = asb.AeroelasticAnalysis(
        op_point=asb.OperatingPoint(velocity=velocity), **kwargs
    )
    with pytest.raises(ValueError, match="single operating point"):
        analysis.get_divergence_speed()


def test_a_batch_of_one_keeps_its_axis():
    """In every library, also while JAX traces and in an optimization, a batch of one keeps its axis."""
    kwargs = dict(
        airplane=asb.Airplane(wings=[make_wing(3, 1, x_over_c=0.4)]),
        EI=2e4,
        GJ=1e4,
        axis_x_over_c=0.4,
        min_strips_per_wing=3,
        chordwise_resolution=2,
    )

    def run(alpha, **more):
        op_point = asb.OperatingPoint(velocity=np.array([20.0]), alpha_deg=alpha)
        return asb.AeroelasticAnalysis(op_point=op_point, **kwargs, **more).run()

    def get_shapes(aero):
        return tuple(np.shape(aero["CL"])), tuple(np.shape(aero["twist_deg"]))

    expected = ((1,), (1, 2))
    assert get_shapes(run(3.0)) == expected

    opti = asb.Opti()
    alpha = opti.variable(init_guess=0.0)
    aero = run(alpha, opti=opti)
    opti.subject_to(alpha == 3)
    assert get_shapes(opti.solve(verbose=False)(aero)) == expected

    torch = pytest.importorskip("torch")
    assert get_shapes(run(torch.tensor(3.0))) == expected

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        alpha = jax.numpy.asarray(3.0)
        CL, _ = jax.jvp(lambda a: run(a)["CL"], (alpha,), (alpha,))
    assert np.shape(CL) == (1,)
