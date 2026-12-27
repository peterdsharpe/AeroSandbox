import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
import numpy as onp
import pytest
from scipy.special import jv, jvp

from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.propulsion import rotor_noise
from aerosandbox.propulsion.rotor_noise import _bessel

NACA4412 = asb.Airfoil("naca4412")
SPEED_OF_SOUND = asb.Atmosphere().speed_of_sound()


def make_rotor(
    chord=0.02, n_blades=2, airfoil=NACA4412, radii=(0.1, 0.12)
) -> asb.Propeller:
    """A blade with one station at 0.11 m if `radial_resolution=1`. Thrust is along -x in geometry axes."""
    return asb.Propeller(
        n_blades=n_blades,
        xsecs=[
            asb.PropellerXSec(radius=r, chord=chord, twist_deg=twist, airfoil=airfoil)
            for r, twist in zip(radii, (24, 20))
        ],
    )


def ring(distance, n=9, x0=0.0):
    """Observers in the x-z plane at angles from 10 to 170 degrees from the axis (forwards), and the angles."""
    angle = np.radians(np.linspace(10, 170, n))
    forward = x0 + distance * np.cos(angle)  # Along the thrust
    return np.stack([-forward, 0 * angle, distance * np.sin(angle)], axis=1), angle


def garrick_watkins(aero, rpm, n_blades, Mx, forward, side, n_harmonics):
    """
    The rms pressure of the tones of a propeller as forces at one radius, in the axes of the propeller: Garrick and
    Watkins, NACA Report 1198, 1954, in SI units, as in Eq. 1 of Marte and Kurtz, NASA TR 32-1462, 1970. With Mx = 0,
    this is Gutin's (NACA TM 1195).
    """
    omega = rpm * np.pi / 30
    radius = aero["r"][0]
    m = np.arange(1, n_harmonics + 1).reshape(1, -1)
    forward, side = forward.reshape(-1, 1), side.reshape(-1, 1)
    S0 = np.sqrt(forward**2 + (1 - Mx**2) * side**2)
    return (
        m
        * n_blades
        * omega
        / (2 * np.sqrt(2) * np.pi * SPEED_OF_SOUND * S0)
        * np.abs(
            aero["thrust"] * (Mx + forward / S0) / (1 - Mx**2)
            - aero["torque"] * SPEED_OF_SOUND / (omega * radius**2)
        )
        * np.abs(
            jv(
                m * n_blades,
                m * n_blades * omega * radius * side / (SPEED_OF_SOUND * S0),
            )
        )
    )


##### The Bessel functions


def bessel_j(order, x):
    """J_n(x) from `_bessel()`, which gives (-i)^n J_n(x) for y = 0."""
    real, imaginary = _bessel(order, x, 0 * x)
    return np.where(
        order % 2 == 0,
        real * (-1) ** (order // 2),
        imaginary * (-1) ** ((order + 1) // 2),
    )


def test_bessel_against_scipy():
    n = np.arange(1, 61).reshape(-1, 1)
    x = n * np.linspace(0, 1, 101)
    assert np.max(np.abs(bessel_j(n, x) - jv(n, x))) < 1e-13
    # The number of points depends on the largest order alone
    assert bessel_j(n[:5], x[:5]) == pytest.approx(jv(n[:5], x[:5]), abs=1e-14)
    # In any direction, with the phase exp(i n phi)
    phi = np.linspace(0, 2 * np.pi, 101)
    real, imaginary = _bessel(n, x * np.cos(phi), x * np.sin(phi))
    expected = (-1j) ** n * np.exp(1j * n * phi) * jv(n, x)
    assert np.max(np.abs(real + 1j * imaginary - expected)) < 1e-13


@pytest.mark.parametrize("library", ["numpy", "opti", "torch", "jax"])
def test_bessel_derivatives(library):
    """Derivatives of NumPy (dual numbers), of `Opti` (CasADi), of PyTorch and of JAX."""
    order = np.arange(1, 41)
    x = order * np.linspace(0.05, 1, len(order))
    if library == "numpy":
        slopes = np.diag(jacobian_of(lambda x: bessel_j(order, x), x))
    elif library == "opti":
        slopes = np.gradient_of(lambda x: np.sum(bessel_j(order, x)), x)
    else:
        module = pytest.importorskip(library)
        if library == "jax":
            module.config.update("jax_enable_x64", True)
            values = module.numpy.asarray(x)
        else:
            values = module.tensor(x, dtype=module.float64)
        assert np.get_value(bessel_j(order, values)) == pytest.approx(
            jv(order, x), abs=1e-13
        )
        slopes = np.gradient_of(lambda x: np.sum(bessel_j(order, x)), values)
    assert np.get_value(slopes) == pytest.approx(jvp(order, x), abs=1e-13)


##### Exact limits


def test_gutin_in_hover():
    """One station: the loading noise is Gutin's, also near the axis."""
    rpm = 6000
    analysis = asb.BladeElementMomentum(
        propeller=make_rotor(),
        op_point=asb.OperatingPoint(velocity=0),
        rpm=rpm,
        radial_resolution=1,
    )
    observers, angle = ring(3.0)
    noise = asb.RotorNoise(
        analysis=analysis, observer_positions=observers, n_harmonics=4
    ).run()
    expected = garrick_watkins(
        analysis.run(), rpm, 2, 0, 3 * np.cos(angle), 3 * np.sin(angle), 4
    )
    assert noise["tone_mean_square_loading"] ** 0.5 == pytest.approx(
        expected, rel=1e-10, abs=1e-10 * np.max(expected)
    )
    assert noise["tone_frequency"] == pytest.approx([200, 400, 600, 800], rel=1e-14)
    assert noise["tone_SPL"] == pytest.approx(
        10 * np.log10(noise["tone_mean_square"] / 20e-6**2), rel=1e-12
    )


@pytest.mark.parametrize("velocity", [15.0, 60.0])
def test_garrick_watkins_in_forward_flight(velocity):
    rpm = 6000
    analysis = asb.BladeElementMomentum(
        propeller=make_rotor(),
        op_point=asb.OperatingPoint(velocity=velocity),
        rpm=rpm,
        radial_resolution=1,
    )
    observers, _ = ring(2.5, x0=0.7)  # Not around the hub
    noise = asb.RotorNoise(
        analysis=analysis, observer_positions=observers, n_harmonics=3
    ).run()
    expected = garrick_watkins(
        analysis.run(),
        rpm,
        2,
        velocity / SPEED_OF_SOUND,
        -observers[:, 0],
        observers[:, 2],
        3,
    )
    assert noise["tone_mean_square_loading"] ** 0.5 == pytest.approx(
        expected, rel=1e-10, abs=1e-10 * np.max(expected)
    )


def test_no_tones_on_the_axis_and_inverse_distance():
    analysis = asb.BladeElementMomentum(
        propeller=asb.Propeller.from_diameter_and_pitch(
            0.25, 0.12, xyz_c=[1, 2, 3], xyz_normal=[-1, 1, 1]
        ),
        op_point=asb.OperatingPoint(velocity=10),
        rpm=6000,
    )
    axis = np.array([-1, 1, 1]) / np.sqrt(3)
    side = np.array([1, 1, 0]) / np.sqrt(2)
    hub = np.array([1, 2, 3])
    observers = hub + np.array(
        [2 * axis, -3 * axis, 2 * axis + 1.5 * side, 4 * axis + 3 * side]
    )
    noise = asb.RotorNoise(analysis=analysis, observer_positions=observers).run()
    assert np.all(
        noise["tone_mean_square"][:2] < 1e-20 * np.max(noise["tone_mean_square"])
    )
    near, far = noise["tone_mean_square"][2], noise["tone_mean_square"][3]
    assert far == pytest.approx(near / 4, rel=1e-10, abs=1e-16 * np.max(near))
    assert noise["tonal_OASPL"][2] - noise["tonal_OASPL"][3] == pytest.approx(
        20 * np.log10(2), rel=1e-10
    )


@pytest.mark.parametrize("n_blades", [1, 2, 3])
def test_smooth_on_the_axis(n_blades):
    """
    The mean squares are smooth functions of the observer's position, also where it crosses the propeller's axis, where
    its distance from the axis has a kink. With B blades, those of the m-th harmonic grow as that distance to the power
    2 m B, so their first 2 m B - 1 derivatives are zero on the axis.
    """
    analysis = asb.BladeElementMomentum(
        make_rotor(n_blades=n_blades), asb.OperatingPoint(velocity=10), 6000
    )
    aero = analysis.run()

    def mean_squares(position):
        noise = asb.RotorNoise(
            analysis=analysis,
            analysis_results=aero,
            observer_positions=np.reshape(position, (1, 3)),
            n_harmonics=2,
        )
        return noise.run()["tone_mean_square"][0]

    torch = pytest.importorskip("torch")
    scale = np.max(mean_squares(np.array([-2.0, 0, 1.0])))  # At 1 m from the axis
    for side in ([0.0, 0.0], [0.0, 1e-6], [1e-3, -2e-3]):
        position = torch.tensor([-2.0, *side], dtype=torch.float64, requires_grad=True)
        slopes = torch.autograd.functional.jacobian(mean_squares, position).numpy()
        # Zero on the axis, and they go to zero at least as fast as the distance from it
        assert np.max(np.abs(slopes)) <= 1e-12 * scale + 10 * scale * np.max(
            np.abs(side)
        )
    # Away from the axis, the slopes are those of central differences
    position = onp.array([-2.0, 0.3, 0.8])
    slopes = torch.autograd.functional.jacobian(
        mean_squares, torch.tensor(position, requires_grad=True)
    ).numpy()
    h = 1e-6
    expected = onp.stack(
        [
            (mean_squares(position + step) - mean_squares(position - step)) / (2 * h)
            for step in h * onp.eye(3)
        ],
        axis=1,
    )
    assert slopes == pytest.approx(
        expected, rel=1e-6, abs=1e-9 * onp.abs(expected).max()
    )


def test_thickness_noise_of_a_compact_chord():
    """With a tiny chord, the integral of the thickness along it is the area of the section (that of the polygon of its
    coordinates, within the error of the quadrature), as for a monopole."""
    chord, rpm, rho = 1e-5, 6000, asb.Atmosphere().density()
    analysis = asb.BladeElementMomentum(
        propeller=make_rotor(chord=chord),
        op_point=asb.OperatingPoint(velocity=0),
        rpm=rpm,
        radial_resolution=1,
    )
    observers, angle = ring(3.0)
    noise = asb.RotorNoise(
        analysis=analysis, observer_positions=observers, n_harmonics=3
    ).run()
    omega, r, dr, B = rpm * np.pi / 30, 0.11, 0.02, 2
    n = B * np.arange(1, 4).reshape(1, -1)
    expected = (
        np.sqrt(2)
        * rho
        * n**2
        * B
        * omega**2
        / (4 * np.pi * 3.0)
        * chord**2
        * NACA4412.area()
        * dr
        * np.abs(jv(n, n * omega * r * np.sin(angle).reshape(-1, 1) / SPEED_OF_SOUND))
    )
    assert noise["tone_mean_square_thickness"] ** 0.5 == pytest.approx(
        expected, rel=1e-3
    )


##### Resolution


@pytest.mark.parametrize("airfoil", ["naca4412", "clarky"])
def test_chordwise_resolution(airfoil, monkeypatch):
    def thickness_noise():
        analysis = asb.BladeElementMomentum(
            propeller=make_rotor(chord=0.03, airfoil=asb.Airfoil(airfoil)),
            op_point=asb.OperatingPoint(velocity=0),
            rpm=8000,
            radial_resolution=1,
        )
        observers, _ = ring(3.0, n=5)
        noise = asb.RotorNoise(
            analysis=analysis, observer_positions=observers, n_harmonics=6
        ).run()
        return 10 * np.log10(noise["tone_mean_square_thickness"])

    default = thickness_noise()
    monkeypatch.setattr(rotor_noise, "_CHORDWISE_RESOLUTION", 96)
    assert np.max(np.abs(default - thickness_noise())) < 0.01


def test_number_of_harmonics():
    """The default count gives the overall level of the tones to 0.01 dB, up to a tip Mach number of 0.7."""
    rotor = asb.Propeller.from_diameter_and_pitch(0.5, 0.25, n_blades=2)
    rpm = 0.7 * SPEED_OF_SOUND / 0.25 * 30 / np.pi
    analysis = asb.BladeElementMomentum(
        propeller=rotor, op_point=asb.OperatingPoint(velocity=0), rpm=rpm
    )
    aero = analysis.run()
    observers, _ = ring(5.0)
    levels = [
        asb.RotorNoise(
            analysis=analysis,
            analysis_results=aero,
            observer_positions=observers,
            **options,
        ).run()["tonal_OASPL"]
        for options in ({}, {"n_harmonics": 40})
    ]
    assert np.max(np.abs(levels[0] - levels[1])) < 0.01


##### Arrays and derivatives


def test_many_operating_points_at_once():
    rotor = asb.Propeller.from_diameter_and_pitch(0.25, 0.12)
    observers, _ = ring(2.0, n=3)
    velocities, rpms = np.array([0.0, 12.0]), np.array([5000.0, 7000.0])
    both = asb.RotorNoise(
        analysis=asb.BladeElementMomentum(
            rotor, asb.OperatingPoint(velocity=velocities), rpms
        ),
        observer_positions=observers,
        n_harmonics=4,
    ).run()
    assert both["tone_SPL"].shape == (3, 4, 2)
    assert both["tonal_OASPL"].shape == (3, 2)
    for i in range(2):
        one = asb.RotorNoise(
            analysis=asb.BladeElementMomentum(
                rotor, asb.OperatingPoint(velocity=velocities[i]), rpms[i]
            ),
            observer_positions=observers,
            n_harmonics=4,
        ).run()
        for key, value in one.items():
            assert both[key][..., i] == pytest.approx(value, rel=1e-9)


# The derivatives by the rpm and by the chord, through `BladeElementMomentum`, with PyTorch: see the case "rotor_noise" of
# `test_pytorch.py`.


def test_in_an_optimization():
    """
    The quietest chord for a thrust: the levels in `Opti` are those of numbers at the optimum, and with numbers, other chords
    (at the rpm for the same thrust) are louder.
    """
    observers = [[0.3, 0, 2]]
    opti = asb.Opti()
    chord = opti.variable(init_guess=0.025, lower_bound=0.01, upper_bound=0.05)
    rpm = opti.variable(init_guess=6000, lower_bound=2000, upper_bound=12000)

    def make(chord, rpm, opti=None):
        rotor = asb.Propeller(
            n_blades=2,
            xyz_normal=[0, 0, 1],
            xsecs=[
                asb.PropellerXSec(
                    radius=r, chord=chord * c, twist_deg=twist, airfoil=NACA4412
                )
                for r, c, twist in ((0.02, 1, 30), (0.08, 1, 18), (0.13, 0.5, 11))
            ],
        )
        return asb.BladeElementMomentum(
            rotor, asb.OperatingPoint(velocity=0), rpm, model_size="xsmall", opti=opti
        )

    analysis = make(chord, rpm, opti)
    aero = analysis.run()
    noise = asb.RotorNoise(
        analysis=analysis,
        analysis_results=aero,
        observer_positions=observers,
        n_harmonics=4,
    ).run()
    opti.subject_to(aero["thrust"] == 3)
    opti.minimize(noise["tonal_OASPL"][0] / 10)
    sol = opti.solve(verbose=False, max_runtime=60)
    numbers = asb.RotorNoise(
        analysis=make(sol(chord), sol(rpm)), observer_positions=observers, n_harmonics=4
    ).run()
    expected = numbers["tone_mean_square"]
    assert sol(noise["tone_mean_square"]) == pytest.approx(
        expected, rel=1e-6, abs=1e-12 * np.max(expected)
    )
    assert 0.01 < sol(chord) < 0.05

    def level_at_thrust(chord):
        from scipy.optimize import brentq

        rpm = brentq(
            lambda rpm: make(chord, rpm).run()["thrust"] - 3, 2000, 12000, xtol=1e-9
        )
        return asb.RotorNoise(
            analysis=make(chord, rpm), observer_positions=observers, n_harmonics=4
        ).run()["tonal_OASPL"][0]

    optimum = level_at_thrust(sol(chord))
    assert optimum == pytest.approx(sol(noise["tonal_OASPL"][0]), abs=1e-6)
    for factor in (0.97, 1.03):
        assert level_at_thrust(factor * sol(chord)) > optimum


##### Measurements


def test_against_zawodny_2016():
    """
    The blade passing tone of an APC 11x4.7 SF rotor in hover, at 1.905 m. Zawodny, Boyd and Burley, AHS Forum 72, 2016
    (NTRS 20160009054), digitized from Fig. 16(a); see `studies/RotorTonalNoise`. Blades from the UIUC Propeller
    Database, as NACA 4412 blades, at the thrust of `BladeElementMomentum`.
    """
    # r/R, c/R, twist [deg]: apcsf_11x4.7_geom.txt, UIUC Propeller Database
    geometry = [
        [0.15, 0.112, 19.64], [0.20, 0.137, 21.81], [0.25, 0.160, 22.45], [0.30, 0.181, 21.88],
        [0.35, 0.198, 20.73], [0.40, 0.211, 19.14], [0.45, 0.221, 17.30], [0.50, 0.227, 15.58],
        [0.55, 0.230, 14.06], [0.60, 0.228, 12.71], [0.65, 0.222, 11.53], [0.70, 0.213, 10.47],
        [0.75, 0.199, 9.53], [0.80, 0.181, 8.63], [0.85, 0.158, 7.71], [0.90, 0.132, 6.61],
        [0.95, 0.084, 5.28], [1.00, 0.035, 3.93],
    ]  # fmt: skip
    radius = 11 * u.inch / 2
    rotor = asb.Propeller(
        n_blades=2,
        xyz_normal=[0, 0, 1],
        xsecs=[
            asb.PropellerXSec(
                radius=r * radius, chord=c * radius, twist_deg=twist, airfoil=NACA4412
            )
            for r, c, twist in geometry
        ],
    )
    theta = np.radians([45, 22.5, 0, -22.5, -45])  # From the rotor's plane, upwards
    observers = 1.905 * np.stack([np.cos(theta), 0 * theta, np.sin(theta)], axis=1)
    measured = np.array(
        [
            [40.9, 45.1, 47.0, 46.6, 41.9],  # 3600 rpm
            [42.9, 48.2, 50.8, 51.8, 49.0],  # 4200 rpm
            [49.1, 53.6, 56.4, 57.0, 54.4],  # 4800 rpm
        ]
    )
    analysis = asb.BladeElementMomentum(
        rotor, asb.OperatingPoint(velocity=0), np.array([3600.0, 4200.0, 4800.0])
    )
    noise = asb.RotorNoise(
        analysis=analysis, observer_positions=observers, n_harmonics=1
    ).run()
    error = noise["tone_SPL"][:, 0, :].T - measured
    assert np.mean(error) == pytest.approx(-1.9, abs=0.1)
    assert np.min(error) == pytest.approx(-4.4, abs=0.1)
    assert np.max(error) == pytest.approx(-0.4, abs=0.1)
