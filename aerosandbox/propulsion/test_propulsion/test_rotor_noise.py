from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
import numpy as onp
import pytest
from scipy.special import jv, jvp

from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.library import aeroacoustics
from aerosandbox.propulsion import rotor_noise
from aerosandbox.propulsion.rotor_noise import _bessel

NACA4412 = asb.Airfoil("naca4412")


class WithoutMoment(asb.Airfoil):
    """A NACA 4412 without pitching moment: its load is a force at the quarter chord, as Gutin's."""

    def get_aero_from_neuralfoil(self, **kwargs):
        aero = super().get_aero_from_neuralfoil(**kwargs)
        return {**aero, "CM": 0 * aero["CM"]}


NACA4412_WITHOUT_MOMENT = WithoutMoment("naca4412")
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
def test_bessel_derivatives(library, request):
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
            request.getfixturevalue("jax_with_double_precision")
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
        propeller=make_rotor(airfoil=NACA4412_WITHOUT_MOMENT),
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
        propeller=make_rotor(airfoil=NACA4412_WITHOUT_MOMENT),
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


def test_against_rotating_point_sources():
    """
    The phases of loading, moment and thickness, against an exact sum over time of rotating point forces and volumes
    (the free-space Green's function, in hover), independent of Hanson's algebra. One station, with a wide chord so that
    the three are of similar size and interfere. The force is at the quarter chord, and the pitching moment is two
    opposite forces at 0.05 chords before and after it.
    """
    B, rpm, chord, r, dr = 2, 9000, 0.05, 0.11, 0.02
    rotor = asb.Propeller(
        n_blades=B,
        xyz_normal=[1, 0, 0],
        xsecs=[
            asb.PropellerXSec(
                radius=radius, chord=chord, twist_deg=twist, airfoil=NACA4412
            )
            for radius, twist in ((0.1, 24), (0.12, 20))
        ],
    )
    analysis = asb.BladeElementMomentum(
        rotor, asb.OperatingPoint(velocity=0), rpm, radial_resolution=1
    )
    aero = analysis.run()
    angle = np.radians([45, 90, 135])
    distance = 600.0
    observers = distance * np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
    noise = asb.RotorNoise(
        analysis, observers, n_harmonics=2, analysis_results=aero
    ).run()

    atmosphere = asb.Atmosphere()
    c0, rho, omega = atmosphere.speed_of_sound(), atmosphere.density(), rpm * np.pi / 30
    thrust, torque = aero["thrust_per_length"][0], aero["torque_per_length"][0]
    moment = 0.5 * rho * aero["velocity"][0] ** 2 * chord**2 * aero["CM"][0]
    t = 2 * np.pi / omega * np.arange(256) / 256
    u, weights = onp.polynomial.legendre.leggauss(64)
    u = np.pi / 2 * (u + 1)
    gauss_x_over_c = (1 - np.cos(u)) / 2
    volumes = (
        np.pi / 2 * weights * np.sin(u) / 2
        * NACA4412.local_thickness(gauss_x_over_c) * chord**2 * dr
    )  # fmt: skip
    axial = np.array([1.0, 0, 0])
    couple = (
        moment / (0.1 * chord) * axial
    )  # On the blade at 0.2 c, the opposite at 0.3 c

    exact = {key: onp.zeros((3, 2), complex) for key in ("loading", "thickness")}
    for i, observer in enumerate(observers):
        for m in (1, 2):
            frequency = m * B * omega
            k = frequency / c0

            def green(x_over_c, azimuth):
                """G at points along the chord (last axis), and its gradient by their position."""
                azimuth = azimuth[:, None] - (np.atleast_1d(x_over_c) - 0.5) * chord / r
                source = np.stack(
                    [0 * azimuth, r * np.cos(azimuth), r * np.sin(azimuth)], axis=-1
                )
                d = observer - source
                R = np.linalg.norm(d, axis=-1, keepdims=True)
                G = np.exp(1j * k * R) / (4 * np.pi * R)
                tangential = np.stack(
                    [0 * azimuth, -np.sin(azimuth), np.cos(azimuth)], axis=-1
                )
                return G[..., 0], -(1j * k - 1 / R) * d / R * G, tangential

            for blade in range(B):
                azimuth = (
                    omega * t + 2 * np.pi * blade / B
                )  # Of the mid-chord; the leading edge is ahead
                _, gradient, tangential = green(0.25, azimuth)
                force = -thrust * axial + torque / r * tangential  # On the air
                pressure = np.sum(force * gradient, axis=-1)
                for x_over_c, sign in ((0.2, -1), (0.3, 1)):
                    pressure = pressure + sign * np.sum(
                        couple * green(x_over_c, azimuth)[1], axis=-1
                    )
                G, _, _ = green(gauss_x_over_c, azimuth)
                thickness = -rho * frequency**2 * np.sum(G * volumes, axis=-1)
                exact["loading"][i, m - 1] += np.mean(
                    np.exp(1j * frequency * t) * pressure[:, 0] * dr
                )
                exact["thickness"][i, m - 1] += np.mean(
                    np.exp(1j * frequency * t) * thickness
                )
    for key, calculated in (
        ("tone_mean_square_loading", 2 * np.abs(exact["loading"]) ** 2),
        ("tone_mean_square_thickness", 2 * np.abs(exact["thickness"]) ** 2),
        ("tone_mean_square", 2 * np.abs(exact["loading"] + exact["thickness"]) ** 2),
    ):
        assert 10 * np.log10(noise[key] / calculated) == pytest.approx(0, abs=0.02)
    # Loading and thickness interfere, and the moment matters
    level = 10 * np.log10(noise["tone_mean_square"])
    alone = 10 * np.log10(
        noise["tone_mean_square_loading"] + noise["tone_mean_square_thickness"]
    )
    assert np.max(np.abs(level - alone)) > 0.5
    without_moment = asb.RotorNoise(
        analysis,
        observers,
        n_harmonics=2,
        analysis_results={**aero, "CM": 0 * aero["CM"]},
    ).run()
    assert (
        np.max(np.abs(level - 10 * np.log10(without_moment["tone_mean_square"]))) > 0.1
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
            broadband=False,
            **options,
        ).run()["tonal_OASPL"]
        for options in ({}, {"n_harmonics": 40})
    ]
    assert np.max(np.abs(levels[0] - levels[1])) < 0.01


##### Broadband noise


def hovering_rotor(n_blades=2):
    return asb.BladeElementMomentum(
        asb.Propeller.from_diameter_and_pitch(
            0.28, 0.12, n_blades=n_blades, xyz_normal=[0, 0, 1]
        ),
        asb.OperatingPoint(velocity=0),
        5000,
    )


@pytest.mark.filterwarnings("ignore:The angle of attack")
def test_broadband_sums():
    """B blades: +10 log10(B) dB of broadband noise at the same loads. On the axis, where there are no tones, the bands
    and the overall levels are those of the broadband noise alone."""
    two, four = hovering_rotor(2), hovering_rotor(4)
    aero = two.run()
    observers = onp.array([[0, 0, -2.0], [1.5, 0.3, -1.0]])
    options: dict[str, Any] = dict(
        observer_positions=observers, analysis_results=aero, azimuth_resolution=16
    )
    noise_two = asb.RotorNoise(two, **options).run()
    noise_four = asb.RotorNoise(four, **options).run()
    assert noise_four["broadband_mean_square"] == pytest.approx(
        2 * noise_two["broadband_mean_square"], rel=1e-12
    )
    on_axis = noise_two["broadband_mean_square"][0]
    assert noise_two["band_mean_square"][0] == pytest.approx(on_axis, rel=1e-12)
    assert noise_two["OASPL"][0] == pytest.approx(
        10 * np.log10(np.sum(on_axis) / 20e-6**2), rel=1e-12
    )
    a_weights = 10 ** (aeroacoustics.a_weighting_dB(noise_two["band_frequency"]) / 10)
    assert noise_two["dBA"][0] == pytest.approx(
        10 * np.log10(np.sum(on_axis * a_weights) / 20e-6**2), rel=1e-12
    )
    # Off the axis, the tones add to the bands, and their mean squares, to the overall level
    off = noise_two["band_mean_square"][1] - noise_two["broadband_mean_square"][1]
    assert np.all(off > 0)
    assert np.sum(off) == pytest.approx(
        np.sum(noise_two["tone_mean_square"][1]), rel=0.05
    )
    assert noise_two["OASPL"][1] == pytest.approx(
        10
        * np.log10(
            (
                np.sum(noise_two["broadband_mean_square"][1])
                + np.sum(noise_two["tone_mean_square"][1])
            )
            / 20e-6**2
        ),
        rel=1e-12,
    )


@pytest.mark.filterwarnings("ignore:The angle of attack")
@pytest.mark.parametrize("library", ["numpy", "opti"])
def test_broadband_derivatives(library):
    """By the observer's position, with numbers (dual numbers) and in `Opti`, against central differences."""
    analysis = hovering_rotor()
    aero = analysis.run()

    def levels(position):
        noise = asb.RotorNoise(
            analysis,
            observer_positions=np.reshape(position, (1, 3)),
            analysis_results=aero,
            azimuth_resolution=8,
        ).run()
        return np.concatenate([noise["OASPL"], noise["dBA"]])

    x0 = onp.array([1.2, 0.4, -0.9])
    h = 1e-6
    expected = onp.stack(
        [(levels(x0 + step) - levels(x0 - step)) / (2 * h) for step in h * onp.eye(3)],
        axis=1,
    )
    if library == "numpy":
        slopes = jacobian_of(levels, x0)
    else:
        slopes = onp.stack(
            [np.gradient_of(lambda x: levels(x)[i], x0) for i in range(2)]
        )
    assert np.get_value(slopes) == pytest.approx(expected, rel=1e-6, abs=1e-8)


@pytest.mark.filterwarnings("ignore:The angle of attack")
def test_broadband_on_the_axis_against_one_section():
    """
    On the axis in hover, every azimuth has the same geometry, so the broadband noise is B times the sum over the
    stations of `airfoil_self_noise()` at that geometry: a check of the section's axes, against a direct call.
    """
    analysis = hovering_rotor(3)
    aero = analysis.run()
    height = 2.0  # Below the rotor, which blows downwards
    noise = asb.RotorNoise(
        analysis, observer_positions=onp.array([[0, 0, -height]]), analysis_results=aero
    ).run()
    atmosphere = asb.Atmosphere()
    r, chord, twist = aero["r"], aero["chord"], np.radians(aero["twist_deg"])
    # From the trailing edge, 0.75 chords behind the quarter chord along -(cos(twist) e_phi + sin(twist) e_axis), to
    # the observer: components along e_axis, e_phi and e_r
    to_observer = np.stack(
        [-height + 0.75 * chord * np.sin(twist), 0.75 * chord * np.cos(twist), -r]
    )
    distance = np.linalg.norm(to_observer, axis=0)
    n_axis, n_phi, n_r = to_observer / distance
    doppler = 1 - analysis.rpm * np.pi / 30 * r / atmosphere.speed_of_sound() * n_phi
    airfoil = analysis.propeller.xsecs[0].airfoil
    interpolate, difference = analysis._station_matrices()
    span = difference @ np.array([xsec.radius for xsec in analysis.propeller.xsecs])
    alpha = aero["alpha_deg"] - rotor_noise._zero_lift_angle_deg(airfoil)
    layers = airfoil.get_aero_from_neuralfoil(
        alpha_deg=aero["alpha_deg"],
        Re=aero["Re"],
        mach=aero["mach"],
        model_size="small",
    )
    theta_u, H_u = layers["upper_bl_theta_31"] * chord, layers["upper_bl_H_31"]
    theta_l, H_l = layers["lower_bl_theta_31"] * chord, layers["lower_bl_H_31"]
    expected = 0
    for i in range(len(r)):
        section = aeroacoustics.airfoil_self_noise(
            noise["band_frequency"] * doppler[i],
            velocity=aero["velocity"][i],
            chord=chord[i],
            span=span[i],
            alpha_deg=alpha[i],
            displacement_thickness_pressure=H_l[i] * theta_l[i],
            displacement_thickness_suction=H_u[i] * theta_u[i],
            boundary_layer_thickness_pressure=theta_l[i] * (3.15 + 1.72 / (H_l[i] - 1))
            + H_l[i] * theta_l[i],
            boundary_layer_thickness_suction=theta_u[i] * (3.15 + 1.72 / (H_u[i] - 1))
            + H_u[i] * theta_u[i],
            distance=distance[i],
            direction=(
                -np.sin(twist[i]) * n_axis[i] - np.cos(twist[i]) * n_phi[i],
                n_r[i],
                np.cos(twist[i]) * n_axis[i] - np.sin(twist[i]) * n_phi[i],
            ),
            tripped=True,
            tip_alpha_deg=alpha[i] * (i == len(r) - 1),
            trailing_edge_thickness=airfoil.TE_thickness * chord[i],
            trailing_edge_angle_deg=airfoil.TE_angle_deg(),
            speed_of_sound=atmosphere.speed_of_sound(),
            kinematic_viscosity=atmosphere.kinematic_viscosity(),
        )
        expected = expected + doppler[i] * section["mean_square_pressure"]["total"]
    assert noise["broadband_mean_square"][0] == pytest.approx(3 * expected, rel=1e-9)


@pytest.mark.filterwarnings("ignore:The angle of attack")
def test_broadband_azimuths_near_the_chord_lines(monkeypatch):
    """
    At an elevation near the outer blade's twist, the observer passes within a degree of the sections' chord lines,
    where the directivity is sharp: at the default azimuths, every band is within 0.05 dB and the overall level within
    0.01 dB of the trapezoid rule at 512 azimuths, which resolves that degree, while the trapezoid rule at the same
    azimuths is off by over 0.5 dB.
    """
    analysis = hovering_rotor()
    aero = analysis.run()
    elevation = np.radians(9.0)
    observer = onp.array([[1.9 * np.cos(elevation), 0.0, 1.9 * np.sin(elevation)]])

    def noise(**kwargs):
        return asb.RotorNoise(analysis, observer, analysis_results=aero, **kwargs).run()

    default = noise()
    monkeypatch.setattr(rotor_noise, "_DIRECTIVITY_AZIMUTH_RESOLUTION", 1)
    monkeypatch.setattr(rotor_noise, "_DIRECTIVITY_OVERSAMPLING", 1)
    reference, trapezoid = noise(azimuth_resolution=512), noise()
    audible = reference["broadband_SPL"] > np.max(reference["broadband_SPL"]) - 30
    error = np.abs(default["broadband_SPL"] - reference["broadband_SPL"])[audible]
    assert np.max(error) < 0.05
    assert default["OASPL"] == pytest.approx(reference["OASPL"], abs=0.01)
    assert (
        np.max(np.abs(trapezoid["broadband_SPL"] - reference["broadband_SPL"])[audible])
        > 0.5
    )


@pytest.mark.parametrize("ahead", [True, False])
def test_directivity_smooth_on_the_chord_line(ahead):
    """
    BPM's high-frequency directivity in terms of the direction, (1 - n_x) sin(Phi_e)^2, with sin(Phi_e)^2 blended with
    its mean within 1 degree of the chord line, where it has no limit: C1 across the line, ahead of the leading edge and
    behind the trailing edge. Slopes from both sides agree, the PyTorch slope equals them, and the curvature stays
    bounded on a path that passes 1e-4 radians from the line, where that of BPM's own form is of order 1e3 times more.
    """
    torch = pytest.importorskip("torch")
    sign = -1.0 if ahead else 1.0

    def mean_square(s):
        n = np.stack([sign + 0 * s, 1e-4 + 0 * s, s])
        n = n / np.sum(n**2) ** 0.5
        result = aeroacoustics.airfoil_self_noise(
            np.array([2000.0, 8000.0]),
            velocity=40.0,
            chord=0.05,
            span=0.1,
            alpha_deg=4.0,
            displacement_thickness_pressure=4e-4,
            displacement_thickness_suction=8e-4,
            boundary_layer_thickness_pressure=3e-3,
            boundary_layer_thickness_suction=5e-3,
            distance=1.0,
            direction=(n[0], n[1], n[2]),
        )
        return np.sum(result["mean_square_pressure"]["total"])

    h = 1e-6
    scale = mean_square(0.1) / 0.1
    curvature = (mean_square(1e-4) - 2 * mean_square(0.0) + mean_square(-1e-4)) / 1e-8
    assert abs(curvature) < 100 * mean_square(0.1) / 0.1**2
    for s in (0.0, 0.01):
        left = (mean_square(s) - mean_square(s - h)) / h
        right = (mean_square(s + h) - mean_square(s)) / h
        x = torch.tensor(s, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(mean_square(x), x)
        assert left == pytest.approx(right, rel=1e-3, abs=1e-4 * scale)
        assert slope.item() == pytest.approx(
            (left + right) / 2, rel=1e-3, abs=1e-4 * scale
        )


def test_directivity_exactly_bpm_outside_the_cone():
    """Outside 1 degree of the chord line, the directivity from the direction is BPM's published one, from the angles."""
    rng = onp.random.default_rng(0)
    n = rng.normal(size=(3, 400))
    n = n / onp.linalg.norm(n, axis=0)
    n = n[:, n[1] ** 2 + n[2] ** 2 > onp.radians(1.0) ** 2]
    n = onp.concatenate(  # And just outside the cone, ahead and behind
        [
            n,
            [
                [-onp.cos(0.0175), onp.cos(0.0175)],
                [0, 0.3 * onp.sin(0.0175)],
                [onp.sin(0.0175), 0.95 * onp.sin(0.0175)],
            ],
        ],
        axis=1,
    )
    n = n / onp.linalg.norm(n, axis=0)
    options: dict[str, Any] = dict(
        velocity=40.0,
        chord=0.05,
        span=0.1,
        alpha_deg=4.0,
        displacement_thickness_pressure=4e-4,
        displacement_thickness_suction=8e-4,
        boundary_layer_thickness_pressure=3e-3,
        boundary_layer_thickness_suction=5e-3,
        distance=1.0,
        trailing_edge_thickness=5e-4,
        trailing_edge_angle_deg=10.0,
    )
    frequency = onp.array([[500.0], [4000.0], [16000.0]])
    from_direction = aeroacoustics.airfoil_self_noise(
        frequency, direction=tuple(n), **options
    )
    from_angles = aeroacoustics.airfoil_self_noise(
        frequency,
        theta_deg=onp.degrees(onp.arccos(n[0])),
        phi_deg=onp.degrees(onp.arctan2(n[2], n[1])),
        **options,
    )
    for key, value in from_angles["mean_square_pressure"].items():
        assert from_direction["mean_square_pressure"][key] == pytest.approx(
            value, rel=1e-12, abs=0
        )


def test_bluntness_smooth_to_a_sharp_trailing_edge():
    """Bluntness noise goes to zero with the trailing edge's thickness h, at least as h^3, with no NaN at h = 0."""
    torch = pytest.importorskip("torch")

    def mean_square(h):
        result = aeroacoustics.airfoil_self_noise(
            np.array([5000.0, 20000.0]),
            velocity=40.0,
            chord=0.05,
            span=0.1,
            alpha_deg=4.0,
            displacement_thickness_pressure=4e-4,
            displacement_thickness_suction=8e-4,
            boundary_layer_thickness_pressure=3e-3,
            boundary_layer_thickness_suction=5e-3,
            distance=1.0,
            trailing_edge_thickness=h,
            trailing_edge_angle_deg=10.0,
        )
        return np.sum(result["mean_square_pressure"]["bluntness"])

    assert mean_square(0.0) == 0
    assert mean_square(1e-6) < 1e-6 * mean_square(1e-4)
    assert mean_square(2e-6) / mean_square(1e-6) > 2**3
    h = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(mean_square(h), h)
    assert slope.item() == 0


def test_broadband_smooth_across_zero_angle():
    """At one station, the broadband noise is C1 in the section's angle where it crosses zero, and at BPM's blends
    0.5 degree to each side, where the sides change roles."""
    torch = pytest.importorskip("torch")
    analysis = asb.BladeElementMomentum(
        make_rotor(chord=0.03),
        asb.OperatingPoint(velocity=0),
        6000,
        radial_resolution=1,
    )
    aero = analysis.run()

    def mean_square(alpha_deg):
        results = {
            **aero,
            "alpha_deg": np.reshape(alpha_deg, (1,)),
            "CL": np.reshape(2 * np.pi * np.radians(alpha_deg), (1,)),
        }
        noise = asb.RotorNoise(
            analysis,
            observer_positions=onp.array([[-0.5, 0.3, 1.5]]),
            analysis_results=results,
            azimuth_resolution=8,
        ).run()
        return np.sum(noise["broadband_mean_square"])

    h = 1e-5
    for alpha in (-0.5, 0.0, 0.5):
        left = (mean_square(alpha) - mean_square(alpha - h)) / h
        right = (mean_square(alpha + h) - mean_square(alpha)) / h
        x = torch.tensor(alpha, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(mean_square(x), x)
        assert left == pytest.approx(right, rel=1e-3)
        assert slope.item() == pytest.approx((left + right) / 2, rel=1e-4)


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
    assert both["tone_SPL"].shape == (2, 3, 4)
    assert both["tonal_OASPL"].shape == (2, 3)
    for i in range(2):
        one = asb.RotorNoise(
            analysis=asb.BladeElementMomentum(
                rotor, asb.OperatingPoint(velocity=velocities[i]), rpms[i]
            ),
            observer_positions=observers,
            n_harmonics=4,
        ).run()
        for key, value in one.items():
            if key != "band_frequency":
                assert both[key][i] == pytest.approx(value, rel=1e-9)


# The derivatives by the rpm and by the chord, through `BladeElementMomentum`, with PyTorch: see the case "rotor_noise" of
# `test_pytorch.py`.


def test_in_an_optimization():
    """
    The quietest chord for a thrust: the levels in `Opti` are those of numbers at the optimum, and with numbers, other chords
    (at the rpm for the same thrust) are louder.
    """
    observers = onp.array([[0.3, 0, 2]])
    opti = asb.Opti()
    chord = opti.variable(init_guess=0.025, lower=0.01, upper=0.05)
    rpm = opti.variable(init_guess=6000, lower=2000, upper=12000)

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


def zawodny_2016_analysis():
    """
    The APC 11x4.7 SF rotor of Zawodny, Boyd and Burley, AHS Forum 72, 2016 (NTRS 20160009054), in hover at 3600, 4200
    and 4800 rpm: blades from the UIUC Propeller Database, as NACA 4412 blades. See `studies/RotorTonalNoise`.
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
    return asb.BladeElementMomentum(
        rotor, asb.OperatingPoint(velocity=0), np.array([3600.0, 4200.0, 4800.0])
    )


def test_against_zawodny_2016():
    """
    The blade passing tone at 1.905 m, digitized from Fig. 16(a), at the thrust of `BladeElementMomentum`.
    """
    theta = np.radians([45, 22.5, 0, -22.5, -45])  # From the rotor's plane, upwards
    observers = 1.905 * np.stack([np.cos(theta), 0 * theta, np.sin(theta)], axis=1)
    measured = np.array(
        [
            [40.9, 45.1, 47.0, 46.6, 41.9],  # 3600 rpm
            [42.9, 48.2, 50.8, 51.8, 49.0],  # 4200 rpm
            [49.1, 53.6, 56.4, 57.0, 54.4],  # 4800 rpm
        ]
    )
    noise = asb.RotorNoise(
        analysis=zawodny_2016_analysis(),
        observer_positions=observers,
        n_harmonics=1,
        broadband=False,
    ).run()
    error = noise["tone_SPL"][:, :, 0] - measured
    assert np.mean(error) == pytest.approx(-1.2, abs=0.1)
    assert np.min(error) == pytest.approx(-3.5, abs=0.1)
    assert np.max(error) == pytest.approx(0.2, abs=0.1)


def test_broadband_against_zawodny_2016():
    """
    The broadband noise at 1.905 m and 45 degrees below the plane (Fig. 18), and the overall levels at the five
    microphones (Fig. 12(a), with the motor), digitized; see `studies/RotorTonalNoise`. The errors as they are.
    """
    measured_spectrum = np.array(
        [
            [37.7, 40.3, 40.9, 39.9, 40.5, 39.3, 39.3, 36.5, 37.3, 39.0, 39.8, 39.6, 38.1, 36.1, 40.7, 35.6, 31.6, 32.0],
            [35.1, 38.8, 39.9, 38.8, 40.1, 39.6, 40.6, 39.7, 41.5, 43.8, 44.4, 44.5, 44.9, 44.1, 44.1, 41.7, 39.9, 39.2],
            [36.2, 39.9, 42.7, 39.9, 41.6, 41.2, 42.4, 45.9, 43.6, 45.4, 48.6, 46.6, 47.9, 47.0, 47.5, 47.8, 42.9, 41.3],
        ]
    ).T  # fmt: skip
    measured_OASPL = np.array(
        [[51.8, 56.6, 58.0], [52.6, 55.5, 57.9], [52.0, 55.3, 59.1], [53.4, 58.3, 60.6], [54.3, 58.8, 60.7]]
    )  # fmt: skip
    measured_dBA = np.array(
        [[50.5, 55.4, 56.2], [51.1, 53.7, 55.3], [49.7, 52.7, 55.3], [51.9, 56.4, 56.9], [54.0, 57.7, 58.8]]
    )  # fmt: skip
    analysis = zawodny_2016_analysis()
    aero = analysis.run()
    theta = np.radians([45, 22.5, 0, -22.5, -45])
    observers = 1.905 * np.stack([np.cos(theta), 0 * theta, np.sin(theta)], axis=1)
    with pytest.warns(
        UserWarning, match="stall angle"
    ):  # Most of the blade is near or past BPM's stall
        spectrum = asb.RotorNoise(
            analysis,
            observer_positions=observers[-1:],
            analysis_results=aero,
            band_frequencies=aeroacoustics.third_octave_band_centers(630, 31500),
        ).run()["broadband_SPL"][:, 0].T
    error = spectrum - measured_spectrum
    assert np.mean(error) == pytest.approx(-9.3, abs=0.1)
    assert np.sqrt(np.mean(error**2)) == pytest.approx(14.2, abs=0.1)
    with pytest.warns(UserWarning, match="stall angle"):
        noise = asb.RotorNoise(
            analysis, observer_positions=observers, analysis_results=aero
        ).run()
    assert np.mean(noise["OASPL"].T - measured_OASPL) == pytest.approx(-2.4, abs=0.1)
    assert np.mean(noise["dBA"].T - measured_dBA) == pytest.approx(-3.1, abs=0.1)
