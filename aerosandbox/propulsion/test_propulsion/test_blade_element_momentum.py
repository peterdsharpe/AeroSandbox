from typing import TypedDict

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
import aerosandbox.tools.units as u
import pytest
import warnings

##### Reference data: wind tunnel tests and measured geometries of the UIUC Propeller Database.
# J. B. Brandt, R. W. Deters, G. K. Ananda, O. D. Dantsker, and M. S. Selig, UIUC Propeller Database, Volumes 1
# and 2, University of Illinois at Urbana-Champaign. https://m-selig.ae.illinois.edu/props/propDB.html

# Clark Y with the thickness of the UIUC's file "nr640_thick.txt". For the hub, it has none; 0.4 is an assumption.
clark_y = asb.Airfoil("clarky")
nr640_thickness = [0.40, 0.40, 0.40, 0.3671, 0.2439, 0.1786, 0.1402, 0.1194, 0.1092]
nr640_thickness += [
    0.1027,
    0.0967,
    0.0929,
    0.0895,
    0.0869,
    0.0844,
    0.0825,
    0.0812,
    0.08,
]

# Table 4 of Deters, Ananda and Selig, "Reynolds Number Effects on the Performance of Small-Scale Propellers",
# AIAA 2014-2151 (every other point)
sda1075 = asb.Airfoil(
    "SDA1075",
    coordinates=np.array(
        [
            [1.000137, 0.005557],
            [0.986424, 0.007201],
            [0.948605, 0.012241],
            [0.889621, 0.019963],
            [0.813012, 0.030409],
            [0.723430, 0.042837],
            [0.625945, 0.055764],
            [0.525145, 0.067169],
            [0.425168, 0.075411],
            [0.329814, 0.079200],
            [0.242417, 0.077694],
            [0.165758, 0.070588],
            [0.101982, 0.058221],
            [0.052643, 0.041731],
            [0.018960, 0.023081],
            [0.001894, 0.005047],
            [0.000280, -0.001921],
            [0.015056, -0.014217],
            [0.050355, -0.025609],
            [0.104265, -0.034146],
            [0.175126, -0.039253],
            [0.260479, -0.040926],
            [0.357073, -0.039554],
            [0.460985, -0.035812],
            [0.567727, -0.030638],
            [0.672308, -0.025029],
            [0.769510, -0.019711],
            [0.854396, -0.015105],
            [0.922559, -0.011366],
            [0.970411, -0.008207],
            [0.996295, -0.005793],
            [0.999851, -0.005553],
        ]
    ),
)

# The sections of APC propellers are close to a NACA 4412, scaled in thickness; from APC's file "10x7E-PERF.PE0".
# https://www.apcprop.com/technical-information/file-downloads/
apc_thickness = [0.217, 0.178, 0.150, 0.131, 0.119, 0.113, 0.110, 0.107, 0.105]
apc_thickness += [0.104, 0.102, 0.101, 0.100, 0.100, 0.099, 0.099, 0.100, 0.100]

# For each: diameter [inches], geometry (radius / R, chord / R, twist [deg]), airfoils, rpm, and measurements as
# (J, CT, CP).
class PropellerData(TypedDict):
    diameter: float
    geometry: str
    airfoils: list[asb.Airfoil]
    rpm: float
    measurements: list[tuple[float, float, float]]
    tolerance: float


propellers: dict[str, PropellerData] = {
    "NR640 9 inch, 15 deg": PropellerData(
        diameter=9,
        geometry="""
            0.15  0.1203  41.485
            0.20  0.0997  41.959
            0.25  0.1037  38.003
            0.30  0.1135  34.919
            0.35  0.1269  32.002
            0.40  0.1396  28.322
            0.45  0.1495  25.295
            0.50  0.1538  22.834
            0.55  0.1528  20.955
            0.60  0.1487  19.460
            0.65  0.1419  18.171
            0.70  0.1333  17.184
            0.75  0.1237  16.359
            0.80  0.1131  15.784
            0.85  0.1013  15.273
            0.90  0.0882  14.607
            0.95  0.0672  13.382
            1.00  0.0185  9.369
        """,
        airfoils=[
            asb.Airfoil(f"clarky-{t}", clark_y.coordinates * np.array([1, t / 0.117]))
            for t in nr640_thickness
        ],
        rpm=6000,
        measurements=[
            (0, 0.0885, 0.0371),
            (0.210, 0.0753, 0.0387),
            (0.418, 0.0503, 0.0338),
            (0.471, 0.0417, 0.0306),
        ],
        tolerance=0.05,
    ),
    "DA4002 9x4.76": PropellerData(
        diameter=9,
        geometry="""
            0.15  0.1253  44.221
            0.20  0.1158  41.639
            0.25  0.1478  36.819
            0.30  0.1731  33.254
            0.35  0.1803  30.176
            0.40  0.1801  26.971
            0.45  0.1799  24.301
            0.50  0.1808  22.390
            0.55  0.1815  20.638
            0.60  0.1812  19.079
            0.65  0.1812  17.795
            0.70  0.1811  16.653
            0.75  0.1808  15.719
            0.80  0.1813  14.945
            0.85  0.1815  14.224
            0.90  0.1812  13.675
            0.95  0.1493  11.870
            1.00  0.0045  8.130
        """,
        airfoils=[sda1075] * 18,
        rpm=5000,
        measurements=[
            (0, 0.1123, 0.0506),
            (0.248, 0.0856, 0.0474),
            (0.376, 0.0665, 0.0426),
        ],
        tolerance=0.13,
    ),
    "APC Thin Electric 11x5.5": PropellerData(
        diameter=11,
        geometry="""
            0.15  0.124  41.11
            0.20  0.146  41.01
            0.25  0.167  34.01
            0.30  0.180  28.76
            0.35  0.188  24.78
            0.40  0.190  21.70
            0.45  0.189  19.40
            0.50  0.184  17.65
            0.55  0.175  16.19
            0.60  0.164  15.03
            0.65  0.151  14.10
            0.70  0.136  13.26
            0.75  0.121  12.61
            0.80  0.105  12.00
            0.85  0.090  11.34
            0.90  0.077  10.55
            0.95  0.053  9.33
            1.00  0.029  8.07
        """,
        airfoils=[asb.Airfoil(f"naca44{100 * t:02.0f}") for t in apc_thickness],
        rpm=6000,
        measurements=[
            (0, 0.0890, 0.0319),
            (0.220, 0.0747, 0.0346),
            (0.395, 0.0393, 0.0251),
            (0.438, 0.0320, 0.0222),
        ],
        tolerance=0.12,
    ),
}


@pytest.mark.parametrize("name", propellers)
def test_against_wind_tunnel(name):
    """
    Compares CT and CP with wind tunnel data, from static thrust to near the best efficiency. The tolerance is the
    accuracy reached. Beyond that, thrust gets small, so its relative error gets large: near the best efficiency, 1
    degree of twist changes it by about 20%, and the measured twist is not more accurate than that. So, the
    points of the DA4002 9x4.76 stop at J = 0.376, before its best efficiency at J = 0.50, where the CT computed is 18%
    too high.
    """
    data = propellers[name]
    radius = data["diameter"] * u.inch / 2
    geometry = np.array(data["geometry"].split(), dtype=float).reshape(-1, 3)
    J, CT, CP = np.array(data["measurements"]).T

    propeller = asb.Propeller(
        n_blades=2,
        xsecs=[
            asb.PropellerXSec(
                radius=r * radius, chord=c * radius, twist_deg=b, airfoil=af
            )
            for (r, c, b), af in zip(geometry, data["airfoils"], strict=True)
        ],
    )
    aero = asb.BladeElementMomentum(
        propeller=propeller,
        op_point=asb.OperatingPoint(velocity=J * data["rpm"] / 60 * 2 * radius),
        rpm=data["rpm"],
    ).run()

    np.testing.assert_allclose(aero["J"], J)
    np.testing.assert_allclose(aero["CT"], CT, rtol=data["tolerance"])
    np.testing.assert_allclose(aero["CP"], CP, rtol=data["tolerance"])


def make_propeller(pitch: float = 0.15, **kwargs) -> asb.Propeller:
    """
    A 25 cm propeller for tests that need no accuracy. Its airfoil is quick to analyze.
    """
    return asb.Propeller.from_diameter_and_pitch(
        0.25, pitch, airfoil=asb.KulfanAirfoil("naca4412"), **kwargs
    )


class IdealAirfoil(asb.Airfoil):
    """
    An airfoil with the lift of a flat plate, and no drag.
    """

    def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
        return {"CL": 2 * np.pi * np.sind(alpha_deg), "CD": 0 * alpha_deg}


def make_ideal_rotor(tip_twist: float) -> asb.Propeller:
    """
    A rotor of radius 1 m and solidity 0.1, with "ideal twist" (inversely proportional to the radius), which gives a
    uniform induced velocity. It has so many blades that tip losses vanish.
    """
    n_blades = 10_000
    return asb.Propeller(
        n_blades=n_blades,
        xsecs=[
            asb.PropellerXSec(
                radius=r,
                chord=0.1 * np.pi / n_blades,
                twist_deg=tip_twist / r,
                airfoil=IdealAirfoil("naca0012"),
            )
            for r in np.linspace(0.1, 1, 60)
        ],
    )


def test_hover_against_closed_form():
    """
    Compares with the closed-form solution for the hover of a rotor with ideal twist: Leishman, "Principles of
    Helicopter Aerodynamics", 2nd ed., 2006, Section 3.3.

    With the inflow ratio L = v / (omega * R), lift slope a, and solidity s:

        dCT/dr = s * a / 2 * (tip_twist - L) * r  (blade elements)  ==  4 * L^2 * r  (momentum)

    where CT = T / (rho * A * (omega * R)^2). The power is then ideal: T * v.
    """
    tip_twist, solidity, omega = 1.0, 0.1, 100.0
    aero = asb.BladeElementMomentum(
        propeller=make_ideal_rotor(tip_twist),
        op_point=asb.OperatingPoint(velocity=0),
        rpm=omega * 30 / np.pi,
    ).run()

    k = solidity * 2 * np.pi / 8
    L = (-k + np.sqrt(k**2 + 4 * k * np.radians(tip_twist))) / 2
    rho = asb.Atmosphere().density()
    thrust = 2 * rho * np.pi * (1**2 - 0.1**2) * (L * omega) ** 2

    outer = aero["r"] > 0.3  # Closed form assumes small angles
    np.testing.assert_allclose(
        aero["axial_induced_velocity"][outer], L * omega, rtol=0.005
    )
    assert aero["thrust"] == pytest.approx(thrust, rel=0.005)
    assert aero["power"] == pytest.approx(thrust * L * omega, rel=0.01)
    assert aero["figure_of_merit"] == pytest.approx(
        np.sqrt(1 - 0.1**2), rel=0.01
    )  # Less than 1, because of the disk area that the hub takes


def test_efficiency_approaches_froude_limit():
    """
    Without drag and tip losses, at a low advance ratio (so with little swirl), and with a uniform induced velocity, the
    efficiency is that of an ideal actuator disk. With drag, it must be lower.
    """

    def ideal_efficiency(aero, area, V):
        q = 0.5 * asb.Atmosphere().density() * V**2
        return 2 / (1 + np.sqrt(1 + aero["thrust"] / (q * area)))

    op_point = asb.OperatingPoint(velocity=np.array([0.5, 1, 1.5]))
    aero = asb.BladeElementMomentum(
        make_ideal_rotor(tip_twist=2), op_point, rpm=1000
    ).run()
    area = np.pi * (1**2 - 0.1**2)
    limit = ideal_efficiency(aero, area, op_point.velocity)
    np.testing.assert_allclose(aero["efficiency"], limit, rtol=0.01)

    op_point = asb.OperatingPoint(velocity=np.linspace(1, 12, 5))
    propeller = make_propeller()
    aero = asb.BladeElementMomentum(propeller, op_point, rpm=7000).run()
    limit = ideal_efficiency(aero, propeller.xsec_area(), op_point.velocity)
    assert np.all(aero["thrust"] > 0)
    assert np.all(aero["efficiency"] < limit)


def test_arrays_and_scalars_agree():
    propeller = make_propeller()
    velocity = np.array([0, 15, 40])  # From hover to windmilling
    rpm = np.array([5000, 6000, 4000])
    aero = asb.BladeElementMomentum(
        propeller, asb.OperatingPoint(velocity=velocity), rpm, radial_resolution=2
    ).run()
    n_stations = len(aero["r"])
    assert aero["thrust"].shape == (3,)
    assert aero["alpha_deg"].shape == (3, n_stations)
    assert aero["power"][2] < 0  # It windmills

    # The totals belong to the distributions. The coefficients are those of the UIUC Propeller Database.
    n, rho, diameter = rpm / 60, asb.Atmosphere().density(), 0.25
    edges = [xsec.radius for xsec in propeller.xsecs]
    dr = np.repeat(np.diff(edges) / 2, 2)  # 2 stations in each section
    for total, distribution in [
        ("thrust", "thrust_per_length"),
        ("torque", "torque_per_length"),
    ]:
        assert aero[total] == pytest.approx(2 * aero[distribution] @ dr)
    assert aero["power"] == pytest.approx(2 * np.pi * n * aero["torque"])
    assert aero["J"] == pytest.approx(velocity / (n * diameter))
    assert aero["CT"] == pytest.approx(aero["thrust"] / (rho * n**2 * diameter**4))
    assert aero["CP"] == pytest.approx(aero["power"] / (rho * n**3 * diameter**5))
    assert aero["CQ"] == pytest.approx(aero["torque"] / (rho * n**2 * diameter**5))
    assert aero["efficiency"][1] == pytest.approx(
        (aero["J"] * aero["CT"] / aero["CP"])[1]
    )
    assert aero["alpha_deg"] + aero["phi_deg"] == pytest.approx(
        np.ones((3, 1)) * aero["twist_deg"]
    )

    for i in range(3):
        aero_i = asb.BladeElementMomentum(
            propeller,
            asb.OperatingPoint(velocity=velocity[i]),
            rpm[i],
            radial_resolution=2,
        ).run()
        assert np.ndim(aero_i["thrust"]) == 0
        assert aero_i["alpha_deg"].shape == (n_stations,)
        assert aero_i["thrust"] == pytest.approx(aero["thrust"][i])
        assert aero_i["power"] == pytest.approx(aero["power"][i])
        np.testing.assert_allclose(aero_i["alpha_deg"], aero["alpha_deg"][i], atol=1e-6)


def test_only_axial_velocity_counts():
    """
    Turning the propeller together with the wind changes nothing.
    """
    op_point = asb.OperatingPoint(
        velocity=10, alpha_deg=np.array([30, 90]), beta_deg=20
    )
    reference = asb.BladeElementMomentum(
        make_propeller(),
        asb.OperatingPoint(velocity=10),
        rpm=5000,
    ).run()
    for i in range(2):
        wind = op_point[i].compute_freestream_direction_geometry_axes()
        aero = asb.BladeElementMomentum(
            make_propeller(xyz_normal=-2 * wind),
            op_point[i],
            rpm=5000,
        ).run()
        assert aero["thrust"] == pytest.approx(reference["thrust"])


def test_solves_everywhere():
    """
    The solver converges for any propeller, from hover to a propeller that hardly turns, including stalled blades,
    and the solution satisfies the momentum equations.
    """
    velocity, rpm = [
        x.ravel() for x in np.meshgrid([0, 0.1, 10, 100], [10, 1000, 10000])
    ]
    for pitch in [0.02, 0.2, 1.0]:
        propeller = make_propeller(pitch)
        aero = asb.BladeElementMomentum(
            propeller, asb.OperatingPoint(velocity=velocity), rpm, model_size="xsmall"
        ).run()
        assert all(
            np.all(np.isfinite(aero[k])) for k in ("thrust", "power", "alpha_deg")
        )

        # Axial momentum: thrust = mass flow * final induced velocity, with a tip loss factor of at most 1
        r = aero["r"]
        u_i = aero["axial_induced_velocity"]
        rho = asb.Atmosphere().density()
        max_thrust = 4 * np.pi * r * rho * np.abs(velocity[:, None] + u_i) * np.abs(u_i)
        assert np.all(2 * np.abs(aero["thrust_per_length"]) <= max_thrust + 1e-6)
        assert np.all(aero["thrust_per_length"] * u_i >= -1e-9)

        # Angular momentum, likewise. The air swirls in the direction of rotation if the shaft drives it.
        swirl = aero["swirl_velocity"]
        max_torque = max_thrust / np.maximum(np.abs(u_i), 1e-30) * r * np.abs(swirl)
        assert np.all(2 * np.abs(aero["torque_per_length"]) <= max_torque + 1e-6)
        assert np.all(aero["torque_per_length"] * swirl >= -1e-9)


@pytest.mark.parametrize("model_size, alpha_deg", [("small", 13.906), ("large", 13.676)])
def test_takes_the_attached_solution(model_size, alpha_deg):
    """
    Near stall, a station can have three solutions within 5 degrees; numbers give the one nearest to zero angle of
    attack, at 13.9 degrees here, not the stalled one at 19.0 degrees, which a coarse search finds. With "large",
    the solution of that size next to it.
    """
    aero = asb.BladeElementMomentum(
        asb.Propeller.from_diameter_and_pitch(0.4063, 0.3420),
        asb.OperatingPoint(asb.Atmosphere(altitude=753.8), velocity=8.628),
        rpm=9827.6,
        model_size=model_size,
    ).run()
    assert aero["alpha_deg"][1] == pytest.approx(alpha_deg, abs=0.01)


def test_warns_in_hard_braking():
    """
    A flat, wide-bladed propeller that spins fast in a wind is a heavily loaded turbine.
    """
    with pytest.warns(UserWarning, match="brakes so hard"):
        asb.BladeElementMomentum(
            make_propeller(0.005, n_blades=6),
            asb.OperatingPoint(velocity=20),
            rpm=10_000,
        ).run()

    with warnings.catch_warnings():  # But not at rest, even if it blows air forwards
        warnings.simplefilter("error", UserWarning)
        aero = asb.BladeElementMomentum(
            make_propeller(-0.15),
            asb.OperatingPoint(velocity=0),
            rpm=5000,
        ).run()
    assert aero["thrust"] < 0


def test_gradients_in_opti():
    """
    Compares the total derivatives of a sum of thrust and power, as the optimizer sees them, with finite differences.
    """

    def analyze(V, rpm, chord_factor, twist_offset, **kwargs):
        propeller = make_propeller()
        for xsec in propeller.xsecs:
            xsec.chord = xsec.chord * chord_factor
            xsec.twist_deg = xsec.twist_deg + twist_offset
        return asb.BladeElementMomentum(
            propeller,
            asb.OperatingPoint(velocity=V),
            rpm,
            model_size="small",
            **kwargs,
        ).run()

    x0 = np.array([8.0, 6000.0, 1.0, 0.0])
    steps = np.array([1e-3, 1e-1, 1e-4, 1e-3])

    def get_objective(aero):
        return aero["thrust"] + aero["power"] / 10

    opti = asb.Opti()
    x = [opti.variable(init_guess=value) for value in x0]
    opti.subject_to([xi == value for xi, value in zip(x, x0)])
    aero = analyze(*x, opti=opti)
    opti.minimize(get_objective(aero))
    sol = opti.solve(verbose=False)

    reference = analyze(*x0)
    assert sol(aero["thrust"]) == pytest.approx(reference["thrust"], rel=1e-6)
    assert sol(aero["power"]) == pytest.approx(reference["power"], rel=1e-6)

    # At the optimum, the multiplier of (x == value) is minus the derivative with respect to the value
    gradient = -sol(opti.lam_g)[:4]

    for i in range(4):
        dx = steps * (np.arange(4) == i)
        finite_difference = (
            get_objective(analyze(*(x0 + dx))) - get_objective(analyze(*(x0 - dx)))
        ) / (2 * steps[i])
        assert gradient[i] == pytest.approx(finite_difference, rel=1e-3)


@pytest.mark.parametrize("pitch, initial_rpm", [(4.5, 3166), (4.5, 12664), (5, 2976)])
def test_opti_converges_from_bad_guess(pitch, initial_rpm):
    """
    Finds the rpm for a wanted thrust, from 0.5 and 2 times the right rpm. At the lower guesses, the propeller
    windmills, with stalled blades.
    """
    propeller = asb.Propeller.from_diameter_and_pitch(10 * u.inch, pitch * u.inch)
    op_point = asb.OperatingPoint(velocity=10)

    opti = asb.Opti()
    rpm = opti.variable(init_guess=initial_rpm, lower=100)
    aero = asb.BladeElementMomentum(propeller, op_point, rpm, opti=opti).run()
    opti.subject_to(aero["thrust"] == 2)
    sol = opti.solve(verbose=False, max_iter=50)

    # The solver may end at another solution of a station near stall, so allow for 2%
    check = asb.BladeElementMomentum(propeller, op_point, sol(rpm)).run()
    assert check["thrust"] == pytest.approx(2, rel=0.02)


def test_analyze_solves_the_inflow_angles_with_the_rpm_held():
    """
    The inflow angles, declared in `run()`, are states, which `opti.analyze()` solves for with the rpm held: the thrust is
    that of the problem solved with the rpm fixed there. They were held at their guesses, without a word (3.07 N).
    """
    propeller = asb.Propeller.from_diameter_and_pitch(10 * u.inch, 5 * u.inch)
    op_point = asb.OperatingPoint(velocity=10)

    def build(fixed: bool) -> tuple[asb.Opti, dict]:
        opti = asb.Opti()
        rpm = opti.variable(init_guess=6000, lower=1000, name="rpm")
        aero = asb.BladeElementMomentum(propeller, op_point, rpm, opti=opti).run()
        opti.subject_to(rpm == 6000 if fixed else aero["thrust"] == 2)
        opti.minimize(aero["power"])
        return opti, aero

    opti, aero = build(fixed=False)
    assert [(v.name, v.is_state) for v in opti._variables] == [("rpm", False), ("phi_deg", True)]
    fixed, aero_fixed = build(fixed=True)
    expected = fixed.solve(verbose=False)(aero_fixed["thrust"])
    assert opti.analyze()(aero["thrust"]) == pytest.approx(expected, rel=1e-6)
    assert expected == pytest.approx(asb.BladeElementMomentum(propeller, op_point, 6000).run()["thrust"], rel=1e-2)


def test_design_optimization():
    """
    Designs the chord, the twist and the rpm for the least power at a given thrust, starting from a standard propeller.
    """
    op_point = asb.OperatingPoint(velocity=15)
    radii = np.linspace(0.02, 0.125, 5)
    airfoil = asb.Airfoil("naca4412")

    opti = asb.Opti()
    rpm = opti.variable(init_guess=6000, lower=3000, upper=9000)
    chords = opti.variable(init_guess=0.02 * np.ones(5), lower=0.005)
    twists = opti.variable(
        init_guess=np.degrees(np.arctan2(0.035, radii)), lower=0, upper=90
    )
    propeller = asb.Propeller(
        xsecs=[
            asb.PropellerXSec(radii[i], chords[i], twist_deg=twists[i], airfoil=airfoil)
            for i in range(5)
        ]
    )
    kwargs = dict(radial_resolution=3, model_size="small")
    aero = asb.BladeElementMomentum(propeller, op_point, rpm, opti=opti, **kwargs).run()
    opti.subject_to([aero["thrust"] == 2, np.diff(chords) < 0.02])
    opti.minimize(aero["power"] / 30)
    sol = opti.solve(verbose=False, max_iter=200)

    # Check the optimum with the standalone solver
    check = asb.BladeElementMomentum(sol(propeller), op_point, sol(rpm), **kwargs).run()
    assert check["thrust"] == pytest.approx(2, rel=1e-5)
    assert check["power"] == pytest.approx(sol(aero["power"]), rel=1e-5)

    ideal_efficiency = 2 / (
        1 + np.sqrt(1 + 2 / (0.5 * 1.225 * 15**2 * np.pi * 0.125**2))
    )
    assert 0.7 < check["efficiency"] < ideal_efficiency


def test_bad_inputs_fail_loudly():
    propeller = make_propeller()
    op_point = asb.OperatingPoint(velocity=10)

    with pytest.raises(ValueError, match="rpm"):
        asb.BladeElementMomentum(propeller, op_point, rpm=-5000).run()
    with pytest.raises(ValueError, match="finite"):
        asb.BladeElementMomentum(
            propeller, asb.OperatingPoint(velocity=np.nan), rpm=5000
        ).run()
    with pytest.raises(ValueError, match="backwards"):
        asb.BladeElementMomentum(
            make_propeller(xyz_normal=[1, 0, 0]),
            op_point,
            rpm=5000,
        ).run()
    with pytest.raises(ValueError, match="no solution of the momentum equations"):
        asb.BladeElementMomentum(make_propeller(-0.1), op_point, rpm=10).run()
    with pytest.raises(ValueError, match="increase"):
        asb.BladeElementMomentum(
            asb.Propeller(xsecs=propeller.xsecs[::-1]), op_point, rpm=5000
        ).run()

    opti = asb.Opti()  # A variable knows the problem that it belongs to
    rpm = opti.variable(init_guess=5000)
    assert asb.BladeElementMomentum(propeller, op_point, rpm=rpm).opti is opti


def test_many_operating_points_at_once():
    """The result for an operating point does not depend on the others. (Large arrays are solved in parts.)"""

    def run(velocity):
        return asb.BladeElementMomentum(
            propeller=asb.Propeller.from_diameter_and_pitch(0.25, 0.2),
            op_point=asb.OperatingPoint(velocity=velocity),
            rpm=6000,
            model_size="xsmall",
        ).run()

    velocities = np.linspace(0, 20, 60)
    together = run(velocities)
    for i in (0, 30, 59):
        alone = run(velocities[i])
        assert together["thrust"][i] == pytest.approx(alone["thrust"], rel=1e-6)
        assert together["phi_deg"][i] == pytest.approx(alone["phi_deg"], abs=1e-6)


def test_a_grid_of_operating_points():
    """
    A batch of any shape, here speeds by rpm (2, 3), gives its flat batch, reshaped with the stations last, and single
    points to rounding: with numbers, in an optimization, and with PyTorch and JAX (also in `jax.jit()`, whose finite
    check folds into NaN), with finite gradients.
    """
    propeller = make_propeller()
    velocity, rpm = np.array([[5.0], [12.0]]), np.array([5000.0, 6000.0, 7000.0])

    def run(velocity, rpm, **kwargs):
        return asb.BladeElementMomentum(
            propeller,
            asb.OperatingPoint(velocity=velocity),
            rpm,
            radial_resolution=2,
            model_size="xsmall",
            **kwargs,
        ).run()

    grid = run(velocity, rpm)
    n_stations = len(grid["r"])
    assert np.shape(grid["thrust"]) == (2, 3)
    assert np.shape(grid["phi_deg"]) == (2, 3, n_stations)
    V, rpms = np.broadcast_arrays(velocity, rpm)
    flat = run(V.ravel(), rpms.ravel())
    for key in ("thrust", "power", "phi_deg", "CL"):
        assert np.array_equal(np.reshape(grid[key], np.shape(flat[key])), flat[key])
    for i, j in np.ndindex(2, 3):
        point = run(V[i, j], rpms[i, j])
        assert grid["thrust"][i, j] == pytest.approx(point["thrust"], rel=1e-6)
        assert grid["phi_deg"][i, j] == pytest.approx(point["phi_deg"], abs=1e-6)

    opti = asb.Opti()
    rpm_variable = opti.variable(init_guess=0.9 * rpm)
    aero = run(velocity, rpm_variable, opti=opti)
    opti.subject_to(rpm_variable == rpm)
    sol = opti.solve(verbose=False)
    assert np.shape(sol(aero["phi_deg"])) == (2, 3, n_stations)
    assert sol(aero["thrust"]) == pytest.approx(grid["thrust"], rel=1e-6)

    torch = pytest.importorskip("torch")
    rpm_tensor = torch.tensor(rpm, requires_grad=True)
    thrust = run(torch.tensor(velocity), rpm_tensor)["thrust"]
    assert thrust.detach().numpy() == pytest.approx(grid["thrust"], rel=1e-9)
    (gradient,) = torch.autograd.grad(thrust.sum(), rpm_tensor)
    assert np.all(np.isfinite(gradient.numpy())) and np.all(gradient.numpy() > 0)

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        get_thrust = jax.jit(
            jax.value_and_grad(lambda rpm: jax.numpy.sum(run(velocity, rpm)["thrust"]))
        )
        value, jax_gradient = get_thrust(jax.numpy.asarray(rpm))
        assert float(value) == pytest.approx(np.sum(grid["thrust"]), rel=1e-9)
        assert np.asarray(jax_gradient) == pytest.approx(gradient.numpy(), rel=1e-6)
        value, _ = get_thrust(jax.numpy.asarray(-rpm))  # Must be positive
        assert np.isnan(float(value))


def test_a_batch_of_one_keeps_its_axis():
    """In every library, also in `jax.jit()` and in an optimization, a batch of one keeps its axis."""
    propeller = make_propeller()

    def get_shapes(rpm, **kwargs):
        aero = asb.BladeElementMomentum(
            propeller,
            asb.OperatingPoint(velocity=np.array([5.0])),
            rpm,
            radial_resolution=2,
            model_size="xsmall",
            **kwargs,
        ).run()
        return aero, (tuple(np.shape(aero["thrust"])), tuple(np.shape(aero["CL"])))

    expected = ((1,), (1, 2 * (len(propeller.xsecs) - 1)))
    assert get_shapes(6000.0)[1] == expected

    opti = asb.Opti()
    rpm = opti.variable(init_guess=6000.0)
    aero, shapes = get_shapes(rpm, opti=opti)
    opti.subject_to(rpm == 6000)
    sol = opti.solve(verbose=False)
    assert shapes == expected
    assert (np.shape(sol(aero["thrust"])), np.shape(sol(aero["CL"]))) == expected

    torch = pytest.importorskip("torch")
    assert get_shapes(torch.tensor(6000.0))[1] == expected

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        assert get_shapes(jax.numpy.asarray(6000.0))[1] == expected
        thrust, CL = jax.jit(
            lambda rpm: [get_shapes(rpm)[0][k] for k in ("thrust", "CL")]
        )(jax.numpy.asarray(6000.0))
    assert (np.shape(thrust), np.shape(CL)) == expected
