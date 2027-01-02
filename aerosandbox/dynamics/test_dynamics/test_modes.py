import warnings
from itertools import combinations
from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.tools import units as u


def eigenvalue(mode):
    return mode["eigenvalue_real"] + 1j * mode["eigenvalue_imag"]


def make_random_airplanes(N, seed=0):
    """
    Make the arguments of `get_modes()` for N random airplanes, from model airplanes to airliners.

    Many are unstable: some have too little tail volume, others an extreme dihedral effect.
    """
    rng = onp.random.default_rng(seed)

    def uniform(low, high):
        return rng.uniform(low, high, N)

    b = np.exp(uniform(-0.7, 4))
    AR = uniform(3, 25)
    S = b**2 / AR
    CL = uniform(0.1, 1.6)
    CLa = 2 * np.pi * AR / (AR + 2.4)
    op_point = asb.OperatingPoint(
        velocity=np.exp(uniform(1.8, 5.5)), alpha_deg=uniform(-3, 12)
    )
    mass = CL * op_point.dynamic_pressure() * S / 9.81
    Ixx = mass * (uniform(0.08, 0.2) * b) ** 2
    Iyy = mass * (uniform(0.2, 1) * b / AR**0.5) ** 2
    Izz = 0.95 * (Ixx + Iyy)

    return dict(
        airplane=asb.Airplane(s_ref=S, c_ref=S / b, b_ref=b, wings=[]),
        op_point=op_point,
        mass_props=asb.MassProperties(
            mass=mass,
            Ixx=Ixx,
            Iyy=Iyy,
            Izz=Izz,
            Ixz=uniform(-0.1, 0.1) * (Ixx * Izz) ** 0.5,
        ),
        aero=dict(
            CL=CL,
            CD=0.02 + CL**2 / (np.pi * AR) + uniform(0, 0.03),
            CLa=CLa,
            CDa=2 * CL * CLa / (np.pi * AR),
            Cma=CLa * uniform(-0.6, 0.15),
            CLq=uniform(0, 12),
            Cmq=uniform(-30, -3),
            CYb=uniform(-1, -0.1),
            Clb=uniform(-0.25, 0.02),
            Cnb=uniform(-0.1, 0.15),
            CYp=uniform(-0.2, 0.2),
            Clp=uniform(-0.65, -0.3),
            Cnp=CL * uniform(-0.2, 0),
            CYr=uniform(0, 0.5),
            Clr=CL / 4 + uniform(0, 0.1),
            Cnr=uniform(-0.3, -0.02),
        ),
    )


def test_modes_are_the_eigenvalues_of_random_airplanes():
    """
    For 20,000 random airplanes, checks the modes against `np.linalg.eigvals()`, and checks that
    each mode has the right name.
    """
    N = 20000
    inputs = make_random_airplanes(N)
    modes = {name: eigenvalue(m) for name, m in asb.get_modes(**inputs).items()}
    dynamics = asb.get_linearized_dynamics(**inputs)

    longitudinal = onp.linalg.eigvals(dynamics["A_longitudinal"])
    lateral = onp.linalg.eigvals(dynamics["A_lateral"])

    ### Each mode is an eigenvalue
    for name, value in modes.items():
        exact = longitudinal if name in ("phugoid", "short_period") else lateral
        error = np.abs(value[:, None] - exact) / np.abs(exact)
        assert error.min(axis=1).max() < 1e-6, name

    ### Each mode has the right name
    def is_same(x, y):
        return np.abs(x - y) <= 1e-6 * np.abs(y)

    # The other member of a mode's pair: the conjugate, or (if real) one of the others.
    sizes = onp.sort(np.abs(longitudinal), axis=1)
    oscillates = {name: value.imag > 0 for name, value in modes.items()}
    assert np.all(
        (is_same(np.abs(modes["short_period"]), sizes[:, 3]))
        | ~oscillates["short_period"]
    )
    assert np.all(
        np.abs(modes["phugoid"])[oscillates["phugoid"]]
        <= sizes[:, 2][oscillates["phugoid"]] * (1 + 1e-6)
    )

    n_real = np.sum(onp.isreal(lateral), axis=1)
    sizes = onp.sort(np.abs(lateral), axis=1)
    real_sizes = onp.sort(
        onp.where(onp.isreal(lateral), np.abs(lateral), onp.inf), axis=1
    )
    usual, merged, overdamped = n_real == 2, n_real == 0, n_real == 4
    assert min(usual.sum(), merged.sum(), overdamped.sum()) > 100

    assert np.all(oscillates["dutch_roll"][usual | merged])
    assert np.all(is_same(np.abs(modes["spiral"]), real_sizes[:, 0])[usual])
    assert np.all(is_same(np.abs(modes["roll_subsidence"]), real_sizes[:, 1])[usual])

    assert np.all(is_same(np.abs(modes["dutch_roll"]), sizes[:, 3])[merged])
    assert np.all(is_same(modes["roll_subsidence"], modes["spiral"])[merged])

    assert np.all(is_same(np.abs(modes["spiral"]), sizes[:, 0])[overdamped])
    assert not np.any(
        is_same(modes["roll_subsidence"], modes["dutch_roll"])[overdamped]
    )
    faster_three = lateral.real[onp.arange(N)[:, None], onp.argsort(np.abs(lateral))]
    faster_three = faster_three[:, 1:]
    roll_damping = dynamics["A_lateral"][:, [1], [1]]
    closest = onp.argmin(np.abs(faster_three - roll_damping), axis=1)
    closest = faster_three[onp.arange(N), closest]
    assert np.all(is_same(modes["roll_subsidence"], closest)[overdamped])

    ### A vectorized call gives the same as scalar ones
    i = 7
    scalar_inputs: dict[str, Any] = dict(
        airplane=asb.Airplane(
            **{
                k: getattr(inputs["airplane"], k)[i]
                for k in ("s_ref", "c_ref", "b_ref")
            },
            wings=[],
        ),
        op_point=inputs["op_point"][i],
        mass_props=inputs["mass_props"][i],
        aero={k: v[i] for k, v in inputs["aero"].items()},
    )
    for name, mode in asb.get_modes(**scalar_inputs).items():
        assert eigenvalue(mode) == pytest.approx(modes[name][i])
    assert asb.get_linearized_dynamics(**scalar_inputs)["A_lateral"] == pytest.approx(
        dynamics["A_lateral"][i]
    )


def test_modes_do_not_depend_on_the_unit_of_time():
    """
    The random airplanes with all eigenvalues 1e-6 and 1e6 times as large (speeds times k, g times k^2): the same names
    and eigenvalues, times k. Most were NaN at 1e-6 and 1e-4, and some misnamed at 1e-2. In single precision, the factors
    of their polynomials were all NaN at 1e-6, and many NaN or misnamed from 1e2 on.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    inputs = make_random_airplanes(2000)
    op_point = inputs["op_point"]

    def modes(k):
        faster = asb.OperatingPoint(velocity=op_point.velocity * k, alpha_deg=op_point.alpha_deg)
        modes = asb.get_modes(**inputs | dict(op_point=faster), g=9.81 * k**2)
        return onp.array([eigenvalue(mode) / k for mode in modes.values()])

    exact = modes(1)
    assert onp.isfinite(exact).all(axis=0).mean() > 0.9
    for k in (1e-6, 1e6):
        onp.testing.assert_allclose(modes(k), exact, rtol=1e-9)

    ### In single precision, of tensors, with the names decided from their numbers (as `hold()` does)
    torch = pytest.importorskip("torch")
    polynomials = asb.get_characteristic_polynomials(**inputs)
    roll_damping = asb.get_linearized_dynamics(**inputs)["A_lateral"][:, 1, 1]
    for kind, roll in (("longitudinal", None), ("lateral", roll_damping)):
        a = polynomials[kind][1:]
        p, q = onp.array(_factor_characteristic_polynomial(tuple(a), *_decide_factors(tuple(a), roll)[:3])).transpose(1, 0, 2)
        size = onp.abs(p) + onp.abs(q) ** 0.5  # Of the eigenvalues of each factor
        for k in (1e-6, 1, 1e6):
            a_k = tuple((a[i] * k ** (i + 1)).astype(onp.float32) for i in range(4))
            roll_k = None if roll is None else (roll * k).astype(onp.float32)
            a3, a2, a1, a0 = map(torch.tensor, a_k)
            factors = _factor_characteristic_polynomial((a3, a2, a1, a0), *_decide_factors(a_k, roll_k)[:3])
            assert all(x.dtype == torch.float32 for factor in factors for x in factor)
            factors = onp.array([[x.numpy() for x in factor] for factor in factors], dtype=float)
            error = [onp.abs(factors[:, 0] / k - p) / size, onp.abs(factors[:, 1] / k**2 - q) / size**2]
            assert onp.max(error) < 1e-3, (kind, k)


def test_equations_of_motion():
    """
    Checks the matrices, including their axes and signs, against finite differences of the
    nonlinear equations of motion, for an aerodynamic model that has all of the derivatives.
    """
    alpha_trim = 10.0  # Large, so that body and stability axes differ
    V = 40.0
    airplane = asb.Airplane(s_ref=16.0, c_ref=1.5, b_ref=11.0, wings=[])
    op_point = asb.OperatingPoint(velocity=V, alpha_deg=alpha_trim)
    aero = dict(CL=1.2, CD=0.12, CLa=4.8, CDa=0.7, CLq=5.0, CDq=0.3, CLu=0.2, CDu=0.05)
    aero |= dict(Cma=-0.8, Cmq=-14.0, Cmu=0.06)
    aero |= dict(CYb=-0.4, Clb=-0.12, Cnb=0.07, CYp=-0.15, Clp=-0.5, Cnp=-0.09)
    aero |= dict(CYr=0.25, Clr=0.27, Cnr=-0.13)
    QS = op_point.dynamic_pressure() * airplane.s_ref
    mass_props = asb.MassProperties(
        mass=aero["CL"] * QS / 9.81, Ixx=1300, Iyy=1900, Izz=2700, Ixz=-250
    )
    states = ["u_b", "w_b", "q", "theta", "v_b", "p", "r", "phi"]
    trim = dict(u_b=V * np.cosd(alpha_trim), w_b=V * np.sind(alpha_trim))
    trim |= dict(theta=np.radians(alpha_trim), v_b=0, p=0, q=0, r=0, phi=0)

    def state_derivatives(**state):
        dynamics = asb.DynamicsRigidBody3DBodyEuler(mass_props=mass_props, **state)
        op = dynamics.op_point
        x = dict(
            a=np.radians(op.alpha_deg - alpha_trim),
            b=np.radians(op.beta_deg),
            p=op.p * airplane.b_ref / (2 * V),
            q=op.q * airplane.c_ref / (2 * V),
            r=op.r * airplane.b_ref / (2 * V),
            u=op.velocity / V - 1,
        )
        CL, CD, CY, Cl, Cm, Cn = [
            aero.get(c, 0) + sum(aero.get(c + k, 0) * x_k for k, x_k in x.items())
            for c in ("CL", "CD", "CY", "Cl", "Cm", "Cn")
        ]
        QS = op.dynamic_pressure() * airplane.s_ref
        dynamics.add_force(-CD * QS, CY * QS, -CL * QS, axes="wind")
        thrust = aero["CD"] * 0.5 * 1.225 * V**2 * airplane.s_ref
        dynamics.add_force(
            thrust * np.cosd(alpha_trim), 0, thrust * np.sind(alpha_trim), axes="body"
        )
        b, c = airplane.b_ref, airplane.c_ref
        dynamics.add_moment(Cl * QS * b, Cm * QS * c, Cn * QS * b, axes="body")
        dynamics.add_gravity_force()
        derivatives = dynamics.state_derivatives()
        return np.array([derivatives[k] for k in states])

    h = 1e-3  # The dynamics class rounds smaller angles to zero
    A_body = np.stack(
        [
            (
                state_derivatives(**(trim | {k: trim[k] + h}))
                - state_derivatives(**(trim | {k: trim[k] - h}))
            )
            / (2 * h)
            for k in states
        ],
        axis=1,
    )

    # Transform from body to stability axes: rotate (u, w) and (p, r). The bank angle about the
    # flight path is cos(alpha) times the one about the body's x-axis.
    c, s = np.cosd(alpha_trim), np.sind(alpha_trim)
    T = np.eye(8)
    T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, s, -s, c
    T[5, 5], T[5, 6], T[6, 5], T[6, 6] = c, s, -s, c
    T[7, 7] = c
    A = T @ A_body @ np.linalg.inv(T)

    dynamics = asb.get_linearized_dynamics(airplane, op_point, mass_props, aero)
    assert dynamics["A_longitudinal"] == pytest.approx(A[:4, :4], abs=1e-4, rel=1e-4)
    assert dynamics["A_lateral"] == pytest.approx(A[4:, 4:], abs=1e-4, rel=1e-4)
    assert np.all(np.abs(A[:4, 4:]) < 1e-6) and np.all(np.abs(A[4:, :4]) < 1e-6)


slug_ft2 = u.slug * u.foot**2


@pytest.mark.parametrize(
    "velocity, q, mach, alpha, aero, Cm, published",
    [
        (  # Table IX-1 (landing), and flight condition 1 of Tables IX-3, IX-5, IX-9
            221 * u.foot,
            58.1 * u.lbf / u.foot**2,
            0.198,
            8.5,
            dict(CL=1.76, CD=0.263, CLa=5.67, CDa=1.13, Cma=-1.45, CLadot=-6.7)
            | dict(Cmadot=-3.3, CLq=5.65, Cmq=-21.4, CLu=-1.1, Cmu=0.36)
            | dict(CYb=-1.08, Clb=-0.281, Cnb=0.184, Clp=-0.502, Cnp=-0.222)
            | dict(CYr=0, Clr=0.195, Cnr=-0.36),
            -0.096,
            dict(
                phugoid=(0.152, 0.0417),
                short_period=(0.771, 0.616),
                dutch_roll=(0.735, 0.0878),
                roll_subsidence=(1.11, 1),
                spiral=(0.0427, 1),
            ),
        ),
        (  # Table IX-2 (power approach), and flight condition 2 of the others
            278 * u.foot,
            92.2 * u.lbf / u.foot**2,
            0.249,
            5.7,
            dict(CL=1.11, CD=0.102, CLa=5.70, CDa=0.66, Cma=-1.26, CLadot=-6.7)
            | dict(Cmadot=-3.2, CLq=5.4, Cmq=-20.8, CLu=-0.81, Cmu=0.27)
            | dict(CYb=-0.96, Clb=-0.221, Cnb=0.150, Clp=-0.45, Cnp=-0.121)
            | dict(CYr=0, Clr=0.101, Cnr=-0.30),
            -0.037,
            dict(
                phugoid=(0.127, 0.0228),
                short_period=(0.910, 0.629),
                dutch_roll=(0.746, 0.107),
                roll_subsidence=(1.23, 1),
                spiral=(0.0465, 1),
            ),
        ),
    ],
)
def test_modes_of_boeing_747(velocity, q, mach, alpha, aero, Cm, published):
    """
    Checks natural frequencies and damping ratios against Heffley and Jewell, "Aircraft Handling
    Qualities Data", NASA CR-2144, 1972, Section IX. All agree within 1%.

    The report gives derivatives in stability axes, and inertias in body axes. The coefficient of
    the thrust moment is not printed; it is the one that explains the report's dimensional M_u
    (https://github.com/GMCavalheri/flight-dynamics-from-scratch, validation report, Section 2).
    """
    aero = dict(aero)
    aero["CLu"] *= mach  # The report gives derivatives with respect to the Mach number
    aero["Cmu"] *= mach
    aero["Cm"] = Cm  # Of the air, which balances the thrust's moment: its 2 * Cm counts in the moment's derivative by u
    aero["CYb"] += aero["CD"]  # From stability axes to wind axes

    ca, sa = np.cosd(alpha), np.sind(alpha)
    Ixx, Izz, Ixz = 1.42e7 * slug_ft2, 4.54e7 * slug_ft2, -870050 * slug_ft2
    modes = asb.get_modes(
        airplane=asb.Airplane(
            s_ref=5500 * u.foot**2,
            c_ref=27.31 * u.foot,
            b_ref=195.68 * u.foot,
            wings=[],
        ),
        op_point=asb.OperatingPoint(
            atmosphere=ConstantDensity(2 * q / velocity**2), velocity=velocity
        ),
        mass_props=asb.MassProperties(
            mass=564032 * u.lbm,
            Ixx=Ixx * ca**2 + Izz * sa**2 + 2 * Ixz * ca * sa,
            Iyy=3.23e7 * slug_ft2,
            Izz=Ixx * sa**2 + Izz * ca**2 - 2 * Ixz * ca * sa,
            Ixz=(Izz - Ixx) * ca * sa + Ixz * (ca**2 - sa**2),
        ),
        aero=aero,
    )
    for name, (frequency, damping_ratio) in published.items():
        assert np.abs(eigenvalue(modes[name])) == pytest.approx(frequency, rel=0.01)
        assert modes[name]["damping_ratio"] == pytest.approx(damping_ratio, rel=0.01)


class ConstantDensity(asb.Atmosphere):
    def __init__(self, density):
        super().__init__(altitude=0)
        self._density = density

    def density(self):
        return self._density


def test_modes_of_navion():
    """
    Checks natural frequencies and damping ratios against Teper, "Aircraft Stability and Control
    Data", STI TR-176-1, 1969 (NASA CR-96008), Section X, within 1%.

    The report prints a wing area of 180 ft^2, but its dimensional derivatives and its modes
    belong to an area of 184 ft^2. (With 180 ft^2, the errors are below 2.3%.)
    """
    modes = asb.get_modes(
        airplane=asb.Airplane(
            s_ref=184 * u.foot**2, c_ref=5.7 * u.foot, b_ref=33.4 * u.foot, wings=[]
        ),
        op_point=asb.OperatingPoint(
            atmosphere=ConstantDensity(0.002378 * u.slug / u.foot**3),
            velocity=176 * u.foot,
        ),
        mass_props=asb.MassProperties(
            mass=2750 * u.lbm,
            Ixx=1048 * slug_ft2,
            Iyy=3000 * slug_ft2,
            Izz=3530 * slug_ft2,
        ),
        aero=dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cma=-0.683)
        | dict(Cmadot=-4.36, Cmq=-9.96, CYb=-0.564 + 0.05, Clb=-0.074, Cnb=0.0701)
        | dict(Clp=-0.410, Cnp=-0.0575, CYr=0, Clr=0.107, Cnr=-0.125),
    )
    for name, frequency, damping_ratio in [
        ("phugoid", 0.2137, 0.0801),
        ("short_period", 3.6083, 0.6957),
        ("dutch_roll", 2.385, 0.204),
        ("roll_subsidence", 8.435, 1),
        ("spiral", 0.00876, 1),
    ]:
        assert np.abs(eigenvalue(modes[name])) == pytest.approx(frequency, rel=0.01)
        assert modes[name]["damping_ratio"] == pytest.approx(damping_ratio, rel=0.01)


def test_modes_against_AVL():
    """
    Checks the modes of a glider with a span of 2 m against the eigenvalues from AVL 3.40, with
    AVL's own derivatives, converted to the axes of AeroSandbox's analyses. They agree within 1%.

    The glider flies at 90 m/s with 100 times its real mass, since AVL adds the mass of the air
    around the wings, which get_modes() does not. For the real glider (9 m/s, 0.84 kg), this
    changes the roll subsidence from -23.2 to -20.0 1/s, and the short period from
    -14.8 + 7.2j to -13.6 + 6.7j.
    """
    aero = dict(CL=0.469184, CD=0.006909, CLa=5.772026, CDa=0.149993, CLq=8.594378)
    aero |= dict(Cma=-0.667452, Cmq=-16.820555, CYb=-0.17958, Clb=-0.10485)
    aero |= dict(Cnb=0.041686, CYp=-0.110372, Clp=-0.593669, Cnp=-0.052435)
    aero |= dict(CYr=0.138742, Clr=0.111033, Cnr=-0.041191)
    modes = asb.get_modes(
        airplane=asb.Airplane(
            s_ref=0.35300640, c_ref=0.18025361, b_ref=2.0066695, wings=[]
        ),
        op_point=asb.OperatingPoint(velocity=90, alpha_deg=1.30639341),
        mass_props=asb.MassProperties(
            mass=83.762226, Ixx=9.766455, Iyy=3.1372352, Izz=12.727484, Ixz=-0.26821548
        ),
        aero=aero,
    )
    for name, value in dict(
        phugoid=-0.00130588 + 0.151772j,
        short_period=-1.51773 + 8.17781j,
        roll_subsidence=-2.88403,
        dutch_roll=0.168208 + 3.60375j,
        spiral=0.00321013,
    ).items():
        assert abs(eigenvalue(modes[name]) - value) < 0.01 * abs(value), name

    # Lanchester's approximation of the phugoid: a frequency of sqrt(2) * g / V, and a damping ratio of
    # CD / CL / sqrt(2)
    phugoid = modes["phugoid"]
    assert phugoid["eigenvalue_imag_approx"] == pytest.approx(0.15415, rel=1e-4)
    assert phugoid["damping_ratio_approx"] == pytest.approx(0.010412, rel=1e-4)


required_keys = "CL CD Cma Cmq CYb CYr Clb Clp Clr Cnb Cnr".split()


def test_output_types():
    """
    Scalar inputs give floats. Vectors of variables work in `get_modes()`, but raise a
    clear error in `get_linearized_dynamics()`.
    """
    inputs: dict[str, Any] = make_random_airplanes(1, seed=4)
    inputs = dict(
        airplane=asb.Airplane(s_ref=10, c_ref=1, b_ref=10, wings=[]),
        op_point=asb.OperatingPoint(velocity=20),
        mass_props=asb.MassProperties(mass=100, Ixx=100, Iyy=100, Izz=190),
        aero={k: float(v[0]) for k, v in inputs["aero"].items()},
    )
    for mode in asb.get_modes(**inputs).values():
        assert all(isinstance(value, float) for value in mode.values())
    assert asb.get_characteristic_polynomials(**inputs)["lateral"].shape == (5,)

    velocity = asb.Opti().variable(init_guess=np.array([10, 20]))
    inputs["op_point"] = asb.OperatingPoint(velocity=velocity)
    assert asb.get_modes(**inputs)["spiral"]["eigenvalue_real"].shape == (2,)
    dynamics = asb.get_linearized_dynamics(**inputs)
    assert dynamics["A_lateral"].shape == (2, 4, 4)
    polynomials = asb.get_characteristic_polynomials(**inputs)
    assert polynomials["lateral"].shape == (5, 2)
    assert np.polyval(polynomials["lateral"], 0.1).shape == (2,)

    # Speeds (3,) and masses (2, 1) broadcast, with the batch first (but the coefficients of a polynomial come first, as
    # NumPy's functions of polynomials take them); a batch of one keeps its axis
    speeds, masses = onp.array([10.0, 20, 30]), onp.array([[80.0], [120]])
    inputs["op_point"] = asb.OperatingPoint(velocity=speeds)
    inputs["mass_props"] = asb.MassProperties(mass=masses, Ixx=100, Iyy=100, Izz=190)
    dynamics = asb.get_linearized_dynamics(**inputs)
    modes = asb.get_modes(**inputs)
    polynomials = asb.get_characteristic_polynomials(**inputs)
    assert dynamics["A_lateral"].shape == (2, 3, 4, 4)
    assert polynomials["longitudinal"].shape == (5, 2, 3)
    for i, j in onp.ndindex(2, 3):
        one: dict[str, Any] = inputs | dict(
            op_point=asb.OperatingPoint(velocity=speeds[j]),
            mass_props=asb.MassProperties(mass=masses[i, 0], Ixx=100, Iyy=100, Izz=190),
        )
        assert dynamics["A_lateral"][i, j] == pytest.approx(asb.get_linearized_dynamics(**one)["A_lateral"])
        assert polynomials["longitudinal"][:, i, j] == pytest.approx(
            asb.get_characteristic_polynomials(**one)["longitudinal"]
        )
        assert modes["dutch_roll"]["damping_ratio"][i, j] == pytest.approx(
            asb.get_modes(**one)["dutch_roll"]["damping_ratio"]
        )
    inputs["op_point"] = asb.OperatingPoint(velocity=onp.array([20.0]))
    inputs["mass_props"] = asb.MassProperties(mass=100, Ixx=100, Iyy=100, Izz=190)
    assert asb.get_linearized_dynamics(**inputs)["A_longitudinal"].shape == (1, 4, 4)


def test_characteristic_polynomials_give_the_modes():
    """
    For 2,000 random airplanes, the coefficients are those of `np.poly()` of the matrices, and each eigenvalue of
    `get_modes()` is a root.
    """
    N = 2000
    inputs = make_random_airplanes(N, seed=5)
    polynomials = asb.get_characteristic_polynomials(**inputs)
    dynamics = asb.get_linearized_dynamics(**inputs)
    for name in ("longitudinal", "lateral"):
        A = dynamics["A_" + name]
        exact = onp.stack([onp.poly(A_i) for A_i in A], axis=1)
        size = onp.abs(onp.linalg.eigvals(A)).max(axis=1)
        assert polynomials[name].shape == (5, N)
        assert np.all(
            np.abs(polynomials[name] - exact) <= 1e-8 * size ** onp.arange(5)[:, None]
        )

    for name, mode in asb.get_modes(**inputs).items():
        p = polynomials[
            "longitudinal" if name in ("phugoid", "short_period") else "lateral"
        ]
        terms = p * eigenvalue(mode) ** onp.arange(4, -1, -1)[:, None]
        assert np.all(
            np.abs(np.sum(terms, axis=0)) <= 1e-5 * np.sum(np.abs(terms), axis=0)
        ), name


def test_spiral_constraint_by_the_characteristic_polynomial():
    """
    The constraint of the docstring of `get_characteristic_polynomials()`: with the least dihedral effect at which the
    spiral is no faster than sigma, the spiral is sigma.
    """
    aero: dict = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cma=-0.683, Cmadot=-4.36)
    aero |= dict(Cmq=-9.96, CYb=-0.514, Cnb=0.0701, Clp=-0.41, Cnp=-0.0575)
    aero |= dict(CYr=0, Clr=0.107, Cnr=-0.125)
    inputs: dict = dict(
        airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
        op_point=asb.OperatingPoint(velocity=53.6),
        mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
    )
    sigma = -0.005  # A time constant of at most 200 s
    opti = asb.Opti()
    Clb: Any = opti.variable(init_guess=-0.074)
    polynomial = asb.get_characteristic_polynomials(
        **inputs, aero=aero | dict(Clb=Clb)
    )["lateral"]
    opti.minimize(Clb**2)
    opti.subject_to(np.polyval(polynomial, sigma) >= 0)
    sol = opti.solve(verbose=False)

    assert -0.074 < sol(Clb) < 0
    modes = asb.get_modes(**inputs, aero=aero | dict(Clb=sol(Clb)))
    assert modes["spiral"]["eigenvalue_real"] == pytest.approx(sigma, rel=1e-5)
    assert modes["roll_subsidence"]["eigenvalue_real"] < sigma


def test_modes_with_only_the_required_derivatives():
    """
    With only the keys that get_modes() needed before version 4.3, all modes still have the right
    type, and the well-damped ones are close to those with all derivatives.
    """
    inputs = make_random_airplanes(1000, seed=1)
    aero = inputs["aero"]
    is_conventional = (aero["Cma"] < -0.05 * aero["CLa"]) & (aero["Cnb"] > 0.04)
    exact = asb.get_modes(**inputs)
    inputs["aero"] = {k: aero[k] for k in required_keys}
    approximate = asb.get_modes(**inputs)

    for name in ("short_period", "roll_subsidence", "dutch_roll"):
        x, y = eigenvalue(approximate[name]), eigenvalue(exact[name])
        error = (np.abs(x - y) / np.abs(y))[is_conventional]
        assert onp.median(error) < 0.12, name

    ### Without a lift slope, it is that of an elliptical wing, by Helmbold's formula for any aspect ratio; and the
    ### drag due to lift is CL^2 / (pi * AR). The forces due to w are -(CLa + CD) and CL - CDa, times q S / (m V).
    AR = inputs["airplane"].b_ref ** 2 / inputs["airplane"].s_ref
    beta_squared = 1 - inputs["op_point"].mach() ** 2  # Prandtl and Glauert
    CLa = 2 * np.pi * AR / (2 + np.sqrt(AR**2 * beta_squared + 4))
    CDa = 2 * aero["CL"] * CLa / (np.pi * AR)
    A = asb.get_linearized_dynamics(**inputs)["A_longitudinal"]
    scale = (
        inputs["op_point"].dynamic_pressure()
        * inputs["airplane"].s_ref
        / (inputs["mass_props"].mass * inputs["op_point"].velocity)
    )
    assert -A[:, 1, 1] / scale == pytest.approx(CLa + aero["CD"], rel=0.05)
    assert A[:, 0, 1] / scale == pytest.approx(aero["CL"] - CDa, rel=0.05, abs=0.03)


def test_modes_are_differentiable():
    """
    Compares CasADi's gradients with finite differences, for 500 random airplanes. (The natural frequency and the
    damping ratio of a pair whose eigenvalues are real and of opposite signs are NaN.)
    """
    inputs = make_random_airplanes(500, seed=2)
    aero = inputs["aero"]
    names = list(aero)
    x = cas.MX.sym("x", len(names) + 1)
    geometry = cas.MX.sym("geometry", 9)

    def stack_modes(modes):
        return [
            mode[k]
            for mode in modes.values()
            for k in (
                "eigenvalue_real",
                "eigenvalue_imag",
                "damping_ratio",
                "natural_frequency",
            )
            if k in mode
        ]

    f = cas.Function(
        "f",
        [x, geometry],
        [
            cas.vertcat(
                *stack_modes(
                    asb.get_modes(
                        airplane=asb.Airplane(
                            s_ref=geometry[0],
                            c_ref=geometry[1],
                            b_ref=geometry[2],
                            wings=[],
                        ),
                        op_point=asb.OperatingPoint(
                            velocity=x[-1], alpha_deg=geometry[3]
                        ),
                        mass_props=asb.MassProperties(
                            mass=geometry[4],
                            Ixx=geometry[5],
                            Iyy=geometry[6],
                            Izz=geometry[7],
                            Ixz=geometry[8],
                        ),
                        aero={k: x[i] for i, k in enumerate(names)},
                    )
                )
            )
        ],
    )
    airplane, op_point, mass = [
        inputs[k] for k in ("airplane", "op_point", "mass_props")
    ]
    x_values = np.stack([*aero.values(), op_point.velocity])
    geometry_values = np.stack(
        [airplane.s_ref, airplane.c_ref, airplane.b_ref, op_point.alpha_deg]
        + [getattr(mass, k) for k in ("mass", "Ixx", "Iyy", "Izz", "Ixz")]
    )
    values = onp.array(f(x_values, geometry_values))
    assert values == pytest.approx(
        np.stack(stack_modes(asb.get_modes(**inputs))), nan_ok=True
    )
    is_finite = np.isfinite(values)

    direction = cas.MX.sym("direction", x.shape[0])
    derivative = cas.Function(
        "df", [x, geometry, direction], [cas.jtimes(f(x, geometry), x, direction)]
    )
    rng = onp.random.default_rng(0)
    directions = rng.normal(size=x_values.shape) * (np.abs(x_values) + 0.01)
    h = 1e-6
    finite_difference = (
        onp.array(f(x_values + h * directions, geometry_values))
        - onp.array(f(x_values - h * directions, geometry_values))
    ) / (2 * h)
    exact = onp.array(derivative(x_values, geometry_values, directions))[is_finite]
    finite_difference = finite_difference[is_finite]
    assert np.all(np.isfinite(exact))
    scale = np.abs(finite_difference) + np.abs(values[is_finite]) + 1e-3
    assert np.max(np.abs(exact - finite_difference) / scale) < 1e-3


def test_modes_in_an_optimization_problem():
    """
    Finds the static stability at which the short period has a damping ratio of 0.6.
    """
    inputs = make_random_airplanes(1, seed=3)
    inputs["aero"]["Cma"] = -0.3
    opti = asb.Opti()
    Cma = opti.variable(init_guess=-0.5, upper=0)
    modes = asb.get_modes(**(inputs | dict(aero=inputs["aero"] | dict(Cma=Cma))))
    opti.subject_to(modes["short_period"]["damping_ratio"] == 0.6)
    sol = opti.solve(verbose=False)

    inputs["aero"]["Cma"] = sol(Cma)
    A = asb.get_linearized_dynamics(**inputs)["A_longitudinal"][0]  # A batch of one keeps its axis
    fastest = max(onp.linalg.eigvals(A), key=abs)
    assert -fastest.real / abs(fastest) == pytest.approx(0.6)


def test_modes_are_smooth_where_they_stop_oscillating():
    """
    The natural frequency and the damping ratio have the same slope on both sides of a damping ratio of 1, where the
    eigenvalues have a kink of infinite slope. In an optimization, the modes keep their names across it.
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    def get_modes(**changes):
        aero = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cma=-0.683, Cmadot=-4.36)
        aero |= dict(Cmq=-9.96, CYb=-0.514, Clb=-0.074, Cnb=0.0701, Clp=-0.41)
        aero |= dict(Cnp=-0.0575, CYr=0, Clr=0.107, Cnr=-0.125)
        return asb.get_modes(
            airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
            op_point=asb.OperatingPoint(velocity=53.6),
            mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
            aero=aero | changes,
        )

    for key, mode, x in (
        ("Cma", "short_period", -0.1606558),
        ("Cnr", "dutch_roll", -0.7634339),
    ):
        assert get_modes(**{key: x})[mode]["damping_ratio"] == pytest.approx(
            1, abs=1e-6
        )
        for output in ("damping_ratio", "natural_frequency"):

            def slope(x, key=key, mode=mode, output=output):
                return jacobian_of(lambda x: get_modes(**{key: x})[mode][output], x)

            h = 1e-4 * abs(x)
            left, right = slope(x - h), slope(x + h)
            curvature = (right - left) / (2 * h)
            assert slope(x - 2 * h) == pytest.approx(left - curvature * h, rel=1e-6)
            assert slope(x + 2 * h) == pytest.approx(right + curvature * h, rel=1e-6)

        ### From an oscillating mode to one that does not oscillate
        opti = asb.Opti()
        variable = opti.variable(init_guess=-0.5)
        modes = get_modes(**{key: variable})
        opti.subject_to(modes[mode]["damping_ratio"] == 1.3)
        sol = opti.solve(verbose=False)
        exact = get_modes(**{key: sol(variable)})
        assert exact[mode]["damping_ratio"] == pytest.approx(1.3)
        assert exact[mode]["eigenvalue_imag"] == 0
        for name in exact:
            assert sol(modes[name]["eigenvalue_real"]) == pytest.approx(
                exact[name]["eigenvalue_real"]
            )


def test_modes_are_nan_where_their_pairing_is_gone():
    """
    From a statically unstable initial guess, the slow pair splits between the short period and
    the phugoid on the way to stability, so the pairs that the initial guess names are gone: NaN,
    and not a wrong number. A problem that uses only the Dutch roll gets no warning of them at the
    solve, since their names change nothing that it solves (it warned, at every optimum of a design
    study), but reading them does; one that uses them is warned at the solve. The characteristic
    polynomial and its derivative are right there. Two complex pairs that almost coincide are
    factored right.
    """
    aero: dict = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cmadot=-4.36, Cmq=-9.96)
    aero |= dict(CYb=-0.514, Clb=-0.074, Cnb=0.0701, Clp=-0.41, Cnp=-0.0575)
    aero |= dict(CYr=0, Clr=0.107, Cnr=-0.125)
    inputs: dict = dict(
        airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
        op_point=asb.OperatingPoint(velocity=53.6),
        mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
    )
    opti = asb.Opti()
    Cma: Any = opti.variable(init_guess=0.3)
    # The lateral modes depend on it, too (Cnr is -0.125 at the solution)
    held = asb.get_modes(**inputs, aero=aero | dict(Cma=Cma, Cnr=-0.125 - 0.01 * (Cma + 0.683)))
    polynomial = asb.get_characteristic_polynomials(
        **inputs, aero=aero | dict(Cma=Cma)
    )["longitudinal"]
    opti.subject_to([Cma == -0.683, held["dutch_roll"]["damping_ratio"] >= 0.01])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = opti.solve(verbose=False)
    with pytest.warns(UserWarning, match=r"What you read at this solution.*short period and the phugoid") as caught:
        sol(held)  # Their names changed: this warns, once
    assert len(caught) == 1 and "Dutch roll" not in str(caught[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Once for this solution; and never what does not depend on them
        sol(held), opti.value(held["phugoid"]), sol(Cma), sol(inputs), sol(held["dutch_roll"])
    exact = asb.get_modes(**inputs, aero=aero | dict(Cma=-0.683))
    for name in ("phugoid", "short_period"):
        for key in ("damping_ratio", "natural_frequency", "eigenvalue_real"):
            assert np.isnan(sol(held[name][key]))
            assert np.isfinite(exact[name][key])
    assert sol(held["dutch_roll"]["damping_ratio"]) == pytest.approx(
        exact["dutch_roll"]["damping_ratio"]
    )

    def exact_polynomial(Cma):
        A = asb.get_linearized_dynamics(**inputs, aero=aero | dict(Cma=Cma))
        return onp.poly(A["A_longitudinal"])

    assert sol(polynomial) == pytest.approx(exact_polynomial(-0.683), rel=1e-8)
    h = 1e-3  # The coefficients are linear in Cma
    slope = (exact_polynomial(-0.683 + h) - exact_polynomial(-0.683 - h)) / (2 * h)
    assert sol(opti.jacobian(polynomial, Cma)) == pytest.approx(
        slope, rel=1e-6, abs=1e-6 * onp.abs(slope).max()
    )

    ### One that uses them is warned, here where it starts: built at a stable guess, it starts at the unstable one
    opti = asb.Opti()
    Cma = opti.variable(init_guess=-0.683)
    held = asb.get_modes(**inputs, aero=aero | dict(Cma=Cma))
    opti.minimize((Cma + 0.683) ** 2 + held["phugoid"]["damping_ratio"] ** 2)
    opti.set_initial(Cma, 0.3)
    with pytest.warns(UserWarning, match="changed after the model made these choices") as caught:
        with pytest.raises(asb.Opti.SolveError):  # (The held pairs are gone there: NaN)
            opti.solve(verbose=False)
    assert "the short period and the phugoid" in str(caught[0].message)

    ### Two complex pairs, 1e-6 apart
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    z, w = -1 + 2j, -1 + 2j + 1e-6 * np.exp(0.7j)
    a3, a2, a1, a0 = [
        c.real for c in onp.poly([z, z.conjugate(), w, w.conjugate()])[1:]
    ]
    a = (a3, a2, a1, a0)
    factors = _factor_characteristic_polynomial(a, *_decide_factors(a)[:3])
    for p, q in factors:
        assert (p, q) == pytest.approx((2, 5), rel=1e-4) or np.isnan(p)


def test_modes_are_finite_while_their_pairing_holds():
    """
    The lateral modes of a glider, named where its Dutch roll, -1 +- 4j, lies between its roll subsidence, -20, and its
    spiral, -0.01. Where the Dutch roll moves, they stay finite (they were NaN where its frequency rose above 4.4 rad/s),
    and are NaN only near where it would become real beyond the spiral, where the pairing would jump.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    roll, spiral = -20.0, -0.01

    def coefficients(dutch_roll):
        p1, q1 = -2 * dutch_roll.real, onp.abs(dutch_roll) ** 2
        p2, q2 = -(roll + spiral), roll * spiral
        return p1 + p2, q1 + q2 + p1 * p2, p1 * q2 + p2 * q1, q1 * q2

    held = _decide_factors(coefficients(onp.array(-1 + 4j)), roll)[:3]
    a, b = onp.meshgrid([-5, -1, -0.1, 0.3, 1], onp.linspace(0.2, 10, 50))
    (p1, q1), (p2, q2) = _factor_characteristic_polynomial(
        coefficients(a + 1j * b), *held
    )

    is_finite = (a <= spiral) | (b**2 >= (a - roll) * (a - spiral))
    assert np.all(np.isfinite(p1) == is_finite)
    assert 0.2 < is_finite.mean() < 0.95
    assert p1[is_finite] == pytest.approx(-2 * a[is_finite], rel=1e-7)
    assert q1[is_finite] == pytest.approx((a**2 + b**2)[is_finite], rel=1e-7)
    assert p2[is_finite] == pytest.approx(-(roll + spiral), rel=1e-7)
    assert q2[is_finite] == pytest.approx(roll * spiral, rel=1e-7)


def product(first, second):
    """The coefficients (a3, a2, a1, a0) of the product of two factors s^2 + p * s + q, given as (p, q)."""
    (p1, q1), (p2, q2) = first, second
    return p1 + p2, q1 + q2 + p1 * p2, p1 * q2 + p2 * q1, q1 * q2


def real_pair(x, y):
    """The factor (p, q) of the real eigenvalues x and y."""
    return -(x + y), x * y


def test_names_are_held_where_the_dutch_roll_moves():
    """
    Named at a Dutch roll of -0.193 +- 0.35j between a roll subsidence of -10 and a spiral of -0.05, the factors keep
    their names while its frequency rises to 5.6 rad/s: they were exchanged at 55 of these 65 points, with no NaN.
    Named at an oscillating Dutch roll, they keep them on both sides of where its eigenvalues meet and turn real, too.
    Held for a Dutch roll of -1 +- 3j, they are NaN only where the pairing would jump, b^2 < (a - x) * (a - y) = 4 here.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    others = real_pair(-10, -0.05)
    frequency = onp.linspace(0.35, 5.6, 65)
    dutch_roll = (0.386 + 0 * frequency, 0.193**2 + frequency**2)
    held = _decide_factors(product((0.386, 0.193**2 + 0.35**2), others), -10)
    assert held[3] == -1  # The roll subsidence is the root -p / 2 - sqrt(p^2 / 4 - q) of the other factor
    factors = _factor_characteristic_polynomial(product(dutch_roll, others), *held[:3])
    exact = [dutch_roll, onp.broadcast_arrays(*others, frequency)[:2]]
    onp.testing.assert_allclose(onp.array(factors), onp.array(exact), rtol=1e-9)

    ### Where the Dutch roll turns real: (s + 10)^2 = s^2 + 20 s + 100
    others = real_pair(-5, -0.01)
    change = onp.array([-(2.0**-20), -(2.0**-40), 0, 2.0**-40, 2.0**-20])
    a = product((20, 100 + change), others)
    for held in (_decide_factors(product((20, 101), others), -5), _decide_factors(a, -5)):
        assert onp.all(held[3] == -1)
        (p1, q1), (p2, q2) = _factor_characteristic_polynomial(a, *held[:3])
        exact = onp.broadcast_arrays(20, change, *others)
        onp.testing.assert_allclose(onp.array([p1, q1 - 100, p2, q2]), onp.array(exact), rtol=1e-9, atol=1e-12)

    ### Where the pairing would jump
    held = _decide_factors(product((2, 10), real_pair(-0.5, -20)), -20)
    b = onp.array([2 - 2.0**-16, 2, 2 + 2.0**-16])
    (p1, q1), (p2, q2) = _factor_characteristic_polynomial(product((0, b**2), real_pair(-1, -4)), *held[:3])
    assert onp.array_equal(onp.isnan(q1), b < 2)
    exact = onp.array([[0, 0], b[1:] ** 2, [5, 5], [4, 4]])
    onp.testing.assert_allclose(onp.array([p1, q1, p2, q2])[:, 1:], exact, rtol=1e-12, atol=1e-12)


def test_names_of_real_eigenvalues_and_ties():
    """
    The lateral names of all sets of four real eigenvalues from -8 to 8 with one slowest, and each of the other three as
    the roll subsidence: 1,044 of these 6,384 were paired wrongly, most at a neutral spiral. A Dutch roll whose natural
    frequency squared is that of the roll subsidence times the spiral was NaN.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    dutch_rolls, others, rolls = [], [], []
    for eigenvalues in combinations(range(-8, 9), 4):
        spiral, *faster = sorted(eigenvalues, key=abs)
        if abs(spiral) == abs(faster[0]):
            continue
        for roll in faster:
            dutch_rolls.append(real_pair(*(x for x in faster if x != roll)))
            others.append(real_pair(roll, spiral))
            rolls.append(roll)
    assert len(rolls) == 6384
    dutch_roll, other, roll = onp.array(dutch_rolls, float).T, onp.array(others, float).T, onp.array(rolls, float)
    a = product(dutch_roll, other)
    choice, direction, scale, roll_sign = _decide_factors(a, roll)
    factors = _factor_characteristic_polynomial(a, choice, direction, scale)
    onp.testing.assert_allclose(onp.array(factors), onp.array([dutch_roll, other]), rtol=1e-8, atol=1e-9)
    p, q = other
    onp.testing.assert_allclose(-p / 2 + roll_sign * onp.sqrt(p**2 / 4 - q), roll, rtol=1e-12)

    ### Equal products: the Dutch roll -1 +- 3j, the roll subsidence -20 and the spiral -0.5
    a = product((2, 10), real_pair(-20, -0.5))
    choice, direction, scale, roll_sign = _decide_factors(a, -20)
    factors = _factor_characteristic_polynomial(a, choice, direction, scale)
    onp.testing.assert_allclose(onp.array(factors), [[2, 10], [20.5, 10]])
    assert roll_sign == -1


def test_names_are_held_where_the_dutch_roll_passes_the_circle():
    """
    A Dutch roll that is damped more, from outside the circle that has the roll subsidence and the spiral as its
    diameter to inside it: its names hold in the solve, where they were NaN inside (and the solve stopped). Named at a
    Dutch roll faster than the roll subsidence, the factors keep their names while it moves between the two others
    (they were exchanged on the way, with no NaN).
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    def get_modes(Cnr):
        aero = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cma=-0.683, Cmadot=-4.36, Cmq=-9.96, CYb=-0.514)
        aero |= dict(Clb=-0.074, Cnb=0.0701, Clp=-0.41, Cnp=-0.0575, CYr=0, Clr=0.107, Cnr=Cnr)
        return asb.get_modes(
            airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
            op_point=asb.OperatingPoint(velocity=53.6),
            mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
            aero=aero,
        )

    def is_inside(modes):
        roll, spiral = (modes[name]["eigenvalue_real"] for name in ("roll_subsidence", "spiral"))
        return abs(eigenvalue(modes["dutch_roll"]) - (roll + spiral) / 2) < abs(roll - spiral) / 2

    assert not is_inside(get_modes(-0.125))
    opti = asb.Opti()
    Cnr = opti.variable(init_guess=-0.125)
    modes = get_modes(Cnr)
    opti.subject_to(modes["dutch_roll"]["damping_ratio"] == 0.5)
    sol = opti.solve(verbose=False)
    exact = get_modes(sol(Cnr))
    assert is_inside(exact)
    for name in exact:
        assert sol(modes[name]["eigenvalue_real"]) == pytest.approx(exact[name]["eigenvalue_real"])

    ### Named at a Dutch roll of -15 +- 3j, faster than the roll subsidence (-6), and moved to -1 +- 3j
    others = real_pair(-6, 0.02)
    held = _decide_factors(product((30, 234), others), -6)
    t = onp.linspace(0, 1, 101)
    dutch_roll = (30 - 28 * t, 234 - 224 * t)
    factors = onp.array(_factor_characteristic_polynomial(product(dutch_roll, others), *held[:3]))
    exact = onp.array([dutch_roll, onp.broadcast_arrays(*others, t)[:2]])
    assert onp.all(onp.isfinite(factors))
    onp.testing.assert_allclose(factors, exact, rtol=1e-9, atol=1e-12)


def test_names_are_not_held_from_where_no_rule_gives_them():
    """
    Where four eigenvalues almost coincide at the initial guess, the rules can't pair them. Then the factors held from
    there are NaN, also where the eigenvalues have moved apart, and not a pairing that no rule chose.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )

    a = tuple(onp.poly([-2 + 1e-9j, -2 - 1e-9j, -2, -2]).real[1:])
    for roll_damping in (None, -2):
        held = _decide_factors(a, roll_damping)
        for b in (a, product((2, 10), real_pair(-0.5, -20))):
            assert onp.all(onp.isnan(_factor_characteristic_polynomial(b, *held[:3])))


@pytest.mark.parametrize(
    "library, dtype",
    [("casadi", "float64"), ("torch", "float64"), ("torch", "float32"), ("jax", "float64"), ("jax", "float32")],
)
def test_factors_have_exact_derivatives(library, dtype, request):
    """
    The first and second derivatives of the factors, named where they are, are those of the inverse of their product, in
    double and single precision. In single precision, the second derivatives were NaN where the resolvent cubic has one
    real root (from its formula for three), and right factors were NaN where accuracies of 1e-8 were asked for.
    """
    from aerosandbox.dynamics.flight_dynamics.airplane import (
        _decide_factors,
        _factor_characteristic_polynomial,
    )
    from aerosandbox.numpy._dispatch import hold

    # The Dutch roll's factor (p1, q1), the other one (p2, q2), and the roll damping
    p1, q1, p2, q2, roll_damping = onp.array(
        [
            (2, 10, 20.5, 10, -20),  # Equal products
            (0.386, 0.193**2 + 0.35**2, 10.05, 0.5, -10),
            (5, 4, 8.5, 4, -8),  # Four real eigenvalues, with equal products
            (7, 12, 1, 0, -1),  # A neutral spiral
            (8, 17, 8, 12, -6),  # Equal sums
            (20, 100 - 1e-4, 5.01, 0.05, -5),  # Where the Dutch roll turns real, on either side
            (20, 100 + 1e-4, 5.01, 0.05, -5),
        ]
    ).T
    zero, one = 0 * p1, 1 + 0 * p1
    M = [[one, zero, one, zero], [p2, one, p1, one], [q2, p2, q1, p1], [zero, q2, zero, q1]]  # a by (p1, q1, p2, q2)
    jacobian = onp.moveaxis(onp.linalg.inv(onp.moveaxis(onp.array(M), -1, 0)), 0, -1)
    second = onp.zeros((4, 4, 4))  # Of a, by (p1, q1, p2, q2) twice
    for k, i, j in [(1, 0, 2), (2, 0, 3), (2, 1, 2), (3, 1, 3)]:
        second[k, i, j] = second[k, j, i] = 1
    exact = [
        onp.array([p1, q1, p2, q2]),
        jacobian,
        -onp.einsum("akn,kij,ibn,jcn->abcn", jacobian, second, jacobian, jacobian),
    ]
    a = [onp.asarray(x, dtype=dtype) for x in product((p1, q1), (p2, q2))]

    def factors(a, roll_damping):
        choice = hold(lambda *v: _decide_factors(v[:4], v[4]), *a, roll_damping, message="the names")
        return [x for factor in _factor_characteristic_polynomial(a, *choice[:3]) for x in factor]

    # The points are apart: the values [i, n], derivatives [i, j, n] and second derivatives [i, j, k, n] at each point n
    if library == "casadi":
        x, r = cas.MX.sym("x", 4), cas.MX.sym("roll_damping")
        y = cas.vertcat(*factors(cas.vertsplit(x), r))
        jet = cas.Function("jet", [x, r], [y, cas.jacobian(y, x), *[cas.hessian(y[i], x)[0] for i in range(4)]])
        rows = [[onp.array(v) for v in jet(x_n, r_n)] for x_n, r_n in zip(onp.array(a).T, roll_damping)]
        value = onp.array([row[0].ravel() for row in rows]).T
        jacobian = onp.moveaxis(onp.array([row[1] for row in rows]), 0, -1)
        hessian = onp.moveaxis(onp.array([row[2:] for row in rows]), 0, -1)
    elif library == "torch":
        torch = pytest.importorskip("torch")
        inputs = [torch.tensor(x_j, requires_grad=True) for x_j in a]

        def grad(y, create_graph=False):
            g = torch.autograd.grad(y.sum(), inputs, retain_graph=True, create_graph=create_graph, allow_unused=True)
            return [torch.zeros_like(x_k) if g_k is None else g_k for g_k, x_k in zip(g, inputs)]

        outputs = factors(inputs, roll_damping)
        J = [grad(y_i, create_graph=True) for y_i in outputs]
        H = [[grad(J_ij) for J_ij in J_i] for J_i in J]
        value = torch.stack(outputs).detach().numpy()
        jacobian = torch.stack([torch.stack(J_i) for J_i in J]).detach().numpy()
        hessian = torch.stack([torch.stack([torch.stack(H_ij) for H_ij in H_i]) for H_i in H]).detach().numpy()
    else:
        jax = request.getfixturevalue("jax_with_double_precision") if dtype == "float64" else pytest.importorskip("jax")
        x = [jax.numpy.asarray(x_j) for x_j in a]

        def along(f, j):  # The derivative of f along the j-th input, at each point
            return lambda *x: jax.jvp(f, x, tuple(jax.numpy.ones_like(x_k) * (k == j) for k, x_k in enumerate(x)))[1]

        def f(*x):
            return factors(x, roll_damping)

        value = onp.array(f(*x))
        jacobian = onp.moveaxis(onp.array([along(f, j)(*x) for j in range(4)]), 0, 1)
        hessian = onp.moveaxis(onp.array([[along(along(f, j), k)(*x) for k in range(4)] for j in range(4)]), 2, 0)
    for result, exact_result in zip((value, jacobian, hessian), exact):
        assert result.dtype == dtype
        error = onp.abs(result - exact_result) / (1 + onp.abs(exact_result))
        assert error.max() <= (1e-10 if dtype == "float64" else 1e-3)


def test_modes_are_named_where_the_solver_starts():
    """
    As in a design whose trims get their initial guesses after the airplane is built: `get_modes()` names the modes at the
    initial guess as it is then, not at the one that the formulas were made with, where the airplane was unstable and its
    pairing is gone at the start (NaN there, so the solve stopped at once).
    """
    aero: dict = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cmadot=-4.36, Cmq=-9.96)
    aero |= dict(CYb=-0.514, Clb=-0.074, Cnb=0.0701, Clp=-0.41, Cnp=-0.0575)
    aero |= dict(CYr=0, Clr=0.107, Cnr=-0.125)
    opti = asb.Opti()
    stability = opti.variable(init_guess=-0.3)
    Cma: Any = -stability  # A formula, made at the initial guess of then: Cma = 0.3, unstable
    opti.set_initial(stability, 0.683)
    modes = asb.get_modes(
        airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
        op_point=asb.OperatingPoint(velocity=53.6),
        mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
        aero=aero | dict(Cma=Cma),
    )
    opti.minimize((stability - 0.5) ** 2)
    opti.subject_to(modes["short_period"]["damping_ratio"] >= 0.3)
    assert np.isfinite(opti.initial()(modes["short_period"]["damping_ratio"]))
    sol = opti.solve(verbose=False)
    assert sol(stability) == pytest.approx(0.5, abs=1e-6)


def test_modes_without_inertia_raise_an_error():
    """These used to be NaN, with only NumPy's warnings about a division by zero."""
    inputs = make_random_airplanes(1)
    inputs["mass_props"] = asb.MassProperties(mass=1, Ixx=1, Izz=1)
    for function in (asb.get_modes, asb.get_linearized_dynamics):
        with pytest.raises(ValueError, match="`Iyy` of the `mass_props` is zero"):
            function(**inputs)


def test_equations_of_straight_flight_warn_in_a_turn():
    """`get_modes()` warns where the op_point turns, as `trim.op_point` of a turn does, and only there."""
    inputs = make_random_airplanes(3)
    inputs["aero"] |= dict(CLu=0.0, CDu=0.0, Cmu=0.0)  # (Else it warns of these)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        asb.get_modes(**inputs)
    inputs["op_point"] = inputs["op_point"].copy()
    inputs["op_point"].r = onp.array([0.0, 0.14, 0.0])
    with pytest.warns(UserWarning, match=r"The op_point turns: its rates p, q, r reach 0.14 rad/s.*trim.linearize"):
        asb.get_modes(**inputs)


def test_equations_without_derivatives_by_the_speed_warn():
    """
    Without "CLu", "CDu" or "Cmu", the phugoid can be several times off: the equations warn, at the user's line, with
    both cures and what to do for AVL, by the user's filters (one that hid a first call hides no later one). Not where
    they are given, also as 0.
    """
    inputs = make_random_airplanes(2)
    given = inputs | dict(aero=inputs["aero"] | dict(CLu=0.0, CDu=0.0, Cmu=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asb.get_modes(**given)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asb.get_modes(**inputs)
    match = r'no "CLu", "CDu" or "Cmu".*\(u=True\).*trim\.linearize\(\)\.modes\(\).*AVL gives none'
    for function in (asb.get_modes, asb.get_characteristic_polynomials):
        with pytest.warns(UserWarning, match=match) as caught:
            function(**inputs)
        assert len(caught) == 1 and caught[0].filename == __file__


def test_added_mass_of_elliptic_and_rectangular_wings_and_of_spheroids():
    """
    An elliptic wing has Lamb's added masses in heave, roll and pitch; a rectangular one, in heave, those of DNV-RP-C205
    to 4%; a prolate spheroid, Lamb's, from a sphere to a fineness ratio of 10.
    """
    from scipy.special import elliprd

    density, a, b = 1.1, 1.5, 0.25  # Semi-span and semi-chord of the root: an aspect ratio of 7.6
    angles = onp.linspace(0, onp.pi / 2, 91)
    wing = asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[-b * onp.cos(t), a * onp.sin(t), 0], chord=2 * b * onp.cos(t)) for t in angles
    ])  # fmt: skip
    added = asb.added_mass(asb.Airplane(wings=[wing]), density=density, xyz_ref=[0, 0, 0])
    along_chord, along_span = elliprd(a**2, 0, b**2), elliprd(b**2, 0, a**2)
    assert added[2, 2] == pytest.approx(4 * onp.pi * density / (along_chord + along_span), rel=1e-3)
    assert added[3, 3] == pytest.approx(0.8 * onp.pi * density * a**2 / (along_chord + 2 * along_span), rel=1e-3)
    assert added[4, 4] == pytest.approx(0.8 * onp.pi * density * b**2 / (2 * along_chord + along_span), rel=1e-3)
    assert added == pytest.approx(added.T, abs=1e-15)
    others = onp.ones((6, 6), dtype=bool)
    others[[2, 3, 4], [2, 3, 4]] = False
    assert onp.abs(added[others]).max() < 1e-9 * added[2, 2]

    for aspect_ratio, exact in [(1, 0.579), (2, 0.757), (4, 0.872), (8, 0.934)]:  # DNV-RP-C205, Table A-2
        chord = 2 / aspect_ratio
        wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=chord) for y in (0, 1)])
        heave = asb.added_mass(asb.Airplane(wings=[wing]), density=density)[2, 2]
        assert heave / (exact * density * onp.pi * chord**2 / 4 * 2) == pytest.approx(1, abs=0.04)

    for fineness in (1.0, 4.0, 6.0, 10.0):  # Prolate spheroids: Lamb's added masses, across, along, and in pitch
        a, b = 1.0, 1.0 / fineness  # Semi-axes
        stations = -a * onp.cos(onp.linspace(0, onp.pi, 301))
        body = asb.Fuselage(xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0.3], radius=b * onp.sqrt(max(1 - (x / a) ** 2, 0))) for x in stations
        ])  # fmt: skip
        xyz_ref = onp.array([[0.0, 0, 0.3], [-1.0, 0, 0.3]])  # At the center, and 1 m ahead of it
        added = asb.added_mass(asb.Airplane(fuselages=[body]), density=density, xyz_ref=xyz_ref)
        assert added.shape == (2, 6, 6)
        displaced = density * 4 / 3 * onp.pi * a * b**2
        if fineness == 1.0:  # A sphere
            k1, k2, k_rotation = 0.5, 0.5, 0.0
        else:
            e = onp.sqrt(1 - (b / a) ** 2)
            log = onp.log((1 + e) / (1 - e))
            alpha_0, beta_0 = 2 * (1 - e**2) / e**3 * (log / 2 - e), 1 / e**2 - (1 - e**2) / (2 * e**3) * log
            k1, k2 = alpha_0 / (2 - alpha_0), beta_0 / (2 - beta_0)
            k_rotation = e**4 * (beta_0 - alpha_0) / ((2 - e**2) * (2 * e**2 - (2 - e**2) * (beta_0 - alpha_0)))
        pitch = k_rotation * displaced * (a**2 + b**2) / 5
        tolerance = 1e-3
        assert onp.diag(added[0]) == pytest.approx(
            [k1 * displaced, k2 * displaced, k2 * displaced, 0, pitch, pitch], rel=tolerance, abs=1e-4 * displaced * a**2
        )
        assert added[1, 4, 4] == pytest.approx(pitch + k2 * displaced * 1.0**2, rel=tolerance)  # About a point 1 m ahead
