import functools
import gc
import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def make_airplane():
    """
    Make a small airplane with a span of 2 m, with ailerons, an elevator, and a rudder.
    """

    def xsec(xyz_le, chord, airfoil, twist=0.0, **control_surface):
        return asb.WingXSec(
            xyz_le=xyz_le,
            chord=chord,
            twist_deg=twist,
            airfoil=asb.Airfoil(airfoil),
            control_surfaces=(
                [asb.ControlSurface(**control_surface)] if control_surface else []
            ),
        )

    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    xsec([0, 0, 0], 0.25, "naca2412", twist=2),
                    xsec(
                        [0.01, 0.5, 0.02],
                        0.22,
                        "naca2412",
                        twist=2,
                        name="Aileron",
                        symmetric=False,
                    ),
                    xsec([0.04, 1, 0.06], 0.15, "naca2412", twist=1),
                ],
            ),
            asb.Wing(
                symmetric=True,
                xsecs=[
                    xsec([0.9, 0, 0.1], 0.15, "naca0010", name="Elevator"),
                    xsec([0.93, 0.3, 0.1], 0.1, "naca0010"),
                ],
            ),
            asb.Wing(
                xsecs=[
                    xsec([0.88, 0, 0.12], 0.17, "naca0010", name="Rudder"),
                    xsec([0.95, 0, 0.35], 0.1, "naca0010"),
                ],
            ),
        ]
    )


mass_props = asb.MassProperties(
    mass=1.5, x_cg=0.08, z_cg=0.01, Ixx=0.1, Iyy=0.12, Izz=0.2, Ixz=-0.005
)
weight = 1.5 * 9.81


class SimpleAero(asb.AeroBuildup):
    """
    A simple, fast model of the airplane above, so that tests do not depend on the results of
    `AeroBuildup`. Stalls at an angle of attack of about 20 degrees.
    """

    CD0, CDi = 0.02, 0.05  # CD = CD0 + CDi * CL^2
    x_np = 0.14  # Neutral point [m]
    CY0, CYb, CYr = 0.0, -0.4, 0.2

    def run(self):
        op, airplane = self.op_point, self.airplane
        b, c, V = airplane.b_ref, airplane.c_ref, op.velocity
        elevator, aileron, rudder = [
            np.radians(airplane.wings[i].xsecs[j].control_surfaces[0].deflection_deg)
            for i, j in [(1, 0), (0, 1), (2, 0)]
        ]
        beta = np.radians(op.beta_deg)
        p, q, r = op.p * b / (2 * V), op.q * c / (2 * V), op.r * b / (2 * V)

        CL_no_elevator = np.sin(5 * np.radians(op.alpha_deg))
        CL = CL_no_elevator + 0.4 * elevator + 6 * q
        aero = dict(
            CL=CL,
            CD=self.CD0 + self.CDi * CL**2,
            CY=self.CY0 + self.CYb * beta + self.CYr * r,
            Cl=-0.1 * beta - 0.5 * p + 0.1 * r - 0.2 * aileron,
            Cm=0.05
            + (self.xyz_ref[0] - self.x_np) / c * CL_no_elevator
            - 1.0 * elevator
            - 12 * q,
            Cn=0.08 * beta - 0.03 * p - 0.1 * r + 0.06 * rudder + 0.01 * aileron,
        )
        qS = op.dynamic_pressure() * airplane.s_ref
        return aero | dict(
            L=aero["CL"] * qS,
            D=aero["CD"] * qS,
            Y=aero["CY"] * qS,
            l_b=aero["Cl"] * qS * b,
            m_b=aero["Cm"] * qS * c,
            n_b=aero["Cn"] * qS * b,
        )


def test_level_flight_at_many_speeds():
    """
    With `AeroBuildup`: the attributes are consistent, and describe a trimmed airplane.
    """
    velocity = np.array([14.0, 20.0, 30.0])
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=velocity),
        mass_props=mass_props,
        controls=["Elevator"],
    )
    aero = asb.AeroBuildup(
        trim.airplane, trim.op_point, xyz_ref=mass_props.xyz_cg
    ).run_with_stability_derivatives()
    assert aero["L"] == pytest.approx(weight, rel=1e-4)
    assert aero["Cm"] == pytest.approx(0, abs=1e-5)
    assert trim.thrust == pytest.approx(aero["D"])
    assert trim.aero["CD"] == pytest.approx(aero["CD"])
    assert trim.static_margin == pytest.approx(
        (aero["x_np"] - mass_props.x_cg) / trim.airplane.c_ref
    )
    # (The elevator deflection need not rise with the speed: at the low Reynolds number of this tail,
    # small deflections hardly change the lift.)
    assert np.all(np.diff(trim.op_point.alpha_deg) < 0)

    ### A scalar gives the same as an array
    scalar_trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=14.0),
        mass_props=mass_props,
        controls=["Elevator"],
    )
    assert scalar_trim.op_point.alpha_deg == pytest.approx(
        trim.op_point.alpha_deg[0], abs=1e-3
    )
    assert float(np.reshape(scalar_trim.thrust, -1)[0]) == pytest.approx(
        trim.thrust[0], rel=1e-4
    )


def test_wing_that_is_upside_down_warns_once():
    """
    A fin drawn downward, which is upside down here but not in AeroSandbox 5.0, warns once, at the user's line, though
    the trim analyses many deflected copies of it. These drop out of the registry of wings that warned when freed.
    """
    from aerosandbox.geometry.wing import _warned_upside_down

    airplane = make_airplane()
    fin = airplane.wings[2]
    fin.xsecs = fin.xsecs[::-1]
    before = len(_warned_upside_down)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trim = asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=20.0),
            mass_props=mass_props,
            controls=["Elevator"],
        )
    upside_down = [w for w in caught if "upside down" in str(w.message)]
    assert len(upside_down) == 1 and upside_down[0].filename == __file__
    del trim
    gc.collect()
    assert len(_warned_upside_down) == before + 1  # The fin given


def test_modes_of_an_array_of_trimmed_speeds():
    """
    The modes over an array of trimmed speeds are those of one speed after another. Also, neither
    these nor the static margin may change the trimmed state.
    """

    def get_trim_and_modes(velocity):
        trim = asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=mass_props,
            controls=["Elevator"],
            analysis=SimpleAero,
        )
        aero = SimpleAero(trim.airplane, trim.op_point).run_with_stability_derivatives()
        return trim, asb.get_modes(trim.airplane, trim.op_point, mass_props, aero)

    velocity = np.array([12.0, 20.0, 30.0])
    trim, modes = get_trim_and_modes(velocity)
    alpha = np.array(trim.op_point.alpha_deg)
    assert trim.static_margin == pytest.approx(
        (SimpleAero.x_np - mass_props.x_cg) / trim.airplane.c_ref * np.ones(3), rel=1e-4
    )
    assert np.all(trim.op_point.alpha_deg == alpha)
    for i in range(3):
        scalar_trim, scalar_modes = get_trim_and_modes(velocity[i])
        assert scalar_trim.op_point.alpha_deg == pytest.approx(alpha[i], abs=1e-3)
        for name, mode in scalar_modes.items():
            for key, value in mode.items():
                assert np.broadcast_to(modes[name][key], 3)[i] == pytest.approx(
                    value, rel=1e-4, abs=1e-5
                ), (name, key)


def test_steady_climbing_turn():
    """
    In a climbing turn that is trimmed with three controls, the closed-form relations hold, and
    the rigid-body equations of motion are in equilibrium.
    """
    V, bank, climb = 14.0, 40.0, 10.0
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=V),
        mass_props=mass_props,
        controls=["Elevator", "Aileron", "Rudder"],
        bank_angle_deg=bank,
        flight_path_angle_deg=climb,
        analysis=SimpleAero,
    )
    op_point = trim.op_point
    aero = {
        k: float(np.reshape(trim.aero[k], -1)[0]) for k in "L Y D l_b m_b n_b".split()
    }
    thrust = float(np.reshape(trim.thrust, -1)[0])

    assert aero["L"] == pytest.approx(weight * np.cosd(climb) / np.cosd(bank), rel=1e-4)
    assert thrust == pytest.approx(aero["D"] + weight * np.sind(climb))
    turn_rate = 9.81 * np.tand(bank) / V
    rates = np.array([op_point.p, op_point.q, op_point.r])
    assert np.linalg.norm(rates) == pytest.approx(turn_rate)

    ### Attitude, from the direction of gravity in body axes, which is the axis of the turn
    down = rates / turn_rate
    dynamics = asb.DynamicsRigidBody3DBodyEuler(
        mass_props=mass_props,
        **dict(
            zip(["u_b", "v_b", "w_b"], op_point.convert_axes(V, 0, 0, "wind", "body"))
        ),
        **dict(zip(["p", "q", "r"], rates)),
        theta=-np.arcsin(down[0]),
        phi=np.arctan2(down[1], down[2]),
    )
    dynamics.add_force(thrust - aero["D"], aero["Y"], -aero["L"], axes="wind")
    dynamics.add_moment(aero["l_b"], aero["m_b"], aero["n_b"], axes="body")
    dynamics.add_gravity_force()

    for name, derivative in dynamics.state_derivatives().items():
        if name in ("u_b", "v_b", "w_b"):
            assert derivative == pytest.approx(0, abs=1e-3), name
        elif name in ("p", "q", "r"):
            assert derivative == pytest.approx(0, abs=1e-2), name
        elif name in ("phi", "theta"):
            assert derivative == pytest.approx(0, abs=1e-6), name
    assert dynamics.state_derivatives()["psi"] == pytest.approx(turn_rate)
    assert dynamics.state_derivatives()["z_e"] == pytest.approx(-V * np.sind(climb))


@pytest.mark.parametrize(
    "bank_angle, alpha_AVL, elevator_AVL", [(0, -0.517, 1.706), (40, 0.351, -1.351)]
)
def test_trim_with_VLM_against_AVL(bank_angle, alpha_AVL, elevator_AVL):
    """
    Compares with the trim of AVL 3.40, from its own constraints: `a c <CL>` and `d2 pm 0`. (With
    `analysis=asb.AVL`, which is not tested here, Trim finds the same values to 0.001 degrees.)

    The difference is that between the two vortex lattice methods, at this resolution.
    """
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=14.0),
        mass_props=asb.MassProperties(mass=1.5, x_cg=0.08, z_cg=0.01),
        controls=["Elevator"],
        bank_angle_deg=bank_angle,
        analysis=functools.partial(
            asb.VortexLatticeMethod, spanwise_resolution=4, chordwise_resolution=12
        ),
    )
    assert trim.op_point.alpha_deg == pytest.approx(alpha_AVL, abs=0.2)
    assert trim.deflections_deg["Elevator"] == pytest.approx(elevator_AVL, abs=0.3)


def test_analysis_that_does_not_take_arrays():
    """
    The VLM runs once for each operating point, also if the center of gravity varies.
    """
    kwargs = dict(
        airplane=make_airplane(),
        controls=["Elevator"],
        analysis=functools.partial(
            asb.VortexLatticeMethod, spanwise_resolution=2, chordwise_resolution=3
        ),
    )
    velocity = np.array([12.0, 18.0])
    x_cg = np.array([0.08, 0.04])
    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity),
        mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
        **kwargs,
    )
    assert trim.static_margin.shape == (2,)
    assert np.length(trim.aero["F_g"]) == 3
    for i in range(2):
        scalar_trim = asb.Trim(
            op_point=asb.OperatingPoint(velocity=velocity[i]),
            mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg[i]),
            **kwargs,
        )
        assert scalar_trim.op_point.alpha_deg == pytest.approx(
            trim.op_point.alpha_deg[i], abs=1e-3
        )
        assert scalar_trim.aero["CD"] == pytest.approx(trim.aero["CD"][i], rel=1e-3)


def test_trim_in_an_optimization_problem():
    """
    Finds the best glide, with the speed and the flight path angle as variables. In closed form:
    the drag due to lift equals the drag at zero lift, so CL = sqrt(CD0 / CDi).
    """
    opti = asb.Opti()
    velocity = opti.variable(init_guess=12, lower_bound=5, upper_bound=30)
    glide_angle = opti.variable(init_guess=-3, upper_bound=0)
    kwargs = dict(
        airplane=make_airplane(),
        mass_props=mass_props,
        controls=["Elevator"],
        analysis=SimpleAero,
    )
    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity),
        flight_path_angle_deg=glide_angle,
        opti=opti,
        **kwargs,
    )
    opti.subject_to(trim.thrust / weight == 0)
    opti.maximize(glide_angle)
    sol = opti.solve(verbose=False)
    trim, velocity, glide_angle = sol(trim), sol(velocity), sol(glide_angle)

    CL = (SimpleAero.CD0 / SimpleAero.CDi) ** 0.5
    assert trim.aero["CL"] == pytest.approx(CL, rel=1e-3)
    assert np.tand(-glide_angle) == pytest.approx(2 * SimpleAero.CD0 / CL, rel=1e-5)

    ### Without `opti`, the same flight condition gives the same trim
    direct_trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity),
        flight_path_angle_deg=glide_angle,
        **kwargs,
    )
    assert trim.op_point.alpha_deg == pytest.approx(
        direct_trim.op_point.alpha_deg, abs=1e-3
    )
    assert trim.deflections_deg["Elevator"] == pytest.approx(
        direct_trim.deflections_deg["Elevator"], abs=1e-3
    )
    assert direct_trim.thrust == pytest.approx(0, abs=1e-5 * weight)


class AeroWithStall(asb.AeroBuildup):
    """A fast model of random airplanes, one for each operating point; `selected` chooses them."""

    N = 500
    selected = onp.arange(N)

    def run(self):
        rng = onp.random.default_rng(0)

        def random(low, high):
            return rng.uniform(low, high, self.N)[self.selected]

        op = self.op_point
        elevator = np.radians(
            self.airplane.wings[1].xsecs[0].control_surfaces[0].deflection_deg
        )
        lift_slope = random(3, 6.5)
        alpha = np.radians(op.alpha_deg - random(-6, 3))
        alpha_stall = np.radians(random(8, 18))
        CL = (
            lift_slope
            * alpha_stall
            * np.sin(np.clip(1.25 * alpha / alpha_stall, -2.2, 2.2))
        ) + elevator * random(0.1, 0.6)
        Cm = (
            random(-0.5, 0.5)
            - random(0.02, 0.6) * lift_slope * alpha
            - random(0.3, 2) * elevator
        )
        qS = op.dynamic_pressure() * self.airplane.s_ref
        zero = 0 * qS
        return dict(
            L=CL * qS,
            D=(0.02 + 0.05 * CL**2) * qS,
            Y=zero,
            l_b=zero,
            m_b=Cm * qS * self.airplane.c_ref,
            n_b=zero,
        )


def test_finds_all_trims_that_exist(monkeypatch):
    """
    Trims 500 random airplanes, many of which are too slow or have too small an elevator, and
    compares with a search on a fine grid.
    """
    airplane = make_airplane()
    velocity = onp.random.default_rng(1).uniform(6, 40, AeroWithStall.N)

    # At each angle of attack, find the elevator deflection for zero moment (which is linear).
    lift = []
    for alpha in np.linspace(-20, 30, 401):
        op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=alpha)

        def run(elevator):
            return AeroWithStall(
                airplane.with_control_deflections(
                    deflections_deg={"Elevator": elevator}
                ),
                op_point,
            ).run()

        m_0, m_1 = run(0)["m_b"], run(1)["m_b"]
        elevator = -m_0 / (m_1 - m_0)
        lift.append(onp.where(np.abs(elevator) < 30, run(elevator)["L"], onp.nan))
    error = np.stack(lift) - weight
    # Beyond stall, more angle of attack gives less lift. Trims there need not be found.
    has_trim_before_stall = onp.any((error[:-1] < 0) & (error[1:] >= 0), axis=0)
    has_no_trim = ~onp.any(error[:-1] * error[1:] <= 0, axis=0)
    assert has_trim_before_stall.sum() > 100 and has_no_trim.sum() > 100

    def trim(selected):
        monkeypatch.setattr(AeroWithStall, "selected", onp.nonzero(selected)[0])
        return asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=velocity[selected]),
            mass_props=asb.MassProperties(mass=1.5, x_cg=0),
            controls=["Elevator"],
            analysis=AeroWithStall,
        )

    trim(has_trim_before_stall)  # Raises an error if any is not found
    n = has_no_trim.sum()
    with pytest.raises(RuntimeError, match=f"no trim for {n} of {n} "):
        trim(has_no_trim)


@pytest.mark.parametrize(
    "velocity, x_cg, message",
    [
        (5.0, 0.08, "stall"),
        (14.0, -0.6, "center of gravity is too far"),
        (np.array([14.0, 5.0]), 0.08, "1 of 2 operating point"),
    ],
)
def test_no_trim_raises_an_error(velocity, x_cg, message):
    with pytest.raises(RuntimeError, match=message):
        asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
            controls=["Elevator"],
            analysis=SimpleAero,
        )


def test_side_force_that_cannot_be_removed_raises_an_error():
    """
    If the sideslip angle does not change the side force, three controls cannot trim the airplane,
    however small the side force is. Two controls can.
    """

    class ConstantSideForce(SimpleAero):
        CY0, CYb, CYr = 4e-5, 0.0, 0.0

    kwargs = dict(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=14.0),
        mass_props=mass_props,
        bank_angle_deg=40,
        analysis=ConstantSideForce,
    )
    with pytest.raises(RuntimeError, match="two `controls` instead of three"):
        asb.Trim(controls=["Elevator", "Aileron", "Rudder"], **kwargs)
    trim = asb.Trim(controls=["Elevator", "Aileron"], **kwargs)
    assert np.max(np.abs(np.array(trim._get_errors()))) < 1e-6
    assert trim.aero["CY"] == pytest.approx(4e-5)


def test_static_margin_with_the_lifting_lines():
    airplane = make_airplane()
    airplane.wings = airplane.wings[:-1]  # Without the fin
    static_margin, expected = [
        asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=20.0),
            mass_props=mass_props,
            controls=["Elevator"],
            analysis=functools.partial(analysis, spanwise_resolution=1),
        ).static_margin
        for analysis in (
            asb.NonlinearLiftingLine,
            functools.partial(asb.LiftingLine, model_size="medium"),
        )
    ]
    assert static_margin == pytest.approx(expected, abs=0.02)


def test_static_margin_without_derivatives_raises_an_error():
    class NoDerivatives:  # Like `asb.AeroelasticAnalysis`, which is slow
        def __init__(self, airplane, op_point):
            self.analysis = SimpleAero(airplane, op_point)

        def run(self):
            return self.analysis.run()

    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=14.0),
        mass_props=mass_props,
        controls=["Elevator"],
        analysis=NoDerivatives,
    )
    with pytest.raises(NotImplementedError, match="has no derivatives"):
        trim.static_margin


def test_bad_input_raises_an_error():
    kwargs = dict(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=14.0),
        mass_props=mass_props,
        analysis=SimpleAero,
    )
    with pytest.raises(ValueError, match="'Aileron', 'Elevator', 'Rudder'"):
        asb.Trim(controls=["elevator"], **kwargs)
    with pytest.raises(ValueError, match="three different"):
        asb.Trim(controls=["Elevator", "Elevator"], **kwargs)
    with pytest.raises(ValueError, match="do not change the pitching moment"):
        asb.Trim(controls=["Aileron"], **kwargs)
    with pytest.raises(ValueError, match="`bank_angle_deg` must be between"):
        asb.Trim(controls=["Elevator"], bank_angle_deg=90, **kwargs)
    with pytest.raises(ValueError, match="AVL does not work"):
        asb.Trim(
            controls=["Elevator"],
            opti=asb.Opti(),
            **(kwargs | dict(analysis=asb.AVL)),
        )

    kwargs["op_point"] = asb.OperatingPoint(velocity=asb.Opti().variable(init_guess=14))
    with pytest.raises(ValueError, match="opti=opti"):
        asb.Trim(controls=["Elevator"], **kwargs)


@pytest.mark.parametrize(
    "analysis",
    [
        asb.AeroBuildup,
        functools.partial(
            asb.VortexLatticeMethod, spanwise_resolution=2, chordwise_resolution=2
        ),
        functools.partial(asb.LiftingLine, spanwise_resolution=2),
    ],
    ids=["AeroBuildup", "VortexLatticeMethod", "LiftingLine"],
)
def test_exact_jacobian(analysis):
    """
    The Jacobian of the errors by the unknowns is exact: from numbers that carry their derivatives, and from CasADi, at
    two operating points, also at zero deflections, where analyses may take shortcuts.
    """
    airplane, op_point = make_airplane(), asb.OperatingPoint(
        velocity=np.array([14.0, 18])
    )
    unknowns = ["alpha_deg", "Elevator", "Aileron", "Rudder", "beta_deg"]
    trim = asb.Trim(
        airplane=airplane,
        op_point=op_point,
        mass_props=mass_props,
        controls=unknowns[1:4],
        bank_angle_deg=20,
        analysis=analysis,
    )

    def get_errors(x):
        trim._set_state(airplane, op_point, dict(zip(unknowns, x.T)))
        return onp.stack(trim._get_errors(), axis=1)

    functions = {}  # CasADi's Jacobian, made at the first x, is a function of x
    for x in (onp.zeros((2, 5)), onp.array([[4.0, -3, 2, 1, 1], [2, 1, -2, 3, -1]])):
        dual = trim._get_jacobian(airplane, op_point, unknowns, x)
        symbolic = trim._get_jacobian(
            airplane, op_point, unknowns, x, "casadi", functions
        )
        assert dual == pytest.approx(symbolic, rel=1e-10, abs=1e-12)
        step = 1e-6
        for i in range(5):
            change = onp.zeros(5)
            change[i] = step
            difference = (get_errors(x + change) - get_errors(x - change)) / (2 * step)
            assert dual[:, :, i] == pytest.approx(difference, rel=1e-6, abs=1e-8)


def test_an_analysis_of_aerosandbox_without_exact_derivatives_raises(monkeypatch):
    """If both exact Jacobians fail for an analysis of AeroSandbox, that is a bug: `Trim` raises it, without differences."""

    def fail(*args, **kwargs):
        raise ValueError("A bug")

    monkeypatch.setattr(asb.Trim, "_get_jacobian", fail)
    with pytest.raises(ValueError, match="A bug"):
        asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=20),
            mass_props=mass_props,
            controls=["Elevator"],
            analysis=asb.AeroBuildup,
        )


def test_numbers_with_derivatives_without_fallbacks(monkeypatch):
    """
    The stability derivatives of the four analyses and the Jacobian of `Trim` come from numbers with derivatives (see
    `aerosandbox.numpy._dual`), on the test airplanes, for a scalar operating point, a batch of one and one of three:
    not from CasADi or differences, which they fall back to for users' own code that needs plain numbers.
    """
    from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
        _StabilityDerivatives,
    )
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries import (
        conventional,
        vanilla,
    )

    def fail(*args, **kwargs):
        pytest.fail("A fallback")  # Not an `Exception`, which the fallbacks catch

    for cls in (
        _StabilityDerivatives,
        asb.VortexLatticeMethod,
        asb.NonlinearLiftingLine,
    ):
        monkeypatch.setattr(cls, "_get_derivatives", fail)
    monkeypatch.setattr(_StabilityDerivatives, "_get_differences", fail)
    get_jacobian = asb.Trim._get_jacobian
    monkeypatch.setattr(
        asb.Trim,
        "_get_jacobian",
        lambda self, *args: get_jacobian(self, *args) if len(args) == 4 else fail(),
    )

    analyses = {
        asb.AeroBuildup: {},
        asb.VortexLatticeMethod: dict(spanwise_resolution=2, chordwise_resolution=2),
        asb.LiftingLine: dict(spanwise_resolution=2),
        asb.NonlinearLiftingLine: dict(spanwise_resolution=2),
    }
    for velocity in (20.0, onp.array([20.0]), onp.array([15.0, 20, 25])):
        for cls, options in analyses.items():
            if onp.size(velocity) > 1 and cls in (
                asb.LiftingLine,
                asb.NonlinearLiftingLine,
            ):
                continue  # They take one operating point
            for airplane in (conventional.airplane, vanilla.airplane):
                op_point = asb.OperatingPoint(
                    velocity=velocity, alpha_deg=3, beta_deg=2
                )
                aero = cls(
                    airplane, op_point, **options
                ).run_with_stability_derivatives()
                assert onp.all(onp.isfinite(aero["Cma"]))
            if cls is not asb.NonlinearLiftingLine:  # A black box in `Trim`
                asb.Trim(
                    airplane=make_airplane(),
                    op_point=asb.OperatingPoint(velocity=velocity),
                    mass_props=mass_props,
                    controls=["Elevator"],
                    analysis=functools.partial(cls, **options),
                )
