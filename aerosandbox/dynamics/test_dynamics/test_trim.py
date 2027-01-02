import functools
import re
import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision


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
            control_surfaces=[asb.ControlSurface(**control_surface)]
            if control_surface
            else [],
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


def test_trim_with_a_section_model():
    """`Trim` takes an analysis with a `section_model`: the trim is that of its drag and moments."""

    def more_drag(airfoil, **inputs):
        aero = airfoil.get_aero_from_neuralfoil(**inputs)
        return aero | {"CD": 1.1 * aero["CD"]}

    op_point = asb.OperatingPoint(velocity=np.array([14.0, 25.0]))
    trims = {
        model: asb.Trim(
            make_airplane(),
            op_point,
            mass_props,
            ["Elevator"],
            analysis=functools.partial(asb.AeroBuildup, section_model=model),
        )
        for model in (None, more_drag)
    }
    trim = trims[more_drag]
    aero = asb.AeroBuildup(
        trim.airplane, trim.op_point, xyz_ref=mass_props.xyz_cg, section_model=more_drag
    ).run()
    assert aero["L"] == pytest.approx(weight, rel=1e-4)
    assert aero["Cm"] == pytest.approx(0, abs=1e-5)
    assert trim.thrust == pytest.approx(aero["D"])
    assert np.all(trim.thrust > 1.03 * trims[None].thrust)


def test_trim_is_at_the_root_of_its_equations():
    """
    The solver stops on the size of the errors, which leaves a weak control (this elevator, at a low Reynolds number)
    away from the trim; its last Newton step leaves up to 6e-7 degrees with AeroBuildup's default network, "small"
    (1e-9 to 4e-9 with "xsmall", "medium" and "large").
    """
    from aerosandbox.dynamics.flight_dynamics.trim import _get_jacobian_of_points

    op_point = asb.OperatingPoint(velocity=np.array([14.0, 20.0, 30.0]))
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=op_point,
        mass_props=mass_props,
        controls=["Elevator"],
    )
    unknowns = onp.stack(
        [trim.op_point.alpha_deg, trim.deflections_deg["Elevator"]], axis=1
    ).astype(float)
    get_errors = functools.partial(trim._get_errors_at, make_airplane(), op_point)
    root = unknowns.copy()
    for _ in range(3):
        jacobian = _get_jacobian_of_points(get_errors, root)
        root -= onp.linalg.solve(jacobian, get_errors(root)[:, :, None])[:, :, 0]
    assert unknowns == pytest.approx(root, rel=0, abs=1e-6)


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


def test_symmetric_airplane_trims_without_sideslip(in_library):
    """
    With three controls, a symmetric airplane in straight flight trims with no sideslip, aileron or rudder, in every
    library: zero within the tolerance of the solver, 1e-5 degrees (see `Trim`). (Its lateral loads are zero to rounding,
    see `test_aero_3D/test_symmetric_airplanes.py`, but the weak aileron and rudder of this airplane magnify that, to
    about 1e-13 degrees.) A mirrored sign gives degrees.
    """

    def f(velocity):
        trim = asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity[0]),
            mass_props=mass_props,
            controls=["Elevator", "Aileron", "Rudder"],
        )
        angles = [trim.op_point.alpha_deg, trim.op_point.beta_deg]
        angles += [trim.deflections_deg[name] for name in ("Aileron", "Rudder")]
        return np.stack([np.reshape(angle, ()) for angle in angles])

    alpha, *lateral = in_library(f, onp.array([14.0]))
    assert abs(alpha) > 0.5
    assert lateral == pytest.approx([0, 0, 0], abs=1e-5)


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


def assert_in_equilibrium(trim, shares=None):
    """
    The rigid-body equations of motion are in equilibrium at a trim, with the thrust of each engine of `shares` (along
    the flight path without) added by hand, as in the recipe that the guide gave before `propulsors=` and `turning=`.
    """
    op_point, thrust = trim.op_point, float(trim.thrust)
    V, gamma, bank = (float(x) for x in (op_point.velocity, trim.flight_path_angle_deg, trim.bank_angle_deg))
    aero = {k: float(np.reshape(trim.aero[k], -1)[0]) for k in "L Y D l_b m_b n_b".split()}
    rates = np.array([op_point.p, op_point.q, op_point.r], dtype=float)
    down = op_point.convert_axes(-np.sind(gamma), np.cosd(gamma) * np.sind(bank), np.cosd(gamma) * np.cosd(bank), "wind", "body")
    dynamics = asb.DynamicsRigidBody3DBodyEuler(
        mass_props=mass_props,
        **dict(zip(["u_b", "v_b", "w_b"], op_point.convert_axes(V, 0, 0, "wind", "body"))),
        **dict(zip(["p", "q", "r"], rates)),
        theta=-np.arcsin(down[0]),
        phi=np.arctan2(down[1], down[2]),
    )
    dynamics.add_force(-aero["D"], aero["Y"], -aero["L"], axes="wind")
    dynamics.add_moment(aero["l_b"], aero["m_b"], aero["n_b"], axes="body")
    if shares is None:
        dynamics.add_force(thrust, 0, 0, axes="wind")
        shares = {}
    for propulsor in [p for p in trim.airplane.propulsors if p.name in shares]:
        force = thrust * shares.get(str(propulsor.name), 0.0) / sum(shares.values()) * np.array(propulsor.xyz_normal, dtype=float)
        force = force / np.linalg.norm(propulsor.xyz_normal)
        arm = np.array(propulsor.xyz_c, dtype=float) - np.array(mass_props.xyz_cg, dtype=float)
        dynamics.add_force(*force, axes="geometry")
        dynamics.add_moment(*np.cross(arm, force), axes="geometry")
    dynamics.add_gravity_force()

    derivatives = dynamics.state_derivatives()
    for names, tolerance in (("u_b", "v_b", "w_b"), 1e-3), (("p", "q", "r"), 1e-2), (("phi", "theta"), 1e-6):
        for name in names:
            assert derivatives[name] == pytest.approx(0, abs=tolerance), name
    assert derivatives["z_e"] == pytest.approx(-V * np.sind(gamma))
    turn_rate = 9.81 * np.tand(bank) / V if trim.turning else 0.0
    assert derivatives["psi"] == pytest.approx(turn_rate, abs=1e-9)


def make_twin():
    """The airplane of `make_airplane()`, with an engine on each wing."""
    airplane = make_airplane()
    airplane.propulsors = [asb.Propulsor(side, xyz_c=[0.0, y, 0.0], radius=0.1) for side, y in (("Left", -0.5), ("Right", 0.5))]
    return airplane


@pytest.mark.parametrize("case", ["high thrust line", "engine out in a climbing turn"])
def test_thrust_of_propulsors_off_the_center_of_gravity(case):
    """
    With `propulsors`, the thrust of each acts at its center along its axis, and its moment and its parts across the
    flight path are in the balance.
    """
    V = 14.0
    if case == "high thrust line":
        airplane = make_airplane()
        airplane.propulsors = [asb.Propulsor("Motor", xyz_c=[-0.05, 0, 0.25], xyz_normal=[-1, 0, 0.1], radius=0.1)]
        controls, shares, gamma, bank = ["Elevator"], {"Motor": 1.0}, 8.0, 0.0
    else:
        airplane = make_twin()
        controls, shares, gamma, bank = ["Elevator", "Aileron", "Rudder"], {"Left": 2.0, "Right": 0.0}, 5.0, 10.0
    trim, along_the_flight_path = [
        asb.Trim(airplane, asb.OperatingPoint(velocity=V), mass_props, controls, bank_angle_deg=bank,
                 flight_path_angle_deg=gamma, analysis=SimpleAero, propulsors=propulsors)
        for propulsors in (shares, None)
    ]  # fmt: skip
    control = controls[-1]  # The elevator, or the rudder, which holds the yaw of the left engine
    assert abs(trim.deflections_deg[control] - along_the_flight_path.deflections_deg[control]) > 0.5
    assert_in_equilibrium(trim, shares)

    with pytest.raises(ValueError, match="no propulsor named 'Center'. Its propulsors are"):
        asb.Trim(airplane, asb.OperatingPoint(velocity=V), mass_props, ["Elevator"], propulsors={"Center": 1.0})


@pytest.mark.parametrize(
    "case, bank, beta, propulsors",
    [
        ("5 degrees of bank, one engine out: beta, aileron and rudder found", 5.0, None, {"Left": 1.0}),
        ("no sideslip, one engine out: the bank found", None, 0.0, {"Left": 1.0}),
        ("a steady sideslip to land, at a given beta: the bank found", None, 8.0, None),
    ],
)
def test_straight_flight_with_a_bank(case, bank, beta, propulsors):
    """
    With `turning=False`, a bank angle is a straight flight: no turn rate, and the side force balances the weight's
    part along the wings. With `bank_angle_deg=None`, the bank is found at the sideslip angle of the operating point.
    """
    gamma = -3.0 if propulsors is None else 3.0  # A descent to land, or a climb with one engine
    trim = asb.Trim(
        make_twin(),
        asb.OperatingPoint(velocity=14.0, beta_deg=0.0 if beta is None else beta),
        mass_props,
        ["Elevator", "Aileron", "Rudder"],
        bank_angle_deg=bank,
        turning=False,
        flight_path_angle_deg=gamma,
        analysis=SimpleAero,
        propulsors=propulsors,
    )
    assert trim.op_point.p == trim.op_point.q == trim.op_point.r == 0
    if bank is None:
        assert trim.op_point.beta_deg == beta
        if beta:  # The weight balances the side force of the slip. (This model's rudder makes none.)
            assert abs(trim.bank_angle_deg) > 0.5
    else:
        assert trim.bank_angle_deg == bank and abs(trim.op_point.beta_deg) > 0.1
    assert_in_equilibrium(trim, propulsors)

    if bank is None:
        return
    # Wings level, it is the same flight as a turn without bank
    level = [
        asb.Trim(make_twin(), asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator", "Aileron", "Rudder"],
                 turning=turning, flight_path_angle_deg=3.0, analysis=SimpleAero, propulsors={"Left": 1.0})
        for turning in (True, False)
    ]  # fmt: skip
    assert level[0].deflections_deg == pytest.approx(level[1].deflections_deg)
    with pytest.raises(ValueError, match="To find the bank angle"):
        asb.Trim(make_twin(), asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator", "Aileron", "Rudder"], bank_angle_deg=None)


def test_propulsors_in_a_batch_wrong_or_with_a_moment_that_no_control_balances():
    """
    Shares may be a batch, also at one speed. Shares that add up to 0, a list, and two propulsors of one name that are
    not mirror images raise an error. A moment of the thrust that no control balances warns, naming its axis.
    """
    op_point, controls = asb.OperatingPoint(velocity=14.0), ["Elevator", "Aileron", "Rudder"]
    shares = {"Left": np.array([0.5, 1.0]), "Right": np.array([0.5, 0.0])}
    trim = asb.Trim(make_twin(), op_point, mass_props, controls, analysis=SimpleAero, propulsors=shares)
    rudder = trim.deflections_deg["Rudder"]
    assert np.shape(trim.thrust) == (2,) and rudder[0] == pytest.approx(0, abs=1e-4) and abs(rudder[1]) > 1

    untitled = make_airplane()
    untitled.propulsors = [asb.Propulsor(xyz_c=[0.0, y, 0.0]) for y in (-0.5, 0.3)]  # Both "Untitled"
    pair = make_airplane()
    pair.propulsors = [asb.Propulsor("Pair", xyz_c=[0.0, 0.5, 0.0], symmetric=True)]
    for airplane, propulsors, error, message in (
        (make_twin(), {"Left": 0.0, "Right": 0.0}, ValueError, "add up to 0"),
        (make_twin(), ["Left"], TypeError, "takes the share of the thrust of each propulsor, by name"),
        (untitled, {"Untitled": 1.0}, ValueError, "2 propulsors named 'Untitled'.*give each its own name"),
    ):
        with pytest.raises(error, match=message):
            asb.Trim(airplane, op_point, mass_props, controls, analysis=SimpleAero, propulsors=propulsors)
    paired = asb.Trim(pair, op_point, mass_props, ["Elevator"], analysis=SimpleAero, propulsors={"Pair": 1.0})
    assert float(paired.thrust) > 0  # A symmetric propulsor and its mirror image share a name

    with pytest.warns(UserWarning, match="leaves a yawing moment of the thrust about the center of gravity"):
        asb.Trim(make_twin(), op_point, mass_props, ["Elevator"], analysis=SimpleAero, propulsors={"Left": 1.0})
    # Also at the solution of an `Opti`
    opti = asb.Opti()
    speed = opti.variable(init_guess=14.0, lower=10.0)
    asb.Trim(make_twin(), asb.OperatingPoint(velocity=speed), mass_props, ["Elevator"], analysis=SimpleAero, propulsors={"Left": 1.0})
    opti.minimize((speed - 14.0) ** 2)
    with pytest.warns(UserWarning, match="leaves a yawing moment of the thrust"):
        opti.solve(verbose=False)
    # A side force that two controls leave, with its size in parts of the weight; none on a symmetric airplane
    with pytest.warns(UserWarning, match=r"leaves a side force of up to 0\.\d+ of the weight"):
        asb.Trim(make_twin(), op_point, mass_props, ["Elevator", "Aileron"], analysis=SimpleAero, propulsors={"Left": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asb.Trim(make_twin(), op_point, mass_props, ["Elevator", "Aileron"], analysis=SimpleAero, propulsors={"Left": 0.5, "Right": 0.5})
        asb.Trim(make_twin(), op_point, mass_props, ["Elevator", "Aileron"], turning=False, analysis=SimpleAero)  # Level
    with pytest.raises(ValueError, match=r"needs three `controls`.*Name three, or level the wings"):
        asb.Trim(make_twin(), op_point, mass_props, ["Elevator", "Aileron"], bank_angle_deg=5.0, turning=False, analysis=SimpleAero)


def with_limits(**limits):
    """The airplane of `make_airplane()`, with the `deflection_limits_deg` of its surfaces by name."""
    airplane = make_airplane()
    for surface in airplane._control_surfaces():
        surface.deflection_limits_deg = limits.get(surface.name)
    return airplane


def test_a_trim_beyond_the_deflection_limits_says_so():
    """
    A control that the trim needs beyond its `deflection_limits_deg` warns, with its farthest deflection and where, at
    once with numbers and in an `Opti` at its solution, whose `validity_report()` lists it; the trim is the same, as it
    adds no bounds. Both sides of a surface that is not symmetric count. Within its limits, it is silent.
    """
    speeds = asb.OperatingPoint(velocity=np.array([10.0, 14.0, 20.0]))
    free = asb.Trim(make_airplane(), speeds, mass_props, ["Elevator"], analysis=SimpleAero)
    elevator = free.deflections_deg["Elevator"]  # Most up (negative) at the slowest speed
    least = float(elevator[:2].mean())
    text = (f"Trim needs 'Elevator' at {elevator[0]:.1f} deg, beyond its least deflection of {least:.1f} "
            "(`deflection_limits_deg`), at 10 m/s (1 of 3 operating points): it can't trim there. Fly at another "
            "speed, move the center of gravity, or give the surface more area or travel.")  # fmt: skip
    with pytest.warns(UserWarning, match=re.escape(text)):
        limited = asb.Trim(with_limits(Elevator=(least, 30)), speeds, mass_props, ["Elevator"], analysis=SimpleAero)
    assert onp.array_equal(limited.deflections_deg["Elevator"], elevator)

    opti = asb.Opti()
    speed = opti.variable(init_guess=14.0, lower=5.0)
    asb.Trim(with_limits(Elevator=(least, 30)), asb.OperatingPoint(velocity=speed), mass_props, ["Elevator"],
             analysis=SimpleAero)  # fmt: skip
    opti.minimize((speed - 10.0) ** 2)
    with pytest.warns(UserWarning, match=r"At the solution: Trim needs 'Elevator' at -\d+\.\d deg, beyond its least"):
        sol = opti.solve(verbose=False)
    assert any("Trim needs 'Elevator'" in wrong for wrong in sol.validity_report()["wrong"])

    turn = asb.Trim(make_airplane(), asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator", "Aileron", "Rudder"],
                    bank_angle_deg=30, analysis=SimpleAero)  # fmt: skip
    aileron = float(turn.deflections_deg["Aileron"])
    side = f"at {aileron:.1f} deg, so {-aileron:.1f} deg on its mirrored side" if aileron > 0 else f"at {aileron:.1f} deg"
    with pytest.warns(UserWarning, match=re.escape(f"Trim needs 'Aileron' {side}, beyond its least deflection of "
                                                   f"{-abs(aileron) / 2:.1f} (`deflection_limits_deg`): it can't")):  # fmt: skip
        asb.Trim(with_limits(Aileron=(-abs(aileron) / 2, 2 * abs(aileron))), asb.OperatingPoint(velocity=14.0),
                 mass_props, ["Elevator", "Aileron", "Rudder"], bank_angle_deg=30, analysis=SimpleAero)  # fmt: skip
    # The limits bound the hinge: a flap on the aileron's adds to it on each side, beyond them, where the aileron alone is
    # within them; one sentence for the hinge, of the control, though the flap's limits are the same
    limits = (-12, 10 + abs(aileron) / 2)
    elevons = with_limits(Aileron=limits)
    elevons.parts[0].xsecs[1].control_surfaces.append(asb.ControlSurface("Flap", deflection_deg=10.0, deflection_limits_deg=limits))
    side = "" if aileron > 0 else " on its mirrored side"
    with pytest.warns(UserWarning, match=re.escape(f"Trim needs 'Aileron' at {aileron:.1f} deg, so {10 + abs(aileron):.1f} "
                                                   f"deg{side} with 'Flap' on its hinge, beyond its greatest deflection")) as caught:  # fmt: skip
        asb.Trim(elevons, asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator", "Aileron", "Rudder"],
                 bank_angle_deg=30, analysis=SimpleAero)  # fmt: skip
    assert sum(str(w.message).count("Trim needs") for w in caught) == 1
    # Where the speed alone doesn't say which point, its index does
    masses = asb.MassProperties(mass=onp.array([[1.5], [1.8]]), x_cg=0.08, Iyy=0.12)
    heavy = asb.Trim(make_airplane(), speeds, masses, ["Elevator"], analysis=SimpleAero).deflections_deg["Elevator"]
    with pytest.warns(UserWarning, match=re.escape(f"at {heavy.min():.1f} deg, beyond its least deflection of "
                                                   f"{least:.1f} (`deflection_limits_deg`), in ")) as caught:  # fmt: skip
        asb.Trim(with_limits(Elevator=(least, 30)), speeds, masses, ["Elevator"], analysis=SimpleAero)
    assert any(", the farthest at the index [1, 0], 10 m/s: it can't trim there." in str(w.message) for w in caught)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asb.Trim(with_limits(Elevator=(-30, 30), Aileron=(-30, 30)), speeds, mass_props, ["Elevator"], analysis=SimpleAero)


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


def test_analysis_that_does_not_take_arrays(monkeypatch):
    """
    The lattice and the lifting line take the batch at once, with the trim's deflections, which differ from point to point,
    also if the center of gravity varies: one run in each step, not one for each point, and the trims of single points.
    An analysis of the user's that takes single points runs once for each.
    """
    velocity = np.array([12.0, 18.0])
    x_cg = np.array([0.08, 0.04])
    runs = []  # Of the lattice or the lifting line, each for all points that it takes

    def counted(method):
        def run(self, *args, **kwargs):
            runs.append(type(self).__name__)
            return method(self, *args, **kwargs)

        return run

    monkeypatch.setattr(asb.VortexLatticeMethod, "_solve", counted(asb.VortexLatticeMethod._solve))
    monkeypatch.setattr(asb.LiftingLine, "_wing_aerodynamics", counted(asb.LiftingLine._wing_aerodynamics))
    for analysis in (
        functools.partial(asb.VortexLatticeMethod, spanwise_resolution=2, chordwise_resolution=3),
        functools.partial(asb.LiftingLine, spanwise_resolution=1),
    ):
        kwargs = dict(airplane=make_airplane(), controls=["Elevator"], analysis=analysis)
        runs.clear()
        trim = asb.Trim(
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
            **kwargs,
        )
        in_batch = len(runs)
        assert np.shape(trim.static_margin) == (2,)
        assert np.shape(trim.aero["F_g"]) == (2, 3)
        runs.clear()

        # Its samples of the maximum lift repeat the points, and their deflections with them
        def stall_margin_of_elevator(trim, analysis=analysis):
            loads = analysis(airplane=trim.airplane, op_point=trim.op_point).get_spanwise_loads(1, include_stall_margin=True)
            return loads["stall_margin"]

        stall_margin = stall_margin_of_elevator(trim)
        alone = []
        for i in range(2):
            runs.clear()
            scalar_trim = asb.Trim(
                op_point=asb.OperatingPoint(velocity=velocity[i]),
                mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg[i]),
                **kwargs,
            )
            alone.append(len(runs))
            assert stall_margin_of_elevator(scalar_trim) == pytest.approx(stall_margin[i], rel=1e-6)
            assert scalar_trim.op_point.alpha_deg == pytest.approx(trim.op_point.alpha_deg[i], abs=1e-5)
            assert scalar_trim.deflections_deg["Elevator"] == pytest.approx(trim.deflections_deg["Elevator"][i], abs=1e-5)
            assert scalar_trim.aero["CD"] == pytest.approx(trim.aero["CD"][i], rel=1e-6)
        assert in_batch <= max(alone) + 2 < sum(alone)
    # A lifting line of the user's, whose own `run()` takes one point at a time: its results of each point stack, also
    # those that the trim's Jacobian gives, of numbers with derivatives, in lists of arrays of other shapes
    class OwnLiftingLine(asb.LiftingLine):
        def run(self):
            return super().run()

    own = asb.Trim(op_point=asb.OperatingPoint(velocity=velocity), mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
                   airplane=make_airplane(), controls=["Elevator"], analysis=functools.partial(OwnLiftingLine, spanwise_resolution=1))  # fmt: skip
    assert own.deflections_deg["Elevator"] == pytest.approx(trim.deflections_deg["Elevator"], abs=1e-5)
    # An analysis of the user's, of single points, about each center of gravity: its airplane's `xyz_ref`
    each, simple = (asb.Trim(op_point=asb.OperatingPoint(velocity=velocity), mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
                             airplane=make_airplane(), controls=["Elevator"], analysis=a) for a in (OnePointAero, SimpleAero))  # fmt: skip
    assert each.deflections_deg["Elevator"] == pytest.approx(simple.deflections_deg["Elevator"], rel=1e-12)
    # It is made for each point, as `analysis(airplane=..., op_point=...)`: one that keeps them under its own names, and
    # one that reads its operating point when made
    for analysis in (PrivateAero, EagerAero):
        other = asb.Trim(op_point=asb.OperatingPoint(velocity=velocity), mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg),
                         airplane=make_airplane(), controls=["Elevator"], analysis=analysis)  # fmt: skip
        assert onp.array_equal(other.deflections_deg["Elevator"], each.deflections_deg["Elevator"])


def test_an_analysis_with_its_own_reference_point_trims_about_the_center_of_gravity():
    """
    `functools.partial(asb.AeroBuildup, xyz_ref=[0, 0, 0])` is made again about the center of gravity, so its moments and
    its rotation are about it: the same turn, static margin and linearization as without it. (In level flight at 15 m/s, it left 1.2 N m about
    the center of gravity.) One that takes no `xyz_ref=` says what to do; one that fails there, its own error. A
    partial is made once for each run.    """
    kwargs = dict(airplane=make_airplane(), op_point=asb.OperatingPoint(velocity=15.0), mass_props=mass_props,
                  controls=["Elevator", "Aileron"], bank_angle_deg=30.0)  # fmt: skip
    plain, moved = (asb.Trim(**kwargs, analysis=a) for a in (asb.AeroBuildup, functools.partial(asb.AeroBuildup, xyz_ref=[0, 0, 0])))
    for name in ("Elevator", "Aileron"):
        assert moved.deflections_deg[name] == pytest.approx(plain.deflections_deg[name], abs=1e-9)
    assert moved.get_static_margin() == pytest.approx(plain.get_static_margin(), rel=1e-9)
    assert moved.linearize().A == pytest.approx(plain.linearize().A, rel=1e-8, abs=1e-10)

    class OwnPoint(OnePointAero):  # Its moments about a point of its own, which it can't move
        xyz_ref = [0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="Leave `xyz_ref` out of the analysis"):
        asb.Trim(**kwargs, analysis=OwnPoint)

    class FailsAboutIt(OwnPoint):  # Takes `xyz_ref=`, and fails there for a reason of its own: that error
        def __init__(self, airplane, op_point, xyz_ref=None):
            super().__init__(airplane, op_point)
            if xyz_ref is not None:
                raise TypeError("a reason of its own")

    with pytest.raises(TypeError, match="a reason of its own"):
        asb.Trim(**kwargs, analysis=FailsAboutIt)
    # A partial's own is read from it: the analysis is made once for each run, as without it
    made = []

    def counted(**inputs):
        made.append(1)
        return asb.AeroBuildup(**inputs)

    counts = []
    for analysis in (counted, functools.partial(counted, xyz_ref=[0, 0, 0])):
        made.clear()
        asb.Trim(**kwargs, analysis=analysis)
        counts.append(len(made))
    assert counts[1] == counts[0]


def test_trim_in_an_optimization_problem():
    """
    Finds the best glide, with the speed and the flight path angle as variables. In closed form:
    the drag due to lift equals the drag at zero lift, so CL = sqrt(CD0 / CDi).
    """
    opti = asb.Opti()
    velocity = opti.variable(init_guess=12, lower=5, upper=30)
    glide_angle = opti.variable(init_guess=-3, upper=0)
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

    ### What sets the glide angle: the trim's angles follow along, so only the thrust of zero holds it down
    report = sol.explain(glide_angle)
    assert report["states"] == 2  # The angle of attack and the elevator's
    pushes = {t["term"]: t["push"] for t in report["terms"]}
    assert pushes.pop("objective") == pytest.approx(1)
    assert pushes.pop("trim.thrust / weight == 0") == pytest.approx(-1)
    assert list(pushes.values()) == pytest.approx([0] * len(pushes), abs=1e-6)  # Bounds
    # At the best glide, the speed is free: nothing pushes it
    speed = sol.explain(velocity)["terms"]
    assert [t["push"] for t in speed] == pytest.approx([0] * len(speed), abs=1e-4)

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


def test_trims_in_a_loop_start_from_a_record_of_other_speeds(tmp_path, capsys):
    """
    A trim at each speed ratio of an envelope, in a scope: from a record of 3 speeds, a problem of 4 starts with the
    trims of these, and the new one's interpolated between its neighbours.
    """

    def make_problem(ratios):
        opti = asb.Opti()
        trims = {}
        for r in ratios:
            with opti.named("envelope", speed_ratio=r):
                trims[r] = asb.Trim(
                    airplane=make_airplane(),
                    op_point=asb.OperatingPoint(velocity=12 * r),
                    mass_props=mass_props,
                    controls=["Elevator"],
                    analysis=SimpleAero,
                    opti=opti,
                )
        return opti, trims

    opti, trims = make_problem([1.0, 1.4, 2.0])
    sol = opti.solve(verbose=False)
    path = tmp_path / "envelope.npz"
    sol.save(path)
    assert onp.load(path)["variables"].tolist() == [
        f"envelope[speed_ratio={r}]/{name}" for r in (1.0, 1.4, 2.0) for name in ("alpha_deg", "Elevator")
    ]

    new, new_trims = make_problem([1.0, 1.4, 1.7, 2.0])
    new.set_initial(path, initialize_duals=True, verbose=True)
    start = new.initial()
    for r in (1.0, 1.4, 2.0):
        assert start(new_trims[r].op_point.alpha_deg) == sol(trims[r].op_point.alpha_deg)
    for get in (lambda t: t.op_point.alpha_deg, lambda t: t.deflections_deg["Elevator"]):
        assert start(get(new_trims[1.7])) == pytest.approx((sol(get(trims[1.4])) + sol(get(trims[2.0]))) / 2, rel=1e-12)
    text = " ".join(capsys.readouterr().out.split())
    assert "copied 6; interpolated 2: envelope[speed_ratio=1.7]/alpha_deg along speed_ratio" in text
    new_sol = new.solve(verbose=False)
    assert new_sol(new_trims[1.4].op_point.alpha_deg) == pytest.approx(sol(trims[1.4].op_point.alpha_deg), rel=1e-6)


def test_a_trim_made_after_a_start_starts_at_its_solution():
    """
    The advice of the warning of held choices, with a `Trim`: `opti.set_initial(sol, initialize_duals=True)` as the first
    line starts the trim's unknowns at the solution as they are made, where the model then makes its choices. The call
    raised an error; after the build, the unknowns moved only after their choices.
    """

    def build(start=None):
        opti = asb.Opti()
        if start is not None:
            opti.set_initial(start, initialize_duals=True)
        x_cg = opti.variable(init_guess=0.05, name="x_cg")
        opti.subject_to(x_cg == 0.1)
        trim = asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=15),
            mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg, Iyy=0.12),
            controls=["Elevator"],
            analysis=SimpleAero,
            opti=opti,
        )
        return opti, trim

    opti, trim = build()
    sol = opti.solve(verbose=False)
    again, trim_again = build(sol)
    start = again.initial()
    for get in (lambda t: t.op_point.alpha_deg, lambda t: t.deflections_deg["Elevator"]):
        assert start(get(trim_again)) == sol(get(trim))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol_again = again.solve(verbose=False)
    assert sol_again(trim_again.op_point.alpha_deg) == pytest.approx(sol(trim.op_point.alpha_deg), rel=1e-6)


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


def test_jacobian_of_any_analysis_but_avl_is_exact(monkeypatch):
    """
    `Trim` differentiates any analysis other than AVL exactly, also one of the user's: in one run on numbers with
    derivatives, not one run for each unknown. One that needs plain numbers gets finite differences, with a warning, as
    does one with a black box without derivatives of its own; `linearize()` of either says that it needs numbers.
    """
    import math

    class UsersAnalysis:
        n_runs = 0

        def __init__(self, airplane, op_point):
            self.analysis = SimpleAero(airplane, op_point)

        def run(self):
            UsersAnalysis.n_runs += 1
            return self.analysis.run()

    class NeedsNumbers(UsersAnalysis):
        def run(self):
            math.sin(self.analysis.op_point.alpha_deg)  # A plain number only
            return super().run()

    double = asb.black_box(lambda x: 2 * x)

    class WithBlackBox(UsersAnalysis):
        def run(self):
            results = super().run()
            return results | {"m_b": results["m_b"] + 0 * double(self.analysis.op_point.alpha_deg)}

    def trim(analysis):
        return asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=14.0),
            mass_props=mass_props,
            controls=["Elevator", "Aileron", "Rudder"],
            analysis=analysis,
        )

    expected = trim(SimpleAero)
    exact = trim(UsersAnalysis)
    n_exact, UsersAnalysis.n_runs = UsersAnalysis.n_runs, 0
    with pytest.warns(UserWarning, match=r"NeedsNumbers.run\(\) needs numbers"):
        differences = trim(NeedsNumbers)
    assert n_exact < UsersAnalysis.n_runs
    with pytest.warns(UserWarning, match=r"The black box of the lambda at line \d+, column \d+ of test_trim.py has no derivatives"):
        boxed = trim(WithBlackBox)
    for result in (differences, boxed):
        with pytest.raises(NotImplementedError, match=r"run\(\) needs numbers"):
            result.linearize()
    for result in (exact, differences, boxed):
        assert result.op_point.alpha_deg == pytest.approx(
            expected.op_point.alpha_deg, abs=1e-6
        )
        for name, deflection in expected.deflections_deg.items():
            assert result.deflections_deg[name] == pytest.approx(deflection, abs=1e-6)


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


def test_a_sideslip_or_rates_that_the_trim_would_replace_raise_an_error():
    """
    A sideslip angle that the trim finds itself (two or three controls, a bank angle given), or angular rates, given and
    not 0 (beyond rounding), or a variable of the optimization, raise an error that names the cure; with it, the trim
    flies at that sideslip angle. A trim's own operating point, which has its solved sideslip and turn rates, goes into
    another trim without an error, also at a new speed and from `sol()`, but not with a sideslip set on it since.
    """
    kwargs = dict(airplane=make_airplane(), mass_props=mass_props, analysis=SimpleAero)
    three = ["Elevator", "Aileron", "Rudder"]
    with pytest.raises(ValueError, match=r"`beta_deg` = 5 deg(?s:.*)`bank_angle_deg=None, turning=False`"):
        asb.Trim(op_point=asb.OperatingPoint(velocity=20.0, beta_deg=5), controls=three, **kwargs)
    slip = asb.Trim(op_point=asb.OperatingPoint(velocity=20.0, beta_deg=5), controls=three, bank_angle_deg=None,
                    turning=False, **kwargs)  # fmt: skip
    assert slip.op_point.beta_deg == 5 and abs(slip.bank_angle_deg) > 0.1
    with pytest.raises(ValueError, match=r"`q` = 0.1 rad/s(?s:.*)Give `q=0`, or the operating point of a trim"):
        asb.Trim(op_point=asb.OperatingPoint(velocity=20.0, q=0.1), controls=["Elevator"], **kwargs)
    rounded = asb.Trim(op_point=asb.OperatingPoint(velocity=20.0, beta_deg=1e-14), controls=three, **kwargs)
    assert rounded.op_point.beta_deg == pytest.approx(0, abs=1e-9)
    turn = asb.Trim(op_point=asb.OperatingPoint(velocity=20.0), controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs)
    again = turn.op_point.get_new_instance_with_state({"velocity": 21.0})
    assert asb.Trim(op_point=again, controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs).op_point.r != 0
    # Its own, rounded (1e-12 added, or float32, as a file of tensors may keep it): no error
    again.beta_deg, again.r = turn.op_point.beta_deg + 1e-12, onp.float32(turn.op_point.r)
    asb.Trim(op_point=again, controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs)
    again.beta_deg = 8.0
    with pytest.raises(ValueError, match=r"`beta_deg` = 8 deg"):
        asb.Trim(op_point=again, controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs)
    # In an optimization: a variable of the problem as the sideslip angle, but not a trim's own, from `sol()` too
    opti = asb.Opti()
    velocity = opti.variable(init_guess=20.0, lower=10)
    with pytest.raises(ValueError, match=r"`beta_deg` = a variable of the optimization"):
        asb.Trim(op_point=asb.OperatingPoint(velocity=velocity, beta_deg=opti.variable(init_guess=5.0)),
                 controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs)  # fmt: skip
    turn = asb.Trim(op_point=asb.OperatingPoint(velocity=velocity), controls=["Elevator", "Aileron"], bank_angle_deg=30,
                    opti=opti, **kwargs)  # fmt: skip
    same = asb.Trim(op_point=turn.op_point, controls=["Elevator", "Aileron"], bank_angle_deg=30, opti=opti, **kwargs)
    opti.minimize(turn.aero["D"] + same.aero["D"])
    sol = opti.solve(verbose=False)
    solved = asb.Trim(op_point=sol(turn.op_point), controls=["Elevator", "Aileron"], bank_angle_deg=30, **kwargs)
    assert solved.op_point.beta_deg == pytest.approx(sol(turn.op_point.beta_deg), abs=1e-6)


@pytest.mark.parametrize(
    "controls, bank_angle", [(["Elevator"], 0), (["Elevator", "Aileron"], 30)]
)
def test_flight_path_angle_from_the_thrust(controls, bank_angle):
    """
    With `thrust=`, `Trim` finds the flight path angle: the same as with the angle as a variable of an `Opti` and a
    constraint on the thrust, with numbers, batches, and `opti=`.
    """
    velocity = np.array([12.0, 16.0, 25.0])
    thrust = np.array([0.0, 0.5, -0.5])  # [N]; 0 is a glide
    kwargs = dict(
        airplane=make_airplane(),
        mass_props=mass_props,
        controls=controls,
        bank_angle_deg=bank_angle,
        analysis=SimpleAero,
    )

    opti = asb.Opti()
    angle = opti.variable(init_guess=-3 * np.ones(3))
    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity),
        flight_path_angle_deg=angle,
        opti=opti,
        **kwargs,
    )
    opti.subject_to((trim.thrust - thrust) / weight == 0)
    expected = opti.solve(verbose=False, tolerance=1e-12)(angle)
    assert np.all(expected < 0)

    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity), thrust=thrust, **kwargs
    )
    # Within the solver's tolerance, which leaves the angle of attack in level flight up to 1e-5 degrees off
    assert trim.flight_path_angle_deg == pytest.approx(expected, abs=1e-6)
    assert trim.thrust == pytest.approx(thrust, abs=1e-6 * weight)
    scalar_trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity[0]), thrust=0, **kwargs
    )
    assert scalar_trim.flight_path_angle_deg == pytest.approx(expected[0], abs=1e-6)

    opti = asb.Opti()
    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=velocity),
        thrust=thrust,
        opti=opti,
        **kwargs,
    )
    sol = opti.solve(verbose=False, tolerance=1e-12)
    assert sol(trim.flight_path_angle_deg) == pytest.approx(expected, abs=1e-8)

    with pytest.raises(ValueError, match="not both"):
        asb.Trim(
            op_point=asb.OperatingPoint(velocity=12.0),
            flight_path_angle_deg=-3,
            thrust=0,
            **kwargs,
        )


def test_derivatives_of_a_glide_and_of_the_static_margin():
    """By the speed, the bank angle, and the center of gravity, against central differences."""
    torch = pytest.importorskip("torch")

    def glide(velocity, bank_angle, x_cg):
        trim = asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=asb.MassProperties(mass=1.5, x_cg=x_cg, Ixx=0.1, Iyy=0.1),
            controls=["Elevator", "Aileron"],
            bank_angle_deg=bank_angle,
            thrust=0,
            analysis=SimpleAero,
        )
        return trim.flight_path_angle_deg, trim.get_static_margin(alpha_step_deg=1)

    x0 = onp.array([16.0, 30.0, 0.08])
    x = torch.tensor(x0, requires_grad=True)
    h = onp.array([1e-4, 1e-4, 1e-4])
    for i, result in enumerate(glide(*x)):
        (gradient,) = torch.autograd.grad(result, x, retain_graph=True)
        differences = [
            (glide(*(x0 + step))[i] - glide(*(x0 - step))[i]) / (2 * step @ [1, 1, 1])
            for step in onp.diag(h)
        ]
        # Times the size of each input. (The differences also see the solver's tolerance, of about 1e-6 degrees.)
        assert gradient.numpy() * x0 == pytest.approx(
            onp.array(differences, dtype=float) * x0, rel=1e-5, abs=1e-6
        )


@pytest.mark.parametrize("thrust", [None, 0.0])
def test_a_batch_in_which_some_points_have_no_trim(thrust):
    """
    The error holds the trims of the other points: those without the points that have none, to rounding, as each point
    takes the steps that it takes alone, and one without a trim changes no other.
    """
    kwargs = dict(
        airplane=make_airplane(),
        mass_props=mass_props,
        controls=["Elevator"],
        thrust=thrust,
        analysis=SimpleAero,
    )
    message = r"2 of 4 operating point\(s\): those at the index\(es\) \[1, 3\], at velocity = \[5., 3.\]"
    with pytest.raises(asb.Trim.TrimError, match=message) as error:
        asb.Trim(
            op_point=asb.OperatingPoint(velocity=np.array([14.0, 5.0, 20.0, 3.0])),
            **kwargs,
        )
    assert "holds the trims of the others" in str(error.value)
    partial = error.value.trim
    trim = asb.Trim(
        op_point=asb.OperatingPoint(velocity=np.array([14.0, 20.0])), **kwargs
    )

    def get_results(trim: asb.Trim) -> list:
        return [
            trim.op_point.alpha_deg,
            trim.deflections_deg["Elevator"],
            trim.flight_path_angle_deg,
            trim.thrust,
            trim.aero["CD"],
        ]

    for result, expected in zip(get_results(partial), get_results(trim)):
        result = onp.broadcast_to(result, (4,))
        assert result[[0, 2]] == pytest.approx(
            onp.broadcast_to(expected, (2,)), rel=1e-12, abs=1e-12
        )
        if onp.ndim(expected) > 0:  # Not a flight path angle that is given
            assert onp.all(onp.isnan(result[[1, 3]]))


def test_the_error_holds_the_trims_without_running_the_analysis_again():
    """
    `NonlinearLiftingLine` raises an error of its own where it cannot solve, as at 4 m/s, and the error of `Trim` is
    still raised. (The other trims of a batch are in `test_a_batch_in_which_some_points_have_no_trim`.) A thrust that
    no flight path angle balances says so.
    """
    kwargs = dict(
        airplane=make_airplane(),
        mass_props=mass_props,
        controls=["Elevator"],
        analysis=functools.partial(asb.NonlinearLiftingLine, spanwise_resolution=1),
    )
    with pytest.raises(asb.Trim.TrimError, match="1 of 1 ") as error:
        asb.Trim(op_point=asb.OperatingPoint(velocity=4.0), **kwargs)
    assert "others" not in str(error.value)
    assert onp.isnan(error.value.trim.op_point.alpha_deg)
    assert onp.isnan(error.value.trim.thrust)

    kwargs["analysis"] = SimpleAero
    for beta_deg in (0, 0.0):  # A given angle is NaN where the trim failed, an integer as a float
        with pytest.raises(asb.Trim.TrimError, match=r"\(stall\)") as error:  # A glide, too
            asb.Trim(op_point=asb.OperatingPoint(velocity=5, beta_deg=beta_deg), thrust=0, **kwargs)
        assert onp.isnan(error.value.trim.op_point.beta_deg)
    with pytest.raises(asb.Trim.TrimError, match="no flight path angle balances"):
        asb.Trim(
            op_point=asb.OperatingPoint(velocity=np.array([15.0, 15.0])),
            thrust=np.array([0.0, 100.0]),
            **kwargs,
        )


def test_static_margin_over_a_range_of_angles_of_attack(monkeypatch):
    """
    On a smooth case, it tends to the local margin as the range shrinks. At a low Reynolds number, it is that of two
    runs of `AeroBuildup` at angles of attack below and above the trim, in one run for the batch. With `opti=`, it is the
    same. Where the angle above the trim is beyond the maximum lift, it warns.
    """
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=np.array([15.0, 30.0])),
        mass_props=mass_props,
        controls=["Elevator"],
    )
    differences = [
        onp.abs(trim.get_static_margin(alpha_step_deg=step) - trim.static_margin)
        for step in (1, 0.1, 0.01)
    ]
    assert onp.all(differences[1] < differences[0] / 50)
    assert onp.all(differences[2] < differences[1] / 50)

    ### A light glider, at Reynolds numbers of 60,000 to 90,000
    trim = asb.Trim(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=np.array([4.0, 5.0, 6.0])),
        mass_props=asb.MassProperties(mass=0.35, x_cg=0.08, z_cg=0.01),
        controls=["Elevator"],
    )
    low, high = [
        asb.AeroBuildup(
            trim.airplane,
            asb.OperatingPoint(
                velocity=trim.op_point.velocity,
                alpha_deg=trim.op_point.alpha_deg + step,
            ),
        ).run()
        for step in (-2, 2)
    ]
    assert trim.airplane.xyz_ref == pytest.approx([0.08, 0, 0.01])
    runs = []
    monkeypatch.setattr(asb.AeroBuildup, "run", lambda self, run=asb.AeroBuildup.run: runs.append(1) or run(self))
    assert trim.get_static_margin(alpha_step_deg=2) == pytest.approx(
        -(high["Cm"] - low["Cm"]) / (high["CL"] - low["CL"]), rel=1e-12
    )
    assert len(runs) == 1
    monkeypatch.undo()

    kwargs = dict(
        airplane=make_airplane(),
        op_point=asb.OperatingPoint(velocity=np.array([12.0, 20.0])),
        mass_props=mass_props,
        controls=["Elevator"],
        bank_angle_deg=30,
        analysis=SimpleAero,
    )
    opti = asb.Opti()
    in_opti = asb.Trim(opti=opti, **kwargs)
    margin = in_opti.get_static_margin(alpha_step_deg=2)
    expected = asb.Trim(**kwargs).get_static_margin(alpha_step_deg=2)
    assert opti.solve(verbose=False)(margin) == pytest.approx(expected, rel=1e-6)

    ### `SimpleAero`'s lift is greatest at 18 degrees, and at 30 less than at a trim at 10 degrees
    slow = asb.Trim(**(kwargs | dict(op_point=asb.OperatingPoint(velocity=np.array([9.0, 20.0])), bank_angle_deg=0)))
    assert slow.op_point.alpha_deg[0] == pytest.approx(10, abs=1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        slow.get_static_margin(alpha_step_deg=2)
    with pytest.warns(UserWarning, match=r"At 9 m/s, the lift 20 deg above the trim is less than in trim .*includes the stall"):
        slow.get_static_margin(alpha_step_deg=20)


class OnePointAero:
    """`SimpleAero`, as an analysis of the user's that takes only single operating points."""

    def __init__(self, airplane, op_point):
        self.airplane, self.op_point = airplane, op_point

    def run(self):
        assert self.op_point._batch_shape() == ()
        return SimpleAero(airplane=self.airplane, op_point=self.op_point).run()


class PrivateAero:
    """`SimpleAero`, as an analysis of the user's that keeps its inputs under names of its own."""

    def __init__(self, airplane, op_point):
        self._airplane, self._op_point = airplane, op_point

    def run(self):
        return SimpleAero(airplane=self._airplane, op_point=self._op_point).run()


class EagerAero(OnePointAero):
    """`SimpleAero`, as an analysis of the user's that reads its operating point when it is made."""

    def __init__(self, airplane, op_point):
        super().__init__(airplane, op_point)
        self.q = op_point.dynamic_pressure()

    def run(self):
        assert np.shape(self.q) == self.op_point._batch_shape() == ()
        return super().run()


def test_a_batch_of_any_shape():
    """
    A grid of speeds by masses, (2, 3), gives the trims of its flat batch, reshaped, and those of single points within
    the solver's tolerance: with `AeroBuildup`, which takes the flat batch at once, in an optimization, with an analysis
    that runs once for each point, and with PyTorch and JAX, whose gradients agree.
    """
    velocity, mass = onp.array([14.0, 20.0, 30.0]), onp.array([[1.2], [1.8]])
    V, m = onp.broadcast_arrays(velocity, mass)

    def trim_at(velocity, mass, **kwargs):
        return asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=asb.MassProperties(mass=mass, x_cg=0.08, Iyy=0.12),
            controls=["Elevator"],
            **kwargs,
        )

    def get_results(trim):
        return [
            trim.op_point.alpha_deg,
            trim.deflections_deg["Elevator"],
            trim.thrust,
            trim.aero["CD"],
            trim.aero.get("F_g"),  # Not of `SimpleAero`
        ]

    grid = trim_at(velocity, mass)
    flat = trim_at(V.ravel(), m.ravel())
    for result, expected in zip(get_results(grid), get_results(flat)):
        assert np.shape(result) == (2, 3) + np.shape(expected)[1:]
        assert onp.array_equal(onp.reshape(result, np.shape(expected)), expected)
    assert np.shape(grid.static_margin) == (2, 3)
    for i, j in onp.ndindex(2, 3):
        single = trim_at(V[i, j], m[i, j])
        assert single.op_point.alpha_deg == pytest.approx(
            grid.op_point.alpha_deg[i, j], abs=1e-5
        )
        assert single.thrust == pytest.approx(grid.thrust[i, j], rel=1e-5)

    opti = asb.Opti()
    speed = opti.variable(init_guess=velocity)
    trim = trim_at(speed, mass, opti=opti)
    opti.subject_to(speed == velocity)
    trim = opti.solve(verbose=False)(trim)
    assert trim.op_point.alpha_deg == pytest.approx(grid.op_point.alpha_deg, abs=1e-5)

    ### One run of the analysis for each point
    simple, each = (
        trim_at(velocity, mass, analysis=a) for a in (SimpleAero, OnePointAero)
    )
    for result, expected in zip(get_results(each)[:4], get_results(simple)):
        assert np.shape(result) == (2, 3)
        assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)

    ### Derivatives of a glide angle by the speeds
    def glide(velocity, mass=mass):
        return trim_at(
            velocity, mass, thrust=0, analysis=SimpleAero
        ).flight_path_angle_deg

    torch = pytest.importorskip("torch")
    speeds = torch.tensor(velocity, requires_grad=True)
    angles = glide(speeds)
    assert tuple(angles.shape) == (2, 3)
    assert angles.detach().numpy().ravel() == pytest.approx(
        glide(V.ravel(), m.ravel()), rel=1e-12, abs=1e-12
    )
    (gradient,) = torch.autograd.grad(angles.sum(), speeds)
    assert onp.all(onp.isfinite(gradient.numpy()))

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        jax_gradient = jax.grad(lambda v: jax.numpy.sum(glide(v)))(
            jax.numpy.asarray(velocity)
        )
    assert onp.asarray(jax_gradient) == pytest.approx(gradient.numpy(), rel=1e-6)

    ### Points without a trim, by their indices in the grid
    with pytest.raises(asb.Trim.TrimError, match=r"\[\[0, 0\],\s+\[1, 0\]\]") as error:
        trim_at(onp.array([3.0, 14.0]), mass, analysis=SimpleAero)
    alpha = error.value.trim.op_point.alpha_deg
    assert onp.all(onp.isnan(alpha[:, 0])) and not onp.any(onp.isnan(alpha[:, 1]))

    ### Batches that don't broadcast: an error that names them, as those of the analyses, not NumPy's bare one
    with pytest.raises(ValueError, match=r"^Trim: the batches of the operating point \(3,\), the mass properties \(2,\) don"):
        trim_at(velocity, onp.array([1.2, 1.8]), analysis=SimpleAero)


def test_a_batch_of_the_airplanes_own_deflections():
    """
    A flap that `with_control_deflections()` sets to a batch, of shape (2, 1, 1), broadcasts with loadings (2, 1) and speeds
    (3,), as `AeroBuildup` alone takes it: (2, 2, 3) trims, each that of its single flap, loading and speed, also in an
    optimization.
    """
    airplane = make_airplane()
    (flap,) = [s for s in airplane._control_surfaces() if s.name == "Aileron"]
    flap.symmetric = True
    flaps, masses, speeds = onp.array([0.0, 10.0]).reshape(2, 1, 1), onp.array([[1.5], [1.8]]), onp.array([14.0, 20.0, 30.0])

    def trim_at(flap, mass, speed, **kwargs):
        return asb.Trim(airplane.with_control_deflections(deflections_deg={"Aileron": flap}),
                        asb.OperatingPoint(velocity=speed), asb.MassProperties(mass=mass, x_cg=0.08, Iyy=0.12), ["Elevator"],
                        **kwargs)  # fmt: skip

    trim = trim_at(flaps, masses, speeds)
    alpha, elevator = trim.op_point.alpha_deg, trim.deflections_deg["Elevator"]
    assert np.shape(alpha) == np.shape(elevator) == np.shape(trim.aero["CL"]) == (2, 2, 3)
    for i, j, k in [(0, 0, 0), (1, 1, 2)]:
        single = trim_at(flaps[i, 0, 0], masses[j, 0], speeds[k])
        assert single.op_point.alpha_deg == pytest.approx(alpha[i, j, k], abs=1e-5)
        assert single.deflections_deg["Elevator"] == pytest.approx(elevator[i, j, k], abs=1e-5)
    assert onp.all(alpha[1] < alpha[0])  # The flap down lifts more
    opti = asb.Opti()
    speed = opti.variable(init_guess=speeds)
    in_opti = trim_at(flaps, masses, speed)
    opti.subject_to(speed == speeds)
    assert opti.solve(verbose=False)(in_opti.op_point.alpha_deg) == pytest.approx(alpha, abs=1e-5)


def test_a_batch_of_one_keeps_its_axis():
    """In every library, also while JAX traces and in an optimization, a batch of one keeps its axis."""

    def trim_at(velocity, **kwargs):
        return asb.Trim(
            airplane=make_airplane(),
            op_point=asb.OperatingPoint(velocity=velocity),
            mass_props=mass_props,
            controls=["Elevator"],
            thrust=0,
            analysis=SimpleAero,
            **kwargs,
        )

    def get_shapes(trim):
        return [
            tuple(np.shape(x))
            for x in (trim.op_point.alpha_deg, trim.flight_path_angle_deg, trim.thrust)
        ]

    expected = [(1,)] * 3
    assert get_shapes(trim_at(onp.array([14.0]))) == expected

    opti = asb.Opti()
    speed = opti.variable(init_guess=onp.array([14.0]))
    trim = trim_at(speed, opti=opti)
    opti.subject_to(speed == 14)
    assert get_shapes(trim) == expected
    assert get_shapes(opti.solve(verbose=False)(trim)) == expected

    torch = pytest.importorskip("torch")
    assert get_shapes(trim_at(torch.tensor([14.0]))) == expected

    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        velocity = jax.numpy.asarray([14.0])
        angle, _ = jax.jvp(
            lambda v: trim_at(v).flight_path_angle_deg, (velocity,), (velocity,)
        )
    assert np.shape(angle) == (1,)


STATES = ("u_b", "v_b", "w_b", "p", "q", "r", "phi", "theta")


def undo_added_mass(lin):
    """`lin.A` without the added mass: (M + M_a) d(nu)/dt = M (the rates without it), so those are M^-1 (M + M_a) A."""
    trim = lin.trim
    added = asb.added_mass(trim.airplane, density=trim.op_point.atmosphere.density(), xyz_ref=trim.mass_props.xyz_cg)
    mp = trim.mass_props
    rigid = onp.zeros((6, 6))
    rigid[:3, :3] = mp.mass * onp.eye(3)
    rigid[3:, 3:] = [[mp.Ixx, -mp.Ixy, mp.Ixz], [-mp.Ixy, mp.Iyy, -mp.Iyz], [mp.Ixz, -mp.Iyz, mp.Izz]]
    mix = onp.eye(8)
    mix[:6, :6] = onp.linalg.solve(rigid, rigid + added)
    return mix @ lin.A


@pytest.mark.parametrize("analysis", [SimpleAero, asb.AeroBuildup])
def test_linearize_in_level_flight_gives_the_equations_of_get_linearized_dynamics(analysis):
    """
    In level flight, without the added mass, and in stability axes, the same matrices for the same derivatives: with
    those by the speed, of `u=True`, also where the coefficients change with it, as AeroBuildup's at a Reynolds number of
    190,000 (without them, the phugoid oscillates several times too fast).
    """
    trim = asb.Trim(make_airplane(), asb.OperatingPoint(velocity=13.0), mass_props, ["Elevator"], analysis=analysis)
    A = undo_added_mass(trim.linearize())
    c, s = np.cosd(trim.op_point.alpha_deg), np.sind(trim.op_point.alpha_deg)
    # From [u, v, w, p, q, r, phi, theta] to [u, w, q, theta] and [v, p, r, phi] in stability axes. A bank phi of the
    # body is a rotation about its x-axis, whose part along the flight path is the bank in stability axes.
    T = onp.zeros((8, 8))
    T[0, [0, 2]], T[1, [0, 2]], T[2, 4], T[3, 7] = (c, s), (-s, c), 1, 1
    T[4, 1], T[5, [3, 5]], T[6, [3, 5]], T[7, 6] = 1, (c, s), (-s, c), c
    A = T @ A @ onp.linalg.inv(T)
    aero = analysis(trim.airplane, trim.op_point, xyz_ref=mass_props.xyz_cg).run_with_stability_derivatives(u=True)
    expected = asb.get_linearized_dynamics(trim.airplane, trim.op_point, mass_props, aero)
    for block, name in [((slice(0, 4), slice(0, 4)), "A_longitudinal"), ((slice(4, 8), slice(4, 8)), "A_lateral")]:
        assert A[block] == pytest.approx(expected[name], rel=1e-9, abs=1e-9 * onp.abs(expected[name]).max())
    assert onp.abs(A[:4, 4:]).max() < 1e-12 and onp.abs(A[4:, :4]).max() < 1e-12


@pytest.mark.parametrize(
    "case",
    ["climb", "turn", "thrust line off the center of gravity, engine out, banked"],
)
def test_linearize_is_the_derivative_of_the_equations_that_simulate_flies(case):
    """
    `lin.A` and `lin.B` are the derivatives of `state_derivatives()` of a rigid body with the added mass and the forces
    of the analysis, the thrust and gravity, as a user writes them for `simulate()`: to 1e-5, by central differences.
    """
    airplane, controls, kwargs = make_airplane(), ["Elevator"], dict(flight_path_angle_deg=8.0)
    if case == "turn":
        controls, kwargs = ["Elevator", "Aileron", "Rudder"], dict(bank_angle_deg=30.0, flight_path_angle_deg=3.0)
    elif case.startswith("thrust line"):
        airplane = make_twin()
        controls = ["Elevator", "Aileron", "Rudder"]
        kwargs = dict(bank_angle_deg=None, turning=False, propulsors={"Left": 1.0}, flight_path_angle_deg=4.0)
    trim = asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), mass_props, controls, **kwargs)
    lin = trim.linearize()
    added = asb.added_mass(trim.airplane, xyz_ref=mass_props.xyz_cg)
    if trim.propulsors is None:
        thrust_line = onp.array(trim.op_point.convert_axes(1.0, 0.0, 0.0, "wind", "body")), onp.zeros(3)
    else:
        force, moment = trim._get_thrust_line()
        thrust_line = onp.array(trim.op_point.convert_axes(*force, "wind", "body")), onp.array(moment)

    def add_forces(dyn, thrust, **deflections):
        airplane = trim.airplane.with_control_deflections(deflections_deg=deflections)
        aero = asb.AeroBuildup(airplane, dyn.op_point, xyz_ref=mass_props.xyz_cg).run()
        dyn.add_force(force=aero["F_b"], axes="body")
        dyn.add_moment(moment=aero["M_b"], axes="body")
        dyn.add_force(*(thrust * thrust_line[0]), axes="body")
        dyn.add_moment(*(thrust * thrust_line[1]), axes="body")
        dyn.add_gravity_force()

    def rates(x):
        dyn = asb.DynamicsRigidBody3DBodyEuler(mass_props, **dict(zip(STATES, x[:8])), added_mass=added)
        add_forces(dyn, x[-1], **dict(zip(controls, x[8:-1])))
        return onp.array([dyn.state_derivatives()[k] for k in STATES], dtype=float)

    x0 = onp.array([*trim._get_state(), *trim.deflections_deg.values(), trim.thrust], dtype=float)
    assert onp.abs(rates(x0)).max() < 1e-5  # In trim
    steps = onp.array([1e-3] * 3 + [1e-4] * 3 + [1e-5] * 2 + [1e-3] * len(controls) + [1e-4])
    jacobian = onp.stack([(rates(x0 + h * e) - rates(x0 - h * e)) / (2 * h) for h, e in zip(steps, onp.eye(len(x0)))], 1)
    assert onp.concatenate([lin.A, lin.B], axis=1) == pytest.approx(jacobian, rel=1e-5, abs=1e-5 * onp.abs(jacobian).max())
    assert lin.inputs == (*controls, "thrust")

    if case == "climb":  # `simulate()` flies the same: a small change of the state as exp(A t) says, after 0.5 s
        from scipy.linalg import expm

        change = 1e-3 * onp.array([1.0, 1.0, -1.0, 0.1, 0.1, -0.1, 0.01, 0.0])
        controls = dict(thrust=trim.thrust, Elevator=trim.deflections_deg["Elevator"])
        flights = [
            asb.DynamicsRigidBody3DBodyEuler(mass_props, **dict(zip(STATES, x0[:8] + c)), added_mass=added).simulate(
                onp.linspace(0, 0.5, 3), add_forces, controls
            )
            for c in (change, 0 * change)  # Less the flight from the trim, which its tolerance leaves out of balance
        ]
        flown = [getattr(flights[0], k)[-1] - getattr(flights[1], k)[-1] for k in STATES]
        assert flown == pytest.approx(expm(lin.A * 0.5) @ change, abs=2e-3 * onp.abs(change).max())


def test_linearize_a_batch_of_speeds_and_loadings():
    """Speeds by loadings, with the axes of the batch first: the same as each on its own."""
    airplane = make_airplane()
    speeds, masses = onp.array([[12.0], [15.0], [18.0]]), onp.array([[1.3, 1.7]])
    loaded = asb.MassProperties(mass=masses, x_cg=0.08, z_cg=0.01, Ixx=0.1, Iyy=0.12, Izz=0.2, Ixz=-0.005)
    lin = asb.Trim(airplane, asb.OperatingPoint(velocity=speeds), loaded, ["Elevator"], flight_path_angle_deg=5.0).linearize()
    modes = lin.modes()
    assert np.shape(lin.A) == (3, 2, 8, 8) and np.shape(lin.B) == (3, 2, 8, 2)
    assert np.shape(modes["spiral"]["eigenvalue_real"]) == (3, 2)
    assert np.shape(modes["phugoid"]["eigenvalue_imag_approx"]) == (3, 2)
    polynomial = lin.characteristic_polynomial()
    assert np.shape(polynomial) == (9, 3, 2)

    def with_propeller(lin):  # The example of `Trim.linearize()`, a thrust at constant power, for batches, too
        trim = lin.trim
        direction = trim.op_point.convert_axes(1, 0, 0, from_axes="wind", to_axes="body")
        changes = [-trim.thrust / trim.op_point.velocity * d for d in direction]
        thrust_by_state = np.stack(np.broadcast_arrays(*changes, 0, 0, 0, 0, 0), axis=-1)
        return lin.A + lin.B[..., -1:] * thrust_by_state[..., None, :]

    for i, j in [(0, 0), (2, 1)]:
        one = asb.MassProperties(mass=masses[0, j], x_cg=0.08, z_cg=0.01, Ixx=0.1, Iyy=0.12, Izz=0.2, Ixz=-0.005)
        single = asb.Trim(airplane, asb.OperatingPoint(velocity=speeds[i, 0]), one, ["Elevator"], flight_path_angle_deg=5.0).linearize()
        assert lin.A[i, j] == pytest.approx(single.A, rel=1e-6, abs=1e-6 * onp.abs(single.A).max())
        direction = onp.array([*single.trim.op_point.convert_axes(1, 0, 0, from_axes="wind", to_axes="body"), 0, 0, 0, 0, 0])
        by_outer = single.A + onp.outer(single.B[:, -1], -single.trim.thrust / speeds[i, 0] * direction)
        assert with_propeller(single) == pytest.approx(by_outer, rel=1e-12, abs=1e-12)
        assert with_propeller(lin)[i, j] == pytest.approx(by_outer, rel=1e-6, abs=1e-6 * onp.abs(by_outer).max())
        for name, mode in single.modes().items():
            assert modes[name]["eigenvalue_real"][i, j] == pytest.approx(mode["eigenvalue_real"], rel=1e-5, abs=1e-8)
        eigenvalues = onp.sort_complex(onp.linalg.eigvals(single.A))
        assert onp.sort_complex(onp.roots(polynomial[:, i, j])) == pytest.approx(eigenvalues, rel=1e-6, abs=1e-8)
        named = [complex(m["eigenvalue_real"], m["eigenvalue_imag"]) for m in single.modes().values()]
        assert all(onp.abs(eigenvalues - z).min() < 1e-8 * onp.abs(eigenvalues).max() for z in named)


class DihedralAero(SimpleAero):
    """`SimpleAero`, with a dihedral effect that grows with the height of the wing's tip."""

    def run(self):
        results = super().run()
        dihedral = -0.15 * (self.airplane.wings[0].xsecs[-1].xyz_le[2] - 0.06) / 0.06 * np.radians(self.op_point.beta_deg)
        qS = self.op_point.dynamic_pressure() * self.airplane.s_ref
        return results | dict(Cl=results["Cl"] + dihedral, l_b=results["l_b"] + dihedral * qS * self.airplane.b_ref)


def test_linearize_holds_a_climbing_spiral_in_an_optimization():
    """The least dihedral at which the spiral of a steep climb is no faster than sigma gives a spiral of sigma."""

    def trim_with(tip_height, **kwargs):
        airplane = make_airplane()
        airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, tip_height])
        return asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator"],
                        flight_path_angle_deg=10.0, analysis=DihedralAero, **kwargs)  # fmt: skip

    assert trim_with(0.06).linearize().modes()["spiral"]["eigenvalue_real"] > 0.1  # It diverges
    sigma = -0.02
    opti = asb.Opti()
    tip_height = opti.variable(init_guess=0.06)
    lin = trim_with(tip_height, opti=opti).linearize()
    opti.subject_to(np.polyval(lin.characteristic_polynomial(), sigma) / 1e3 >= 0)
    opti.minimize(tip_height**2)
    modes = lin.modes()
    sol = opti.solve(verbose=False)
    assert sol(modes["spiral"]["eigenvalue_real"]) == pytest.approx(sigma, rel=1e-6)
    assert trim_with(sol(tip_height)).linearize().modes()["spiral"]["eigenvalue_real"] == pytest.approx(sigma, rel=1e-6)

    torch = pytest.importorskip("torch")  # With tensors, the derivatives of PyTorch
    height = torch.tensor(sol(tip_height), dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(trim_with(height).linearize().modes()["spiral"]["eigenvalue_real"], height)
    spiral = [trim_with(sol(tip_height) + h).linearize().modes()["spiral"]["eigenvalue_real"] for h in (1e-4, -1e-4)]
    assert float(slope) == pytest.approx((spiral[0] - spiral[1]) / 2e-4, rel=1e-5)


def test_get_modes_at_the_op_point_of_a_trim_warns_of_a_climb_or_a_turn_only_where_it_matters():
    """
    The op_point of a `Trim` knows its flight path angle, and its copies do: `get_modes()` warns where the terms of the
    climb change the sign of the spiral, not where the spiral is stable in both, nor of an op_point changed since. It
    warns of a turn faster than rounding, not of a bank of 1e-9 degrees, nor of one that an optimizer puts at 0.
    """

    def caught(trim, opti=None):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            aero = DihedralAero(trim.airplane, trim.op_point, xyz_ref=mass_props.xyz_cg).run_with_stability_derivatives()
            asb.get_modes(trim.airplane, trim.op_point, mass_props, aero)
            if opti is not None:
                opti.solve(verbose=False)
        return [str(record.message) for record in records if str(record.message).startswith("The op_point")]

    def trim_with(**kwargs):
        airplane = make_airplane()
        airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, 0.1])  # Of some dihedral effect
        return asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), mass_props, analysis=DihedralAero, **kwargs)

    climb = trim_with(controls=["Elevator"], flight_path_angle_deg=15.0)
    assert climb.linearize().modes()["spiral"]["eigenvalue_real"] > 0
    [message] = caught(climb)
    assert "climbs at 15°" in message and "the spiral diverges, where they say that it dies out" in message
    assert "trim.linearize().modes()" in message
    op = climb.op_point  # Equal to an operating point of the same numbers, though its climb is noted
    assert op == asb.OperatingPoint(velocity=14.0, alpha_deg=op.alpha_deg, beta_deg=op.beta_deg, p=op.p, q=op.q, r=op.r)
    copy = climb.op_point.copy()
    assert copy._get_flight_path_angle_deg() == 15.0
    copy.velocity = 15.0
    assert copy._get_flight_path_angle_deg() is None
    assert caught(trim_with(controls=["Elevator"], flight_path_angle_deg=10.0)) == []  # Stable, in both equations
    assert caught(trim_with(controls=["Elevator"])) == []

    controls = ["Elevator", "Aileron", "Rudder"]
    assert caught(trim_with(controls=controls, bank_angle_deg=1e-9)) == []
    assert "The op_point turns" in caught(trim_with(controls=controls, bank_angle_deg=5.0))[0]
    opti = asb.Opti()
    bank = opti.variable(init_guess=10.0, lower=0.0)
    opti.minimize(bank)
    assert caught(trim_with(controls=controls, bank_angle_deg=bank, opti=opti), opti) == []


def test_turbulence_of_the_standard():
    """
    The gusts' filters give MIL-F-8785C's Dryden spectra and RMS values, with its scale lengths and intensities: low
    (30 m), between (450 m) and high (1000 m) above the ground, and below its lowest height (1 m, as at 3 m).
    """
    from scipy import integrate, linalg

    from aerosandbox.dynamics.flight_dynamics.linearized_flight import _dryden

    V, b, sigma_w, feet = 20.0, 3.0, 0.8, 0.3048
    for height, L_uv, L_w, sigma_uv in [
        (30.0, 30 / (0.177 + 0.000823 * 30 / feet) ** 1.2, 30.0, sigma_w / (0.177 + 0.000823 * 30 / feet) ** 0.4),
        (450.0, (1000 + 750 * (450 / feet - 1000) / 1000) * feet, (1000 + 750 * (450 / feet - 1000) / 1000) * feet, sigma_w),
        (1000.0, 1750 * feet, 1750 * feet, sigma_w),
        (1.0, 3.048 / (0.177 + 0.00823) ** 1.2, 3.048, sigma_w / (0.177 + 0.00823) ** 0.4),
    ]:
        A, B, C = [onp.asarray(x, float) for x in _dryden(sigma_w, height, V, b)]
        spectra = [  # One-sided, of the wavenumber Omega [rad/m] (3.7.1.2, 3.7.5)
            lambda O: sigma_uv**2 * 2 * L_uv / onp.pi / (1 + (L_uv * O) ** 2),
            lambda O: sigma_uv**2 * L_uv / onp.pi * (1 + 3 * (L_uv * O) ** 2) / (1 + (L_uv * O) ** 2) ** 2,
            lambda O: sigma_w**2 * L_w / onp.pi * (1 + 3 * (L_w * O) ** 2) / (1 + (L_w * O) ** 2) ** 2,
            lambda O: sigma_w**2 / L_w * 0.8 * (onp.pi * L_w / (4 * b)) ** (1 / 3) / (1 + (4 * b * O / onp.pi) ** 2),
        ]
        spectra += [
            lambda O: O**2 / (1 + (4 * b * O / onp.pi) ** 2) * spectra[2](O),
            lambda O: O**2 / (1 + (3 * b * O / onp.pi) ** 2) * spectra[1](O),
        ]
        X = linalg.solve_continuous_lyapunov(A, -B @ B.T)
        rms = onp.sqrt(onp.diag(C @ X @ C.T))
        expected = [integrate.quad(s, 0, onp.inf, limit=200)[0] ** 0.5 for s in spectra]
        assert rms == pytest.approx(expected, rel=1e-6)
        assert rms[:3] == pytest.approx([sigma_uv, sigma_uv, sigma_w], rel=1e-12)
        for omega in (0.02, 0.5, 20.0):  # In time, at the speed: |H|^2 / pi = Phi(omega / V) / V
            H = C @ onp.linalg.solve(1j * omega * onp.eye(8) - A, B)
            assert onp.sum(onp.abs(H) ** 2, axis=1) / onp.pi == pytest.approx([s(omega / V) / V for s in spectra], rel=1e-9)
        # q_g from the gradient of w_g along the flight path: -(j Omega) / (1 + j 4b Omega / pi) times w_g, as the air's rate
        omega = 0.7
        H = C @ onp.linalg.solve(1j * omega * onp.eye(8) - A, B)
        assert H[4] == pytest.approx(-1j * omega / V / (1 + 1j * 4 * b * omega / (onp.pi * V)) * H[2], rel=1e-12)


def test_turbulence_response_is_that_of_the_linear_flight_in_the_gusts():
    """
    In a climb: the same as the rigid body with the analysis at the air's velocity and rates (the airplane's less the
    gusts', whose axes are along the flight path, horizontal, and down, turned into body axes by the attitude),
    linearized by central differences with its pitch and bank held, and hands off, with its covariance simulated step
    by step until it holds still.
    """
    from scipy import linalg

    from aerosandbox.dynamics.flight_dynamics.linearized_flight import _dryden

    airplane = make_airplane()
    airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, 0.1])  # Of a dihedral effect that holds the spiral
    trim = asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator"], flight_path_angle_deg=8.0,
                    analysis=DihedralAero)  # fmt: skip
    sigma_w, height = 0.5, 20.0
    added = asb.added_mass(trim.airplane, xyz_ref=mass_props.xyz_cg)
    thrust = trim.thrust * onp.array(trim.op_point.convert_axes(1.0, 0.0, 0.0, "wind", "body"), dtype=float)

    def rates_and_results(x, gust):
        phi, theta = x[6], x[7]
        to_body = onp.array([  # From north, east and down, at a heading of 0
            [onp.cos(theta), 0, -onp.sin(theta)],
            [onp.sin(phi) * onp.sin(theta), onp.cos(phi), onp.sin(phi) * onp.cos(theta)],
            [onp.cos(phi) * onp.sin(theta), -onp.sin(phi), onp.cos(phi) * onp.cos(theta)],
        ])  # fmt: skip
        air = onp.concatenate([x[:3] - to_body @ gust[:3], x[3:6] - to_body @ gust[3:]])
        flow = asb.DynamicsRigidBody3DBodyEuler(**dict(zip(STATES, air))).op_point
        aero = DihedralAero(trim.airplane, flow, xyz_ref=mass_props.xyz_cg).run()
        dyn = asb.DynamicsRigidBody3DBodyEuler(mass_props, **dict(zip(STATES, x)), added_mass=added)
        dyn.add_force(*flow.convert_axes(-aero["D"], aero["Y"], -aero["L"], "wind", "body"), axes="body")
        dyn.add_moment(aero["l_b"], aero["m_b"], aero["n_b"], axes="body")
        dyn.add_force(*thrust, axes="body")
        dyn.add_gravity_force()
        rates = onp.array([dyn.state_derivatives()[k] for k in STATES], dtype=float)
        speed = onp.linalg.norm(air[:3])
        specific_force = rates[2] + x[3] * x[1] - x[4] * x[0] - 9.81 * onp.cos(phi) * onp.cos(theta)
        results = [onp.degrees(onp.arctan2(air[2], air[0])), onp.degrees(onp.arcsin(air[1] / speed)),
                   -specific_force / 9.81]  # fmt: skip
        return onp.concatenate([rates, results])

    x0, zero = onp.array(trim._get_state(), dtype=float), onp.zeros(6)
    by_state = onp.stack([(rates_and_results(x0 + h * e, zero) - rates_and_results(x0 - h * e, zero)) / (2 * h)
                          for h, e in zip([1e-4] * 6 + [1e-6] * 2, onp.eye(8))], axis=1)  # fmt: skip
    by_gust = onp.stack([(rates_and_results(x0, 1e-4 * e) - rates_and_results(x0, -1e-4 * e)) / 2e-4 for e in onp.eye(6)], 1)
    A_gusts, B_gusts, C_gusts = [onp.asarray(x, float) for x in _dryden(sigma_w, height, 14.0, trim.airplane.b_ref)]
    lin = trim.linearize()
    for hands_off, moving in [(False, [0, 1, 2, 3, 4, 5]), (True, list(range(8)))]:  # Or but phi and theta, held
        n = len(moving) + 8
        A = onp.block([[by_state[:8][onp.ix_(moving, moving)], (by_gust[:8] @ C_gusts)[moving]],
                       [onp.zeros((8, len(moving))), A_gusts]])  # fmt: skip
        B = onp.vstack([onp.zeros((len(moving), 4)), B_gusts])
        C = onp.hstack([by_state[8:, moving], by_gust[8:] @ C_gusts])
        step = 0.01  # s; exact, as the noise's covariance over each step is
        A_step = linalg.expm(A * step)
        Z = linalg.expm(onp.block([[-A, B @ B.T], [onp.zeros((n, n)), A.T]]) * step)
        covariance, A_steps = Z[n:, n:].T @ Z[:n, n:], A_step  # Of one step
        for _ in range(18):  # Of twice as many steps: those so far, and as many after them
            covariance, A_steps = covariance + A_steps @ covariance @ A_steps.T, A_steps @ A_steps
        rms = onp.sqrt(onp.diag(C @ covariance @ C.T))
        gusts = lin.turbulence_response(sigma_w, height, hands_off=hands_off)
        assert list(gusts) == ["alpha_deg", "beta_deg", "load_factor"]
        assert [gusts[k] for k in gusts] == pytest.approx(rms, rel=1e-5)


class GliderAero(SimpleAero):
    """`SimpleAero`, whose least sink is at a lift coefficient of 0.77, below its stall."""

    CDi = 0.1


def test_turbulence_response_holds_a_margin_to_the_stall_in_an_optimization():
    """The least sink of a glider with a margin of 4 RMS values to the stall: at a higher speed, where it just holds."""

    def least_sink(margin: float | None):
        opti = asb.Opti()
        speed = opti.variable(init_guess=12.0, lower=5.0)
        glide = asb.Trim(make_airplane(), asb.OperatingPoint(velocity=speed), mass_props, ["Elevator"], thrust=0,
                         analysis=GliderAero)  # fmt: skip
        opti.minimize(-speed * np.sind(glide.flight_path_angle_deg))
        gusts = glide.linearize().turbulence_response(sigma_w=1.0, height_above_ground=20.0)
        if margin is not None:
            opti.subject_to(margin - glide.op_point.alpha_deg >= 4 * gusts["alpha_deg"])
        sol = opti.solve(verbose=False)
        return sol(speed), sol(glide.op_point.alpha_deg), sol(gusts["alpha_deg"])

    speed, alpha, rms = least_sink(None)
    alpha_stall = alpha + 2 * rms  # So that 4 RMS values do not fit there
    held_speed, held_alpha, held_rms = least_sink(alpha_stall)
    assert held_speed > 1.05 * speed
    assert alpha_stall - held_alpha == pytest.approx(4 * held_rms, rel=1e-6)
    glide = asb.Trim(make_airplane(), asb.OperatingPoint(velocity=held_speed), mass_props, ["Elevator"], thrust=0,
                     analysis=GliderAero)  # fmt: skip
    gusts = glide.linearize().turbulence_response(sigma_w=1.0, height_above_ground=20.0)
    assert gusts["alpha_deg"] == pytest.approx(held_rms, rel=1e-7)  # By numbers, at the solution


def test_turbulence_response_in_the_steepest_climb():
    """
    The steepest climb under a thrust limit, at a speed of the optimizer's choice, where the spiral grows: a margin of 4
    RMS values to the stall takes a few tenths of a degree of it, and nothing warns or turns NaN on the way (hands off,
    the RMS grew without bound as the slow modes neared neutral).
    """
    airplane = make_airplane()
    airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, 0.06])  # Of a spiral that grows in a climb

    def steepest(alpha_stall: float | None):
        opti = asb.Opti()
        speed = opti.variable(init_guess=14.0, lower=8.0)
        climb = opti.variable(init_guess=2.0, lower=-5.0, upper=30.0)
        trim = asb.Trim(airplane, asb.OperatingPoint(velocity=speed), mass_props, ["Elevator"],
                        flight_path_angle_deg=climb, analysis=DihedralAero)  # fmt: skip
        opti.maximize(climb)
        opti.subject_to(trim.thrust <= 4.0)
        gusts = trim.linearize().turbulence_response(sigma_w=1.0, height_above_ground=20.0)
        if alpha_stall is not None:
            opti.subject_to(alpha_stall - trim.op_point.alpha_deg >= 4 * gusts["alpha_deg"])
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            sol = opti.solve(verbose=False)
        assert [str(record.message) for record in records if "unstable" in str(record.message)] == []
        lin = asb.Trim(airplane, asb.OperatingPoint(velocity=sol(speed)), mass_props, ["Elevator"],
                       flight_path_angle_deg=sol(climb), analysis=DihedralAero).linearize()  # fmt: skip
        return sol(climb), sol(trim.op_point.alpha_deg), sol(gusts["alpha_deg"]), lin.modes()["spiral"]["eigenvalue_real"]

    climb, alpha, rms, spiral = steepest(None)
    held_climb, held_alpha, held_rms, held_spiral = steepest(alpha + 2 * rms + 4 * rms)  # Where 4 RMS values just fit
    assert spiral > 0 and held_spiral > 0
    assert held_climb == pytest.approx(climb, abs=1e-4) and held_rms == pytest.approx(rms, rel=1e-4)
    tight_climb, tight_alpha, tight_rms, _ = steepest(alpha + 2 * rms)  # Where they don't
    assert 0.05 < climb - tight_climb < 1.0
    assert alpha + 2 * rms - tight_alpha == pytest.approx(4 * tight_rms, rel=1e-6)


class PitchUnstableAero(DihedralAero):
    """`DihedralAero`, with its neutral point ahead of the center of gravity, so that its short period diverges."""

    x_np = 0.02


def test_turbulence_response_of_a_batch_and_of_unstable_trims():
    """
    A batch equals single calls. Where the spiral grows, nothing is NaN and nothing warns, as the pitch and bank are
    held; hands off, all is NaN, with one warning that names the spiral. Where the airplane is unstable in pitch, in
    straight flight the angle of attack and the load factor are NaN, and the sideslip isn't; one warning names it.
    Errors for odd arguments. A batch of banks, of which one is a turn, as single calls.
    """
    speeds, sigmas = onp.array([11.0, 14.0, 17.0]), onp.array([[0.3], [1.0]])
    airplane = make_airplane()
    airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, 0.1])  # Of a dihedral effect that holds the spiral
    lin = asb.Trim(airplane, asb.OperatingPoint(velocity=speeds), mass_props, ["Elevator"], analysis=DihedralAero).linearize()
    batch = lin.turbulence_response(sigmas, 50.0)
    for i, j in [(0, 0), (1, 2)]:
        single = asb.Trim(airplane, asb.OperatingPoint(velocity=speeds[j]), mass_props, ["Elevator"],
                          analysis=DihedralAero).linearize().turbulence_response(sigmas[i, 0], 50.0)  # fmt: skip
        for name, value in single.items():
            assert onp.shape(batch[name]) == (2, 3) and batch[name][i, j] == pytest.approx(value, rel=1e-9)
    for sigma_w, height, error in [
        (-0.1, 50.0, "sigma_w is the RMS of the vertical gust, 0 m/s or more, but it is -0.1"),
        (1.0, onp.array([10.0, 0.0, 5.0]), "height_above_ground is the height above the ground, above 0 m, but it is 0"),
        (onp.array([0.5, 1.0]), 50.0, "sigma_w of shape (2,) doesn't broadcast with the trim's batch of shape (3,)"),
    ]:
        with pytest.raises(ValueError, match=re.escape(error)):
            lin.turbulence_response(sigma_w, height)

    def flight(bank, climb, analysis=DihedralAero, hands_off=False):
        airplane = make_airplane()
        airplane.parts[0].xsecs[-1].xyz_le = np.array([0.04, 1, 0.06])  # Of a spiral that grows
        trim = asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator", "Aileron", "Rudder"],
                        bank_angle_deg=bank, flight_path_angle_deg=climb, analysis=analysis)  # fmt: skip
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            gusts = trim.linearize().turbulence_response(sigma_w=0.5, height_above_ground=100.0, hands_off=hands_off)
        return gusts, [str(record.message) for record in records if "unstable" in str(record.message)]

    straight, messages = flight(0.0, 0.0)  # A spiral of +0.01/s
    climbing, more = flight(0.0, 10.0)  # A spiral of +0.12/s
    assert messages == more == [] and not onp.isnan(list(straight.values()) + list(climbing.values())).any()
    assert climbing["alpha_deg"] == pytest.approx(straight["alpha_deg"], rel=0.1)
    unstable, [message] = flight(0.0, 0.0, PitchUnstableAero)
    assert message.startswith("The airplane is unstable in pitch at this trim (+")
    assert "`turbulence_response()` has no RMS of alpha_deg and load_factor (NaN)" in message
    assert [onp.isnan(value) for value in unstable.values()] == [True, False, True]
    free, [message] = flight(0.0, 0.0, hands_off=True)  # Hands off, the spiral grows
    assert message.startswith("The airplane is unstable at this trim (the spiral, +0.01 1/s, doubles in ")
    assert "`turbulence_response(hands_off=True)` has no RMS (NaN)" in message and all(onp.isnan(list(free.values())))
    batch, _ = flight(onp.array([0.0, 10.0]), 0.0)
    turning, _ = flight(10.0, 0.0)
    for name, value in straight.items():
        assert batch[name] == pytest.approx([value, turning[name]], rel=1e-9)


@pytest.mark.parametrize("kind", ["jacobian", "torch", "plain"])
def test_black_boxes_in_trim_and_stability_derivatives(kind):
    """
    A black box with derivatives of its own, from `jacobian=` or `library="torch"`, gives exact ones to `Trim`,
    `linearize()` and `run_with_stability_derivatives()` with numbers, without a word; one without them gives finite
    differences, with one warning each, that names it. For a batch of trims, too.
    """
    if kind == "torch":
        pytest.importorskip("torch")
        square = asb.black_box(lambda x: x**2, library="torch")
    elif kind == "jacobian":
        square = asb.black_box(lambda x: x**2, jacobian=lambda x: 2 * x)
    else:
        square = asb.black_box(lambda x: x**2)

    class Boxed(SimpleAero):
        def run(self, square=square):
            results = super().run()
            extra = 1e-4 * square(self.op_point.alpha_deg)  # A moment that grows with the square of the angle
            qSc = self.op_point.dynamic_pressure() * self.airplane.s_ref * self.airplane.c_ref
            return results | dict(Cm=results["Cm"] + extra, m_b=results["m_b"] + extra * qSc)

    class Formula(Boxed):
        def run(self):
            return super().run(square=lambda x: x**2)

    def trim(analysis):
        return asb.Trim(make_airplane(), asb.OperatingPoint(velocity=np.array([12.0, 14.0])), mass_props, ["Elevator"],
                        analysis=analysis, flight_path_angle_deg=3.0)  # fmt: skip

    expected = trim(Formula)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = trim(Boxed)
        stability = Boxed(result.airplane, result.op_point, xyz_ref=mass_props.xyz_cg).run_with_stability_derivatives()
    messages = [str(record.message) for record in records if "black box" in str(record.message)]
    if kind == "plain":
        assert len(messages) == 2 and all("has no derivatives of its own, so finite differences" in m for m in messages)
        with pytest.raises(NotImplementedError, match="needs numbers"):
            result.linearize()
    else:
        assert messages == []
        assert result.linearize().A == pytest.approx(expected.linearize().A, rel=1e-9, abs=1e-12)
    assert result.deflections_deg["Elevator"] == pytest.approx(expected.deflections_deg["Elevator"], abs=1e-6)
    exact = Formula(result.airplane, result.op_point, xyz_ref=mass_props.xyz_cg).run_with_stability_derivatives()
    assert stability["Cma"] == pytest.approx(exact["Cma"], rel=1e-9 if kind != "plain" else 1e-5)


def test_black_boxes_whose_derivatives_are_wrong():
    """
    The complex step of a function that drops the imaginary part, such as `abs(x) ** 2`, is found by its check as soon as
    the check can tell (not at the start of `Trim`, alpha = 0, where the slope is 0 either way), and raises its own
    `ValueError` in `Trim` or `linearize()`, in `run_with_stability_derivatives()` and in an `Opti`. A wrong `jacobian=` is
    used as given, in `run_with_stability_derivatives()` too, and compared with differences only where `Trim` finds no
    trim, whose error then says where they differ.
    """

    def analysis(square, scale=1e-4):
        class Boxed(SimpleAero):
            def run(self):
                results = super().run()
                extra = scale * square(self.op_point.alpha_deg)
                qSc = self.op_point.dynamic_pressure() * self.airplane.s_ref * self.airplane.c_ref
                return results | dict(Cm=results["Cm"] + extra, m_b=results["m_b"] + extra * qSc)

        return Boxed

    def trim(analysis, velocity=np.array([12.0, 14.0]), **kwargs):
        return asb.Trim(make_airplane(), asb.OperatingPoint(velocity=velocity), mass_props, ["Elevator"],
                        analysis=analysis, flight_path_angle_deg=3.0, **kwargs)  # fmt: skip

    def drops():
        return asb.black_box(lambda x: abs(x) ** 2, fd_method="complex")

    with pytest.raises(ValueError, match="drops the imaginary part"):
        trim(analysis(drops())).linearize()
    two = asb.black_box(lambda x: onp.array([x, abs(x) ** 2]), n_out=2, fd_method="complex")  # The first shows a slope at 0
    with pytest.raises(ValueError, match="drops the imaginary part"):
        trim(analysis(lambda x: two(x)[1]), velocity=12.0).linearize()
    op_point = asb.OperatingPoint(velocity=12.0, alpha_deg=3.0)
    with pytest.raises(ValueError, match="drops the imaginary part"):
        analysis(drops())(make_airplane(), op_point).run_with_stability_derivatives()
    opti = asb.Opti()
    trim(analysis(drops()), velocity=12.0, opti=opti)
    with pytest.raises(ValueError, match="drops the imaginary part"):
        opti.solve(verbose=False)

    wrong = asb.black_box(lambda x: x**2, jacobian=lambda x: 10.0)  # Where it is 2 x
    stability = [
        analysis(square)(make_airplane(), op_point).run_with_stability_derivatives()["Cma"]
        for square in (wrong, lambda x: x**2)
    ]
    assert stability[0] - stability[1] == pytest.approx(1e-4 * (10 - 2 * 3) * 180 / np.pi, rel=1e-9)
    with pytest.raises(asb.Trim.TrimError) as error:
        trim(analysis(wrong, scale=1.0))
    found = re.search(r"The black box of the lambda at line \d+, column \d+ of test_trim.py: its `jacobian` gives 10 for the derivative of its output by x, where central differences give "
                      r"(\S+) \(to \S+\), at x = (\S+)\.", str(error.value))  # fmt: skip
    assert found is not None, str(error.value)
    assert float(found[1]) == pytest.approx(2 * float(found[2]), rel=1e-5)
