"""The linear dynamics of an airplane about a trim, from `Trim.linearize()`."""

import functools
from typing import TYPE_CHECKING, Any

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject
from aerosandbox.dynamics.flight_dynamics.airplane import _characteristic_polynomial, _modes
from aerosandbox.numpy._dispatch import _precision, check_at_solution, hold, jacobian_of
from aerosandbox.numpy.typing import Array, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.dynamics.flight_dynamics.trim import Trim

_LONGITUDINAL, _LATERAL = (0, 2, 4, 7), (1, 3, 5, 6)  # Of the states u, v, w, p, q, r, phi, theta

# `turbulence_response()`: the states of the gusts' filters (u_g; v_g's two; w_g's two; p_g; w_g and v_g low-passed for
# q_g and r_g) after those of the airplane, by group in symmetric flight, and its results, those of each group
_FILTERS_LONGITUDINAL, _FILTERS_LATERAL = (8, 11, 12, 14), (9, 10, 13, 15)
_RESPONSES = ("alpha_deg", "beta_deg", "load_factor")
_RESPONSES_LONGITUDINAL, _RESPONSES_LATERAL = (0, 2), (1,)


class LinearizedFlight(AeroSandboxObject):
    """
    The linear dynamics of an airplane about a trim: d(x)/dt = A @ x + B @ u, for small changes x of its state and u of
    its inputs from those of the trim. `Trim.linearize()` makes it; `asb.LinearizedFlight(trim, A, B)` takes matrices of
    your own, such as with a thrust that changes with the speed (see `Trim.linearize()`).
    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    A : Array
        The derivatives of the rates of the states by the states, of shape (..., 8, 8), with the axes of the trim's batch
        first. The thrust stays the same when the speed changes: a propeller's falls as the speed grows, which damps
        the phugoid; `Trim.linearize()` shows how to put that in.
    B : Array
        The derivatives of the rates of the states by the inputs, of shape (..., 8, len(inputs)).
    states : tuple[str, ...]
        The states, those of `asb.DynamicsRigidBody3DBodyEuler`: "u", "v", "w", the velocity in body axes (x forward,
        y right, z down) [m/s]; "p", "q", "r", the angular velocity in body axes [rad/s]; "phi" and "theta", the bank
        and pitch angles [rad]. The heading and the position don't change the others.
    inputs : tuple[str, ...]
        The trim's `controls`, whose deflections are in degrees, and "thrust" [N], which acts along the trim's thrust
        line.
    trim : Trim
        The trim.
    """

    states = ("u", "v", "w", "p", "q", "r", "phi", "theta")

    def __init__(self, trim: "Trim", A: Array, B: Array):
        self.trim = trim
        self.A = A
        self.B = B

    @property
    def inputs(self) -> tuple[str, ...]:
        return (*self.trim.controls, "thrust")

    def __repr__(self) -> str:
        return f"LinearizedFlight(states={self.states}, inputs={self.inputs}, shape of A {np.shape(self.A)})"

    def modes(self) -> dict[str, dict[str, Vectorizable]]:
        """
        Compute the dynamic modes: those of `asb.get_modes()`, with the same names and keys, from these dynamics.

        So they hold in climbs and descents, turns, and with a thrust line off the center of gravity, where
        `get_modes()`, whose equations are those of straight and level flight, can be wrong: in a climb, it can give
        the spiral's sign wrong. They also count the added mass of the air, which `get_modes()` leaves out: with it, the
        roll mode of a light airplane is 11% slower, and its short period oscillates 13% more slowly. They leave out the
        lag of lift and the wing's downwash reaching the tail late, which move the short period by 19 to 62% and the
        roll mode by 6 to 27%, and that the air's density changes with the height, which makes the phugoid of a
        transport at 11 km faster and less damped than they say (see `Trim.linearize()`).

        In straight flight without sideslip, the longitudinal states (u, w, q, theta) and the lateral ones (v, p, r,
        phi) do not act on each other, so each has a characteristic polynomial of its own, whose roots are named by
        the rules of `get_modes()`. Where they are coupled, as in a turn or with one engine out, the longitudinal
        modes are the four eigenvalues that the coupling carries on from those of the longitudinal states alone, and
        the lateral modes are the other four: the factors of the characteristic polynomial of all eight that continue
        those of the two groups, by Newton's method from them. Where a longitudinal and a lateral eigenvalue come close,
        so that the factors can't be told apart, all modes are NaN. In an optimization, the names are decided and
        held as in `get_modes()`, whose notes tell how, with the same warnings.

        Returns
        -------
        dict[str, dict[str, Vectorizable]]
            As `get_modes()`: "phugoid", "short_period", "roll_subsidence", "dutch_roll" and "spiral", each with the
            keys that it gives, and the shape of the trim's batch.
        """
        trim = self.trim
        return _modes_of(self.A, trim.g, trim.op_point.velocity, trim.aero["CD"], trim.aero["CL"])

    def characteristic_polynomial(self) -> Array:
        """
        Give the characteristic polynomial det(s * I - A) of all eight states, whose roots are the eigenvalues of the
        modes: for constraints on the modes in an optimization that hold where modes merge, and in turns, too.

        Its coefficients are sums of products of the entries of `A`, so they are smooth (C-infinity) functions of the
        design everywhere, and finite, as those of `get_characteristic_polynomials()`, whose notes show how to
        constrain the modes with them. Here the polynomial is of the eighth degree, and has the roots of both of those.

        Returns
        -------
        Array
            The coefficients [1, a7, a6, ..., a0] of s^8 + a7 * s^7 + ... + a0, highest power first as from `np.poly()`,
            so that `np.polyval(p, s)` gives its value and `np.roots(p)` the eigenvalues [1/sec]. Of shape (9, ...),
            with the trim's batch after the coefficients, as in `get_characteristic_polynomials()`.

        Notes
        -----
        **No real eigenvalue faster than sigma.** p(sigma) is the product of (sigma - eigenvalue) over the eight
        eigenvalues. So p(sigma) < 0 exactly where an odd number of real eigenvalues are above sigma. The phugoid and
        the short period are usually complex pairs, which don't change the sign. While at most one real eigenvalue can
        be above sigma, such as the spiral's, p(sigma) >= 0 says that none is. For a spiral that doubles in no less
        than 20 s, in a climb:

        >>> trim = asb.Trim(airplane, asb.OperatingPoint(velocity=15), mass_props, ["Elevator"], flight_path_angle_deg=6)
        >>> p = trim.linearize().characteristic_polynomial()
        >>> spiral_is_slow = np.polyval(p, np.log(2) / 20) >= 0

        Its size is about the product of the sizes of the eigenvalues; divide it by a fixed number of that size to
        scale it. a0 = p(0) < 0 means a real positive eigenvalue.
        """
        return np.stack(np.broadcast_arrays(1.0, *_coefficients(self.A)))

    def turbulence_response(
        self, sigma_w: Vectorizable, height_above_ground: Vectorizable, *, hands_off: bool = False
    ) -> dict[str, Vectorizable]:
        """
        Compute how far turbulence swings the airplane about this trim, as if somebody holds its pitch and bank, or with
        `hands_off=True` as if nobody does: the RMS of its angles of attack and sideslip and of its load factor in the
        Dryden turbulence of MIL-F-8785C. Held, they understate a glider that flies free by up to 2 times.
        Experimental: its names, arguments and results may change in any 5.x release.

        **The turbulence** is that of MIL-F-8785C (3.7.1.2, 3.7.2, 3.7.3.4, 3.7.5), whose scale lengths and horizontal
        intensities follow from the height h above ground. Below 305 m (1000 ft): L_w = h, L_u = L_v =
        h / (0.177 + 0.000823 h)^1.2, and sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4, with h in feet; below
        3.05 m (10 ft), where its formulas start, those of 3.05 m. Above 610 m (2000 ft): 533 m (1750 ft) for all
        three, and sigma_u = sigma_v = sigma_w. Between, where the standard gives neither, linearly from the one to the
        other. u_g is along the flight path, horizontal, and w_g vertical. The airplane flies through it as through a
        frozen field, at its airspeed. The gradients of the gusts along the flight path and over the wingspan (`b_ref`)
        turn it as rates p_g, q_g and r_g of the air, as in the standard.

        **sigma_w** near the ground is a tenth of the wind 6 m (20 ft) above it, by the standard: 0.5 m/s in a wind of
        5 m/s. The standard calls winds of 15, 30 and 45 knots there light, moderate and severe: sigma_w of 0.77, 1.5
        and 2.3 m/s.

        **The airplane** moves as `lin.A` says, with its pitch theta and bank phi held at the trim, as a pilot or an
        autopilot flies through turbulence, and its speed free. So the phugoid and the spiral, which they hold, don't
        count, also where they grow; FAA AC 25.341-1 (7.7.1) leaves them out of gust loads too, as "very low frequency
        modes that do not affect load responses". What moves are u, w and q, as in the short period and, more slowly,
        the speed with the pitch held, and v, p and r, as in the Dutch roll and the roll mode. The speed is free, so that
        the airplane follows slow gusts along the flight path as far as its drag and weight let it, as a light glider
        does within seconds: with its speed held too, the swings of a glider of 67 g came out up to 4 times too large.
        The gusts act on it through the analysis's exact derivatives by the velocity and the rates of the air: all of
        `lin.A`'s columns of u, v, w, p, q and r but those of the rigid body and its added mass (as in
        `trim.linearize()`), so a thrust that changes with the speed, as in the example of `Trim.linearize()`, sees the
        air's speed, too. The RMS values come from the Lyapunov equation of the airplane and the gusts' filters, exactly
        for this linear model, with exact derivatives in the library of the trim.

        **Hands off**, as a model glider flies, nobody holds the phugoid and the spiral. Where they die out within
        seconds (see their "eigenvalue_real" in `lin.modes()`), as on that glider, they swing it too: its swings in
        gusts were up to 2 times larger than with its pitch and bank held, and `hands_off=True` gives them, with all
        eight states of `lin.A` (in its flights of 2.5 minutes hands off at 2.6 m/s, with the lag of lift below, the
        angle that its wing's lift follows swung 1.05 times alpha_deg, and the air's own angle 1.24 times; at a margin
        of 7 RMS values, none of 100 flights touched the stall's onset, at 6, 2 did). Where they die out over minutes,
        as on a light airplane, it wanders far from the trim before they hold still, so hands off is no measure of it.

        **What it leaves out.** The analysis gives each wing the lift of a steady flow at each instant. A real wing's
        lift builds up over a few chords of travel after a change, and a gust's lift as the gust enters along the
        chord, with the push of the air's acceleration on the wing's added mass (the functions of Wagner and Kuessner,
        for wings of finite span by R. T. Jones, NACA Report 681, 1940); and the tail meets the wing's downwash late.
        With these, in linear models of five airplanes (a light airplane of 635 kg, a motor glider of 3 m, trainers of
        1.5 and 0.9 m, and a glider of 67 g) with pitch and bank held, the angle that the main wing's lift follows, and
        by which it stalls, swings 0.79 to 0.90 times alpha_deg (0.86 to 0.88 on the light airplane, 0.79 on the
        glider): so in these, alpha_deg is on the safe side for the stall, by 10 to 27%. load_factor is 0.71 to 0.91
        times as large (the glider's the smallest), and beta_deg 0.90 to 1.03 times. The air's own angle of attack,
        which alpha_deg gives, swings 0.99 to 1.05 times as far on the four powered airplanes, and 1.33 times on the
        glider, which rides the gusts less while its wing's lift follows less. Hands off, the glider's wing's angle
        swings 0.94 to 1.08 times alpha_deg at 2.6 and 3 m/s. Also left out: the variation of the gusts over the span,
        but for p_g, the patches of real turbulence, and von Karman's spectra.

        **Keep the stall 7 RMS values away.** Near the stall, the airplane swings further than these RMS values say,
        and it crosses the stall far more often than a Gaussian with them would: so hold the margin to the stall as a
        multiple of the RMS, as in the example, and read no probability from it. In nonlinear flights of 2.5 minutes
        with the lag of lift, 100 per case, of the light airplane, the two trainers and the glider, each with two simple
        pilots who hold pitch and bank without delay (at crossovers of 1 and 0.3 times sqrt(g / b_ref)): at a margin of
        7 RMS values, at most 3 of 100 flights touched the onset of the main wing's stall, and none departed; at 9, none
        touched; at 6, up to 14 of 100 touched, and 1 departed; at 4, up to 83 touched, and up to 46 departed. Without
        the lag, the same flights touched as often or more often. The wing's angle swung 0.75 to 0.98 times alpha_deg,
        and the air's own angle 1.01 to 1.10 times, on the glider 1.3 to 1.4 times.

        **Where these numbers don't hold:** a very light glider at its least-sink speed. On the glider of 67 g there
        (2.33 m/s), the lag takes its Dutch roll close to neutral (to -1.8 1/s from -3.75 in the linear model, and near
        0 in the flights), and all its flights with the lag departed, held or hands off, even at a margin of 9; at
        2.6 m/s, they held as above.

        **Where the airplane is unstable** with its pitch and bank held, in pitch (with its center of gravity too far
        aft), in its Dutch roll, or in speed (beyond the back side of its drag curve), gusts take it ever further, with
        no steady RMS: the results are NaN, and it warns once. In straight flight, wings level and without sideslip, the
        longitudinal and the lateral motions do not see each other, so a Dutch roll that grows leaves alpha_deg and
        load_factor their RMS. With `hands_off=True`, all results are NaN where any mode grows, the phugoid and the
        spiral too. In an optimization, they are not made NaN: the solve warns if the airplane is unstable at the
        solution.

        Parameters
        ----------
        sigma_w : Vectorizable
            The RMS of the vertical gust [m/s], 0 or more.
        height_above_ground : Vectorizable
            The height of the flight above the ground, for the scale lengths [m], above 0.
        hands_off : bool
            Whether nobody holds the airplane, so that its phugoid and spiral swing it too: for a glider that flies
            free, whose phugoid and spiral die out within seconds. By default, its pitch and bank are held.

        Returns
        -------
        dict[str, Vectorizable]
            The RMS of each change from the trim, in the shape of the trim's batch (broadcast with those of the
            arguments):

            - "alpha_deg" and "beta_deg": the angles of attack and of sideslip of the air over the airplane, with the
              gusts [deg];
            - "load_factor": the load factor, as an accelerometer at the center of gravity reads it along the body's z
              axis [-].

        Raises
        ------
        ValueError
            Where `sigma_w` is negative, `height_above_ground` is not above 0, or either doesn't broadcast with the
            trim's batch.

        Examples
        --------
        A margin to the stall of seven RMS values, for a glider whose speed is a variable, at 10 m in gusts of 0.2 m/s:

        >>> speed = opti.variable(init_guess=15, lower=10)
        >>> trim = asb.Trim(airplane, asb.OperatingPoint(velocity=speed), mass_props, ["Elevator"], thrust=0)
        >>> gusts = trim.linearize().turbulence_response(sigma_w=0.2, height_above_ground=10)
        >>> alpha_stall = 12  # degrees: where the lift curve of the wing bends over
        >>> opti.subject_to(alpha_stall - trim.op_point.alpha_deg >= 7 * gusts["alpha_deg"])
        """
        from aerosandbox.dynamics.flight_dynamics.added_mass import added_mass

        trim, A = self.trim, self.A
        _check_gusts(sigma_w, height_above_ground, A)
        op_point = trim.op_point
        state = trim._get_state()
        velocity, rates, (bank, pitch) = state[:3], state[3:6], state[6:]
        moving = _moving(hands_off)
        speed = op_point.velocity

        ### The gusts in body axes: the standard's axes are along the flight path, horizontal, and down
        A_gusts, B_gusts, C_gusts = _dryden(sigma_w, height_above_ground, speed, trim.airplane.b_ref)
        down = op_point.convert_axes(*trim._get_down(), from_axes="wind", to_axes="body")
        climb = sum(a * b for a, b in zip(velocity, down))
        along = [a - climb * b for a, b in zip(velocity, down)]
        along = [x / sum(y**2 for y in along) ** 0.5 for x in along]
        across = [down[(i + 1) % 3] * along[(i + 2) % 3] - down[(i + 2) % 3] * along[(i + 1) % 3] for i in range(3)]
        axes = _matrix([[along[i], across[i], down[i]] for i in range(3)])
        C_gusts = np.concatenate([axes @ C_gusts[..., :3, :], axes @ C_gusts[..., 3:, :]], axis=-2)  # (..., 6, 8)

        ### What the gusts do: the air sees the airplane's velocity and rates less the gusts'
        masses = added_mass(trim.airplane, density=op_point.atmosphere.density(), xyz_ref=trim.mass_props.xyz_cg)
        rigid = jacobian_of(functools.partial(_rigid_body_rates, trim, masses), _onp.zeros(6), like=A)
        batch = np.broadcast_shapes(np.shape(A)[:-2], np.shape(A_gusts)[:-2])

        def to_batch(x, rows, columns):
            return np.broadcast_to(x, (*batch, rows, columns))

        A_all = np.concatenate(
            [
                np.concatenate([to_batch(A, 8, 8), to_batch((rigid - A[..., :6]) @ C_gusts, 8, 8)], axis=-1),
                np.concatenate([to_batch(_onp.zeros((8, 8)), 8, 8), to_batch(A_gusts, 8, 8)], axis=-1),
            ],
            axis=-2,
        )
        B_all = np.concatenate([to_batch(_onp.zeros((8, 4)), 8, 4), to_batch(B_gusts, 8, 4)], axis=-2)

        ### The results, as rows on the states of the airplane and of the gusts (of which those of phi and theta stay 0)
        e = _onp.eye(16)
        gusts = np.concatenate([to_batch(_onp.zeros((6, 8)), 6, 8), to_batch(C_gusts, 6, 8)], axis=-1)
        du, dv, dw = [e[i] - gusts[..., i, :] for i in range(3)]  # Of the air's velocity
        u, v, w, speed_, p, q, phi, theta = [np.asarray(x)[..., None] for x in (*velocity, speed, *rates[:2], bank, pitch)]
        degrees = 180 / np.pi
        airspeed = (u * du + v * dv + w * dw) / speed_
        specific_force = (  # Along z, in body axes, as an accelerometer reads it: dw/dt + p v - q u - g cos(phi) cos(theta)
            A_all[..., 2, :]
            + p * e[1] + v * e[3] - q * e[0] - u * e[4]
            + trim.g * (np.sin(phi) * np.cos(theta) * e[6] + np.cos(phi) * np.sin(theta) * e[7])
        )  # fmt: skip
        C = np.stack(
            np.broadcast_arrays(
                degrees * (u * dw - w * du) / (u**2 + w**2),
                degrees * (dv - v / speed_ * airspeed) / (u**2 + w**2) ** 0.5,
                specific_force / trim.g,
            ),
            axis=-2,
        )  # (..., 3, 16)

        ### The Lyapunov equation, for the longitudinal and the lateral states apart where they are, and NaN where they grow
        tolerance = _precision(A) ** 0.5
        sideslip = velocity[1] / speed
        is_symmetric = hold(
            lambda *values: bool(_onp.all(_is_symmetric(*values, tolerance=tolerance))),
            A,
            bank,
            sideslip,
            message="whether the flight is straight and symmetric, so that `turbulence_response()` takes its longitudinal "
            "and lateral states apart",
        )
        check_at_solution(
            functools.partial(_unstable, tolerance=tolerance, is_nan=not np.is_symbolic(A), hands_off=hands_off),
            A,
            bank,
            sideslip,
        )
        grows = None
        if not np.is_symbolic(A):  # With values: where a part grows, a stable one in its place, and then NaN
            values = [_onp.broadcast_to(np.get_value(x), batch + s) for x, s in ((A, (8, 8)), (bank, ()), (sideslip, ()))]
            symmetric = _is_symmetric(*values, tolerance=tolerance)
            grows = _growing(values[0], symmetric, hands_off)
            longitudinal = _onp.isin(_onp.arange(16), _LONGITUDINAL + _FILTERS_LONGITUDINAL)
            apart = longitudinal[:, None] != longitudinal[None, :]
            A_all = np.where(symmetric[..., None, None] & apart, 0.0, A_all)
            of_longitudinal = _onp.isin(_onp.arange(len(_RESPONSES)), _RESPONSES_LONGITUDINAL)
            C = np.where(symmetric[..., None, None] & (of_longitudinal[:, None] != longitudinal), 0.0, C)
            lon, lat = [_onp.isin(_onp.arange(16), states) for states in moving]
            lon_grows, lat_grows = grows[..., 0, None, None], grows[..., 1, None, None]
            replaced = (lon_grows & (lon[:, None] & lon)) | (lat_grows & (lat[:, None] & lat))
            replaced = replaced | (lon_grows & lat_grows & ((lon | lat)[:, None] & (lon | lat)))
            A_all = np.where(replaced, -e, A_all)
        gusty = [states + filters for states, filters in zip(moving, (_FILTERS_LONGITUDINAL, _FILTERS_LATERAL))]
        groups = [(gusty[0], _RESPONSES_LONGITUDINAL), (gusty[1], _RESPONSES_LATERAL)]
        if not is_symmetric:
            groups = [(sorted(gusty[0] + gusty[1]), range(len(_RESPONSES)))]
        results: list = [None] * len(_RESPONSES)
        for states, responses in groups:
            states, responses = _onp.array(states), _onp.array(responses)
            B_part = B_all[..., states, :]
            X = _lyapunov(A_all[..., states[:, None], states], B_part @ np.swapaxes(B_part, -1, -2))
            C_part = C[..., responses[:, None], states]
            variances = np.einsum("...ki,...ij,...kj->...k", C_part, X, C_part)
            for k, i in enumerate(responses):
                results[i] = variances[..., k] ** 0.5
        if grows is not None:
            for k in range(len(_RESPONSES)):
                results[k] = np.where(grows[..., 0 if k in _RESPONSES_LONGITUDINAL else 1], _onp.nan, results[k])
        return {name: _onp.asarray(x)[()] if np.library_of(x) is None else x for name, x in zip(_RESPONSES, results)}


def _modes_of(A, g: float, velocity: Vectorizable, CD: Vectorizable, CL: Vectorizable) -> dict[str, dict[str, Vectorizable]]:
    """
    The modes of `LinearizedFlight.modes()` from its `A` (..., 8, 8), with the approximations of the phugoid of
    `get_modes()` from the speed and the lift and drag coefficients; also for `asb.review()`.
    """
    longitudinal, lateral = _split_characteristic_polynomial(A)
    modes = _modes(longitudinal, lateral, roll_damping=A[..., 3, 3])
    shape = np.shape(A)[:-2]  # Of the batch
    modes["phugoid"]["eigenvalue_imag_approx"] = np.broadcast_to(2**0.5 * g / velocity, shape)
    modes["phugoid"]["damping_ratio_approx"] = np.broadcast_to(2**-0.5 * CD / CL, shape)
    return modes


def _coefficients(A) -> list:
    """
    The coefficients [a_{n-1}, ..., a_0] of det(s * I - A) for matrices A (..., n, n), by the recursion of Faddeev and
    LeVerrier: M_1 = I, a_{n-k} = -trace(A M_k) / k, M_{k+1} = A M_k + a_{n-k} I.
    """
    n = np.shape(A)[-1]
    identity = _onp.eye(n)
    coefficients = []
    M: Any = identity
    for k in range(1, n + 1):
        AM = A @ M
        coefficient = -sum(AM[..., i, i] for i in range(n)) / k
        coefficients.append(coefficient)
        M = AM + np.asarray(coefficient)[..., None, None] * identity
    return coefficients


def _matrix(rows: list[list]) -> Array:
    """A matrix (..., n, m) of nested lists of its entries, which may be numbers or arrays."""
    entries = np.broadcast_arrays(*[entry for row in rows for entry in row])
    return np.reshape(np.stack(entries, axis=-1), (*np.shape(entries[0]), len(rows), len(rows[0])))


def _split_characteristic_polynomial(A, steps: int = 8) -> tuple[tuple, tuple]:
    """
    Split the characteristic polynomial of A (..., 8, 8) into two of the fourth degree, of the longitudinal modes and
    of the lateral ones: those that continue the polynomials of the longitudinal and the lateral states alone, by Newton's
    method from them. Where these states do not act on each other, these are the factors, and the steps change nothing.
    Returns the coefficients (a3, a2, a1, a0) of each; NaN where the steps have not converged, to sqrt(eps) of the sizes
    of the products in each coefficient.
    """

    def block(states):
        return [[A[..., i, j] for j in states] for i in states]

    a = list(_characteristic_polynomial(block(_LONGITUDINAL)))
    b = list(_characteristic_polynomial(block(_LATERAL)))
    target = _coefficients(A)

    def residuals_and_sizes(a, b):
        pa, pb = [1.0, *a], [1.0, *b]
        terms = [[pa[i] * pb[k - i] for i in range(5) if 0 <= k - i <= 4] for k in range(1, 9)]
        return [sum(t) - c for t, c in zip(terms, target)], [
            sum(np.abs(x) for x in t) + np.abs(c) for t, c in zip(terms, target)
        ]

    for _ in range(steps):
        pa, pb = [1.0, *a], [1.0, *b]
        residuals, _ = residuals_and_sizes(a, b)
        zero = 0 * A[..., 0, 0]
        # The derivatives of the coefficient of s^(8 - k) of the product by a_i and by b_i
        jacobian = _matrix(
            [
                [pb[k - i] if 0 <= k - i <= 4 else zero for i in range(1, 5)]
                + [pa[k - i] if 0 <= k - i <= 4 else zero for i in range(1, 5)]
                for k in range(1, 9)
            ]
        )
        step = np.linalg.solve(jacobian, np.stack(np.broadcast_arrays(*residuals), axis=-1)[..., None])[..., 0]
        a = [a[i] - step[..., i] for i in range(4)]
        b = [b[i] - step[..., 4 + i] for i in range(4)]

    residuals, sizes = residuals_and_sizes(a, b)
    tolerance = _precision(A) ** 0.5
    has_converged = functools.reduce(np.logical_and, [np.abs(r) <= tolerance * s for r, s in zip(residuals, sizes)])
    longitudinal, lateral = [tuple(np.where(has_converged, x, np.nan) for x in coefficients) for coefficients in (a, b)]
    return longitudinal, lateral


def _dryden(sigma_w, height, speed, span) -> tuple[Array, Array, Array]:
    """
    MIL-F-8785C's Dryden turbulence (3.7.1.2, 3.7.2.1, 3.7.3.4, figures 10 and 11, and 3.7.5), met at `speed` [m/s] by
    an airplane of this span [m], at `height` [m] above the ground: the shaping filters (A, B, C), of shapes (..., 8, 8),
    (..., 8, 4) and (..., 6, 8), that make the gusts from four white noises of unit intensity. Their states: u_g; two of
    v_g; two of w_g; p_g; w_g and v_g low-passed over 4b/(pi V) and 3b/(pi V). Their outputs: the gusts' velocity u_g,
    v_g, w_g [m/s] and rates p_g, q_g, r_g [rad/s], as those of the air, in the standard's axes (x along the flight
    path, horizontal, z down). In the distance flown, the spectra are those of the standard; in time, at the speed.
    """
    feet = 0.3048
    h = np.maximum(height / feet, 10.0)  # [ft]. The standard's formulas start at 10 ft
    low = 0.177 + 0.000823 * np.minimum(h, 1000.0)  # 1 at 1000 ft, where the low-altitude model ends
    between = np.clip((h - 1000.0) / 1000.0, 0.0, 1.0)  # Towards the medium- and high-altitude model, at 2000 ft
    L_uv = feet * (np.minimum(h, 1000.0) / low**1.2 * (1 - between) + 1750.0 * between)  # [m]
    L_w = feet * (np.minimum(h, 1000.0) * (1 - between) + 1750.0 * between)
    sigma_uv = sigma_w * (low**-0.4 * (1 - between) + between)

    # u_g = k_u / (1 + tau_u s); v_g and w_g = k (1 + 3^0.5 tau s) / (1 + tau s)^2, of states e1 = n / (1 + tau s) and
    # e2 = e1 / (1 + tau s), so that v_g = k (3^0.5 e1 + (1 - 3^0.5) e2); p_g = k_p / (1 + tau_p s)
    rate_u, rate_v, rate_w = speed / L_uv, speed / L_uv, speed / L_w  # 1 / tau
    rate_p = rate_q = np.pi * speed / (4 * span)
    rate_r = np.pi * speed / (3 * span)
    k_u = sigma_uv * (2 * L_uv / speed) ** 0.5
    k_v, k_w = sigma_uv * (L_uv / speed) ** 0.5, sigma_w * (L_w / speed) ** 0.5
    k_p = sigma_w * (0.8 * np.pi * (np.pi * L_w / (4 * span)) ** (1 / 3) / (L_w * speed)) ** 0.5
    root = 3**0.5
    v_g = [0, root * k_v, (1 - root) * k_v, 0, 0, 0, 0, 0]
    w_g = [0, 0, 0, root * k_w, (1 - root) * k_w, 0, 0, 0]
    A = _matrix(
        [
            [-rate_u, 0, 0, 0, 0, 0, 0, 0],
            [0, -rate_v, 0, 0, 0, 0, 0, 0],
            [0, rate_v, -rate_v, 0, 0, 0, 0, 0],
            [0, 0, 0, -rate_w, 0, 0, 0, 0],
            [0, 0, 0, rate_w, -rate_w, 0, 0, 0],
            [0, 0, 0, 0, 0, -rate_p, 0, 0],
            [*[rate_q * x for x in w_g[:6]], -rate_q, 0],  # d(z_q)/dt = (w_g - z_q) / tau_q
            [*[rate_r * x for x in v_g[:6]], 0, -rate_r],
        ]
    )
    B = _matrix(
        [[k_u * rate_u, 0, 0, 0], [0, rate_v, 0, 0], [0, 0, 0, 0], [0, 0, rate_w, 0], [0, 0, 0, 0], [0, 0, 0, k_p * rate_p]]
        + [[0, 0, 0, 0]] * 2
    )
    # q_g = -(s / V) / (1 + tau_q s) w_g = -(w_g - z_q) / (V tau_q), the air's (the standard's is dw_g/dx, as the
    # airplane's own rate: the air that it meets turns the other way); r_g = +(s / V) / (1 + tau_r s) v_g likewise
    C = _matrix(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            v_g,
            w_g,
            [0, 0, 0, 0, 0, 1, 0, 0],
            [*[-np.pi / (4 * span) * x for x in w_g[:6]], np.pi / (4 * span), 0],
            [*[np.pi / (3 * span) * x for x in v_g[:6]], 0, -np.pi / (3 * span)],
        ]
    )
    return A, B, C


def _rigid_body_rates(trim: "Trim", added_mass: Array, changes) -> Array:
    """
    The rates of the states of `LinearizedFlight` (..., 8) of the rigid body alone, with its added mass, at the trim plus
    `changes` of u, v, w, p, q, r: what of `lin.A` does not come from the air.
    """
    from aerosandbox.dynamics.rigid_body import DynamicsRigidBody3DBodyEuler

    u, v, w, p, q, r, phi, theta = [x + changes[i] if i < 6 else x for i, x in enumerate(trim._get_state())]
    dyn = DynamicsRigidBody3DBodyEuler(
        mass_props=trim.mass_props, u_b=u, v_b=v, w_b=w, phi=phi, theta=theta, p=p, q=q, r=r, added_mass=added_mass
    )
    rates = dyn.state_derivatives()
    shape = trim._get_batch_shape(trim.op_point)
    return np.stack(
        [np.broadcast_to(rates[k], shape) for k in ("u_b", "v_b", "w_b", "p", "q", "r", "phi", "theta")], axis=-1
    )


def _lyapunov(A, Q) -> Array:
    """
    The symmetric X of A X + X A^T + Q = 0, for A and Q of shape (..., n, n): a linear system of its n (n + 1) / 2 unknowns,
    smooth in A and Q, in their library.
    """
    n = np.shape(A)[-1]
    rows, columns = _onp.triu_indices(n)
    m = len(rows)
    unknown = _onp.zeros((n, n), int)  # Of each entry of X
    unknown[rows, columns] = unknown[columns, rows] = _onp.arange(m)
    identity = _onp.eye(n)
    # The derivatives of (A X + X A^T)[a, b] by X[c, d]: A[a, c] where b = d, and A[b, d] where a = c
    by_entries = np.einsum("...ac,bd->...abcd", A, identity) + np.einsum("ac,...bd->...abcd", identity, A)
    by_entries = np.reshape(by_entries, (*np.shape(A)[:-2], n * n, n * n))
    by_unknowns = by_entries[..., rows * n + columns, :] @ (unknown.reshape(-1)[:, None] == _onp.arange(m)).astype(float)
    x = np.linalg.solve(by_unknowns, -Q[..., rows, columns][..., None])[..., 0]
    return x[..., unknown]


def _is_symmetric(A, bank, sideslip, *, tolerance: float) -> _onp.ndarray:
    """
    Of the values of `lin.A` (..., 8, 8), the bank [rad] and the sideslip v / V: where the flight is straight and
    symmetric, so that the longitudinal and the lateral states, and their gusts, do not act on each other (to rounding).
    """
    A, bank, sideslip = (_onp.asarray(x, float) for x in (A, bank, sideslip))
    couplings = _onp.maximum(
        _onp.abs(A[..., _LONGITUDINAL, :][..., _LATERAL]).max(axis=(-2, -1)),
        _onp.abs(A[..., _LATERAL, :][..., _LONGITUDINAL]).max(axis=(-2, -1)),
    )
    return (couplings <= tolerance * _onp.abs(A).max(axis=(-2, -1))) & (_onp.abs(bank) <= tolerance) & (
        _onp.abs(sideslip) <= tolerance
    )


def _check_gusts(sigma_w, height, A) -> None:
    """The errors of `turbulence_response()` for arguments that have values: their signs, and their shapes."""
    for name, x, is_bad, rule in [
        ("sigma_w", sigma_w, lambda x: x < 0, "the RMS of the vertical gust, 0 m/s or more"),
        ("height_above_ground", height, lambda x: x <= 0, "the height above the ground, above 0 m"),
    ]:
        if not np.is_symbolic(x) and _onp.any(is_bad(values := _onp.asarray(np.get_value(x), float))):
            raise ValueError(f"`turbulence_response()`: {name} is {rule}, but it is {values[is_bad(values)].min():g}.")
    if any(np.is_symbolic(x) for x in (sigma_w, height, A)):
        return
    batch, shapes = np.shape(A)[:-2], {"sigma_w": np.shape(sigma_w), "height_above_ground": np.shape(height)}
    for name, shape in shapes.items():
        try:
            _onp.broadcast_shapes(batch, shape)
        except ValueError:
            raise ValueError(
                f"`turbulence_response()`: {name} of shape {shape} doesn't broadcast with the trim's batch of shape {batch}."
            ) from None
    try:
        _onp.broadcast_shapes(batch, *shapes.values())
    except ValueError:
        raise ValueError(
            f"`turbulence_response()`: sigma_w of shape {shapes['sigma_w']} and height_above_ground of shape "
            f"{shapes['height_above_ground']} don't broadcast with each other and the trim's batch of shape {batch}."
        ) from None


def _moving(hands_off: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The longitudinal and lateral states of the airplane that move in `turbulence_response()`."""
    return (_LONGITUDINAL, _LATERAL) if hands_off else ((0, 2, 4), (1, 3, 5))  # All, or but the pitch and bank


def _growing(A, symmetric, hands_off: bool) -> _onp.ndarray:
    """
    Of the values of `lin.A` (..., 8, 8), and where the flight is symmetric: whether the longitudinal and the lateral
    motions grow (or stay, at zero), (..., 2). Hands off, both where any mode does; with the pitch and bank held, in
    symmetric flight each by its own eigenvalues, elsewhere both where any grows. False where `A` is not finite, whose
    results are NaN anyway.
    """
    A = _onp.asarray(A, float)
    finite = _onp.asarray(_onp.isfinite(A).all(axis=(-2, -1)))
    A = _onp.where(finite[..., None, None], A, -_onp.eye(8))

    def grows(states) -> _onp.ndarray:
        return _onp.linalg.eigvals(A[..., states, :][..., states]).real.max(axis=-1) >= 0

    moving = _moving(hands_off)
    every = grows(list(moving[0] + moving[1]))
    if hands_off:
        return _onp.stack([every & finite] * 2, axis=-1)
    return _onp.stack([_onp.where(symmetric, grows(list(states)), every) & finite for states in moving], axis=-1)


def _unstable(A, bank, sideslip, *, tolerance: float, is_nan: bool, hands_off: bool) -> str | None:
    """The warning of `turbulence_response()` where the airplane is unstable at the trim; None where it is stable."""
    A, bank, sideslip = (_onp.asarray(x, float) for x in (A, bank, sideslip))
    batch = _onp.broadcast_shapes(A.shape[:-2], bank.shape, sideslip.shape)
    A = _onp.broadcast_to(A, (*batch, 8, 8))
    grows = _growing(A, _is_symmetric(A, bank, sideslip, tolerance=tolerance), hands_off)
    unstable = _onp.asarray(grows.any(axis=-1))
    if not unstable.any():
        return None
    A, longitudinal, lateral = A[unstable], grows[..., 0].any(), grows[..., 1].any()

    def fastest(states) -> complex:  # The eigenvalue that grows fastest, of these states alone, at the unstable points
        eigenvalues = _onp.linalg.eigvals(A[..., states, :][..., states]).reshape(-1)
        return eigenvalues[_onp.argmax(eigenvalues.real)]

    rate = fastest(list(range(8)) if hands_off else [0, 1, 2, 3, 4, 5]).real
    doubling = _onp.log(2) / rate if rate > 0 else _onp.inf
    time = f"doubles in {doubling:.2g} s" if doubling < 100 else f"doubles in {doubling:.0f} s"
    time = "it stays" if doubling == _onp.inf else time
    where = "" if unstable.size == 1 else f" at {_onp.sum(unstable)} of its {unstable.size} points"
    nan = " (NaN)" if is_nan else ""
    if hands_off:  # By the name of its mode, where it has one
        name = "a mode"
        with _onp.errstate(invalid="ignore", divide="ignore"):
            modes = _modes(*_split_characteristic_polynomial(A), roll_damping=A[..., 3, 3])
        for mode, values in modes.items():
            if _onp.any(_onp.abs(_onp.asarray(values["eigenvalue_real"], float) - rate) <= 1e-6 * abs(rate)):
                name = "the " + mode.replace("_", " ").replace("dutch", "Dutch")
        return (
            f"The airplane is unstable at this trim{where} ({name}, {rate:+.2g} 1/s, {time}), so gusts take it ever "
            f"further hands off: `turbulence_response(hands_off=True)` has no RMS{nan}; see `lin.modes()`."
        )
    if longitudinal and lateral:  # Where they act on each other, as in a turn, or both grow
        what, results, cure = "is unstable", "has no RMS", "see `lin.modes()`"
    elif longitudinal and fastest([2, 4]).real >= 0:  # Its angle of attack and pitch rate alone
        what, results = "is unstable in pitch", "has no RMS of alpha_deg and load_factor"
        cure = "a center of gravity further forward, or a larger horizontal tail, holds it"
    elif longitudinal:
        what, results = "is unstable in speed (beyond the back side of its drag curve)", "has no RMS of alpha_deg and load_factor"
        cure = "a higher speed, or a thrust that holds the speed, holds it"
    else:
        what = "is unstable in its Dutch roll" if fastest([1, 3, 5]).imag else "is unstable in roll and yaw"
        results, cure = "has no RMS of beta_deg", "a larger vertical tail holds it"
    return (
        f"The airplane {what} at this trim{where} ({rate:+.2g} 1/s, {time}), also with its pitch and bank held, so gusts "
        f"take it ever further: `turbulence_response()` {results}{nan}; {cure}."
    )
