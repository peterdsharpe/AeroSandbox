from aerosandbox.common import (
    _is_captured,
    _Results,
    _solve_at_reference,
    _solve_later,
    ImplicitAnalysis,
    _are_known_to_be_equal,
    _find_in,
    _get_numbers,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _without_default_transition
from aerosandbox._callers import _user_stacklevel
from aerosandbox.numpy.typing import Scalar, Vectorizable
from aerosandbox.optimization.opti import Opti
from aerosandbox.performance import OperatingPoint
from aerosandbox.propulsion.propeller import Propeller
import aerosandbox.numpy as np
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.geometry.airfoil.airfoil import ModelSize


def _from_batch_first(x: np.ndarray, n_stations: int) -> np.ndarray:
    """Turn results along the blade, of the shape (*batch, n_stations), into one row per station and one column per point."""
    return np.transpose(np.reshape(x, (-1, n_stations)))


class BladeElementMomentum(ImplicitAnalysis):
    """
    A propeller analysis based on blade element momentum theory.

    At each station along the blade, the lift and drag of the blade's airfoil (from NeuralFoil, at
    the local Reynolds and Mach numbers) are balanced with the axial and the angular momentum that
    they give to the air. This leaves one unknown and one equation per station: the inflow angle,
    as in:

    * Ning, "A simple solution method for the blade element momentum equations with guaranteed
      convergence", Wind Energy, 2014. https://doi.org/10.1002/we.1636

    * Ning, "Using blade element momentum methods with gradient-based design optimization",
      Structural and Multidisciplinary Optimization, 2021.
      https://doi.org/10.1007/s00158-021-02883-6

    The equation used here is Ning's, multiplied by its denominators. In this form, it has no
    singularities, and the same equation holds from hover (static thrust) to windmilling.

    Assumptions and limits:

    * The flow is axial: only the component of the freestream along the propeller's axis
      counts. An edgewise component (e.g., on the rotors of a quadcopter in fast forward
      flight) is neglected, and so are the airplane's rotation rates.

    * The propeller may not move backwards through the air (e.g., a quadcopter in descent),
      because momentum theory does not hold there. Neither does it when the propeller brakes
      very hard, which gives a warning.

    * The hub and the tip are modeled with Prandtl's loss factors. The hub itself (inboard of the
      first cross-section) has no thrust and no drag.

    * Stalled sections use the 2D post-stall model of `Airfoil.get_aero_from_neuralfoil()`,
      which covers 360 degrees. Stall delay due to rotation is not modeled.

    * Near stall, a station can have several solutions. With numbers, this gives the one with the
      smallest angle of attack. An optimizer can end at another one, which can change thrust by
      about 2%. To check an optimum, analyze it once more with numbers.

    * In hover, a station without any lift has no torque either, since no air passes through the
      disk to carry it away. In reality, there is still the torque of the profile drag.

    * Most of the error comes from the blade's geometry and the section data. Compared with the
      wind tunnel data of the UIUC Propeller Database, for blades with a measured geometry:

        * For 77 propellers (9 to 19 inches, Reynolds numbers of 50,000 to 130,000), taken as NACA
          4412 blades because most of their airfoils are not known: from static thrust to 3/4 of
          the advance ratio of the best efficiency, the median error of thrust and power is 8%, and
          1 point in 10 is off by more than 21%. At the best efficiency, where both are small, these
          become 15% and 35%. Most errors are on the low side.

        * With the right airfoils (16 propellers), the median errors are 4% and 7%.

        * With the thin, wide blades of slow-flyers (13 propellers), they are 16% and 25%.

        * At a Reynolds number of 24,000 (1 propeller), thrust is 35 to 55% too low.

    Examples
    --------
    With numbers, where the speed, the rpm, and the atmosphere may be arrays:

    >>> import aerosandbox as asb
    >>> import aerosandbox.numpy as np
    >>> import aerosandbox.tools.units as u
    >>>
    >>> propeller = asb.Propeller.from_diameter_and_pitch(
    ...     diameter=10 * u.inch,
    ...     pitch=5 * u.inch,
    ... )
    >>> aero = asb.BladeElementMomentum(
    ...     propeller=propeller,
    ...     op_point=asb.OperatingPoint(velocity=np.linspace(0, 12, 20)),
    ...     rpm=6000,
    ... ).run()
    >>> aero["thrust"], aero["power"], aero["efficiency"]  # Arrays with 20 elements
    >>> aero["CL"]  # One row per operating point, and one column per station along the blade

    Inside an optimization problem, where any input may be a variable, pass `opti` as well:

    >>> opti = asb.Opti()
    >>> rpm = opti.variable(init_guess=6000, lower=1000)
    >>> aero = asb.BladeElementMomentum(
    ...     propeller=propeller,
    ...     op_point=asb.OperatingPoint(velocity=10),
    ...     rpm=rpm,
    ...     opti=opti,
    ... ).run()
    >>> opti.subject_to(aero["thrust"] == 2)
    >>> sol = opti.solve()
    >>> sol(rpm), sol(aero["power"])

    If you optimize the shape of the blades, give the twists bounds, such as 0 and 90 degrees.
    Otherwise, the optimizer can get lost at twists that make no sense.
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("radial_resolution",)

    # For analyses that were saved before AeroSandbox 5.0, which do not have these
    xtr_upper = 1.0
    xtr_lower = 1.0

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        propeller: Propeller,
        op_point: OperatingPoint,
        rpm: Vectorizable,
        *,
        radial_resolution: int | None = None,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        model_size: ModelSize = "small",
        opti: Opti | None = None,
    ):
        """
        Set up a blade element momentum analysis.

        Use `run()` to get its results.

        Parameters
        ----------
        propeller : Propeller
            The propeller to analyze.
        op_point : OperatingPoint
            The operating point: airspeed [m/s] and atmosphere. With arrays of airspeeds (or
            altitudes, or angles of attack), it is a batch of operating points, of any shape, such
            as (N, M) for a grid; see `run()` for the shapes of the results. Use a velocity of 0 for
            hover or static thrust.
        rpm : Vectorizable
            Rotation speed of the propeller [rpm]. Must be positive. Can be an array, which
            broadcasts with those of `op_point`, as in NumPy.
        radial_resolution : int | None
            Number of stations in each section of the blade, that is, between two adjacent
            cross-sections. By default, as many as it takes for at least 20 stations in total.
        n_crit : Scalar
            Critical amplification factor for boundary-layer transition (e^N method). 9 is the
            default of XFoil and NeuralFoil; XFoil's manual suggests 12 to 14 for a sailplane, 9 for
            an average wind tunnel, and 4 to 8 for a dirty one. Lower values give earlier transition:
            at Reynolds numbers below about 100,000, laminar separation bubbles are then shorter,
            which gives more thrust. Fitted to measured transition, smooth unswept wings above a
            Reynolds number of 1 million give about 7 to 8.5 on this scale; see
            `Airfoil.get_aero_from_neuralfoil()`.
        xtr_upper : Scalar
            Where transition is forced on the upper surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        xtr_lower : Scalar
            Where transition is forced on the lower surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
            An airfoil with its own `get_aero_from_neuralfoil()` receives `xtr_upper` and `xtr_lower` only where
            they differ from NeuralFoil's defaults, so that methods that set their own trip keep working.
        model_size : str
            The size of the NeuralFoil model to use for the airfoils. See
            `Airfoil.get_aero_from_neuralfoil()`. Larger ones are no closer to the wind tunnel data
            above, and with them, optimizations take more steps, and end more often in a design that is
            not the best.
        opti
            An asb.Opti environment. Needed if any of the inputs is an optimization variable. Then,
            `run()` adds the inflow angles to it as variables, with their governing equations as
            constraints. Solve it with `sol = opti.solve()`. The inflow angles must then stay between 0
            and 90 degrees, which excludes propellers that blow air forwards. Initial guesses for the
            rpm from 0.7 to 2 times the solution work well; lower ones usually do. If you don't have one,
            `motor_propeller_battery_performance()` finds the rpm for a given thrust by itself.
        """
        super().__init__()

        if radial_resolution is None:
            radial_resolution = int(np.ceil(20 / (len(propeller.xsecs) - 1)))

        self.propeller = propeller
        self.op_point = op_point
        self.rpm = rpm
        self.radial_resolution = radial_resolution
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower
        self.model_size = model_size

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n\t"
            f"propeller={self.propeller}\n\t"
            f"op_point={self.op_point}\n\t"
            f"rpm={self.rpm}\n)"
        )

    def run(self) -> dict[str, Vectorizable]:
        """
        Run the analysis.

        Returns
        -------
        dict[str, Vectorizable]
            A dictionary. Results for the whole propeller, which have the shape of the batch of
            operating points (that of the speed, the rpm and the atmosphere, broadcast together), or
            none for a single one:

            - "thrust" : thrust, positive forwards [N]
            - "torque" : torque that the shaft must give [N m]
            - "power" : shaft power [W]
            - "efficiency" : thrust * airspeed / power [-]. Zero in hover. This assumes a propeller
              that gives thrust. It means nothing if thrust or power is negative (when the
              propeller brakes or windmills), and can then be more than 1.
            - "figure_of_merit" : in hover, the ideal power for this thrust divided by the actual
              power [-]
            - "J" : advance ratio, V / (n * D), where n is in revolutions per second [-]
            - "CT" : thrust coefficient, thrust / (rho * n^2 * D^4) [-]
            - "CP" : power coefficient, power / (rho * n^3 * D^5) [-]
            - "CQ" : torque coefficient, torque / (rho * n^2 * D^5) [-]

            Results along the blade. These have one value per station, from hub to tip, along
            their last axis, after the axes of the batch: the shape (..., n_stations).

            - "r" : radius of each station [m]. Always 1D.
            - "chord", "twist_deg" : chord [m] and twist [degrees] of each station. Always 1D.
            - "phi_deg" : inflow angle, between the local flow and the propeller's disk [degrees]
            - "alpha_deg" : angle of attack [degrees]
            - "Re", "mach" : Reynolds and Mach numbers, without induced velocities [-]
            - "CL", "CD" : lift and drag coefficients of the section [-]
            - "CM" : pitching moment coefficient of the section, about its quarter chord, positive nose-up [-].
              NaN for an airfoil whose `get_aero_from_neuralfoil()` gives none.
            - "velocity" : speed of the local flow, with induced velocities [m/s]
            - "axial_induced_velocity" : at the blades, positive backwards [m/s]
            - "swirl_velocity" : at the blades, positive in the direction of rotation [m/s]
            - "thrust_per_length" : of one blade [N/m]
            - "torque_per_length" : of one blade [N m/m]
        """
        propeller = self.propeller
        xsecs = propeller.xsecs
        n_blades = propeller.n_blades
        inputs = [
            self.rpm,
            self.n_crit,
            self.xtr_upper,
            self.xtr_lower,
            *self.op_point.state.values(),
            *self.op_point.atmosphere.__dict__.values(),
            *propeller.xyz_normal,
            *[value for xsec in xsecs for value in xsec.__dict__.values()],
            *[value for xsec in xsecs for value in xsec.airfoil.__dict__.values()],
        ]
        is_symbolic = np.is_symbolic(inputs)
        # Not the arrays that JAX or `torch.vmap()` trace, which are symbolic, too: these go to `_get_numbers()`. Nor
        # unknowns without an `Opti`, as those of `np.gradient_of()`: these are solved for with numbers, as tensors are.
        has_unknowns = np.library_of(inputs) == "unsolved" and self.opti_provided

        ##### Discretize the blade
        resolution = self.radial_resolution
        interpolate, difference = self._station_matrices()
        n_stations = len(interpolate)

        radii = np.reshape(np.array([xsec.radius for xsec in xsecs]), (-1, 1))
        chords = np.reshape(np.array([xsec.chord for xsec in xsecs]), (-1, 1))
        twists = np.reshape(np.array([xsec.twist_deg for xsec in xsecs]), (-1, 1))

        r = interpolate @ radii
        dr = difference @ radii
        chord = interpolate @ chords
        twist = interpolate @ twists
        hub_radius = xsecs[0].radius
        tip_radius = xsecs[-1].radius

        ##### Gather the operating points. In what follows, each column of a matrix is one of them.
        axial_velocity = self._axial_velocity()
        atmosphere = self.op_point.atmosphere

        broadcaster = 0 * (axial_velocity + self.rpm + atmosphere.density())
        batch_shape = np.shape(broadcaster)
        has_scalar_inputs = batch_shape == ()  # A batch of one keeps its axis

        def as_row(x):
            return np.reshape(x + broadcaster, (1, -1))

        Vx = as_row(axial_velocity)
        n = as_row(self.rpm) / 60  # Revolutions per second
        rho = as_row(atmosphere.density())
        n_points = Vx.shape[1]

        if not is_symbolic:
            if not np.all(np.isfinite(broadcaster)):
                raise ValueError(
                    "The airspeed, the rpm, and the atmosphere must be finite numbers."
                )
            if not np.all(n > 0):
                raise ValueError("`rpm` must be positive.")
            if not (np.all(difference @ radii > 0) and hub_radius > 0):
                raise ValueError(
                    "The radii of the propeller's cross-sections must be positive, and increase from "
                    "hub to tip."
                )
            if np.any(Vx < -1e-6 * n * tip_radius):
                raise ValueError(
                    "The propeller moves backwards through the air (at least at one operating "
                    "point), where blade element momentum theory does not hold. Check the "
                    "propeller's `xyz_normal`, which should point forwards."
                )

        def as_matrix(x):  # From one value per station, to one per station and point
            return x @ np.ones((1, n_points))

        Vx = np.ones((n_stations, 1)) @ Vx
        Vy = r @ (2 * np.pi * n)
        V = (Vx**2 + Vy**2) ** 0.5
        # Induced velocities hardly change these (Ning 2021, Eq. 17), and without them, the airfoils'
        # polars do not depend on the unknowns, except through the angle of attack.
        Re = V * (chord @ as_row(1 / atmosphere.kinematic_viscosity()))
        mach = V * (np.ones((n_stations, 1)) @ as_row(1 / atmosphere.speed_of_sound()))

        solidity = as_matrix(n_blades * chord / (2 * np.pi * r))
        tip_distance = as_matrix(n_blades / 2 * (tip_radius - r) / r)
        hub_distance = as_matrix(n_blades / 2 * (r - hub_radius) / hub_radius)

        ##### Group the cross-sections by airfoil, so that each airfoil is evaluated only once.
        airfoils = []  # Pairs of an airfoil and its share at each station
        for i, xsec in enumerate(xsecs):
            for j, (airfoil, share) in enumerate(airfoils):
                if _are_known_to_be_equal(xsec.airfoil, airfoil):
                    airfoils[j] = (airfoil, share + interpolate[:, i])
                    break
            else:
                airfoils.append((xsec.airfoil, interpolate[:, i]))

        def get_section_coefficients(alpha):
            # Unless this is symbolic, `alpha` can have a leading axis, for several angles at each station.
            def flatten(x, rows):
                if is_symbolic:
                    return np.reshape(x[rows, :], -1)
                return np.broadcast_to(x, alpha.shape)[..., rows, :].reshape(-1)

            CL, CD, CM = 0, 0, 0
            for airfoil, share in airfoils:
                rows = np.nonzero(share)[0]
                aero = airfoil.get_aero_from_neuralfoil(
                    alpha_deg=flatten(alpha, rows),
                    Re=flatten(Re, rows),
                    mach=flatten(mach, rows),
                    n_crit=self.n_crit,
                    **_without_default_transition(
                        {"xtr_upper": self.xtr_upper, "xtr_lower": self.xtr_lower}
                    ),
                    model_size=self.model_size,
                )
                scatter = np.eye(n_stations)[:, rows] * share[rows]
                shape = (*alpha.shape[:-2], len(rows), n_points)
                CL += scatter @ np.reshape(aero["CL"], shape)
                CD += scatter @ np.reshape(aero["CD"], shape)
                moment = aero["CM"] if "CM" in aero else np.nan * aero["CL"]
                CM += scatter @ np.reshape(moment, shape)
            return CL, CD, CM

        ##### Set up the governing equations
        def get_flow(phi):
            """
            Compute the flow at each station from the inflow angles [degrees].

            The disk's annulus passes a mass flow of 2 * pi * r * dr * rho * abs(Va), where Va =
            W * sin(phi) and Vt = W * cos(phi) are the axial and tangential velocities at the
            blades, with W their resultant. The wake's induced velocities are twice those at the
            blades. So, with solidity s and tip loss factor F, the momentum equations are:

                Axial:       4 * F * abs(Va) * (Va - Vx) == s * W^2 * cn
                Tangential:  4 * F * abs(Va) * (Vy - Vt) == s * W^2 * ct

            Divided by W, and with these definitions:

                a = 4 * F * sin(phi) * abs(sin(phi)) - s * cn
                b = 4 * F * cos(phi) * abs(sin(phi)) + s * ct

            these are W * (a, b) == 4 * F * abs(sin(phi)) * (Vx, Vy). So, the vectors (a, b) and (Vx,
            Vy) are parallel, which gives the inflow angle, and the ratio of their lengths gives W.
            """
            sin, cos = np.sind(phi), np.cosd(phi)
            abs_sin = np.fabs(sin)

            CL, CD, CM = get_section_coefficients(alpha=as_matrix(twist) - phi)
            cn = CL * cos - CD * sin
            ct = CL * sin + CD * cos

            # Prandtl's hub and tip losses; Ning 2021, Eq. 3
            F = (2 / np.pi) ** 2
            for distance in (tip_distance, hub_distance):
                F = F * np.arccos(np.exp(-distance / (abs_sin + 1e-9)))

            a = 4 * F * sin * abs_sin - solidity * cn
            b = 4 * F * cos * abs_sin + solidity * ct
            return {
                "cross_product": Vy * a - Vx * b,
                "dot_product": Vx * a + Vy * b,
                "W": 4 * F * abs_sin * V / (a**2 + b**2) ** 0.5,
                "sin": sin,
                "cos": cos,
                "cn": cn,
                "ct": ct,
                "CL": CL,
                "CD": CD,
                "CM": CM,
            }

        ##### Solve for the inflow angles
        if has_unknowns:
            # Start from the numeric solution at the initial guesses, but with an rpm that is at least high
            # enough to give the station at 75% radius a typical angle of attack (6 degrees, without
            # induced velocities). Otherwise, a guess for the rpm that is too low makes the propeller
            # windmill, with stalled sections, and the optimizer hardly gets out of there: lift falls and
            # rises again in negative stall, so the equations of these stations have local optima.
            initial = self.opti.initial()(
                {
                    "propeller": propeller,
                    "op_point": self.op_point,
                    "rpm": self.rpm,
                    "Vx": Vx[0, :],
                    "r": r,
                    "twist": twist,
                    "transition": [self.n_crit, self.xtr_upper, self.xtr_lower],
                }
            )
            initial_r = np.ravel(initial["r"])
            initial_twist = np.ravel(initial["twist"])
            i = np.argmin(np.abs(initial_r - 0.75 * initial["propeller"].radius))
            typical_phi = np.maximum(
                1, initial_twist[i] - np.minimum(6, initial_twist[i] / 2)
            )
            typical_speed = np.reshape(
                np.ravel(initial["Vx"]) / np.tand(typical_phi), batch_shape
            )
            initial_phi = BladeElementMomentum(
                propeller=initial["propeller"],
                op_point=initial["op_point"],
                rpm=np.maximum(
                    initial["rpm"], typical_speed / initial_r[i] * 30 / np.pi
                ),
                radial_resolution=resolution,
                n_crit=initial["transition"][0],
                xtr_upper=initial["transition"][1],
                xtr_lower=initial["transition"][2],
                model_size=self.model_size,
            ).run()["phi_deg"]
            with self.opti._adding_states():  # Unknowns of the analysis, which `analyze()` solves for
                phi = np.reshape(
                    self.opti.variable(
                        init_guess=np.reshape(
                            _from_batch_first(np.clip(initial_phi, 1, 89), n_stations), -1
                        ),
                        scale=10,
                        lower=0,
                        upper=90,
                        name="phi_deg",
                    ),
                    (n_stations, n_points),
                )
            flow = get_flow(phi)
            # The angle between the two vectors is closer to linear in the unknowns than their cross
            # product, so the optimizer converges from initial guesses that are much further away.
            with self.opti._adding_states():  # And their equations
                self.opti.subject_to(
                    np.reshape(np.arctan2(flow["cross_product"], flow["dot_product"]), -1)
                    == 0
                )
        else:

            def get_residual(phi):
                return get_flow(phi)["cross_product"]

            library = _find_in(self, np.library_of)
            is_captured = library == "torch" and _is_captured(self)  # In a CUDA graph
            # Traced by `jax.jit()` or `jax.vmap()`, or unknowns of an outer problem
            is_traced = is_captured or (library == "jax" and is_symbolic) or library == "unsolved"
            if library is None:
                phi = self._solve_for_inflow_angles(get_residual, as_matrix(twist))
            else:

                def solve(numbers):
                    return (_from_batch_first(numbers.run()["phi_deg"], n_stations),)

                if is_captured:
                    (start,) = _solve_at_reference(self, solve, "BladeElementMomentum")
                    root = _find_root_near(get_residual, start, None, scale=180 / np.pi)  # [deg]
                    root = np.where(get_flow(root)["dot_product"] < 0, np.nan, root)  # No solution, see below
                elif is_traced:  # The numbers are known only when the compiled function runs: NaN without a solution
                    (root,) = _solve_later(self, solve, ((n_stations, n_points),))
                else:
                    (root,) = solve(_get_numbers(self))
                phi = np.differentiate_root(get_residual, root)
            flow = get_flow(phi)
            if not is_traced and np.any(flow["dot_product"] < 0):
                raise ValueError(
                    "Found no solution of the momentum equations at some stations (at least at one "
                    "operating point). This can happen if the twist is negative, and the propeller "
                    "moves forwards while it hardly turns."
                )

        ##### Compute the outputs
        W = flow["W"]
        force_scale = 0.5 * (np.ones((n_stations, 1)) @ rho) * W**2 * as_matrix(chord)
        thrust_per_length = force_scale * flow["cn"]
        torque_per_length = force_scale * flow["ct"] * as_matrix(r)
        axial_induced_velocity = W * flow["sin"] - Vx

        def integrate_over_blades(x):
            return np.reshape(
                n_blades * np.sum(x * as_matrix(dr), axis=0), (1, n_points)
            )

        thrust = integrate_over_blades(thrust_per_length)
        torque = integrate_over_blades(torque_per_length)
        power = torque * 2 * np.pi * n
        Vx_row = Vx[:1, :]  # (A new name: `get_flow()` may run again when derivatives are taken, with `Vx`)
        diameter = 2 * tip_radius
        disk_area = np.pi * tip_radius**2

        if not is_symbolic:
            mean_induced_velocity = np.sum(
                axial_induced_velocity * (r * dr), axis=0
            ) / np.sum(r * dr)
            is_braking = (Vx_row > 0) & (mean_induced_velocity < -0.4 * Vx_row)
            if np.any(is_braking):  # See Ning 2021, Eq. 7
                import warnings

                warnings.warn(
                    "The propeller brakes so hard (at least at one operating point) that momentum "
                    "theory does not hold. Its drag is a rough estimate there.",
                    stacklevel=_user_stacklevel(),
                )

        def finalize(x):  # Results for the whole propeller
            x = np.reshape(x, -1)
            return x[0] if has_scalar_inputs else np.reshape(x, batch_shape)

        # From one column per point, to the axes of the batch first
        def finalize_stations(x):
            if has_scalar_inputs:
                return np.reshape(x, -1)
            return np.reshape(np.transpose(x), (*batch_shape, n_stations))

        return _Results(
            {
                "thrust": finalize(thrust),
                "torque": finalize(torque),
                "power": finalize(power),
                "efficiency": finalize(thrust * Vx_row / power),
                "figure_of_merit": finalize(
                    np.fabs(thrust) ** 1.5 / (2 * rho * disk_area) ** 0.5 / power
                ),
                "J": finalize(Vx_row / (n * diameter)),
                "CT": finalize(thrust / (rho * n**2 * diameter**4)),
                "CP": finalize(power / (rho * n**3 * diameter**5)),
                "CQ": finalize(torque / (rho * n**2 * diameter**5)),
                "r": np.reshape(r, -1),
                "chord": np.reshape(chord, -1),
                "twist_deg": np.reshape(twist, -1),
                "phi_deg": finalize_stations(phi),
                "alpha_deg": finalize_stations(as_matrix(twist) - phi),
                "Re": finalize_stations(Re),
                "mach": finalize_stations(mach),
                "CL": finalize_stations(flow["CL"]),
                "CD": finalize_stations(flow["CD"]),
                "CM": finalize_stations(flow["CM"]),
                "velocity": finalize_stations(W),
                "axial_induced_velocity": finalize_stations(axial_induced_velocity),
                "swirl_velocity": finalize_stations(Vy - W * flow["cos"]),
                "thrust_per_length": finalize_stations(thrust_per_length),
                "torque_per_length": finalize_stations(torque_per_length),
            }
        )

    def _station_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the matrices that give the quantities of the stations from those of the cross-sections: their
        interpolation, and their difference per station (so that `difference @ radii` is the width of each station).

        The stations are in the middle of equal parts of each section.
        """
        n_sections = len(self.propeller.xsecs) - 1
        resolution = self.radial_resolution
        n_stations = n_sections * resolution

        stations = np.arange(n_stations)
        section = stations // resolution
        fraction = (stations % resolution + 0.5) / resolution

        interpolate = np.zeros((n_stations, n_sections + 1))
        interpolate[stations, section] = 1 - fraction
        interpolate[stations, section + 1] = fraction
        difference = np.zeros((n_stations, n_sections + 1))
        difference[stations, section] = -1 / resolution
        difference[stations, section + 1] = 1 / resolution
        return interpolate, difference

    def _axial_velocity(self):
        """Return the speed of the air along the propeller's axis, towards its back [m/s]."""
        u, v, w = self.op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )  # Direction the wind is going to
        normal = self.propeller.xyz_normal / np.linalg.norm(self.propeller.xyz_normal)
        return -self.op_point.velocity * (u * normal[0] + v * normal[1] + w * normal[2])

    @staticmethod
    def _solve_for_inflow_angles(get_residual, twist: np.ndarray) -> np.ndarray:
        """
        Solve the governing equations of all stations and points at once, with a bracketing method.

        The residual is negative at -90 degrees (backwards flow), positive at +90 degrees, and
        continuous between them, so it always has a zero. If there are several, which happens near stall,
        this takes the one with the smallest angle of attack (twist - phi), where the flow is attached.

        The residual is also zero if the two vectors in `get_flow()` point in opposite directions, which
        is not a solution. The caller has to check that.
        """
        from scipy.optimize import elementwise

        grid = np.concatenate(
            [[-90, -45, -20, -10], np.arange(0, 46, 5), [60, 75, 90]]
        )  # Fine where solutions usually are
        # NeuralFoil is much faster if it gets many angles at once, but takes 10 kB of memory for each.
        n_calls = min(np.ceil(len(grid) * twist.size / 1e4), len(grid))
        is_positive = np.concatenate(
            [
                get_residual(phis.reshape(-1, 1, 1) * np.ones(twist.shape)) >= 0
                for phis in np.array_split(grid, int(n_calls))
            ]
        )
        is_bracket = ~is_positive[:-1] & is_positive[1:]
        abs_alpha = np.stack(
            [np.abs(twist - phi) for phi in (grid[:-1] + grid[1:]) / 2]
        )
        index = np.argmin(np.where(is_bracket, abs_alpha, np.inf), axis=0)

        def get_residual_of_subset(phi_subset, subset):
            # The solver drops elements as they converge, but the residual needs all of them.
            phi = grid[index].astype(float)
            phi.flat[subset] = phi_subset
            return get_residual(phi).flat[subset]

        solution = elementwise.find_root(
            get_residual_of_subset,
            (grid[index], grid[index + 1]),
            args=(np.arange(index.size).reshape(twist.shape),),
            tolerances={"xatol": 1e-8},  # [degrees]
        )
        if not np.all(solution.success):
            raise RuntimeError(
                "Could not solve for the inflow angles of the propeller at "
                f"{np.sum(~solution.success)} of {solution.success.size} stations and operating "
                "points. Check the inputs for unphysical values or NaNs."
            )
        return solution.x
