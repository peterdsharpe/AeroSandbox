import functools

import numpy as onp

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


# The largest |CL''| + |CD''| [per degree^2] of sections in `Airfoil.get_aero_from_neuralfoil()`, for each model size of
# NeuralFoil, in bins of 2 degrees of angle of attack from -24 to 24 degrees; beyond, where the 360-degree model has all but
# taken over, 0.6 for all. Of 20 airfoils, at Reynolds numbers of 1e4 to 1e7, Mach numbers of 0 to 0.6, n_crit of 4 to 14,
# with NeuralFoil 0.4.11, on steps of 0.01 degrees. These have settled for "xsmall" and "small": steps of 0.004 degrees
# find 2% more. For the larger sizes, they have not ("medium" 9% more, "large" 26%, "xlarge" twice as much), so these take
# their largest value at 0.004 degrees for all bins, and they are still no guarantee.
_SECTION_CURVATURE = {
    "xsmall": (4.1, 8.4, 7.1, 3.4, 4.6, 3.5, 6.1, 2.3, 2.0, 1.8, 0.75, 0.57)
    + (4.7, 0.43, 2.4, 4.6, 6.4, 11.0, 14.0, 12.0, 14.0, 11.0, 8.4, 3.2),
    "small": (5.1, 8.2, 14.0, 11.0, 8.5, 5.8, 12.0, 5.9, 2.8, 3.1, 5.5, 3.6)
    + (1.3, 4.1, 2.9, 4.8, 13.0, 16.0, 16.0, 18.0, 18.0, 21.0, 11.0, 4.7),
    "medium": (113.0,) * 24,
    "large": (246.0,) * 24,
    "xlarge": (646.0,) * 24,
}


@functools.cache
def _largest_in_ranges(model_size: str) -> onp.ndarray:
    """The largest of `_SECTION_CURVATURE[model_size]` from bin i to bin j, with the bins beyond 24 degrees at both ends."""
    bins = onp.array([0.6, *_SECTION_CURVATURE[model_size], 0.6])
    return onp.array([[bins[min(i, j) : max(i, j) + 1].max() for j in range(26)] for i in range(26)])


def _section_curvature(model_size: str, alpha_1: onp.ndarray, alpha_2: onp.ndarray) -> onp.ndarray:
    """The largest |CL''| + |CD''| of sections between two angles of attack [degrees], from `_SECTION_CURVATURE`."""
    i, j = [onp.clip((onp.asarray(a) + 24) // 2 + 1, 0, 25).astype(int) for a in (alpha_1, alpha_2)]
    return _largest_in_ranges(model_size)[i, j]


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

    * Near stall, a station can have several solutions. With numbers, this gives the first one going
      outward from zero angle of attack, on the side where the equation must have one: the one with the
      smallest angle of attack, where the flow is attached. This is certain if the sections' lift and drag
      curves bend no more sharply than NeuralFoil's do, as measured for the model sizes "xsmall" and
      "small"; for the larger ones, whose curves bend at still finer scales, it is likely, not certain.
      An optimizer can end at another one, which can change thrust by about 2%. To check an optimum,
      analyze it once more with numbers.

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
        # Not the arrays that JAX or `torch.vmap()` trace, which are symbolic, too: these go to `_get_numbers()`
        has_unknowns = np.library_of(inputs) == "unsolved"
        if has_unknowns and not self.opti_provided:
            raise ValueError(
                "Some inputs are optimization variables, so `BladeElementMomentum` needs to know the "
                "optimization problem that they belong to. Pass `opti=opti` as well."
            )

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

        def get_section_coefficients(alpha, at=None):
            # With numbers, `at` can pick some elements of the matrices (flat indices), where `alpha` has one value each
            totals = {"CL": 0, "CD": 0, "CM": 0}
            for airfoil, share in airfoils:
                if at is None:
                    rows = np.nonzero(share)[0]
                    inputs = [np.reshape(x[rows, :], -1) for x in (alpha, Re, mach)]
                else:
                    rows = np.nonzero(share[at // n_points])[0]
                    if len(rows) == 0:
                        continue
                    inputs = [alpha[rows], *[np.reshape(x, -1)[at[rows]] for x in (Re, mach)]]
                aero = airfoil.get_aero_from_neuralfoil(
                    alpha_deg=inputs[0],
                    Re=inputs[1],
                    mach=inputs[2],
                    n_crit=self.n_crit,
                    **_without_default_transition(
                        {"xtr_upper": self.xtr_upper, "xtr_lower": self.xtr_lower}
                    ),
                    model_size=self.model_size,
                )
                moment = aero["CM"] if "CM" in aero else np.nan * aero["CL"]
                for key, c in zip(totals, (aero["CL"], aero["CD"], moment)):
                    if at is None:
                        scatter = np.eye(n_stations)[:, rows] * share[rows]
                        c = scatter @ np.reshape(c, (len(rows), n_points))
                    else:
                        c = np.bincount(rows, share[at[rows] // n_points] * c, len(at))
                    totals[key] = totals[key] + c
            return totals["CL"], totals["CD"], totals["CM"]

        ##### Set up the governing equations
        def get_flow(phi, at=None):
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

            With numbers, `at` can pick some elements of the matrices (flat indices), where `phi` has one value each.
            """

            def here(x):
                return x if at is None else np.reshape(x, -1)[at]

            sin, cos = np.sind(phi), np.cosd(phi)
            abs_sin = np.fabs(sin)

            CL, CD, CM = get_section_coefficients(alpha=here(as_matrix(twist)) - phi, at=at)
            cn = CL * cos - CD * sin
            ct = CL * sin + CD * cos

            # Prandtl's hub and tip losses; Ning 2021, Eq. 3
            F = (2 / np.pi) ** 2
            for distance in (tip_distance, hub_distance):
                F = F * np.arccos(np.exp(-here(distance) / (abs_sin + 1e-9)))

            a = 4 * F * sin * abs_sin - here(solidity) * cn
            b = 4 * F * cos * abs_sin + here(solidity) * ct
            return {
                "cross_product": here(Vy) * a - here(Vx) * b,
                "dot_product": here(Vx) * a + here(Vy) * b,
                "W": 4 * F * abs_sin * here(V) / (a**2 + b**2) ** 0.5,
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
            self.opti.subject_to(
                np.reshape(np.arctan2(flow["cross_product"], flow["dot_product"]), -1)
                == 0
            )
        else:

            def get_residual(phi, at=None):
                return get_flow(phi, at)["cross_product"]

            def get_curvature(alpha_1, alpha_2, at):
                # The largest second derivative of the residual by the angle of attack between these [per degree^2]: of
                # the sections' lift and drag, and of the momentum terms, at most 8 / rad^2 (for F = 1)
                section = _section_curvature(self.model_size, alpha_1, alpha_2)
                return np.reshape(V, -1)[at] * (np.reshape(solidity, -1)[at] * section + 8 * (np.pi / 180) ** 2)

            library = _find_in(self, np.library_of)
            is_captured = library == "torch" and _is_captured(self)  # In a CUDA graph
            # Traced by `jax.jit()` or `jax.vmap()`
            is_traced = is_captured or library == "jax" and is_symbolic
            if library is None:
                phi = self._solve_for_inflow_angles(get_residual, as_matrix(twist), get_curvature)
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
            if not is_traced and not np.all(flow["dot_product"] >= 0):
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
        Vx = Vx[:1, :]
        diameter = 2 * tip_radius
        disk_area = np.pi * tip_radius**2

        if not is_symbolic:
            mean_induced_velocity = np.sum(
                axial_induced_velocity * (r * dr), axis=0
            ) / np.sum(r * dr)
            is_braking = (Vx > 0) & (mean_induced_velocity < -0.4 * Vx)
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
                "efficiency": finalize(thrust * Vx / power),
                "figure_of_merit": finalize(
                    np.fabs(thrust) ** 1.5 / (2 * rho * disk_area) ** 0.5 / power
                ),
                "J": finalize(Vx / (n * diameter)),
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
    def _solve_for_inflow_angles(
        get_residual, twist: np.ndarray, get_curvature
    ) -> np.ndarray:
        """
        Solve the governing equations of all stations and points at once.

        `get_residual(phi, at)` gives the residual at the elements `at` (flat indices of `twist`), with one inflow
        angle each [degrees]. `get_curvature(alpha_1, alpha_2, at)` is the largest second derivative of the residual by the
        angle of attack between these two [1/degree^2, times the residual's unit].

        The residual is negative at -90 degrees (backwards flow), positive at +90 degrees, and continuous between
        them. So, from zero angle of attack (phi = twist), it must change sign on one side: that of positive angles of
        attack if it is positive there. The solution is its first zero on that side: the one with the smallest angle
        of attack, where the flow is attached. Near stall, more can follow, further out.

        To find it, this marches outward from zero angle of attack, all elements at once, each as far as it needs.
        Between two samples where the residual is positive, it has no zero if no parabola with that curvature through
        them has one; so, the steps are long where the residual is far from zero, and short near it. The first sample
        where it is not positive brackets a zero, and that is the first one if, by the same bound, the residual cannot
        have reached zero between the last positive sample and it. Else, the march goes on towards it.

        Where the residual has no zero on that side (it has a positive value at -90 or +90 degrees), this gives NaN.
        The residual is also zero if the two vectors in `get_flow()` point in opposite directions, which
        is not a solution. The caller has to check that.
        """
        import numpy as onp
        from scipy.optimize import elementwise

        shape = onp.shape(twist)
        twist = onp.ravel(twist).astype(float)
        residual = get_residual(twist, onp.arange(twist.size))
        side = onp.where(residual >= 0, 1.0, -1.0)  # Of the solution's angle of attack

        def along(x, at):  # The residual at the angles of attack side * x [degrees], positive at x = 0
            # In parts: NeuralFoil is fastest with up to about 1e4 points at once
            parts = [slice(i, i + 10_000) for i in range(0, len(at), 10_000)] or [slice(None)]
            return onp.concatenate(
                [side[at[p]] * get_residual(twist[at[p]] - side[at[p]] * x[p], at[p]) for p in parts]
            )

        end = onp.where(side > 0, twist + 90, 90 - twist)  # Where phi is -90 or 90 degrees
        # Each element's march: no zero up to `u`, where the residual is `g` and its slope about `slope`. A zero
        # further out, either bracketed (`low`, `high`) or found (`ahead`), not yet known to be the first.
        u, g, slope = onp.zeros_like(twist), onp.abs(residual), onp.zeros_like(twist)
        low, high, ahead = [onp.full_like(twist, onp.nan) for _ in range(3)]
        root = onp.where(g == 0, 0.0, onp.nan)

        def is_first(x, u, g, K):  # No zero before x, from u: a parabola through (u, g) and (x, 0) bends more than K
            return (x - u) ** 2 <= 2 * g / K

        def bound(u_1, u_2, at):  # Of the second derivative, between the angles of attack side * u_1 and side * u_2
            return get_curvature(side[at] * u_1, side[at] * u_2, at)

        # These change only the cost: samples per element and call (more take fewer calls, but samples past the first
        # zero are in vain), and how much of the residual a step may use up by the bound
        n_samples, margin = 8, 0.75
        for _ in range(1000):
            marching = onp.flatnonzero(onp.isnan(root) & onp.isnan(low))
            if marching.size == 0:
                bracketed = onp.flatnonzero(onp.isnan(root))
                if bracketed.size == 0:
                    phi = onp.where(onp.isinf(root), onp.nan, twist - side * root)
                    return onp.reshape(phi, shape)
                solution = elementwise.find_root(
                    along,
                    (low[bracketed], high[bracketed]),
                    args=(bracketed,),
                    tolerances={"xatol": 1e-8},  # [degrees]
                )
                if not onp.all(solution.success):
                    break
                x = solution.x
                first = is_first(x, u[bracketed], g[bracketed], bound(u[bracketed], x, bracketed))
                root[bracketed[first]] = x[first]
                ahead[bracketed], low[bracketed], high[bracketed] = x, onp.nan, onp.nan
                slope[bracketed] = -g[bracketed] / (x - u[bracketed])
                continue

            # Samples ahead: if the residual goes on with its slope, the lowest parabola through two of them stays
            # above (1 - margin) times the first value
            u0, g0, m0 = u[marching], g[marching], slope[marching]
            limit = onp.fmin(ahead[marching], end[marching])
            x = onp.full((n_samples, marching.size), onp.nan)
            last, going = u0, onp.ones(marching.size, dtype=bool)
            for j in range(n_samples):
                predicted = g0 + m0 * (last - u0)
                k = bound(last, last, marching)
                for _ in range(2):  # Again, with the bound over the step
                    near = (m0 < 0) & (predicted * k <= 2 * margin * m0**2)  # Step across the zero that the slope predicts
                    with onp.errstate(divide="ignore", invalid="ignore"):
                        h = onp.where(near, -2 * predicted / m0, 2 * (m0 + onp.sqrt(2 * margin * k * predicted)) / k)
                    k = onp.maximum(k, bound(last, onp.fmin(last + h, limit), marching))
                last = onp.where(going, onp.fmin(last + h, limit), last)
                x[j] = onp.where(going, last, onp.nan)
                going &= ~near & (last < limit)
            is_known = x == ahead[marching]
            values = onp.where(is_known, 0.0, onp.nan)
            new = onp.isfinite(x) & ~is_known
            element = onp.broadcast_to(marching, x.shape)[new]
            if element.size:
                values[new] = along(x[new], element)

            # Advance over the samples, up to the first cell that may hold a zero
            going = onp.ones(marching.size, dtype=bool)
            for j in range(n_samples):
                going &= onp.isfinite(x[j])
                k = bound(u0, onp.where(going, x[j], u0), marching)
                h = x[j] - u0
                m = (values[j] - g0) / h
                vertex = h / 2 - m / k  # Of the lowest parabola through both samples
                clear = (values[j] > 0) & ((vertex <= 0) | (vertex >= h) | (g0 > k * vertex**2 / 2))
                hit = going & (values[j] <= 0)
                first = hit & is_first(x[j], u0, g0, k)
                root[marching[first & (values[j] == 0)]] = x[j][first & (values[j] == 0)]
                crossed = hit & (values[j] < 0)
                low[marching[crossed]], high[marching[crossed]] = u0[crossed], x[j][crossed]
                ahead[marching[hit & (values[j] == 0)]] = x[j][hit & (values[j] == 0)]
                m0 = onp.where(going, m, m0)
                advance = going & clear
                u0, g0 = onp.where(advance, x[j], u0), onp.where(advance, values[j], g0)
                going = advance
            u[marching], g[marching], slope[marching] = u0, g0, m0
            root[marching[u0 >= end[marching]]] = onp.inf  # No zero on this side: NaN
        raise RuntimeError(
            "Could not solve for the inflow angles of the propeller at some stations and operating "
            "points. Check the inputs for unphysical values or NaNs."
        )
