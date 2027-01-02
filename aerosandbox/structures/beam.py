from collections.abc import Mapping

import aerosandbox.numpy as np
from aerosandbox.common import AeroSandboxObject
from aerosandbox.numpy.typing import ArrayLike, Scalar, Vectorizable


def _integrate_twice(f: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate a function from the first point to each point, once and twice.

    This is exact if the function is linear between the points.

    Parameters
    ----------
    f : np.ndarray
        The values of the function at each point, along the last axis. Leading axes are a batch.
    x : np.ndarray
        The points: a vector.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The integral, and the integral of the integral, at each point. Both start with 0.
    """
    dx = np.diff(x)
    first = np.cumulative_trapezoid(f, x, initial=0)
    second_steps = first[..., :-1] * dx + (2 * f[..., :-1] + f[..., 1:]) * dx**2 / 6
    return first, _cumsum_from_zero(second_steps)


def _cumsum_from_zero(steps: np.ndarray) -> np.ndarray:
    """Return the sums of the steps along the last axis, up to each point: 0 and then one more than there are steps."""
    zero = np.zeros(np.shape(steps)[:-1] + (1,))
    return np.concatenate([zero, np.cumsum(steps, axis=-1)], axis=-1)


class CantileverBeam(AeroSandboxObject):
    """
    A straight beam, such as a wing's spar, that is clamped at its root and free at its tip.

    It bends (up and down, and fore and aft) and twists under distributed loads, point loads, and
    its own weight. All inputs except `y` can be single values or arrays with one value for each
    station, and all of them can be optimization variables, `y` too. Since the loads inside a
    cantilever follow from the loads outboard alone, the beam adds no variables or constraints to an
    optimization problem.

    For many load cases at once, such as a lift proportional to the dynamic pressure of each of N
    operating points, give the quantities along the beam leading axes: a batch, as in
    `force_per_length` of shape (N, len(y)). Those of the inputs broadcast together, as in NumPy, and
    the load factor and the point loads take the shape of the batch, as (N,). Each result then has
    the shape of the batch, followed by one value for each station, and is the same as a loop over
    the cases.

    The beam follows Euler-Bernoulli theory for bending and St. Venant's theory for torsion (e.g.,
    Hodges and Pierce, "Introduction to Structural Dynamics and Aeroelasticity", 2nd ed., 2011,
    Section 2.3), which hold for small deflections: up to about 10% of the length. For a wing that
    bends more, use `asb.AeroelasticAnalysis`.

    Between stations, the distributed loads and the curvature are taken to vary linearly. With 20
    stations, the tip deflection of a uniform beam under a uniform load is off by 0.1%. Point loads
    can be anywhere, but the deflection is most accurate if there is a station at each of them.

    Attributes
    ----------
    All are arrays with one value for each station (after the axes of the batch, if any). Loads are
    those inside the beam, from everything outboard.

    shear : np.ndarray
        The shear force [N]. Positive if the loads outboard pull up.
    bending_moment : np.ndarray
        The bending moment [Nm]. Positive if it bends the tip up, so that the top is compressed.
    chordwise_shear, chordwise_bending_moment : np.ndarray
        The same for loads in the plane of the wing. Positive if they push or bend the tip aft.
    torque : np.ndarray
        The torque about the beam [Nm]. Positive is nose-up.
    heave : np.ndarray
        The upward deflection [m].
    slope : np.ndarray
        The slope of this deflection along the beam [-].
    chordwise_deflection : np.ndarray
        The aft deflection [m]. Zero if `EI_chordwise` is not given.
    twist_deg : np.ndarray
        The nose-up twist [degrees]. Zero if `GJ` is not given.

    Examples
    --------
    Size a carbon tube for 1000 N of lift at a load factor of 4, with a motor halfway, so that it bends within the
    theory, by at most 10% of its length:

    >>> from aerosandbox.structures import CantileverBeam, TubeSection, laminate
    >>> opti = asb.Opti()
    >>> y = np.linspace(0, 5, 30)
    >>> section = TubeSection(
    >>>     diameter=0.08 - 0.01 * y,
    >>>     wall_thickness=opti.variable(init_guess=1e-3 * np.ones(30), lower=0.5e-3),
    >>>     material=laminate(fraction_0=0.6, fraction_45=0.4, allowable_strain=0.004),
    >>> )
    >>> beam = CantileverBeam(
    >>>     y=y,
    >>>     EI=section.EI,
    >>>     GJ=section.GJ,
    >>>     force_per_length=4 * 1000 / 5,
    >>>     mass_per_length=section.mass_per_length,
    >>>     point_masses={2.5: 3},
    >>>     load_factor=4,
    >>> )
    >>> failure_indices = section.get_failure_indices(
    >>>     bending_moment=1.5 * beam.bending_moment, shear=1.5 * beam.shear
    >>> )
    >>> opti.subject_to([index <= 1 for index in failure_indices.values()])
    >>> opti.subject_to(beam.heave[-1] <= 0.1 * 5)
    >>> opti.minimize(np.trapezoid(section.mass_per_length, y))
    >>> sol = opti.solve()
    >>> beam, section = sol(beam), sol(section)
    """

    def __init__(
        self,
        y: ArrayLike,
        EI: ArrayLike,
        GJ: ArrayLike | None = None,
        EI_chordwise: ArrayLike | None = None,
        force_per_length: ArrayLike = 0.0,
        torque_per_length: ArrayLike = 0.0,
        chordwise_force_per_length: ArrayLike = 0.0,
        point_forces: Mapping[Scalar, Scalar] | None = None,
        point_torques: Mapping[Scalar, Scalar] | None = None,
        chordwise_point_forces: Mapping[Scalar, Scalar] | None = None,
        mass_per_length: ArrayLike = 0.0,
        point_masses: Mapping[Scalar, Scalar] | None = None,
        load_factor: Vectorizable = 1.0,
        g: float = 9.81,
    ):
        """
        Compute the loads inside a cantilever beam, and its deflection.

        Parameters
        ----------
        y : ArrayLike
            The stations along the beam, from the root to the tip [m]. A vector.
        EI : ArrayLike
            The stiffness in up-and-down bending [N m^2], e.g., `TubeSection(...).EI`. This and the
            other quantities along the beam are single values, or arrays whose last axis has one
            value for each station (or a single one); leading axes are a batch.
        GJ : ArrayLike | None
            The stiffness in torsion [N m^2]. If None, the beam does not twist.
        EI_chordwise : ArrayLike | None
            The stiffness in fore-and-aft bending [N m^2]. If None, the beam does not bend this way.
        force_per_length : ArrayLike
            The upward force per length [N/m], such as the lift.
        torque_per_length : ArrayLike
            The nose-up torque about the beam per length [Nm/m].
        chordwise_force_per_length : ArrayLike
            The aft force per length [N/m], such as the drag.
        point_forces : Mapping[Scalar, Scalar] | None
            Upward point forces, as {y [m]: force [N]}. For a strut, make its force an optimization
            variable, and constrain the deflection where it attaches to be zero. The forces of
            these mappings, and the point masses, can have the shape of the batch.
        point_torques : Mapping[Scalar, Scalar] | None
            Nose-up point torques, as {y [m]: torque [Nm]}.
        chordwise_point_forces : Mapping[Scalar, Scalar] | None
            Aft point forces, as {y [m]: force [N]}. The thrust of an engine is a negative one.
        mass_per_length : ArrayLike
            The mass per length of the beam and all that it carries, such as ribs and skin [kg/m].
            At a positive load factor, its weight and inertia relieve the lift.
        point_masses : Mapping[Scalar, Scalar] | None
            Point masses, such as engines and batteries, as {y [m]: mass [kg]}.
        load_factor : Vectorizable
            The load factor: 1 in level flight. It multiplies the weight of the masses, but not the
            other loads, which you give for this load factor. Can have the shape of the batch. [-]
        g : float
            Gravitational acceleration [m/s^2].
        """
        n = np.length(y)
        if not np.is_symbolic(y):
            y = np.asarray(y, dtype=float)
            if n < 2 or not np.all(np.diff(y) > 0):
                raise ValueError("`y` must increase, from the root to the tip.")

        def at_stations(x, name):
            length = np.shape(x)[-1] if np.ndim(x) else 1
            if length not in (1, n):
                raise ValueError(
                    f"`{name}` must be a single value, or have one value for each of the {n} "
                    f"stations in `y` along its last axis, but it has {length}."
                )
            return np.asarray(x) * np.ones(n)

        def per_case(x):
            """A quantity of each case of the batch, with an axis for the stations after it."""
            return np.reshape(x, np.shape(x) + (1,)) if np.ndim(x) else np.adopt(x)

        def get_internal_loads(load_per_length, point_loads):
            """Integrate loads from the tip to each station. Returns the total and its moment."""
            total, moment = _integrate_twice(load_per_length[..., ::-1], -y[::-1])
            total, moment = total[..., ::-1], moment[..., ::-1]
            for y_load, load in point_loads:
                load = per_case(np.asarray(load))
                if not np.is_symbolic([y_load, y]) and not y[0] <= y_load <= y[-1]:
                    raise ValueError(
                        f"There is a point load at y = {y_load} m, which is not on the beam "
                        f"({y[0]} to {y[-1]} m)."
                    )
                # At the load itself, the cut carries it, so that a load at the root counts, too
                total = total + np.where(y <= y_load, load, 0)
                moment = moment + load * np.fmax(y_load - y, 0)
            return total, moment

        def get_curvature(moment, stiffness, name):
            if stiffness is None:
                return np.zeros(n)
            return moment / at_stations(stiffness, name)

        weight_per_length = (
            per_case(load_factor) * g * at_stations(mass_per_length, "mass_per_length")
        )
        weights = [
            (y_mass, -load_factor * g * mass)
            for y_mass, mass in (point_masses or {}).items()
        ]

        self.y = y
        self.shear, self.bending_moment = get_internal_loads(
            at_stations(force_per_length, "force_per_length") - weight_per_length,
            [*(point_forces or {}).items(), *weights],
        )
        self.chordwise_shear, self.chordwise_bending_moment = get_internal_loads(
            at_stations(chordwise_force_per_length, "chordwise_force_per_length"),
            (chordwise_point_forces or {}).items(),
        )
        torque_per_length = at_stations(torque_per_length, "torque_per_length")
        point_torques = point_torques or {}
        distributed_torque, _ = get_internal_loads(torque_per_length, [])
        self.torque, _ = get_internal_loads(torque_per_length, point_torques.items())

        self.slope, self.heave = _integrate_twice(
            get_curvature(self.bending_moment, EI, "EI"), y
        )
        _, self.chordwise_deflection = _integrate_twice(
            get_curvature(self.chordwise_bending_moment, EI_chordwise, "EI_chordwise"),
            y,
        )

        # A point torque makes a step in the torque. So integrate the flexibility up to it exactly.
        flexibility = get_curvature(np.ones(n), GJ, "GJ")
        mean_flexibility = (flexibility[..., 1:] + flexibility[..., :-1]) / 2
        twist = np.cumulative_trapezoid(distributed_torque * flexibility, y, initial=0)
        for y_load, torque in point_torques.items():
            loaded_length = np.fmin(np.fmax(y_load - y[:-1], 0), np.diff(y))
            twist = twist + per_case(np.asarray(torque)) * _cumsum_from_zero(
                mean_flexibility * loaded_length
            )
        self.twist_deg = np.degrees(twist)
