from aerosandbox import _renamed
from aerosandbox.common import AeroSandboxObject, _Results
from aerosandbox import Atmosphere
import aerosandbox.numpy as np
from typing import Literal, Sequence
from aerosandbox.tools.string_formatting import trim_string
import inspect
import numpy as _onp
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox._callers import _user_stacklevel
import warnings

# The axes of `OperatingPoint.convert_axes()`
_Axes = Literal["geometry", "body", "wind", "stability"]


def _snapshot(x):
    """A copy of the values of a number or NumPy array, which changes in place can't change; others stay themselves."""
    return _onp.array(x, dtype=float) if np.library_of(x) is None else x


def _is_same(x, snapshot) -> bool:
    """Whether `x` is still what `_snapshot()` kept: the same values, or the same object."""
    if not isinstance(snapshot, (_onp.ndarray, _onp.generic, float)):  # A tensor's, as numbers: see `_get_numbers()`
        return x is snapshot
    return np.library_of(x) is None and _onp.array_equal(_onp.asarray(x, dtype=float), snapshot, equal_nan=True)


def _thrust_inputs(airplane, mass_props) -> list:
    """
    What the moment of a `Trim`'s thrust about the center of gravity depends on, but its operating point: the mass and
    the center of gravity, and where each propulsor of the airplane is and points.
    """
    return [mass_props.mass, *mass_props.xyz_cg, *(x for p in airplane.propulsors for x in (p.xyz_c, p.xyz_normal))]


def _is_sequence(state) -> bool:
    """Whether a state is given by position, not as a dictionary."""
    return state is not None and (isinstance(state, (Sequence, np.ndarray)) or not hasattr(state, "keys"))


def _warn_by_position(what: str) -> None:
    """The warning for a state of an `OperatingPoint` by position."""
    warnings.warn(
        f"`OperatingPoint`: {what} is deprecated, and works until version 6, since a 5.x release may add state "
        "variables: give them by name, as in `op_point.get_new_instance_with_state({\"velocity\": 30})`, and read them "
        "from `op_point.state`." + _renamed.guide_once(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )


class OperatingPoint(AeroSandboxObject):
    """
    A flight condition: the atmosphere, and the airspeed, flow angles and rotation rates of the airplane.

    The inputs can also be arrays, for several conditions at once.

    Examples
    --------
    >>> op_point = asb.OperatingPoint(
    ...     atmosphere=asb.Atmosphere(altitude=1000),
    ...     velocity=20,
    ...     alpha_deg=5,
    ... )
    >>> dynamic_pressure = op_point.dynamic_pressure()  # [Pa]
    """

    # The flight path angle of the `Trim` whose operating point this is, and the moment of its thrust, with the inputs
    # that they belong to (see `_set_flight_path_angle_deg()`): kept by copies, but not in the tree of JAX and PyTorch, as results are
    _results = ("_flight_path",)

    def __init__(
        self,
        atmosphere: Atmosphere | None = None,
        velocity: Vectorizable = 1.0,
        *,
        alpha_deg: Vectorizable = 0.0,
        beta_deg: Vectorizable = 0.0,
        p: Vectorizable = 0.0,
        q: Vectorizable = 0.0,
        r: Vectorizable = 0.0,
    ):
        """
        Initialize a new OperatingPoint.

        An OperatingPoint is an object that represents the instantaneous aerodynamic flight
        conditions of an aircraft.

        Parameters
        ----------
        atmosphere : Atmosphere | None
            The atmosphere object (of type asb.Atmosphere). Defaults to sea level conditions
            (`Atmosphere(altitude=0)`) if not specified. For other fluids, such as water, use an
            `asb.UniformFluid`.
        velocity : Vectorizable
            The flight velocity, expressed as a true airspeed. [m/s]
        alpha_deg : Vectorizable
            The angle of attack. [degrees]
        beta_deg : Vectorizable
            The sideslip angle. (Reminder: convention that a positive sideslip implies that the
            oncoming air comes from the pilot's right-hand side.) [degrees]
        p : Vectorizable
            The roll rate about the x_b axis. [rad/sec]
        q : Vectorizable
            The pitch rate about the y_b axis. [rad/sec]
        r : Vectorizable
            The yaw rate about the z_b axis. [rad/sec]
        """
        if atmosphere is None:
            atmosphere = Atmosphere(altitude=0)
        elif not isinstance(atmosphere, Atmosphere):
            # Else, `asb.OperatingPoint(30)` would fly at 1 m/s in an atmosphere of 30
            raise TypeError(
                f"OperatingPoint(): the first argument is `atmosphere`, an `asb.Atmosphere`, not of type "
                f"`{type(atmosphere).__name__}`. For an airspeed, write `velocity={atmosphere if isinstance(atmosphere, (int, float)) else '...'}`."
            )

        self.atmosphere = atmosphere
        self.velocity = velocity
        self.alpha_deg = alpha_deg
        self.beta_deg = beta_deg
        self.p = p
        self.q = q
        self.r = r

    @property
    def state(self) -> dict[str, Atmosphere | Vectorizable]:
        """
        Return the state variables of this OperatingPoint instance as a Dict.

        Keys are strings that give the name of the variables.
        Values are the variables themselves.

        A 5.x release may add state variables whose defaults leave the results unchanged, so read and
        give them by name, not by position.
        """
        return _Results(
            {
                "atmosphere": self.atmosphere,
                "velocity": self.velocity,
                "alpha_deg": self.alpha_deg,
                "beta_deg": self.beta_deg,
                "p": self.p,
                "q": self.q,
                "r": self.r,
            }
        )

    def _set_flight_path_angle_deg(
        self, angle_deg: Vectorizable, thrust_moment: list | None = None, airplane=None, mass_props=None
    ) -> None:
        """
        Keep the flight path angle [deg] of a `Trim` at this operating point, for the values that its inputs have now;
        also where it is 0, so that a reader can tell a Trim's level flight from an operating point of unknown flight path
        (`asb.review()`). With `thrust_moment`, also the moment of the thrust of its `propulsors` about the center of
        gravity [N m] in body axes (x, y, z), for the values that `_thrust_inputs(airplane, mass_props)` have now.
        """
        of = [] if thrust_moment is None else [_snapshot(x) for x in _thrust_inputs(airplane, mass_props)]
        inputs = [_snapshot(getattr(obj, name)) for obj, name in self._inputs()]
        self._flight_path = (angle_deg, inputs, thrust_moment, of)

    def _get_flight_path_angle_deg(self) -> Vectorizable | None:
        """
        The flight path angle [deg] that `_set_flight_path_angle_deg()` kept, if each input is still the same: the same
        values of numbers and NumPy arrays, or the same variable of an `Opti` or tensor. Else, and if none was kept, None.
        """
        kept = getattr(self, "_flight_path", None)
        if kept is None:
            return None
        angle_deg, snapshots = kept[:2]
        inputs = [getattr(obj, name) for obj, name in self._inputs()]
        if len(inputs) != len(snapshots) or not all(map(_is_same, inputs, snapshots)):
            return None
        return angle_deg

    def _get_thrust_moment(self, airplane, mass_props) -> list | None:
        """
        The moment of a `Trim`'s thrust about the center of gravity [N m], in body axes (x, y, z), that
        `_set_flight_path_angle_deg()` kept, if this operating point, the propulsors of `airplane`, and the mass and the
        center of gravity of `mass_props` are still those of the trim. Else, and if none was kept, None.
        """
        kept = getattr(self, "_flight_path", ())
        if len(kept) < 4 or kept[2] is None or self._get_flight_path_angle_deg() is None:
            return None
        inputs = _thrust_inputs(airplane, mass_props)
        if len(inputs) != len(kept[3]) or not all(map(_is_same, inputs, kept[3])):
            return None
        return kept[2]

    def get_new_instance_with_state(
        self,
        new_state: dict[str, Vectorizable] | Sequence | np.ndarray | None = None,
    ):
        """
        Create a new instance of the OperatingPoint class from the given state.

        Parameters
        ----------
        new_state : dict[str, Vectorizable] | Sequence | np.ndarray | None
            The new state to be used for the new instance: a dictionary of some or all of the keys of `state`, such as
            `{"velocity": 30}`. A sequence in the order of `state` is deprecated, and works until version 6: a 5.x
            release may add state variables.

        Returns
        -------
        OperatingPoint
            A new instance of this same OperatingPoint class.
        """

        if _is_sequence(new_state):
            _warn_by_position("a sequence in `get_new_instance_with_state()`")

        ### Get a list of all the inputs that the class constructor wants to see
        init_signature = inspect.signature(self.__class__.__init__)
        init_args = list(init_signature.parameters.keys())[1:]  # Ignore 'self'

        ### Create a new instance, and give the constructor all the inputs it wants to see (based on values in this instance)
        new_op_point: __class__ = self.__class__(
            **{k: getattr(self, k) for k in init_args}
        ).copy()  # So that it shares nothing with this one

        ### Overwrite the state variables in the new instance with those from the input
        new_op_point._set_state(new_state=new_state)

        ### Return the new instance
        return new_op_point

    def _set_state(
        self,
        new_state: dict[str, Vectorizable] | Sequence | np.ndarray | None = None,
    ):
        """
        Force-overwrite all state variables with a new set (partial or complete) of state variables.

        Warning: this is *not* the intended public usage of OperatingPoint instances.
        If you want a new state yourself, you should instantiate a new one either:

        a) manually, or
        b) by using OperatingPoint.get_new_instance_with_state()

        Hence, this function is meant for PRIVATE use only - be careful how you use this!

        Parameters
        ----------
        new_state : dict[str, float | np.ndarray] | Sequence | np.ndarray | None
            The new state variables (either partial or complete) to overwrite with.
        """
        ### Set the default parameters
        if new_state is None:
            new_state = {}

        if _is_sequence(new_state):
            # Assume it's an iterable that has been sorted, and pack it into a dict-like.
            state = self._pack_state(new_state)
        else:
            state = new_state

        for key in state.keys():  # Overwrite each of the specified state variables
            if key not in self.__dict__:
                if key in _renamed.RENAMED:
                    # An old name raises an error that names the new one
                    self._check_renamed(key)
                raise ValueError(
                    f"`{self.__class__.__name__}` has no state variable '{key}'; it has: {list(self.state)}."
                )
            setattr(self, key, state[key])

    def unpack_state(
        self, dict_like_state: dict[str, Atmosphere | Vectorizable] | None = None
    ) -> tuple[Atmosphere | Vectorizable, ...]:
        """
        'Unpack' a Dict-like state into an array-like that represents the OperatingPoint state.

        Deprecated, and works until version 6: a 5.x release may add state variables whose defaults leave the
        results unchanged, so read them by name, from `state`.

        Parameters
        ----------
        dict_like_state : dict[str, Atmosphere | Vectorizable] | None
            Takes in a dict-like representation of the state.

        Returns
        -------
        tuple[Atmosphere | Vectorizable, ...]
            The array representation of the state that you gave.
        """
        _warn_by_position("`unpack_state()`")
        if dict_like_state is None:
            dict_like_state = self.state
        return tuple(dict_like_state.values())

    def pack_state(
        self, array_like_state: Sequence | np.ndarray | None = None
    ) -> dict[str, Atmosphere | Vectorizable]:
        """
        'Pack' an array into a Dict that represents the state of the OperatingPoint.

        Deprecated, and works until version 6: a 5.x release may add state variables whose defaults leave the
        results unchanged, so give them by name, as in `get_new_instance_with_state({"velocity": 30})`.

        Parameters
        ----------
        array_like_state : Sequence | np.ndarray | None
            Takes in an iterable that must have the same number of entries as the state
            vector of the OperatingPoint.

        Returns
        -------
        dict[str, Atmosphere | Vectorizable]
            The Dict representation of the state that you gave.
        """
        _warn_by_position("`pack_state()`")
        return self._pack_state(array_like_state)

    def _pack_state(
        self, array_like_state: Sequence | np.ndarray | None = None
    ) -> dict[str, Atmosphere | Vectorizable]:
        """`pack_state()`, without its warning."""
        if array_like_state is None:
            return self.state
        if not len(self.state.keys()) == len(array_like_state):
            raise ValueError(
                "There are a differing number of elements in the `state` variable and the `array_like` you're trying to pack!"
            )
        return {k: v for k, v in zip(self.state.keys(), array_like_state)}

    def __repr__(self) -> str:
        title = f"{self.__class__.__name__} instance:"

        def makeline(k, v):
            name = trim_string(str(k).strip(), length=10).rjust(10)
            item = trim_string(str(v).strip(), length=120).ljust(120)

            line = f"{name}: {item}"

            return line

        state_variables_title = "\tState variables:"

        state_variables = "\n".join(
            ["\t\t" + makeline(k, v) for k, v in self.state.items()]
        )

        return "\n".join(
            [
                title,
                state_variables_title,
                state_variables,
            ]
        )

    def __getitem__(self, index: int | slice | tuple):
        """
        Index the batch of operating points, as NumPy indexes an array of its shape.

        Parameters
        ----------
        index : int | slice | tuple
            The index that is being called; e.g.,:
            >>> op_point = OperatingPoint(velocity=20, alpha_deg=np.linspace(-5, 10, 16))
            >>> first_op_point = op_point[0]

        Returns
        -------
        OperatingPoint
            A new OperatingPoint instance, whose inputs are those of the selected operating points.
        """
        shape = self._batch_shape()
        if shape == ():
            raise IndexError(
                "This is a single operating point, so it has no index. (All its inputs are scalars.)"
            )
        return self._map_inputs(lambda x: np.broadcast_to(x, shape)[index])

    def __len__(self):
        """The length of the first batch axis, or 1 for a single operating point."""
        shape = self._batch_shape()
        return shape[0] if shape else 1

    def _inputs(self) -> list[tuple[object, str]]:
        """Return the inputs that can have one value for each operating point of a batch: (object, attribute name)."""
        return [(self, name) for name in self.state if name != "atmosphere"] + [
            (self.atmosphere, name) for name in self.atmosphere._vectorized_attributes
        ]

    def _batch_shape(self) -> tuple[int, ...]:
        """
        Return the shape of the batch of operating points: that of all inputs together, by NumPy's rule of broadcasting.

        In `torch.vmap()` and `jax.vmap()`, the shape is that of each case.
        """
        shapes = [np.shape(getattr(obj, name)) for obj, name in self._inputs()]
        try:
            return np.broadcast_shapes(*shapes)
        except ValueError:
            raise ValueError(
                "The inputs of the operating point have shapes that don't go together: "
                + ", ".join(
                    f"{name} {shape}"
                    for (_, name), shape in zip(self._inputs(), shapes)
                    if shape != ()
                )
                + ". Batches follow NumPy's rule of broadcasting: for every pair of points, use shapes such as (4, 1) and (3,)."
            ) from None

    def _map_inputs(self, f, *, scalars: bool = False) -> "OperatingPoint":
        """Return a copy, with `f(x)` for each input `x` that is an array. Scalars stay as they are, unless `scalars`."""
        op_point = self.copy()
        op_point.atmosphere = self.atmosphere.copy()
        for (obj, name), (new_obj, _) in zip(self._inputs(), op_point._inputs()):
            value = getattr(obj, name)
            if scalars or np.ndim(value) > 0:
                setattr(new_obj, name, f(value))
        return op_point

    def __array__(self, dtype="O", copy=None):
        """
        Allow NumPy array creation without infinite recursion in __len__ and __getitem__.

        This always creates a new array, whatever the argument `copy` (of NumPy 2) is.
        """
        return np.fromiter([self], dtype=dtype).reshape(())

    def dynamic_pressure(self):
        """
        Return the dynamic pressure of the working fluid.

        Returns
        -------
        float
            Dynamic pressure of the working fluid. [Pa]
        """
        return 0.5 * self.atmosphere.density() * self.velocity**2

    def total_pressure(self):
        """
        Return the total (stagnation) pressure of the working fluid.

        Assumes a calorically perfect gas (i.e. specific heats do not change across the
        isentropic deceleration).

        Note that `total pressure != static pressure + dynamic pressure`, due to
        compressibility effects.

        Returns
        -------
        Vectorizable
            Total pressure of the working fluid. [Pa]
        """
        gamma = self.atmosphere.ratio_of_specific_heats()
        return self.atmosphere.pressure() * (
            1 + (gamma - 1) / 2 * self.mach() ** 2
        ) ** (gamma / (gamma - 1))

    def total_temperature(self):
        """
        Return the total (stagnation) temperature of the working fluid.

        Assumes a calorically perfect gas (i.e. specific heats do not change across the
        isentropic deceleration).

        Returns
        -------
        Vectorizable
            Total temperature of the working fluid [K]
        """
        gamma = self.atmosphere.ratio_of_specific_heats()
        # return self.atmosphere.temperature() * (
        #         self.total_pressure() / self.atmosphere.pressure()
        # ) ** (
        #                (gamma - 1) / gamma
        #        )
        return self.atmosphere.temperature() * (1 + (gamma - 1) / 2 * self.mach() ** 2)

    def reynolds(self, reference_length):
        """
        Compute a Reynolds number with respect to a given reference length.

        Parameters
        ----------
        reference_length
            A reference length you choose [m]

        Returns
        -------
        Vectorizable
            Reynolds number [unitless]
        """
        density = self.atmosphere.density()
        viscosity = self.atmosphere.dynamic_viscosity()

        return density * self.velocity * reference_length / viscosity

    def mach(self):
        """
        Return the Mach number associated with the current flight condition.
        """
        return self.velocity / self.atmosphere.speed_of_sound()

    def indicated_airspeed(self):
        """
        Return the indicated airspeed of the current flight condition, in meters per second.

        This is what an airspeed indicator without instrument and position errors shows, i.e., the
        calibrated airspeed. At sea level in the standard atmosphere, it is the true airspeed. It
        accounts for compressibility, and is valid for subsonic flight. (In supersonic flight, a
        pitot tube measures the total pressure behind a shock, which is lower.)

        Source: W. Gracey, "Measurement of Aircraft Speed and Altitude", NASA Reference
        Publication 1046, 1980.
        """
        sea_level = Atmosphere(altitude=0, method="isa")
        gamma = sea_level.ratio_of_specific_heats()

        impact_pressure = self.total_pressure() - self.atmosphere.pressure()
        mach_squared_at_sea_level = (
            2
            / (gamma - 1)
            * (
                (impact_pressure / sea_level.pressure() + 1) ** ((gamma - 1) / gamma)
                - 1
            )
        )
        return sea_level.speed_of_sound() * np.sqrt(
            mach_squared_at_sea_level + 1e-30  # To avoid gradient singularities
        )

    def equivalent_airspeed(self):
        """
        Return the equivalent airspeed of the current flight condition, in meters per second.
        """
        return self.velocity * np.sqrt(
            self.atmosphere.density() / Atmosphere(altitude=0, method="isa").density()
        )

    def energy_altitude(self):
        """
        Return the energy altitude associated with the current flight condition, in meters.

        The energy altitude is the altitude at which a stationary aircraft would have the same
        total energy (kinetic + gravitational potential) as the aircraft at the current flight
        condition.
        """
        return self.atmosphere.altitude + 1 / (2 * 9.81) * self.velocity**2

    def convert_axes(
        self,
        x_from: Vectorizable,
        y_from: Vectorizable,
        z_from: Vectorizable,
        from_axes: _Axes,
        to_axes: _Axes,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """
        Convert a vector from one axis frame to another.

        Converts a vector [x_from, y_from, z_from], as given in the `from_axes` frame, to an
        equivalent vector [x_to, y_to, z_to], as given in the `to_axes` frame.

        Both `from_axes` and `to_axes` should be a string, one of:

        * "geometry"
        * "body"
        * "wind"
        * "stability"

        This whole function is vectorized, both over the vector and the OperatingPoint (e.g.,
        a vector of `OperatingPoint.alpha_deg` values). It takes and returns components. For a
        vector `v` of shape `(..., 3)`, such as `aero["F_g"]` of a batch, write
        `convert_axes(*np.unstack(v, axis=-1), ...)`: `*v` passes its points, which for a batch of
        exactly three looks like a valid call, and gives wrong results without an error. (The
        analyses give each vector in geometry, body, and wind axes already.)

        Wind axes rotations are taken from Eq. 6.7 in Sect. 6.2.2 of Drela's Flight Vehicle
        Aerodynamics textbook, with axes corrections to go from [D, Y, L] to true wind axes
        (and same for geometry to body axes).

        Parameters
        ----------
        x_from : Vectorizable
            x-component of the vector, in `from_axes` frame.
        y_from : Vectorizable
            y-component of the vector, in `from_axes` frame.
        z_from : Vectorizable
            z-component of the vector, in `from_axes` frame.
        from_axes : Literal["geometry", "body", "wind", "stability"]
            The axes to convert from.
        to_axes : Literal["geometry", "body", "wind", "stability"]
            The axes to convert to.

        Returns
        -------
        tuple[Vectorizable, Vectorizable, Vectorizable]
            The x-, y-, and z-components of the vector, in `to_axes` frame. Given as a tuple.
        """
        if from_axes == to_axes:
            return x_from, y_from, z_from

        if from_axes == "geometry":
            x_b = -x_from
            y_b = y_from
            z_b = -z_from
        elif from_axes == "body":
            x_b = x_from
            y_b = y_from
            z_b = z_from
        elif from_axes == "wind":
            sa = np.sind(self.alpha_deg)
            ca = np.cosd(self.alpha_deg)
            sb = np.sind(self.beta_deg)
            cb = np.cosd(self.beta_deg)
            x_b = (cb * ca) * x_from + (-sb * ca) * y_from + (-sa) * z_from
            y_b = (sb) * x_from + (cb) * y_from  # Note: z term is 0; not forgotten.
            z_b = (cb * sa) * x_from + (-sb * sa) * y_from + (ca) * z_from
        elif from_axes == "stability":
            sa = np.sind(self.alpha_deg)
            ca = np.cosd(self.alpha_deg)
            x_b = ca * x_from - sa * z_from
            y_b = y_from
            z_b = sa * x_from + ca * z_from
        else:
            raise ValueError("Bad value of `from_axes`!")

        if to_axes == "geometry":
            x_to = -x_b
            y_to = y_b
            z_to = -z_b
        elif to_axes == "body":
            x_to = x_b
            y_to = y_b
            z_to = z_b
        elif to_axes == "wind":
            sa = np.sind(self.alpha_deg)
            ca = np.cosd(self.alpha_deg)
            sb = np.sind(self.beta_deg)
            cb = np.cosd(self.beta_deg)
            x_to = (cb * ca) * x_b + (sb) * y_b + (cb * sa) * z_b
            y_to = (-sb * ca) * x_b + (cb) * y_b + (-sb * sa) * z_b
            z_to = (-sa) * x_b + (ca) * z_b  # Note: y term is 0; not forgotten.
        elif to_axes == "stability":
            sa = np.sind(self.alpha_deg)
            ca = np.cosd(self.alpha_deg)
            x_to = ca * x_b + sa * z_b
            y_to = y_b
            z_to = -sa * x_b + ca * z_b
        else:
            raise ValueError("Bad value of `to_axes`!")

        return x_to, y_to, z_to

    def compute_rotation_matrix_wind_to_geometry(self) -> np.ndarray:
        """
        Compute the 3x3 rotation matrix that transforms from wind axes to geometry axes.

        Returns
        -------
        np.ndarray
            A 3x3 rotation matrix.
        """

        alpha_rotation = np.rotation_matrix_3D(
            angle=np.radians(-self.alpha_deg),
            axis="y",
        )
        beta_rotation = np.rotation_matrix_3D(
            angle=np.radians(self.beta_deg),
            axis="z",
        )
        axes_flip = np.rotation_matrix_3D(
            angle=np.pi,
            axis="y",
        )
        # Since in geometry axes, X is downstream by convention, while in wind axes, X is upstream by convention.
        # Same with Z being up/down respectively.

        r = (
            axes_flip @ alpha_rotation @ beta_rotation
        )  # where "@" is the matrix multiplication operator

        return r

    def compute_freestream_direction_geometry_axes(self):
        """
        Compute the freestream direction (direction the wind is GOING TO) in geometry axes.

        Its shape is that of the batch of operating points, and then 3.
        """
        return np.stack(
            np.broadcast_arrays(
                *self.convert_axes(-1, 0, 0, from_axes="wind", to_axes="geometry")
            ),
            axis=-1,
        )

    def _get_airspeed(self, wings: Sequence) -> Vectorizable:
        """
        Get the airspeed, or NaN where it is negative, or where a chord of one of these wings is negative.

        Such values make no sense, but the analyses would find forces for them. An optimizer that tries one would then go
        on from there, for example with an airplane that flies backwards. With NaN, it takes a shorter step instead.
        """
        lowest = self.velocity
        for wing in wings:
            for xsec in wing.xsecs:
                lowest = np.minimum(lowest, xsec.chord)
        return np.where(lowest < 0, np.nan, self.velocity)

    def compute_freestream_velocity_geometry_axes(self):
        """
        Compute the freestream velocity vector (direction the wind is GOING TO) in geometry axes.

        Its shape is that of the batch of operating points, and then 3.
        """
        direction = self.compute_freestream_direction_geometry_axes()
        speed = np.expand_dims(self.velocity, -1)
        # The direction with the speed's rank: a vector of 3 would multiply a column of 3 speeds as an ambiguous pair, which
        # arrays of an optimization refuse
        return np.reshape(direction, (1,) * (np.ndim(speed) - np.ndim(direction)) + np.shape(direction)) * speed

    def compute_rotation_velocity_geometry_axes(self, points):
        """
        Compute the effective velocity-due-to-rotation at a set of points.

        Parameters
        ----------
        points
            An Nx3 array of points, or of shape (..., N, 3), whose batch axes broadcast with those of the operating
            points, such as points relative to a center of rotation for each.

        Returns
        -------
        np.ndarray
            The velocities that the points feel: the shape of the batch, then N x 3.
        """
        # Signs convert from body axes to geometry axes
        a = [np.expand_dims(x, -1) for x in (-self.p, self.q, -self.r)]
        # A row of the points for a batch of rates: a vector would multiply a column of as many rates as an ambiguous pair,
        # which arrays of an optimization refuse
        ndim = max(np.ndim(x) for x in (self.p, self.q, self.r))
        b = [
            points[..., i] if np.ndim(points) > 2 else np.reshape(points[:, i], (1,) * ndim + (-1,))
            for i in range(3)
        ]

        rotation_velocity_geometry_axes = np.stack(
            np.broadcast_arrays(
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ),
            axis=-1,
        )

        # Negative, since we care about the velocity the WING SEES, not the velocity of the wing.
        return -rotation_velocity_geometry_axes


if __name__ == "__main__":
    op_point = OperatingPoint()
