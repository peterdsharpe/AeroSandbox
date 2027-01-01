from aerosandbox._optional_packages import optional_package
import aerosandbox.numpy as np
from aerosandbox.numpy import _unsolved
from aerosandbox.optimization.opti import _get_opti
from aerosandbox import _renamed
from aerosandbox.common import AeroSandboxObject
from aerosandbox.performance.operating_point import _Axes
from abc import ABC, abstractmethod
from typing import Any, Callable, Literal, ParamSpec, Sequence, TypeVar, TYPE_CHECKING
from aerosandbox import (
    MassProperties,
    Opti,
    OperatingPoint,
    Atmosphere,
    Airplane,
)
from aerosandbox.tools.string_formatting import trim_string
import functools
import inspect
import copy
from aerosandbox.numpy.typing import PointLike, Vectorizable, Vector
from aerosandbox.numpy.integrate_discrete import IntegrationMethod

if TYPE_CHECKING:
    from pyvista import PolyData

# The axes of the dynamics: those of `OperatingPoint.convert_axes()`, and the Earth's (NED)
_DynamicsAxes = _Axes | Literal["earth"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _one_at_rest(speed_squared: Vectorizable) -> Vectorizable:
    """
    Return 1 where the speed is zero, and 0 elsewhere.

    The direction of motion is undefined at rest, and its derivatives are 0 / 0. If you add this to the denominator,
    the direction is that of the x-axis, and its derivatives are finite, so that an optimization can start from rest.
    Nothing changes at any other speed.
    """
    is_at_rest = np.where(speed_squared < 1e-28, 1.0, 0.0)
    return _unsolved.mark(is_at_rest, [speed_squared], "the guard at rest of the dynamics", is_known=True)


def _components(
    vector: PointLike, name: str, components: str
) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
    """
    Return the x-, y- and z-components of a vector of shape `(..., 3)`, such as `aero["F_w"]`, or of a list of three
    numbers. A list of arrays raises: it would be three points if it were an array, so its components go by name.
    """
    if hasattr(vector, "to_numpy"):  # A table or column of pandas
        vector = vector.to_numpy()
    if isinstance(vector, Sequence):
        if len(vector) != 3 or any(np.ndim(x) != 0 for x in vector):
            raise TypeError(
                f"`{name}` is a vector of shape `(..., 3)`, or a list of three numbers. Give arrays of components "
                f"by name, as {components}."
            )
        x, y, z = vector
        return x, y, z
    if np.shape(vector)[-1:] != (3,):
        raise ValueError(f"`{name}` is a vector of shape `(..., 3)`, not of shape {np.shape(vector)}.")
    return vector[..., 0], vector[..., 1], vector[..., 2]


def _numbers_by_position(vector: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Make a method such as `add_force(Fx, Fy, Fz, *, force, axes)` take the components by position only as numbers.

    Since AeroSandbox 5.0, the vectors of a batch, such as `aero["F_w"]`, have the shape `(..., 3)`, so `*aero["F_w"]`,
    the idiom of version 4, passes the points of the batch, not the components. For a batch of three points, or of one,
    that looks just like a valid call with arrays of components, and would compute something wrong without an error. So
    an array by position raises a `TypeError` that shows the calls that work, filled in: the whole `vector` by name,
    such as `aero["F_w"]` for `axes="wind"`, and arrays of components by name. So do `vector` given with components,
    and `axes` by position, which version 4 took fourth.
    """

    def decorate(f: Callable[_P, _R]) -> Callable[_P, _R]:
        parameters = inspect.signature(f).parameters
        components = list(parameters)[1:4]  # Without `self`
        name: str = getattr(f, "__name__", "")

        @functools.wraps(f)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            given: tuple[Any, ...] = args[1:4]
            arrays = [np.shape(x) for x in given if np.ndim(x) != 0]
            both = kwargs.get(vector) is not None and (given or kwargs.keys() & set(components))
            if arrays or both or len(args) > 4:
                owner = f"{type(args[0]).__name__}.{name}()"
                if not arrays and not both:  # An option by position: 4.x took `axes` fourth
                    raise _renamed.by_position_error(owner, ["axes"], components)
                if not arrays:
                    raise TypeError(
                        f"{owner}: give either `{vector}` or its components, "
                        f"{', '.join(f'`{c}`' for c in components)}, not both."
                    )
                axes = str(kwargs.get("axes", parameters["axes"].default))
                letter = vector[0].upper()
                example = f'aero["{letter}_{axes[0]}"]' if axes in ("geometry", "body", "wind") else letter
                raise _renamed.with_guide(
                    TypeError(
                        f"{owner} takes the components of a {vector} by position only as numbers, and got arrays of "
                        f"shapes {', '.join(str(s) for s in arrays)}. Give a vector of shape `(..., 3)` by name, as "
                        f'`{name}({vector}={example}, axes="{axes}")`, or arrays of components by name, as '
                        f'`{name}({", ".join(f"{c}=..." for c in components)}, axes="{axes}")`. Since '
                        f"AeroSandbox 5.0, the vectors of a batch, such as `aero[\"{letter}_w\"]`, have the shape "
                        f"`(..., 3)`, so `*aero[\"{letter}_w\"]` passes the points of the batch, not the components."
                    )
                )
            return f(*args, **kwargs)

        return wrapper

    return decorate


class _DynamicsPointMassBaseClass(AeroSandboxObject, ABC):
    @abstractmethod
    def __init__(
        self,
        mass_props: MassProperties | None = None,
        **state_variables_and_indirect_control_variables,
    ):
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        """
        For each state variable, self.state_var = state_var 
        
        For each indirect control variable, self.indirect_control_var = indirect_control_var
        
        For each control variable, self.control_var = 0
        """

    @property
    @abstractmethod
    def state(self) -> dict[str, float | np.ndarray]:
        """
        Return the state variables of this Dynamics instance as a Dict.

        Keys are strings that give the names of the variables.
        Values are the variables themselves.

        For example, `{"x_e": dyn.x_e, "u_e": dyn.u_e}`.

        Returns
        -------
        dict[str, float | np.ndarray]
            The state variables of this Dynamics instance.
        """
        pass

    def get_new_instance_with_state(
        self,
        new_state: dict[str, Vectorizable] | Sequence | np.ndarray | None = None,
    ):
        """
        Create a new instance of this same Dynamics class from the given state.

        Note that any control variables (forces, moments) associated with the previous instance
        are zeroed.

        Parameters
        ----------
        new_state : dict[str, Vectorizable] | Sequence | np.ndarray | None
            The new state to be used for the new instance. Ideally, this is represented as a Dict
            in identical format to the `state` of a Dynamics instance.

        Returns
        -------
        Dynamics
            A new instance of this same Dynamics class.
        """

        ### Get a list of all the inputs that the class constructor wants to see
        init_signature = inspect.signature(self.__class__.__init__)
        init_args = list(init_signature.parameters.keys())[1:]  # Ignore 'self'

        ### Create a new instance, and give the constructor all the inputs it wants to see (based on values in this instance)
        new_dyn: __class__ = self.__class__(
            **{k: getattr(self, k) for k in init_args}
        ).copy()  # So that it shares nothing with this one

        ### Overwrite the state variables in the new instance with those from the input
        new_dyn._set_state(new_state=new_state)

        ### Return the new instance
        return new_dyn

    def _set_state(
        self,
        new_state: dict[str, Vectorizable] | Sequence | np.ndarray | None = None,
    ):
        """
        Force-overwrite all state variables with a new set (either partial or complete) of them.

        Warning: this is *not* the intended public usage of Dynamics instances.
        If you want a new state yourself, you should instantiate a new one either:

            a) manually, or
            b) by using Dynamics.get_new_instance_with_state()

        Hence, this function is meant for PRIVATE use only - be careful how you use this!
        Especially note that control variables (e.g., forces, moments) do not reset to zero.

        Parameters
        ----------
        new_state : dict[str, Vectorizable] | Sequence | np.ndarray | None
            The new state variables: either a dict-like mapping state variable names to values
            (partial or complete), or an iterable with the same number of entries as the state
            vector of the system.
        """
        ### Set the default parameters
        if new_state is None:
            new_state = {}

        if isinstance(new_state, (Sequence, np.ndarray)) or not hasattr(new_state, "keys"):
            # Assume it's an iterable that has been sorted, and pack it into a dict-like.
            new_state = self.pack_state(new_state)

        for key in new_state.keys():  # Overwrite each of the specified state variables
            if key not in self.__dict__:
                if key in _renamed.RENAMED:
                    # An old name raises an error that names the new one
                    self._check_renamed(key)
                raise ValueError(
                    f"`{self.__class__.__name__}` has no state variable '{key}'; it has: {list(self.state)}."
                )
            setattr(self, key, new_state[key])

    def unpack_state(
        self, dict_like_state: dict[str, Vectorizable] | None = None
    ) -> tuple[Vectorizable, ...]:
        """
        'Unpack' a Dict-like state into an array-like that represents the state of the system.

        Parameters
        ----------
        dict_like_state : dict[str, Vectorizable] | None
            Takes in a dict-like representation of the state.

        Returns
        -------
        tuple[Vectorizable, ...]
            The array representation of the state that you gave.
        """
        if dict_like_state is None:
            dict_like_state = self.state
        return tuple(dict_like_state.values())

    def pack_state(
        self, array_like_state: Sequence | np.ndarray | None = None
    ) -> dict[str, float | np.ndarray]:
        """
        'Pack' an array into a Dict that represents the state of the dynamical system.

        Parameters
        ----------
        array_like_state : Sequence | np.ndarray | None
            Takes in an iterable that must have the same number of entries as the state vector of
            the system.

        Returns
        -------
        dict[str, float | np.ndarray]
            The Dict representation of the state that you gave.
        """
        if array_like_state is None:
            return self.state
        if not len(self.state.keys()) == len(array_like_state):
            raise ValueError(
                "There are a differing number of elements in the `state` variable and the `array_like` you're trying to pack!"
            )
        return {k: v for k, v in zip(self.state.keys(), array_like_state)}

    @property
    @abstractmethod
    def control_variables(self) -> dict[str, float | np.ndarray]:
        """
        Return the control variables of this Dynamics instance as a Dict.

        Keys are strings that give the names of the variables.
        Values are the variables themselves.

        Returns
        -------
        dict[str, float | np.ndarray]
            The control variables of this Dynamics instance.
        """
        pass

    def __repr__(self) -> str:
        title = f"{self.__class__.__name__} instance:"

        def makeline(k, v):
            name = trim_string(str(k).strip(), length=8).rjust(8)
            item = trim_string(str(v).strip(), length=40).ljust(40)

            line = f"{name}: {item}"

            return line

        state_variables_title = "\tState variables:"

        state_variables = "\n".join(
            ["\t\t" + makeline(k, v) for k, v in self.state.items()]
        )

        control_variables_title = "\tControl variables:"

        control_variables = "\n".join(
            ["\t\t" + makeline(k, v) for k, v in self.control_variables.items()]
        )

        return "\n".join(
            [
                title,
                state_variables_title,
                state_variables,
                control_variables_title,
                control_variables,
            ]
        )

    def __getitem__(self, index: int | slice):
        """
        Index one item from each attribute of a Dynamics instance.

        Returns a new Dynamics instance of the same type.

        Parameters
        ----------
        index : int | slice
            The index that is being called; e.g.,:

            >>> dyn = asb.DynamicsPointMass1DHorizontal(x_e=np.linspace(0, 10, 11), u_e=1)
            >>> first_dyn = dyn[0]

        Returns
        -------
        Dynamics
            A new Dynamics instance, where each attribute is subscripted at the given value, if
            possible.
        """
        self_length = len(self)

        def get_item_of_attribute(a):
            if hasattr(a, "__len__") and hasattr(a, "__getitem__"):
                if len(a) == 1:
                    return a[0]
                elif len(a) == self_length:
                    return a[index]
                else:
                    try:
                        return a[index]
                    except IndexError:
                        raise IndexError(
                            f"A state variable could not be indexed; it has length {len(a)} while the"
                            f"parent has length {self_length}."
                        )
            else:
                return a

        new_instance = self.get_new_instance_with_state()

        # Use the attributes of `self`, since the new instance has no forces and moments yet.
        for k in new_instance.__dict__:
            value = getattr(self, k)
            if k == "added_mass" and np.ndim(value) <= 2:  # One matrix, of a rigid body, for all points
                continue
            setattr(new_instance, k, get_item_of_attribute(value))

        return new_instance

    def __len__(self):
        length = 1
        for v in self.state.values():
            lv = np.length(v)
            if lv != 1:
                if length == 1:
                    length = lv
                elif length == lv:
                    pass
                else:
                    raise ValueError(
                        "State variables are appear vectorized, but of different lengths!"
                    )
        return length

    def __array__(self, dtype="O", copy=None):
        """
        Allow NumPy array creation without infinite recursion in __len__ and __getitem__.

        The `copy` argument is accepted for compatibility with the NumPy 2.x `__array__` protocol;
        since a new array is always created here, any requested copy semantics are trivially
        satisfied.
        """
        return np.fromiter([self], dtype=dtype).reshape(())

    @abstractmethod
    def state_derivatives(self) -> dict[str, float | np.ndarray]:
        """
        Return the derivatives with respect to time of the state specified in `state`.

        Should return a Dict with the same keys as the `state` property.

        Returns
        -------
        dict[str, float | np.ndarray]
            The time derivative of each state variable, keyed identically to the `state` property.
        """
        pass

    def constrain_derivatives(
        self,
        opti: Opti,
        time: Vector,
        method: IntegrationMethod = "trapezoidal",
        which: str | Sequence[str] = "all",
        _stacklevel=1,
    ):
        """
        Apply the relevant state derivative constraints to a given Opti instance.

        Parameters
        ----------
        opti : Opti
            The AeroSandbox `Opti` instance that constraints should be applied to.
        time : Vector
            A vector that represents the time at each discrete point. Should be the same length as
            any vectorized state variables in the `state` property of this Dynamics instance.
        method : str
            The discrete integration method to use. See Opti.constrain_derivative() for options.
        which : str | Sequence[str]
            Which state variables should we constrain? By default, constrains all of them.

            Options:

            * "all", which constrains all state variables (default)

            * A list of strings that are state variable names (i.e., a subset of
              `dyn.state.keys()`), that gives the names of state variables to be constrained.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is then
            presented using `aerosandbox.Opti.variable_declaration()` and
            `aerosandbox.Opti.constraint_declaration()`.
        """
        if which == "all":
            which = list(self.state)

        state_derivatives = self.state_derivatives()

        for state_var_name in which:
            if state_var_name not in self.state:
                raise ValueError(
                    f"This dynamics instance does not have a state named '{state_var_name}'!"
                )

            # If a state derivative has a None value, skip it.
            if state_derivatives[state_var_name] is None:
                continue

            # Try to constrain the derivative
            try:
                opti.constrain_derivative(
                    derivative=state_derivatives[state_var_name],
                    variable=self.state[state_var_name],
                    with_respect_to=time,
                    method=method,
                    _stacklevel=_stacklevel + 1,
                )
            except KeyError as e:
                raise ValueError(
                    f"This dynamics instance does not have a state named '{state_var_name}'!"
                ) from e
            except Exception as e:
                raise ValueError(
                    f"Error while constraining state variable '{state_var_name}': \n{e}"
                ) from e

    def simulate(
        self,
        time: Vector,
        add_forces: Callable[..., Any],
        controls: dict[str, Vectorizable] | None = None,
        *,
        method: IntegrationMethod = "trapezoidal",
    ) -> "_DynamicsPointMassBaseClass":
        """
        Fly the controls of this trajectory through an accurate ODE solver, from its initial state.

        Use this to check an optimized trajectory. There, the equations of motion hold only
        between the discrete points of `time`, by the rule that `constrain_derivatives()` uses,
        and an optimizer likes to exploit the error of this. If the simulated trajectory is far
        from the optimized one, use more points, or a more accurate `method`, such as
        "hermite_simpson", there and here. If the objective is an integral, use the same `method`
        for it: `np.sum(np.integrate_discrete_intervals(f, time, method=method))`. Otherwise, the
        optimizer exploits the difference between the two methods.

        This is an open-loop simulation: nothing steers the vehicle back to the optimized
        trajectory. So, if the vehicle is unstable, the two move apart even if the optimized
        trajectory is good.

        Parameters
        ----------
        time : Vector
            The time at each point of this trajectory. [s]
        add_forces : Callable[..., Any]
            A function that adds all forces and moments to a Dynamics instance, such as
            `def add_forces(dyn, thrust)`. It is needed because the forces depend on the state,
            and this instance has only their values. If you use the same function to set up the
            optimization, the two cannot differ.
        controls : dict[str, Vectorizable] | None
            The values of the other arguments of `add_forces`, by name: one for each point in
            `time`, or a scalar if it is constant.

            Between the points, these follow the polynomial that `method` fits over each interval:
            a straight line for "trapezoidal", the parabola through each group of three points for
            "hermite_simpson", the value at the start (end) of each interval for "forward_euler"
            ("backward_euler"). So do the attributes of this instance that are not states, i.e., the
            mass properties, `alpha_deg`, `beta_deg`, and `bank` of point masses, and the angular
            momenta `hx_b`, `hy_b`, and `hz_b` of rigid bodies.
        method : str
            The method that `constrain_derivatives()` used, so that the controls between the points
            are the ones that it assumes. Otherwise, the interpolation adds an error of its own.

        Returns
        -------
        Dynamics
            The simulated trajectory at the points of `time`, as an instance of the same class, with
            the forces applied.

            The error of each interval on its own is `interval_errors()`, with the same arguments.

        Examples
        --------
        Fly a drone of 1 kg up by 10 m in 5 s, from rest to rest:

        >>> def add_forces(dyn, thrust):
        >>>     dyn.add_gravity_force()
        >>>     dyn.add_force(Fz=-thrust, axes="earth")
        >>>
        >>> opti = asb.Opti()
        >>> time = np.linspace(0, 5, 50)
        >>> thrust = opti.variable(init_guess=9.81, shape=50)
        >>> dyn = asb.DynamicsPointMass1DVertical(
        >>>     mass_props=asb.MassProperties(mass=1),
        >>>     z_e=opti.variable(init_guess=np.linspace(0, -10, 50)),  # Down is positive
        >>>     w_e=opti.variable(init_guess=-2, shape=50),
        >>> )
        >>> add_forces(dyn, thrust)
        >>> dyn.constrain_derivatives(opti, time)
        >>> opti.subject_to([dyn.z_e[0] == 0, dyn.z_e[-1] == -10, dyn.w_e[[0, -1]] == 0])
        >>> opti.minimize(np.sum(thrust**2))
        >>> sol = opti.solve()
        >>>
        >>> optimized = sol(dyn)
        >>> simulated = optimized.simulate(sol(time), add_forces, {"thrust": sol(thrust)})
        >>> print(simulated.z_e[-1] - optimized.z_e[-1])  # The error of the discretization
        >>> errors = optimized.interval_errors(sol(time), add_forces, {"thrust": sol(thrust)})
        >>> print(np.abs(errors["z_e"]).max())  # The largest error of an interval
        """
        return self._fly(time, add_forces, controls, method, intervals=False)

    def interval_errors(
        self,
        time: Vector,
        add_forces: Callable[..., Any],
        controls: dict[str, Vectorizable] | None = None,
        *,
        method: IntegrationMethod = "trapezoidal",
    ) -> dict[str, Vector]:
        """
        Return the error of each interval of this trajectory, by state: the simulation of the interval from the state of
        this instance at its start, minus that state at its end, with the arguments of `simulate()`.

        Each interval starts anew, so their errors do not add up, as the miss at the end of `simulate()` does, and they
        show where more points are needed. They shrink at one order more than the method, e.g., as the cube of the step
        for "trapezoidal". For "hermite_simpson", the intervals are its groups of three points. All intervals are
        simulated at once, which takes about as long as `simulate()`.

        Returns
        -------
        dict[str, Vector]
            For each state, by its name, one error for each interval.

        Examples
        --------
        See `simulate()`.
        """
        return self._fly(time, add_forces, controls, method, intervals=True)

    def _fly(self, time, add_forces, controls, method: IntegrationMethod, intervals: bool):
        """`simulate()`, or with `intervals`, `interval_errors()`."""
        if controls is None:
            controls = {}
        init_args = list(inspect.signature(self.__class__.__init__).parameters)[1:]
        inputs = {k: getattr(self, k) for k in init_args if k not in self.state}
        angular_momenta = {  # For rigid bodies, e.g., of propellers
            k: getattr(self, k) for k in ("hx_b", "hy_b", "hz_b") if hasattr(self, k)
        }

        if np.is_symbolic([time, self.state, inputs, angular_momenta, controls]):
            raise TypeError(
                "To simulate a trajectory, its values must be numbers. If it is from an optimization problem, use "
                "`sol(dyn).simulate(sol(time), ...)`, with the values of the controls from `sol()`, too."
            )
        time = np.array(time, dtype=float)
        time_values = np.get_value(time)
        if time.ndim != 1 or len(time) < 2 or np.any(np.diff(time_values) <= 0):
            raise ValueError("`time` must be a vector of increasing values.")
        controls = {k: np.asarray(v) for k, v in controls.items()}
        for name, value in {
            **self.state,
            **inputs,
            **angular_momenta,
            **controls,
        }.items():
            if name == "added_mass":  # Of rigid bodies: one matrix for the whole flight
                if value is not None and np.ndim(value) != 2:
                    raise ValueError(
                        f"`added_mass` has the shape {np.shape(value)}: `simulate()` takes one matrix of shape (6, 6) for "
                        "the whole flight."
                    )
                continue
            if np.length(value) not in (1, len(time)):
                raise ValueError(
                    f"`{name}` has {np.length(value)} values, but `time` has {len(time)}."
                )

        # Over each interval k, the values follow the polynomial that `method` fits through some of the points k - 1
        # to k + 2: through those that its integral over the interval depends on. These are found with one probe for
        # each remainder of the index divided by 4, which tells the 4 points apart.
        n = len(time)
        window = np.arange(n - 1)[:, None] + np.arange(-1, 3)
        probes = 1.0 * (np.arange(n)[:, None] % 4 == np.arange(4))
        integrals = np.integrate_discrete_intervals(
            probes, time_values[:, None], method=method
        )
        used = integrals[np.arange(n - 1)[:, None], window % 4] != 0
        padded = np.concatenate(
            [time_values[:1] - 1, time_values, time_values[-1:] + 1]
        )
        nodes, indices = padded[window + 1], np.clip(window, 0, n - 1)
        linear = bool(np.all(used == np.array([False, True, True, False])))

        def get_dyn(y, t=None, k=None):
            """The dynamics at the times `t` in the intervals `k`, or at the points of `time` if `t` is None."""
            weights = None
            if t is not None and not linear:  # Lagrange's weights of the points
                x, others = nodes[k], used[k][..., None, :] & ~np.eye(4, dtype=bool)
                factors = (np.reshape(t, (*np.shape(t), 1, 1)) - x[..., None, :]) / (
                    x[..., :, None] - x[..., None, :] + np.eye(4)
                )
                weights = np.prod(np.where(others, factors, 1), axis=-1) * used[k]

            def interpolate(value):
                if isinstance(value, MassProperties):
                    return MassProperties(
                        **{name: interpolate(v) for name, v in value.__dict__.items()}
                    )
                if np.length(value) == 1 or t is None:
                    return value
                if (
                    weights is None
                ):  # The same straight lines, as `np.interp()` rounds them
                    return np.interp(t, time, value)
                return np.sum(weights * np.asarray(value)[indices[k]], axis=-1)

            # The arguments of the constructor of the subclass, which differ by subclass
            arguments: dict[str, Any] = {
                **self.pack_state(y),
                **{name: v if name == "added_mass" else interpolate(v) for name, v in inputs.items()},
            }
            dyn = self.__class__(**arguments)
            for name, v in angular_momenta.items():
                setattr(dyn, name, interpolate(v))
            add_forces(dyn, **{name: interpolate(v) for name, v in controls.items()})
            if _get_opti(dyn.control_variables) is not None:
                raise TypeError(
                    "`add_forces` uses an optimization variable that is not one of its arguments. Make it an argument, "
                    "and give its value from `sol()` in `controls`."
                )
            return dyn

        def get_derivatives(t, y, k):
            dyn = get_dyn(y, t, k)
            derivatives = np.concatenate(
                [
                    np.atleast_1d(v + 0 * t)
                    for v in dyn.unpack_state(dyn.state_derivatives())
                ]
            )
            finite = np.all(
                np.isfinite(np.reshape(derivatives, (-1, np.size(t)))), axis=0
            )
            if not np.is_symbolic(derivatives) and not np.all(finite):
                raise ValueError(
                    f"The equations of motion give NaN or infinite values at time "
                    f"{np.atleast_1d(t)[~finite][0]:.6g}, where the state is:\n{dyn.state}"
                )
            return derivatives

        if intervals:
            # Each interval from its own start, all at once, each with its own block of states, in a time s from 0 to 1.
            # The intervals of "hermite_simpson" are its groups of three points.
            step = 2 if method.lower().replace(" ", "_") == "hermite_simpson" else 1
            starts = np.arange(0, n - 1, step)
            states = np.stack([v * np.ones(n) for v in self.unpack_state()], axis=1)
            t0, dt = time_values[starts], time_values[starts + step] - time_values[starts]

            def get_interval_derivatives(s, y):
                y = np.reshape(y, (len(starts), -1)).T
                rates = np.reshape(get_derivatives(t0 + s * dt, y, starts), (len(y), -1))
                return np.reshape((rates * dt).T, (-1,))

            each = np.solve_ivp(
                fun=get_interval_derivatives,
                t_span=(0, 1),
                t_eval=[1],
                y0=np.reshape(states[starts], (-1,)),
                method="LSODA",
                rtol=1e-8,
                atol=1e-8,
                lband=len(self.state) - 1,  # Each interval's states depend on their own
                uband=len(self.state) - 1,
            )
            if not each.success:
                raise RuntimeError(
                    f"The simulation of the intervals failed: {each.message}"
                )
            errors = np.reshape(each.y[:, -1], (len(starts), -1)) - states[starts + step]
            return dict(zip(self.state, errors.T))

        # Other polynomials than lines also reach over the next point, so that the solver must not step over a
        # short interval: it starts anew at each point.
        y = np.array([np.atleast_1d(v)[0] for v in self.unpack_state()], dtype=float)
        breaks = [0, n - 1] if linear else list(range(n))
        pieces = []
        for a, b in zip(breaks[:-1], breaks[1:]):
            result = np.solve_ivp(
                fun=lambda t, y, a=a: get_derivatives(t, y, a),
                t_span=(time[a], time[b]),
                t_eval=time[a : b + 1],
                y0=y,
                method="LSODA",
                rtol=1e-8,
                atol=1e-8,
                max_step=np.max(
                    np.diff(time_values)
                ),  # So that it cannot step over a short pulse
            )
            if not result.success:
                raise RuntimeError(f"The simulation failed: {result.message}")
            pieces.append(result.y if a == 0 else result.y[:, 1:])
            y = result.y[:, -1]
        simulated = get_dyn(np.concatenate(pieces, axis=1))
        return simulated

    @abstractmethod
    def convert_axes(
        self,
        x_from: Vectorizable,
        y_from: Vectorizable,
        z_from: Vectorizable,
        from_axes: _DynamicsAxes,
        to_axes: _DynamicsAxes,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """
        Convert a vector from one axis frame to another.

        Converts a vector [x_from, y_from, z_from], as given in the `from_axes` frame, to an
        equivalent vector [x_to, y_to, z_to], as given in the `to_axes` frame.

        Identical to OperatingPoint.convert_axes(), but adds in "earth" as a valid axis frame. For
        more documentation, see the docstring of OperatingPoint.convert_axes(). As there, write
        `*np.unstack(v, axis=-1)` for a vector `v` of shape `(..., 3)`, not `*v`, which passes its
        points.

        Both `from_axes` and `to_axes` should be a string, one of:

        * "geometry"
        * "body"
        * "wind"
        * "stability"
        * "earth"

        Parameters
        ----------
        x_from : Vectorizable
            x-component of the vector, in `from_axes` frame.
        y_from : Vectorizable
            y-component of the vector, in `from_axes` frame.
        z_from : Vectorizable
            z-component of the vector, in `from_axes` frame.
        from_axes : str
            The axes to convert from. See above for options.
        to_axes : str
            The axes to convert to. See above for options.

        Returns
        -------
        tuple[Vectorizable, Vectorizable, Vectorizable]
            The x-, y-, and z-components of the vector, in `to_axes` frame. Given as a tuple.
        """
        pass

    @abstractmethod
    def add_force(
        self,
        Fx: Vectorizable = 0,
        Fy: Vectorizable = 0,
        Fz: Vectorizable = 0,
        *,
        force: PointLike | None = None,
        axes: _DynamicsAxes = "wind",
    ) -> None:
        """
        Add a force (in whichever axis system you choose) to this Dynamics instance.

        Give a vector, such as a result of an analysis, as `add_force(force=aero["F_w"], axes="wind")`, or its
        components by name, as `add_force(Fx=thrust, Fz=-lift, axes="wind")`. By position, components can only be
        numbers, as in `add_force(1, 0, 2, axes="body")`; arrays raise a `TypeError`, since `*aero["F_w"]` of a batch
        would pass its points, not its components.

        Parameters
        ----------
        Fx : Vectorizable
            Force in the x-direction in the axis system chosen. [N]
        Fy : Vectorizable
            Force in the y-direction in the axis system chosen. [N]
        Fz : Vectorizable
            Force in the z-direction in the axis system chosen. [N]
        force : PointLike | None
            The whole force, of shape `(..., 3)`, in place of its components. [N]
        axes : Literal["geometry", "body", "wind", "stability", "earth"]
            The axis system that the specified force is in. One of:

            * "geometry"
            * "body"
            * "wind"
            * "stability"
            * "earth"

            Note: the default value of `axes` differs between Dynamics subclasses; each uses its
            own native axis system (e.g., "earth" for Cartesian point-mass classes, "wind" for
            speed-gamma-track point-mass classes, and "body" for rigid-body classes). If you are
            writing code that should work across different Dynamics classes, pass `axes`
            explicitly.

        Returns
        -------
        None
            (Operates in-place.)
        """
        pass

    def add_gravity_force(self, g: float = 9.81) -> None:
        """
        Add the force of gravity to this Dynamics instance.

        In-place modifies the forces associated with this Dynamics instance: adds a downward force
        (i.e., in the +z direction in Earth axes, which are NED: North-East-Down), equal to the
        weight of the aircraft.

        Parameters
        ----------
        g : float
            The gravitational acceleration. [m/s^2]

        Returns
        -------
        None
            (Operates in-place.)
        """
        self.add_force(
            Fz=self.mass_props.mass * g,
            axes="earth",
        )

    @property
    def op_point(self):
        """
        Return an OperatingPoint object representing the current state of the dynamics instance.

        This OperatingPoint object is effectively a subset of the state variables, and is used to
        compute aerodynamic forces and moments.
        """
        return OperatingPoint(
            atmosphere=Atmosphere(altitude=self.altitude),
            velocity=self.speed,
            alpha_deg=self.alpha_deg,
            beta_deg=self.beta_deg,
            p=0,
            q=0,
            r=0,
        )

    def draw(
        self,
        vehicle_model: "Airplane | PolyData | str | None" = None,
        backend: Literal["pyvista"] = "pyvista",
        plotter=None,
        draw_axes: bool = True,
        draw_global_axes: bool = True,
        draw_global_grid: bool = True,
        scale_vehicle_model: float | None = None,
        n_vehicles_to_draw: int = 10,
        cg_axes: _Axes = "geometry",
        draw_trajectory_line: bool = True,
        trajectory_line_color=None,
        draw_altitude_drape: bool = True,
        draw_ground_plane: bool = True,
        draw_wingtip_ribbon: bool = True,
        set_sky_background: bool = True,
        vehicle_color=None,
        vehicle_opacity: float = 0.95,
        show: bool = True,
    ):
        """
        Draw a 3D visualization of the trajectory of this Dynamics instance.
        """
        if backend == "pyvista":
            with optional_package():
                import pyvista as pv
            import aerosandbox.tools.pretty_plots as p

            mesh: pv.DataSet | pv.MultiBlock
            if vehicle_model is None:
                from aerosandbox import _asb_root

                default_vehicle_stl = (
                    _asb_root / "dynamics/visualization/default_assets/talon.stl"
                )
                mesh = pv.read(str(default_vehicle_stl))
            elif isinstance(vehicle_model, pv.PolyData):
                mesh = vehicle_model
            elif isinstance(vehicle_model, Airplane):
                mesh = vehicle_model.draw(backend="pyvista", show=False)
                mesh.rotate_y(
                    180, inplace=True
                )  # Rotate from geometry axes to body axes.
            elif isinstance(
                vehicle_model, str
            ):  # Interpret the string as a filepath to a .stl or similar
                try:
                    mesh = pv.read(filename=vehicle_model)
                except Exception:
                    raise ValueError("Could not parse `vehicle_model`!")
            else:
                raise TypeError(
                    "`vehicle_model` should be an Airplane or PolyData object, or a str filepath to a mesh file."
                )
            if not isinstance(mesh, pv.DataSet):  # Such as a file with several meshes
                raise ValueError("`vehicle_model` must be a single mesh.")

            x_e = np.array(self.x_e)
            y_e = np.array(self.y_e)
            z_e = np.array(self.z_e)
            if np.length(x_e) == 1:
                x_e = x_e * np.ones(len(self))
            if np.length(y_e) == 1:
                y_e = y_e * np.ones(len(self))
            if np.length(z_e) == 1:
                z_e = z_e * np.ones(len(self))

            vehicle_bounds = np.array(mesh.bounds).reshape((3, 2))

            # trajectory_size = np.max(np.diff(trajectory_bounds, axis=1))  # Max dimension
            # vehicle_size = np.max(np.diff(vehicle_bounds, axis=1))  # Max dimension

            if scale_vehicle_model is None:  # Compute an auto-scaling factor
                if len(self) == 1:
                    scale_vehicle_model = 1
                else:
                    path_length = np.sum(
                        (np.diff(x_e) ** 2 + np.diff(y_e) ** 2 + np.diff(z_e) ** 2)
                        ** 0.5
                    )
                    vehicle_length = np.diff(vehicle_bounds[0, :]).item()
                    scale_vehicle_model = float(
                        0.5 * path_length / vehicle_length / n_vehicles_to_draw
                    )

            ### Initialize the plotter
            if plotter is None:
                plotter = pv.Plotter()

            if set_sky_background:
                plotter.set_background(
                    color="#FFFFFF",
                    top="#A5B8D7",
                )

            # Set the window title
            title = "ASB Dynamics"
            addenda = []
            if scale_vehicle_model != 1:
                addenda.append(f"Vehicle drawn at {scale_vehicle_model:.2g}x scale")
            addenda.append(f"{self.__class__.__name__} Engine")
            if len(addenda) != 0:
                title = title + f" ({'; '.join(addenda)})"
            plotter.title = title

            # Draw axes and grid
            if draw_global_axes:
                plotter.add_axes()
            if draw_global_grid:
                plotter.show_grid(color="gray")

            ### Set up interpolators for dynamics instances
            from scipy import interpolate

            def make_interpolator(v):
                values = v * np.ones(len(self))
                if len(self) == 1:
                    # A spline can't be fit through a single point; return a constant function instead.
                    return lambda i: values[0]
                return interpolate.InterpolatedUnivariateSpline(
                    x=np.arange(len(self)),
                    y=values,
                    k=int(
                        np.clip(len(self) - 1, 1, 3)
                    ),  # Spline degree must be < number of points
                    check_finite=True,
                )

            state_interpolators = {
                k: make_interpolator(v) for k, v in self.state.items()
            }
            control_interpolators = {
                k: make_interpolator(v) for k, v in self.control_variables.items()
            }

            ### Draw the vehicle
            for i in np.linspace(0, len(self) - 1, n_vehicles_to_draw):
                dyn = self.get_new_instance_with_state(
                    {k: float(v(i)) for k, v in state_interpolators.items()}
                )
                for k, v in control_interpolators.items():
                    setattr(dyn, k, float(v(i)))

                # The body axes, in Earth axes, as the columns of a rotation matrix
                rot = np.array(
                    [
                        dyn.convert_axes(*axis, from_axes="body", to_axes="earth")
                        for axis in np.eye(3)
                    ]
                ).T

                x_cg_b, y_cg_b, z_cg_b = dyn.convert_axes(
                    dyn.mass_props.x_cg,  # TODO fix this and make this per-point
                    dyn.mass_props.y_cg,
                    dyn.mass_props.z_cg,
                    from_axes=cg_axes,
                    to_axes="body",
                )

                this_vehicle = copy.deepcopy(mesh)
                this_vehicle.translate(
                    [
                        -np.mean(x_cg_b),
                        -np.mean(y_cg_b),
                        -np.mean(z_cg_b),
                    ],
                    inplace=True,
                )
                this_vehicle.points *= scale_vehicle_model
                this_vehicle.points = this_vehicle.points @ rot.T
                this_vehicle.translate(
                    [
                        dyn.x_e,
                        dyn.y_e,
                        dyn.z_e,
                    ],
                    inplace=True,
                )
                plotter.add_mesh(
                    this_vehicle,
                    color=(
                        p.adjust_lightness(p.palettes["categorical"][0], 1.3)
                        if vehicle_color is None
                        else vehicle_color
                    ),
                    opacity=vehicle_opacity,
                    specular=0.5,
                    specular_power=15,
                )
                if draw_axes:
                    axes_scale = 0.5 * np.max(
                        np.diff(np.array(this_vehicle.bounds).reshape((3, -1)), axis=1)
                    )
                    origin = np.array(
                        [
                            dyn.x_e,
                            dyn.y_e,
                            dyn.z_e,
                        ]
                    )
                    for i, c in enumerate(["r", "g", "b"]):
                        plotter.add_mesh(
                            pv.Spline(
                                np.array([origin, origin + rot[:, i] * axes_scale])
                            ),
                            color=c,
                            line_width=2.5,
                            opacity=0.5,
                        )

            ### Draw the trajectory line
            path = np.stack(
                [
                    x_e,
                    y_e,
                    z_e,
                ],
                axis=1,
            )

            if len(self) > 1:
                if draw_trajectory_line:
                    polyline = pv.Spline(path)
                    plotter.add_mesh(
                        polyline,
                        color=(
                            p.adjust_lightness(p.palettes["categorical"][0], 1.3)
                            if trajectory_line_color is None
                            else trajectory_line_color
                        ),
                        line_width=3,
                    )

                if draw_wingtip_ribbon:
                    wingtips = [
                        path
                        + np.stack(
                            [
                                component * np.ones(len(self))
                                for component in self.convert_axes(
                                    0,
                                    scale_vehicle_model * y,
                                    0,
                                    from_axes="body",
                                    to_axes="earth",
                                )
                            ],
                            axis=1,
                        )
                        for y in vehicle_bounds[1]
                    ]
                    for points in wingtips:
                        plotter.add_mesh(pv.Spline(points), color="pink")

                    grid = pv.StructuredGrid()
                    grid.points = np.concatenate(wingtips, axis=0)
                    grid.dimensions = len(self), 2, 1

                    plotter.add_mesh(
                        grid,
                        color="pink",
                        opacity=0.5,
                    )

                if draw_altitude_drape:
                    ### Drape
                    grid = pv.StructuredGrid()
                    grid.points = np.concatenate(
                        [path, path * np.array([[1, 1, 0]])], axis=0
                    )
                    grid.dimensions = len(path), 2, 1

                    plotter.add_mesh(
                        grid,
                        color="black",
                        opacity=0.5,
                    )

                if draw_ground_plane:
                    ### Plane
                    grid = pv.StructuredGrid()
                    xlim = (x_e.min(), x_e.max())
                    ylim = (y_e.min(), y_e.max())

                    grid.points = np.array(
                        [
                            [xlim[0], ylim[0], 0],
                            [xlim[1], ylim[0], 0],
                            [xlim[0], ylim[1], 0],
                            [xlim[1], ylim[1], 0],
                        ]
                    )
                    grid.dimensions = 2, 2, 1
                    plotter.add_mesh(grid, color="darkkhaki", opacity=0.5)

            ### Finalize the plotter
            plotter.camera.up = (0, 0, -1)
            plotter.camera.Azimuth(90)
            plotter.camera.Elevation(60)
            if show:
                plotter.show()
            return plotter

        else:
            raise NotImplementedError("Only the pyvista backend is implemented so far.")

    @property
    def altitude(self):
        """
        Return the altitude [m], equal to `-z_e` (since Earth axes are NED: North-East-Down).
        """
        return -self.z_e

    @property
    def translational_kinetic_energy(self) -> float:
        """
        Compute the kinetic energy [J] from translational motion.

        KE = 0.5 * m * v^2

        Returns
        -------
        float
            Kinetic energy [J]
        """
        return 0.5 * self.mass_props.mass * self.speed**2

    @property
    def rotational_kinetic_energy(self) -> float:
        """
        Compute the kinetic energy [J] from rotational motion.

        A point mass has no rotational degrees of freedom, so this is always zero. (Rigid-body
        dynamics classes override this with an inertia-based formula.)

        Returns
        -------
        float
            Kinetic energy [J]
        """
        return 0.0

    @property
    def kinetic_energy(self):
        """
        Compute the kinetic energy [J] from translational and rotational motion.

        KE = 0.5 * m * v^2 + 0.5 * I * w^2

        Returns
        -------
        float
            Kinetic energy [J]
        """
        return self.translational_kinetic_energy + self.rotational_kinetic_energy

    @property
    def potential_energy(self, g: float = 9.81):
        """
        Compute the potential energy [J] from gravity.

        PE = mgh

        The gravitational acceleration is fixed at g = 9.81 m/s^2; because this is a property, it
        cannot be overridden by the caller. For a different value of `g`, compute
        `dyn.mass_props.mass * g * dyn.altitude` directly.

        Returns
        -------
        float
            Potential energy [J]
        """
        return self.mass_props.mass * g * self.altitude
