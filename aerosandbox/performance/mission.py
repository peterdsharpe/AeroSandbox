from collections.abc import Callable
from typing import Any

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.atmosphere import Atmosphere
from aerosandbox.common import AeroSandboxObject, _map_tensors, _stack, _unflatten
from aerosandbox.numpy._dispatch import _precision
from aerosandbox.numpy.typing import Array, Vectorizable
from aerosandbox.performance.operating_point import OperatingPoint

_g = 9.81  # m/s^2


class Mission(AeroSandboxObject):
    """
    A flight in segments: how much fuel or battery it takes, how long, and how far an airplane goes.

    Add the segments in the order in which they are flown, with `climb()`, `cruise()`, `descend()`,
    and `loiter()`. Then, `run()` flies them, and `payload_range()` gives the payload-range diagram.

    You bring the drag and the engine, as functions. Each takes an `asb.OperatingPoint` that contains
    arrays (one element for each point along a segment), and an array of forces. So any analysis of
    AeroSandbox fits, as well as a fitted polar or a constant lift-to-drag ratio.

    Everything also works inside an `asb.Opti` problem: speeds, altitudes, distances, masses, and
    whatever your functions use (e.g., the wing area) can be optimization variables.

    The flight is quasi-steady: the lift equals the weight, and the thrust along the flight path
    equals the drag, plus what it takes to climb and to accelerate. This is accurate for flight paths
    that are not steep: at 10 degrees, the drag due to lift is 3% too high. Not included: wind, turns,
    taxi, takeoff, and landing.

    If two segments have different speeds, the airplane jumps from one to the other, at no cost. An
    optimizer that is free to choose the speeds will exploit this, for free kinetic energy. To count
    the energy, let the airplane accelerate or slow down in a climb or descent, with a tuple of the speeds
    at its start and its end: `equivalent_airspeed=(90, 145)`.

    Examples
    --------
    How much fuel does a Boeing 737-800 need for a trip of 1,500 nautical miles, with 15 tonnes of payload, and
    with reserves for a diversion (with a cruise of 200 nautical miles) and 30 minutes of holding?

    >>> import aerosandbox as asb
    >>> import aerosandbox.numpy as np
    >>> import aerosandbox.tools.units as u
    >>> from aerosandbox.library.propulsion_turbofan import turbofan_performance
    >>> def drag(op_point, lift):  # Parabolic polar; wing area of 124.6 m^2
    ...     qS = op_point.dynamic_pressure() * 124.6
    ...     return qS * (0.019 + 0.042 * (lift / qS) ** 2)
    >>> def engine(op_point, throttle=1):  # One of the two
    ...     return turbofan_performance(op_point, 117e3, bypass_ratio=5.1, throttle=throttle)
    >>> def thrust_available(op_point):
    ...     return 2 * engine(op_point)["thrust_available"]
    >>> def fuel_flow(op_point, thrust):
    ...     return 2 * engine(op_point, thrust / thrust_available(op_point))["fuel_flow"]
    >>> airliner = dict(drag=drag, fuel_flow=fuel_flow, thrust_available=thrust_available)
    >>>
    >>> trip = asb.Mission(**airliner)
    >>> trip.climb(altitude=9000, equivalent_airspeed=(90, 145))
    >>> trip.climb(altitude=35000 * u.foot, mach=0.78)
    >>> trip.cruise(mach=0.78)
    >>> trip.descend(altitude=0, equivalent_airspeed=(130, 80))
    >>>
    >>> reserves = asb.Mission(**airliner)
    >>> reserves.climb(altitude=6000, equivalent_airspeed=130)
    >>> reserves.cruise(distance=200 * u.naut_mile, equivalent_airspeed=130)
    >>> reserves.descend(altitude=450, equivalent_airspeed=120)
    >>> reserves.loiter(time=30 * u.minute, equivalent_airspeed=110)

    Both are flown backward from the mass at the end, so the takeoff mass follows:

    >>> landing_mass = reserves.run(mass_final=41412 + 15000)["mass_initial"]
    >>> flight = trip.run(mass_final=landing_mass, distance=1500 * u.naut_mile)
    >>> print(f"{flight['fuel']:.0f} kg, {flight['time'] / u.hour:.2f} hours")
    8062 kg, 3.58 hours

    How far does it go with full tanks, which hold 20,897 kg?

    >>> flight = trip.run(mass_initial=41412 + 15000 + 20897, mass_final=landing_mass)
    >>> print(f"{flight['distance'] / u.naut_mile:.0f} nautical miles")
    3301 nautical miles

    This is a rough model: its polar has no wave drag, and its engine no losses from the installation. With
    it, `payload_range()` gives ranges that are 7 to 14% longer than in Boeing's payload-range diagram.
    The results are as accurate as the drag and the engine that you give.

    How long can an electric airplane stay up, with 20 kWh?

    >>> trainer = asb.Mission(
    ...     drag=lambda op_point, lift: lift / 15,
    ...     electric_power=lambda op_point, thrust: thrust * op_point.velocity / 0.7,
    ... )
    >>> trainer.climb(altitude=300, climb_rate=3, velocity=35)
    >>> trainer.loiter(velocity=33)
    >>> flight = trainer.run(mass_initial=600, energy=20e3 * u.watt_hour)
    >>> print(f"{flight['time'] / u.minute:.0f} minutes")
    62 minutes
    """

    def __init__(
        self,
        drag: Callable[[OperatingPoint, Array], Vectorizable],
        fuel_flow: Callable[[OperatingPoint, Array], Vectorizable] | None = None,
        electric_power: Callable[[OperatingPoint, Array], Vectorizable]
        | None = None,
        thrust_available: Callable[[OperatingPoint], Vectorizable] | None = None,
        altitude: float = 0.0,
    ):
        """
        Start a mission without segments.

        Parameters
        ----------
        drag : Callable
            The drag of the airplane [N], as a function `drag(op_point, lift)` of the operating point
            and the lift [N]. The angle of attack in `op_point` is not set.

            From a constant lift-to-drag ratio of 17:

            >>> drag = lambda op_point, lift: lift / 17

            From the polar of any aerodynamics analysis, here at the Reynolds and Mach number of
            the cruise:

            >>> cruise = asb.OperatingPoint(velocity=20, alpha_deg=np.linspace(-2, 8, 11))
            >>> aero = asb.AeroBuildup(airplane, cruise).run()
            >>> polar = np.polyfit(aero["CL"], aero["CD"], 4)
            >>> def drag(op_point, lift):
            >>>     qS = op_point.dynamic_pressure() * airplane.s_ref
            >>>     CL = lift / qS
            >>>     return qS * np.polyval(polar, CL)

            From `asb.Trim`, which runs `asb.AeroBuildup` (or another analysis) at each point. This
            also works if the airplane has optimization variables; then, give it `opti=opti`:

            >>> drag = lambda op_point, lift: asb.Trim(
            >>>     airplane, op_point, asb.MassProperties(mass=lift / 9.81), controls=[]
            >>> ).thrust

        fuel_flow : Callable | None
            The fuel flow of all engines together [kg/s], as a function `fuel_flow(op_point, thrust)`
            of the operating point and the total thrust [N]. It is zero if not given.
        electric_power : Callable | None
            The power from the battery [W], as a function `electric_power(op_point, thrust)`. It is
            zero if not given. Give both functions for a hybrid.
        thrust_available : Callable | None
            The highest total thrust [N], as a function `thrust_available(op_point)`. Climbs without
            a `climb_rate` use it, so scale it down if your engines climb at less than full thrust.

            If a segment needs more than this, `run()` raises an error. Inside an `asb.Opti` problem,
            it cannot; there, add a constraint: `opti.subject_to(history["thrust"] <=
            history["thrust_available"])`.
        altitude : float
            The altitude at which the mission begins [m].
        """
        self.drag = drag
        self.fuel_flow = fuel_flow
        self.electric_power = electric_power
        self.thrust_available = thrust_available
        self.altitude = altitude
        self.segments: list[dict[str, Any]] = []

        if fuel_flow is None and electric_power is None:
            raise ValueError(
                "Give `fuel_flow` or `electric_power` (or both, for a hybrid)."
            )

    def _add_segment(self, segment: dict[str, Any]) -> None:
        self.segments.append(_map_tensors(np.adopt, segment))

    def climb(
        self,
        altitude: float,
        climb_rate: float | tuple[float, float] | None = None,
        velocity: float | tuple[float, float] | None = None,
        mach: float | tuple[float, float] | None = None,
        equivalent_airspeed: float | tuple[float, float] | None = None,
    ) -> None:
        """
        Add a climb from the current altitude.

        Give exactly one of the three speeds. It and the climb rate can also be a tuple of the values
        at the start and at the end; between them, they are linear in altitude.

        Parameters
        ----------
        altitude : float
            The altitude at the end of the climb [m].
        climb_rate : float | tuple[float, float] | None
            The climb rate [m/s]. By default, the airplane climbs with all of the mission's
            `thrust_available`.
        velocity : float | tuple[float, float] | None
            The true airspeed [m/s].
        mach : float | tuple[float, float] | None
            The Mach number [-].
        equivalent_airspeed : float | tuple[float, float] | None
            The equivalent airspeed [m/s].
        """
        if climb_rate is None and self.thrust_available is None:
            raise ValueError(
                "Give a `climb_rate`, or give the `Mission` a function `thrust_available` to climb with that."
            )
        self._add_segment(
            {
                "type": "climb",
                "altitude": altitude,
                "vertical_speed": climb_rate,
                **_get_speed(velocity, mach, equivalent_airspeed),
            }
        )

    def descend(
        self,
        altitude: float,
        descent_rate: float | tuple[float, float] | None = None,
        velocity: float | tuple[float, float] | None = None,
        mach: float | tuple[float, float] | None = None,
        equivalent_airspeed: float | tuple[float, float] | None = None,
    ) -> None:
        """
        Add a descent from the current altitude.

        Give exactly one of the three speeds. It and the descent rate can also be a tuple of the
        values at the start and at the end; between them, they are linear in altitude.

        Parameters
        ----------
        altitude : float
            The altitude at the end of the descent [m].
        descent_rate : float | tuple[float, float] | None
            The descent rate, as a positive number [m/s]. If this is steeper than a glide, the thrust
            is zero, and airbrakes make the rest of the drag. By default, the airplane glides: the
            thrust is zero. The engines still take `fuel_flow(op_point, 0)`.
        velocity : float | tuple[float, float] | None
            The true airspeed [m/s].
        mach : float | tuple[float, float] | None
            The Mach number [-].
        equivalent_airspeed : float | tuple[float, float] | None
            The equivalent airspeed [m/s].
        """
        if descent_rate is not None:
            if isinstance(descent_rate, (tuple, list)):
                start, end = descent_rate
                descent_rate = (-start, -end)
            else:
                descent_rate = -descent_rate

        self._add_segment(
            {
                "type": "descend",
                "altitude": altitude,
                "vertical_speed": descent_rate,
                **_get_speed(velocity, mach, equivalent_airspeed),
            }
        )

    def cruise(
        self,
        distance: float | None = None,
        velocity: float | None = None,
        mach: float | None = None,
        equivalent_airspeed: float | None = None,
    ) -> None:
        """
        Add a cruise at the current altitude. Give exactly one of the three speeds.

        Parameters
        ----------
        distance : float | None
            The distance [m]. If not given, it follows from what you give to `run()`: the masses at
            both ends, the energy, or the distance of the whole mission. One segment of a mission can
            be left open like this.
        velocity : float | None
            The true airspeed [m/s].
        mach : float | None
            The Mach number [-].
        equivalent_airspeed : float | None
            The equivalent airspeed [m/s].
        """
        self._add_segment(
            {
                "type": "cruise",
                "distance": distance,
                **_get_speed(velocity, mach, equivalent_airspeed, constant=True),
            }
        )

    def loiter(
        self,
        time: float | None = None,
        velocity: float | None = None,
        mach: float | None = None,
        equivalent_airspeed: float | None = None,
    ) -> None:
        """
        Add a loiter (holding) at the current altitude. Give exactly one of the three speeds.

        It does not count toward the distance.

        Parameters
        ----------
        time : float | None
            The duration [s]. If not given, it follows from what you give to `run()`: the masses at
            both ends, or the energy. One segment of a mission can be left open like this.
        velocity : float | None
            The true airspeed [m/s].
        mach : float | None
            The Mach number [-].
        equivalent_airspeed : float | None
            The equivalent airspeed [m/s].
        """
        self._add_segment(
            {
                "type": "loiter",
                "time": time,
                **_get_speed(velocity, mach, equivalent_airspeed, constant=True),
            }
        )

    def run(
        self,
        mass_initial: float | None = None,
        mass_final: float | None = None,
        energy: float | None = None,
        distance: float | None = None,
        points_per_segment: int = 21,
    ) -> dict[str, Any]:
        """
        Fly the mission. Arrays, such as several masses, or speeds of a segment, are a batch of missions: each result
        has the shape of the batch, followed by its own axes, as the points of "history". They are flown one at a time.

        Give the mass at one end:

        * `mass_initial`, to fly forward from the takeoff.
        * `mass_final`, to fly backward from the landing. This answers "how much fuel does this
          flight need?" without a guess of the takeoff mass.

        If a cruise has no distance, or a loiter no time, also give one of these, which it follows from:

        * The mass at the other end. The difference of the two is the fuel.
        * The `energy`, for airplanes with batteries only.
        * The `distance` of the whole mission, for a cruise.

        Method: at each point along a segment, the forces and the flows follow from the mass there.
        Their integral (parabolas through groups of three points) gives the logarithm of the mass,
        and this is repeated until it converges, which takes few repetitions, as the mass matters
        little. Inside an `asb.Opti` problem, there are always 6; if a segment burns 30% of the
        mass, the error is then below 0.0001% of the mass. In climbs that end close to the ceiling, at
        less than about 0.5 m/s, this error and that of the integral are larger; use more points there.

        With numbers, this raises an error if the airplane cannot fly the mission. Inside an `asb.Opti`
        problem, it cannot, and the results of an impossible mission can look normal. There, constrain
        what could go wrong, in the results: the thrust (see `asb.Mission`), the climb rate in climbs
        without a given one (positive), and the time of a segment that has no distance or time (positive).

        With a `distance`, the length of the cruise is corrected until it fits, as the length of the
        climb depends on the mass. Inside an `asb.Opti` problem, this takes 5 times the run time. It is
        faster to make the distance of the cruise a variable, and to constrain the total distance.

        For jets with a constant fuel consumption and lift-to-drag ratio, this gives Breguet's range
        equation exactly.

        Parameters
        ----------
        mass_initial : float | None
            The mass of the airplane at the start of the mission [kg].
        mass_final : float | None
            The mass of the airplane at the end of the mission [kg].
        energy : float | None
            The energy that the mission takes from the battery [J].
        distance : float | None
            The distance of the whole mission [m].
        points_per_segment : int
            The number of points along each segment. Must be odd.

        Returns
        -------
        dict[str, Any]
            A dictionary with the following keys:

            - "fuel": The fuel burned [kg].

            - "energy": The energy from the battery [J].

            - "time": The duration [s].

            - "distance": The distance over ground [m].

            - "mass_initial" and "mass_final": The mass at the start and at the end [kg].

            - "segments": A list with a dictionary for each segment, with all of the keys above, and
              its "type": "climb", "cruise", "descend", or "loiter".

            - "history": A dictionary of arrays over all points of the flight. Where two segments
              meet, there are two points. The keys are "time" [s], "distance" [m], "altitude" [m],
              "velocity" [m/s], "climb_rate" [m/s], "mass" [kg], "drag" [N] (without airbrakes),
              "thrust" [N], "fuel_flow" [kg/s], "electric_power" [W], and "op_point" (an
              `asb.OperatingPoint`). With `thrust_available`, it has a key "thrust_available" [N] too.
        """
        mass_initial, mass_final = np.adopt(mass_initial), np.adopt(mass_final)
        energy, distance = np.adopt(energy), np.adopt(distance)

        ### Arrays, of the inputs here or of the segments, are a batch of missions: one at a time
        given = (mass_initial, mass_final, energy, distance, self.altitude)
        values = [v for v in given if v is not None] + [
            x for segment in self.segments for value in segment.values() if not isinstance(value, str) and value is not None
            for x in (value if isinstance(value, (tuple, list)) else [value])
        ]
        batch = onp.broadcast_shapes(*(np.shape(v) for v in values))
        if batch:
            n = int(onp.prod(batch))

            def element(value, i):  # The i-th mission's value
                if value is None or isinstance(value, str):
                    return value
                if isinstance(value, (tuple, list)):
                    return type(value)(element(v, i) for v in value)
                return np.reshape(np.broadcast_to(value, batch), -1)[i]

            each = []
            for i in range(n):
                mission = self.copy()
                mission.altitude = element(self.altitude, i)
                mission.segments = [{k: element(v, i) for k, v in segment.items()} for segment in self.segments]
                each.append(mission.run(*(element(v, i) for v in given[:4]), points_per_segment=points_per_segment))
            return _unflatten(_stack(each), n, batch)

        ### Check that the inputs fit the segments
        if len(self.segments) == 0:
            raise ValueError(
                "This mission has no segments. Add some, e.g., with `mission.cruise()`."
            )

        open_segments = [
            i for i, segment in enumerate(self.segments) if _is_open(segment)
        ]
        if len(open_segments) == 0:
            situation = "All segments have a distance or time"
            allowed = [{"mass_initial"}, {"mass_final"}]
        elif len(open_segments) == 1:
            open_type = self.segments[open_segments[0]]["type"]
            situation = f"One {open_type} has no distance or time"
            if self.fuel_flow is not None:
                allowed = [{"mass_initial", "mass_final"}]
            else:
                allowed = [{"mass_initial", "energy"}, {"mass_final", "energy"}]
            if open_type == "cruise":
                allowed += [{"mass_initial", "distance"}, {"mass_final", "distance"}]
        else:
            raise ValueError(
                "Only one segment can be without a distance or time, since only one can follow from the rest."
            )

        inputs = {
            "mass_initial": mass_initial,
            "mass_final": mass_final,
            "energy": energy,
            "distance": distance,
        }
        given = {key for key, value in inputs.items() if value is not None}
        if given not in allowed:
            options = " or ".join(
                "(" + ", ".join(key for key in inputs if key in option) + ")"
                for option in allowed
            )
            raise ValueError(
                f"{situation}, so `run()` needs {options}; you gave ({', '.join(sorted(given))})."
            )

        ### With a given distance, correct the length of the cruise until it fits
        if distance is not None:
            mission = self.copy()
            # Start with the cruise that gives the lighter airplane, so that no pass needs more thrust than the
            # flight itself: the longest if we fly forward, the shortest if we fly backward from the final mass.
            cruise = distance if mass_final is None else 0 * distance
            has_converged = False
            for iteration in range(100):
                mission.segments = [
                    {**segment, "distance": cruise} if _is_open(segment) else segment
                    for segment in self.segments
                ]
                result = mission.run(
                    mass_initial, mass_final, points_per_segment=points_per_segment
                )
                excess = result["distance"] - distance
                if np.is_symbolic(excess):
                    if iteration == 4:
                        return result
                elif abs(excess) <= max(1e-8, 10 * _precision(excess)) * distance:  # (Also in single precision)
                    if has_converged or np.is_number(excess):
                        return result
                    has_converged = True  # Derivatives need one pass more
                cruise = cruise - excess
                if not np.is_symbolic(cruise) and cruise < 0:
                    raise ValueError(
                        f"The other segments are {-cruise:.4g} m longer than the distance of the mission."
                    )
            raise RuntimeError("The length of the cruise did not converge.")

        ### Fly the segments: forward from the start and backward from the end, up to the open one.
        starts = [self.altitude]
        for segment in self.segments:
            starts.append(segment.get("altitude", starts[-1]))

        histories: list[dict[str, Any]] = [{} for _ in self.segments]

        if len(open_segments) == 1:
            i_open = open_segments[0]
            if mass_initial is None:
                mass_initial = mass_final
            if mass_final is None:
                mass_final = mass_initial
        else:
            i_open = len(self.segments) if mass_initial is not None else -1

        mass = mass_initial
        for i in range(i_open):
            histories[i] = self._fly_segment(
                self.segments[i], starts[i], points_per_segment, mass_start=mass
            )
            mass = histories[i]["mass"][-1]
        mass_start = mass

        mass = mass_final
        for i in reversed(range(i_open + 1, len(self.segments))):
            histories[i] = self._fly_segment(
                self.segments[i], starts[i], points_per_segment, mass_end=mass
            )
            mass = histories[i]["mass"][0]
        mass_end = mass

        if len(open_segments) == 1:
            if energy is not None:
                for history in histories:
                    if history:
                        energy = energy - history["energy"][-1]

            if not np.is_symbolic([mass_start, mass_end, energy]):
                if mass_start < mass_end:
                    raise ValueError(
                        f"The other segments need {mass_end - mass_start:.4g} kg more fuel than there is."
                    )
                if energy is not None and energy < 0:
                    raise ValueError(
                        f"The other segments need {-energy:.4g} J more energy than there is."
                    )

            histories[i_open] = self._fly_segment(
                self.segments[i_open],
                starts[i_open],
                points_per_segment,
                mass_start=mass_start,
                mass_end=mass_end,
                energy=energy,
            )

        ### Collect the results
        segments = [
            {
                "type": segment["type"],
                "fuel": history["mass"][0] - history["mass"][-1],
                "energy": history["energy"][-1],
                "time": history["time"][-1],
                "distance": history["distance"][-1],
                "mass_initial": history["mass"][0],
                "mass_final": history["mass"][-1],
            }
            for segment, history in zip(self.segments, histories)
        ]

        totals = {
            key: sum(segment[key] for segment in segments)
            for key in ["fuel", "energy", "time", "distance"]
        }

        for key in ["time", "distance", "energy"]:  # Count from the start of the flight
            start = 0.0
            for segment, history in zip(segments, histories):
                history[key] = start + history[key]
                start = start + segment[key]

        history = {
            key: np.concatenate([history[key] for history in histories])
            for key in histories[0]
        }
        history["op_point"] = OperatingPoint(
            atmosphere=Atmosphere(altitude=history["altitude"]),
            velocity=history["velocity"],
        )

        return {
            **totals,
            "mass_initial": segments[0]["mass_initial"],
            "mass_final": segments[-1]["mass_final"],
            "segments": segments,
            "history": history,
        }

    def payload_range(
        self,
        mass_empty: float,
        payload_max: float,
        fuel_max: float,
        mass_takeoff_max: float,
        reserves: "Mission | None" = None,
    ) -> dict[str, np.ndarray]:
        """
        Compute the payload-range diagram: how far the airplane goes with each payload.

        This is for airplanes that burn fuel. One cruise of this mission must be without a distance; the
        range follows from it. The range is the distance of the whole mission.

        The diagram has three corners:

        1. The maximum payload, with fuel up to the maximum takeoff mass.
        2. Full tanks, with payload up to the maximum takeoff mass.
        3. Full tanks, without payload (the ferry range).

        Parameters
        ----------
        mass_empty : float
            The operating empty mass, i.e., without payload and fuel [kg].
        payload_max : float
            The maximum payload [kg].
        fuel_max : float
            The fuel that fits into the tanks, including the reserves [kg].
        mass_takeoff_max : float
            The maximum takeoff mass [kg].
        reserves : Mission | None
            What the airplane must still be able to fly after this mission, such as a diversion and a
            loiter. It takes off again with the landing mass of this mission, and ends with empty
            tanks. By default, there are no reserves.

        Returns
        -------
        dict[str, np.ndarray]
            A dictionary of arrays, along the diagram from the maximum payload to none:

            - "range": The range [m].

            - "payload": The payload [kg].

            - "fuel": The fuel at takeoff, including the reserves [kg].

            - "mass_takeoff": The takeoff mass [kg].

            They have 11 elements each; the corners are elements 0, 5, and 10.

        Examples
        --------
        With `trip` and `reserves` from the docstring of `asb.Mission`:

        >>> diagram = trip.payload_range(
        ...     mass_empty=41412,
        ...     payload_max=21318,
        ...     fuel_max=20897,
        ...     mass_takeoff_max=79015,
        ...     reserves=reserves,
        ... )
        >>> plt.plot(diagram["range"] / 1000, diagram["payload"])
        """
        open_types = [s["type"] for s in self.segments if _is_open(s)]
        if self.fuel_flow is None or open_types != ["cruise"]:
            raise ValueError(
                "`payload_range()` needs a mission with a `fuel_flow`, and with one cruise without a distance."
            )

        payload_full_tanks = np.fmin(
            np.fmax(mass_takeoff_max - mass_empty - fuel_max, 0), payload_max
        )
        fraction = np.linspace(0, 1, 6)
        payload = np.concatenate(
            [
                payload_max + (payload_full_tanks - payload_max) * fraction,
                payload_full_tanks * (1 - fraction[1:]),
            ]
        )
        mass_takeoff = np.fmin(mass_empty + payload + fuel_max, mass_takeoff_max)

        ranges = []
        for i in range(np.length(payload)):
            mass_landing = mass_empty + payload[i]
            if reserves is not None:
                mass_landing = reserves.run(mass_final=mass_landing)["mass_initial"]
            flight = self.run(mass_initial=mass_takeoff[i], mass_final=mass_landing)
            ranges.append(flight["distance"])

        return {
            "range": np.array(ranges),
            "payload": payload,
            "fuel": mass_takeoff - mass_empty - payload,
            "mass_takeoff": mass_takeoff,
        }

    def _fly_segment(
        self,
        segment: dict[str, Any],
        altitude_start: float,
        n_points: int,
        mass_start: float | None = None,
        mass_end: float | None = None,
        energy: float | None = None,
    ) -> dict[str, Any]:
        """
        Fly one segment, from the mass at its start or its end.

        An open segment (a cruise without distance, or a loiter without time) needs both masses, and
        also the `energy` if there is no fuel.

        Returns the history of this segment, with keys as for `run()`, and "energy" [J]. Time,
        distance, and energy count from the start of the segment.
        """
        changes_altitude = segment["type"] in ["climb", "descend"]
        s = np.linspace(0, 1, n_points)  # Fraction of the segment

        def integrate(derivative):
            """Integrate over `s`, up to each point."""
            intervals = np.integrate_discrete_intervals(
                derivative, method="hermite_simpson"
            )
            return np.concatenate([np.zeros(1), np.cumsum(intervals) / (n_points - 1)])

        ### Get the points along the segment
        altitude_change = segment.get("altitude", altitude_start) - altitude_start
        altitude = altitude_start + altitude_change * s

        def get_velocity(altitude):
            speed = segment["speed"]
            if changes_altitude and isinstance(speed, (tuple, list)):
                speed = _interpolate(
                    speed, (altitude - altitude_start) / altitude_change
                )
            atmosphere = Atmosphere(altitude=altitude)
            if segment["speed_type"] == "mach":
                return speed * atmosphere.speed_of_sound()
            if segment["speed_type"] == "equivalent_airspeed":
                return (
                    speed
                    * (Atmosphere(altitude=0).density() / atmosphere.density()) ** 0.5
                )
            return speed * np.ones(n_points)

        velocity = get_velocity(altitude)
        op_point = OperatingPoint(
            atmosphere=Atmosphere(altitude=altitude), velocity=velocity
        )

        path = {"altitude": altitude, "velocity": velocity}
        if self.thrust_available is not None:
            thrust = np.adopt(self.thrust_available(op_point))
            path["thrust_available"] = thrust * np.ones(n_points)

        if changes_altitude:
            # Change in potential and kinetic energy, relative to that in potential energy
            energy_factor = (
                1 + (get_velocity(altitude + 1) ** 2 - get_velocity(altitude - 1) ** 2)
                / (4 * _g)
            )  # fmt: skip

        def fly(mass):
            """Get the forces and flows at each point, from the mass there."""
            weight = mass * _g
            state = {
                "mass": mass,
                "drag": np.adopt(self.drag(op_point, weight)) * np.ones(n_points),
            }

            climb_gradient = np.zeros(n_points)  # Sine of the flight path angle
            if changes_altitude and segment["vertical_speed"] is None:
                if segment["type"] == "climb":
                    thrust = path["thrust_available"]
                else:
                    thrust = 0 * state["drag"]
                climb_gradient = (thrust - state["drag"]) / (weight * energy_factor)
            else:
                thrust = state["drag"]
                if changes_altitude:
                    climb_gradient = (
                        _interpolate(segment["vertical_speed"], s) / velocity
                    )
                    thrust = np.fmax(
                        thrust + weight * climb_gradient * energy_factor, 0
                    )

            state["thrust"] = thrust
            state["climb_rate"] = velocity * climb_gradient
            state["ground_speed"] = velocity * (1 - climb_gradient**2) ** 0.5
            for key, function in [
                ("fuel_flow", self.fuel_flow),
                ("electric_power", self.electric_power),
            ]:
                state[key] = np.zeros(n_points)
                if function is not None:
                    flow = np.adopt(function(op_point, thrust))
                    state[key] = flow * np.ones(n_points)

            return state

        def get_duration(state):
            """Get the time per unit of `s`, at each point."""
            if changes_altitude:
                return altitude_change / state["climb_rate"]
            if segment["type"] == "cruise":
                return segment["distance"] / velocity
            return segment["time"] * np.ones(n_points)

        ### Fly it
        if _is_open(segment) and self.fuel_flow is not None:
            assert mass_start is not None and mass_end is not None  # Given for an open segment
            # Equal steps in the logarithm of the mass
            log_mass_change = np.log(mass_end / mass_start)
            state = fly(mass_start * np.exp(log_mass_change * s))
            duration = -log_mass_change * state["mass"] / state["fuel_flow"]
        elif _is_open(segment):
            assert mass_start is not None and energy is not None  # Given for an open segment without fuel
            state = fly(mass_start * np.ones(n_points))
            duration = energy / state["electric_power"]
        else:
            mass_known = mass_start if mass_start is not None else mass_end
            assert mass_known is not None  # One of the two is given
            log_mass = np.zeros(n_points)  # Relative to `mass_known`
            for iteration in range(100):
                state = fly(mass_known * np.exp(log_mass))
                duration = get_duration(state)
                if self.fuel_flow is None:
                    break

                log_mass_old = log_mass
                log_mass = integrate(-state["fuel_flow"] / state["mass"] * duration)
                if mass_start is None:
                    log_mass = log_mass - log_mass[-1]

                if np.is_symbolic(log_mass):
                    if iteration == 5:
                        break
                    continue

                change = np.max(np.abs(log_mass - log_mass_old))
                if change < 1e-9:
                    break
                if iteration == 99 or not np.isfinite(change):
                    # Look for a reason at the known mass
                    _check_segment(
                        segment, {**path, **fly(mass_known * np.ones(n_points))}
                    )
                    raise ValueError(
                        f"In the segment '{segment['type']}', the mass did not converge. Does the airplane burn more "
                        "than its mass, or climb too close to its ceiling? Or do your functions return NaN?"
                    )
            state["mass"] = mass_known * np.exp(log_mass)

        history = {
            "time": integrate(duration),
            "distance": integrate(state.pop("ground_speed") * duration),
            "energy": integrate(state["electric_power"] * duration),
            **path,
            **state,
        }
        if segment["type"] == "loiter":
            history["distance"] = np.zeros(n_points)
        _check_segment(segment, history)
        return history


def _get_speed(velocity, mach, equivalent_airspeed, constant=False) -> dict[str, Any]:
    """Get the one speed that is given, and its type."""
    speeds = {
        "velocity": velocity,
        "mach": mach,
        "equivalent_airspeed": equivalent_airspeed,
    }
    given = {key: value for key, value in speeds.items() if value is not None}
    if len(given) != 1:
        raise ValueError(
            "Give exactly one of `velocity`, `mach`, and `equivalent_airspeed`; "
            f"you gave {len(given)}."
        )
    ((speed_type, speed),) = given.items()
    if constant and isinstance(speed, (tuple, list)):
        raise ValueError(
            f"`{speed_type}` must be one number here; the speed can only change in a climb or a descent."
        )
    return {"speed_type": speed_type, "speed": speed}


def _is_open(segment: dict[str, Any]) -> bool:
    """Whether the segment is a cruise without a distance, or a loiter without a time."""
    return segment.get("distance", segment.get("time", 0)) is None


def _interpolate(value, fraction) -> Vectorizable:
    """Interpolate linearly between the values at the start and at the end, if `value` is a tuple."""
    if isinstance(value, (tuple, list)):
        start, end = value
        return start + (end - start) * fraction
    return value


def _check_segment(segment: dict[str, Any], history: dict[str, Any]) -> None:
    """Raise an error if the airplane cannot fly this segment. (Unknown for optimization variables.)"""
    if np.is_symbolic(history):
        return

    name = f"the segment '{segment['type']}'"

    def describe(i):
        return (
            f"at an altitude of {history['altitude'][i]:.0f} m and a velocity of {history['velocity'][i]:.1f} m/s, "
            f"with a mass of {history['mass'][i]:.5g} kg and a drag of {history['drag'][i]:.4g} N"
        )

    if segment["type"] in ["climb", "descend"]:
        sign = 1 if segment["type"] == "climb" else -1
        if not sign * (history["altitude"][-1] - history["altitude"][0]) > 0:
            raise ValueError(
                f"In {name}, the altitude goes from {history['altitude'][0]:.0f} m to {history['altitude'][-1]:.0f} m."
            )
        wrong = ~(sign * history["climb_rate"] > 0)
        if np.any(wrong):
            i = np.argmax(wrong)
            raise ValueError(
                f"In {name}, the climb rate is {history['climb_rate'][i]:.3g} m/s {describe(i)}, "
                f"and a thrust of {history['thrust'][i]:.4g} N."
            )

    if "time" in history and history["time"][-1] < 0:
        raise ValueError(f"In {name}, the distance or time is negative.")

    if "thrust_available" in history:
        excess = history["thrust"] - history["thrust_available"]
        if np.any(excess > 1e-6 * history["thrust"]):
            i = np.argmax(excess)
            raise ValueError(
                f"In {name}, the airplane needs a thrust of {history['thrust'][i]:.4g} N, but has only "
                f"{history['thrust_available'][i]:.4g} N {describe(i)}."
            )

    for key, values in history.items():
        if not np.all(np.isfinite(values)):
            i = np.argmax(~np.isfinite(values))
            raise ValueError(
                f"In {name}, the {key.replace('_', ' ')} is {values[i]} {describe(i)}."
            )
