import matplotlib.pyplot as plt
import aerosandbox.numpy as np
from aerosandbox.common import ImplicitAnalysis
from aerosandbox.optimization.opti import Opti
from aerosandbox.library.aerodynamics.unsteady import (
    wagners_function,
    kussners_function,
    calculate_reduced_time,
    top_hat_gust,
)


class TransverseGustPitchControl(ImplicitAnalysis):
    """
    Calculate the optimal pitching maneuver through a specified transverse gust.

    An implicit analysis with the goal of minimizing the deviation from a specified lift
    coefficient. It utilizes differentiable Duhamel superposition integrals for Kussner's gust
    model and Wagner's pitching model, as well as any additional lift from the added mass. The
    result, `optimal_pitching_profile_rad`, and `angles_of_attack` are in radians.

    Parameters
    ----------
    reduced_time : np.ndarray
        Reduced time, equal to the number of semichords travelled. See the function
        `calculate_reduced_time` in the unsteady aero library. The steps can be uneven.
    gust_profile : np.ndarray
        An array that specifies the gust velocity at each reduced time.
    velocity : float
        The velocity of the aircraft.
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("timesteps",)
    # What `calculate_transients()` keeps for later queries: not part of the model
    _results = (
        "added_mass_lift", "gust_lift", "optimal_lift_history", "optimal_pitching_profile_deg",
        "optimal_pitching_profile_rad", "pitching_lift",
    )  # fmt: skip
    _private_data = ("_added_mass_lift", "_gust_lift", "_pitching_lift")  # What files hold; see `AeroSandboxObject`

    @ImplicitAnalysis.initialize
    def __init__(
        self, reduced_time: np.ndarray, gust_profile: np.ndarray, velocity: float, *, opti: Opti | None = None
    ):
        if np.ndim(velocity) != 0:
            raise ValueError(
                "`TransverseGustPitchControl` finds one maneuver, at one speed: `velocity` must be a number, not an array "
                f"of shape {np.shape(velocity)}. For several, make one for each."
            )
        self.reduced_time = reduced_time
        self.gust_profile = gust_profile
        self.timesteps = len(reduced_time)
        self.velocity = velocity

        self._setup_unknowns()
        self._enforce_governing_equations()

    def _setup_unknowns(self):
        with self.opti._adding_design():  # Controls, which the objective chooses and no equation determines
            self.angles_of_attack = self.opti.variable(init_guess=0, shape=self.timesteps)

    def _enforce_governing_equations(self):
        s = self.reduced_time
        ds = s[1:] - s[:-1]

        def superpose(indicial_function, history):
            """Superpose the lift responses to the steps in `history` (Duhamel's integral)."""
            steps = history[1:] - history[:-1]
            responses = np.tril(
                indicial_function(s[:-1].reshape(-1, 1) - s[:-1].reshape(1, -1)), -1
            )  # Response at time i to the step after time j; zero unless j < i.
            return history[0] * indicial_function(s[:-1]) + responses @ steps

        # Calculate unsteady lift due to pitching
        self._pitching_lift = (
            2 * np.pi * superpose(wagners_function, self.angles_of_attack)
        )

        # Calculate unsteady lift due to transverse gust
        self._gust_lift = (
            2 * np.pi / self.velocity * superpose(kussners_function, self.gust_profile)
        )

        # Calculate unsteady lift due to added mass; see `added_mass_due_to_pitching()` in the
        # unsteady aero library.
        da_ds = (self.angles_of_attack[1:] - self.angles_of_attack[:-1]) / ds
        self._added_mass_lift = np.pi * np.cos(self.angles_of_attack[:-1]) ** 2 * da_ds

        self.lift_coefficients = (
            self._pitching_lift + self._gust_lift + self._added_mass_lift
        )

        # Integral of lift to be minimized
        lift_squared_integral = np.sum(self.lift_coefficients**2)

        # Constraints and objective to minimize
        with self.opti._adding_design():
            self.opti.subject_to(self.angles_of_attack[0] == 0)
        self.opti.minimize(lift_squared_integral)

    def calculate_transients(self):
        """
        Compute and store the transient lift histories of the optimized pitching maneuver.

        Populates the `optimal_pitching_profile_rad`, `optimal_pitching_profile_deg`,
        `optimal_lift_history`, `pitching_lift`, `gust_lift`, and `added_mass_lift` attributes.
        """
        self.optimal_pitching_profile_rad = self.opti.value(self.angles_of_attack)
        self.optimal_pitching_profile_deg = np.rad2deg(
            self.optimal_pitching_profile_rad
        )
        self.optimal_lift_history = self.opti.value(self.lift_coefficients)
        self.pitching_lift = self.opti.value(self._pitching_lift)
        self.gust_lift = self._gust_lift
        self.added_mass_lift = self.opti.value(self._added_mass_lift)


if __name__ == "__main__":
    N = 100  # Number of discrete spatial points
    time = np.linspace(0, 10, N)  # Time in seconds
    wing_velocity = 2  # Velocity of wing/aircraft in m/s
    chord = 2
    reduced_time = calculate_reduced_time(time, wing_velocity, chord)
    profile = np.array([top_hat_gust(s) for s in reduced_time])
    optimal = TransverseGustPitchControl(reduced_time, profile, wing_velocity)

    print("Calculating Transients...")
    optimal.calculate_transients()

    fig, ax1 = plt.subplots(dpi=300)
    ax2 = ax1.twinx()
    ax1.plot(
        reduced_time[:-1], optimal.optimal_lift_history, label="Total Lift", lw=2, c="k"
    )
    ax1.plot(reduced_time[:-1], optimal.gust_lift, label="Gust Lift", lw=2)
    ax1.plot(reduced_time[:-1], optimal.pitching_lift, label="Pitching Lift", lw=2)
    ax1.plot(reduced_time[:-1], optimal.added_mass_lift, label="Added Mass Lift", lw=2)
    ax2.plot(
        reduced_time,
        optimal.optimal_pitching_profile_deg,
        label="Angle of attack",
        lw=2,
        ls="--",
    )

    ax2.set_ylim((-40, 40))
    ax1.legend(loc="lower left")
    ax2.legend(loc="lower right")
    ax1.set_xlabel("Reduced time")
    ax1.set_ylabel(r"$C_\ell$")
    ax2.set_ylabel("Angle of attack, degrees")
    plt.title("Optimal Pitch Maneuver Through Top-Hat Gust")
    plt.show()
