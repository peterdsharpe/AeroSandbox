import copy
from itertools import pairwise, product

from aerosandbox import ExplicitAnalysis
from aerosandbox.common import _Default, _runs_on_batches
from aerosandbox.atmosphere import Atmosphere
from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry import Airplane, ControlSurface, Wing, Fuselage
from aerosandbox.geometry.common import (
    fraction_between,
    nonzero,
    square_root,
)
from aerosandbox.performance import OperatingPoint
import aerosandbox.library.aerodynamics as aero
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Array, Scalar
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
    critical_mach,
    jorgensen_eta,
    fuselage_base_drag_coefficient,
    fuselage_form_factor,
    munk_apparent_mass_factor,
)
from aerosandbox.geometry.airfoil.airfoil import _as_vectors
from aerosandbox.library.aerodynamics import transonic
import aerosandbox.library.aerodynamics as aerolib
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.softmax_scalefree import (
    softmax_scalefree,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import (
    WingStrips,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D._results import (
    _ComponentLoads,
    as_vectors,
    get_loads,
)
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _prepares_airplane,
    _StabilityDerivatives,
)
from dataclasses import dataclass, field
from collections.abc import Callable, Sequence
from typing import Literal, cast


def _take_control_surfaces(control_surfaces: list[ControlSurface], indices):
    """Select from control surfaces whose deflections and hinge points are arrays, with one value for each analysis."""
    return [
        ControlSurface(
            deflection_deg=surf.deflection_deg[indices],
            hinge_point=surf.hinge_point[indices],
            trailing_edge=surf.trailing_edge,
        )
        for surf in control_surfaces
    ]


def _analyze_airfoils(
    airfoils: _AirfoilStack,
    indices: np.ndarray,
    alpha_deg: np.ndarray,
    Re: np.ndarray,
    mach: np.ndarray,
    control_surfaces: list[ControlSurface],
    model_size: str,
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    Analyze many airfoils with NeuralFoil, each at its own operating point. `indices` selects them from the stack.
    `kwargs` are other arguments of `Airfoil.get_aero_from_neuralfoil()`, the same for all.

    NeuralFoil needs about 10 kB for each analysis, most of it for outputs that are not used here. So for NumPy arrays,
    this takes blocks of analyses that fit into the cache of a processor. CasADi gets one block, for a small graph.
    """
    n = len(indices)
    is_symbolic = np.is_symbolic(
        [
            alpha_deg,
            Re,
            mach,
            airfoils._normalize_to_kulfan_airfoil(),
            airfoils._normalize_to_kulfan_airfoil()["airfoil"].kulfan_parameters,
            [surf.__dict__ for surf in control_surfaces],
            kwargs,
        ]
    )
    block_size = n if is_symbolic else 2000
    if airfoils._own_aerodynamics:
        # An airfoil's own method needs all operating points in one call. All airfoils have the same number of these.
        n_points = np.sum(indices == indices[0])
        block_size = int(np.ceil(block_size / n_points)) * n_points

    results = []
    for start in range(0, n, block_size):
        block = slice(start, start + block_size)
        aero = airfoils.take(indices[block]).get_aero_from_neuralfoil(
            alpha_deg=alpha_deg[block],
            Re=Re[block],
            mach=mach[block],
            control_surfaces=_take_control_surfaces(control_surfaces, block),
            model_size=model_size,
            **kwargs,
        )
        keys = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")
        results.append({key: aero[key] for key in keys})

    return {key: np.concatenate([r[key] for r in results]) for key in results[0]}


def _lowest_confidence(confidences: list[Scalar | Array]) -> Scalar | Array:
    """
    Return a smooth minimum of the confidences of the strips [-]: never above the lowest one, and at most 0.01 below.

    This is `-s * ln(sum_i exp(-c_i / s))`, with `s = 0.01 / ln(N)` for N strips, of which there are at least two.
    Unlike a minimum, it has no kink where another strip becomes the lowest, so an optimization can constrain it: a
    lower limit on it is one on each strip, too. The 0.01 is the 1% relative softness of `softmax_scalefree`, on the
    range of the confidence from 0 to 1.
    """
    return np.softmin(*confidences, softness=0.01 / np.log(len(confidences)))


def _stack_vector(vector) -> np.ndarray:
    """Turn an [x, y, z] list into an array of shape (n, 3). Each component is a number, or has n values."""
    return np.stack(np.broadcast_arrays(*[np.reshape(x, -1) for x in vector]), axis=1)


def _evaluate_once(atmosphere: Atmosphere) -> Atmosphere:
    """Return an atmosphere that already knows what an analysis asks it for many times."""
    atmosphere = atmosphere.copy()
    for name in ("density", "dynamic_viscosity", "speed_of_sound"):
        value = getattr(atmosphere, name)()
        setattr(atmosphere, name, lambda value=value: value)
    return atmosphere


def _onset_flow(
    speed: Scalar | Array, direction: Sequence, added: Sequence
) -> tuple[Array, list]:
    """
    Return the speed [m/s] and the direction (x, y, z, in geometry axes) of the wind that meets a point: the freestream, of
    `speed` along `direction`, plus the `added` velocity of `added_velocity` there [m/s].

    The speed is a sum of squares, along the freestream and across it, which can't round below zero where the field
    cancels the freestream. The added number keeps it smooth where the air stands still, as in a hover in a slipstream.
    With a field of zero, these are `speed` and `direction`, bit for bit above 1e-7 m/s, as the square root of a square
    is exact.
    """
    along = sum(np.multiply(a, d) for a, d in zip(added, direction))
    across = [np.add(a, -np.multiply(along, d)) for a, d in zip(added, direction)]
    onset_speed = np.sqrt((speed + along) ** 2 + sum(x**2 for x in across) + 1e-30)
    return onset_speed, [
        np.multiply(d, speed / onset_speed) + a / onset_speed
        for d, a in zip(direction, added)
    ]


def _sum_induced_drag(
    D: list,
    sectional_loads: list,
    drag_direction_g,
    speed: Scalar | Array | None = None,
    added_velocities: Array | None = None,
) -> tuple:
    """
    Return the induced drag of a component, given for each section, and its force and moment in geometry axes.

    With `added_velocities`, the added velocity at each section, of shape (n, 3) [m/s], each section's drag is along the
    wind that it meets: the freestream, of `speed` along `drag_direction_g`, plus the added velocity. This adds the
    changes of the directions, so that a field of zero changes nothing, bit for bit.
    """
    D = np.stack(D)
    xyz = [np.stack([xyz[..., i] for _, xyz in sectional_loads]) for i in range(3)]
    arms = [np.sum(D * x, axis=0) for x in xyz]
    D_total = np.sum(D, axis=0)
    F_g = [D_total * x for x in drag_direction_g]
    M_g = np.cross(arms, drag_direction_g, manual=True)
    if added_velocities is not None:
        shape = (-1,) + (1,) * (np.ndim(D) - 1)  # Sections, and then operating points
        _, directions = _onset_flow(
            speed,
            drag_direction_g,
            [np.reshape(added_velocities[:, i], shape) for i in range(3)],
        )
        changes = [np.add(x, -d) for x, d in zip(directions, drag_direction_g)]
        F_g = [f + np.sum(D * x, axis=0) for f, x in zip(F_g, changes)]
        M_g = [
            m + np.sum(D * x, axis=0)
            for m, x in zip(M_g, np.cross(xyz, changes, manual=True))
        ]
    return D_total, F_g, M_g


class AeroBuildup(_StabilityDerivatives, ExplicitAnalysis):
    """
    A fast estimate of the aerodynamic forces and moments on a whole airplane, built up from its parts, with friction.

    It works at any angle of attack and sideslip, takes arrays of operating points, and can be used inside an
    optimization.

    What it includes:

    - Wings: lift, profile drag, wave drag and pitching moment of each section, from the airfoil's aerodynamics
      (NeuralFoil) at the local flow angle, Reynolds number and Mach number, corrected for the finite span. Control
      surfaces, sweep, dihedral (including V-tails), and roll, pitch and yaw rates. In rotation, each section's force
      gets omega . C / |u| along its local flow u, C being its pitching moment: a section in steady rotation gives the
      air no power through its moment (F . u = omega . C, by the Kirchhoff-Lamb theorem, Lamb's Hydrodynamics ch. VI;
      in thin-airfoil theory a drag of (q c / U) Cm). Without it, turns and loops would get power that no flow pays
      for. 'D_profile' includes this drag, so in rotation it can be negative.
    - Induced drag: of each wing, and of the wings on each other, from the flow in the Trefftz plane.
    - The flow that wings induce on each other, such as the downwash of the wing on the tail.
    - Fuselages: lift and moments from slender-body theory with viscous crossflow; friction, base and wave drag. A
      fuselage also acts as an end plate for a fin that starts or ends on its surface.

    What it leaves out:

    - The distribution of lift within each section of a wing (between two cross-sections), so each wing should have a few
      sections if it has twist, taper or partial-span control surfaces.
    - The effect of the spanwise lift distribution on a wing's own induced drag, which follows from the wing's total
      lift and the span efficiency of a wing with straight edges and no twist, of the same aspect ratio, taper ratio
      (tip chord over root chord) and sweep (`e_theo` of Nita and Scholz). So it misses twist, and the shape of the
      chords between root and tip. Eight degrees of washout add about 20% to the induced drag at a lift coefficient of
      0.4. An elliptical wing of aspect ratio 11, with a tip chord of 3% of the root chord, has a span efficiency of
      1.00 in `VortexLatticeMethod`, where `AeroBuildup` gives 0.84. An optimized glider wing whose chords narrow from
      32 cm at the root to under 2 cm near the tip and widen again, with 6.6 degrees of washout, has 0.62, where
      `AeroBuildup` gives 0.94. To choose the twist or the chords along the span, use `LiftingLine` or
      `VortexLatticeMethod`.
    - The lift that a control surface causes beyond its own span. This makes the pitching moment of flaps and elevons on
      swept wings inaccurate: for a flying wing with 24 degrees of sweep, 5 degrees of the inner flaps change `Cm` by
      0.036, instead of 0.015 in AVL. To trim flying wings, use `VortexLatticeMethod(include_profile_drag=True)`.
    - The influence of fuselages on symmetric wings, of wings on fuselages, and of the tailplane as an end plate for the
      fin. For airplanes with a fuselage, `Cnb` is therefore too low, by 38% to 73% for the four airplanes that we
      checked.
    - A good estimate for wings that leave a gap at the fuselage. Their static margins can be off by 10% of the chord or
      more. Draw wings through the fuselage, to the plane of symmetry.
    - A good estimate for wings that fold back over themselves, such as a C-wing or a box wing, if they are drawn as one
      `Wing`. Their lift is 20% to 35% too high, and a ring gets 30% too little induced drag. It is better to draw the
      part that folds back as a separate `Wing`.
    - The roll due to sideslip of an unswept wing without dihedral, and the lift due to pitch rate of a wing alone.
    - Propulsors, ground effect, and interference drag. Slipstreams and gusts can be given as `added_velocity`.

    `VortexLatticeMethod`, `LiftingLine` and `AVL` solve for the distribution of lift.

    Examples
    --------
    >>> import aerosandbox as asb
    >>> wing = asb.Wing(
    ...     symmetric=True,
    ...     xsecs=[
    ...         asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")),
    ...         asb.WingXSec(xyz_le=[0.05, 1, 0.1], chord=0.1, airfoil=asb.Airfoil("sd7037")),
    ...     ],
    ... )
    >>> analysis = asb.AeroBuildup(  # This sets up the analysis, but doesn't execute calculation
    ...     airplane=asb.Airplane(wings=[wing], xyz_ref=[0.05, 0, 0]),
    ...     op_point=asb.OperatingPoint(velocity=10, alpha_deg=5),
    ... )
    >>> aero = analysis.run()  # This executes the actual aero analysis.
    >>> lift_to_drag = aero["L"] / aero["D"]
    >>> # Same, but also gets stability derivatives:
    >>> aero = analysis.run_with_stability_derivatives()
    >>> neutral_point = aero["x_np"]  # [m]
    """

    _takes_batches_of_geometry = True

    # The geometry of the wings, if it is already known. Only set for the copies that compute the stability derivatives.
    _wing_strips: WingStrips | None = None

    # The transition of NeuralFoil, for analyses that were saved before AeroSandbox 5.0, which do not have these
    n_crit = 9.0
    xtr_upper = 1.0
    xtr_lower = 1.0
    added_velocity = None

    default_analysis_specific_options = {
        Fuselage: dict(
            E_wave_drag=2.5,  # Wave drag efficiency factor
            # Defined by Raymer, "Aircraft Design: A Conceptual Approach", 2nd Ed. Chap. 12.5.9 "Supersonic Parasite Drag".
            # Notated there as "E_WD".
            #
            # Various recommendations:
            #   * For a perfect Sears-Haack body, 1.0
            #   * For a clean aircraft with smooth volume distribution (e.g., BWB), 1.2
            #   * For a "more typical supersonic...", 1.8 - 2.2
            #   * For a "poor supersonic design", 2.5 - 3.0
            #   * The F-15 has E_WD = 2.9.
            nose_fineness_ratio=3,  # Fineness ratio (length / diameter) of the nose section of the fuselage.
            # Impacts wave drag calculations, among other things.
        ),
    }

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: np.ndarray | list[float] | None = None,
        model_size: Literal["xsmall", "small", "medium", "large", "xlarge"] = "xsmall",
        include_wave_drag: bool = True,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        *,
        added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        """
        Initialize a new AeroBuildup analysis as an object.

        Note: to run the analysis, you need to first instantiate the object, then call the .run()
        method.

        Parameters
        ----------
        airplane : Airplane
            The airplane to analyze.
        op_point : OperatingPoint
            The operating point to analyze at. Note that this can be vectorized (i.e., attributes
            of the OperatingPoint object can be arrays, in which case AeroBuildup analysis will be
            vectorized).
        xyz_ref : np.ndarray | list[float] | None
            The reference point for the aerodynamic forces and moments. This is the point about
            which the moments are taken, and the point at which the forces are applied. Defaults
            to `airplane.xyz_ref`, which is the origin unless you set it.
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics: "xsmall", "small",
            "medium", "large", or "xlarge". Larger models are slower and closer to XFoil. This
            matters most at Reynolds numbers below about 200,000, where "medium" or larger is the
            better choice: at 50,000, the RMS difference from XFoil is 0.05 in the lift coefficient
            of an airfoil with "xsmall", 0.02 with "small" and 0.014 with "medium". In an
            optimization, "small" takes about 1.5 times as long as "xsmall", and "medium" 3 to 4
            times. Static margins with larger models follow XFoil's nonlinear lift of thin tails
            there, so they can be farther from those of AVL.
        include_wave_drag : bool
            Whether to include wave drag in the analysis. Defaults to True.
        n_crit : Scalar
            The e^N criterion of transition of the boundary layer on the wings, for NeuralFoil; fuselages do not use
            it. 9 is the default of XFoil and NeuralFoil. XFoil's manual suggests 12-14 for a sailplane, 9 for an
            average wind tunnel, and 4-8 for a dirty one. Lower values give earlier transition. This adds drag,
            except at low Reynolds numbers, where it can shorten laminar separation bubbles. Fitted to measured
            transition, smooth unswept wings above a Reynolds number of 1 million give about 7 to 8.5 on this scale; see
            `Airfoil.get_aero_from_neuralfoil()`.
        xtr_upper : Scalar
            Where transition is forced on the upper surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        xtr_lower : Scalar
            Where transition is forced on the lower surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
            An airfoil with its own `get_aero_from_neuralfoil()` receives `n_crit`, `xtr_upper` and `xtr_lower`
            only where they differ from NeuralFoil's defaults, so that methods that set their own trip keep working.
        added_velocity : Callable[[np.ndarray], np.ndarray] | None
            The velocity of the air relative to the airplane in addition to the freestream and the rotation, such as
            in the slipstream of a propeller (see `asb.PropellerSlipstream`), in a gust, or in the wake of another
            airplane: a function that takes points, an array of shape (..., 3) in geometry axes [m], and returns the
            added velocity there, in the same shape, in geometry axes [m/s]. (The freestream at a small angle of
            attack is about [velocity, 0, 0]; an upwash has a positive z.) It is the same for all operating points of a
            batch. Each strip of a wing meets it at its aerodynamic center, as it meets the rotation of `op_point`
            there: its angle of attack, sideslip and dynamic pressure follow, and its Reynolds number and Mach number
            follow the wind that it meets without the rotation, as before. Its induced drag is along that wind, too. A
            fuselage meets the mean of the field along its axis. So a uniform field gives the same loads as the same
            change of the freestream. The rotation acts like the field
            `lambda points: -np.cross([-p, q, -r], points - xyz_ref)` in the angles and the speed of each strip, but
            not in its Reynolds number, Mach number and induced drag, nor in the drag on its moment, which only a rotation
            of the airplane gives. The wakes, which give the downwash on the other
            wings, keep their geometry, and the coefficients, the wind axes and `D_profile` are those of `op_point`.
            The stability derivatives hold the field fixed. Each strip meets the field on its own: the lift that it adds
            to a strip does not spread to the strips beside it, as in `VortexLatticeMethod` and `LiftingLine`, and the
            downwash pairs each strip with its mirror image on the other side. Fields that change slowly along the span,
            such as gusts and wide wakes, give changes of lift close to those of `LiftingLine`. But for a propeller's
            slipstream, the results are rough: it raises the lift of a wing by a quarter to a half of what
            `VortexLatticeMethod` gives, its swirl can give the wing up to about ten times the thrust (a negative drag)
            that `VortexLatticeMethod` gives, which an optimizer would use, and the rolling moment can have the wrong
            sign. For slipstreams, use `VortexLatticeMethod` or `LiftingLine`. With a field, both sides of the
            airplane are analyzed, as it need not be symmetric, so the airfoils of the wings cost twice as much in
            symmetric flight. The derivatives are exact,
            also by the variables of an `Opti` and the tensors of PyTorch or JAX that the function contains; write it
            with the functions of `aerosandbox.numpy`, such as `np.add()` and `np.multiply()`, since arrays of NumPy
            and tensors don't mix in `+` and `*`. By default, there is none.
        """
        super().__init__()

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.added_velocity = added_velocity
        self.model_size = model_size
        self.include_wave_drag = include_wave_drag
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

    def __repr__(self):
        return (
            self.__class__.__name__
            + "(\n\t"
            + "\n\t".join(
                [
                    f"airplane={self.airplane}",
                    f"op_point={self.op_point}",
                    f"xyz_ref={self.xyz_ref}",
                ]
            )
            + "\n)"
        )

    @dataclass(
        eq=False
    )  # Uses the `__eq__()` of AeroSandboxObject, which can compare arrays
    class AeroComponentResults(_ComponentLoads, AeroSandboxObject):
        """
        Hold the aerodynamic forces and moments computed on a single airplane component.
        """

        s_ref: float  # Reference area [m^2]
        c_ref: float  # Reference chord [m]
        b_ref: float  # Reference span [m]
        op_point: OperatingPoint
        F_g: np.ndarray  # The force in geometry axes [N], of shape (..., 3)
        M_g: (
            np.ndarray
        )  # The moment about `xyz_ref` in geometry axes [Nm], of shape (..., 3)
        span_effective: float
        # The effective span of the component's Trefftz-plane wake, used for induced drag calculations. For symmetric
        # wings, this is the span of the flat wing with the same induced drag at the same vertical force. [m]
        oswalds_efficiency: float  # The inviscid part of Oswald's efficiency factor [-]
        sectional_loads: list[tuple[np.ndarray, np.ndarray]]
        # The force of each strip [N], and its point of application relative to `xyz_ref` [m], in geometry axes, each of
        # shape (..., 3). A wing
        # has two strips per section, inner and outer, each on the right side and then on the left side if it is symmetric.
        # If it is given from tip to tip without a cross-section in the middle, its middle section counts as two.
        sectional_circulations: list = field(default_factory=list)
        # For wings, the bound circulation of each strip [m^2/s], in the same order
        sectional_alphas_zero_lift_deg: list = field(default_factory=list)
        # For wings, the zero-lift angle of attack of the airfoil of each strip [deg], in the same order
        D_wave: float | np.ndarray = 0.0  # The wave drag [N], which `D` includes
        analysis_confidence: float | np.ndarray = 1.0
        # For wings, the lowest confidence of NeuralFoil in any of the airfoil analyses [-], as a smooth minimum over the
        # strips: never above the lowest strip's, and at most 0.01 below it. A lower limit on it in an optimization is one
        # on every strip; constraining `sectional_analysis_confidences` instead is exact.
        sectional_analysis_confidences: list = field(default_factory=list)
        # For wings, the confidence of NeuralFoil in the analysis of each strip's airfoil [-], in the order of
        # `sectional_loads`
        sectional_D_induced: list = field(default_factory=list)
        # For wings, the induced drag of each strip [N], in the order of `sectional_loads`. This includes the drag due to
        # the wakes of the other wings of the airplane.
        _added_velocities: np.ndarray | None = None
        # With `added_velocity`, its value at each strip [m/s], in the order of `sectional_loads`, of shape (n, 3); for a
        # fuselage, its mean along the axis. The induced drag of each is along the freestream plus this.

        def __repr__(self):
            F_w = self.F_w
            M_b = self.M_b
            return (
                self.__class__.__name__
                + "(\n\t"
                + "\n\t".join(
                    [
                        f"L={-F_w[..., 2]},",
                        f"Y={F_w[..., 1]},",
                        f"D={-F_w[..., 0]},",
                        f"l_b={M_b[..., 0]},",
                        f"m_b={M_b[..., 1]},",
                        f"n_b={M_b[..., 2]},",
                        f"span_effective={self.span_effective}, oswalds_efficiency={self.oswalds_efficiency},",
                    ]
                )
                + "\n)"
            )

    @_runs_on_batches()
    @_prepares_airplane
    def run(
        self,
    ) -> dict[str, float | np.ndarray | list[float | np.ndarray]]:
        """
        Compute the aerodynamic forces and moments on the airplane.

        Returns
        -------
        dict[str, float | np.ndarray | list[float | np.ndarray]]
            A dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes
            - 'D_profile', the drag [N] except for the induced drag: friction, pressure and wave drag, and in
              rotation the drag on the sections' moments (see above), which can make it negative
            - 'D_induced', the induced drag [N]
            - 'D_wave', the wave drag of wings and fuselages [N], which 'D_profile' includes
            - 'analysis_confidence', the lowest confidence [-] that NeuralFoil has in the analysis of any
              airfoil on the airplane, from 0 to 1. If it is low, a part of the airplane is probably
              stalled, or outside of the range that NeuralFoil was trained on. It is a smooth minimum over
              the strips of all wings: never above the lowest strip's confidence, and at most 0.01 below it,
              so a lower limit on it in an optimization is one on every strip. Constraining the confidence of
              each strip is exact: `wing_aero_components[i].sectional_analysis_confidences`.
            - 'wing_aero_components' and 'fuselage_aero_components', lists with the forces and
              moments on each wing and fuselage

            Nondimensional values are nondimensionalized using reference values in the
            AeroBuildup.airplane object.

            Data types:

            - The "L", "Y", "D", "l_b", "m_b", "n_b", "CL", "CY", "CD", "Cl", "Cm", and "Cn"
              keys are:

                - floats if the OperatingPoint object is not vectorized (i.e., if all
                  attributes of OperatingPoint are floats, not arrays).

                - arrays if the OperatingPoint object is vectorized (i.e., if any attribute
                  of OperatingPoint is an array).

            - The "F_g", "F_b", "F_w", "M_g", "M_b", and "M_w" keys are always lists, which
              will contain either floats or arrays, again depending on whether the
              OperatingPoint object is vectorized or not.
        """

        ### Compute the forces on each component, with an atmosphere whose properties are known already
        analysis = copy.copy(self)
        analysis.op_point = copy.copy(self.op_point)
        analysis.op_point.atmosphere = _evaluate_once(self.op_point.atmosphere)
        wing_aero_components = analysis._wings_aerodynamics(
            self.airplane.wings, strips=self._wing_strips
        )
        fuselage_aero_components = [
            analysis.fuselage_aerodynamics(fuselage=fuse, include_induced_drag=False)
            for fuse in self.airplane.fuselages
        ]

        aero_components = wing_aero_components + fuselage_aero_components
        for component in aero_components:
            component.op_point = self.op_point

        ### Sum up the forces
        F_g_wings = [
            sum([comp.F_g[..., i] for comp in wing_aero_components]) for i in range(3)
        ]
        F_g_total = [
            sum([comp.F_g[..., i] for comp in fuselage_aero_components], F_g_wings[i])
            for i in range(3)
        ]
        M_g_total = [
            sum([comp.M_g[..., i] for comp in aero_components]) for i in range(3)
        ]

        ##### Add in the induced drag
        dynamic_pressure = analysis.op_point.dynamic_pressure()

        drag_direction_g = self.op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )
        D_profile = np.dot(F_g_total, drag_direction_g, manual=True)

        # The part of a force that is normal to the freestream
        def get_lift(F_g, direction=drag_direction_g):
            drag = np.dot(F_g, direction, manual=True)
            return [F_g[i] - drag * direction[i] for i in range(3)]

        # Of each section. For the wings, it includes the drag that they cause on each other.
        sectional_D_induced = [c.sectional_D_induced for c in wing_aero_components]
        # The fuselages add their lift to the wake with the largest span
        if len(fuselage_aero_components) > 0:
            wake = softmax_scalefree(
                np.array(
                    [
                        comp.span_effective**2 * comp.oswalds_efficiency
                        for comp in aero_components
                    ]
                )
            )

            def get_drag_per_lift_squared_and_lift(dynamic_pressure, direction):
                D_per_lift_squared = 1 / (nonzero(dynamic_pressure) * np.pi * wake)
                lift = [
                    total + wings
                    for total, wings in zip(
                        get_lift(F_g_total, direction), get_lift(F_g_wings, direction)
                    )
                ]
                return D_per_lift_squared, lift

            D_per_lift_squared, lift = get_drag_per_lift_squared_and_lift(
                dynamic_pressure, drag_direction_g
            )
            for component in fuselage_aero_components:
                added = component._added_velocities
                if added is not None:  # Of the wind that the fuselage meets
                    speed, direction = _onset_flow(
                        analysis.op_point.velocity,
                        drag_direction_g,
                        [added[0, i] for i in range(3)],
                    )
                    D_per_lift_squared, lift = get_drag_per_lift_squared_and_lift(
                        0.5 * analysis.op_point.atmosphere.density() * speed**2,
                        direction,
                    )
                sectional_D_induced.append(
                    [
                        np.dot(np.unstack(F_g, axis=-1), lift, manual=True)
                        * D_per_lift_squared
                        for F_g, _ in component.sectional_loads
                    ]
                )

        D_induced = 0
        for component, D in zip(aero_components, sectional_D_induced):
            D, F_g, M_g = _sum_induced_drag(
                D,
                component.sectional_loads,
                drag_direction_g,
                analysis.op_point.velocity,
                component._added_velocities,
            )
            D_induced = D_induced + D
            F_g_total = [a + b for a, b in zip(F_g_total, F_g)]
            M_g_total = [a + b for a, b in zip(M_g_total, M_g)]

        ##### Add the lowest confidence of any of the airfoil analyses, over the strips of all wings at once
        analysis_confidence = 1.0
        if len(wing_aero_components) > 0:
            analysis_confidence = _lowest_confidence(
                [
                    c
                    for comp in wing_aero_components
                    for c in comp.sectional_analysis_confidences
                ]
            )

        return get_loads(
            analysis.op_point,
            F_g_total,
            M_g_total,
            self.airplane,
            D_profile=D_profile,
            D_induced=D_induced,
            D_wave=sum([comp.D_wave for comp in aero_components]),
            analysis_confidence=analysis_confidence,
            wing_aero_components=wing_aero_components,
            fuselage_aero_components=fuselage_aero_components,
        )

    def _end_plate_factor_of_fuselages(self, wing: Wing) -> float | np.ndarray:
        """
        Compute the factor by which the fuselages raise the effective aspect ratio of a wing on one side, such as a fin.

        A fuselage acts on a fin as an end plate, and speeds up the crossflow around the fin's root. A fin with a height
        `s` above the axis of a cylinder with radius `R` lifts more than the same fin in isolation, by the factor::

            1 + 6 * (R / s) + (R / s)^2

        This is exact for slender shapes, where the lift is proportional to the aspect ratio. So, the factor is applied
        to the aspect ratio here, which gives a smaller gain for fins with larger aspect ratios. It follows from the
        apparent mass in crossflow of a circle (radius R) with a line that extends to s: the Joukowski transformation
        turns this into a plate with a length of `(s + R)^2 / s`, and the apparent mass of the circle is subtracted, as
        the lift of the fuselage itself is computed separately. For the method, see Bryson, "Stability Derivatives for a
        Slender Missile with Application to a Wing-Body-Vertical-Tail Configuration", J. Aeronautical Sciences, 1953; and
        Nielsen, "Missile Aerodynamics", 1960, Ch. 10.

        The root (the end that is closer to the axis of the fuselage, whichever cross-section comes first) belongs on the
        surface of the fuselage, since the factor applies to the part of the fin that is outside of the fuselage. A root
        that is drawn inside of the fuselage gives too much lift, here as in the rest of AeroBuildup. The effect fades out
        for a root that does not touch the fuselage, which includes one behind its tail. At a gap of one fuselage radius,
        it is gone.
        """
        points = wing._compute_points(0.5)
        ends = [points[0], points[-1]]

        factor = 1.0
        for fuselage, (root, tip) in product(
            self.airplane.fuselages, (ends, ends[::-1])
        ):
            # Interpolate the center (y, z) and the size of the fuselage at the root of the fin
            xsecs = fuselage._stack_xsecs()
            x, y, z = xsecs.xyz_c.T
            values = np.stack([y, z, xsecs.width, xsecs.height], axis=1)
            fractions = fraction_between(root[0], x[:-1], x[1:])
            y, z, width, height = values[0] + fractions @ (values[1:] - values[:-1])

            # The radius is the extent of the fuselage in the direction of the tip
            dy, dz = tip[1] - y, tip[2] - z
            tip_distance = square_root(dy**2 + dz**2)
            radius = square_root(
                (width / 2 * dy) ** 2 + (height / 2 * dz) ** 2
            ) / nonzero(tip_distance)

            # The gap has a part normal to the axis, and a part ahead of the nose or behind the tail
            root_distance = square_root((root[1] - y) ** 2 + (root[2] - z) ** 2)
            gap_squared = (
                np.maximum(root_distance - radius, 0) ** 2
                + np.maximum(x[0] - root[0], 0) ** 2
                + np.maximum(root[0] - x[-1], 0) ** 2
            )
            attachment = (1 - np.minimum(gap_squared / nonzero(radius) ** 2, 1)) ** 2
            ratio = np.minimum(radius / nonzero(tip_distance), 1)
            factor = factor + np.where(
                tip_distance > root_distance, attachment * (6 * ratio + ratio**2), 0
            )

        return factor

    def wing_aerodynamics(
        self,
        wing: Wing,
        include_induced_drag: bool = True,
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a wing in isolation.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        Parameters
        ----------
        wing : Wing
            A Wing object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the wing.
        """
        component = self._wings_aerodynamics([wing])[0]
        if include_induced_drag:
            drag_direction_g = self.op_point.convert_axes(
                -1, 0, 0, from_axes="wind", to_axes="geometry"
            )
            _, F_g, M_g = _sum_induced_drag(
                component.sectional_D_induced,
                component.sectional_loads,
                drag_direction_g,
                self.op_point.velocity,
                component._added_velocities,
            )
            component.F_g = component.F_g + as_vectors(F_g)
            component.M_g = component.M_g + as_vectors(M_g)
        return component

    def _get_wing_strips(self, wings: list[Wing]) -> WingStrips | None:
        """Compute the geometry that `_wings_aerodynamics()` needs."""
        if len(wings) == 0:
            return None
        return WingStrips(
            wings,
            end_plate_factors=[
                None if wing.symmetric else self._end_plate_factor_of_fuselages(wing)
                for wing in wings
            ],
        )

    def _wings_aerodynamics(
        self, wings: list[Wing], strips: WingStrips | None = None
    ) -> list[AeroComponentResults]:
        """
        Estimate the aerodynamic forces and moments on wings that influence each other, without the induced drag, which is
        given for each strip instead.

        This works on cases: one for each strip of the wings and each operating point, with all operating points of the
        first strip first. All of these are analyzed together, in one array, which keeps CasADi graphs small.
        """
        if len(wings) == 0:
            return []

        op_point = self.op_point
        if strips is None:
            strips = self._get_wing_strips(wings)
        strips = cast(WingStrips, strips)  # As there are wings
        density = op_point.atmosphere.density()
        mach = op_point.mach()
        Re_per_length = op_point.reynolds(1)
        velocity_g = op_point.convert_axes(  # Points backwards (with relative wind)
            x_from=-op_point._get_airspeed(wings),
            y_from=0,
            z_from=0,
            from_axes="wind",
            to_axes="geometry",
        )
        rotation_g = op_point.convert_axes(
            op_point.p, op_point.q, op_point.r, from_axes="body", to_axes="geometry"
        )
        dynamic_pressure = nonzero(op_point.dynamic_pressure())

        ##### Set up the cases
        deflections = [
            value
            for surfs in strips.control_surfaces
            for surf in surfs
            for value in (surf.deflection_deg, surf.hinge_point)
        ]
        n_deflections = max((np.length(x) for x in deflections), default=1)
        xyz_ref = [self.xyz_ref[i] for i in range(3)]
        inputs = [density, mach, *velocity_g, *rotation_g, *xyz_ref]
        _as_vectors(*inputs, *deflections)  # Checks that these are not grids
        n_points = max(n_deflections, *(np.length(x) for x in inputs))
        is_scalar = not any(np.ndim(x) > 0 for x in [*inputs, *deflections])
        # From here on, vectors are arrays, whose last axis is [x, y, z].
        velocity_g, rotation_g, xyz_ref = map(
            _stack_vector, (velocity_g, rotation_g, xyz_ref)
        )
        strip_of_case = np.repeat(np.arange(strips.n_strips), n_points)
        point_of_case = np.tile(np.arange(n_points), strips.n_strips)

        def of_strips(values):
            """Go from one value for each strip to one for each case."""
            return values[strip_of_case]

        def of_points(values):
            """Go from one value for each operating point to one for each case."""
            return values if np.length(values) == 1 else values[point_of_case]

        def dot(a, b):
            return np.sum(a * b, axis=1)

        def length(vectors):
            """Compute the lengths. The added number keeps the derivatives finite at zero, also in single precision."""
            return np.sqrt(dot(vectors, vectors) + 1e-30)

        def table(values):
            """Go from one value for each case to an array with a row for each operating point, and a column for each strip."""
            return np.reshape(
                values, (n_points, strips.n_strips, *np.shape(values)[1:]), order="F"
            )

        def influence(matrix, values):
            """Multiply the values of all strips at each operating point with a matrix."""
            return np.reshape(table(values) @ matrix.T, -1, order="F")

        def on_other_side(values):
            """Go from the values of all cases to those at the mirrored strips."""
            if strips.other_side is None:
                return values[mirrored_cases]
            return influence(strips.other_side, values)

        ##### Find the airfoil analyses that are needed. In symmetric flow, both sides of the airplane are the same.
        is_symmetric_point = np.ones(n_points, dtype=bool) & strips.is_symmetric
        for x in (op_point.beta_deg, op_point.p, op_point.r):
            is_symmetric_point = is_symmetric_point & (
                np.equal(x, 0) if np.is_number(x) else False
            )
        if self.added_velocity is not None:  # It may differ between the sides
            is_symmetric_point = np.zeros(n_points, dtype=bool)
        is_symmetric_case = is_symmetric_point[point_of_case]
        mirrored_cases = strips.mirror[strip_of_case] * n_points + point_of_case
        is_one_sided = mirrored_cases == np.arange(len(mirrored_cases))
        analyze = (strips.side[strip_of_case] == 1) | ~is_symmetric_case
        # A fin has no lift then, so the first pass below can skip it.
        analyze_in_first_pass = analyze & ~(is_one_sided & is_symmetric_case)

        control_surfaces = _stack_control_surfaces(strips.control_surfaces, n_points)

        ##### With `added_velocity`, find the speed of the wind that each strip meets at its aerodynamic center, without
        # the rotation. Its Reynolds number, Mach number and dynamic pressure follow that, as they follow the freestream.
        Re_per_length_of_cases = of_points(Re_per_length)
        added_velocities = None
        if self.added_velocity is not None:
            added_velocities = self.added_velocity(strips.aerodynamic_center)
            added = of_strips(added_velocities)
            freestream_direction = of_points(
                _stack_vector(
                    op_point.convert_axes(
                        -1, 0, 0, from_axes="wind", to_axes="geometry"
                    )
                )
            )
            onset_speed, _ = _onset_flow(
                of_points(np.reshape(op_point.velocity, -1)),
                [freestream_direction[:, i] for i in range(3)],
                [added[:, i] for i in range(3)],
            )
            Re_per_length_of_cases = (
                of_points(density)
                * onset_speed
                / of_points(op_point.atmosphere.dynamic_viscosity())
            )

        ##### Compute the zero-lift angle of attack, by extrapolation from alpha = 0 with the lift slope of thin-airfoil
        # theory. This is done once for each group of strips with the same airfoil and flaps.
        Re = Re_per_length
        # One point is enough if the Reynolds number and the deflections are the same at all points.
        n_zero_lift = (
            n_points
            if np.length(Re) > 1 or n_deflections > 1 or strips.needs_all_points
            else 1
        )
        if self.added_velocity is not None:  # The Reynolds numbers follow the field
            n_zero_lift = n_points
        CL_at_zero = np.zeros(n_zero_lift)  # For strips without camber
        n_groups = len(strips.zero_lift_strips)
        if n_groups > 0:
            group = np.repeat(np.arange(n_groups), n_zero_lift)
            if np.length(Re) > 1:
                Re = Re[np.tile(np.arange(n_zero_lift), n_groups)]
            # With `added_velocity`, by the mean change over the strips of each group
            if self.added_velocity is not None:
                is_member = strips.zero_lift_group == np.arange(n_groups)[:, None]
                Re = Re + np.reshape(
                    table(Re_per_length_of_cases - of_points(Re_per_length))
                    @ (is_member / np.sum(is_member, axis=1, keepdims=True)).T,
                    -1,
                    order="F",
                )
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=strips.zero_lift_strips[group],
                alpha_deg=np.zeros(len(group)),
                Re=np.maximum(Re * strips.zero_lift_chord[group], 1),
                mach=np.zeros(len(group)),
                control_surfaces=_stack_control_surfaces(
                    [strips.control_surfaces[i] for i in strips.zero_lift_strips],
                    n_zero_lift,
                ),
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            CL_at_zero = np.concatenate([airfoil_aero["CL"], CL_at_zero])
        alpha_zero_lift = -np.degrees(CL_at_zero / (2 * np.pi))[
            strips.zero_lift_group[strip_of_case] * n_zero_lift
            + point_of_case % n_zero_lift
        ]

        ##### Compute the velocity that each strip sees, without the influence of the wings.
        xg, yg, zg = map(of_strips, (strips.xg, strips.yg, strips.zg))
        xyz = of_strips(strips.aerodynamic_center) - of_points(xyz_ref)
        vel_vector_g = of_points(velocity_g) + np.cross(xyz, of_points(rotation_g))
        if self.added_velocity is not None:
            vel_vector_g = np.add(vel_vector_g, added)
        speed = length(vel_vector_g)
        vel_dir_g = vel_vector_g / speed[:, None]
        vel_dot_x = dot(vel_dir_g, xg)
        vel_dot_z = dot(vel_dir_g, zg)

        def magnitude_normal_to(vector, axis):
            return length(vector - dot(vector, axis)[:, None] * axis)

        # The lift of a swept wing depends on the flow normal to its quarter-chord line. In sideslip, it is larger on the
        # side with less effective sweep, by a factor cos(sweep - sideslip) / cos(sweep). If the flow comes from behind,
        # the other side is the one with less effective sweep. In between, at an angle of attack of 90 degrees, sweep has
        # no such effect. So, it is proportional to the cosine of the angle of attack.
        sin_sideslip = -dot(vel_dir_g, yg)
        cos_sideslip = magnitude_normal_to(vel_dir_g, yg)
        sideslip_lift_factor = np.maximum(
            cos_sideslip
            + sin_sideslip * of_strips(strips.tan_sweep) * vel_dot_x / cos_sideslip,
            0,
        )

        mach = of_points(mach)
        if self.added_velocity is not None:
            mach = onset_speed / of_points(op_point.atmosphere.speed_of_sound())
        mach_normal = mach * magnitude_normal_to(
            vel_dir_g, of_strips(strips.quarter_chord_direction)
        )
        # NeuralFoil takes the logarithm of this, which is 0 at zero airspeed.
        Re = np.maximum(Re_per_length_of_cases * of_strips(strips.chord), 1)

        ##### Find the self-downwash, which makes the lift slope of a finite wing smaller than that of its airfoils, by
        # AR_3D_factor. This is a tuned heuristic for attached flow. At low aspect ratios, it leaves out the lift of the
        # vortices that form over the leading edges and the tips: measured delta wings have 23% to 32% more lift at an
        # aspect ratio of 1, and about twice as much at 0.5.
        # Most of this factor is a downwash, which increases alpha_{CL_max}. The rest is a slight decrease in CL_max.
        # The loads that are equal on both sides of a wing, and those that are opposite, shed different wakes.
        AR_3D_factor, AR_3D_factor_opposite = [
            aerolib.CL_over_Cl(
                aspect_ratio=of_strips(aspect_ratio),
                mach=mach,
                sweep_deg=of_strips(strips.sweep_deg),
                Cl_is_compressible=True,
            )
            for aspect_ratio in (strips.AR_equal, strips.AR_opposite)
        ]
        CL_max_factor = AR_3D_factor**0.2
        downwash_per_alpha_lift = 1 - AR_3D_factor / CL_max_factor
        downwash_per_alpha_lift_opposite = 1 - AR_3D_factor_opposite / CL_max_factor

        def analyze_airfoils(velocity_from_wings_g, analyze: np.ndarray) -> dict:
            """
            Analyze the airfoil of each strip at its angle of attack.

            Parameters
            ----------
            velocity_from_wings_g : np.ndarray | float
                The velocity that other wings induce on the strips [m/s], or zero. It changes the angle of attack. The
                forces keep their direction relative to the freestream, since the induced drag is computed separately,
                from the flow in the Trefftz plane.
            analyze : np.ndarray
                For each case, whether to analyze it. The others get the results of the other side of the airplane, or
                zeros if that is not analyzed either.
            """
            alpha_vel_g = vel_vector_g + velocity_from_wings_g
            alpha_vel_dir_g = alpha_vel_g / length(alpha_vel_g)[:, None]

            # The angle of attack is in the range (-90 to 90) if the flow comes from the front, and (90 to 270) otherwise.
            # This is the arcsine of the normal component, or 180 minus that, but with finite gradients at 90 degrees.
            alpha = np.arctan2d(
                dot(alpha_vel_dir_g, zg),
                np.where(vel_dot_x > 0, 1, -1)
                * magnitude_normal_to(alpha_vel_dir_g, zg),
            )
            alpha = np.where(alpha < -90, alpha + 360, alpha)

            # The lift of the airfoil, as the angle of attack with the same lift in thin-airfoil theory. The sine makes
            # this valid at any angle of attack.
            alpha_lift = np.degrees(np.sind(2 * (alpha - alpha_zero_lift)) / 2)

            downwash_equal = (
                downwash_per_alpha_lift * (alpha_lift + on_other_side(alpha_lift)) / 2
            )
            # The circulation is proportional to the normal component of the velocity. Sweep in sideslip does not change
            # that, but only the lift for a given circulation, so the sideslip factor is left out here.
            circulation = speed * (alpha_lift - downwash_equal)
            downwash_opposite = (
                downwash_per_alpha_lift_opposite
                * (circulation - on_other_side(circulation))
                / (speed + on_other_side(speed))
            )
            alpha = alpha - downwash_equal - downwash_opposite

            cases = np.flatnonzero(analyze)
            analysis_of_case = np.full(len(analyze), len(cases))  # The zero added below
            analysis_of_case[cases] = np.arange(len(cases))
            analysis_of_case = np.where(
                analyze, analysis_of_case, analysis_of_case[mirrored_cases]
            )
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=strip_of_case[cases],
                alpha_deg=alpha[cases],
                Re=Re[cases],
                mach=mach_normal[cases] * self.include_wave_drag,
                control_surfaces=_take_control_surfaces(control_surfaces, cases),
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            airfoil_aero = {
                key: np.concatenate([values, np.zeros(1)])[analysis_of_case]
                for key, values in airfoil_aero.items()
            }
            airfoil_aero["CL"] = (
                airfoil_aero["CL"] * CL_max_factor * sideslip_lift_factor
            )
            return airfoil_aero

        def get_circulation(airfoil_aero):
            return (
                0.5 * speed * of_strips(strips.area / strips.span) * airfoil_aero["CL"]
            )

        ##### Analyze the airfoils. If there are several wings, first find the velocities that they induce on each other
        # (e.g., the downwash on the tail), which follow from the lift without these velocities.
        velocity_from_wings_g = 0.0
        if len(wings) > 1 and np.any(analyze_in_first_pass):
            circulation = get_circulation(
                analyze_airfoils(velocity_from_wings_g, analyze_in_first_pass)
            )
            velocity_from_wings_g = np.stack(
                [
                    influence(matrix, circulation)
                    for matrix in strips.velocity_influence
                ],
                axis=1,
            )
        airfoil_aero = analyze_airfoils(velocity_from_wings_g, analyze)

        ##### Go to dimensional quantities using the area.
        qS = 0.5 * of_points(density) * speed**2 * of_strips(strips.area)
        L = qS * airfoil_aero["CL"]
        D = qS * airfoil_aero["CD"]
        M = qS * airfoil_aero["CM"] * of_strips(strips.chord)
        circulation = get_circulation(airfoil_aero)

        ##### Compute the direction of the lift by projecting the section's normal vector into the plane orthogonal to the
        # local freestream. If the flow comes from behind, this is reversed.
        L_direction_g = zg - vel_dot_z[:, None] * vel_dir_g
        L_direction_g = (
            L_direction_g
            * (
                np.where(vel_dot_x > 0, 1, -1)
                / np.sqrt(dot(L_direction_g, L_direction_g))
            )[:, None]
        )

        ##### Compute the force and moment vectors in geometry axes. The drag is aligned with the freestream.
        M_direction_g = np.cross(L_direction_g, vel_dir_g)
        # In rotation, the air does no work on a section's moment C (a section in steady rotation gives the air no power:
        # F . u = omega . C, Lamb's Hydrodynamics ch. VI), so its force has omega . C / |u| along its flow u.
        D = D + M * dot(of_points(rotation_g), M_direction_g) / speed
        F_g = L[:, None] * L_direction_g + D[:, None] * vel_dir_g
        M_g = np.cross(xyz, F_g) + M[:, None] * M_direction_g

        ##### Compute the induced drag of each strip
        q_infinity = of_points(dynamic_pressure)
        lift = L
        if self.added_velocity is not None:
            # The induced drag of two strips on each other is inversely proportional to their dynamic pressures' mean
            lift = L * np.sqrt(q_infinity / (0.5 * of_points(density) * onset_speed**2))
        D_induced = lift * influence(strips.self_drag, lift) / q_infinity
        if not all(wing.symmetric for wing in wings):
            for direction in L_direction_g.T:
                D_induced = (
                    D_induced
                    + lift
                    * direction
                    * influence(strips.self_drag_one_sided, lift * direction)
                    / q_infinity
                )
        if len(wings) > 1:
            D_induced = D_induced + of_points(density) * circulation * influence(
                strips.drag_influence, circulation
            )

        ##### Split everything by wing
        F_g, M_g, xyz, circulation, D_induced, alpha_zero_lift, D_wave, confidence = [
            table(x)
            for x in (
                F_g,
                M_g,
                xyz,
                circulation,
                D_induced,
                alpha_zero_lift,
                qS * airfoil_aero["CD_wave"],
                airfoil_aero["analysis_confidence"],
            )
        ]

        def finish(values):
            """Give numbers for one operating point, unless it was given as an array."""
            return values[0] if is_scalar else values

        def by_strip(values):
            # The x, y and z of each, also for one operating point, where `.T` would not work for tensors
            return list(np.moveaxis(finish(values), -1, 0))

        components = []
        for columns, span_effective, oswalds_efficiency in zip(
            strips.slices, strips.spans_effective, strips.oswalds_efficiencies
        ):
            confidences = by_strip(confidence[:, columns])
            components.append(
                self.AeroComponentResults(
                    s_ref=self.airplane.s_ref,
                    c_ref=self.airplane.c_ref,
                    b_ref=self.airplane.b_ref,
                    op_point=op_point,
                    F_g=finish(np.sum(F_g[:, columns], axis=1)),
                    M_g=finish(np.sum(M_g[:, columns], axis=1)),
                    span_effective=span_effective,
                    oswalds_efficiency=oswalds_efficiency,
                    sectional_loads=[
                        (finish(F_g[:, i]), finish(xyz[:, i]))
                        for i in range(columns.start, columns.stop)
                    ],
                    sectional_D_induced=by_strip(D_induced[:, columns]),
                    sectional_circulations=by_strip(circulation[:, columns]),
                    sectional_alphas_zero_lift_deg=by_strip(
                        alpha_zero_lift[:, columns]
                    ),
                    D_wave=finish(np.sum(D_wave[:, columns], axis=1)),
                    analysis_confidence=_lowest_confidence(confidences),
                    sectional_analysis_confidences=confidences,
                    _added_velocities=None
                    if added_velocities is None
                    else added_velocities[columns],
                )
            )
        return components

    def fuselage_aerodynamics(
        self, fuselage: Fuselage, include_induced_drag: bool = True
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a fuselage in isolation.

        Assumes:

        * The fuselage is a body of revolution aligned with the x_b axis.

        * The angle between the nose and the freestream is less than 90 degrees.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        The inviscid forces are from slender-body theory, corrected for the finite length of the
        fuselage (Munk) and for the flow separation on its tail (Hopkins, NACA RM A51C14, 1951).

        Uses methods from Jorgensen, Leland Howard. "Prediction of Static Aerodynamic
        Characteristics for Slender Bodies Alone and with Lifting Surfaces to Very High Angles of
        Attack". NASA TR R-474. 1977.

        Parameters
        ----------
        fuselage : Fuselage
            A Fuselage object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the fuselage.
        """
        ##### Alias a few things for convenience
        op_point = self.op_point
        length = fuselage.length()
        length_along_body = sum(
            np.linalg.norm(b.xyz_c - a.xyz_c) for a, b in pairwise(fuselage.xsecs)
        )
        if np.is_number([length, length_along_body]) and length_along_body > 2 * length:
            raise ValueError(
                f"The fuselage '{fuselage.name}' folds back on itself: its cross-sections run over "
                f"{length_along_body:.3g} m, but its ends are only {length:.3g} m apart. `AeroBuildup` can only "
                "analyze a body that runs from its nose to its tail. For a duct, such as a nacelle that is drawn with "
                "its inner side, leave out the cross-sections of the inner side."
            )
        Re_per_length = op_point.reynolds(1)
        mach = op_point.mach()
        fuse_options = self.get_options(fuselage)

        ##### Compute general fuselage properties
        q = op_point.dynamic_pressure()
        volume = fuselage.volume()
        fineness_ratio = fuselage.fineness_ratio()
        eta = jorgensen_eta(fineness_ratio)

        xsecs = fuselage._stack_xsecs()
        span_effective = softmax_scalefree(np.concatenate([xsecs.width, xsecs.height]))
        oswalds_efficiency = 0.95

        ##### Compute the inviscid aerodynamics using slender body theory
        # From here on, the first axis is the operating points, and the second one the cross-sections or the sections. For
        # vectors, the last axis is [x, y, z].
        rho_V_squared = op_point.atmosphere.density() * op_point.velocity**2
        velocity_direction = op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )
        added_velocities = None
        if self.added_velocity is not None:
            # The fuselage meets the freestream plus the mean of the field along its axis, weighted by length
            xyz_c = xsecs.xyz_c
            lengths = square_root(np.sum((xyz_c[1:] - xyz_c[:-1]) ** 2, axis=1))
            added = np.sum(
                np.multiply(
                    (lengths / nonzero(np.sum(lengths)))[:, None],
                    self.added_velocity((xyz_c[1:] + xyz_c[:-1]) / 2),
                ),
                axis=0,
            )
            added_velocities = np.reshape(added, (1, 3))
            velocity, velocity_direction = _onset_flow(
                op_point.velocity, velocity_direction, [added[i] for i in range(3)]
            )
            density = op_point.atmosphere.density()
            Re_per_length = density * velocity / op_point.atmosphere.dynamic_viscosity()
            mach = velocity / op_point.atmosphere.speed_of_sound()
            q = 0.5 * density * velocity**2
            rho_V_squared = density * velocity**2
        inputs = [
            rho_V_squared,
            mach,
            q,
            Re_per_length,
            *velocity_direction,
            *[self.xyz_ref[i] for i in range(3)],
        ]
        is_scalar = not any(np.ndim(x) > 0 for x in inputs)
        rho_V_squared, mach, q, Re_per_length, *vectors = [
            x[:, None]
            for x in np.broadcast_arrays(*[np.reshape(x, -1) for x in inputs])
        ]
        velocity_direction = np.stack(vectors[:3], axis=2)
        xyz_ref = np.stack(vectors[3:], axis=2)

        def dot(a, b):
            return np.sum(a * b, axis=-1)

        xyz_c = xsecs.xyz_c
        xsec_areas = xsecs.xsec_area()
        sect_vectors = xyz_c[1:] - xyz_c[:-1]
        sect_midpoints = (xyz_c[1:] + xyz_c[:-1]) / 2
        sect_lengths = square_root(dot(sect_vectors, sect_vectors))
        sect_directions = np.where(
            (sect_lengths == 0)[:, None],
            np.array([[1, 0, 0]]),
            sect_vectors / nonzero(sect_lengths)[:, None],
        )

        # The mean area, if the width and the height vary linearly. For cross-sections of the same proportions, the last
        # term is the square root of the product of the areas, but it is smooth at zero, too.
        widths, heights = xsecs.width, xsecs.height
        shape_factors = xsecs._area_shape_factor()
        sect_areas = (
            xsec_areas[:-1]
            + xsec_areas[1:]
            + (shape_factors[:-1] * shape_factors[1:]) ** 0.5
            * (widths[:-1] * heights[1:] + widths[1:] * heights[:-1])
            / 2
        ) / 3

        # For all pairs of operating points and sections
        sect_directions = sect_directions[None, :, :]
        along_axis = dot(sect_directions, velocity_direction)[..., None]
        force_directions = along_axis * velocity_direction - sect_directions
        moment_directions = np.cross(velocity_direction, sect_directions)

        ### Find the part of the fuselage where the flow follows slender-body theory. Behind it, the flow separates from
        # the contracting tail, so that the tail does not make the down-force that this theory predicts. From: Hopkins, "A
        # Semiempirical Method for Calculating the Pitching Moment of Bodies of Revolution at Low Mach Numbers", NACA RM
        # A51C14, 1951, Eq. 4. The station of the steepest contraction is replaced here by the mean station of the
        # contraction, which is smooth. If the fuselage contracts only partly (an open base), the effect is in proportion.
        sect_ends = np.cumsum(sect_lengths)
        sect_starts = sect_ends - sect_lengths
        body_length = sect_ends[-1]
        area_changes = xsec_areas[1:] - xsec_areas[:-1]
        # The absolute values are smooth, so that an optimizer can pass through and end at a cylinder.
        smoothing = 0.01 * (xsec_areas[1:] + xsec_areas[:-1]) / 2
        absolute_area_changes = square_root(
            area_changes**2 + (smoothing * sect_lengths / body_length) ** 2
        )
        contractions = (absolute_area_changes - area_changes) / 2
        expansions = (absolute_area_changes + area_changes) / 2
        # This is written without a division by the contraction, which is zero for a cylinder.
        attached_length = body_length - (
            (1 - 0.378) * body_length * np.sum(contractions)
            - 0.527 * np.sum(contractions * (sect_starts + sect_lengths / 2))
        ) / nonzero(xsec_areas[0] + np.sum(expansions))
        # The part of each section that is ahead of this station
        attached_fractions = fraction_between(attached_length, sect_starts, sect_ends)

        def area_times_direction_at_end_of_attached_flow(directions):
            # The direction at each cross-section is the mean of those of the sections on both sides
            directions = np.concatenate(
                [directions[:, :1], directions, directions[:, -1:]], axis=1
            )
            values = xsec_areas[:, None] * (directions[:, :-1] + directions[:, 1:]) / 2
            return values[:, 0] + np.sum(
                attached_fractions[:, None] * (values[:, 1:] - values[:, :-1]), axis=1
            )

        ### Correction for the finite length of the fuselage
        potential_flow_factor = rho_V_squared * munk_apparent_mass_factor(
            # The fineness ratio of an ellipsoid of revolution with the same length and volume
            (np.pi / 6 * length**3 / nonzero(volume)) ** 0.5
        )

        # Drela, Flight Vehicle Aerodynamics Eq. 6.77
        F_g = potential_flow_factor * area_times_direction_at_end_of_attached_flow(
            force_directions
        )

        # Drela, Flight Vehicle Aerodynamics Eq. 6.78, with a part for an open tail, and one for the shape
        moment_of_open_tail = (
            -attached_length
            * area_times_direction_at_end_of_attached_flow(moment_directions)
        )
        moment_of_shape = np.sum(
            (sect_areas * sect_lengths * attached_fractions)[:, None]
            * moment_directions,
            axis=1,
        )
        M_g = potential_flow_factor * (moment_of_open_tail + moment_of_shape)
        M_g = M_g + np.cross(xyz_c[0] - xyz_ref[:, 0], F_g)

        ##### Now, need to add in viscous aerodynamics from profile drag sources
        ### Base Drag
        base_drag_coefficient = fuselage_base_drag_coefficient(mach=mach)
        drag_base = base_drag_coefficient * fuselage.area_base() * q

        ### Skin friction drag
        form_factor = fuselage_form_factor(
            fineness_ratio=fineness_ratio,
            ratio_of_corner_radius_to_body_width=0.5,
        )
        C_f_ideal = (
            # From the same study as the `fuselage_form_factor` function above. This is done on purpose
            # as the form factor in this particular paper is a fit that correlates best using this precise
            # definition of C_f_ideal.
            3.46 * np.log10(np.maximum(Re_per_length * length, 1)) - 5.6
        ) ** -2
        C_f = C_f_ideal * form_factor
        drag_skin = C_f * fuselage.area_wetted() * q

        ### Wave drag
        S_ref = 1  # Does not matter here, just for accounting.

        if self.include_wave_drag:
            sears_haack_drag_area = transonic.sears_haack_drag_from_volume(
                volume=volume, length=length
            )  # Units of area
            sears_haack_C_D_wave = sears_haack_drag_area / S_ref

            C_D_wave = transonic.approximate_CD_wave(
                mach=mach,
                mach_crit=critical_mach(
                    fineness_ratio_nose=fuse_options["nose_fineness_ratio"]
                ),
                CD_wave_at_fully_supersonic=fuse_options["E_wave_drag"]
                * sears_haack_C_D_wave,
            )
        else:
            C_D_wave = 0

        drag_wave = C_D_wave * q * S_ref

        ### Sum up the profile drag
        drag_profile = drag_base + drag_skin + drag_wave

        drag_moment_arm = (xyz_c[0] + xyz_c[-1]) / 2 - xyz_ref[:, 0]
        drag_profile_g = drag_profile * velocity_direction[:, 0]
        F_g = F_g + drag_profile_g
        M_g = M_g + np.cross(drag_moment_arm, drag_profile_g)

        ##### Now, we need to add in the viscous aerodynamics from crossflow sources
        # The flow across the axis of each section, as a fraction of the airspeed
        crossflow = velocity_direction - along_axis * sect_directions
        # Its magnitude has a kink at zero, where a cylinder has an infinite drag coefficient. So the smallest value
        # is 1e-4, which is an angle of 0.006 degrees.
        crossflow_speed = (dot(crossflow, crossflow) + 1e-8) ** 0.5
        radius = square_root(sect_areas / np.pi)
        C_d = aerolib.Cd_cylinder(  # Replace with 1.20 from Jorgensen Table 1 if this isn't working well
            Re_D=crossflow_speed * Re_per_length * 2 * radius,
            mach=crossflow_speed * mach,
        )
        force = rho_V_squared * eta * C_d * radius * sect_lengths * crossflow_speed
        force = force[..., None] * crossflow
        moment = np.cross(sect_midpoints - xyz_ref, force)
        F_g = F_g + np.sum(force, axis=1)
        M_g = M_g + np.sum(moment, axis=1)

        ### Compute the induced drag, if relevant
        if include_induced_drag:
            direction = velocity_direction[:, 0]
            lift = F_g - dot(F_g, direction)[:, None] * direction
            D_induced = dot(lift, lift)[:, None] / (
                nonzero(q) * np.pi * span_effective**2 * oswalds_efficiency
            )
            F_g = F_g + D_induced * direction
            M_g = M_g + D_induced * np.cross(drag_moment_arm, direction)

        def finish(values):
            """Give numbers for one operating point, unless it was given as an array."""
            return values[0] if is_scalar else values

        F_g = finish(F_g)
        return self.AeroComponentResults(
            s_ref=self.airplane.s_ref,
            c_ref=self.airplane.c_ref,
            b_ref=self.airplane.b_ref,
            op_point=op_point,
            F_g=F_g,
            M_g=finish(M_g),
            span_effective=span_effective,
            oswalds_efficiency=oswalds_efficiency,
            sectional_loads=[(F_g, finish(drag_moment_arm))],
            D_wave=finish(drag_wave[:, 0]),
            _added_velocities=added_velocities,
        )


if __name__ == "__main__":
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(alpha_deg=0, beta_deg=1),
    ).run()

    fig, ax = plt.subplots(2, 2)
    alpha = np.linspace(-20, 20, 1000)
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(velocity=10, alpha_deg=alpha, beta_deg=0),
    ).run()

    plt.sca(ax[0, 0])
    plt.plot(alpha, aero["CL"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[0, 1])
    plt.plot(alpha, aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_D$")
    p.set_ticks(5, 1, 0.05, 0.01)
    plt.ylim(bottom=0)

    plt.sca(ax[1, 0])
    plt.plot(alpha, aero["Cm"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_m$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[1, 1])
    plt.plot(alpha, aero["CL"] / aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L/C_D$")
    p.set_ticks(5, 1, 10, 2)

    p.show_plot("`asb.AeroBuildup` Aircraft Aerodynamics")

    Beta, Alpha = np.meshgrid(np.linspace(-90, 90, 200), np.linspace(-90, 90, 200))
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(
            velocity=10, alpha_deg=Alpha.flatten(), beta_deg=Beta.flatten()
        ),
    ).run()

    def show():
        p.set_ticks(15, 5, 15, 5)
        p.equal()
        p.show_plot(
            "`asb.AeroBuildup` Aircraft Aerodynamics",
            r"Sideslip angle $\beta$ [deg]",
            r"Angle of Attack $\alpha$ [deg]",
        )

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CL"].reshape(Alpha.shape),
        colorbar_label="Lift Coefficient $C_L$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"])))
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CD"].reshape(Alpha.shape),
        colorbar_label="Drag Coefficient $C_D$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        z_log_scale=True,
        cmap="YlOrRd",
        alpha=0.6,
    )
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        (aero["CL"] / aero["CD"]).reshape(Alpha.shape),
        levels=15,
        colorbar_label="$C_L / C_D$ [-]",
        linelabels_format=lambda x: f"{x:.0f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"] / aero["CD"])))
    show()
