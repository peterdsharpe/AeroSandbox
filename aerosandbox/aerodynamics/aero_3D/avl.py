import itertools
from aerosandbox._files import _path, _to_write
from aerosandbox._callers import _user_stacklevel
import re
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal, Sequence, overload

import aerosandbox.numpy as np
from aerosandbox.numpy.typing import PointLike
from aerosandbox._renamed import OldMember, with_guide
from aerosandbox.aerodynamics.aero_3D._results import as_vectors
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _prepares_airplane,
)
from aerosandbox.common import ExplicitAnalysis, _Default, _Results, _refuse_derivatives, _runs_on_batches
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import _get_single_reference_point
from aerosandbox.geometry import Airplane, ControlSurface, Fuselage, Wing, WingXSec
from aerosandbox.performance import OperatingPoint


class AVL(ExplicitAnalysis):
    """
    An interface to AVL, a 3D vortex lattice aerodynamics code developed by Mark Drela at MIT.

    Requires AVL to be on your computer; AVL is available here:
    https://web.mit.edu/drela/Public/web/avl/

    It is recommended (but not required) that you add AVL to your system PATH environment variable
    such that it can be called with the command `avl`. If this is not the case, you need to
    specify the path to your AVL executable using the `avl_command` argument of the constructor.

    AVL gives the lift, induced drag and moments of all wings, with their influence on each other, like
    `VortexLatticeMethod`. It also includes the lift and moments of fuselages, without viscous effects.
    They also change the flow at the wings and the tail, which can make the airplane far too unstable and
    the induced drag far too low, such as where a wing runs through a fuselage. AVL's manual advises
    caution with them; to check, run the analysis without fuselages, too.

    It leaves out stall, wave drag and propulsors, and has profile drag only if you give it one (see
    `drag_polar` and `profile_drag_coefficient` below). It takes one operating point at a time, and
    can't be used inside an optimization. Use `VortexLatticeMethod` for that, and `AeroBuildup` or
    `LiftingLine` for stall and drag.

    Examples
    --------
    >>> avl = asb.AVL(
    >>>     airplane=my_airplane,
    >>>     op_point=asb.OperatingPoint(
    >>>         velocity=100, # m/s
    >>>         alpha_deg=5,
    >>>         beta_deg=4,
    >>>         p=0.01, # rad/sec
    >>>         q=0.02, # rad/sec
    >>>         r=0.03, # rad/sec
    >>>     )
    >>> )
    >>> outputs = avl.run()
    """

    default_analysis_specific_options = {
        Airplane: dict(profile_drag_coefficient=0),
        Wing: dict(
            wing_level_spanwise_spacing=True,
            spanwise_resolution=12,
            spanwise_spacing="cosine",
            chordwise_resolution=12,
            chordwise_spacing="cosine",
            component=None,  # This is an int
            no_wake=False,
            no_alpha_beta=False,
            no_load=False,
            drag_polar=dict(
                CL1=0,
                CD1=0,
                CL2=0,
                CD2=0,
                CL3=0,
                CD3=0,
            ),
        ),
        WingXSec: dict(
            spanwise_resolution=12,
            spanwise_spacing="cosine",
            cl_alpha_factor=None,  # This is a float
            drag_polar=dict(
                CL1=0,
                CD1=0,
                CL2=0,
                CD2=0,
                CL3=0,
                CD3=0,
            ),
        ),
        Fuselage: dict(panel_resolution=24, panel_spacing="cosine"),
    }

    # Members of version 4 that are private since 5.0: the old names work until version 6, with a `DeprecationWarning`
    AVL_spacing_parameters = OldMember("_AVL_spacing_parameters")
    parse_unformatted_data_output = OldMember("_parse_unformatted_data_output")
    write_avl_bfile = OldMember("_write_avl_bfile")

    _AVL_spacing_parameters = {
        "uniform": 0,
        "cosine": 1,
        "sine": 2,
        "-sine": -2,
        "equal": 0,  # "uniform" is preferred
    }

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint | None,
        xyz_ref: PointLike | Sequence[Any] | None = None,
        *,
        avl_command: str = "avl",
        verbose: bool = False,
        timeout: float | int | None = 5,
        working_directory: Path | str | None = None,
        ground_effect: bool = False,
        ground_effect_height: float | None = None,
    ):
        """
        Initialize an interface to AVL.

        Parameters
        ----------
        airplane : Airplane
            The airplane object you wish to analyze.
        op_point : OperatingPoint | None
            The operating point you wish to analyze at. None: no flight condition, for `write_avl()` only.
        xyz_ref : PointLike | Sequence[Any] | None
            The moment reference point, given as a [x, y, z] location in geometry axes. If left
            as None (default), this is the `xyz_ref` of the airplane object, which is the origin
            unless you set it.
            For a batch of them, as in `AeroBuildup`, AVL runs once for each point.
        avl_command : str
            The command-line argument to call AVL.

            * If AVL is on your system PATH, then you can just leave this as "avl".

            * If AVL is not on your system PATH, then you should provide a filepath to the AVL
              executable.

            Note that AVL is not on your PATH by default. To tell if AVL is on your system PATH,
            open up a terminal and type "avl".

            * If the AVL menu appears, it's on your PATH.

            * If you get something like "'avl' is not recognized as an internal or external
              command..." or "Command 'avl' not found, did you mean...", then it is not on
              your PATH and you'll need to specify the location of your AVL executable as a
              string.

            To add AVL to your path, modify your system's environment variables. (Google how to
            do this for your OS.)
        verbose : bool
            Controls whether or not AVL output is printed to command line.
        timeout : float | int | None
            Controls how long any individual AVL run is allowed to run before the process is
            killed. Given in units of seconds. To disable timeout, set this to None.
        working_directory : Path | str | None
            Controls which working directory is used for the AVL input and output files. By
            default, this is set to a TemporaryDirectory that is deleted after the run. However,
            you can set it to somewhere local for debugging purposes.
        ground_effect : bool
            If True, models ground effect by mirroring the airplane about a ground plane (using
            AVL's Z-symmetry), located at a z-location given by `ground_effect_height`, as in
            `VortexLatticeMethod`.
        ground_effect_height : float | None
            The z-location of the ground plane, in geometry axes [m]. For example, use -3 if the origin of
            the airplane's geometry is 3 meters above the ground. Needed if `ground_effect` is True, and
            only then.
        """
        super().__init__()

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.avl_command = avl_command
        self.verbose = verbose
        self.timeout = timeout
        self.working_directory = working_directory
        self.ground_effect = ground_effect
        self.ground_effect_height = ground_effect_height

        if ground_effect_height is not None and not ground_effect:
            raise with_guide(ValueError("`ground_effect_height` needs `ground_effect=True`."))
        if ground_effect and ground_effect_height is None:  # Version 4 put the ground at z = 0
            error = ValueError(
                "With `ground_effect=True`, give the z-location of the ground, in geometry axes, as "
                "`ground_effect_height`."
            )
            raise with_guide(error)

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

    def open_interactive(self) -> None:
        """
        Open a new terminal window and run AVL interactively.

        This is useful for detailed analysis or debugging.

        Returns
        -------
        None
        """
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)

            ### Alternatively, work in another directory:
            if self.working_directory is not None:
                directory = Path(self.working_directory)  # For debugging

            ### Handle the airplane file
            airplane_file = "airplane.avl"
            self.write_avl(directory / airplane_file)

            ### Open up AVL
            import sys

            if sys.platform == "win32":
                # Run AVL
                print(
                    "Running AVL interactively in a new window, quit it to continue..."
                )

                command = f'cmd /k "{self.avl_command} {airplane_file}"'

                process = subprocess.Popen(
                    command,
                    cwd=directory,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                )
                process.wait()

            else:
                raise NotImplementedError(
                    "Ability to auto-launch interactive AVL sessions isn't yet implemented for non-Windows OSes."
                )

    @_runs_on_batches(one_at_a_time=True)  # AVL runs one point at a time
    @_prepares_airplane
    def run(
        self,
        run_command: str | None = None,
    ) -> dict[str, Any]:
        """
        Run AVL on the airplane and operating point that this analysis was constructed with.

        Parameters
        ----------
        run_command : str | None
            A string with any AVL keystroke inputs that you'd like. By default, you start off
            within the OPER menu. All of the inputs indicated in the constructor have been set
            already, but you can override them here (for this run only) if you want.

            The control variables "d1", "d2", ... are those of the keys "d01", "d02", ... below. For
            example, if a wing has a flap on its first section and an aileron on its second one, an
            elevator on the tail is "d3", and "d3 pm 0" trims the airplane with it. This multiplies the
            deflection that the elevator has in `airplane`, so that must not be zero.

        Returns
        -------
        dict[str, float]
            A dictionary containing all of your results.

            These use the same axes as the other aerodynamics analyses, such as
            `VortexLatticeMethod`: "CL", "CD", "CY" and their derivatives are in wind axes, and
            "Cl", "Cm", "Cn" and their derivatives are in body axes. The derivatives are with
            respect to alpha ("a") and beta ("b") [1/rad]; the body-axis rates `p*b/2V`, `q*c/2V`
            and `r*b/2V` ("p", "q", "r"); and AVL's control variables ("d01", "d02", ...).

            "CLd01" is how much "CL" changes if you double the deflection of the control surfaces
            that have AVL's first control variable, and so on. The numbers follow the order of
            the control surfaces in `airplane.wings`. Each wing has its own variables, but on a wing with
            more than three sections, every third section shares one. If the airplane needs more
            than the 30 variables of AVL, those of all wings are shared, too.

            AVL's own results in other axes are "CX", "CY_b" and "CZ" (forces in body axes), and
            "Cl'" and "Cn'" (moments in stability axes).

            There are no derivatives by the speed ("CLu", "CDu", "Cmu", ...), which `asb.get_modes()`
            needs for the phugoid: AVL's coefficients change with the speed only through the
            nondimensional rates, at the Mach number given, without viscous drag, so the derivatives
            by the velocity in its output hold nothing of the Mach and Reynolds numbers. For them,
            use the `run_with_stability_derivatives(u=True)` of another analysis.
        """
        _refuse_derivatives("AVL", self)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)

            ### Alternatively, work in another directory:
            if self.working_directory is not None:
                directory = Path(self.working_directory)  # For debugging

            # Designate intermediate files for file I/O
            output_filename = "output.txt"
            body_axis_derivatives_filename = "body_axis_derivatives.txt"
            for filename in [output_filename, body_axis_derivatives_filename]:
                (directory / filename).unlink(
                    missing_ok=True
                )  # Else, AVL asks about it

            # Handle the airplane file
            airplane_file = "airplane.avl"
            self.write_avl(directory / airplane_file)

            # Handle the run file
            keystroke_file_contents = self._default_keystroke_file_contents()
            if run_command is not None:
                keystroke_file_contents += [run_command]
            keystroke_file_contents += [
                "x",
                "sb",
                body_axis_derivatives_filename,
                "st",
                output_filename,
                "",
                "",
                "quit",
            ]

            keystrokes = "\n".join(keystroke_file_contents)

            command = [self.avl_command, airplane_file]

            ### Execute
            try:
                proc = subprocess.Popen(
                    command,
                    cwd=directory,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None if self.verbose else subprocess.DEVNULL,
                    text=True,
                    # AVL cuts off long names, which can split a non-ASCII character
                    errors="replace",
                    # shell=True,
                    # timeout=self.timeout,
                    # check=True
                )
                outs, errs = proc.communicate(input=keystrokes, timeout=self.timeout)
                proc.poll()

            except subprocess.TimeoutExpired:
                proc.kill()
                outs, errs = proc.communicate()

                warnings.warn(
                    "AVL run timed out!\n"
                    "If this was not expected, try increasing the `timeout` parameter\n"
                    "when you create this AeroSandbox AVL instance.",
                    stacklevel=_user_stacklevel(),
                )

            if self.verbose:
                print(outs)

            # If AVL can't open an airfoil or body file, it silently goes on without it.
            missing_files = [
                line.strip()
                for line in outs.split("\n")
                if "File OPEN error" in line or "file not found" in line
            ]
            if missing_files:
                raise FileNotFoundError(
                    "AVL could not open some of the airfoil or fuselage files that belong to the airplane:\n\t"
                    + "\n\t".join(missing_files)
                )

            ##### Parse the output file
            # Read the file
            try:
                output_data = (directory / output_filename).read_text(errors="replace")
                body_axis_derivatives_data = (
                    directory / body_axis_derivatives_filename
                ).read_text(errors="replace")
            except FileNotFoundError:
                raise FileNotFoundError(
                    "It appears AVL didn't produce an output file, probably because it crashed.\n"
                    "To troubleshoot, try some combination of the following:\n"
                    "\t - In the AVL constructor, verify that either AVL is on PATH or that the `avl_command` parameter is set.\n"
                    "\t - In the AVL constructor, run with `verbose=True`.\n"
                    "\t - In the AVL constructor, set the `working_directory` parameter to a known folder to see the AVL input and output files.\n"
                    "\t - In the AVL constructor, set the `timeout` parameter to a large number to see if AVL is just taking a long time to run.\n"
                    "\t - On Windows, use `avl.open_interactive()` to run AVL interactively in a new window.\n"
                )

            res: dict[str, Any] = self._parse_unformatted_data_output(
                output_data, data_identifier=" =", overwrite=False
            )

            ##### Clean up results
            for old, new in {
                "Alpha": "alpha_deg",
                "Beta": "beta_deg",
                "Mach": "mach",
            }.items():
                res[new] = res.pop(old)

            for key in list(res.keys()):
                if "tot" in key:
                    res[key.replace("tot", "")] = res.pop(key)

            try:
                res["Clb Cnr / Clr Cnb"] = (
                    res["Clb"] * res["Cnr"] / (res["Clr"] * res["Cnb"])
                )  # AVL defines this one with derivatives in stability axes
            except ZeroDivisionError:
                res["Clb Cnr / Clr Cnb"] = np.nan

            ##### Convert to the axes that the other aerodynamics analyses use
            res["CY_b"] = res["CY"]
            res.update(
                self._convert_axes_of_results(
                    self._parse_unformatted_data_output(
                        body_axis_derivatives_data,
                        data_identifier=" =",
                        overwrite=False,
                    )
                )
            )

            ##### Add in missing useful results
            q = self._known_op_point().dynamic_pressure()
            S = self.airplane.s_ref
            b = self.airplane.b_ref
            c = self.airplane.c_ref

            res["p"] = res["pb/2V"] * (2 * self._known_op_point().velocity / b)
            res["q"] = res["qc/2V"] * (2 * self._known_op_point().velocity / c)
            res["r"] = res["rb/2V"] * (2 * self._known_op_point().velocity / b)
            res["L"] = q * S * res["CL"]
            res["Y"] = q * S * res["CY"]
            res["D"] = q * S * res["CD"]
            res["l_b"] = q * S * b * res["Cl"]
            res["m_b"] = q * S * c * res["Cm"]
            res["n_b"] = q * S * b * res["Cn"]

            res["F_w"] = [-res["D"], res["Y"], -res["L"]]
            res["F_b"] = self._known_op_point().convert_axes(
                res["F_w"][0],
                res["F_w"][1],
                res["F_w"][2],
                from_axes="wind",
                to_axes="body",
            )
            res["F_g"] = self._known_op_point().convert_axes(
                res["F_b"][0],
                res["F_b"][1],
                res["F_b"][2],
                from_axes="body",
                to_axes="geometry",
            )
            res["M_b"] = [res["l_b"], res["m_b"], res["n_b"]]
            res["M_g"] = self._known_op_point().convert_axes(
                res["M_b"][0],
                res["M_b"][1],
                res["M_b"][2],
                from_axes="body",
                to_axes="geometry",
            )
            res["M_w"] = self._known_op_point().convert_axes(
                res["M_b"][0],
                res["M_b"][1],
                res["M_b"][2],
                from_axes="body",
                to_axes="wind",
            )
            for name in ("F_g", "F_b", "F_w", "M_g", "M_b", "M_w"):
                res[name] = as_vectors(res[name])
            if "Xnp" in res:  # The name of the other analyses
                res["x_np"] = res.pop("Xnp")

            return _Results(res)

    def _convert_axes_of_results(self, body: dict[str, float]) -> dict[str, float]:
        """
        Convert AVL's coefficients and derivatives to the axes of the other analyses.

        Parameters
        ----------
        body : dict[str, float]
            The parsed output of AVL's "SB" command. It has the total coefficients, and their
            derivatives with respect to the velocity components (u, v, w) / V, the rates and the
            control variables, all in body axes.

        Returns
        -------
        dict[str, float]
            "CL", "CD" and "CY" in wind axes, and the derivatives of these and of "Cl", "Cm" and
            "Cn" (body axes) with respect to alpha, beta, the rates and the control variables.
        """
        sa, ca = np.sind(self._known_op_point().alpha_deg), np.cosd(self._known_op_point().alpha_deg)
        sb, cb = np.sind(self._known_op_point().beta_deg), np.cosd(self._known_op_point().beta_deg)

        def to_wind_axes(CX, CY, CZ):
            x, y, z = self._known_op_point().convert_axes(
                CX, CY, CZ, from_axes="body", to_axes="wind"
            )
            return {"CL": -z, "CD": -x, "CY": y}

        ### The derivatives in body axes: `derivatives["a"]["CX"]` is d(CX)/d(alpha), etc.
        names = ["CX", "CY", "CZ", "Cl", "Cm", "Cn"]
        derivatives = {
            key.removeprefix("CX"): {name: body[name + key[2:]] for name in names}
            for key in body
            if key.startswith("CX") and key != "CXtot"
        }
        d_du, d_dv, d_dw = [derivatives.pop(axis) for axis in "uvw"]
        # The velocity components are V * [cos(alpha) * cos(beta), sin(beta), sin(alpha) * cos(beta)]
        derivatives["a"] = {
            name: cb * (ca * d_dw[name] - sa * d_du[name]) for name in names
        }
        derivatives["b"] = {
            name: cb * d_dv[name] - sb * (ca * d_du[name] + sa * d_dw[name])
            for name in names
        }

        ### Convert the forces to wind axes
        res = to_wind_axes(*[body[name + "tot"] for name in names[:3]])
        for variable, derivative in derivatives.items():
            forces = to_wind_axes(*[derivative[name] for name in names[:3]])
            moments = {name: derivative[name] for name in names[3:]}
            for name, value in {**forces, **moments}.items():
                res[name + variable] = value

        ### The wind axes themselves turn with alpha and beta
        CD_stability = res["CD"] * cb + res["CY"] * sb
        res["CLa"] -= CD_stability
        res["CDa"] += res["CL"] * cb
        res["CYa"] += res["CL"] * sb
        res["CDb"] -= res["CY"]
        res["CYb"] += res["CD"]

        return res

    def _known_op_point(self) -> OperatingPoint:
        """The operating point; a `ValueError` if there is none, as for an AVL made to write the geometry only."""
        if self.op_point is None:
            raise ValueError("This AVL has no operating point (`op_point=None`): it can only write files.")
        return self.op_point

    def _default_keystroke_file_contents(self) -> list[str]:
        run_file_contents = []

        # Disable graphics
        run_file_contents += [
            "plop",
            "g",
            "",
        ]

        # Enter oper mode
        run_file_contents += [
            "oper",
        ]

        # Direct p, q, r to be in body axes, to match ASB convention
        run_file_contents += [
            "o",
            "r",
            "",
        ]

        # Set parameters
        run_file_contents += [
            "m",
            f"mn {float(self._known_op_point().mach())}",
            f"v {float(self._known_op_point().velocity)}",
            f"d {float(self._known_op_point().atmosphere.density())}",
            "g 9.81",
            "",
        ]

        # Set analysis state
        p_bar = self._known_op_point().p * self.airplane.b_ref / (2 * self._known_op_point().velocity)
        q_bar = self._known_op_point().q * self.airplane.c_ref / (2 * self._known_op_point().velocity)
        r_bar = self._known_op_point().r * self.airplane.b_ref / (2 * self._known_op_point().velocity)

        run_file_contents += [
            f"a a {float(self._known_op_point().alpha_deg)}",
            f"b b {float(self._known_op_point().beta_deg)}",
            f"r r {float(p_bar)}",
            f"p p {float(q_bar)}",
            f"y y {float(r_bar)}",
        ]

        # Set control surface deflections.
        # Each surface's own deflection is the gain of its CONTROL card in the .avl file (see
        # write_avl()), so setting every AVL control variable (d1, d2, ...) to 1 deflects each
        # surface by its user-specified amount.
        control_variables = set(self._get_control_variable_names().values())
        run_file_contents += [
            f"d{n} d{n} 1" for n in range(1, len(control_variables) + 1)
        ]

        return run_file_contents

    def _get_control_variable_names(self) -> dict[tuple[int, int, int], str]:
        """
        Name the AVL control variable of each control surface.

        AVL applies a control variable between two neighboring sections if both of them have a
        CONTROL card for it, and reads only the last such card on each section. A control surface
        has a card on both of its ends, so surfaces that share an end, or that have one section
        between them, need different variables. Cycling through three names does this for any
        number of sections. (One name per surface would not: AVL has room for 30 variables.)

        Each wing has its own three names, so that the control derivatives of, for example, a flap
        and an elevator are separate. If this takes more than 30 variables, all wings share them.

        Returns
        -------
        dict[tuple[int, int, int], str]
            The names of the control variables. The keys are the index of the wing, that of the wing
            section (i.e., of its inboard WingXSec), and that of the control surface in this WingXSec's
            `control_surfaces`.
        """
        surfaces = [
            (w, i, j)
            for w, wing in enumerate(self.airplane.wings)
            for i, xsec in enumerate(wing.xsecs[:-1])
            for j in range(len(xsec.control_surfaces))
        ]
        wings = [w for w, _, _ in surfaces]
        names = {
            (w, i, j): (
                f"deflections_{i % 3}_{j}"
                if w == wings[0]
                else f"deflect_{w}_{i % 3}_{j}"  # AVL confuses names of more than 15 letters
            )
            for w, i, j in surfaces
        }
        if len(set(names.values())) > 30:
            names = {(w, i, j): f"deflections_{i % 3}_{j}" for w, i, j in surfaces}
        return names

    def _get_control_names(self) -> dict[tuple[int, int, int], str]:
        """
        Name the AVL control variable of each control surface in a file for users.

        This is the name of the control surface, so surfaces with the same name are one control. AVL can't do this for
        surfaces of one wing that have only one section in between (it would deflect, too), or that have an end in common
        but different hinges. Then, the outer one gets a number.

        Returns
        -------
        dict[tuple[int, int, int], str]
            As in `_get_control_variable_names()`.
        """
        names = {}
        meanings: dict[str, str] = {}  # The name of the surface, for each name in AVL
        for w, wing in enumerate(self.airplane.wings):
            used: list[dict[str, tuple]] = [{}, {}]  # On the last sections
            for i, xsec in enumerate(wing.xsecs[:-1]):
                used.append({})
                *_, two_before, before, here = used
                for j, surf in enumerate(xsec.control_surfaces):
                    # AVL reads up to the first space, and confuses names of more than 15 letters
                    base = re.sub(r"[^\w.+-]+", "_", surf.name, flags=re.ASCII)
                    hinge = (surf.hinge_point, surf.trailing_edge, surf.symmetric)
                    for k in itertools.count(1):
                        suffix = "" if k == 1 else f"_{k}"
                        name = base[: 15 - len(suffix)] + suffix
                        if (
                            meanings.get(name, surf.name) == surf.name
                            and name not in here
                            and before.get(name, hinge) == hinge
                            and (name in before or name not in two_before)
                        ):
                            break
                    meanings[name] = surf.name
                    here[name] = hinge
                    names[w, i, j] = name
        return names

    def write_avl(
        self,
        filepath: Path | str | None = None,
        _for_export: bool = False,
    ) -> str:
        """
        Write a .avl file corresponding to this airplane to a filepath.

        For use with the AVL vortex-lattice-method aerodynamics analysis tool by Mark Drela at
        MIT. AVL is available here: https://web.mit.edu/drela/Public/web/avl/

        Parameters
        ----------
        filepath : Path | str | None
            filepath (including the filename and .avl extension) [string]

            If None, no files are written to disk (including the sidecar airfoil and fuselage
            files that would normally accompany the .avl file), and the would-be contents of the
            .avl file are only returned as a string.

            The .avl file refers to the sidecar files by their bare names, so AVL finds them
            only if it is started in the folder of the .avl file. (AVL looks up names relative
            to the folder it is started in, and cuts off long paths.)

        The controls in this file are for `AVL.run()`: each has the deflection of one control surface as its gain. For a
        file to use in AVL, with controls by their names, see `Airplane.export_AVL()`.

        Returns
        -------
        str
            The would-be contents of the .avl file as a string.
        """
        if filepath is not None:
            filepath = _path(filepath)

        def clean(s):
            """
            Remove leading and trailing whitespace from each line of a multi-line string.
            """
            return "\n".join([line.strip() for line in s.split("\n")])

        def spacing(name: str | float) -> str | float:
            """
            Return AVL's number for a spacing. (Files from AVL may have numbers without a name.)
            """
            return (
                self._AVL_spacing_parameters[name] if isinstance(name, str) else name
            )

        airplane = self.airplane
        xyz_ref = _get_single_reference_point(self.xyz_ref, "An .avl file")
        if self.ground_effect:  # As in `VortexLatticeMethod`: all of each wing is above the ground
            z = [
                point[2]
                for wing in airplane.wings
                if any(wing._section_has_span(i) for i in range(len(wing.xsecs) - 1))  # Else, no panels
                for x_nondim in (0, 1)
                for point in wing.mesh_line(x_nondim=x_nondim, add_camber=False)
            ]
            if np.any(np.array(z) <= self.ground_effect_height):
                raise ValueError(
                    f"Part of a wing is on or below the ground, which is at z = {self.ground_effect_height}. Set "
                    "`ground_effect_height` to the z-location of the ground, in geometry axes."
                )

        avl_file = ""

        airplane_options = self.get_options(airplane)

        avl_file += clean(
            f"""\
        {airplane.name}
        #Mach
        0        ! AeroSandbox note: This is overwritten later to match the current OperatingPoint Mach during the AVL run.
        #IYsym   IZsym   Zsym
         0       {1 if self.ground_effect else 0}   {self.ground_effect_height if self.ground_effect else 0}
        #Sref    Cref    Bref
        {airplane.s_ref} {airplane.c_ref} {airplane.b_ref}
        #Xref    Yref    Zref
        {xyz_ref[0]} {xyz_ref[1]} {xyz_ref[2]}
        # CDp
        {airplane_options["profile_drag_coefficient"]}
        """
        )

        airfoil_counter = 0
        control_variable_names = (
            self._get_control_names()
            if _for_export
            else self._get_control_variable_names()
        )

        for wing_index, wing in enumerate(airplane.wings):
            wing_options = self.get_options(wing)
            # In the order of its frames, from -y to +y: then the spacing toward an end goes toward the other one
            is_reversed = wing._is_turned_over()
            wing = wing._in_file_axes("AVL")

            def span_spacing(name: str | float) -> str | float:
                number = spacing(name)
                return -float(number) if is_reversed and 1 < abs(float(number)) < 3 else number

            spacing_line = f"{wing_options['chordwise_resolution']}   {spacing(wing_options['chordwise_spacing'])}"
            if wing_options["wing_level_spanwise_spacing"]:
                spacing_line += f"   {wing_options['spanwise_resolution']}   {span_spacing(wing_options['spanwise_spacing'])}"

            avl_file += clean(
                f"""\
            #{"=" * 79}
            SURFACE
            {wing.name}
            #Nchordwise  Cspace  [Nspanwise   Sspace]
            {spacing_line}
            
            """
            )

            if wing_options["component"] is not None:
                avl_file += clean(
                    f"""\
                COMPONENT
                {wing_options["component"]}
                    
                """
                )

            if wing.symmetric:
                avl_file += clean(
                    """\
                YDUPLICATE
                0
                    
                """
                )

            if wing_options["no_wake"]:
                avl_file += clean(
                    """\
                NOWAKE
                
                """
                )

            if wing_options["no_alpha_beta"]:
                avl_file += clean(
                    """\
                NOALBE
                
                """
                )

            if wing_options["no_load"]:
                avl_file += clean(
                    """\
                NOLOAD
                
                """
                )

            polar = wing_options["drag_polar"]
            avl_file += clean(
                f"""\
            CDCL
            #CL1  CD1  CL2  CD2  CL3  CD3
            {polar["CL1"]} {polar["CD1"]} {polar["CL2"]} {polar["CD2"]} {polar["CL3"]} {polar["CD3"]}
            
            """
            )

            ### Build up a buffer of the control surface strings to write to each section
            # By their names, as AVL reads only one of each name
            control_surface_commands: list[dict[str, str]] = [{} for _ in wing.xsecs]
            for i, xsec in enumerate(wing.xsecs[:-1]):
                for j, surf in enumerate(xsec.control_surfaces):
                    xhinge = (
                        surf.hinge_point if surf.trailing_edge else -surf.hinge_point
                    )
                    sign_dup = 1 if surf.symmetric else -1

                    # The deflection is written as the gain [deg deflection / unit control
                    # variable]. The run keystrokes then set all control variables to 1.
                    # In a file for users, the control variable is the deflection [deg].
                    given_i = len(wing.xsecs) - 2 - i if is_reversed else i  # As given
                    name = control_variable_names[wing_index, given_i, j]
                    if _for_export:
                        gain = 1
                        limits = "" if surf.deflection_limits_deg is None else " limits=" + ",".join(f"{float(x):.8g}" for x in surf.deflection_limits_deg)
                        comment = f"deflection={surf.deflection_deg:.8g}{limits} {surf.name}"
                    else:
                        gain = f"{surf.deflection_deg:.8g}"
                        comment = surf.name
                    command = clean(
                        f"""\
                        CONTROL
                        #name, gain, Xhinge, XYZhvec, SgnDup
                        {name} {gain} {xhinge:.8g} 0 0 0 {sign_dup}  # {comment}
                        """
                    )

                    control_surface_commands[i][name] = command
                    control_surface_commands[i + 1][name] = command

            ### Write the commands for each wing section
            for i, xsec in enumerate(wing.xsecs):
                xsec_options = self.get_options(xsec)
                # Those of the section that starts here, which started at the next one before
                span_options = self.get_options(
                    wing.xsecs[min(i + 1, len(wing.xsecs) - 1)] if is_reversed else xsec
                )

                xsec_def_line = f"{xsec.xyz_le[0]:.8g} {xsec.xyz_le[1]:.8g} {xsec.xyz_le[2]:.8g} {xsec.chord:.8g} {xsec.twist_deg:.8g}"
                if not wing_options["wing_level_spanwise_spacing"]:
                    xsec_def_line += f"   {span_options['spanwise_resolution']}   {span_spacing(span_options['spanwise_spacing'])}"

                if xsec_options["cl_alpha_factor"] is None:
                    claf_line = f"{1 + 0.77 * xsec.airfoil.max_thickness()}  # Computed using rule from avl_doc.txt"
                else:
                    claf_line = f"{xsec_options['cl_alpha_factor']}"

                af_filepath = Path(str(filepath) + f".af{airfoil_counter}")
                airfoil_counter += 1
                if filepath is not None:
                    airfoil = xsec.airfoil
                    if len(airfoil._known_coordinates()) > 300:  # AVL has no room for more
                        airfoil = airfoil.repanel(100)
                    airfoil.write_dat(filepath=af_filepath, include_name=True)

                avl_file += clean(
                    f"""\
                #{"-" * 50}
                SECTION
                #Xle    Yle    Zle     Chord   Ainc  [Nspanwise   Sspace]
                {xsec_def_line}
                
                AFIL
                {af_filepath.name}
                
                CLAF
                {claf_line}
                
                """
                )

                polar = xsec_options["drag_polar"]
                avl_file += clean(
                    f"""\
                CDCL
                #CL1  CD1  CL2  CD2  CL3  CD3
                {polar["CL1"]} {polar["CD1"]} {polar["CL2"]} {polar["CD2"]} {polar["CL3"]} {polar["CD3"]}
                
                """
                )

                for control_surface_command in control_surface_commands[i].values():
                    avl_file += control_surface_command

        for i, fuse in enumerate(airplane.fuselages):
            fuse_filepath = Path(str(filepath) + f".fuse{i}")
            if filepath is not None:
                self._write_avl_bfile(fuselage=fuse, filepath=fuse_filepath)
            fuse_options = self.get_options(fuse)

            avl_file += clean(
                f"""\
            #{"=" * 50}
            BODY
            {fuse.name}
            {fuse_options["panel_resolution"]} {spacing(fuse_options["panel_spacing"])}
            
            BFIL
            {fuse_filepath.name}
            
            TRANSLATE
            0 {np.mean([x.xyz_c[1] for x in fuse.xsecs]):.8g} 0
            
            """
            )

        if filepath is not None:
            with open(_to_write(filepath), "w+") as f:
                f.write(avl_file)

        return avl_file

    @staticmethod
    def _write_avl_bfile(
        fuselage,
        filepath: Path | str | None = None,
        include_name: bool = True,
    ) -> str:
        """
        Write an AVL-compatible BFILE corresponding to this fuselage to a filepath.

        For use with the AVL vortex-lattice-method aerodynamics analysis tool by Mark Drela at
        MIT. AVL is available here: https://web.mit.edu/drela/Public/web/avl/

        Parameters
        ----------
        fuselage
            The Fuselage object to write the BFILE for.
        filepath : Path | str | None
            filepath (including the filename and .avl extension) [string]

            If None, this function returns the would-be file contents as a string.
        include_name : bool
            Should the name of the fuselage be included in the .dat file? (This should be True
            for use with AVL.)

        Returns
        -------
        str
            The would-be contents of the BFILE as a string.
        """
        if filepath is not None:
            filepath = _path(filepath)

        contents = []

        if include_name:
            contents += [fuselage.name]

        contents += [
            f"{xyz_c[0]:.8g} {xyz_c[2] + r:.8g}"
            for xyz_c, r in zip(
                [xsec.xyz_c for xsec in fuselage.xsecs][::-1],
                [xsec.equivalent_radius(preserve="area") for xsec in fuselage.xsecs][
                    ::-1
                ],
            )
        ] + [
            f"{xyz_c[0]:.8g} {xyz_c[2] - r:.8g}"
            for xyz_c, r in zip(
                [xsec.xyz_c for xsec in fuselage.xsecs][1:],
                [xsec.equivalent_radius(preserve="area") for xsec in fuselage.xsecs][
                    1:
                ],
            )
        ]

        string = "\n".join(contents)

        if filepath is not None:
            with open(_to_write(filepath), "w+") as f:
                f.write(string)

        return string

    @overload
    @staticmethod
    def _parse_unformatted_data_output(
        s: str,
        data_identifier: str = ...,
        cast_outputs_to_float: Literal[True] = ...,
        overwrite: bool | None = ...,
    ) -> dict[str, float]: ...

    @overload
    @staticmethod
    def _parse_unformatted_data_output(
        s: str,
        data_identifier: str,
        cast_outputs_to_float: Literal[False],
        overwrite: bool | None = ...,
    ) -> dict[str, str]: ...

    @overload
    @staticmethod
    def _parse_unformatted_data_output(
        s: str,
        data_identifier: str = ...,
        *,
        cast_outputs_to_float: Literal[False],
        overwrite: bool | None = ...,
    ) -> dict[str, str]: ...

    @staticmethod
    def _parse_unformatted_data_output(
        s: str,
        data_identifier: str = " = ",
        cast_outputs_to_float: bool = True,
        overwrite: bool | None = None,
    ) -> dict[str, float] | dict[str, str]:
        """
        Parse a (multiline) string of unformatted data into a nice and tidy dictionary.

        The expected input string looks like what you might get as an output from AVL (or many
        other Drela codes), which may list data in ragged order.

        An example input `s` that you might want to parse could look like the following:

        ```
         Standard axis orientation,  X fwd, Z down

         Run case:  -unnamed-

          Alpha =   0.43348     pb/2V =  -0.00000     p'b/2V =  -0.00000
          Beta  =   0.00000     qc/2V =   0.00000
          Mach  =     0.003     rb/2V =  -0.00000     r'b/2V =  -0.00000

          CXtot =  -0.02147     Cltot =   0.00000     Cl'tot =   0.00000
          CYtot =   0.00000     Cmtot =   0.28149
          CZtot =  -1.01474     Cntot =  -0.00000     Cn'tot =  -0.00000

          CLtot =   1.01454
          CDtot =   0.02915
          CDvis =   0.00000     CDind = 0.0291513
          CLff  =   1.00050     CDff  = 0.0297201    | Trefftz
          CYff  =   0.00000         e =    0.9649    | Plane
        ```

        Here, this function will go through this string and extract each key-value pair, as
        denoted by the data identifier (by default, " = "). It will pull the next whole word
        without spaces to the left as the key, and it will pull the next whole word without
        spaces to the right as the value. Together, these will be returned as a Dict.

        So, the output for the input above would be:
        {
            'Alpha' : 0.43348,
            'pb/2V' : -0.00000,
            'p'b/2V' : -0.00000,
            'Beta' : 0.00000,
            # and so on...
        }

        Parameters
        ----------
        s : str
            The input string to identify. Can be multiline.
        data_identifier : str
            The triggering substring for a new key-value pair. By default, it's " = ", which is
            convention in many output files from Mark Drela's codes. Be careful if you decide to
            change this to "=", as you could pick up on heading separators ('=======') in
            Markdown-like files.
        cast_outputs_to_float : bool
            If this boolean flag is set true, the values of the key-value pairs are cast to
            floating-point numbers before returning (as opposed to the default type, string). If
            a value can't be cast, a NaN is returned (guaranteeing that you can do
            floating-point math with the outputs in downstream applications.)
        overwrite : bool | None
            Determines the behavior if you find a key that's already in the dictionary.

            * By default, value is None. In this case, an error is raised.

            * If you set it to True, the new value will overwrite the old one. Thus, your
              dictionary will have the last matching value from the string.

            * If you set it to False, the new value will be discarded. Thus, your dictionary
              will have the first matching value from the string.

        Returns
        -------
        dict[str, float]
            A dictionary of key-value pairs, corresponding to the unformatted data in the input
            string.

            Keys are strings, values are floats if `cast_outputs_to_float` is True, otherwise
            also strings.
        """

        items: dict[str, Any] = {}  # Of floats or of strings, as `cast_outputs_to_float` says

        index = s.find(data_identifier)

        while index != -1:  # While there are still data identifiers:
            key = ""  # start with a blank key, which we will build up as we read

            i = index - 1  # Starting from the left of the identifier
            while i >= 0 and s[i] == " ":
                # First, skip any blanks
                i -= 1
            while i >= 0 and s[i] != " " and s[i] != "\n":
                # Then, read the key in backwards order until you get to a blank or newline
                key = s[i] + key
                i -= 1

            value = ""  # start with a blank value, which we will build up as we read

            i = index + len(
                data_identifier
            )  # Starting from the right of the identifier
            while i < len(s) and s[i] == " ":
                # First, skip any blanks
                i += 1
            while i < len(s) and s[i] != " " and s[i] != "\n":
                # Then, read the key in forward order until you get to a blank or newline
                value += s[i]
                i += 1

            if cast_outputs_to_float:
                try:  # Try to convert the value into a float. If you can't, return a NaN
                    value = float(value)
                except Exception:
                    value = np.nan

            if key in items.keys():  # If you already have this key
                if (
                    overwrite is None
                ):  # If the `overwrite` parameter wasn't explicitly defined True/False, raise an error
                    raise ValueError(
                        f'Key "{key}" is being overwritten, and no behavior has been specified here (Default behavior is to error).\n'
                        f"Check that the output file doesn't have a duplicate here.\n"
                        f"Alternatively, set the `overwrite` parameter of this function to True or False (rather than the default None).",
                    )
                else:
                    if overwrite:
                        items[key] = (
                            value  # Assign (and overwrite) the key-value pair to the output we're writing
                        )
                    else:
                        pass
            else:
                items[key] = (
                    value  # Assign the key-value pair to the output we're writing
                )

            s = s[
                index + len(data_identifier) :
            ]  # Trim the string by starting to read from the next point.
            index = s.find(data_identifier)

        return items


if __name__ == "__main__":
    ### Import Vanilla Airplane
    import aerosandbox as asb
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane as vanilla,
    )

    vanilla.analysis_specific_options[AVL] = dict(profile_drag_coefficient=0.1)
    vanilla.parts[0].xsecs[0].control_surfaces.append(
        ControlSurface(
            name="Flap",
            trailing_edge=True,
            hinge_point=0.75,
            symmetric=True,
            deflection_deg=10,
        )
    )
    ### Do the AVL run
    avl = AVL(
        airplane=vanilla,
        op_point=OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=0),
            velocity=1,
            alpha_deg=0.433476,
            beta_deg=0,
            p=0,
            q=0,
            r=0,
        ),
        working_directory=str(Path.home() / "Downloads" / "test"),
        verbose=True,
    )

    res = avl.run()

    for k, v in res.items():
        print(f"{str(k).rjust(10)} : {v}")
