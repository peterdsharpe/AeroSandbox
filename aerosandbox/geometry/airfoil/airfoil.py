from aerosandbox._files import _path, _to_write
import aerosandbox.numpy as np
from aerosandbox.common import (
    _fits,
    _float_results,
    _NoValue,
    _Results,
    _unexpected_arguments_error,
    _user_stacklevel,
)
from aerosandbox._renamed import renamed_arguments
from aerosandbox.numpy._dispatch import hold
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar, Vectorizable
from aerosandbox.geometry.polygon import Polygon
from aerosandbox.tools._drawing_style import _drawing_style
from aerosandbox.modeling.validity import _given
from aerosandbox.geometry.airfoil.airfoil_families import (
    _add_leading_edge,
    get_NACA_coordinates,
    get_UIUC_coordinates,
    get_file_coordinates,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.axes
    import plotly.graph_objects  # An optional dependency; import only for type-checking.

    from aerosandbox.geometry.airfoil.kulfan_airfoil import KulfanAirfoil
    from aerosandbox.geometry import ControlSurface
from aerosandbox.modeling.splines.hermite import (
    cubic_hermite_patch,
)
from typing import Any, Callable, Literal, ParamSpec, TypeAlias, TypeVar, cast, overload
import copy
import functools
import inspect
import json
from pathlib import Path
import os

_P = ParamSpec("_P")
_R = TypeVar("_R")

# As `neuralfoil.ModelSize`, which `import aerosandbox` cannot import: it loads NeuralFoil only when it is used
ModelSize: TypeAlias = Literal["xsmall", "small", "medium", "large", "xlarge"]
"""The sizes of NeuralFoil's models, from the fastest to the most accurate."""


def _as_vectors(*inputs: Vectorizable) -> list[Vectorizable]:
    """Convert lists, tuples and numbers of CasADi to arrays, and check that all arrays are 1-dimensional."""
    vectors = [
        np.adopt(np.array(x) if isinstance(x, (list, tuple)) else x) for x in inputs
    ]
    for x in vectors:
        if np.ndim(x) > 0 and np.size(x) == 0:
            raise ValueError(f"An empty batch, of shape {x.shape}: NeuralFoil needs at least one operating point.")
        if isinstance(x, np.ndarray) and max(x.shape, default=1) < np.size(x):
            raise ValueError(
                f"This can only be a scalar, or a vector with one value for each operating point, but it is an array of "
                f"shape {x.shape}. (In `AeroBuildup`, this holds for arrays in the airplane, such as deflections.)"
            )
    return vectors


def _takes_batches(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """
    Let NeuralFoil's functions take operating points of any shape: the inputs broadcast as in NumPy, also with the
    deflections and hinge points of `control_surfaces`, and the results have the shape of the batch. (See
    `aerosandbox.common._runs_on_batches()`.)
    """
    from aerosandbox.common import _unflatten

    names = ("alpha_deg", "Re", "mach", "n_crit", "xtr_upper", "xtr_lower")
    signature = inspect.signature(method)
    defaults = {name: signature.parameters[name].default for name in names}

    @functools.wraps(method)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        arguments = cast(dict[str, Any], kwargs)
        if len(args) > 1:  # Else only `self`, as the methods take the rest by name: without the time of `bind()`
            arguments = signature.bind(*args, **kwargs).arguments
        values = {name: arguments.get(name, defaults[name]) for name in names}
        surfaces = arguments.get("control_surfaces") or []
        numbers = [(surface, a) for surface in surfaces for a in ("deflection_deg", "hinge_point")]
        shape = np.broadcast_shapes(
            *map(np.shape, values.values()), *(np.shape(getattr(s, a)) for s, a in numbers)
        )
        if len(shape) <= 1:
            return method(*args, **kwargs)
        inputs = signature.bind(*args, **kwargs)
        inputs.apply_defaults()
        n = int(np.prod(shape))

        def flat(x):
            return np.reshape(np.broadcast_to(x, shape), n) if np.ndim(x) > 0 else x

        for name, value in values.items():
            inputs.arguments[name] = flat(value)
        if surfaces:
            inputs.arguments["control_surfaces"] = [copy.copy(surface) for surface in surfaces]
            for surface in inputs.arguments["control_surfaces"]:
                for a in ("deflection_deg", "hinge_point"):
                    setattr(surface, a, flat(getattr(surface, a)))
        return _unflatten(method(*inputs.args, **inputs.kwargs), n, shape)

    return wrapped


def _coordinates_of_name(name: str) -> np.ndarray | None:
    """
    The coordinates of the airfoil `name` that `Airfoil(name)` looks up, or None: of a NACA airfoil, or from the UIUC
    database. A file that can't be read raises its `UnicodeDecodeError`.
    """
    try:  # See if it's a NACA airfoil
        return get_NACA_coordinates(name=name)
    except (ValueError, NotImplementedError):
        try:  # See if it's in the UIUC airfoil database
            return get_UIUC_coordinates(name=name)
        except FileNotFoundError:
            return None


def _one_shape(note: str = "", **values) -> None:
    """Raise an error for an argument that is an array, of a method that makes one airfoil: it would be a batch of them."""
    for name, value in values.items():
        if np.ndim(value) != 0:
            raise ValueError(
                f"An airfoil is one shape: `{name}` must be a number, not an array of shape {np.shape(value)}. For several, "
                f"make one airfoil for each, or run a function of one airfoil with `torch.vmap()` or `jax.vmap()`.{note}"
            )


def _polar(function: Callable, alpha_deg, Re, mach):
    """
    The value of a polar function: those that AeroSandbox makes take `alpha_deg` by name, and those of your own, given to
    the deprecated `Airfoil(CL_function=...)`, are called by name, `alpha` [deg], `Re` and `mach`, as in 4.6.
    """
    if "alpha_deg" in inspect.signature(function).parameters:
        return function(alpha_deg=alpha_deg, Re=Re, mach=mach)
    return function(alpha=alpha_deg, Re=Re, mach=mach)


def _warn_if_softness(softness: float | None, name: str = "softness") -> None:
    """The warning for the argument `name` of `LE_radius()`, which has no effect."""
    if softness is not None:
        import warnings

        warnings.warn(
            f"`LE_radius()`: `{name}` has no effect, and works until version 6: leave it out.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )


def _blend_name(a: str, b: str, fraction) -> str:
    """The name of a blend of the airfoils named `a` and `b`, with `fraction` of `b`; a tensor's value is not needed."""
    if np.is_number(fraction):
        return f"{(1 - fraction) * 100:.0f}% {a}, {fraction * 100:.0f}% {b}"
    return f"Blend of {a} and {b}"


@functools.lru_cache(maxsize=256)
def _normalize_and_fit_numbers(coordinates: bytes) -> dict[str, Any]:
    """
    Do `_normalize_and_fit()`, or return the results from before.

    The coordinates (an Nx2 array of float64) are given as bytes, since those can be compared.
    """
    return _normalize_and_fit(np.frombuffer(coordinates).reshape(-1, 2))


def _normalize_and_fit(coordinates) -> dict[str, Any]:
    """Normalize an airfoil and fit Kulfan parameters to it."""
    airfoil = Airfoil(coordinates=coordinates)
    normalization = _add_leading_edge(airfoil).normalize(return_dict=True)
    normalization["airfoil"] = normalization["airfoil"].to_kulfan_airfoil(
        n_weights_per_side=8,
        normalize_coordinates=False,  # No need to redo this
    )
    return normalization


class Airfoil(Polygon):
    """
    An airfoil, given by its name (such as "naca2412" or "sd7037"), its coordinates, or a file.

    To get its lift, drag and moment, use `get_aero_from_neuralfoil()`.

    Examples
    --------
    >>> airfoil = asb.Airfoil("naca2412")
    >>> aero = airfoil.get_aero_from_neuralfoil(alpha_deg=5, Re=1e6, mach=0)
    >>> CL, CD, CM = aero["CL"], aero["CD"], aero["CM"]
    """

    _results = ("xfoil_data",)  # The raw data of `generate_polars()`; its functions are the model's
    _old_names = {"Cl": "CL"}  # The lift that `AirfoilInviscid` keeps on its copies of the airfoils, in version 4

    # Not `Array | None`, so that code that reads the coordinates of a known airfoil needs no check of None
    coordinates: Array
    """The Nx2 array of [x, y] coordinates, or None if none were given and the name is not a known airfoil."""

    def __init__(
        self,
        name: str = "Untitled",
        coordinates: None | str | os.PathLike | ArrayLike = None,
        **deprecated_keyword_arguments,
    ):
        """
        Create an Airfoil object.

        Parameters
        ----------
        name : str
            Name of the airfoil. Can also be used to auto-generate coordinates; see the
            description of `coordinates` below.
        coordinates : None | str | os.PathLike | ArrayLike
            A representation of the coordinates that define the airfoil. Can be one of several
            types of input; the following sequence of operations is used to interpret the meaning
            of the parameter:

            If `coordinates` is an Nx2 array of the [x, y] coordinates that define the airfoil,
            these are used as-is. Points are expected to be provided in standard airfoil order,
            or in the opposite one, which is then turned around:

            * Points should start on the upper surface at the trailing edge, continue forward
              over the upper surface, wrap around the nose, continue aft over the lower
              surface, and then end at the trailing edge on the lower surface.

            * The trailing edge need not be closed, but many analyses implicitly assume that
              this gap is small.

            * Take care to ensure that the point at the leading edge of the airfoil, usually
              (0, 0), is not duplicated.

            If `coordinates` is provided as a string, it is assumed to be the filepath to a *.dat
            file containing the coordinates; we attempt to load coordinates from this.

            If the coordinates are not specified and instead left as None, the constructor will
            attempt to auto-populate the coordinates based on the `name` parameter provided, in
            the following order of priority:

            * If `name` is a 4-digit NACA airfoil (e.g., "naca2412"), coordinates will be
              created based on the analytical equation.

            * If `name` is the name of an airfoil in the UIUC airfoil database (e.g., "s1223",
              "e216", "dae11"), coordinates will be loaded from that. The name of the *.dat
              file is matched without regard to case, spaces, hyphens and underscores, so
              "SD7037" and "Clark Y" work too.
        """
        ### Handle the airfoil name
        self.name = name

        ### Handle the coordinates
        self.coordinates = None
        if coordinates is None:  # If no coordinates are given
            try:
                self.coordinates = _coordinates_of_name(self.name)
            except UnicodeDecodeError:
                import warnings

                warnings.warn(
                    f"Airfoil {self.name} was found in the UIUC airfoil database, but could not be parsed.\n"
                    f"Check for any non-Unicode-compatible characters in the file, or specify the airfoil "
                    f"coordinates yourself.",
                    stacklevel=_user_stacklevel(),
                )
        else:
            try:  # If coordinates is a string, assume it's a filepath to a .dat file
                self.coordinates = get_file_coordinates(filepath=coordinates)
            except (OSError, FileNotFoundError, TypeError, UnicodeDecodeError):
                try:  # Handles all array-likes, such as a list of [x, y] pairs. Variables stay.
                    array = np.asarray(coordinates, dtype=float)
                except (TypeError, ValueError):
                    array = None  # Couldn't be interpreted as coordinates; warns below.

                if array is not None:
                    shape = array.shape
                    if not (len(shape) == 2 and (shape[0] == 2 or shape[1] == 2)):
                        raise ValueError(
                            "The `coordinates` input should be an Nx2 (or 2xN) array of [x, y] coordinates, "
                            f"but instead it has shape {tuple(shape)}."
                        )
                    if not shape[1] == 2:
                        array = np.transpose(array)

                    self.coordinates = array

        if self.coordinates is None:
            import warnings

            warnings.warn(
                f"Airfoil {self.name} had no coordinates assigned, and could not parse the `coordinates` input!",
                UserWarning,
                stacklevel=_user_stacklevel(),
            )
        elif not np.is_symbolic(self.coordinates) and super().area() < 0:
            self.coordinates = self.coordinates[::-1]  # Start on the upper surface

        ### Handle deprecated keyword arguments
        unexpected = deprecated_keyword_arguments.keys() - {
            "generate_polars",
            "CL_function",
            "CD_function",
            "CM_function",
        }
        if unexpected:
            raise _unexpected_arguments_error(Airfoil, sorted(unexpected))

        if deprecated_keyword_arguments:
            import warnings

            warnings.warn(
                "The arguments `generate_polars`, `CL_function`, `CD_function`, and `CM_function` of `Airfoil` are "
                "deprecated, and work until version 6. For the aerodynamics, use `airfoil.get_aero_from_neuralfoil()`, "
                "which is faster and better for optimization; for polars from XFoil, `airfoil.generate_polars()`. For "
                "polars of your own, write a function of your own, or define `CL_function()`, `CD_function()` and "
                "`CM_function()` in a subclass of `Airfoil`.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )

            generate_polars = deprecated_keyword_arguments.get("generate_polars", False)
            CL_function = deprecated_keyword_arguments.get("CL_function", None)
            CD_function = deprecated_keyword_arguments.get("CD_function", None)
            CM_function = deprecated_keyword_arguments.get("CM_function", None)

            ### Handle getting default polars
            if generate_polars:
                self.generate_polars()
            else:
                from aerosandbox.library.aerodynamics.viscous import Cf_flat_plate

                def print_default_warning():
                    warnings.warn(
                        "\n".join(
                            [
                                "Warning: Using a placeholder aerodynamics model for this Airfoil!",
                                "It's highly recommended that you either:",
                                "\ta) Specify polar functions in the Airfoil constructor, or",
                                "\tb) Call Airfoil.generate_polars() to auto-generate these polar functions with XFoil.",
                            ]
                        ),
                        stacklevel=_user_stacklevel(),
                    )

                @renamed_arguments
                def default_CL_function(*, alpha_deg, Re, mach=0, deflection=0):
                    """
                    Compute the lift coefficient.
                    """
                    print_default_warning()
                    Cl_inc = np.pi * np.sind(2 * alpha_deg)
                    return Cl_inc / np.fabs(1 - mach**2) ** 0.5  # Prandtl-Glauert

                @renamed_arguments
                def default_CD_function(*, alpha_deg, Re, mach=0, deflection=0):
                    """
                    Compute the drag coefficient.
                    """
                    print_default_warning()
                    Cf = Cf_flat_plate(Re_L=Re, method="hybrid-sharpe-convex")

                    ### Form factor model from Raymer, "Aircraft Design". Section 12.5, Eq. 12.30
                    t_over_c = 0.12
                    FF = 1 + 2 * t_over_c * 100 * t_over_c**4

                    return 2 * Cf * FF * (1 + (np.sind(alpha_deg) * 180 / np.pi / 5) ** 2)

                @renamed_arguments
                def default_CM_function(*, alpha_deg, Re, mach=0, deflection=0):
                    """
                    Compute the pitching moment coefficient, as measured about the quarter-chord.
                    """
                    print_default_warning()
                    return np.zeros_like(alpha_deg)

                self.CL_function = default_CL_function
                self.CD_function = default_CD_function
                self.CM_function = default_CM_function

            ### Overwrite any default polars with those provided
            if CL_function is not None:
                self.CL_function = CL_function

            if CD_function is not None:
                self.CD_function = CD_function

            if CM_function is not None:
                self.CM_function = CM_function

    def __repr__(self) -> str:
        return f"Airfoil {self.name} ({self.n_points()} points)"

    def to_kulfan_airfoil(
        self,
        n_weights_per_side: int = 8,
        N1: float = 0.5,
        N2: float = 1.0,
        normalize_coordinates: bool = True,
        use_leading_edge_modification: bool = True,
    ) -> "KulfanAirfoil":
        """
        Convert this Airfoil to a KulfanAirfoil by fitting Kulfan (CST) parameters to it.

        With `normalize_coordinates`, the shape sits in the axes of `normalize()`, which turns a cambered airfoil whose
        coordinates draw another chord line, such as the NACA 4412 by 0.18 degrees, nose down: at the same angle of
        attack, it then has less lift than this airfoil (2.1% for the NACA 4412 at 4 degrees). See `KulfanAirfoil`.

        Parameters
        ----------
        n_weights_per_side : int
            The number of Kulfan weights to use per side of the airfoil.
        N1 : float
            The shape factor corresponding to the leading edge of the airfoil.
        N2 : float
            The shape factor corresponding to the trailing edge of the airfoil.
        normalize_coordinates : bool
            Whether to normalize the coordinates before fitting: via `Airfoil.normalize()`, after adding
            the leading edge, which mostly lies between two of the points.
        use_leading_edge_modification : bool
            Whether to include Kulfan's leading-edge modification (LEM) term in the fit.

        Returns
        -------
        KulfanAirfoil
            A KulfanAirfoil approximation of this airfoil.
        """
        from aerosandbox.geometry.airfoil.kulfan_airfoil import KulfanAirfoil
        from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_parameters

        parameters = get_kulfan_parameters(
            coordinates=self._known_coordinates(),
            n_weights_per_side=n_weights_per_side,
            N1=N1,
            N2=N2,
            normalize_coordinates=normalize_coordinates,
            use_leading_edge_modification=use_leading_edge_modification,
        )

        return KulfanAirfoil(
            name=self.name,
            lower_weights=parameters["lower_weights"],
            upper_weights=parameters["upper_weights"],
            leading_edge_weight=parameters["leading_edge_weight"],
            TE_thickness=parameters["TE_thickness"],
            N1=N1,
            N2=N2,
        )

    def _normalize_to_kulfan_airfoil(self) -> dict[str, Any]:
        """
        Do the same as `normalize(return_dict=True)`, but with a KulfanAirfoil as "airfoil".

        This is fast if it was done before for the same coordinates, or for the same tensors in one run of an analysis
        (see `common._fits_once()`). Do not change the result.
        """
        coordinates = self._known_coordinates()
        if not np.is_number(
            coordinates
        ):  # Such as tensors, whose derivatives a cache of values would lose
            fits = _fits.get()
            if fits is None:
                return _normalize_and_fit(coordinates)
            if id(coordinates) not in fits:
                fits[id(coordinates)] = (coordinates, _normalize_and_fit(coordinates))
            return fits[id(coordinates)][1]
        return _normalize_and_fit_numbers(
            np.asarray(coordinates, dtype=float).tobytes()
        )

    @renamed_arguments
    def generate_polars(
        self,
        *,
        alphas_deg=np.linspace(-13, 13, 27),
        Res=np.geomspace(1e3, 1e8, 12),
        cache_filename: str | os.PathLike | None = None,
        xfoil_kwargs: dict[str, Any] | None = None,
        unstructured_interpolated_model_kwargs: dict[str, Any] | None = None,
        include_compressibility_effects: bool = True,
        transonic_buffet_lift_knockdown: float = 0.3,
        make_symmetric_polars: bool = False,
    ) -> None:
        """
        Generate airfoil polar surrogate models (CL, CD, CM functions) from XFoil data.

        The resulting polar surrogates are assigned in-place to this Airfoil's polar functions.
        In other words, when this function is run, the following functions will be added (or
        overwritten) on the instance:

        * Airfoil.CL_function(*, alpha_deg, Re, mach=0)
        * Airfoil.CD_function(*, alpha_deg, Re, mach=0)
        * Airfoil.CM_function(*, alpha_deg, Re, mach=0)

        Where `alpha_deg` is the angle of attack in degrees, given by name, as everywhere. (Before version 5, it was
        `alpha`, which raises an error that names `alpha_deg`.)

        The 3D analyses, such as `AeroBuildup` and the lifting lines, don't read these polars: they take the
        aerodynamics of each section from `get_aero_from_neuralfoil()`. To make them use the polars, override that
        method in a subclass of `Airfoil`, to return "CL", "CD" and "CM" from these functions, and call
        `generate_polars()` on its objects.

        Warning: In-place operation! Modifies this Airfoil object by setting
        Airfoil.CL_function, etc. to the new polars.

        Parameters
        ----------
        alphas_deg
            The range of angles of attack to sample from XFoil at [degrees].
        Res
            The range of Reynolds numbers to sample from XFoil at [dimensionless].
        cache_filename : str | os.PathLike | None
            A path-like filename (ideally a "*.json" file) that can be used to cache the XFoil
            results, making it much faster to regenerate the results.

            * If the file does not exist, XFoil will be run, and a cache file will be created.

            * If the file does exist, XFoil will not be run, and the cache file will be read
              instead.
        xfoil_kwargs : dict[str, Any] | None
            Keyword arguments to pass into the AeroSandbox XFoil module. See the
            aerosandbox.XFoil constructor for options.
        unstructured_interpolated_model_kwargs : dict[str, Any] | None
            Keyword arguments to pass into the UnstructuredInterpolatedModels that contain the
            polars themselves. See the aerosandbox.UnstructuredInterpolatedModel constructor for
            options.
        include_compressibility_effects : bool
            Includes compressibility effects in the polars, such as wave drag, mach tuck, and CL
            effects across normal shocks. Note that accuracy here is dubious in the transonic
            regime and above - you should really specify your own CL/CD/CM models.
        transonic_buffet_lift_knockdown : float
            The factor by which lift is knocked down (multiplied) in the transonic buffet regime,
            if compressibility effects are included.
        make_symmetric_polars : bool
            If the airfoil is known to be symmetric, setting this to True will mirror the XFoil
            data across alpha = 0 when constructing the polars.

        Returns
        -------
        None
            (In-place operation.) Adds the following functions to the instance:

            * Airfoil.CL_function(*, alpha_deg, Re, mach=0)
            * Airfoil.CD_function(*, alpha_deg, Re, mach=0)
            * Airfoil.CM_function(*, alpha_deg, Re, mach=0)
        """
        if self.coordinates is None:
            raise ValueError(
                "Cannot generate polars for an airfoil that you don't have the coordinates of!"
            )

        alphas_deg, Res = np.asarray(alphas_deg), np.asarray(Res)

        ### Set defaults
        if xfoil_kwargs is None:
            xfoil_kwargs = {}
        if unstructured_interpolated_model_kwargs is None:
            unstructured_interpolated_model_kwargs = {}

        xfoil_kwargs = {  # See asb.XFoil for the documentation on these.
            "verbose": False,
            "max_iter": 20,
            "xfoil_repanel": True,
            **xfoil_kwargs,
        }

        unstructured_interpolated_model_kwargs = {  # These were tuned heuristically as defaults!
            "resampling_interpolator_kwargs": {
                "degree": 0,
                # "kernel": "linear",
                "kernel": "multiquadric",
                "epsilon": 3,
                "smoothing": 0.01,
                # "kernel": "cubic"
            },
            **unstructured_interpolated_model_kwargs,
        }

        ### Retrieve XFoil Polar Data from the cache, if it exists.
        data = None
        if cache_filename is not None:
            try:
                with open(_path(cache_filename), "r") as f:
                    data = {
                        # Caches of AeroSandbox 4 have "alpha"
                        ("alpha_deg" if k == "alpha" else k): np.array(v)
                        for k, v in json.load(f).items()
                    }
            except FileNotFoundError:
                pass

        ### Analyze airfoil with XFoil, if needed
        if data is None:
            ### If a cache filename is given, ensure that the directory exists.
            if cache_filename is not None:
                cache_directory = os.path.dirname(cache_filename)
                if cache_directory:  # Empty for a bare filename (current directory).
                    os.makedirs(cache_directory, exist_ok=True)

            from aerosandbox.aerodynamics.aero_2D import XFoil

            def get_run_data(
                Re,
            ):  # Get the data for an XFoil alpha sweep at one specific Re.
                run_data = XFoil(airfoil=self, Re=Re, **xfoil_kwargs).alpha(
                    alpha_deg=alphas_deg
                )
                run_data["Re"] = Re * np.ones_like(run_data["alpha_deg"])
                return run_data  # Data is a dict where keys are figures of merit [str] and values are 1D ndarrays.

            from tqdm import tqdm

            run_datas = [  # Get a list of dicts, where each dict is the result of an XFoil run at a particular Re.
                get_run_data(Re)
                for Re in tqdm(
                    Res,
                    desc=f"Running XFoil to generate polars for Airfoil '{self.name}':",
                )
            ]
            data = {  # Merge the dicts into one big database of all runs.
                k: np.concatenate(tuple([run_data[k] for run_data in run_datas]))
                for k in run_datas[0].keys()
            }

            if make_symmetric_polars:  # If the airfoil is known to be symmetric, duplicate all data across alpha.
                keys_symmetric_across_alpha = [
                    "CD",
                    "CDp",
                    "Re",
                    "Cpmin",
                    "Xcpmin",
                ]
                # Top-/bottom-surface quantities swap with each other when mirrored across alpha;
                # all remaining keys (e.g., alpha, CL, CM, Chinge) are antisymmetric.
                keys_swapped_across_alpha = {
                    "Top_Xtr": "Bot_Xtr",
                    "Bot_Xtr": "Top_Xtr",
                    "Top_Itr": "Bot_Itr",
                    "Bot_Itr": "Top_Itr",
                }

                def mirrored(k):
                    if k in keys_symmetric_across_alpha:
                        return data[k]
                    elif k in keys_swapped_across_alpha:
                        return data[keys_swapped_across_alpha[k]]
                    else:
                        return -data[k]

                data = {k: np.concatenate([v, mirrored(k)]) for k, v in data.items()}

            if (
                cache_filename is not None
            ):  # Cache the accumulated data for later use, if it doesn't already exist.
                with open(_to_write(cache_filename), "w+") as f:
                    json.dump({k: v.tolist() for k, v in data.items()}, f, indent=4)

        ### Save the raw data as an instance attribute for later use
        self.xfoil_data = data

        ### Make the interpolators for attached aerodynamics
        from aerosandbox.modeling import UnstructuredInterpolatedModel

        attached_alphas_to_use = alphas_deg[::2] if len(alphas_deg) > 20 else alphas_deg

        alpha_resample = np.concatenate(
            [
                np.linspace(-180, attached_alphas_to_use.min(), 10)[:-1],
                attached_alphas_to_use,
                np.linspace(attached_alphas_to_use.max(), 180, 10)[1:],
            ]
        )  # This is the list of points that we're going to resample from the XFoil runs for our InterpolatedModel, using an RBF.
        Re_resample = np.concatenate(
            [
                Res.min() / 10 ** np.arange(1, 5)[::-1],
                Res,
                Res.max() * 10 ** np.arange(1, 5),
            ]
        )  # This is the list of points that we're going to resample from the XFoil runs for our InterpolatedModel, using an RBF.

        x_data = {
            "alpha": data["alpha_deg"],
            "ln_Re": np.log(data["Re"]),
        }
        x_data_resample = {"alpha": alpha_resample, "ln_Re": np.log(Re_resample)}

        CL_attached_interpolator = UnstructuredInterpolatedModel(
            x_data=x_data,
            y_data=data["CL"],
            x_data_resample=x_data_resample,
            **unstructured_interpolated_model_kwargs,
        )
        log10_CD_attached_interpolator = UnstructuredInterpolatedModel(
            x_data=x_data,
            y_data=np.log10(data["CD"]),
            x_data_resample=x_data_resample,
            **unstructured_interpolated_model_kwargs,
        )
        CM_attached_interpolator = UnstructuredInterpolatedModel(
            x_data=x_data,
            y_data=data["CM"],
            x_data_resample=x_data_resample,
            **unstructured_interpolated_model_kwargs,
        )

        from aerosandbox.library.aerodynamics import transonic

        ### Determine if separated
        alpha_stall_positive = np.max(data["alpha_deg"])  # Across all Re
        alpha_stall_negative = np.min(data["alpha_deg"])  # Across all Re

        def separation_parameter(alpha, Re=0):
            """
            Positive if separated, negative if attached.

            This will be an input to a tanh() sigmoid blend via asb.numpy.blend(), so a value of 1 means the flow is
            ~90% separated, and a value of -1 means the flow is ~90% attached.
            """
            return 0.5 * np.softmax(
                alpha - alpha_stall_positive, alpha_stall_negative - alpha
            )

        ### Make the interpolators for separated aerodynamics
        from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
            airfoil_coefficients_post_stall,
        )

        CL_if_separated, CD_if_separated, CM_if_separated = (
            airfoil_coefficients_post_stall(airfoil=self, alpha_deg=alpha_resample)
        )

        CD_if_separated = CD_if_separated + np.median(data["CD"])
        # The line above effectively ensures that separated CD will never be less than attached CD. Not exactly, but generally close. A good heuristic.

        CL_separated_interpolator = UnstructuredInterpolatedModel(
            x_data=alpha_resample, y_data=CL_if_separated
        )
        log10_CD_separated_interpolator = UnstructuredInterpolatedModel(
            x_data=alpha_resample, y_data=np.log10(CD_if_separated)
        )
        CM_separated_interpolator = UnstructuredInterpolatedModel(
            x_data=alpha_resample, y_data=CM_if_separated
        )

        @renamed_arguments
        def CL_function(*, alpha_deg, Re, mach=0):
            """The lift coefficient from XFoil's data, at `alpha_deg` [deg]; see `Airfoil.generate_polars()`."""
            alpha = np.mod(alpha_deg + 180, 360) - 180  # Keep alpha in the valid range.
            CL_attached = CL_attached_interpolator(
                {
                    "alpha": alpha,
                    "ln_Re": np.log(Re),
                }
            )
            CL_separated = CL_separated_interpolator(
                alpha
            )  # Lift coefficient if separated

            CL_mach_0 = np.blend(  # Lift coefficient at mach = 0
                separation_parameter(alpha, Re), CL_separated, CL_attached
            )

            if include_compressibility_effects:
                prandtl_glauert_beta_squared_ideal = 1 - mach**2

                prandtl_glauert_beta = (
                    np.softmax(
                        prandtl_glauert_beta_squared_ideal,
                        -prandtl_glauert_beta_squared_ideal,
                        hardness=2.0,  # Empirically tuned to data
                    )
                    ** 0.5
                )

                CL = CL_mach_0 / prandtl_glauert_beta

                mach_crit = transonic.mach_crit_Korn(
                    CL=CL, t_over_c=self.max_thickness(), sweep_deg=0, kappa_A=0.95
                )

                ### Accounts approximately for the lift drop due to buffet.
                buffet_factor = np.blend(
                    40
                    * (mach - mach_crit - (0.1 / 80) ** (1 / 3) - 0.06)
                    * (mach - 1.1),
                    1,
                    transonic_buffet_lift_knockdown,
                )

                ### Accounts for the fact that theoretical CL_alpha goes from 2 * pi (subsonic) to 4 (supersonic),
                # following linearized supersonic flow on a thin airfoil.
                cla_supersonic_ratio_factor = np.blend(
                    10 * (mach - 1),
                    4 / (2 * np.pi),
                    1,
                )

                return CL * buffet_factor * cla_supersonic_ratio_factor

            else:
                return CL_mach_0

        @renamed_arguments
        def CD_function(*, alpha_deg, Re, mach=0):
            """The drag coefficient from XFoil's data, at `alpha_deg` [deg]; see `Airfoil.generate_polars()`."""
            alpha = np.mod(alpha_deg + 180, 360) - 180  # Keep alpha in the valid range.
            log10_CD_attached = log10_CD_attached_interpolator(
                {
                    "alpha": alpha,
                    "ln_Re": np.log(Re),
                }
            )
            log10_CD_separated = log10_CD_separated_interpolator(alpha)

            log10_CD_mach_0 = np.blend(
                separation_parameter(alpha, Re),
                log10_CD_separated,
                log10_CD_attached,
            )

            if include_compressibility_effects:
                CL_attached = CL_attached_interpolator(
                    {
                        "alpha": alpha,
                        "ln_Re": np.log(Re),
                    }
                )
                CL_separated = CL_separated_interpolator(alpha)

                CL_mach_0 = np.blend(
                    separation_parameter(alpha, Re), CL_separated, CL_attached
                )
                prandtl_glauert_beta_squared_ideal = 1 - mach**2

                prandtl_glauert_beta = (
                    np.softmax(
                        prandtl_glauert_beta_squared_ideal,
                        -prandtl_glauert_beta_squared_ideal,
                        hardness=2.0,  # Empirically tuned to data
                    )
                    ** 0.5
                )

                CL = CL_mach_0 / prandtl_glauert_beta

                t_over_c = self.max_thickness()

                mach_crit = transonic.mach_crit_Korn(
                    CL=CL, t_over_c=t_over_c, sweep_deg=0, kappa_A=0.92
                )
                mach_dd = mach_crit + (0.1 / 80) ** (1 / 3)
                CD_wave = np.where(
                    mach < mach_crit,
                    0,
                    np.where(
                        mach < mach_dd,
                        20 * (mach - mach_crit) ** 4,
                        np.where(
                            mach < 0.97,
                            cubic_hermite_patch(
                                mach,
                                x_a=mach_dd,
                                x_b=0.97,
                                f_a=20 * (0.1 / 80) ** (4 / 3),
                                f_b=0.8 * t_over_c,
                                dfdx_a=0.1,
                                dfdx_b=0.8 * t_over_c * 8,
                            ),
                            np.where(
                                mach < 1.1,
                                cubic_hermite_patch(
                                    mach,
                                    x_a=0.97,
                                    x_b=1.1,
                                    f_a=0.8 * t_over_c,
                                    f_b=0.8 * t_over_c,
                                    dfdx_a=0.8 * t_over_c * 8,
                                    dfdx_b=-0.8 * t_over_c * 8,
                                ),
                                np.blend(
                                    8 * 2 * (mach - 1.1) / (1.2 - 0.8),
                                    0.8 * 0.8 * t_over_c,
                                    1.2 * 0.8 * t_over_c,
                                ),
                            ),
                        ),
                    ),
                )

                # CD_wave = transonic.approximate_CD_wave(
                #     mach=mach,
                #     mach_crit=mach_crit,
                #     CD_wave_at_fully_supersonic=0.90 * self.max_thickness()
                # )

                return 10**log10_CD_mach_0 + CD_wave

            else:
                return 10**log10_CD_mach_0

        @renamed_arguments
        def CM_function(*, alpha_deg, Re, mach=0):
            """The moment coefficient from XFoil's data, at `alpha_deg` [deg]; see `Airfoil.generate_polars()`."""
            alpha = np.mod(alpha_deg + 180, 360) - 180  # Keep alpha in the valid range.
            CM_attached = CM_attached_interpolator(
                {
                    "alpha": alpha,
                    "ln_Re": np.log(Re),
                }
            )
            CM_separated = CM_separated_interpolator(alpha)

            CM_mach_0 = np.blend(
                separation_parameter(alpha, Re), CM_separated, CM_attached
            )
            if include_compressibility_effects:
                prandtl_glauert_beta_squared_ideal = 1 - mach**2

                prandtl_glauert_beta = (
                    np.softmax(
                        prandtl_glauert_beta_squared_ideal,
                        -prandtl_glauert_beta_squared_ideal,
                        hardness=2.0,  # Empirically tuned to data
                    )
                    ** 0.5
                )

                CM = CM_mach_0 / prandtl_glauert_beta

                return CM
            else:
                return CM_mach_0

        self.CL_function = CL_function
        self.CD_function = CD_function
        self.CM_function = CM_function

    @renamed_arguments
    @_takes_batches
    def get_aero_from_neuralfoil(
        self,
        *,
        alpha_deg: Vectorizable,
        Re: Vectorizable,
        mach: Vectorizable = 0.0,
        n_crit: Vectorizable = 9.0,
        xtr_upper: Vectorizable = 1.0,
        xtr_lower: Vectorizable = 1.0,
        model_size: ModelSize = "medium",
        control_surfaces: list["ControlSurface"] | None = None,
        include_360_deg_effects: bool = True,
    ) -> dict[str, Vectorizable]:
        """
        Compute this airfoil's aerodynamics at given operating conditions using NeuralFoil.

        The airfoil is normalized and converted to a KulfanAirfoil before analysis. The
        coefficients are based on the airfoil's own chord, and "CM" is about the point (0.25, 0) in
        this airfoil's original (unnormalized) coordinates.

        Parameters
        ----------
        alpha_deg : Vectorizable
            Angle of attack [degrees].
        Re : Vectorizable
            Reynolds number [dimensionless], by a length of 1 of the coordinates: for an airfoil of chord 1, as those of
            names, of the database and of `normalize()`, by its chord. So the same airfoil scaled to a chord of 2 has the
            results of the original at twice this Reynolds number. (A wing reads the coordinates as x/c, so give it
            airfoils of chord 1: its analyses warn of others.)
        mach : Vectorizable
            Mach number [dimensionless]. "CL", "CM" and "Cpmin" follow the Prandtl-Glauert rule, softened
            towards Mach 1, where the exact rule gives infinite values: at Mach 0.5, they are 1.142 times
            their values at Mach 0 (exact rule: 1.155).
        n_crit : Vectorizable
            Critical amplification factor for boundary-layer transition (e^N method). NeuralFoil follows XFoil's
            response to it, and 9 is XFoil's default. On this scale, fits to measured transition on smooth unswept wings
            give about 7 to 8.5: in flight, on light-airplane wing gloves at Reynolds numbers of 7.6 to 12.6 million,
            and in quiet wind tunnels above 1 million. At lower Reynolds numbers, fits to laminar separation bubbles
            give 8.5 to 12. The 12 to 17 of stability-theory papers are on another scale, and fits to measured drag give
            other values, since drag also carries errors other than transition. Lower values give earlier transition.
            This adds drag, except at low Reynolds numbers, where it can shorten laminar separation bubbles. At Reynolds
            numbers from 60,000 to 500,000, the lift slope within 3 degrees of zero lift comes out about 14% too steep
            at 9, in the median of 109 measured lift curves (11% with "xsmall"), and more on thin, lightly cambered
            sections. Lower values reduce that, but move laminar separation bubbles ahead of where they were measured.
        xtr_upper : Vectorizable
            Forced transition location on the upper surface, as a fraction of chord (x/c).
        xtr_lower : Vectorizable
            Forced transition location on the lower surface, as a fraction of chord (x/c).
        model_size : str
            The size of the NeuralFoil model to use: "xsmall", "small", "medium", "large", or
            "xlarge". Larger models are slower and more accurate: the mean difference in drag from
            XFoil is 3.9%, 2.3%, 1.6%, 1.1% and 0.9%, at angles of attack from -4 to 12 degrees.
            If an optimization at Reynolds numbers below about 200,000 takes many steps, or ends in
            different designs from different initial guesses, solve it with a smaller model first, and
            start the larger one from that solution. Below a Reynolds number of about 50,000, take
            "small" for that: the lift slopes of "xsmall" are far off there (12% at 30,000).
        control_surfaces : list["ControlSurface"] | None
            Control surfaces to apply to the airfoil before analysis.
        include_360_deg_effects : bool
            Whether to blend in post-stall (360-degree) aerodynamic effects. Past about 20 degrees either way, the
            results blend into those of `airfoil_coefficients_post_stall()`: the same for every airfoil, with a moment
            coefficient of 0.

        Returns
        -------
        dict[str, Vectorizable]
            A dictionary of aerodynamic outputs (e.g., "CL", "CD", "CM", "Cpmin", ...): floats if
            all inputs are scalars, and arrays otherwise.
            The boundary layer comes as flat keys `f"{side}_bl_{quantity}_{i}"`, for the sides "upper" and "lower",
            the quantities "theta", "H" and "ue/vinf", and the 32 stations i = 0 to 31 along the chord at
            `neuralfoil.bl_x_points`, such as "upper_bl_ue/vinf_7". These keys stay in all 5.x releases, and more keys
            may appear. An override of this method in a subclass, which the 3D analyses call for its sections, must
            return at least "CL", "CD" and "CM", and may return "CD_wave" (else 0) and "analysis_confidence" (else 1):
            each a number, or an array with a value for each operating point.
        """
        alpha_deg, Re, mach, n_crit, xtr_upper, xtr_lower = _as_vectors(
            alpha_deg, Re, mach, n_crit, xtr_upper, xtr_lower
        )

        ### Normalize the inputs and evaluate
        normalization_outputs = self._normalize_to_kulfan_airfoil()
        normalized_airfoil = normalization_outputs["airfoil"]
        delta_alpha = normalization_outputs["rotation_angle_deg"]
        x_translation_LE = normalization_outputs["x_translation"]
        y_translation_LE = normalization_outputs["y_translation"]
        scale = normalization_outputs["scale_factor"]

        x_translation_qc = (
            -x_translation_LE + 0.25 * (1 / scale * np.cosd(delta_alpha)) - 0.25
        )
        y_translation_qc = -y_translation_LE + 0.25 * (
            1 / scale * np.sind(-delta_alpha)
        )

        given = _given.set((self, alpha_deg, Re, mach))  # As you gave them, for `OptiSol.validity_report()`
        try:
            raw_aero = normalized_airfoil.get_aero_from_neuralfoil(
                alpha_deg=alpha_deg + delta_alpha,
                Re=Re / scale,
                mach=mach,
                n_crit=n_crit,
                xtr_upper=xtr_upper,
                xtr_lower=xtr_lower,
                model_size=model_size,
                control_surfaces=control_surfaces,
                include_360_deg_effects=include_360_deg_effects,
            )
        finally:
            _given.reset(given)

        ### Move the moment reference from the airfoil's quarter-chord point to (0.25, 0)
        # Lift and drag act along the wind axes, so first convert them to this airfoil's axes
        cos, sin = np.cosd(alpha_deg), np.sind(alpha_deg)
        CN = raw_aero["CL"] * cos + raw_aero["CD"] * sin
        CA = raw_aero["CD"] * cos - raw_aero["CL"] * sin
        CM = raw_aero["CM"] + scale * (CA * y_translation_qc - CN * x_translation_qc)
        return _Results(raw_aero | _float_results({"CM": CM}))  # The others are converted already

    @renamed_arguments
    @_drawing_style()
    def plot_polars(
        self,
        *,
        alphas_deg: np.ndarray | list[float] = np.linspace(-20, 20, 500),
        Res: np.ndarray | list[float] = 10 ** np.arange(3, 9),
        mach: float = 0.0,
        show: bool = True,
        Re_colors=None,
    ) -> None:
        """
        Plot the polar functions (CL, CD, CM, and L/D) of this airfoil.

        Requires that the polar functions (Airfoil.CL_function, etc.) exist on this instance;
        see `Airfoil.generate_polars()`.

        Parameters
        ----------
        alphas_deg : np.ndarray | list[float]
            The angles of attack to plot at [degrees].
        Res : np.ndarray | list[float]
            The Reynolds numbers to plot at [dimensionless].
        mach : float
            The Mach number to plot at [dimensionless].
        show : bool
            Whether to show the plot.
        Re_colors
            Colors to use for each Reynolds number series. If None, a default colormap is used.
        """
        import matplotlib.pyplot as plt
        import aerosandbox.tools._pretty_plots as p

        fig, ax = plt.subplots(2, 2, figsize=(8, 7))
        plt.sca(ax[0, 0])
        plt.title("Lift Coefficient")
        plt.xlabel(r"Angle of Attack $\alpha$ [deg]")
        plt.ylabel(r"Lift Coefficient $C_L$")
        p.set_ticks(5, 1, 0.5, 0.1)
        plt.sca(ax[0, 1])
        plt.title("Drag Coefficient")
        plt.xlabel(r"Angle of Attack $\alpha$ [deg]")
        plt.ylabel(r"Drag Coefficient $C_D$")
        plt.ylim(bottom=0, top=0.05)
        p.set_ticks(5, 1, 0.01, 0.002)
        plt.sca(ax[1, 0])
        plt.title("Moment Coefficient")
        plt.xlabel(r"Angle of Attack $\alpha$ [deg]")
        plt.ylabel(r"Moment Coefficient $C_m$")
        p.set_ticks(5, 1, 0.05, 0.01)
        plt.sca(ax[1, 1])
        plt.title("Lift-to-Drag Ratio")
        plt.xlabel(r"Angle of Attack $\alpha$ [deg]")
        plt.ylabel(r"Lift-to-Drag Ratio $C_L/C_D$")
        p.set_ticks(5, 1, 20, 5)

        if Re_colors is None:
            Re_colors = p.mpl.colormaps.get_cmap("rainbow")(np.linspace(0, 1, len(Res)))
            Re_colors = [p.adjust_lightness(color, 0.7) for color in Re_colors]

        for i, Re in enumerate(Res):
            kwargs = dict(alpha_deg=alphas_deg, Re=Re, mach=mach)

            plt.sca(ax[0, 0])
            plt.plot(
                alphas_deg, _polar(self.CL_function, **kwargs), color=Re_colors[i], alpha=0.7
            )

            plt.sca(ax[0, 1])
            plt.plot(
                alphas_deg, _polar(self.CD_function, **kwargs), color=Re_colors[i], alpha=0.7
            )

            plt.sca(ax[1, 0])
            plt.plot(
                alphas_deg, _polar(self.CM_function, **kwargs), color=Re_colors[i], alpha=0.7
            )

            plt.sca(ax[1, 1])
            plt.plot(
                alphas_deg,
                _polar(self.CL_function, **kwargs) / _polar(self.CD_function, **kwargs),
                color=Re_colors[i],
                alpha=0.7,
            )

        from aerosandbox.tools.string_formatting import eng_string

        plt.sca(ax[0, 0])
        plt.legend(
            title="Reynolds Number",
            labels=[eng_string(Re) for Re in Res],
            ncol=2,
            # Note: `ncol` is old syntax; preserves backwards-compatibility with matplotlib 3.5.x.
            # New matplotlib versions use `ncols` instead.
            fontsize=8,
            loc="lower right",
        )

        if show:
            p.show_plot(
                f"Polar Functions for {self.name} Airfoil",
                legend=False,
            )

    def local_camber(
        self, x_over_c: Vectorizable = np.linspace(0, 1, 101)
    ) -> Vectorizable:
        """
        Return the local camber of the airfoil at a given point or points.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations to calculate the camber at [1D array, more generally, an iterable
            of floats].

        Returns
        -------
        Vectorizable
            Local camber of the airfoil (y/c) [1D array].

        Notes
        -----
        Each surface is joined by straight lines between the airfoil's points, and holds its end points' values beyond
        them. So the result has a kink where a sample sits on one of the points, an end included: x/c = 0 at a
        normalized airfoil's leading-edge point, and x/c = 1 where a trailing-edge point lies exactly at 1. There, the
        derivatives by that point's coordinates differ on its two sides, and PyTorch and JAX pick different ones. A
        `KulfanAirfoil` has no such kinks.
        """
        upper = self.upper_coordinates()[::-1]
        lower = self.lower_coordinates()

        upper_interpolated = np.interp(
            x_over_c,
            upper[:, 0],
            upper[:, 1],
        )
        lower_interpolated = np.interp(
            x_over_c,
            lower[:, 0],
            lower[:, 1],
        )

        return (upper_interpolated + lower_interpolated) / 2

    def local_thickness(
        self, x_over_c: Vectorizable = np.linspace(0, 1, 101)
    ) -> Vectorizable:
        """
        Return the local thickness of the airfoil at a given point or points.

        Parameters
        ----------
        x_over_c : Vectorizable
            The x/c locations to calculate the thickness at [1D array, more generally, an
            iterable of floats].

        Returns
        -------
        Vectorizable
            Local thickness of the airfoil (y/c) [1D array].

        Notes
        -----
        This has kinks where a sample sits on one of the airfoil's points, its ends included, as in `local_camber()`.
        """
        upper = self.upper_coordinates()[::-1]
        lower = self.lower_coordinates()

        upper_interpolated = np.interp(
            x_over_c,
            upper[:, 0],
            upper[:, 1],
        )
        lower_interpolated = np.interp(
            x_over_c,
            lower[:, 0],
            lower[:, 1],
        )

        return upper_interpolated - lower_interpolated

    def max_camber(self, x_over_c_sample: np.ndarray = np.linspace(0, 1, 101)) -> Scalar:
        """
        Return the maximum camber of the airfoil.

        Parameters
        ----------
        x_over_c_sample : np.ndarray
            Where should the airfoil be sampled to determine the max camber?

        Returns
        -------
        Scalar
            The maximum camber, as a fraction of chord.

        Notes
        -----
        This is the largest of the samples of a piecewise-linear interpolation of the coordinates. So its derivatives
        jump wherever the largest sample moves from one point to the next. In an optimization, use a `KulfanAirfoil`,
        whose maximum is that of its smooth curve.
        """
        return np.max(self.local_camber(x_over_c=x_over_c_sample))

    def max_thickness(
        self, x_over_c_sample: np.ndarray = np.linspace(0, 1, 101)
    ) -> Scalar:
        """
        Return the maximum thickness of the airfoil.

        Parameters
        ----------
        x_over_c_sample : np.ndarray
            Where should the airfoil be sampled to determine the max thickness?

        Returns
        -------
        Scalar
            The maximum thickness, as a fraction of chord.

        Notes
        -----
        This is the largest of the samples of a piecewise-linear interpolation of the coordinates. So its derivatives
        jump wherever the largest sample moves from one point to the next. In an optimization, use a `KulfanAirfoil`,
        whose maximum is that of its smooth curve.
        """
        return np.max(self.local_thickness(x_over_c=x_over_c_sample))

    def draw(  # ty: ignore[incompatible-method-override]  # On purpose: its own options, not those of `Polygon.draw()`
        self, draw_mcl=False, draw_markers=True, backend: Literal["matplotlib", "plotly"] = "matplotlib", show=True
    ) -> "matplotlib.axes.Axes | plotly.graph_objects.Figure | None":
        """
        Draw the airfoil object.

        Parameters
        ----------
        draw_mcl : bool
            Should we draw the mean camber line (MCL)?
        draw_markers : bool
            Should we draw a marker at each vertex?
        backend : str
            Which backend should we use? "plotly" or "matplotlib".
        show : bool
            Should we show the plot?

        Returns
        -------
        matplotlib.axes.Axes | plotly.graph_objects.Figure | None
            With Matplotlib, the axes drawn on: the current ones. With Plotly, the figure if `show=False`, else None
            (so that a notebook shows it once).
        """
        if backend not in ("matplotlib", "plotly"):
            raise ValueError(f'`backend` must be "matplotlib" or "plotly", not {backend!r}.')
        x = np.reshape(np.array(self.x()), -1)
        y = np.reshape(np.array(self.y()), -1)
        if draw_mcl:
            x_mcl = np.linspace(np.min(x), np.max(x), len(x))
            y_mcl = self.local_camber(x_mcl)

        if backend == "matplotlib":
            with _drawing_style():
                import matplotlib.pyplot as plt
                import aerosandbox.tools._pretty_plots as p

                ax = plt.gca()
                color = "#280887"
                plt.plot(x, y, ".-" if draw_markers else "-", zorder=11, color=color)
                plt.fill(x, y, zorder=10, color=color, alpha=0.2)
                if draw_mcl:
                    plt.plot(x_mcl, y_mcl, "-", zorder=4, color=color, alpha=0.4)
                plt.axis("equal")
                if show:
                    p.show_plot(
                        title=f"{self.name} Airfoil",
                        xlabel=r"$x/c$",
                        ylabel=r"$y/c$",
                    )
                return ax

        else:  # "plotly"
            from aerosandbox.visualization.plotly import go

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers" if draw_markers else "lines",
                    name="Airfoil",
                    fill="toself",
                    line=dict(color="blue"),
                ),
            )
            if draw_mcl:
                fig.add_trace(
                    go.Scatter(
                        x=x_mcl,
                        y=y_mcl,
                        mode="lines",
                        name="Mean Camber Line (MCL)",
                        line=dict(color="navy"),
                    )
                )
            fig.update_layout(
                xaxis_title="x/c",
                yaxis_title="y/c",
                yaxis=dict(scaleanchor="x", scaleratio=1),
                title=f"{self.name} Airfoil",
            )
            if show:
                fig.show()
                return None
            return fig

    def x(self) -> np.ndarray:
        """
        Return the x coordinates of the airfoil.

        Equivalent to Airfoil.coordinates[:,0].
        """
        return self._known_coordinates()[:, 0]

    def y(self) -> np.ndarray:
        """
        Return the y coordinates of the airfoil.

        Equivalent to Airfoil.coordinates[:,1].
        """
        return self._known_coordinates()[:, 1]

    def _known_coordinates(self) -> Array:
        """The coordinates; a `ValueError` that says why if there are none (also an `AttributeError`, for properties)."""
        coordinates = self.coordinates
        if coordinates is None:
            raise _NoValue(
                f"Airfoil '{self.name}' has no coordinates: its name is neither a 4-digit NACA airfoil nor in the "
                "UIUC airfoil database. Pass its coordinates, or the path of its *.dat file, as `coordinates`."
            )
        return coordinates

    def LE_index(self) -> int:
        """
        Return the index of the leading edge point in the airfoil coordinates.
        """
        x = self.x()
        index = np.known_value(np.argmin(x))
        if index is not None:
            return int(index)

        def decide(x) -> int:
            if not np.is_number(x):  # In a batch of `vmap()`, or without values, as in `jax.jit()`
                raise NotImplementedError(
                    f"The leading edge of the airfoil '{self.name}' is not known: its x coordinates have no values, as in "
                    "`jax.jit()` or while a CUDA graph is captured, or the airfoils of a batch have their leading edges at "
                    "different points. So it cannot be repaneled, nor blended with another airfoil (as by "
                    "`Wing.subdivide_sections()`). Decide it at one design, with `np.hold_at(f, *reference)`. In a batch, "
                    "give them the same x coordinates, such as with `KulfanAirfoil.to_airfoil()`; or use a loop."
                )
            return int(np.argmin(x))

        return hold(decide, x, message=f"which point of the airfoil '{self.name}' is its leading edge")

    def lower_coordinates(self) -> np.ndarray:
        """
        Return an Nx2 ndarray of [x, y] coordinates describing the lower surface of the airfoil.

        Order is from the leading edge to the trailing edge.

        Includes the leading edge point; be careful about duplicates if using this method in
        conjunction with Airfoil.upper_coordinates().
        """
        return self._known_coordinates()[self.LE_index() :, :]

    def upper_coordinates(self) -> np.ndarray:
        """
        Return an Nx2 ndarray of [x, y] coordinates describing the upper surface of the airfoil.

        Order is from the trailing edge to the leading edge.

        Includes the leading edge point; be careful about duplicates if using this method in
        conjunction with Airfoil.lower_coordinates().
        """
        return self._known_coordinates()[: self.LE_index() + 1, :]

    def LE_radius(self, softness: float | None = None):
        """
        Return the leading-edge radius of the airfoil: that of a circle through its leading-edge
        point and the points on both sides of it.

        This is accurate if there are many smooth points at the leading edge. If the coordinates are
        coarse or noisy, use `Airfoil.to_kulfan_airfoil().LE_radius()`, which fits a smooth shape to
        all points.

        Parameters
        ----------
        softness : float | None
            Has no effect, and works until version 6: leave it out.
        """
        _warn_if_softness(softness)
        LE_index = self.LE_index()

        # The three points closest to the leading edge
        LE_points = self._known_coordinates()[LE_index - 1 : LE_index + 2, :]

        # Make these 3 points into a triangle; these are the vectors representing edges
        edge_vectors = LE_points - np.roll(LE_points, 1, axis=0)
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)

        # Now use a variant of Heron's formula for the circumcircle diameter
        a = edge_lengths[0]
        b = edge_lengths[1]
        c = edge_lengths[2]

        s = (a + b + c) / 2

        diameter = (a * b * c) / (2 * np.sqrt(s * (s - a) * (s - b) * (s - c)))

        return diameter / 2

    @property
    def TE_thickness(self) -> Scalar:
        """
        The thickness of the trailing edge of the airfoil.
        """
        coordinates = self._known_coordinates()
        return np.linalg.norm(coordinates[0, :] - coordinates[-1, :])

    def TE_angle_deg(self) -> Scalar:
        """
        Return the trailing edge angle of the airfoil, in degrees.
        """
        coordinates = self._known_coordinates()
        upper_TE_vec = coordinates[0, :] - coordinates[1, :]
        lower_TE_vec = coordinates[-1, :] - coordinates[-2, :]

        return np.arctan2d(
            upper_TE_vec[0] * lower_TE_vec[1] - upper_TE_vec[1] * lower_TE_vec[0],
            upper_TE_vec[0] * lower_TE_vec[0] + upper_TE_vec[1] * lower_TE_vec[1],
        )

    # def LE_radius(self) -> float:
    #     """
    #     Gives the approximate leading edge radius of the airfoil, in chord-normalized units.
    #     """ # TODO finish me

    def repanel(
        self,
        n_points_per_side: int = 100,
        spacing_function_per_side=np.cosspace,
    ) -> "Airfoil":
        """
        Return a repaneled copy of the airfoil with cosine-spaced coordinates on each surface.

        The new points are on a cubic spline through the old ones. If this spline is far from the
        straight lines between the old points (by more than 1% of the length of the surface), the
        airfoil is a polygon, such as a flat plate, and the new points are on these lines. This is also
        so for smooth airfoils with very few points (up to about 7 on each side), as they look the same.

        Parameters
        ----------
        n_points_per_side : int
            Number of points per side (upper and lower) of the airfoil.

            Note: The number of points defining the final airfoil will be
            `n_points_per_side * 2 - 1`, since one point (the leading edge point) is shared by
            both the upper and lower surfaces.
        spacing_function_per_side
            Determines how to space the points on each side of the airfoil. Can be `np.linspace`
            or `np.cosspace`, or any other function of the call signature `f(a, b, n)` that
            returns a spaced array of `n` points between `a` and `b`.

        Returns
        -------
        Airfoil
            A copy of the airfoil with the new coordinates.
        """
        (upper, _), (lower, _) = self._resample_sides(
            n_points_per_side, spacing_function_per_side
        )
        return Airfoil(
            name=self.name,
            coordinates=np.concatenate((upper, lower[1:, :]), axis=0),
        )

    def _resample_sides(
        self, n_points_per_side: int = 100, spacing_function_per_side=np.cosspace
    ) -> list[tuple[np.ndarray, bool]]:
        """
        Do the work of `repanel()`. For each side, return the new points, and whether they are on straight lines.

        The first side is the upper one, from the trailing edge; the other one starts at the leading edge.
        """
        old_upper_coordinates = (
            self.upper_coordinates()
        )  # Note: includes leading edge point, be careful about duplicates
        old_lower_coordinates = (
            self.lower_coordinates()
        )  # Note: includes leading edge point, be careful about duplicates

        # Find the streamwise distances between coordinates, assuming linear interpolation
        upper_distances_between_points = np.linalg.norm(
            np.diff(old_upper_coordinates, axis=0), axis=1
        )
        lower_distances_between_points = np.linalg.norm(
            np.diff(old_lower_coordinates, axis=0), axis=1
        )
        upper_distances_from_TE = np.concatenate(
            ([0], np.cumsum(upper_distances_between_points))
        )
        lower_distances_from_LE = np.concatenate(
            ([0], np.cumsum(lower_distances_between_points))
        )

        gaps = np.concatenate([np.diff(upper_distances_from_TE), np.diff(lower_distances_from_LE)])
        if not np.is_symbolic(gaps) and np.any(gaps <= 0):
            raise ValueError(
                "It looks like your Airfoil has a duplicate point. Try removing the duplicate point and "
                "re-running Airfoil.repanel()."
            )

        def resample(coordinates, distances, bc_type, upper):
            new_distances = spacing_function_per_side(
                0, distances[-1], n_points_per_side
            )
            on_spline = np.interpolate_cubic(
                new_distances, distances, coordinates, bc_type
            )
            on_lines = np.stack(
                [
                    np.interp(new_distances, distances, coordinates[:, i])
                    for i in (0, 1)
                ],
                axis=1,
            )
            # At corners between few points, splines overshoot far: the rule of the charts, `_chart.is_polygon()`
            import numpy as onp

            from aerosandbox.geometry._chart import is_polygon

            def decide(points):
                points = onp.asarray(points, dtype=float)
                return is_polygon(points[::-1] if upper else points, upper)

            polygon = bool(
                hold(decide, coordinates, message=f"whether the points of the airfoil '{self.name}' are the corners of a polygon")
            )
            return (on_lines if polygon else on_spline), polygon

        new_upper = resample(
            old_upper_coordinates,
            upper_distances_from_TE,
            bc_type=((2, (0, 0)), (1, (0, -1))),
            upper=True,
        )
        new_lower = resample(
            old_lower_coordinates,
            lower_distances_from_LE,
            bc_type=((1, (0, -1)), (2, (0, 0))),
            upper=False,
        )

        return [new_upper, new_lower]

    @overload
    def normalize(self, return_dict: Literal[False] = False) -> "Airfoil": ...

    @overload
    def normalize(self, return_dict: Literal[True]) -> dict[str, Any]: ...

    @overload
    def normalize(self, return_dict: bool) -> "Airfoil | dict[str, Any]": ...

    def normalize(
        self,
        return_dict: bool = False,
    ) -> "Airfoil | dict[str, Any]":
        """
        Return a copy of the Airfoil with a normalized set of `coordinates`.

        The new coordinates are such that:

        - The leading edge (LE) is at (0, 0)
        - The trailing edge (TE) is at (1, 0)
        - The chord length is equal to 1

        The trailing-edge (TE) point is defined as the midpoint of the line segment connecting
        the first and last coordinate points (the upper- and lower-surface TE points,
        respectively). The TE point is not necessarily one of the original points in the airfoil
        coordinates (`Airfoil.coordinates`); in general, it will not be one of the points if the
        TE thickness is nonzero.

        The leading-edge (LE) point is defined as the coordinate point with the largest Euclidean
        distance from the trailing edge. (In other words, if you were to center a circle on the
        trailing edge and progressively grow it, what's the last coordinate point that it would
        intersect?) The LE point is always one of the original points in the airfoil coordinates.

        The chord is defined as the Euclidean distance between the LE and TE points.

        Coordinate modifications to achieve the constraints described above (LE at origin, TE at
        (1, 0), and chord of 1) are done by means of a translation and rotation.

        Parameters
        ----------
        return_dict : bool
            Determines the output type of the function.

            - If `False` (default), returns a copy of the Airfoil with the new coordinates.
            - If `True`, returns a dictionary with keys:

                - "airfoil": a copy of the Airfoil with the new coordinates

                - "x_translation": the amount by which the airfoil's LE was translated in the
                  x-direction

                - "y_translation": the amount by which the airfoil's LE was translated in the
                  y-direction

                - "scale_factor": the amount by which the airfoil was scaled (if >1, the airfoil
                  had to get bigger)

                - "rotation_angle_deg": the angle (in degrees) by which the airfoil was rotated about
                  the LE. Sign convention is that positive angles rotate the airfoil
                  counter-clockwise.

              All of these values represent the "required change", e.g.:

                - "x_translation" is the amount by which the airfoil's LE had to be translated
                  in the x-direction to get it to the origin.

                - "rotation_angle_deg" is the angle (in degrees) by which the airfoil had to be
                  rotated (CCW).

        Returns
        -------
        Airfoil | dict[str, Any]
            Depending on the value of `return_dict`, either:

            - A copy of the airfoil with the new coordinates (default), or

            - A dictionary with keys "airfoil", "x_translation", "y_translation",
              "scale_factor", and "rotation_angle_deg". See the documentation for the `return_dict`
              parameter for more information.
        """

        ### Step 1: Translate so that the LE point is at (0, 0).
        x_te = (self.x()[0] + self.x()[-1]) / 2
        y_te = (self.y()[0] + self.y()[-1]) / 2

        # The farthest point from the trailing edge, by the square of the distance: its square root, at the trailing
        # edge's own points 0, would have an infinite slope there, and the zeros by which they reach the result times
        # it would be NaN in PyTorch and JAX.
        squared_distance_to_te = (self.x() - x_te) ** 2 + (self.y() - y_te) ** 2

        le_index = np.argmax(squared_distance_to_te)

        x_translation = -self.x()[le_index]
        y_translation = -self.y()[le_index]

        newfoil = self.translate(
            translate_x=x_translation,
            translate_y=y_translation,
        )

        ### Step 2: Scale so that the chord length is 1.
        scale_factor = 1 / squared_distance_to_te[le_index] ** 0.5

        newfoil = newfoil.scale(
            scale_x=scale_factor,
            scale_y=scale_factor,
        )

        ### Step 3: Rotate so that the trailing edge is at (1, 0).

        x_te = (newfoil.x()[0] + newfoil.x()[-1]) / 2
        y_te = (newfoil.y()[0] + newfoil.y()[-1]) / 2

        rotation_angle = -np.arctan2(y_te, x_te)

        newfoil = newfoil.rotate(
            angle=rotation_angle,
        )

        if not return_dict:
            return newfoil
        else:
            return _Results(
                {
                    "airfoil": newfoil,
                    "x_translation": x_translation,
                    "y_translation": y_translation,
                    "scale_factor": scale_factor,
                    "rotation_angle_deg": np.degrees(rotation_angle),
                }
            )

    @renamed_arguments
    def add_control_surface(
        self,
        *,
        deflection_deg: Scalar = 0.0,
        hinge_point_x: Scalar = 0.75,
        modify_coordinates: bool = True,
        modify_polars: bool = True,
    ) -> "Airfoil":
        """
        Return a version of the airfoil with a trailing-edge control surface added.

        The control surface is added at a given hinge point. Implicitly repanels the airfoil as
        part of this operation.

        Parameters
        ----------
        deflection_deg : Scalar
            Deflection angle [degrees]. Downwards-positive.
        hinge_point_x : Scalar
            Chordwise location of the hinge, as a fraction of chord (x/c).
        modify_coordinates : bool
            Whether to modify the airfoil coordinates to reflect the control surface deflection.
        modify_polars : bool
            Whether to modify the airfoil's polar functions (if they exist) to reflect the
            control surface deflection. The changes come from NeuralFoil, for this airfoil (or for a
            NACA 0012, if this airfoil has no coordinates). The modified functions take `alpha_deg`, `Re` and `mach`
            by name, as those of `generate_polars()`.

        Returns
        -------
        Airfoil
            An Airfoil object with the new control deflection.
        """
        _one_shape(
            " (For a wing, `AeroBuildup` takes arrays of the deflections of its control surfaces.)",
            deflection_deg=deflection_deg,
            hinge_point_x=hinge_point_x,
        )
        deflection_deg, hinge_point_x = np.adopt(deflection_deg), np.adopt(hinge_point_x)
        if modify_coordinates:
            # Find the hinge point
            hinge_point_y = np.where(
                deflection_deg > 0,
                self.local_camber(hinge_point_x)
                - self.local_thickness(hinge_point_x) / 2,
                self.local_camber(hinge_point_x)
                + self.local_thickness(hinge_point_x) / 2,
            )

            # hinge_point_y = self.local_camber(hinge_point_x)
            hinge_point = np.reshape(np.array([hinge_point_x, hinge_point_y]), (1, 2))

            def is_behind_hinge(xy: np.ndarray) -> np.ndarray:
                return (xy[:, 0] - hinge_point_x) * np.cosd(deflection_deg / 2) - (
                    xy[:, 1] - hinge_point_y
                ) * np.sind(deflection_deg / 2) > 0

            # The sides of the coordinates: a `KulfanAirfoil`'s own `upper_coordinates()` samples its shape at 101 points
            orig_u = Airfoil.upper_coordinates(self)
            orig_l = Airfoil.lower_coordinates(self)[1:, :]

            rotation_matrix = np.rotation_matrix_2D(
                angle=-np.radians(deflection_deg),
            )

            def T(xy):
                return np.transpose(xy)

            hinge_point_u = np.tile(hinge_point, (np.length(orig_u), 1))
            hinge_point_l = np.tile(hinge_point, (np.length(orig_l), 1))

            rot_u = T(rotation_matrix @ T(orig_u - hinge_point_u)) + hinge_point_u
            rot_l = T(rotation_matrix @ T(orig_l - hinge_point_l)) + hinge_point_l

            coordinates_x = np.concatenate(
                [
                    np.where(is_behind_hinge(rot_u), rot_u[:, 0], orig_u[:, 0]),
                    np.where(is_behind_hinge(rot_l), rot_l[:, 0], orig_l[:, 0]),
                ]
            )
            coordinates_y = np.concatenate(
                [
                    np.where(is_behind_hinge(rot_u), rot_u[:, 1], orig_u[:, 1]),
                    np.where(is_behind_hinge(rot_l), rot_l[:, 1], orig_l[:, 1]),
                ]
            )

            coordinates = np.stack([coordinates_x, coordinates_y], axis=1)
        else:
            coordinates = self.coordinates

        new_airfoil = Airfoil(
            name=self.name,
            coordinates=coordinates,
        )

        ### Polar functions only exist on Airfoils created via the deprecated constructor keyword arguments (or via
        ### Airfoil.generate_polars()); carry them over only if they exist.
        has_polar_functions = all(
            hasattr(self, f"{coefficient}_function")
            for coefficient in ["CL", "CD", "CM"]
        )

        if has_polar_functions:
            if modify_polars:
                from aerosandbox.geometry.wing import ControlSurface

                # Polar functions can exist without coordinates; then, use the changes of a typical airfoil.
                section = self if self.coordinates is not None else Airfoil("naca0012")
                surface = ControlSurface(
                    deflection_deg=deflection_deg, hinge_point=hinge_point_x
                )

                def aero_with_and_without_deflection(alpha_deg, Re, mach):
                    """The aerodynamics with and without the deflection, from NeuralFoil."""
                    inputs = [alpha_deg, Re, mach]
                    is_grid = any(
                        isinstance(x, np.ndarray) and np.ndim(x) > 1 for x in inputs
                    )
                    if is_grid:  # NeuralFoil takes 1D arrays only
                        inputs = np.broadcast_arrays(*inputs)
                        shape = inputs[0].shape
                        inputs = [np.reshape(x, -1) for x in inputs]

                    aeros = [
                        section.get_aero_from_neuralfoil(
                            alpha_deg=inputs[0],
                            Re=inputs[1],
                            mach=inputs[2],
                            control_surfaces=surfaces,
                        )
                        for surfaces in ([surface], [])
                    ]
                    if is_grid:
                        aeros = [
                            {k: np.reshape(aero[k], shape) for k in ("CL", "CD", "CM")}
                            for aero in aeros
                        ]
                    return aeros

                @renamed_arguments
                def CL_function(*, alpha_deg: float, Re: float, mach: float = 0.0) -> float:
                    deflected, clean = aero_with_and_without_deflection(alpha_deg, Re, mach)
                    return (
                        _polar(self.CL_function, alpha_deg, Re, mach)
                        + deflected["CL"]
                        - clean["CL"]
                    )

                @renamed_arguments
                def CD_function(*, alpha_deg: float, Re: float, mach: float = 0.0) -> float:
                    deflected, clean = aero_with_and_without_deflection(alpha_deg, Re, mach)
                    return (
                        _polar(self.CD_function, alpha_deg, Re, mach)
                        * deflected["CD"]
                        / clean["CD"]
                    )

                @renamed_arguments
                def CM_function(*, alpha_deg: float, Re: float, mach: float = 0.0) -> float:
                    deflected, clean = aero_with_and_without_deflection(alpha_deg, Re, mach)
                    return (
                        _polar(self.CM_function, alpha_deg, Re, mach)
                        + deflected["CM"]
                        - clean["CM"]
                    )

            else:
                CL_function = self.CL_function
                CD_function = self.CD_function
                CM_function = self.CM_function

            new_airfoil.CL_function = CL_function
            new_airfoil.CD_function = CD_function
            new_airfoil.CM_function = CM_function

        return new_airfoil

    def set_TE_thickness(
        self,
        thickness: Scalar = 0.0,
    ) -> "Airfoil":
        """
        Create a modified copy of the Airfoil that has a specified trailing-edge thickness.

        Note that the trailing-edge thickness is given nondimensionally (e.g., as a fraction of
        chord).

        Parameters
        ----------
        thickness : Scalar
            The target trailing-edge thickness, given nondimensionally (e.g., as a fraction of
            chord).

        Returns
        -------
        Airfoil
            The modified airfoil.
        """
        thickness = np.adopt(thickness)

        ### Compute existing trailing-edge properties
        coordinates = self._known_coordinates()
        x_gap = coordinates[0, 0] - coordinates[-1, 0]
        y_gap = coordinates[0, 1] - coordinates[-1, 1]

        s_adjustment = (thickness - self.TE_thickness) / 2

        ### Determine how much the trailing edge should move by in X and Y: along its gap, or if it has none, in Y.
        is_open = (x_gap != 0) | (y_gap != 0)
        s_gap = np.where(is_open, x_gap**2 + y_gap**2, 1) ** 0.5
        x_adjustment = np.where(is_open, s_adjustment * x_gap / s_gap, 0)
        y_adjustment = np.where(is_open, s_adjustment * y_gap / s_gap, s_adjustment)

        ### Decompose the existing airfoil coordinates to upper and lower sides, and x and y.
        upper = self.upper_coordinates()
        upper_x = upper[:, 0]
        upper_y = upper[:, 1]

        le_x = upper_x[-1]

        lower = self.lower_coordinates()[1:]
        lower_x = lower[:, 0]
        lower_y = lower[:, 1]

        te_x = (upper_x[0] + lower_x[-1]) / 2

        ### Create modified versions of the upper and lower coordinates
        new_upper = np.stack(
            arrays=[
                upper_x + x_adjustment * (upper_x - le_x) / (te_x - le_x),
                upper_y + y_adjustment * (upper_x - le_x) / (te_x - le_x),
            ],
            axis=1,
        )
        new_lower = np.stack(
            arrays=[
                lower_x - x_adjustment * (lower_x - le_x) / (te_x - le_x),
                lower_y - y_adjustment * (lower_x - le_x) / (te_x - le_x),
            ],
            axis=1,
        )

        ### If the desired thickness is zero, ensure that is precisely reached.
        if np.is_number(thickness) and thickness == 0:
            new_lower[-1] = new_upper[0]

        ### Combine the upper and lower surface coordinates into a single array.
        new_coordinates = np.concatenate([new_upper, new_lower], axis=0)

        ### Return a new Airfoil with the desired coordinates.
        return Airfoil(name=self.name, coordinates=new_coordinates)

    def scale(
        self,
        scale_x: Scalar = 1.0,
        scale_y: Scalar = 1.0,
    ) -> "Airfoil":
        """
        Scale an Airfoil about the origin.

        Parameters
        ----------
        scale_x : Scalar
            Amount to scale in the x-direction.
        scale_y : Scalar
            Amount to scale in the y-direction. Scaling by a negative y-value will result in
            coordinates being re-ordered such that the order of the coordinates is still correct
            (i.e., starts from the upper-surface trailing edge, continues along the upper surface
            to the nose, then continues along the lower surface to the trailing edge).

        Returns
        -------
        Airfoil
            A copy of the Airfoil with appropriate scaling applied.
        """
        _one_shape(scale_x=scale_x, scale_y=scale_y)
        coordinates = np.stack([self.x(), self.y()], axis=1)

        if not (np.is_number(scale_x) and scale_x >= 0):
            i = self.LE_index()  # The leading edge becomes the trailing edge
            # If the old trailing edge was closed, its two points are one at the new leading edge. (If the sign of the scale is
            # not known yet, the number of points cannot depend on it.)
            is_unknown = np.is_symbolic(scale_x)
            is_closed = is_unknown or np.allclose(coordinates[0], coordinates[-1])
            reordered = np.concatenate(
                [coordinates[i::-1], coordinates[i:][::-1][int(is_closed) :]]
            )
            if is_unknown:
                coordinates = np.where(np.less(scale_x, 0), reordered, coordinates)
            elif scale_x < 0:
                coordinates = reordered

        coordinates = np.where(np.less(scale_y, 0), coordinates[::-1], coordinates)
        coordinates = coordinates * np.array([scale_x, scale_y])

        return Airfoil(
            name=self.name,
            coordinates=coordinates,
        )

    def translate(
        self,
        translate_x: Scalar = 0.0,
        translate_y: Scalar = 0.0,
    ) -> "Airfoil":
        """
        Translate an Airfoil by a given amount.

        Parameters
        ----------
        translate_x : Scalar
            Amount to translate in the x-direction.
        translate_y : Scalar
            Amount to translate in the y-direction.

        Returns
        -------
        Airfoil
            The translated Airfoil.
        """
        _one_shape(translate_x=translate_x, translate_y=translate_y)
        x = self.x() + np.adopt(translate_x)
        y = self.y() + np.adopt(translate_y)

        return Airfoil(name=self.name, coordinates=np.stack((x, y), axis=1))

    def rotate(
        self, angle: Scalar, x_center: Scalar = 0.0, y_center: Scalar = 0.0
    ) -> "Airfoil":
        """
        Rotate the airfoil counterclockwise by the specified angle, in radians.

        Rotates about the point (x_center, y_center), which is (0, 0) by default.

        Parameters
        ----------
        angle : Scalar
            Angle to rotate, counterclockwise, in radians.
        x_center : Scalar
            The x-coordinate of the center of rotation.
        y_center : Scalar
            The y-coordinate of the center of rotation.

        Returns
        -------
        Airfoil
            The rotated Airfoil.
        """
        _one_shape(angle=angle, x_center=x_center, y_center=y_center)

        coordinates = np.copy(self._known_coordinates())

        ### Translate
        translation = np.array([x_center, y_center])
        coordinates -= translation

        ### Rotate
        rotation_matrix = np.rotation_matrix_2D(
            angle=angle,
        )
        coordinates = (rotation_matrix @ coordinates.T).T

        ### Translate
        coordinates += translation

        return Airfoil(name=self.name, coordinates=coordinates)

    def blend_with_another_airfoil(
        self,
        airfoil: "Airfoil",
        blend_fraction: Scalar = 0.5,
        n_points_per_side: int = 100,
    ) -> "Airfoil":
        """
        Blend this airfoil with another airfoil.

        Merges both the coordinates and the aerodynamic functions. The coordinates are blended at the same x/c of each
        side (from its own leading edge to its own trailing edge), on the curves through the airfoils' points, as a wing
        joins two airfoils (see `Wing`): 30% of the chord of one with 30% of the other.

        Parameters
        ----------
        airfoil : Airfoil
            The other airfoil to blend with.
        blend_fraction : Scalar
            The fraction of the other airfoil to use when blending. Defaults to 0.5 (50%).

            * A blend fraction of 0 will return an identical airfoil to this one (self).

            * A blend fraction of 1 will return an identical airfoil to the other one (`airfoil`
              parameter).

            * If it is an optimization variable, the result is a KulfanAirfoil.
        n_points_per_side : int
            The number of points per side of the blend, at the same x/c of both, cosine-spaced in x/c (evenly in
            the angle of their curves, so dense at the nose and the trailing edge; see `aerosandbox.geometry._chart`).

        Returns
        -------
        Airfoil
            A new airfoil that is a blend of this airfoil and another one.
        """
        _one_shape(blend_fraction=blend_fraction)
        if (
            np.library_of(blend_fraction) == "unsolved"
        ):  # Coordinates can't be variables
            from aerosandbox.geometry.airfoil.kulfan_airfoil import _VariableBlend

            return _VariableBlend(self, airfoil, blend_fraction)

        from aerosandbox.geometry._chart import chart_of, spaced

        self._known_coordinates(), airfoil._known_coordinates()  # (Their errors, if they have none)
        foil_a, foil_b = spaced([chart_of(self), chart_of(airfoil)], n_points_per_side)
        name = _blend_name(self.name, airfoil.name, blend_fraction)
        coordinates = foil_a + np.adopt(blend_fraction) * (foil_b - foil_a)  # A tensor, as one with NumPy's arrays

        return Airfoil(
            name=name,
            coordinates=coordinates,
        )

    # def normalize(self):
    #     pass  # TODO finish me

    def write_dat(
        self,
        filepath: Path | str | None = None,
        include_name: bool = True,
    ) -> str:
        """
        Write a .dat file corresponding to this airfoil to a filepath.

        Parameters
        ----------
        filepath : Path | str | None
            Filepath (including the filename and .dat extension). If None, this function returns
            the .dat file as a string.
        include_name : bool
            Should the name be included in the .dat file? (In a standard *.dat file, it usually
            is.)

        Returns
        -------
        str
            The .dat file contents, as a string. (If `filepath` is given, the contents are also
            written to disk.)
        """
        contents = []

        if include_name:
            contents += [self.name]

        contents += ["%f %f" % tuple(coordinate) for coordinate in self._known_coordinates()]

        string = "\n".join(contents)

        if filepath is not None:
            with open(_to_write(filepath), "w+") as f:
                f.write(string)

        return string

    # def get_xfoil_data(self,
    #                    a_start: float = -6,
    #                    a_end: float = 12,
    #                    a_step: float = 0.5,
    #                    a_init: float = 0,
    #                    Re_start: float = 1e4,
    #                    Re_end: float = 1e7,
    #                    n_Res: int = 30,
    #                    mach: float = 0,
    #                    max_iter: int = 20,
    #                    repanel: bool = False,
    #                    parallel: bool = True,
    #                    verbose: bool = True,
    #                    ):
    #     """ # TODO finish docstring
    #     Calculates aerodynamic performance data for a particular airfoil with XFoil.
    #     Does a 2D grid sweep of the alpha-Reynolds space at a particular Mach number.
    #     Populates two new instance variables:
    #         * self.xfoil_data_1D: A dict of XFoil data at all calculated operating points (1D arrays, NaNs removed)
    #         * self.xfoil_data_2D: A dict of XFoil data at all calculated operating points (2D arrays, NaNs present)
    #     :param a_start: Lower bound of angle of attack [deg]
    #     :param a_end: Upper bound of angle of attack [deg]
    #     :param a_step: Angle of attack increment size [deg]
    #     :param a_init: Angle of attack to initialize runs at. Should solve easily (0 recommended) [deg]
    #     :param Re_start: Reynolds number to begin sweep at. [unitless]
    #     :param Re_end: Reynolds number to end sweep at. [unitless]
    #     :param n_Res: Number of Reynolds numbers to sweep. Points are log-spaced.
    #     :param mach: Mach number to sweep at.
    #     :param max_iter: Maximum number of XFoil iterations per op-point.
    #     :param repanel: Should we interally repanel the airfoil within XFoil before running? [boolean]
    #         Consider disabling this if you try to do optimization based on this data (for smoothness reasons).
    #         Otherwise, it's generally a good idea to leave this on.
    #     :param parallel: Should we run in parallel? Generally results in significant speedup, but might not run
    #         correctly on some machines. Disable this if it's a problem. [boolean]
    #     :param verbose: Should we do verbose output? [boolean]
    #     :return: self (in-place operation that creates self.xfoil_data_1D and self.xfoil_data_2D)
    #     """
    #     assert a_init > a_start
    #     assert a_init < a_end
    #     assert Re_start < Re_end
    #     assert n_Res >= 1
    #     assert mach >= 0
    #
    #     Res = np.logspace(np.log10(Re_start), np.log10(Re_end), n_Res)
    #
    #     def get_xfoil_data_at_Re(Re):
    #
    #         import aerosandbox.numpy as np  # needs to be imported here to support parallelization
    #
    #         run_data_upper = self.xfoil_aseq(
    #             a_start=a_init + a_step,
    #             a_end=a_end,
    #             a_step=a_step,
    #             Re=Re,
    #             repanel=repanel,
    #             max_iter=max_iter,
    #             M=mach,
    #             reset_bls=True,
    #         )
    #         run_data_lower = self.xfoil_aseq(
    #             a_start=a_init,
    #             a_end=a_start,
    #             a_step=-a_step,
    #             Re=Re,
    #             repanel=repanel,
    #             max_iter=max_iter,
    #             M=mach,
    #             reset_bls=True,
    #         )
    #         run_data = {
    #             k: np.hstack((
    #                 run_data_lower[k][::-1],
    #                 run_data_upper[k]
    #             )) for k in run_data_upper.keys()
    #         }
    #         return run_data
    #
    #     if verbose:
    #         print("Running XFoil sweeps on Airfoil %s..." % self.name)
    #         import time
    #         start_time = time.time()
    #
    #     if not parallel:
    #         runs_data = [get_xfoil_data_at_Re(Re) for Re in Res]
    #     else:
    #         import multiprocess as mp
    #         pool = mp.Pool(mp.cpu_count())
    #         runs_data = pool.map(get_xfoil_data_at_Re, Res)
    #         pool.close()
    #
    #     if verbose:
    #         run_time = time.time() - start_time
    #         print("XFoil Runtime: %.3f sec" % run_time)
    #
    #     xfoil_data_2D = {}
    #     for k in runs_data[0].keys():
    #         xfoil_data_2D[k] = np.vstack([
    #             d[k]
    #             for d in runs_data
    #         ])
    #     xfoil_data_2D["Re"] = np.tile(Res, (
    #         xfoil_data_2D["alpha"].shape[1],
    #         1
    #     )).T
    #     np.place(
    #         arr=xfoil_data_2D["Re"],
    #         mask=np.isnan(xfoil_data_2D["alpha"]),
    #         vals=np.nan
    #     )
    #     xfoil_data_2D["alpha_indices"] = np.arange(a_start, a_end + a_step / 2, a_step)
    #     xfoil_data_2D["Re_indices"] = Res
    #
    #     self.xfoil_data_2D = xfoil_data_2D
    #
    #     # 1-dimensionalize it and remove NaNs
    #     xfoil_data_1D = {
    #         k: remove_nans(xfoil_data_2D[k].reshape(-1))
    #         for k in xfoil_data_2D.keys()
    #     }
    #     self.xfoil_data_1D = xfoil_data_1D
    #
    #     return self
    #
    # def has_xfoil_data(self, raise_exception_if_absent=True):
    #     """
    #     Runs a quick check to see if this airfoil has XFoil data.
    #     :param raise_exception_if_absent: Boolean flag to raise an Exception if XFoil data is not found.
    #     :return: Boolean of whether or not XFoil data is present.
    #     """
    #     data_present = (
    #             hasattr(self, 'xfoil_data_1D') and
    #             hasattr(self, 'xfoil_data_2D')
    #     )
    #     if not data_present and raise_exception_if_absent:
    #         raise Exception(
    #             """This Airfoil %s does not yet have XFoil data,
    #             so you can't run the function you've called.
    #             To get XFoil data, first call:
    #                 Airfoil.get_xfoil_data()
    #             which will perform an in-place update that
    #             provides the data.""" % self.name
    #         )
    #     return data_present
    #
    # def plot_xfoil_data_contours(self):
    #     self.has_xfoil_data()  # Ensure data is present.
    #     from matplotlib import colors
    #
    #     d = self.xfoil_data_1D  # data
    #
    #     fig = plt.figure(figsize=(10, 8), dpi=200)
    #
    #     ax = fig.add_subplot(311)
    #     coords = self.coordinates
    #     plt.plot(coords[:, 0], coords[:, 1], '.-', color='#280887')
    #     plt.xlabel(r"$x/c$")
    #     plt.ylabel(r"$y/c$")
    #     plt.title(r"XFoil Data for %s Airfoil" % self.name)
    #     plt.axis("equal")
    #
    #     with plt.style.context("default"):
    #         ax = fig.add_subplot(323)
    #         x = d["Re"]
    #         y = d["alpha"]
    #         z = d["Cl"]
    #         levels = np.linspace(-0.5, 1.5, 21)
    #         norm = None
    #         CF = ax.tricontourf(x, y, z, levels=levels, norm=norm, cmap="plasma", extend="both")
    #         C = ax.tricontour(x, y, z, levels=levels, norm=norm, colors='k', extend="both", linewidths=0.5)
    #         cbar = plt.colorbar(CF, format='%.2f')
    #         cbar.set_label(r"$C_l$")
    #         plt.grid(False)
    #         plt.xlabel(r"$Re$")
    #         plt.ylabel(r"$\alpha$")
    #         plt.title(r"$C_l$ from $Re$, $\alpha$")
    #         ax.set_xscale('log')
    #
    #         ax = fig.add_subplot(324)
    #         x = d["Re"]
    #         y = d["alpha"]
    #         z = d["Cd"]
    #         levels = np.logspace(-2.5, -1, 21)
    #         norm = colors.PowerNorm(gamma=1 / 2, vmin=np.min(levels), vmax=np.max(levels))
    #         CF = ax.tricontourf(x, y, z, levels=levels, norm=norm, cmap="plasma", extend="both")
    #         C = ax.tricontour(x, y, z, levels=levels, norm=norm, colors='k', extend="both", linewidths=0.5)
    #         cbar = plt.colorbar(CF, format='%.3f')
    #         cbar.set_label(r"$C_d$")
    #         plt.grid(False)
    #         plt.xlabel(r"$Re$")
    #         plt.ylabel(r"$\alpha$")
    #         plt.title(r"$C_d$ from $Re$, $\alpha$")
    #         ax.set_xscale('log')
    #
    #         ax = fig.add_subplot(325)
    #         x = d["Re"]
    #         y = d["alpha"]
    #         z = d["Cl"] / d["Cd"]
    #         x = x[d["alpha"] >= 0]
    #         y = y[d["alpha"] >= 0]
    #         z = z[d["alpha"] >= 0]
    #         levels = np.logspace(1, np.log10(150), 21)
    #         norm = colors.PowerNorm(gamma=1 / 2, vmin=np.min(levels), vmax=np.max(levels))
    #         CF = ax.tricontourf(x, y, z, levels=levels, norm=norm, cmap="plasma", extend="both")
    #         C = ax.tricontour(x, y, z, levels=levels, norm=norm, colors='k', extend="both", linewidths=0.5)
    #         cbar = plt.colorbar(CF, format='%.1f')
    #         cbar.set_label(r"$L/D$")
    #         plt.grid(False)
    #         plt.xlabel(r"$Re$")
    #         plt.ylabel(r"$\alpha$")
    #         plt.title(r"$L/D$ from $Re$, $\alpha$")
    #         ax.set_xscale('log')
    #
    #         ax = fig.add_subplot(326)
    #         x = d["Re"]
    #         y = d["alpha"]
    #         z = d["Cm"]
    #         levels = np.linspace(-0.15, 0, 21)  # np.logspace(1, np.log10(150), 21)
    #         norm = None  # colors.PowerNorm(gamma=1 / 2, vmin=np.min(levels), vmax=np.max(levels))
    #         CF = ax.tricontourf(x, y, z, levels=levels, norm=norm, cmap="plasma", extend="both")
    #         C = ax.tricontour(x, y, z, levels=levels, norm=norm, colors='k', extend="both", linewidths=0.5)
    #         cbar = plt.colorbar(CF, format='%.2f')
    #         cbar.set_label(r"$C_m$")
    #         plt.grid(False)
    #         plt.xlabel(r"$Re$")
    #         plt.ylabel(r"$\alpha$")
    #         plt.title(r"$C_m$ from $Re$, $\alpha$")
    #         ax.set_xscale('log')
    #
    #     plt.tight_layout()
    #     plt.show()
    #
    #     return self
    #
    # def plot_xfoil_data_all_polars(self,
    #                                n_lines_max=20,
    #                                Cd_plot_max=0.04,
    #                                ):
    #     """
    #     Plots the existing XFoil data found by running self.get_xfoil_data().
    #     :param n_lines_max: Maximum number of Reynolds numbers to plot. Useful if you ran a sweep with tons of Reynolds numbers.
    #     :param Cd_plot_max: Upper limit of Cd to plot [float]
    #     :return: self (makes plot)
    #     """
    #
    #     self.has_xfoil_data()  # Ensure data is present.
    #
    #     n_lines_max = min(n_lines_max, len(self.xfoil_data_2D["Re_indices"]))
    #
    #     fig, ax = plt.subplots(1, 1, figsize=(7, 6), dpi=200)
    #     indices = np.array(
    #         np.round(np.linspace(0, len(self.xfoil_data_2D["Re_indices"]) - 1, n_lines_max)),
    #         dtype=int
    #     )
    #     indices_worth_plotting = [
    #         np.min(remove_nans(self.xfoil_data_2D["Cd"][index, :])) < Cd_plot_max
    #         for index in indices
    #     ]
    #     indices = indices[indices_worth_plotting]
    #
    #     colors = plt.cm.rainbow(np.linspace(0, 1, len(indices)))[::-1]
    #     for i, Re in enumerate(self.xfoil_data_2D["Re_indices"][indices]):
    #         Cds = remove_nans(self.xfoil_data_2D["Cd"][indices[i], :])
    #         Cls = remove_nans(self.xfoil_data_2D["Cl"][indices[i], :])
    #         Cd_min = np.min(Cds)
    #         if Cd_min < Cd_plot_max:
    #             plt.plot(
    #                 Cds * 1e4,
    #                 Cls,
    #                 label="Re = %s" % eng_string(Re),
    #                 color=colors[i],
    #             )
    #     plt.xlim(0, Cd_plot_max * 1e4)
    #     plt.ylim(0, 2)
    #     plt.xlabel(r"$C_d \cdot 10^4$")
    #     plt.ylabel(r"$C_l$")
    #     plt.title("XFoil Polars for %s Airfoil" % self.name)
    #     plt.tight_layout()
    #     plt.legend()
    #     plt.show()
    #
    #     return self
    #
    # def plot_xfoil_data_polar(self,
    #                           Res: list,
    #                           Cd_plot_max=0.04,
    #                           repanel=False,
    #                           parallel=True,
    #                           max_iter=40,
    #                           verbose=True,
    #                           ):
    #     """
    #     Plots CL-CD polar for a single Reynolds number or a variety of Reynolds numbers.
    #     :param Res: Reynolds number to plot polars at. Either a single float or an iterable (list, 1D ndarray, etc.)
    #     :param Cd_plot_max: Upper limit of Cd to plot [float]
    #     :param cl_step: Cl increment for XFoil runs. Trades speed vs. plot resolution. [float]
    #     :param repanel: Should we repanel the airfoil within XFoil? [boolean]
    #     :param parallel: Should we run different Res in parallel? [boolean]
    #     :param max_iter: Maximum number of iterations for XFoil to run. [int]
    #     :param verbose: Should we print information as we run the sweeps? [boolean]
    #     :return: self (makes plot)
    #     """
    #
    #     try:  # If it's not an iterable, make it one.
    #         Res[0]
    #     except TypeError:
    #         Res = [Res]
    #
    #     fig, ax = plt.subplots(1, 1, figsize=(7, 6), dpi=200)
    #     colors = plt.cm.rainbow(np.linspace(0, 1, len(Res)))[::-1]
    #
    #     def get_xfoil_data_at_Re(Re):
    #
    #         xfoil_data = self.xfoil_aseq(
    #             a_start=0,
    #             a_end=15,
    #             a_step=0.25,
    #             Re=Re,
    #             M=0,
    #             reset_bls=True,
    #             repanel=repanel,
    #             max_iter=max_iter,
    #             verbose=False,
    #         )
    #         Cd = remove_nans(xfoil_data["Cd"])
    #         Cl = remove_nans(xfoil_data["Cl"])
    #         return {"Cl": Cl, "Cd": Cd}
    #
    #     if verbose:
    #         print("Running XFoil sweeps...")
    #         import time
    #         start_time = time.time()
    #
    #     if not parallel:
    #         runs_data = [get_xfoil_data_at_Re(Re) for Re in Res]
    #     else:
    #         import multiprocess as mp
    #         pool = mp.Pool(mp.cpu_count())
    #         runs_data = pool.map(get_xfoil_data_at_Re, Res)
    #         pool.close()
    #
    #     if verbose:
    #         run_time = time.time() - start_time
    #         print("XFoil Runtime: %.3f sec" % run_time)
    #
    #     for i, Re in enumerate(Res):
    #         plt.plot(
    #             runs_data[i]["Cd"] * 1e4,
    #             runs_data[i]["Cl"],
    #             label="Re = %s" % eng_string(Re),
    #             color=colors[i],
    #         )
    #     plt.xlim(0, Cd_plot_max * 1e4)
    #     plt.ylim(0, 2)
    #     plt.xlabel(r"$C_d \cdot 10^4$")
    #     plt.ylabel(r"$C_l$")
    #     plt.title("XFoil Polars for %s Airfoil" % self.name)
    #     plt.tight_layout()
    #     plt.legend()
    #     plt.show()
    #
    #     return self


if __name__ == "__main__":
    af = Airfoil("dae11")

    import matplotlib.pyplot as plt
    import aerosandbox.tools._pretty_plots as p

    fig, ax = plt.subplots(4, 2, figsize=(6.4, 6.4), dpi=200)

    alpha_deg = np.linspace(-90, 90, 500)
    sizes: list[ModelSize] = ["xsmall", "small", "medium", "large", "xlarge"]
    colors = plt.cm.rainbow(np.linspace(0, 1, len(sizes)))[::-1]

    for i, ms in enumerate(sizes):
        aero = af.get_aero_from_neuralfoil(
            alpha_deg=alpha_deg,
            Re=1e6,
            mach=0.3,
            model_size=ms,
        )

        kwargs = dict(
            alpha=0.5,
            color=colors[i],
        )
        for a, key in zip(
            ax.T.flatten(),
            ["CL", "CD", "CM", "Cpmin", "mach_crit", "Top_Xtr", "Bot_Xtr", "Cpmin_0"],
        ):
            a.plot(alpha_deg, aero[key], **kwargs)
            if key == "CD":
                a.set_yscale("log")
            a.set_ylabel(key)

    p.show_plot()

    # af.draw()
    # af.generate_polars(
    #     alphas_deg=np.linspace(-10, 15, 61),
    # )
    # af.plot_polars(
    #     Res=np.geomspace(1e4, 1e6, 6)
    # )
