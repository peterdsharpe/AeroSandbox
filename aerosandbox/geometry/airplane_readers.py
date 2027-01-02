"""
Readers for airplanes from other tools: AVL's `.avl` and `.mass` files, and XFLR5's `.xml` files.

These are used through `asb.Airplane.from_AVL()`, `asb.Airplane.from_XFLR5()`,
`asb.MassProperties.from_AVL()` and `asb.MassProperties.from_XFLR5()`; see these for documentation.

What a file says, but AeroSandbox cannot represent, is never dropped in silence: it either raises an
error, or is listed (with its line number) in one warning per file.
"""

import functools
from aerosandbox._callers import _user_stacklevel
import re
import warnings
from pathlib import Path
from aerosandbox._files import _path
from typing import Any, Mapping, TYPE_CHECKING
from xml.parsers import expat

from scipy.optimize import brentq

import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.geometry.airfoil import Airfoil
from aerosandbox.geometry.airfoil.airfoil_families import (
    _simplify_name,
    get_NACA_coordinates,
    get_UIUC_coordinates,
)
from aerosandbox.geometry.airplane import Airplane
from aerosandbox.geometry.fuselage import Fuselage, FuselageXSec
from aerosandbox.geometry._common import stack_attribute
from aerosandbox.geometry.wing import ControlSurface, Wing, WingXSec

if TYPE_CHECKING:
    from aerosandbox.weights.mass_properties import MassProperties

##### Shared by all readers


class _Notes:
    """
    Collects what a file says but AeroSandbox cannot represent, to give it in a single warning.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lines_of_note: dict[str, list[int]] = {}

    def add(self, line: int, note: str) -> None:
        lines = self.lines_of_note.setdefault(note, [])
        if line not in lines:
            lines.append(line)

    def error(self, line: int, message: str) -> ValueError:
        return ValueError(f"{self.path}, line {line}: {message}")

    def warn(self) -> None:
        if self.lines_of_note:
            warnings.warn(
                f"AeroSandbox read '{self.path}', but some of it needs your attention:\n"
                + "\n".join(
                    f"  - Line{'s' if len(lines) > 1 else ''} "
                    f"{', '.join(str(line) for line in lines)}: {note}"
                    for note, lines in self.lines_of_note.items()
                ),
                stacklevel=_user_stacklevel(),
            )


def _title(path: Path) -> str:
    """Return the first line of an airfoil file, which usually is the name of the airfoil."""
    with open(path, errors="replace") as f:
        return f.readline().strip()


def _airfoil_files(folder: Path) -> dict[str, Path]:
    """Map the simplified file names and titles of all airfoil files in a folder to their paths."""
    paths = sorted(folder.glob("*.dat"))
    files = {_simplify_name(_title(path)): path for path in reversed(paths)}
    files.update({_simplify_name(path.stem): path for path in reversed(paths)})
    files.pop("", None)  # From files without a title
    return files


@functools.cache
def _database_airfoil_files() -> dict[str, Path]:
    from aerosandbox import _asb_root

    return _airfoil_files(_asb_root / "geometry" / "airfoil" / "airfoil_database")


def _find_airfoil(
    name: str, folder: Path, airfoils: Mapping[str, Airfoil] | None
) -> Airfoil | None:
    """
    Look up an airfoil by its name, ignoring case, spaces, hyphens and underscores.

    Looks in `airfoils`, then for a file in `folder`, and then in AeroSandbox's own airfoils (the
    4-digit NACA airfoils and the UIUC database). Returns None if the airfoil is in none of these.
    """
    key = _simplify_name(name)
    for given_name, airfoil in (airfoils or {}).items():
        if _simplify_name(given_name) == key:
            return airfoil

    files = _airfoil_files(folder)
    if key in files:
        return Airfoil(name, coordinates=files[key])
    for get_coordinates in (get_NACA_coordinates, get_UIUC_coordinates):
        try:
            return Airfoil(name, coordinates=get_coordinates(name))
        except (ValueError, NotImplementedError, FileNotFoundError):
            pass
    # XFLR5 names an airfoil by the title in its file: "GOE 383 AIRFOIL" is in goe383.dat
    if key in _database_airfoil_files():
        return Airfoil(name, coordinates=_database_airfoil_files()[key])
    return None


def _mass_properties_of_points(
    masses: np.ndarray, points: np.ndarray
) -> "MassProperties":
    """
    Return the mass properties of a set of point masses.

    Parameters
    ----------
    masses : np.ndarray
        The masses [kg]; shape (n,).
    points : np.ndarray
        Their locations, in geometry axes [m]; shape (n, 3).

    Returns
    -------
    MassProperties
        The mass properties of all points together.
    """
    from aerosandbox.weights.mass_properties import MassProperties

    mass = np.sum(masses)
    cg = masses @ points / mass
    x, y, z = (points - cg).T
    return MassProperties(
        mass=mass,
        x_cg=cg[0],
        y_cg=cg[1],
        z_cg=cg[2],
        Ixx=masses @ (y**2 + z**2),
        Iyy=masses @ (x**2 + z**2),
        Izz=masses @ (x**2 + y**2),
        Ixy=-masses @ (x * y),
        Iyz=-masses @ (y * z),
        Ixz=-masses @ (x * z),
    )


##### AVL

_UNITS = {
    **{"m": u.meter, "cm": 0.01, "mm": 0.001, "ft": u.foot, "in": u.inch},
    **{"kg": u.kg, "g": u.gram, "lb": u.lbm, "lbm": u.lbm, "slug": u.slug, "oz": u.oz},
    **{"s": u.second, "sec": u.second},
}


def _read_AVL_lines(path: Path) -> list[tuple[int, str]]:
    """
    Return the line number and the text of each line that AVL reads, like RDLINE in its ainput.f.
    """
    lines = []
    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1
    ):
        if not line.strip() or line[0] in "#!":
            continue
        line = line.strip()
        lines.append((number, line[0] + line[1:].split("!")[0].rstrip()))
    return lines


def _read_numbers(text: str, maximum: int) -> list[float]:
    """Return the numbers that `text` starts with; at most `maximum` of them."""
    numbers = []
    for word in re.split(r"[\s,]+", text.strip())[:maximum]:
        try:
            numbers.append(float(word.lower().replace("d", "e")))  # Fortran: 1.0D0
        except ValueError:
            break
    return numbers


def _parse_AVL_mass(notes: _Notes) -> tuple[dict[str, float], np.ndarray]:
    """
    Parse an AVL `.mass` file.

    Returns
    -------
    tuple[dict[str, float], np.ndarray]
        The units of length "Lunit" [m] and mass "Munit" [kg]; and the items of the file in these units,
        with shape (n, 10): mass, x, y, z, Ixx, Iyy, Izz, Ixy, Ixz, Iyz.
    """
    parameters = {"Lunit": 1.0, "Munit": 1.0, "Tunit": 1.0}  # In SI units
    base_units = {"Lunit": 1.0, "Munit": 1.0, "Tunit": 1.0}  # Those that they are in
    line_of_parameter = {}
    factors, addends = np.ones(10), np.zeros(10)
    items = []

    for line, text in _read_AVL_lines(notes.path):
        if "=" in text:
            key, _, value = (part.strip() for part in text.partition("="))
            numbers = _read_numbers(value, 1)
            if key not in ("Lunit", "Munit", "Tunit", "g", "rho") or not numbers:
                notes.add(line, f"ignored, as it is not understood: '{text}'")
                continue
            line_of_parameter[key] = line
            parameters[key] = numbers[0]
            if key in base_units:
                unit = " ".join(value.split()[1:2])
                if unit and unit.lower() not in _UNITS:
                    raise notes.error(
                        line,
                        f"the unit '{unit}' is not known. Use one of: {', '.join(_UNITS)}.",
                    )
                base_units[key] = _UNITS[unit.lower()] if unit else 1.0
                parameters[key] *= base_units[key]
            continue

        is_modifier = text[0] in "*+"
        numbers = _read_numbers(text[1:] if is_modifier else text, 10)
        if text[0] == "*":
            factors[: len(numbers)] = numbers
        elif text[0] == "+":
            addends[: len(numbers)] = numbers
        elif numbers:
            numbers += [0.0] * (10 - len(numbers))
            items.append(factors * np.array(numbers) + addends)
        else:
            notes.add(line, f"ignored, as it is not understood: '{text}'")

    ### The gravity and density are a part of the operating point, not of the airplane
    L, M, T = (base_units[key] for key in ("Lunit", "Munit", "Tunit"))
    for key, unit, default in [("g", L / T**2, 9.81), ("rho", M / L**3, 1.225)]:
        value = parameters.get(key, default / unit) * unit
        if abs(value / default - 1) > 0.01:
            notes.add(
                line_of_parameter[key],
                f"{key} = {value:.4g} (in SI units) is not read; it belongs in the analysis.",
            )

    return parameters, np.array(items).reshape(-1, 10)


def read_AVL_mass(path: Path | str) -> "MassProperties":
    """
    Read an AVL `.mass` file. See `asb.MassProperties.from_AVL()`.
    """
    notes = _Notes(_path(path))
    units, items = _parse_AVL_mass(notes)
    if np.sum(items[:, 0]) == 0:
        raise ValueError(f"{path}: this file has no masses.")
    notes.warn()

    masses = items[:, 0] * units["Munit"]
    points = items[:, 1:4] * units["Lunit"]
    result = _mass_properties_of_points(masses, points)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = (
        np.sum(items[:, 4:], axis=0) * units["Munit"] * units["Lunit"] ** 2
    )
    result.Ixx += Ixx
    result.Iyy += Iyy
    result.Izz += Izz
    # AVL has the products of inertia with the opposite sign
    result.Ixy -= Ixy
    result.Ixz -= Ixz
    result.Iyz -= Iyz
    return result


def read_AVL(
    path: Path | str, airfoils: Mapping[str, Airfoil] | None = None
) -> Airplane:
    """
    Read an AVL `.avl` file. See `asb.Airplane.from_AVL()`.
    """
    # The format is described in avl_doc.txt, and the details follow INPUT in AVL's ainput.f, and
    # MAKESURF, SDUPL and MAKEBODY in amake.f. (AVL 3.40)
    from aerosandbox.aerodynamics.aero_3D.avl import AVL

    path = _path(path)
    notes = _Notes(path)
    lines = _read_AVL_lines(path)
    index = 0  # Of the next line, in `lines`
    line = 0  # The number of the last line that was read

    mass_path = path.with_suffix(".mass")
    unit = 1.0  # [m]
    if mass_path.is_file():
        mass_notes = _Notes(mass_path)
        unit = _parse_AVL_mass(mass_notes)[0]["Lunit"]
        mass_notes.warn()

    def next_line() -> str:
        nonlocal index, line
        if index == len(lines):
            raise ValueError(f"{path}: the file ends too early.")
        line, text = lines[index]
        index += 1
        return text

    def next_file() -> Path:
        text = next_line()
        quoted = re.search(r'"([^"]+)"', text)
        name = (quoted[1] if quoted else text).replace("\\", "/")
        file = path.parent / name
        # The path may be relative to another folder, or from another computer
        return file if file.is_file() else path.parent / Path(name).name

    def next_numbers(minimum: int, maximum: int | None = None) -> list[float]:
        text = next_line()
        numbers = _read_numbers(text, maximum or minimum)
        if len(numbers) < minimum:
            raise notes.error(
                line, f"expected {minimum} number(s), but this line is '{text}'."
            )
        return numbers

    def spacing(value: float) -> str | float:
        names = {1: "cosine", -1: "cosine", 2: "sine", -2: "-sine"}
        names.update({0: "uniform", 3: "uniform", -3: "uniform"})
        return names.get(value, value)

    def polar(numbers: list[float]) -> dict[str, float]:
        pairs = sorted(zip(numbers[0::2], numbers[1::2]))  # AVL sorts them by CL
        return {
            f"{name}{i}": value
            for i, pair in enumerate(pairs, 1)
            for name, value in zip(("CL", "CD"), pair)
        }

    ### The header
    name = next_line()
    if next_numbers(1)[0] != 0:
        notes.add(
            line, "the Mach number is not read; it belongs in the OperatingPoint."
        )
    y_symmetry, z_symmetry, z_ground = next_numbers(3)
    if y_symmetry < 0:
        raise notes.error(
            line,
            "AeroSandbox has no antisymmetric flow about y = 0 (iYsym = -1). Set iYsym to 0, and give "
            "each surface a YDUPLICATE keyword instead.",
        )
    if y_symmetry > 0:
        notes.add(
            line,
            "iYsym = 1 makes the flow symmetric about y = 0. Here, the airplane gets both halves "
            "instead, so results agree only without sideslip, roll and yaw.",
        )
    if z_symmetry != 0:
        notes.add(
            line,
            "the ground plane (iZsym) is not a part of the airplane. To model it, use "
            f"`asb.AVL(..., ground_effect=True, ground_effect_height={z_ground * unit:g})`."
            if z_symmetry > 0
            else "AeroSandbox has no antisymmetric flow about a horizontal plane (iZsym = -1); this is "
            "ignored.",
        )
    # Like AVL, take 1 for reference values that are not positive
    s_ref, c_ref, b_ref = (x if x > 0 else 1.0 for x in next_numbers(3))
    xyz_ref = np.array(next_numbers(3))
    CDp = 0.0
    if index < len(lines) and _read_numbers(lines[index][1], 1):
        CDp = next_numbers(1)[0]

    ### Read the surfaces and bodies as they are in the file
    parts: list[dict[str, Any]] = []
    part: dict[str, Any] | None = None
    section: dict[str, Any] | None = None
    defaults: dict[str, Any] = {
        "scale": [1.0, 1.0, 1.0],
        "translate": [0.0, 0.0, 0.0],
        "angle": 0.0,
        "y_duplicate": None,
    }

    def read_airfoil(text: str, keyword: str) -> Airfoil:
        x_range = _read_numbers(text.partition(" ")[2], 2)
        x_min, x_max = x_range if len(x_range) == 2 else (0.0, 1.0)
        x_min, x_max = max(x_min, 0.0), min(x_max, 1.0)  # As in AVL

        if keyword == "NACA":
            digits = f"{int(next_numbers(1)[0]):04d}"
            if len(digits) != 4:
                raise notes.error(
                    line, f"AVL only has 4-digit NACA airfoils, not NACA {digits}."
                )
            airfoil = Airfoil(f"naca{digits}")
        elif keyword == "AIRF":
            first_line = line
            coordinates = []
            while index < len(lines) and len(_read_numbers(lines[index][1], 2)) == 2:
                coordinates.append(next_numbers(2))
            if len(coordinates) < 3:
                raise notes.error(line, "this airfoil has fewer than 3 points.")
            airfoil = Airfoil(f"Airfoil of line {first_line}", np.array(coordinates))
        else:
            file = next_file()
            is_given = _simplify_name(file.stem) in map(_simplify_name, airfoils or {})
            if file.is_file() and not is_given:
                title = _title(file)
                has_title = title and not _read_numbers(title, 1)
                try:
                    airfoil = Airfoil(
                        title if has_title else file.stem, coordinates=file
                    )
                except ValueError as e:
                    raise notes.error(line, f"cannot read '{file}': {e}") from e
            else:
                airfoil = _find_airfoil(file.stem, path.parent, airfoils)
                if airfoil is None:
                    raise FileNotFoundError(
                        f"{path}, line {line}: there is no airfoil file '{file}', and AeroSandbox has no "
                        f"airfoil of that name. Pass `airfoils={{'{file.stem}': asb.Airfoil(...)}}`."
                    )
                if not is_given:
                    notes.add(
                        line, f"there is no file '{file}'; took another '{file.stem}'."
                    )

        ### Like AVL, scale the airfoil to go from x = 0 to x = 1, and cut out the given range of x
        coordinates = airfoil._known_coordinates()
        x_le = np.min(coordinates[:, 0])
        chord = (coordinates[0, 0] + coordinates[-1, 0]) / 2 - x_le
        if abs(x_le) > 1e-3 or abs(chord - 1) > 1e-3:
            airfoil = Airfoil(airfoil.name, (coordinates - np.array([x_le, 0])) / chord)
        if x_min > 0.01 or x_max < 0.99:
            notes.add(
                line,
                "uses only a part of an airfoil. Analyze this wing with `asb.VortexLatticeMethod` or "
                "`asb.AVL`; the other methods look up airfoils in NeuralFoil, which does not know such shapes.",
            )
            x = np.cosspace(x_min, x_max, 100)
            camber = airfoil.local_camber(x)
            half_thickness = airfoil.local_thickness(x) / 2
            x, camber, half_thickness = (
                array / (x_max - x_min) for array in (x - x_min, camber, half_thickness)
            )
            if x_min > 0.01:  # Round the nose off, so that AVL finds the leading edge
                fraction = np.minimum(x / 0.05, 1)
                half_thickness = half_thickness * (fraction * (2 - fraction)) ** 0.5
            upper = np.stack([x, camber + half_thickness], axis=1)
            lower = np.stack([x, camber - half_thickness], axis=1)
            airfoil = Airfoil(
                f"{airfoil.name}, x/c = {x_min:g} to {x_max:g}",
                np.concatenate([upper[::-1], lower[1:]]),
            )
        return airfoil

    while index < len(lines):
        text = next_line()
        keyword = text[:4].upper().strip()

        if keyword in ("SURF", "BODY"):
            section = None
            part = dict(defaults, line=line, name=next_line(), options={})
            part["is_body"] = keyword == "BODY"
            if part["is_body"]:
                n, s = next_numbers(2)
                part["options"].update(
                    panel_resolution=int(n), panel_spacing=spacing(s)
                )
                part["file"] = None
            else:
                numbers = next_numbers(2, 4)
                # Without a number of strips here, each section has its own
                has_spanwise = len(numbers) == 4 and numbers[2] >= 1
                part["options"].update(
                    chordwise_resolution=int(numbers[0]),
                    chordwise_spacing=spacing(numbers[1]),
                    wing_level_spanwise_spacing=has_spanwise,
                )
                if has_spanwise:
                    part["options"].update(
                        spanwise_resolution=int(numbers[2]),
                        spanwise_spacing=spacing(numbers[3]),
                    )
                part.update(sections=[], polar=None)
            parts.append(part)
            continue

        if text[0] in "#!":
            continue  # An indented comment
        keywords = ["YDUP", "SCAL", "TRAN", "ANGL", "AINC", "COMP", "INDE", "NOWA"]
        keywords += ["NOAL", "NOLO", "CDCL", "SECT", "BSEC", "BFIL", "DESI"]
        keywords += ["NACA", "AIRF", "AFIL", "CLAF", "CONT"]
        if keyword not in keywords:
            notes.add(line, f"ignored (also by AVL), as it is no keyword: '{text}'")
            continue
        if part is None:
            raise notes.error(line, f"'{text}' must come after a SURFACE or BODY keyword.")
        needs, is_misplaced = "", False
        if keyword in ("BSEC", "BFIL"):
            needs, is_misplaced = "BODY", not part["is_body"]
        elif keyword not in ("YDUP", "SCAL", "TRAN"):
            needs, is_misplaced = "SURFACE", part["is_body"]
        if keyword in ("NACA", "AIRF", "AFIL", "CLAF", "CONT", "DESI"):
            needs, is_misplaced = "SECTION", section is None
        if is_misplaced:
            raise notes.error(line, f"'{text}' must come after a {needs} keyword.")

        if keyword == "YDUP":
            part["y_duplicate"] = next_numbers(1)[0]
            if y_symmetry and part["y_duplicate"] == 0:
                raise notes.error(
                    line, "YDUPLICATE 0 and iYsym = 1 exclude each other."
                )
        elif keyword == "SCAL":
            part["scale"] = next_numbers(3)
        elif keyword == "TRAN":
            part["translate"] = next_numbers(3)
        elif keyword in ("ANGL", "AINC"):
            part["angle"] = next_numbers(1)[0]
        elif keyword in ("COMP", "INDE"):
            part["options"]["component"] = int(next_numbers(1)[0])
        elif keyword in ("NOWA", "NOAL", "NOLO"):
            option = {"NOWA": "no_wake", "NOAL": "no_alpha_beta", "NOLO": "no_load"}
            part["options"][option[keyword]] = True
            notes.add(
                line,
                f"only `asb.AVL` knows {text.split()[0].upper()}; other analyses treat "
                f"'{part['name']}' as an ordinary wing.",
            )
        elif keyword == "CDCL":
            (part if section is None else section)["polar"] = polar(next_numbers(6))
        elif keyword == "SECT":
            numbers = next_numbers(5, 7)
            section = dict(
                line=line,
                numbers=numbers[:5],
                spanwise=(int(numbers[5]), numbers[6]) if len(numbers) == 7 else None,
                airfoil=Airfoil("naca0000"),
                cl_alpha_factor=1.0,
                polar=part["polar"],
                controls={},
                control_comments={},
            )
            part["sections"].append(section)
        elif keyword in ("NACA", "AIRF", "AFIL"):
            assert section is not None  # Checked above
            section["airfoil"] = read_airfoil(text, keyword)
        elif keyword == "CLAF":
            assert section is not None  # Checked above
            factor = next_numbers(1)[0]
            if 0 < factor < 2:
                section["cl_alpha_factor"] = factor
            else:
                notes.add(line, f"like AVL, takes CLAF = 1 instead of {factor:g}.")
        elif keyword == "CONT":
            assert section is not None  # Checked above
            text = next_line()
            control = text.split()[0]
            numbers = _read_numbers(text[len(control) :], 6)
            for default in [1.0, 0.0, 0.0, 0.0, 0.0, 1.0][len(numbers) :]:
                numbers.append(default)
            if control in section["controls"]:
                notes.add(
                    line,
                    f"like AVL, takes only the last CONTROL '{control}' of a section.",
                )
            section["controls"][control] = (line, numbers)
            section["control_comments"][control] = text.partition("#")[2].strip()
        elif keyword == "DESI":
            text = next_line()
            notes.add(
                line,
                f"the DESIGN variable '{text.split()[0]}' is not read; change the twist of the wing's "
                "cross-sections instead.",
            )
        elif keyword == "BFIL":
            file = next_file()
            if not file.is_file():
                raise FileNotFoundError(f"{path}, line {line}: there is no '{file}'.")
            x_range = _read_numbers(text.partition(" ")[2], 2)
            part["file"] = file, x_range if len(x_range) == 2 else [0.0, 1.0]
        elif keyword == "BSEC":
            next_line()
            notes.add(line, "AVL reads BSECTION, but does not use it; ignored.")

    ### Build the wings and fuselages
    wings, fuselages = [], []
    n_surfaces = 0  # As AVL counts them, i.e., with the duplicates

    for part in parts:
        scale = np.array(part["scale"]) * unit
        translate = np.array(part["translate"]) * unit
        y_mirror = part["y_duplicate"] and part["y_duplicate"] * unit

        if part["is_body"]:
            if part["file"] is None:
                notes.add(part["line"], "like AVL, ignores this BODY without a BFILE.")
                continue
            copies = [_build_AVL_body(part, scale, translate, analysis=AVL)]
            for plane in [y_mirror] + ([0.0] if y_symmetry else []):
                if plane is None:
                    continue
                if translate[1] == plane:
                    if plane == y_mirror:
                        notes.add(
                            part["line"],
                            f"the body '{part['name']}' lies in its mirror plane; its duplicate is left "
                            "out.",
                        )
                    continue
                for fuselage in copies[:]:
                    mirrored = fuselage.copy()
                    mirrored.name += " (mirrored)"
                    for xsec in mirrored.xsecs:
                        xsec.xyz_c = xsec.xyz_c * np.array([1, -1, 1]) + np.array(
                            [0, 2 * plane, 0]
                        )
                    copies.append(mirrored)
            fuselages += copies
            continue

        if len(part["sections"]) < 2:
            raise notes.error(part["line"], "a SURFACE needs at least two SECTIONs.")

        n_surfaces += 1
        if y_mirror:  # Else, the two halves would not be the same component any more
            part["options"].setdefault("component", n_surfaces)
        wing = _build_AVL_surface(part, scale, translate, notes, analysis=AVL)
        if y_symmetry:
            wing.symmetric = any(abs(xsec.xyz_le[1]) > 1e-9 for xsec in wing.xsecs)
        else:
            wing.symmetric = y_mirror == 0
        wings.append(wing)
        if y_mirror:
            wings.append(_mirror_AVL_surface(wing, y_mirror, part, notes, analysis=AVL))
        if y_mirror is not None:
            n_surfaces += 1

    notes.warn()
    return Airplane(
        name=name,
        xyz_ref=xyz_ref * unit,
        wings=wings,
        fuselages=fuselages,
        s_ref=s_ref * unit**2,
        c_ref=c_ref * unit,
        b_ref=b_ref * unit,
        analysis_specific_options={AVL: dict(profile_drag_coefficient=CDp)},
    )


def _build_AVL_surface(
    part: dict, scale: np.ndarray, translate: np.ndarray, notes: _Notes, analysis: type
) -> Wing:
    """
    Build the (right half of the) wing of an AVL SURFACE.
    """
    sections = part["sections"]
    xsecs = []
    for i, section in enumerate(sections):
        x, y, z, chord, angle = section["numbers"]
        options = dict(cl_alpha_factor=section["cl_alpha_factor"])
        if section["polar"] is not None:
            options["drag_polar"] = section["polar"]
        if not part["options"]["wing_level_spanwise_spacing"]:
            if section["spanwise"] is not None:
                n, s = section["spanwise"]
                options.update(spanwise_resolution=n, spanwise_spacing=s)
            elif i < len(sections) - 1:
                raise notes.error(
                    section["line"],
                    "Nspan and Sspace must be given either for the SURFACE, or for each SECTION.",
                )
        xsecs.append(
            WingXSec(
                xyz_le=np.array([x, y, z]) * scale + translate,
                chord=chord * scale[0],
                twist_deg=angle + part["angle"],
                airfoil=section["airfoil"],
                analysis_specific_options={analysis: options},
            )
        )

    ### A CONTROL acts between two neighboring sections if both have it
    for i, (inner, outer) in enumerate(zip(sections[:-1], sections[1:])):
        for name in inner["controls"]:
            if name not in outer["controls"]:
                continue
            line, (gain, x_inner, *axis, sign) = inner["controls"][name]
            _, (gain_outer, x_outer, *_) = outer["controls"][name]

            ### The axis of rotation: AVL takes the hinge line if none is given
            ends = [
                np.array(section["numbers"][:3])
                + np.array([abs(section["numbers"][3] * x_hinge), 0, 0])
                for section, x_hinge in [(inner, x_inner), (outer, x_outer)]
            ]
            hinge_line = (ends[1] - ends[0]) * scale
            axis = np.array(axis) * scale
            direction = 1
            if np.any(axis != 0):
                cosine = (axis @ hinge_line) / (
                    np.linalg.norm(axis) * np.linalg.norm(hinge_line)
                )
                direction = -1 if cosine < 0 else 1
                if abs(cosine) < np.cosd(1):
                    notes.add(
                        line,
                        f"'{name}' rotates about its hinge line here, which is "
                        f"{np.arccosd(abs(cosine)):.0f} degrees from the axis (XYZhvec) in the file.",
                    )

            gains = np.array([gain, gain_outer]) * direction
            deflection = 0.0
            limits = None
            surface_name = name
            if re.fullmatch(
                r"deflections_\d+_\d+|deflect_\d+_\d+_\d+|all_deflections", name
            ):
                # A file that `AVL.write_avl()` wrote, with the deflections as gains
                deflection = np.mean(gains)
                surface_name = inner["control_comments"][name] or name
            elif match := re.fullmatch(
                r"deflection=(\S+)(?: limits=(\S+))? (.*)", inner["control_comments"][name]
            ):
                # A file that `Airplane.export_AVL()` wrote, with the deflection limits if they are known
                surface_name = match[3]
                try:
                    deflection = float(match[1])
                except ValueError:
                    deflection = float("nan")
                if not abs(deflection) < float("inf"):
                    notes.add(
                        line,
                        f"the deflection of '{surface_name}' in its comment, '{match[1]}', is not a number of "
                        "degrees: here, it is 0.",
                    )
                    deflection = 0.0
                if match[2] is not None:
                    try:
                        limits = tuple(float(x) for x in match[2].split(","))
                    except ValueError:
                        limits = ()
                    if len(limits) != 2 or not limits[0] < limits[1]:
                        notes.add(
                            line,
                            f"the limits of '{surface_name}' in its comment, '{match[2]}', are not the least "
                            "deflection, then a greater one, in degrees, such as '-25,15': here, they are not "
                            "known (`deflection_limits_deg=None`).",
                        )
                        limits = None
            elif gains[0] == gains[1] != 1:
                notes.add(
                    line,
                    f"one unit of AVL's control variable '{name}' deflects this surface by "
                    f"{gains[0]:g} degrees. Here, `deflection_deg` is the angle of the surface itself, "
                    "positive for a trailing edge that moves down.",
                )
            if gains[0] != gains[1]:
                notes.add(
                    line,
                    f"the gain of '{name}' varies along the span; here, the deflection is the same all along "
                    "the surface.",
                )
            if part["y_duplicate"] is not None and abs(sign) != 1:
                notes.add(
                    line,
                    f"the mirrored '{name}' deflects {sign:g} times as much (SgnDup); here, both sides "
                    "deflect by the same angle.",
                )
            if x_inner != x_outer:
                notes.add(
                    line,
                    f"the x/c of the hinge of '{name}' varies along the span; here, it is the mean of both "
                    "ends.",
                )
            xsecs[i].control_surfaces.append(
                ControlSurface(
                    name=surface_name,
                    symmetric=sign >= 0,
                    deflection_deg=deflection,
                    hinge_point=(abs(x_inner) + abs(x_outer)) / 2,
                    trailing_edge=x_inner + x_outer >= 0,
                    deflection_limits_deg=limits,
                )
            )

    ### A CONTROL without such a neighbor does nothing in AVL
    for i, section in enumerate(sections):
        neighbors = sections[max(i - 1, 0) : i] + sections[i + 1 : i + 2]
        for name, (line, _) in section["controls"].items():
            if not any(name in neighbor["controls"] for neighbor in neighbors):
                notes.add(
                    line,
                    f"the control '{name}' has no effect (also in AVL), as no neighboring SECTION has it.",
                )

    wing = Wing(
        name=part["name"],
        xsecs=xsecs,
        analysis_specific_options={analysis: part["options"]},
    )
    if wing._is_turned_over():
        # AVL turns the incidence and the controls about the axis from each section to the next, which runs toward
        # -y here, and its camber is on the side of that axis's normal: so the surface is upside down in AeroSandbox's
        # frames, whose y-axes run toward +y.
        for xsec in xsecs:
            xsec.twist_deg = -xsec.twist_deg
            if abs(xsec.airfoil.max_camber()) > 1e-6:
                name = f"{xsec.airfoil.name} (upside down)"
                xsec.airfoil = xsec.airfoil.scale(1, -1)
                xsec.airfoil.name = name
            for surface in xsec.control_surfaces:
                surface.deflection_deg = -surface.deflection_deg
    return wing


def _mirror_AVL_surface(
    wing: Wing, y_mirror: float, part: dict, notes: _Notes, analysis: type
) -> Wing:
    """
    Build the wing that YDUPLICATE makes about another plane than y = 0.

    Its cross-sections are in the opposite order, so that the upper sides of the airfoils stay on top.
    """

    def mirror_spacing(options: dict) -> dict:
        s = options.get("spanwise_spacing")
        names = {"sine": "-sine", "-sine": "sine"}
        return {
            **options,
            "spanwise_spacing": -s if isinstance(s, float) else names.get(s, s),
        }

    xsecs = []
    for i in reversed(range(len(wing.xsecs))):
        xsec = wing.xsecs[i]
        options = dict(xsec.analysis_specific_options[analysis])
        # The control surfaces and the panels are those of the section between two xsecs
        section = wing.xsecs[max(i - 1, 0)]
        for key in ("spanwise_resolution", "spanwise_spacing"):
            if key in section.analysis_specific_options[analysis]:
                options[key] = section.analysis_specific_options[analysis][key]
        control_surfaces = []
        for surface in section.control_surfaces if i > 0 else []:
            mirrored = surface.copy()
            if not surface.symmetric:
                mirrored.name += " (mirrored)"
                mirrored.deflection_deg = -surface.deflection_deg
                notes.add(
                    part["line"],
                    f"'{wing.name}' becomes two wings, as it is mirrored about y = {y_mirror:g}. To "
                    f"deflect '{surface.name}', give '{mirrored.name}' the opposite deflection.",
                )
            control_surfaces.append(mirrored)
        xsecs.append(
            WingXSec(
                xyz_le=xsec.xyz_le * np.array([1, -1, 1])
                + np.array([0, 2 * y_mirror, 0]),
                chord=xsec.chord,
                twist_deg=xsec.twist_deg,
                airfoil=xsec.airfoil,
                control_surfaces=control_surfaces,
                analysis_specific_options={
                    analysis: mirror_spacing(options)
                    if "spanwise_spacing" in options
                    else options
                },
            )
        )
    wing_options = wing.analysis_specific_options[analysis]
    if "spanwise_spacing" in wing_options:
        wing_options = mirror_spacing(wing_options)
    return Wing(
        name=f"{wing.name} (mirrored)",
        xsecs=xsecs,
        symmetric=wing.symmetric,
        analysis_specific_options={analysis: dict(wing_options)},
    )


def _build_AVL_body(
    part: dict, scale: np.ndarray, translate: np.ndarray, analysis: type
) -> Fuselage:
    """
    Build the fuselage of an AVL BODY: a body of revolution about a line in a plane y = constant.
    """
    file, (x_min, x_max) = part["file"]
    coordinates = Airfoil(part["name"], coordinates=file)._known_coordinates()
    # The middle one of the foremost points, as there are several in a flat nose
    i_nose = int(np.median(np.argwhere(coordinates[:, 0] == np.min(coordinates[:, 0]))))
    sides = [coordinates[: i_nose + 1][::-1], coordinates[i_nose:]]

    ### Cut off what is outside of the given range of x
    x_nose = coordinates[i_nose, 0]
    length = (coordinates[0, 0] + coordinates[-1, 0]) / 2 - x_nose
    if x_min > 0.01 or x_max < 0.99:
        limits = x_nose + length * max(x_min, 0), x_nose + length * min(x_max, 1)
    else:
        limits = x_nose, x_nose + length

    # Both sides usually have about the same x-coordinates; those of one side are smooth and enough
    other, longest = sorted(sides, key=len)
    x, z_first = longest.T
    if np.array_equal(
        x, other[:, 0]
    ):  # Then, keep steps in radius, such as a flat nose
        z_second = other[:, 1]
    else:
        z_second = np.interp(x, other[:, 0], other[:, 1])
    ends = [
        [limit, np.interp(limit, x, z_first), np.interp(limit, x, z_second)]
        for limit in limits
    ]
    points = np.stack([x, z_first, z_second], axis=1)
    if x[0] < limits[0]:
        points = np.concatenate([ends[:1], points[x > limits[0]]])
    if x[-1] > limits[1]:
        points = np.concatenate([points[points[:, 0] < limits[1]], ends[1:]])
    x, *z = points.T

    radii = np.abs(z[0] - z[1]) / 2 * (scale[1] * scale[2]) ** 0.5
    return Fuselage(
        name=part["name"],
        xsecs=[
            FuselageXSec(
                xyz_c=np.array([x_i * scale[0], 0, z_i * scale[2]]) + translate,
                radius=radius,
            )
            for x_i, z_i, radius in zip(x, np.mean(z, axis=0), radii)
        ],
        analysis_specific_options={analysis: part["options"]},
    )


##### XFLR5


class _Element:
    """An XML element that knows its line number. (Those of the standard library do not.)"""

    def __init__(self, tag: str, line: int):
        self.tag = tag.lower()  # XFLR5 ignores the case of tags
        self.line = line
        self.text = ""
        self.children: list["_Element"] = []

    def find_all(self, tag: str) -> list["_Element"]:
        return [child for child in self.children if child.tag == tag]

    def get(self, tag: str, default: str = "") -> str:
        """Return the text of the last child with this tag."""
        return ([default] + [child.text.strip() for child in self.find_all(tag)])[-1]

    def _get_numbers(self, tag: str, default: list[float], notes: _Notes) -> np.ndarray:
        """Return the numbers in the last child with this tag."""
        elements = self.find_all(tag)
        if not elements:
            return np.array(default)
        numbers = _read_numbers(elements[-1].text, len(default))
        if len(numbers) < len(default):
            raise notes.error(
                elements[-1].line,
                f"<{tag}> must have {len(default)} number(s), but has '{elements[-1].text}'.",
            )
        return np.array(numbers)

    def is_true(self, tag: str) -> bool:
        return self.get(tag).lower() == "true"


def _read_XML(path: Path) -> _Element:
    root = _Element("", 0)
    stack = [root]
    parser = expat.ParserCreate()

    def start(tag, attributes):
        element = _Element(tag, parser.CurrentLineNumber)
        stack[-1].children.append(element)
        stack.append(element)

    def text(data):
        stack[-1].text += data

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda tag: stack.pop()
    parser.CharacterDataHandler = text
    try:
        parser.Parse(path.read_bytes(), True)
    except expat.ExpatError as e:
        raise ValueError(f"{path} is not a valid XML file: {e}.") from e
    return root


# What XFLR5 writes. The tags after the plus signs are not read; see `asb.Airplane.from_XFLR5()`.
_XFLR5_TAGS = {
    "explane": "units plane",
    "units": "length_unit_to_meter mass_unit_to_kg",
    "plane": "name inertia has_body body wing " + "description",
    "inertia": "volume_mass point_mass",
    "point_mass": "mass coordinates " + "tag",
    "wing": "name type position tilt_angle isfin isdoublefin issymfin inertia sections "
    + "color description symetric",
    "section": "y_position chord xoffset dihedral twist left_side_foilname right_side_foilname "
    + "x_number_of_panels x_panel_distribution y_number_of_panels y_panel_distribution",
    "sections": "section",
    "body": "name position inertia frame "
    + "color description type panel_stripes x_degree hoop_degree x_panels hoop_panels",
    "frame": "position point " + "x_panels h_panels",
}


def read_XFLR5(
    path: Path | str,
    airfoils: Mapping[str, Airfoil] | None = None,
    warn: bool = True,
) -> tuple[Airplane, "MassProperties | None"]:
    """
    Read an XFLR5 `.xml` file. See `asb.Airplane.from_XFLR5()`.

    Returns
    -------
    tuple[Airplane, MassProperties | None]
        The airplane, and its mass properties; None if the file has no masses.
    """
    # The format, and how XFLR5 builds the airplane from it, are from the source code of XFLR5 v6:
    # XMLPlaneReader (xmlplanereader.cpp), Wing::createSurfaces() (wing.cpp), Surface::setTwist()
    # (surface.cpp), and Plane::createSurfaces() and Plane::computeBodyAxisInertia() (plane.cpp).
    path = _path(path)
    notes = _Notes(path)
    root = _read_XML(path)
    if [element.tag for element in root.children] != ["explane"]:
        raise ValueError(
            f"{path} is not a plane from XFLR5, as it has no <explane>. (In XFLR5, export the plane with "
            "'Export to XML file'; project files (*.xfl) and polars cannot be read.)"
        )
    explane = root.children[0]
    planes = explane.find_all("plane")
    if len(planes) != 1:
        raise ValueError(f"{path} must have one <Plane>, but it has {len(planes)}.")
    plane = planes[0]

    def check_tags(element: _Element) -> None:
        for child in element.children:
            if element.tag in _XFLR5_TAGS:
                if child.tag not in _XFLR5_TAGS[element.tag].split():
                    notes.add(child.line, f"<{child.tag}> is not known; ignored.")
                else:
                    check_tags(child)

    check_tags(explane)

    unit = mass_unit = 1.0  # [m], [kg]
    for units in explane.find_all("units"):
        unit = units._get_numbers("length_unit_to_meter", [1.0], notes)[0]
        mass_unit = units._get_numbers("mass_unit_to_kg", [1.0], notes)[0]

    masses, points = [], []  # Everything that has a mass, as point masses

    def add_masses(
        part: _Element, position: np.ndarray, distribution: tuple | None
    ) -> None:
        for inertia in part.find_all("inertia"):
            for element in inertia.find_all("point_mass"):
                masses.append(element._get_numbers("mass", [0.0], notes)[0] * mass_unit)
                points.append(
                    position
                    + element._get_numbers("coordinates", [0.0, 0.0, 0.0], notes) * unit
                )
            # XFLR5 always gives this one in kg
            mass = inertia._get_numbers("volume_mass", [0.0], notes)[0]
            if mass > 0 and distribution is not None:
                weights, locations = distribution
                masses.extend(mass * weights / np.sum(weights))
                points.extend(locations)

    ### Find the airfoils
    found: dict[str, Airfoil] = {}
    lines_of_missing: dict[str, int] = {}
    for section in (
        section
        for wing in plane.find_all("wing")
        for sections in wing.find_all("sections")
        for section in sections.find_all("section")
    ):
        for tag in ("left_side_foilname", "right_side_foilname"):
            name = section.get(tag)
            if name not in found and name not in lines_of_missing:
                airfoil = _find_airfoil(name, path.parent, airfoils)
                if airfoil is None:
                    lines_of_missing[name] = section.line
                else:
                    found[name] = airfoil
    if lines_of_missing:
        raise ValueError(
            f"{path} has only the names of its airfoils, and these are neither in `airfoils`, nor in a "
            f"*.dat file in '{path.parent}', nor in AeroSandbox's database:\n"
            + "\n".join(
                f"  - '{name}' (line {line})" for name, line in lines_of_missing.items()
            )
            + "\nExport them from XFLR5 as *.dat files into that folder, or pass them, such as: "
            f"`airfoils={{'{next(iter(lines_of_missing))}': asb.Airfoil(...)}}`."
        )

    ### Build the wings
    wings = []
    for element in plane.find_all("wing"):
        position = element._get_numbers("position", [0.0, 0.0, 0.0], notes) * unit
        new_wings = _build_XFLR5_wing(element, position, unit, found, notes)
        distributions = [_distribute_mass_of_wing(wing) for wing in new_wings]
        add_masses(
            element,
            position,
            tuple(np.concatenate(arrays) for arrays in zip(*distributions)),
        )
        # The main wing is first, as it sets the reference values
        if element.get("type").upper() == "MAINWING":
            wings = new_wings + wings
        else:
            wings = wings + new_wings

    ### Build the fuselages
    fuselages = []
    for element in plane.find_all("body"):
        position = element._get_numbers("position", [0.0, 0.0, 0.0], notes) * unit
        position[1] = 0  # As in XFLR5
        fuselage = _build_XFLR5_body(element, position, unit, notes)
        fuselages.append(fuselage)
        add_masses(element, position, _distribute_mass_of_fuselage(fuselage))
        notes.add(
            element.line,
            f"the frames of the body '{fuselage.name}' become superellipses with the same width, height and "
            "area.",
        )

    add_masses(plane, np.zeros(3), None)
    mass_properties = None
    if np.sum(np.array(masses)) > 0:
        mass_properties = _mass_properties_of_points(np.array(masses), np.array(points))

    if warn:
        notes.warn()
    with warnings.catch_warnings():
        if not warn:
            warnings.simplefilter("ignore")
        airplane = Airplane(
            name=plane.get("name") or None,
            xyz_ref=None if mass_properties is None else mass_properties.xyz_cg,
            wings=wings,
            fuselages=fuselages,
        )
    return airplane, mass_properties


def _build_XFLR5_wing(
    element: _Element,
    position: np.ndarray,
    unit: float,
    airfoils: dict[str, Airfoil],
    notes: _Notes,
) -> list[Wing]:
    """
    Build an XFLR5 wing: a single one, unless it is a fin that is mirrored about its root.
    """
    name = element.get("name") or None
    is_fin = element.is_true("isfin") or element.get("type").upper() == "FIN"
    is_double_fin = is_fin and element.is_true("isdoublefin")
    is_mirrored_fin = is_fin and not is_double_fin and element.is_true("issymfin")
    sections = [
        section
        for parent in element.find_all("sections")
        for section in parent.find_all("section")
    ]
    if len(sections) < 2:
        raise notes.error(element.line, f"the wing '{name}' has fewer than 2 sections.")

    def get(tag: str, default: float = 0.0) -> np.ndarray:
        return np.concatenate([s._get_numbers(tag, [default], notes) for s in sections])

    ### Leave out the sections that XFLR5 does not use, as it skips panels that are shorter than 0.1 mm. If the
    ### sections on both sides of such a panel differ, the wing has a step there.
    lengths = np.abs(np.diff(get("y_position") * unit))
    is_panel = [False, *(lengths >= 1e-4), False]  # Before and after each section

    def shape(section: _Element) -> list:
        numbers = [section.get(tag) for tag in ("chord", "xoffset", "twist")]
        return [_read_numbers(number, 1) for number in numbers] + [
            section.get(f"{side}_side_foilname") for side in ("left", "right")
        ]

    used, is_step = [], []  # `is_step` tells whether there is one after each section
    for i, section in enumerate(sections):
        if not is_panel[i] and not is_panel[i + 1]:
            notes.add(section.line, "like XFLR5, ignores this section without a span.")
            continue
        if used and is_step[-1] and shape(section) == shape(used[-1]):
            used.pop()
            is_step.pop()
        used.append(section)
        is_step.append(not is_panel[i + 1])
    sections = used
    if not sections:
        raise notes.error(element.line, f"the wing '{name}' has no span.")

    ### Lay out the right half as if it was a wing: the sections are flat panels, turned by their dihedral
    y = get("y_position") * unit  # Along the wing, not along the y-axis
    lengths = np.where(is_step[:-1], 0, np.diff(y))
    chords = get("chord", 1.0) * unit
    dihedrals = get("dihedral")[:-1]
    quarter_chords = np.stack(
        [
            get("xoffset") * unit + chords / 4,
            y[0] + np.concatenate([[0], np.cumsum(lengths * np.cosd(dihedrals))]),
            np.concatenate([[0], np.cumsum(lengths * np.sind(dihedrals))]),
        ],
        axis=1,
    )

    ### The directions of the chords: turned by the twist, about an axis that is perpendicular to the mean
    ### normal vector of the neighboring panels. At the root, it always is the y-axis.
    panel_normals = [
        None if step else np.array([0, -np.sind(dihedral), np.cosd(dihedral)])
        for step, dihedral in zip(is_step, dihedrals)
    ]
    normals = [np.array([0.0, 0.0, 1.0])]
    for i in range(1, len(sections)):
        before = [normal for normal in panel_normals[:i] if normal is not None][-1:]
        after = [normal for normal in panel_normals[i:] if normal is not None][:1]
        normals.append(sum(before + after))
    normals = np.stack(normals)
    normals = normals / np.linalg.norm(normals, axis=1)[:, None]
    twists = get("twist")[:, None]
    chord_directions = (
        np.cosd(twists) * np.array([[1, 0, 0]]) - np.sind(twists) * normals
    )

    ### Put it into its place
    tilt = np.radians(element._get_numbers("tilt_angle", [0.0], notes)[0])
    about_y = np.rotation_matrix_3D(tilt, "y")
    about_z = np.rotation_matrix_3D(tilt, "z")
    # Each entry has the name, the rotation or reflection, and whether it is XFLR5's left half
    if is_double_fin:  # Turned by 90 degrees; the upper sides are inboard
        turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        placements = [(name, about_z.T @ turn, False)]
    elif (
        is_fin
    ):  # The left half, turned by -90 degrees; the upper sides are on the right
        turn = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        rotation = about_y if is_mirrored_fin else about_z
        placements = [(name, rotation @ turn, True)]
        if is_mirrored_fin:
            turn = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
            placements.append((f"{name} (lower half)", rotation @ turn, False))
    else:
        placements = [(name, about_y, False)]
    if not is_double_fin:  # Only those use it
        if position[1] != 0:
            notes.add(
                element.line,
                f"like XFLR5, ignores the y-position of the wing '{name}'.",
            )
        position = position * np.array([1, 0, 1])

    wings = []
    for wing_name, transformation, is_left_half in placements:
        side = "left_side_foilname" if is_left_half else "right_side_foilname"
        xsecs = []
        for section, quarter_chord, chord in zip(sections, quarter_chords, chords):
            if section.get("left_side_foilname") != section.get("right_side_foilname"):
                if not (is_fin and not is_double_fin):
                    notes.add(
                        section.line,
                        "the left and right airfoils differ; the right one is used on both sides.",
                    )
            xsecs.append(
                WingXSec(
                    xyz_le=transformation @ quarter_chord + position,
                    chord=chord,
                    airfoil=airfoils[section.get(side)],
                )
            )
        wing = Wing(name=wing_name, xsecs=xsecs, symmetric=is_double_fin or not is_fin)
        # The upper sides of the airfoils face XFLR5's z-axis, as turned: where the wing's own z-axis is the other way
        if wing._compute_frames()[2][0] @ transformation[:, 2] < 0:
            for xsec in xsecs:
                if abs(xsec.airfoil.max_camber()) > 1e-6:
                    name = f"{xsec.airfoil.name} (upside down)"
                    xsec.airfoil = xsec.airfoil.scale(1, -1)
                    xsec.airfoil.name = name

        ### So far, `xyz_le` has the quarter-chord points, and there is no twist
        for section, xsec, direction, _, y_local, z_local in zip(
            sections, xsecs, chord_directions, *wing._compute_frames()
        ):
            direction = transformation @ direction
            z_local = z_local / np.linalg.norm(z_local)
            xsec.twist_deg = np.arctan2d(-direction @ z_local, direction[0])
            skew = np.arcsind(np.clip(direction @ y_local, -1, 1))
            if abs(skew) > 0.1:
                notes.add(
                    section.line,
                    f"the twist and tilt of '{wing_name}' turn this chord line by {abs(skew):.1f} degrees "
                    "towards the span, as the wing has dihedral here. That is left out.",
                )
            xsec.xyz_le = xsec.xyz_le - xsec.chord / 4 * (
                np.cosd(xsec.twist_deg) * np.array([1, 0, 0])
                - np.sind(xsec.twist_deg) * z_local
            )

        ### At a step, XFLR5 puts the leading edges at the same y and z
        for i in range(1, len(xsecs)):
            if is_step[i - 1]:
                gap = (xsecs[i - 1].xyz_le - xsecs[i].xyz_le) * np.array([0, 1, 1])
                for xsec in xsecs[i:]:
                    xsec.xyz_le = xsec.xyz_le + gap
                if tilt != 0:
                    notes.add(
                        sections[i].line,
                        f"the tilt of '{wing_name}' is left out in the height of the step here.",
                    )
        wings.append(wing)
    return wings


def _build_XFLR5_body(
    element: _Element, position: np.ndarray, unit: float, notes: _Notes
) -> Fuselage:
    """
    Build the fuselage of an XFLR5 body, of which each frame has the points of its right half.
    """
    xsecs = []
    for frame in element.find_all("frame"):
        x = frame._get_numbers("position", [0.0, 0.0, 0.0], notes)[0] * unit
        points = np.array(
            [_read_numbers(p.text, 3) for p in frame.find_all("point")]
        ).reshape(-1, 3)
        y, z = points[:, 1:].T * unit
        if len(z) == 0:
            raise notes.error(frame.line, "this frame has no points.")
        width, height = 2 * np.max(np.abs(y)), np.max(z) - np.min(z)
        shape = 2.0
        if width * height > 0:
            half_area = abs(np.sum(y * np.roll(z, -1) - z * np.roll(y, -1))) / 2
            fraction = np.clip(2 * half_area / (width * height), 0.5, 0.99)
            shape = brentq(
                lambda s, fraction=fraction: (
                    FuselageXSec(width=1, height=1, shape=s).xsec_area() - fraction
                ),
                0.5,
                100,
            )
        xsecs.append(
            FuselageXSec(
                xyz_c=position + np.array([x, 0, (np.max(z) + np.min(z)) / 2]),
                width=width,
                height=height,
                shape=shape,
            )
        )
    if len(xsecs) < 2:
        raise notes.error(element.line, "this body has fewer than 2 frames.")
    return Fuselage(name=element.get("name") or None, xsecs=xsecs)


def _distribute_mass_of_wing(wing: Wing) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide a solid wing with the same density everywhere into points, like XFLR5.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The relative masses, with shape (n,), and the locations [m], with shape (n, 3).
    """
    # Of each airfoil: the area, the centroid, and the radius of gyration along the chord
    properties = []
    for xsec in wing.xsecs:
        airfoil, area = xsec.airfoil, xsec.airfoil.area()
        if area > 0:
            radius = abs(airfoil.Iyy() / area) ** 0.5
            properties.append((area, *airfoil.centroid(), radius))
        else:  # A flat plate
            properties.append((1e-6, 0.5, 0.0, 12**-0.5))
    areas, x, z, radii = np.array(properties).T

    fractions = (np.arange(20)[:, None] + 0.5) / 20  # Along each section

    def interpolate(values):
        """Go from a row for each cross-section to 20 rows for each section."""
        a, b = values[:-1, None], values[1:, None]
        return np.reshape(a + fractions * (b - a), (-1, values.shape[1]))

    front = wing._compute_points(x - radii, z)
    rear = wing._compute_points(x + radii, z)
    spans = np.linalg.norm((front[1:] - front[:-1])[:, 1:], axis=1)
    areas = areas * stack_attribute(wing.xsecs, "chord") ** 2
    weights = interpolate(areas[:, None])[:, 0] * np.repeat(spans, 20)
    weights = np.concatenate([weights, weights])
    points = np.concatenate([interpolate(front), interpolate(rear)])
    if wing.symmetric:
        weights = np.concatenate([weights, weights])
        points = np.concatenate([points, points * np.array([1, -1, 1])])
    return weights, points


def _distribute_mass_of_fuselage(fuselage: Fuselage) -> tuple[np.ndarray, np.ndarray]:
    """
    Divide the skin of a fuselage into points, like XFLR5. See `_distribute_mass_of_wing()`.
    """
    weights, points = [], []
    fractions = (np.arange(20) + 0.5) / 20
    for a, b in zip(fuselage.xsecs[:-1], fuselage.xsecs[1:]):
        size = np.linalg.norm(b.xyz_c - a.xyz_c) / 4
        for y, z in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            start, end = (
                xsec.xyz_c + np.array([0, y * xsec.width, z * xsec.height]) / 2
                for xsec in (a, b)
            )
            points.append(start + fractions[:, None] * (end - start))
            perimeters = a.xsec_perimeter(), b.xsec_perimeter()
            weights.append(
                size * (perimeters[0] + fractions * (perimeters[1] - perimeters[0]))
            )
    return np.concatenate(weights), np.concatenate(points)
