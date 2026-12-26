from aerosandbox import _version5
from pathlib import Path

_version5.warn(
    "The script `aerosandbox.geometry.airfoil.airfoil_database.utils.convert_all_files_to_ascii` is gone in "
    "AeroSandbox 5.0."
)

db = Path(__file__).parent.parent

for file in db.glob("*.dat"):
    with open(file, "r") as f:
        s = f.read()

    s_fixed = s.encode("ascii", "ignore").decode()

    if s != s_fixed:
        with open(file, "w+") as f:
            f.write(s_fixed)
