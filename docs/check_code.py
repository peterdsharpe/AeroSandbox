"""Run the code of the pages as a reader does: copied from the page, cell by cell, after `pip install "aerosandbox[full]"`.

    python docs/check_code.py [--jobs 4] [pages]

Run this in an environment with only `aerosandbox[full]`, and `torch` for the page on gradients. It takes pages (`.qmd`)
and tutorials (`.ipynb`); without any, it takes all. The cells of a page that a reader can see, open or folded, run in order in an empty folder. Besides, an
open cell must not need anything from a folded or hidden one: readers copy what they see. In a tutorial, only the open
cells run here, because its folded ones need Jupyter. (`docs/build.py` runs them there.) Data files of this repository,
which the pages load from GitHub, come from this checkout.
"""

import argparse
import ast
import builtins
import concurrent.futures
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ON_GITHUB = "https://raw.githubusercontent.com/peterdsharpe/AeroSandbox/HEAD"


def read_cells(path):
    """Return (line or number, code, options) for each code cell of a page."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".qmd":
        cells = [
            (text[: m.start()].count("\n") + 1, m[1], set())
            for m in re.finditer(
                r"^```\{python\}\n(.*?)^```", text, re.DOTALL | re.MULTILINE
            )
        ]
    else:
        cells = [
            (number, "".join(cell["source"]), set(cell["metadata"].get("tags", [])))
            for number, cell in enumerate(json.loads(text)["cells"], start=1)
            if cell["cell_type"] == "code"
        ]
    result = []
    for place, code, tags in cells:
        options = dict(re.findall(r"^#\| *([\w-]+): *(.*)$", code, re.MULTILINE))
        hidden = "false" in (options.get("echo"), options.get("include")) or tags & {
            "remove-input",
            "remove-cell",
        }
        folded = options.get("code-fold") == "true" or "hide-input" in tags
        state = "hidden" if hidden else "folded" if folded else "open"
        result.append((place, code, state, options))
    return result


def names_in(code):
    """Return the names that a cell defines, and those that it uses without defining them first."""
    defined, used = set(), set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.alias):
            defined.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.Name):
            (used if isinstance(node.ctx, ast.Load) else defined).add(node.id)
    return defined, used - defined - set(dir(builtins))


def check_names(cells):
    """Yield a message for each open cell that needs a name from a cell that is folded or hidden."""
    from_open, from_others = set(), set()
    for place, code, state, _ in cells:
        code = re.sub(r"^( *)[%!].*", r"\1pass", code, flags=re.MULTILINE)  # %pip, ...
        defined, needed = names_in(code)
        if state == "open":
            for name in sorted(needed & from_others - from_open):
                yield f"  {place}: this open cell needs `{name}` from a cell that is folded or hidden"
            from_open |= defined
        else:
            from_others |= defined


def check_inline(path):
    """
    Yield a message for each old name of an angle in an inline `{python} ...` expression of the text.

    Quarto evaluates these with the hidden cells, which this script does not run, so it only reads them for old names.
    """
    from aerosandbox._renamed import RENAMED

    text = path.read_text(encoding="utf-8") if path.suffix == ".qmd" else ""
    for match in re.finditer(r"`\{python\} ([^`]*)`", text):
        for node in ast.walk(ast.parse(match[1].replace('\\"', '"'))):
            name = getattr(node, "attr", None) or getattr(
                getattr(node, "slice", None), "value", None
            )
            if isinstance(name, str) and name in RENAMED:
                line = text[: match.start()].count("\n") + 1
                yield f"  {line}: the inline expression uses `{name}`, which is now `{RENAMED[name]}`"


def run(path):
    """Run the cells of one page that a reader can see, and return the number of problems."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotly.basedatatypes import BaseFigure

    BaseFigure.show = lambda *_, **__: None  # It would open a browser

    if not sys.warnoptions:  # Such as `PYTHONWARNINGS=error::FutureWarning`, which finds what AeroSandbox 5.0 changes
        warnings.filterwarnings("ignore")
    path = path.resolve()
    cells = read_cells(path)
    problems = list(check_names(cells)) + list(check_inline(path))
    namespace = {"__name__": "__main__"}
    count = 0
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        for place, code, state, options in cells:
            if state == "hidden" or options.get("eval") == "false":
                continue
            if state == "folded" and path.suffix == ".ipynb":
                continue
            count += 1
            code = code.replace(ON_GITHUB, DOCS.parent.as_uri())
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(code, str(place), "exec"), namespace)  # noqa: S102
            except Exception as error:  # noqa: BLE001 (whatever a reader would run into)
                if options.get("error") == "true":
                    continue
                line = [
                    f.lineno
                    for f in traceback.extract_tb(error.__traceback__)
                    if f.filename == str(place)
                ]
                problems.append(
                    f"  {place}, line {line[-1] if line else '?'}: {type(error).__name__}: {str(error)[:300]}"
                )
            finally:
                plt.close("all")
    print(f"{count} cells, {len(problems)} problems", *problems, sep="\n")
    return len(problems)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pages", nargs="*", type=Path)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument(
        "--one", action="store_true", help=argparse.SUPPRESS
    )  # A page in a process of its own
    options = parser.parse_args()
    if options.one:
        sys.exit(run(options.pages[0]) > 0)

    pages = options.pages or sorted(
        [
            *DOCS.glob("*/*.qmd"),
            *DOCS.glob("*.qmd"),
            *DOCS.parent.glob("tutorial/*.ipynb"),
        ]
    )
    pages = [
        p
        for p in pages
        if any(state != "hidden" for _, _, state, _ in read_cells(p))
        or "`{python} " in p.read_text(encoding="utf-8")
    ]
    environment = {
        **os.environ,
        "PYVISTA_OFF_SCREEN": "true",
        "OMP_NUM_THREADS": "1",
    }

    def check(page):
        start = time.time()
        command = [sys.executable, __file__, "--one", page]
        result = subprocess.run(
            command, env=environment, capture_output=True, text=True, check=False
        )
        output = result.stdout.strip() or result.stderr.strip()[-1500:]
        print(f"{page.name} ({time.time() - start:.0f} s): {output}", flush=True)
        return result.returncode == 0

    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        good = list(pool.map(check, pages))
    print(f"{sum(good)} of {len(pages)} pages work when a reader copies their code")
    sys.exit(not all(good))


if __name__ == "__main__":
    main()
