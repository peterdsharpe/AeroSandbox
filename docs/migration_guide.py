"""Write the guide to version 5 into the package, as plain Markdown: python docs/migration_guide.py

The page docs/guides/move-to-version-5.qmd is its one source. The package holds the guide as
aerosandbox/MIGRATING_TO_V5.md, so that each user has the guide of the version that they have, also without a network,
and errors that a script for version 4 is likely to meet end with its path (see `with_guide()` in
aerosandbox/_renamed.py). It is plain Markdown, for people and coding agents: no YAML, HTML, Quarto cells or attributes;
links to other pages are absolute, and those within the page go to its headings. docs/test_reference.py checks that the
file is up to date.
"""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent
PAGE = DOCS / "guides/move-to-version-5.qmd"
GUIDE = DOCS.parent / "aerosandbox/MIGRATING_TO_V5.md"
SITE = "https://peterdsharpe.github.io/AeroSandbox/"


def address(page: str) -> str:
    """The address on the site of a page, given as in a link of the guide's page: `01-installation.qmd` is `installation.html`."""
    path, _, anchor = (PAGE.parent / page).resolve().relative_to(DOCS).as_posix().partition("#")
    folder, _, name = path.rpartition("/")
    name = re.sub(r"^\d+-", "", name).removesuffix(".qmd") + ".html"
    return SITE + f"{folder}/{name}" + (f"#{anchor}" if anchor else "")


def markdown(text: str) -> str:
    """Return the page as plain Markdown."""
    header, body = re.fullmatch(r"---\n(.*?)\n---\n(.*)", text, re.DOTALL).groups()
    title = re.search(r'^title: "(.*)"$', header, re.MULTILINE)[1]

    # Each place by its name in the page, `{#sec-...}`, and by that of GitHub, which makes them from the headings. A
    # place in the text, `[]{#sec-...}`, is that of its heading.
    places, heading, in_code = {}, "", False
    for line in body.splitlines():
        in_code ^= line.startswith("```")
        if in_code:
            continue
        if match := re.fullmatch(r"#+ (.*?)(?: \{#(.*)\})?", line):
            heading = re.sub(r"[^\w\- ]", "", match[1].lower()).replace(" ", "-")
        if match := re.search(r"\{#(sec-[\w-]+)\}", line):
            places[match[1]] = heading

    lines, cell = [""], None  # `cell` is the kind of the code cell we are in, if any
    for line in body.splitlines():
        if cell is not None:
            if line == "```":
                if cell not in ("hidden", "html"):
                    lines.append(line)
                cell = None
            elif cell == "python" and line.startswith("#| include: false"):
                cell, lines[-1:] = "hidden", []  # A cell that the page doesn't show
            elif cell == "python" and not line.startswith("#| "):
                lines.append(line)
            elif cell not in ("python", "hidden", "html"):
                lines.append(line)
            continue
        if line.startswith("```{"):  # Cells of Quarto, such as ```{python} or ```{.python filename="compare.py"}
            cell = "html" if line == "```{=html}" else "python"
            if cell == "python":
                lines.append("```python")
            continue
        if line.startswith("```"):
            cell = "code"
            lines.append(line)
            continue
        if re.fullmatch(r":::.*|: \{tbl-colwidths=.*\}|\[\]\{#.*\}", line) or line == "" == lines[-1]:
            continue  # Divisions, widths of the columns of tables, places, and the empty lines that they leave
        line = re.sub(r" \{#sec-[\w-]+\}$", "", line)
        line = re.sub(r"\]\(#([\w-]+)\)", lambda m: f"](#{places[m[1]]})", line)
        line = re.sub(r"\]\(([\w./-]+\.qmd(?:#[\w-]+)?)\)", lambda m: f"]({address(m[1])})", line)
        lines.append(line)

    text = "\n".join(lines).strip()
    introduction = (
        f"This is the page {address(PAGE.name)} of the documentation site. The links lead to its other pages, each of "
        "which also exists as Markdown: replace `.html` by `.md` in its address."
    )
    return f"# {title}\n\n{introduction}\n\n{text}\n"


if __name__ == "__main__":
    GUIDE.write_text(markdown(PAGE.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"Wrote {GUIDE}")
