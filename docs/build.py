"""Build the documentation site: python docs/build.py [options for `great-docs build`]

    pip install -r docs/requirements.txt    (and Quarto 1.11, from https://quarto.org)
    python docs/build.py                    result: docs/_site/
    PYTHONPATH=docs quarto preview docs/guides/geometry.qmd      one page, while you write it

Great Docs builds the site from docs/great-docs.yml. This script does what it cannot do:

* It runs the tutorials (tutorial/*.ipynb, listed in docs/tutorials.yml), and writes them to docs/tutorials/ with
  their results, a header, and buttons for Colab and download. It also writes the gallery there.
* It writes the overviews of the guides and of the accuracy pages, with a card for each page. The picture on the card
  comes from a hidden cell of the page: see `card` in docs/_common.py.
* It lets all pages use the installed AeroSandbox. Great Docs would use the one in this repository, but readers have
  the one from PyPI. Only the API reference describes the code of this repository.
* It runs pages again if the version of AeroSandbox or NeuralFoil has changed, not only if the page has. While the version
  is not released ("dev"), any change of the installed AeroSandbox counts.
* It lets links to files on GitHub lead to the version that the site shows, given by the environment variable REF.
"""

import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from html import escape
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient

DOCS = Path(__file__).resolve().parent
REPOSITORY = DOCS.parent
PAGES = (
    DOCS / "tutorials"
)  # Written by this script, like everything in DOWNLOADS and CACHE
DOWNLOADS = DOCS / "downloads"
CACHE = DOCS / "_cache"
SITE = "https://peterdsharpe.github.io/AeroSandbox/"
GITHUB = "peterdsharpe/AeroSandbox/blob/main/"
VERSIONS = " ".join(f"{name} {version(name)}" for name in ("aerosandbox", "neuralfoil"))
if "dev" in version("aerosandbox"):  # This version still changes
    folder = Path(find_spec("aerosandbox").origin).parent
    files = sorted(f for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    code = b"".join(str(f.relative_to(folder)).encode() + f.read_bytes() for f in files)
    VERSIONS += " " + hashlib.sha256(code).hexdigest()


def set_up_environment():
    """Pages and tutorials run with the installed packages, plus docs/_common.py, and open no windows."""
    kernel = CACHE / "kernels/python3/kernel.json"
    kernel.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    settings = dict(
        argv=command,
        display_name="Python 3",
        language="python",
        env=dict(PYTHONPATH=str(DOCS)),
    )
    kernel.write_text(json.dumps(settings))
    os.environ.update(
        JUPYTER_PATH=str(CACHE), PYVISTA_OFF_SCREEN="true", BROWSER="true"
    )


def forget_results_of_other_versions():
    """Quarto keeps the results of each page in docs/_freeze until the text of the page changes."""
    scripts = sorted((REPOSITORY / "aerosandbox/.agents/skills/aerosandbox/examples").glob("*.py"))  # Pages run them
    code = b"".join(file.read_bytes() for file in [DOCS / "_common.py", *scripts])
    key = VERSIONS + hashlib.sha256(code).hexdigest()
    record = DOCS / "_freeze/versions.txt"
    if record.parent.exists() and not (record.exists() and record.read_text() == key):
        shutil.rmtree(record.parent)
    record.parent.mkdir(exist_ok=True)
    record.write_text(key)


def run(source, topic):
    """The notebook with its results, and the picture for the top of the page, from the figure named `lead`."""
    key = hashlib.sha256((source.read_text() + VERSIONS).encode()).hexdigest()[:16]
    results, picture = [
        CACHE / f"tutorials/{topic}-{key}{suffix}" for suffix in (".ipynb", ".png")
    ]
    if not (results.exists() and picture.exists()):
        print(f"Running {source.relative_to(REPOSITORY)}", flush=True)
        shutil.rmtree(CACHE / "tutorials" / topic, ignore_errors=True)
        results.parent.mkdir(parents=True, exist_ok=True)
        notebook = nbformat.read(source, 4)
        save = f"lead.savefig({str(picture)!r}, dpi=200, bbox_inches=None)"
        notebook.cells.append(nbformat.v4.new_code_cell(save))
        folder = {"metadata": {"path": str(source.parent)}}
        NotebookClient(
            notebook, timeout=1800, kernel_name="python3", resources=folder
        ).execute()
        notebook.cells.pop()
        nbformat.write(notebook, results)
    return nbformat.read(results, 4), picture.read_bytes()


def load_3d_figures_later(notebook):
    """Leave the scripts of Plotly's figures to docs/scripts.html. Else the page waits for 7 MB of JavaScript."""
    for cell in notebook.cells:
        for output in list(cell.get("outputs", [])):
            text = output.get("data", {}).get("text/html", "")
            if "Plotly.newPlot" in text:
                library = re.search(r'src="(https://cdn\.plot\.ly/[^"]+)"', text)[1]
                *others, draw = re.findall(r"\s*<script.*?</script>", text, re.S)
                for script in others:
                    text = text.replace(script, "")
                tag = f'<script type="text/plain" data-library="{library}">'  # The browser doesn't run this type
                output.data = {"text/html": text.replace(draw, re.sub(r"<script.*?>", tag, draw, count=1))}
            elif "PlotlyConfig" in text:  # Loads the library for a whole notebook
                cell.outputs.remove(output)


def write_tutorial(number, topic):
    """Write the page of a tutorial, and return its card for the gallery."""
    source = REPOSITORY / f"tutorial/{topic}.ipynb"
    notebook, picture = run(source, topic)
    load_3d_figures_later(notebook)
    (PAGES / f"{topic}.png").write_bytes(picture)
    shutil.copy(source, DOWNLOADS / f"{topic}.ipynb")

    # The first cell: "# Title", "*Question* · minutes · what you need", "![picture](address on the site)", text
    first = notebook.cells[0]
    title, question, facts, alt, address, text = re.fullmatch(
        r"# ([^\n]+)\n\n\*([^\n]+?)\* · ([^\n]+)\n\n!\[([^\n]*)\]\(([^)\n]+)\)\n*(.*)",
        first.source,
        re.S,
    ).groups()
    picture_address = f"{SITE}tutorials/{topic}.png"
    assert address == picture_address, f"{source}: the picture must be {picture_address}"
    first.source = f"""::: {{.tutorial-bar}}
[{facts}]{{.facts}}
[Open in Colab](https://colab.research.google.com/github/{GITHUB}tutorial/{topic}.ipynb){{.btn .btn-primary}}
[Download notebook](../downloads/{topic}.ipynb){{.btn .btn-outline-primary download="{topic}.ipynb"}}
:::

```{{=html}}
<img src="{topic}.png" alt="{escape(alt)}">
```

{text}"""
    header = {
        "title": title,
        "subtitle": question,
        "description": question,
        "pagetitle": f"{topic.replace('-', ' ').capitalize()}: {title}",  # For search engines
        "image": f"{topic}.png",
        "from": "markdown+lists_without_preceding_blankline",  # As in Jupyter
    }
    notebook.cells.insert(
        0,
        nbformat.v4.new_raw_cell(
            f"---\n{yaml.safe_dump(header, allow_unicode=True)}---"
        ),
    )
    # The number sets the order at the side of the page. Great Docs leaves it out of the address.
    nbformat.write(notebook, PAGES / f"{number:02}-{topic}.ipynb")
    return (
        f'<a href="{topic}.html"><img src="{topic}.png" alt="" loading="lazy">'
        f"<b>{title}</b><span>{question}</span><small>{facts.split(' · ')[0]}</small></a>\n"
    )


def write_tutorials():
    """Write all pages listed in docs/tutorials.yml, and the gallery."""
    for folder in (PAGES, DOWNLOADS):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
    number = itertools.count(1)
    settings = yaml.safe_load((DOCS / "tutorials.yml").read_text())
    header = settings["header"]
    gallery = f"---\n{yaml.safe_dump(header, allow_unicode=True)}---\n\n{header['description']}\n"
    for section in settings["sections"]:
        cards = section.get("cards", "") + "".join(
            write_tutorial(next(number), topic)
            for topic in section.get("tutorials", [])
        )
        gallery += f'\n## {section["title"]}\n\n{section["text"]}\n\n```{{=html}}\n<div class="cards">\n{cards}</div>\n```\n'
    (PAGES / "index.qmd").write_text(gallery)


def read_header(folder, name):
    """Return the header of a page. The number in front of some file names is not part of the address."""
    file = next(f for f in folder.iterdir() if re.sub(r"^\d+-", "", f.name) == name)
    text = file.read_text()
    if name.endswith(".ipynb"):
        text = nbformat.reads(text, 4).cells[0].source + "\n"
    return yaml.safe_load(text.split("---\n", 2)[1])


def write_overview(section, lead):
    """Write the overview of a section: a card for each page.

    On top is the picture that the page draws in its hidden cell `card` (see `_common.card`), or `card` from the header of
    the page: a piece of code.
    """
    folder = DOCS / section["dir"]
    header = {"title": section["title"], "description": re.sub(r"\[(.*?)\]\(.*?\)", r"\1", lead)}
    text = f"---\n{yaml.safe_dump(header, allow_unicode=True)}page-layout: full\ntoc: false\n---\n\n{lead}\n"
    for group in section["sidebar_groups"]:
        cards = ""
        for name in group["contents"]:
            page, header = Path(name).stem, read_header(folder, name)
            if "card" in header:
                top = f"<code>{escape(header['card']).replace('_', '_<wbr>')}</code>"
            else:
                top = f'<img src="{page}_files/figure-html/card-output-1.png" alt="" loading="lazy">'
            cards += f'<a href="{page}.html">{top}<b>{escape(header["title"])}</b></a>\n'
        if len(section["sidebar_groups"]) > 1:
            text += f"\n## {group['section']}\n"
        text += f'\n```{{=html}}\n<div class="cards">\n{cards}</div>\n```\n'
    (folder / "index.qmd").write_text(text)


def write_whats_new():
    """The changelog as a page, from the newest release on."""
    header = {"title": "What's new", "description": "What changed in each version of AeroSandbox: new features, repairs, and what to check in your code."}
    released = (REPOSITORY / "CHANGELOG.md").read_text().split("# Released versions\n", 1)[1]
    (DOCS / "get-started/04-whats-new.qmd").write_text(f"---\n{yaml.safe_dump(header, allow_unicode=True)}---\n{released}")


def write_llms_txt(sections):
    """Write docs/llms.txt, an index of all pages for AI agents. (That of Great Docs lists only the API reference.)"""
    text = f"""# AeroSandbox

> A Python library to design and optimize airplanes: geometry, aerodynamics, stability, propulsion, weights, structures,
> and flight paths, all with one gradient-based optimizer. Install it with `pip install "aerosandbox[full]"`.

Before you write code with it, read [its skill for AI agents](https://raw.githubusercontent.com/peterdsharpe/AeroSandbox/HEAD/aerosandbox/.agents/skills/aerosandbox/SKILL.md): one page on which tool fits which task, what each one leaves out, and where to find twelve tested scripts. All public classes and functions are in the [API reference]({SITE}reference/index.md). In Python, `help()` prints the same text.

To move a script written for AeroSandbox 4, read [Move a script to AeroSandbox 5]({SITE}guides/move-to-version-5.md) first; the package holds it, too, as `aerosandbox/MIGRATING_TO_V5.md`.
"""
    for section in sections:
        folder = DOCS / section["dir"]
        tutorials = [re.sub(r"^\d+-", "", f.name) for f in sorted(folder.glob("*.ipynb"))]
        for group in section.get("sidebar_groups", [{"section": section["title"], "contents": tutorials}]):
            text += f"\n## {': '.join(dict.fromkeys([section['title'], group['section']]))}\n\n"
            for name in group["contents"]:
                header = read_header(folder, name)
                address = f"{SITE}{section['dir']}/{Path(name).stem}.md"
                text += f"- [{header['title']}]({address}): {header['description']}\n"
    (DOCS / "llms.txt").write_text(text)


def pin_links(site):
    """
    Let links to files of this repository lead to the commit or tag in REF, not to the newest ones.

    Else, readers would get notebooks and scripts that need a newer AeroSandbox than the one that this site is about.
    """
    ref = os.environ.get("REF")
    if not ref:  # Such as a preview on your own computer
        return
    pattern = r"(peterdsharpe/AeroSandbox/(?:blob/|tree/)?)(?:main|HEAD)/"
    link = rf"\g<1>{ref}/"
    for path in site.rglob("*"):
        if path.suffix in {".html", ".ipynb", ".json", ".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            path.write_text(re.sub(pattern, link, text), encoding="utf-8")


if __name__ == "__main__":
    set_up_environment()
    forget_results_of_other_versions()
    write_tutorials()
    sections = yaml.safe_load((DOCS / "great-docs.yml").read_text())["sections"]
    for section in sections:
        if "overview" in section:
            write_overview(section, section["overview"])
    write_whats_new()
    write_llms_txt(sections)
    great_docs = Path(sys.executable).with_name("great-docs")
    command = [great_docs, "build", *sys.argv[1:]]
    # For the API reference: else Great Docs mixes the code of this repository with that of the installed package
    environment = os.environ | {"PYTHONPATH": str(REPOSITORY)}
    subprocess.run(command, cwd=REPOSITORY, env=environment, check=True)
    pin_links(DOCS / "_site")
