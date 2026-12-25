"""Build the documentation site: python docs/build.py [options for `great-docs build`]

    pip install -r docs/requirements.txt    (and Quarto 1.11, from https://quarto.org)
    python docs/build.py                    result: docs/_site/
    PYTHONPATH=docs quarto preview docs/guides/geometry.qmd      one page, while you write it

Great Docs builds the site from docs/great-docs.yml and docs/reference.yml. This script does what it cannot do:

* It runs the tutorials (tutorial/*.ipynb, listed in docs/tutorials.yml), and writes them to docs/tutorials/ with
  their results, a header, and buttons for Colab and download. It also writes the gallery there.
* It lets all pages use the installed AeroSandbox. Great Docs would use the one in this repository, but readers have
  the one from PyPI.
* It runs pages again if the version of AeroSandbox or NeuralFoil has changed, not only if the page has.
"""

import base64
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from urllib.parse import quote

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
SITE = "https://peterdsharpe.github.io/AeroSandbox/tutorials/"
GITHUB = "peterdsharpe/AeroSandbox/blob/main/"
VERSIONS = " ".join(f"{name} {version(name)}" for name in ("aerosandbox", "neuralfoil"))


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
    key = VERSIONS + hashlib.sha256((DOCS / "_common.py").read_bytes()).hexdigest()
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


def write_tutorial(number, topic, path):
    """Write the page of a tutorial, and return its card for the gallery."""
    source = REPOSITORY / (path or f"tutorial/{topic}.ipynb")
    if path:  # One of the old notebooks, until its new version comes: it has its results, and a cell tagged `lead`
        notebook = nbformat.read(source, 4)
        lead = next(
            cell for cell in notebook.cells if "lead" in cell.metadata.get("tags", [])
        )
        image = next(
            output.data["image/png"]
            for output in lead.outputs
            if "image/png" in output.get("data", {})
        )
        picture = base64.b64decode(image)
        if (source.parent / "assets").is_dir():
            shutil.copytree(
                source.parent / "assets", PAGES / "assets", dirs_exist_ok=True
            )
    else:
        notebook, picture = run(source, topic)
    (PAGES / f"{topic}.png").write_bytes(picture)
    shutil.copy(source, DOWNLOADS / f"{topic}.ipynb")

    # The first cell: "# Title", "*Question* · minutes · what you need", "![picture](address on the site)", text
    first = notebook.cells[0]
    title, question, facts, alt, address, text = re.fullmatch(
        r"# ([^\n]+)\n\n\*([^\n]+?)\* · ([^\n]+)\n\n!\[([^\n]*)\]\(([^)\n]+)\)\n*(.*)",
        first.source,
        re.S,
    ).groups()
    assert address == f"{SITE}{topic}.png", (
        f"{source}: the picture must be {SITE}{topic}.png"
    )
    first.source = f"""::: {{.tutorial-bar}}
[{facts}]{{.facts}}
[Open in Colab](https://colab.research.google.com/github/{GITHUB}{quote(str(source.relative_to(REPOSITORY)))}){{.btn .btn-primary}}
[Download notebook](../downloads/{topic}.ipynb){{.btn .btn-outline-primary download="{topic}.ipynb"}}
:::

![]({topic}.png){{.lead fig-alt="{alt}"}}

{text}"""
    header = {
        "title": title,
        "subtitle": question,
        "description": question,
        "pagetitle": f"{topic.replace('-', ' ').capitalize()}: {title}",  # For search engines
        "image": f"{topic}.png",
        "from": "markdown+lists_without_preceding_blankline",  # As in Jupyter
        "shift-heading-level-by": 0,  # Else the search has one entry for the page, not one for each section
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
        cards = [
            write_tutorial(next(number), topic, path)
            for topic, path in section["tutorials"].items()
        ]
        gallery += f'\n## {section["title"]}\n\n{section["text"]}\n\n```{{=html}}\n<div class="cards">\n{"".join(cards)}</div>\n```\n'
    (PAGES / "index.qmd").write_text(gallery)


if __name__ == "__main__":
    set_up_environment()
    forget_results_of_other_versions()
    write_tutorials()
    settings = DOCS / "_settings.yml"  # Great Docs reads only one file
    parts = [(DOCS / name).read_text() for name in ("great-docs.yml", "reference.yml")]
    settings.write_text("\n".join(parts))
    great_docs = [Path(sys.executable).with_name("great-docs"), "build"]
    command = [*great_docs, "--config", settings, *sys.argv[1:]]
    sys.exit(subprocess.run(command, cwd=REPOSITORY).returncode)
