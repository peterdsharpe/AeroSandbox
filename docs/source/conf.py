# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import aerosandbox as asb
import datetime
import sys
import os
from pathlib import Path

# sys.path.insert(0,str(asb._asb_root.absolute()))
for x in os.walk(str(asb._asb_root.absolute())):
    sys.path.insert(0, x[0])

sys.path.insert(0, str(Path(__file__).parent.parent.absolute()))

project = "AeroSandbox"
copyright = f"2019-{datetime.datetime.now().year}, Peter Sharpe"
author = "Peter Sharpe"
release = asb.__version__

master_doc = "index"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx.ext.duration",
    "autoapi.extension",
]
# autosummary_generate = True
autoapi_type = "python"
autoapi_dirs = [str((asb._asb_root).absolute())]
autoapi_generate_api_docs = True
autodoc_typehints = "description"

exclude_patterns = []

autoapi_ignore = ["*/test_*.py", "*/ignore/*", "*_derivations/*"]
autoapi_options = [
    "members",
    "inherited-members",  # But see `skip_member()`
    "undoc-members",
    "private-members",
    "show-inheritance",
    "show-module-summary",
    "special-members",
    "imported-members",
]


def skip_member(app, what, name, obj, skip, options):
    """
    On the page of a class, show only those inherited methods that users could not find elsewhere: public ones from a
    private base class, such as `LiftingLine.run_with_stability_derivatives()`.
    """
    if obj.inherited:
        # AutoAPI looks for this line in the file of the subclass. Without the number, it makes no "[source]" link.
        obj.obj.pop("from_line_no", None)
        return skip or not (
            obj.obj["inherited_from"]["name"].startswith("_")
            and not obj.short_name.startswith("_")
        )
    return skip


def setup(app):
    app.connect("autoapi-skip-member", skip_member)


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"

# -- Options for LaTeX output ------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-latex-output

latex_elements = {
    "papersize": "letterpaper",
    "pointsize": "11pt",
    "preamble": r"\usepackage{enumitem}\setlistdepth{99}",
    "figure_align": "htbp",
}
