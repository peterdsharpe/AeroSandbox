"""
Changes to how Great Docs shows the API reference (see `api_reference_extension` in its settings):

- The parameters of a class are on top of its page. We document them in `__init__()`, which Great Docs would
  show somewhere in the middle of the list of methods.
- A method without a docstring gets that of the base class, as in `help()`. Otherwise, it would be left out.
- Words such as `alpha` in docstrings are parameters: they don't link to an attribute or a function that happens
  to have the same name. (Functions are written as `run()`.)
- A class with inherited methods does not list those that all objects have, such as `save()`.
- A page with all functions of a module says where to import them from, and the index lists their names.
"""

import re

import griffe as gf
from great_docs.pandoc.blocks import Blocks
from great_docs.rendering import APIPageRenderer, ClassRenderer, Renderers


def split_at_first_section(docstring: str) -> tuple[str, str]:
    """Split a docstring into its text and its sections, such as "Parameters"."""
    match = re.search(r"^\S.*\n-{3,}$", docstring, flags=re.MULTILINE)
    start = match.start() if match else len(docstring)
    return docstring[:start].rstrip(), docstring[start:]


HIDDEN = {
    "__init__",  # Its docstring is in that of its class, see below
    "__array__",
    "__new__",
    "__setattr__",
    "__getattr__",
    "export_XFLR",  # Deprecated
    "substitute_solution",  # Deprecated
    "calculate_streamlines",  # Deprecated
}


def get_inherited_docstring(obj) -> gf.Docstring | None:
    if not (obj.parent and obj.parent.is_class) or obj.name.startswith("_"):
        return None
    for base in obj.parent.mro():
        method = base.members.get(obj.name)
        if method is not None and method.docstring:
            return gf.Docstring(method.docstring.value, parent=obj)
    return None


def prepare_docstring(obj):
    if obj.is_function and obj.name in HIDDEN:
        return None

    obj.docstring = obj.docstring or get_inherited_docstring(obj)
    if obj.is_class and obj.docstring:
        constructor = obj.all_members.get("__init__")
        if constructor is not None and constructor.docstring:
            class_text, class_sections = split_at_first_section(obj.docstring.value)
            text, sections = split_at_first_section(constructor.docstring.value)
            # The summary of `__init__()` only says that it makes an object, so leave it out
            _, _, text = text.partition("\n\n")
            obj.docstring.value = "\n\n".join(
                part.strip("\n")
                for part in (class_text, text, sections, class_sections)
                if part.strip()
            )
    return obj


def do_not_link_parameters(page: str) -> str:
    """Mark all code in the text of a page that is a word in lower case, but not in blocks of code."""
    parts = re.split(r"(^ *```.*?^ *```$)", page, flags=re.MULTILINE | re.DOTALL)
    parts[::2] = [
        re.sub(r"(?<!`)(`{1,2})[a-z]\w*\1(?![`{])", r"\g<0>{.gd-no-link}", part)
        for part in parts[::2]
    ]
    return "".join(parts)


class ClassWithoutBasicsRenderer(ClassRenderer):
    def __post_init__(self):
        basics = "aerosandbox.common."
        if not self.node.obj.canonical_path.startswith(basics):
            self.node = self.node.replace(
                members=[
                    member
                    for member in self.node.members
                    if not member.obj.canonical_path.startswith(basics)
                ]
            )
        super().__post_init__()


class PageRenderer(APIPageRenderer):
    def __post_init__(self):
        super().__post_init__()
        # A page with several names has a summary, whose title is a module or a topic
        if self.page.summary:
            self.short_names = [doc.name.split(".")[-1] for doc in self.page.contents]
            self.page = self.page.replace(
                contents=[
                    doc.replace(name=name)
                    for doc, name in zip(self.page.contents, self.short_names)
                ]
            )

    def render_body(self):
        body = do_not_link_parameters(str(super().render_body()))
        if not self.page.summary:
            return body
        modules = dict.fromkeys(
            doc.lookup_path.rpartition(".")[0] for doc in self.page.contents
        )
        where = ", ".join(f"`{module}`" for module in modules)
        return Blocks([f"{self.page.summary.desc} In {where}.", body])

    def render_summary(self):
        if not self.page.summary:
            return super().render_summary()
        [(link, description)] = super().render_summary()
        names = ", ".join(
            f"[{name}]({self.path}#{doc.anchor})"
            for doc, name in zip(self.page.contents, self.short_names)
        )
        return [(link, f"{description}\n\n[{names}]{{.reference-names}}")]


def setup(extension):
    extension.on_object_resolved(prepare_docstring)
    extension.set_renderers(
        Renderers(classes=ClassWithoutBasicsRenderer, api_pages=PageRenderer)
    )
