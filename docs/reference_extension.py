"""
Three changes to how Great Docs shows the API reference (see `api_reference_extension` in its settings):

- The parameters of a class are on top of its page. We document them in `__init__()`, which Great Docs would
  show somewhere in the middle of the list of methods.
- A class with inherited methods does not list those that all objects have, such as `save()`.
- A page with all functions of a module says where to import them from, and the index lists their names.
"""

import re

from great_docs.rendering import APIPageRenderer, ClassRenderer, Renderers
from great_docs.pandoc.blocks import Blocks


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
    "export_XFLR",  # Deprecated
    "substitute_solution",  # Deprecated
}


def move_parameters_to_class(obj):
    if obj.is_function and obj.name in HIDDEN:
        return None

    if obj.is_class and obj.docstring:
        constructor = obj.all_members.get("__init__")
        if constructor is not None and constructor.docstring:
            class_text, class_sections = split_at_first_section(obj.docstring.value)
            text, sections = split_at_first_section(constructor.docstring.value)
            _, _, text = text.partition(
                "\n\n"
            )  # Its summary only says that it makes an object
            obj.docstring.value = "\n\n".join(
                part.strip("\n")
                for part in (class_text, text, sections, class_sections)
                if part.strip()
            )
    return obj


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
        if (
            self.page.summary
        ):  # A page with several names, whose title is their module or topic
            self.short_names = [doc.name.split(".")[-1] for doc in self.page.contents]
            self.page = self.page.replace(
                contents=[
                    doc.replace(name=name)
                    for doc, name in zip(self.page.contents, self.short_names)
                ]
            )

    def render_body(self):
        if not self.page.summary:
            return super().render_body()
        modules = dict.fromkeys(
            doc.lookup_path.rpartition(".")[0] for doc in self.page.contents
        )
        where = ", ".join(f"`{module}`" for module in modules)
        return Blocks([f"{self.page.summary.desc} In {where}.", super().render_body()])

    def render_summary(self):
        if not self.page.summary:
            return super().render_summary()
        [(link, description)] = super().render_summary()
        names = ", ".join(
            f"[`{name}`]({self.path}#{doc.anchor})"
            for doc, name in zip(self.page.contents, self.short_names)
        )
        return [(link, f"{description}\n\n{names}")]


def setup(extension):
    extension.on_object_resolved(move_parameters_to_class)
    extension.set_renderers(
        Renderers(classes=ClassWithoutBasicsRenderer, api_pages=PageRenderer)
    )
