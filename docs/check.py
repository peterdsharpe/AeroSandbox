"""Check the built site: every link, picture and script within docs/_site/ must lead to something.

python docs/check.py
"""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE = Path(__file__).resolve().parent / "_site"
ADDRESS = "https://peterdsharpe.github.io/AeroSandbox/"
SKIP = ("site_libs", "_extensions")  # Not our pages


class Page(HTMLParser):
    """The addresses on a page, and the names of the places that links can lead to."""

    def __init__(self, file):
        super().__init__()
        self.links, self.anchors = set(), set()
        self.feed(file.read_text())

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        self.anchors.update(
            attributes[name] for name in ("id", "name") if attributes.get(name)
        )
        if attributes.get("content", "").startswith(ADDRESS):
            # A picture for social media, for example
            self.links.add(attributes["content"])
        self.links.update(
            attributes[name]
            for name in ("href", "src", "srcset")
            if attributes.get(name)
        )


pages = {
    file: Page(file)
    for file in SITE.rglob("*.html")
    if not str(file.relative_to(SITE)).startswith(SKIP)
}
problems, n_links = [], 0
for file, page in pages.items():
    for link in page.links:
        address = urljoin(ADDRESS + file.relative_to(SITE).as_posix(), link)
        parts = urlsplit(link)
        if (parts.scheme or parts.netloc) and not address.startswith(ADDRESS):
            continue  # Another site, or an email address
        n_links += 1
        parts = urlsplit(address.removeprefix(ADDRESS))
        target = SITE / unquote(parts.path)
        if target.is_dir():
            target /= "index.html"
        if not target.exists():
            problems.append(f"{file.relative_to(SITE)}: no file for {link}")
        elif (
            parts.fragment
            and target in pages
            and unquote(parts.fragment) not in pages[target].anchors
        ):
            problems.append(
                f"{file.relative_to(SITE)}: no such place on the page: {link}"
            )

print(
    f"{len(pages)} pages with {n_links} links within the site, {len(problems)} broken"
)
sys.exit("\n".join(sorted(problems)) or 0)
