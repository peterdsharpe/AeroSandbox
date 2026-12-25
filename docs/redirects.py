"""Keep the addresses of "The AeroSandbox Book" alive, the documentation until December 2026.

    python docs/redirects.py <folder of the built site>

Run this after the build. For each old page in `old_addresses.json`, it writes a small page that sends readers on to the
new one. A section is found by its label, wherever its text is now: `{#sec-...}` in the sources, `id="sec-..."` in the
site. So a label must move with its text. If the text is gone, say in `old_addresses.json` where readers should go
instead: "moved": {"sec-...": "tutorials/wing-design.html"}. This script fails if a section has no new home.
"""

import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title} (moved)</title>
<link rel="canonical" href="https://peterdsharpe.github.io/AeroSandbox/{home}">
<script>
const sections = {addresses};
location.replace(sections[location.hash.slice(1)] || "{home}" + location.hash);
</script>
<noscript><meta http-equiv="refresh" content="0; url={home}"></noscript>
</head>
<body>
<p>This page of the AeroSandbox documentation is now <a href="{home}">{home}</a>. Its sections:</p>
<ul>
{links}
</ul>
</body>
</html>
"""


def main(site):
    pages_with = defaultdict(list)  # id -> pages
    for page in sorted(site.rglob("*.html")):
        for label in set(
            re.findall(r'\bid="([\w-]+)"', page.read_text(encoding="utf-8"))
        ):
            pages_with[label].append(page.relative_to(site).as_posix())

    problems = []
    old_addresses = json.loads(
        Path(__file__).with_name("old_addresses.json").read_text(encoding="utf-8")
    )
    for old_page, old in old_addresses.items():
        addresses = {}
        for label in old["sections"]:
            address = old.get("moved", {}).get(label)
            if address:
                page, _, anchor = address.partition("#")
                found = (
                    page in pages_with[anchor] if anchor else (site / page).is_file()
                )
                if not found:
                    problems.append(f"{old_page}#{label}: {address} does not exist")
            elif len(pages_with[label]) == 1:
                address = f"{pages_with[label][0]}#{label}"
            else:
                problems.append(
                    f"{old_page}#{label} is on {len(pages_with[label])} pages: {pages_with[label]}"
                )
                continue
            addresses[label] = address
        if addresses:
            home = next(iter(addresses.values())).partition("#")[
                0
            ]  # The page with the first section
            links = "\n".join(
                f'<li><a href="{address}">{html.escape(old["sections"][label])}</a></li>'
                for label, address in addresses.items()
            )
            text = PAGE.format(
                title=html.escape(old["title"]),
                home=home,
                addresses=json.dumps(addresses),
                links=links,
            )
            (site / old_page).write_text(text, encoding="utf-8")

    if problems:
        sys.exit(
            "Sections of the old documentation without a new home:\n"
            + "\n".join(problems)
        )
    print(f"{len(old_addresses)} old addresses lead to the new pages")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
