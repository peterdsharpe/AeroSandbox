"""For the front page: run _front_page_example.py exactly as the page shows it, and draw the wing at each iteration.

`SVG` follows the colors of the page, and stands still for readers who prefer reduced motion. `history` has the
numbers for the text.
"""

import warnings
from pathlib import Path

import numpy as np

import aerosandbox as asb

CODE = Path(__file__).with_name("_front_page_example.py").read_text()

### Run the code, and record each iteration through the callback of `Opti.solve()`
page, history = {}, []
plain_solve = asb.Opti.solve


def recording_solve(opti):
    def record(_):
        value = opti.debug.value
        history.append(
            {
                "chord": np.array(value(page["chord"])),
                "drag": float(value(page["aero"]["D"])),
                "lift": float(value(page["aero"]["L"])),
            }
        )

    return plain_solve(opti, callback=record, verbose=False)


asb.Opti.solve = recording_solve
with warnings.catch_warnings():  # The wing has no airfoil, and needs none
    warnings.simplefilter("ignore")
    exec(CODE, page)
asb.Opti.solve = plain_solve

y, half_span, area = np.array(page["y"]), 1.0, 0.5
pressure = 0.5 * asb.Atmosphere().density() * 10**2
for h in history:  # Prandtl: the least induced drag for a span and a lift
    h["least"] = h["lift"] ** 2 / (pressure * np.pi * (2 * half_span) ** 2)
    h["excess"] = 100 * (h["drag"] / h["least"] - 1)
last = history[-1]
assert (
    abs(last["lift"] - 10) < 1e-6
    and abs(last["drag"] - page["sol"](page["aero"]["D"])) < 1e-9
)

### Draw
SCALE, CENTER, WING_Y = (
    235,
    260,
    62,
)  # pixels per meter, and the quarter-chord line of the root


def outline(y, chord):
    """The wing from above as an SVG path, with the leading edge on top."""
    x = np.concatenate([-y[::-1], y])
    c = np.concatenate([chord[::-1], chord])
    front = [
        f"{CENTER + SCALE * a:.1f},{WING_Y - SCALE * b / 4:.1f}" for a, b in zip(x, c)
    ]
    back = [
        f"{CENTER + SCALE * a:.1f},{WING_Y + SCALE * b * 3 / 4:.1f}"
        for a, b in zip(x, c)
    ]
    return "M" + "L".join(front + back[::-1]) + "Z"


y_fine = np.sin(np.linspace(0, np.pi / 2, 60))
ellipse = outline(y_fine, 4 * area / (np.pi * 2 * half_span) * np.sqrt(1 - y_fine**2))
rectangle = outline(y, history[0]["chord"])

hold = np.where(
    np.arange(len(history)) < 7, 0.75, 0.3
)  # How long each iteration stays [s]
hold[0], hold[-1] = 1.2, 5
start = np.concatenate([[0], np.cumsum(hold)])
total = start[-1]
moves, times = [], []
for i, h in enumerate(history):  # Rest at each iteration, then move to the next one
    moves += [outline(y, h["chord"])] * 2
    times += [start[i], start[i + 1] - (0.45 * hold[i] if i < len(history) - 1 else 0)]
key_times = ";".join(f"{t / total:.4f}" for t in times[:-1]) + ";1"


def shown_from_to(i, always_after=False):
    """An animation that shows an element only during iteration i (or from it on)."""
    end = total if always_after else start[i + 1]
    a, b = start[i] / total, end / total
    times, values = [0], [int(i == 0)]
    if i > 0:
        times, values = times + [a], values + [1]
    if b < 1:
        times, values = times + [b], values + [0]
    return (
        f'<animate attributeName="opacity" calcMode="discrete" dur="{total:.2f}s" repeatCount="indefinite" '
        f'keyTimes="{";".join(f"{t:.4f}" for t in times)}" values="{";".join(map(str, values))}"/>'
    )


def numbers(i):
    h = history[i]
    cells = [
        (20, "Iteration", f"{i}"),
        (150, "Induced drag", f"{h['drag']:.4f} N"),
        (340, "Least possible*", f"{h['least']:.4f} N"),
    ]
    return "".join(
        f'<text x="{x}" y="184" class="name">{a}</text><text x="{x}" y="212" class="value">{b}</text>'
        for x, a, b in cells
    )


top, bottom, highest = 262, 340, 4.0
px = lambda i: 40 + i * 440 / (len(history) - 1)
py = lambda e: bottom - (bottom - top) * e / highest
dots = [
    f'<circle cx="{px(i):.1f}" cy="{py(h["excess"]):.1f}" r="4.5"'
    for i, h in enumerate(history)
]
grid = "".join(
    f'<line x1="30" x2="490" y1="{py(e):.1f}" y2="{py(e):.1f}" class="{"least" if e == 0 else "grid"}"/>'
    f'<text x="24" y="{py(e) + 4:.1f}" class="tick" text-anchor="end">{e}%</text>'
    for e in (0, 2, 4)
)
SVG = f"""<svg class="wing" viewBox="0 0 520 372" role="img" aria-label="The planform of the wing at each iteration of the optimizer, from a rectangle to an ellipse, with its induced drag">
<path d="{rectangle}" class="guess"/>
<g class="moving"><path class="planform" d="{moves[-1]}"><animate attributeName="d" dur="{total:.2f}s" repeatCount="indefinite" keyTimes="{key_times}" values="{";".join(moves)}"/></path>
{"".join(f'<g opacity="0">{shown_from_to(i)}{numbers(i)}</g>' for i in range(len(history)))}</g>
<g class="still"><path class="planform" d="{moves[-1]}"/>{numbers(len(history) - 1)}</g>
<path d="{ellipse}" class="ellipse"/>
<text x="490" y="133" class="note ellipse-note" text-anchor="end">Prandtl's ellipse</text><text x="30" y="133" class="note">first guess: a rectangle</text>
{grid}<text x="30" y="250" class="note">Drag above the least possible</text><text x="490" y="362" class="tick" text-anchor="end">iteration {len(history) - 1}</text><text x="40" y="362" class="tick">0</text>
<g class="moving">{"".join(f'{d} opacity="0">{shown_from_to(i, always_after=True)}</circle>' for i, d in enumerate(dots))}</g>
<g class="still">{"".join(f"{d}/>" for d in dots)}</g>
</svg>"""
