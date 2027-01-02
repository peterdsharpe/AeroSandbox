import datetime
import warnings
from fractions import Fraction

import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import MatplotlibDeprecationWarning

from aerosandbox.tools.pretty_plots.labellines import labelLines
from aerosandbox.tools._pretty_plots.labellines.core import _labelLine

X = np.linspace(0, 1, 101)


def test_star_import():
    """`__all__` used to contain functions, not strings."""
    namespace = {}
    exec("from aerosandbox.tools.pretty_plots.labellines import *", namespace)
    assert namespace["labelLines"] is labelLines
    assert "labelLine" not in namespace  # Not part of the API: `_labelLine`


def test_labels_only_given_lines():
    _, ax = plt.subplots()
    (line,) = ax.plot(X, X, label="line1")
    ax.plot(X, X**2, label="line2")
    ax.plot(X, X**3)  # Has no label

    assert [text.get_text() for text in labelLines(lines=[line])] == ["line1"]
    texts = labelLines(lines=ax.get_lines(), drop_label=True)
    assert sorted(text.get_text() for text in texts) == ["line1", "line2"]
    assert ax.get_legend_handles_labels()[1] == []
    assert labelLines(lines=[]) == []  # Used to raise an error


def test_labels_are_on_their_lines():
    _, ax = plt.subplots()
    ax.plot(X, X, label="a", color="crimson")
    ax.plot(X, 5 * X**2, label="b")

    texts = labelLines(lines=ax.get_lines(), xvals=[0.3, 0.6], yoffsets=[0, 0.1])
    assert texts[0].get_position() == pytest.approx((0.3, 0.3))
    assert texts[1].get_position() == pytest.approx((0.6, 5 * 0.6**2 + 0.1))
    assert texts[0].get_color() == "crimson"
    assert 0 < texts[0].get_rotation() < texts[1].get_rotation() < 90

    for text, power in zip(labelLines(lines=ax.get_lines(), align=False), (1, 2)):
        x, y = text.get_position()
        assert y == pytest.approx([1, 5][power - 1] * x**power, abs=1e-3)
        assert text.get_rotation() == 0

    with pytest.warns(UserWarning, match="outside the range"):
        (text,) = labelLines(lines=ax.get_lines()[:1], xvals=[3])
    assert text.get_position() == pytest.approx((0.9, 0.9))
    with pytest.raises(Exception, match="outside data range"):
        _labelLine(ax.get_lines()[0], 3)


class _Offsets:
    def __getitem__(self, i: int) -> float:
        return [0.1, 0.1][i]


@pytest.mark.parametrize(
    "yoffsets",
    [0.1, np.array(0.1), Fraction(1, 10), (offset for offset in [0.1, 0.1]), _Offsets()],
    ids=["float", "0-d array", "Fraction", "generator", "sequence"],
)
def test_yoffsets(yoffsets):
    """Anything `float()` takes is the offset of every line; anything else, one per line."""
    _, ax = plt.subplots()
    ax.plot(X, X, label="a")
    ax.plot(X, 2 * X, label="b")
    texts = labelLines(lines=ax.get_lines(), xvals=[0.5, 0.5], yoffsets=yoffsets)
    assert [text.get_position()[1] for text in texts] == pytest.approx([0.6, 1.1])


def test_lines_that_are_short():
    """Each label goes to a place where its line has data."""
    _, ax = plt.subplots()
    ax.plot([6, 9], [1, 1], label="right")
    ax.plot([0, 4], [2, 2], label="left")
    ax.set_xlim(0, 10)
    for text in labelLines(lines=ax.get_lines()):
        x, _ = text.get_position()
        assert (6 < x < 9) if text.get_text() == "right" else (0 < x < 4)


def test_datetime_axis():
    """This used the attribute `Axis.converter`, which Matplotlib 3.12 removes."""
    _, ax = plt.subplots()
    start = datetime.datetime(2020, 1, 1)
    ax.plot(
        [start + datetime.timedelta(days=i) for i in range(10)], range(10), label="a"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatplotlibDeprecationWarning)
        (text,) = labelLines(lines=ax.get_lines())
    date, y = text.get_position()
    assert date - matplotlib.dates.date2num(start) == pytest.approx(y)
