import pytest

from aerosandbox.tools.string_formatting import (
    eng_string,
    _has_balanced_parentheses,
    _hash_string,
    latex_sci_notation_string,
    trim_string,
    wrap_text_ignoring_mathtext,
)


def test_eng_string_si_suffixes():
    assert eng_string(1230.0) == "1.23k"
    assert eng_string(-1230000.0) == "-1.23M"
    assert eng_string(1230.0, unit="N") == "1.23 kN"
    assert eng_string(-1230000.0, unit="N") == "-1.23 MN"


def test_eng_string_space_before_unit_outside_si_range():
    """
    For exponents outside the SI-prefix range (|exp| > 24), the unit should
    still be separated by a space by default, consistent with the SI branch.
    """
    assert eng_string(1e30, unit="N") == "1e30 N"
    assert eng_string(1e-30, unit="N") == "1e-30 N"

    # Without a unit, no trailing space should be added
    assert eng_string(1e30) == "1e30"

    # Explicit overrides
    assert eng_string(1e30, unit="N", add_space_after_number=False) == "1e30N"


def test_eng_string_zero_and_nan():
    assert eng_string(0) == "0"
    assert eng_string(float("nan")) == "NaN"
    # With the unit, which these used to drop
    assert eng_string(0, unit="N") == "0 N"
    assert eng_string(float("nan"), unit="N") == "NaN N"
    assert eng_string(0, unit="N", add_space_after_number=False) == "0N"


def test_eng_string_rounds_before_choosing_the_prefix():
    """These used to give "1e+03 N", "-1e+03μ" and "1000.00"."""
    assert eng_string(999.6, unit="N") == "1 kN"
    assert eng_string(-999.6e-6) == "-1m"
    assert eng_string(999.996, format="%.2f") == "1.00k"
    assert eng_string(999.4, unit="N") == "999 N"
    assert eng_string(1000, unit="N") == "1 kN"


def test_eng_string_infinity():
    assert eng_string(float("inf"), unit="N") == "inf N"
    assert eng_string(-float("inf")) == "-inf"


def test_eng_string_without_prefixes():
    assert eng_string(1230.0, si=False) == "1.23e3"
    assert eng_string(1.23e-8, format="%.2f", si=False) == "12.30e-9"


def test_latex_sci_notation_string():
    assert latex_sci_notation_string(3000, format="%.0e") == r"3 \times 10^{3}"
    assert latex_sci_notation_string(-0.0123) == r"-1.23 \times 10^{-2}"
    assert latex_sci_notation_string(1.5) == "1.50"
    assert latex_sci_notation_string(float("nan")) == "nan"  # These used to raise
    assert latex_sci_notation_string(-float("inf")) == "-inf"


def test_trim_string():
    assert trim_string("abcdef", length=6) == "abcdef"
    assert trim_string("abcdefg", length=6) == "abcde…"
    assert trim_string("ab", length=0) == ""  # Not longer than asked for


def test_hash_string():
    """The last 32 bits of the MD5 checksum, here from the examples of RFC 1321"""
    assert _hash_string("") == 0xECF8427E
    assert _hash_string("abc") == 0x28E17F72


def test_has_balanced_parentheses():
    assert _has_balanced_parentheses("f(a, (b))[")
    assert not _has_balanced_parentheses("f(a, (b)")
    assert not _has_balanced_parentheses("f[a", left="[", right="]")
    assert not _has_balanced_parentheses(")(")


@pytest.mark.parametrize(
    "text, width, expected",
    [
        ("Angle of Attack", 40, "Angle of Attack"),
        ("Angle of Attack", 9, "Angle of\nAttack"),
        (r"Angle of Attack $\alpha$ [deg]", 16, "Angle of Attack\n$\\alpha$ [deg]"),
        # A formula stays together, and takes about half as much space as its code.
        (r"Flux $\frac{c d}{\lambda}$ now", 14, "Flux\n$\\frac{c d}{\\lambda}$ now"),
        (r"Flux $\frac{c d}{\lambda}$ now", 11, "Flux\n$\\frac{c d}{\\lambda}$\nnow"),
        (r"$ax^2+bx+c$", 4, "\n$ax^2+bx+c$"),
        (r"Price in \$ and \$", 40, r"Price in \$ and \$"),
    ],
)
def test_wrap_text_ignoring_mathtext(text, width, expected):
    assert wrap_text_ignoring_mathtext(text, width=width) == expected
