import numpy as np
import pytest

from aerosandbox.tools.webplotdigitizer_reader import (
    read_webplotdigitizer_csv,
    remove_nan_rows,
)


@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_read_several_series(tmp_path, ending):
    """A blank line at the end used to raise an error, and the name of the last series could end in a newline."""
    file = tmp_path / "data.csv"
    file.write_text("a,,b,,c,\nX,Y,X,Y,X,Y\n2,20,1,10,7,70\n1,10,,,8,80" + ending)

    data = read_webplotdigitizer_csv(file)

    assert list(data) == ["a", "b", "c"]
    np.testing.assert_array_equal(data["a"], [[1, 10], [2, 20]])
    np.testing.assert_array_equal(data["b"], [[1, 10]])
    np.testing.assert_array_equal(data["c"], [[7, 70], [8, 80]])


def test_read_one_series(tmp_path):
    """Without titles. The points come back in the order of x, and those with a gap in y stay."""
    file = tmp_path / "data.csv"
    file.write_text("3, 30\n-1, 1e1\n2,\n")
    data = read_webplotdigitizer_csv(str(file))
    assert list(data) == ["data"]
    np.testing.assert_array_equal(data["data"], [[-1, 10], [2, np.nan], [3, 30]])


def test_remove_nan_rows():
    a = np.array([[1, 2], [3, np.nan], [5, 6]])
    np.testing.assert_array_equal(remove_nan_rows(a), [[1, 2], [5, 6]])
