import numpy as np
import pytest

from aerosandbox.tools.webplotdigitizer_reader import read_webplotdigitizer_csv


@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_read_several_series(tmp_path, ending):
    """A blank line at the end used to raise an error, and the name of the last series could end in a newline."""
    file = tmp_path / "data.csv"
    file.write_text("a,,b\nX,Y,X,Y\n2,20,1,10\n1,10,," + ending)

    data = read_webplotdigitizer_csv(file)

    assert list(data) == ["a", "b"]
    np.testing.assert_array_equal(data["a"], [[1, 10], [2, 20]])
    np.testing.assert_array_equal(data["b"], [[1, 10]])


if __name__ == "__main__":
    pytest.main([__file__])
