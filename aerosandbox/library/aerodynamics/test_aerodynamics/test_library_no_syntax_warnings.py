import warnings
from pathlib import Path

import aerosandbox.library


def test_no_invalid_escape_sequences():
    """
    Regression test: Windows paths in docstrings (e.g. 'C:\\Projects\\...')
    used to live in non-raw strings, emitting 'invalid escape sequence'
    SyntaxWarnings on Python 3.12+ (slated to become SyntaxErrors).
    """
    source_paths = list(Path(aerosandbox.library.__file__).parent.rglob("*.py"))
    assert len(source_paths) > 20

    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        for source_path in source_paths:
            source = source_path.read_text(encoding="utf-8")
            compile(source, str(source_path), "exec")


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
