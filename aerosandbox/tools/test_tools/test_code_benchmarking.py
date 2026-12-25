import numpy as np
import pytest

from aerosandbox.tools.code_benchmarking import Timer, time_function


def test_timer(capsys):
    """`with Timer() as t:` should bind the Timer, so t.runtime is readable."""
    with Timer("outer") as outer:
        assert "Running" in repr(outer)
        with Timer("inner", verbose=False) as inner:
            sum(range(1000))
    assert outer.runtime >= inner.runtime > 0
    assert "Finished" in repr(outer)
    assert Timer.number_running == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines] == [
        ["[outer]", "Timing..."],
        ["[outer]", "Elapsed:"],
    ]


def test_timer_units():
    for seconds, text in [
        (0.0123, "12.3 msec"),
        (90, "1.5 min"),
        (5400, "1.5 hour"),
        (129600, "1.5 day"),
        (3.156e7 * 2, "2 year"),
    ]:
        assert Timer._format_time(seconds) == text


def test_time_function():
    calls = []

    def function():
        calls.append(None)
        return 42

    runtime, result = time_function(function, repeats=3)
    assert result == 42
    assert 0 <= runtime < 1
    assert len(calls) >= 4  # Including one to warm up

    runtimes = []
    time_function(
        function,
        desired_runtime=1e-3,
        runtime_reduction=lambda t: runtimes.extend(t) or 0,
    )
    assert np.sum(runtimes) < 1

    with pytest.raises(ValueError, match="both"):
        time_function(function, repeats=3, desired_runtime=1)
