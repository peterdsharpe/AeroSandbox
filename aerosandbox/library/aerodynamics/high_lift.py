import copy
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, get_args

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr
from aerosandbox._renamed import renamed_arguments
from aerosandbox.numpy._dispatch import hold, jacobian_of
from aerosandbox.numpy.typing import Vectorizable

if TYPE_CHECKING:  # These modules import this library
    from aerosandbox.geometry import Airfoil, Wing, WingXSec
    from aerosandbox.performance import OperatingPoint

"""
Maximum lift of airfoils and wings, and the effects of flaps and slats.

The methods and the charts are those of the USAF Stability and Control Datcom:

    Finck, R.D., "USAF Stability and Control Datcom", AFWAL-TR-83-3048, 1978 (DTIC ADB072483).
    https://archive.org/details/DTIC_ADB072483

The comments give the number of each figure. Many of the numbers were read from the charts by the authors of
Digital Datcom (Williams & Vukelich, AFFDL-TR-79-3032, 1979), whose tables are in the public domain.
"""

_HighLiftDevice = Literal[
    "plain",
    "split",
    "slotted",
    "double-slotted",
    "fowler",
    "leading-edge flap",
    "slat",
]
_LEADING_EDGE_DEVICES = ("leading-edge flap", "slat")

# Where the maximum lift of airfoils without flaps comes from (`Cl_max_airfoil()`)
_ClMaxMethod = Literal["neuralfoil", "datcom"]

##### Charts for the maximum lift of airfoils without flaps

# Figure 4.1.1.4-5: uncambered airfoils, at a Reynolds number of 9e6. (Here and below, the parts of the charts for
# dy < 1%, or airfoils thinner than about 4%, are left out.)
_BASE_POINTS = (
    np.array([1, 1.1, 1.25, 1.5, 2, 2.25, 2.5, 3, 3.5, 4, 4.5, 5]),  # dy [%]
    np.array([0.30, 0.35, 0.40, 0.45]),  # Position of maximum thickness [x/c]
)
_BASE = np.array([
    [0.8, 0.81, 0.85, 0.98, 1.2, 1.31, 1.43, 1.58, 1.59, 1.55, 1.47, 1.42],
    [0.8, 0.81, 0.85, 0.98, 1.2, 1.31, 1.43, 1.51, 1.52, 1.48, 1.41, 1.41],
    [0.8, 0.81, 0.85, 0.98, 1.2, 1.31, 1.39, 1.44, 1.45, 1.43, 1.35, 1.35],
    [0.8, 0.81, 0.85, 0.98, 1.2, 1.29, 1.33, 1.35, 1.35, 1.35, 1.35, 1.35],
]).T  # fmt: skip

# Figure 4.1.1.4-6: the increment due to camber
_CAMBER_POINTS = (
    np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]),  # dy [%]
    np.array([0, 0.02, 0.04, 0.06]),  # Camber [y/c]
    np.array([0.15, 0.30, 0.40, 0.50]),  # Position of maximum camber [x/c]
)
_CAMBER = np.array([
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.12, 0.23, 0.32, 0.23, 0.12, 0.07, 0.07, 0.06, 0.03],
        [0.27, 0.36, 0.40, 0.30, 0.16, 0.10, 0.10, 0.10, 0.06],
        [0.27, 0.36, 0.40, 0.30, 0.16, 0.10, 0.10, 0.10, 0.06],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0.17, 0.22, 0.25, 0.15, 0.08, 0.06, 0.08, 0.02],
        [0.15, 0.27, 0.40, 0.33, 0.18, 0.08, 0.06, 0.07, 0.01],
        [0.53, 0.64, 0.56, 0.38, 0.22, 0.10, 0.06, 0.06, 0],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0.05, 0.19, 0.23, 0.14, 0.07, 0.06, 0.06, 0.02],
        [0.16, 0.27, 0.37, 0.34, 0.19, 0.10, 0.07, 0.09, 0.05],
        [0.39, 0.50, 0.50, 0.40, 0.25, 0.13, 0.10, 0.13, 0.09],
    ],
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0.04, 0.10, 0.15, 0.14, 0.09, 0.07, 0.10, 0.08],
        [0.10, 0.19, 0.27, 0.30, 0.22, 0.15, 0.13, 0.18, 0.12],
        [0.26, 0.36, 0.43, 0.45, 0.30, 0.21, 0.20, 0.23, 0.20],
    ],
]).transpose(2, 1, 0)  # fmt: skip

# Figure 4.1.1.4-7a: a correction to the increment due to camber, for a maximum thickness aft of 30% of the chord
_THICKNESS_POSITION_POINTS = (
    np.array([1, 1.75, 2, 2.75, 3, 3.5, 4, 4.5]),  # dy [%]
    np.array([0.30, 0.35, 0.40, 0.45]),  # Position of maximum thickness [x/c]
)
_THICKNESS_POSITION = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0.19, 0.20, 0.18, 0.08, 0.05, -0.01, -0.03, -0.04],
    [0.19, 0.20, 0.18, 0.08, 0.05, 0.03, 0.04, 0.02],
    [0.19, 0.20, 0.18, 0.08, 0.08, 0.10, 0.12, 0.08],
]).T  # fmt: skip

# Figure 4.1.1.4-7b: the increment due to the Reynolds number
_REYNOLDS_POINTS = (
    np.array([1, 1.5, 2, 2.5, 3, 3.5, 4]),  # dy [%]
    np.log(np.array([3e6, 6e6, 9e6, 25e6])),
)
_REYNOLDS = np.array([
    [-0.09, -0.13, -0.13, -0.09, -0.11, -0.20, -0.24],
    [0, -0.08, -0.07, -0.03, -0.03, -0.07, -0.10],
    [0, 0, 0, 0, 0, 0, 0],
    [0.12, 0.14, 0.07, 0.01, 0.11, 0.18, 0.20],
]).T  # fmt: skip
_LOWEST_RE, _HIGHEST_RE = 3e6, 25e6


@functools.cache
def _reynolds_chart_slopes() -> tuple[onp.ndarray, onp.ndarray]:
    """
    The slopes by ln(Re) of the monotone cubic through each row of the chart of the Reynolds number, at its points: those
    of Fritsch & Carlson, "Monotone Piecewise Cubic Interpolation", SIAM J. Numer. Anal. 17 (1980) 238-246, as in SciPy's
    PCHIP, inside. At the two ends, the slope is the secant of the end interval, so that the continuation above the
    chart follows the data's trend; PCHIP's three-point rule there gives 0 at 3e6 for dy near 1.5 and at 25e6 for dy 2 to
    2.5. With PCHIP's slope at the other end of the interval, at most 3 times the secant, the end piece stays monotone
    (Fritsch & Carlson's region contains [0, 3]^2). (The cubic through all four points overshoots: for dy = 2, it peaks
    at 0.083 near 1.95e7, where the data end at 0.07, and falls at 25e6.) And the slopes by dy of the monotone cubic
    through each column of these slopes.
    """
    from scipy.interpolate import PchipInterpolator

    dy, ln_Re = (onp.asarray(points, float) for points in _REYNOLDS_POINTS)
    values = onp.asarray(_REYNOLDS, float)
    slopes = PchipInterpolator(ln_Re, values, axis=1).derivative()(ln_Re)
    secants = onp.diff(values, axis=1) / onp.diff(ln_Re)
    slopes[:, 0], slopes[:, -1] = secants[:, 0], secants[:, -1]
    return slopes, PchipInterpolator(dy, slopes).derivative()(dy)


def _hermite(x: Vectorizable, points: onp.ndarray, values: list, slopes: list) -> Vectorizable:
    """
    The piecewise cubic with these values and slopes at the points (increasing), at x between the first and the last.
    Its pieces meet with their values and slopes, so it is C1.
    """
    result = 0
    for k in reversed(range(len(points) - 1)):
        h = points[k + 1] - points[k]
        t = (x - points[k]) / h
        piece = (
            values[k] * (1 + 2 * t) * (1 - t) ** 2
            + values[k + 1] * t**2 * (3 - 2 * t)
            + h * (slopes[k] * t * (1 - t) ** 2 - slopes[k + 1] * t**2 * (1 - t))
        )
        result = piece if k == len(points) - 2 else np.where(x <= points[k + 1], piece, result)
    return result


def _reynolds_correction(dy: Vectorizable, Re: Vectorizable) -> Vectorizable:
    """
    The increment in the maximum lift by the Reynolds number, of Datcom Section 4.1.1.4. Along ln(Re), the chart is a
    cubic in Hermite form between its points, with the slopes of the monotone cubic through each row
    (`_reynolds_chart_slopes()`). Across dy, the values at these points are a cubic spline, as in the other charts, and
    the slopes a monotone cubic, so that they are not below zero where the rows' are not. So the chart rises with Re at
    every dy, as its data do (checked at 3001 values of dy). It is for Reynolds numbers from 3e6, where the chart begins
    (`Cl_max_airfoil()` takes it at 3e6 below). Above 25e6, it continues with its value and slope by ln(Re) at the edge,
    as a quadratic in 1 / Re that levels off, by half of that slope, as Re goes to infinity. From 25e6 to 1e8, this adds
    +0.005 (dy = 2.5, where the data level off) to +0.092 (dy = 4). Beyond dy of 1 and 4, the values and the slopes at
    the four points level off over half a unit of dy (`_level()`).
    """
    dy_points, ln_Re_points = (onp.asarray(points, float) for points in _REYNOLDS_POINTS)
    slopes, slopes_by_dy = _reynolds_chart_slopes()
    low, high = dy_points[0], dy_points[-1]
    if np.is_number(dy) and onp.all((onp.asarray(dy) >= low) & (onp.asarray(dy) <= high)):
        dy_in_chart, below, above = np.clip(dy, low, high), 0, 0  # Inside, with numbers: as the plain chart
    else:
        is_low, is_high = dy <= low, dy >= high
        dy_in_chart = np.where(is_low, low, np.where(is_high, high, dy))
        _, below, _, _ = _level(np.where(is_low, low - dy, 0), low, dy_points[1] - low)
        _, above, _, _ = _level(np.where(is_high, dy - high, 0), high, high - dy_points[-2])
    columns = range(len(ln_Re_points))
    # At its points along ln(Re), the chart's spline is the data: the values at this dy, in one look-up
    # (`np.asarray()` makes a tensor of PyTorch an array of this library, which NumPy's arrays multiply)
    at_points = _look_up(_REYNOLDS_POINTS, _REYNOLDS, np.asarray(dy)[..., None] * onp.ones(len(columns)), ln_Re_points)
    values = [at_points[..., k] for k in columns]
    derivatives = [
        _plus(
            _hermite(dy_in_chart, dy_points, list(slopes[:, k]), list(slopes_by_dy[:, k])),
            _plus(_times(-slopes_by_dy[0, k], below), _times(slopes_by_dy[-1, k], above)),
        )
        for k in columns
    ]
    ln_Re = np.log(Re)
    result = values[-1] + derivatives[-1] / 2 * (1 - (_HIGHEST_RE / Re) ** 2)
    return np.where(ln_Re <= ln_Re_points[-1], _hermite(ln_Re, ln_Re_points, values, derivatives), result)


##### Charts for the lift of flaps and slats


def _with_fourth_row(rows: list) -> np.ndarray:
    """Add a row between the first two of three evenly spaced rows, since a spline needs four."""
    a, b, c = np.array(rows)
    return np.array([a, 0.375 * a + 0.75 * b - 0.125 * c, b, c])


# Figure 4.1.1.2-8a: the lift slope of airfoils, divided by its value in inviscid flow
_LIFT_SLOPE_POINTS = (
    np.array([6, 6.5, 7, 8]),  # Logarithm of the Reynolds number
    np.linspace(
        0, 0.2, 11
    ),  # Half of the thickness at 90% minus that at 99% of the chord, / 0.09
)
_LIFT_SLOPE = _with_fourth_row([
    [0.9, 0.878, 0.858, 0.836, 0.815, 0.794, 0.772, 0.75, 0.728, 0.708, 0.685],
    [0.95, 0.938, 0.924, 0.907, 0.894, 0.878, 0.86, 0.842, 0.822, 0.802, 0.78],
    [0.966, 0.957, 0.947, 0.936, 0.924, 0.91, 0.896, 0.88, 0.862, 0.842, 0.822],
])  # fmt: skip

# Figure 6.1.1.1-39b: the lift of plain flaps, divided by its value in inviscid flow
_PLAIN_FLAP_POINTS = (
    np.linspace(0.7, 1, 16),  # The ratio from the figure above
    np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.5]),  # Flap chord / chord
)
_PLAIN_FLAP = np.array([
    [0.356, 0.382, 0.409, 0.431, 0.452, 0.548],
    [0.399, 0.426, 0.452, 0.477, 0.498, 0.583],
    [0.442, 0.471, 0.499, 0.523, 0.543, 0.619],
    [0.485, 0.521, 0.548, 0.569, 0.589, 0.659],
    [0.530, 0.569, 0.594, 0.613, 0.630, 0.693],
    [0.578, 0.614, 0.639, 0.657, 0.671, 0.729],
    [0.619, 0.655, 0.678, 0.692, 0.709, 0.761],
    [0.659, 0.696, 0.713, 0.733, 0.746, 0.793],
    [0.700, 0.734, 0.750, 0.765, 0.778, 0.819],
    [0.742, 0.771, 0.789, 0.800, 0.810, 0.850],
    [0.784, 0.809, 0.824, 0.838, 0.843, 0.875],
    [0.826, 0.843, 0.860, 0.865, 0.873, 0.900],
    [0.865, 0.885, 0.895, 0.900, 0.903, 0.921],
    [0.910, 0.921, 0.928, 0.931, 0.933, 0.938],
    [0.951, 0.962, 0.964, 0.966, 0.967, 0.968],
    [1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
])  # fmt: skip

# Figure 6.1.1.1-40: the loss of lift at large deflections of plain flaps
_PLAIN_FLAP_LARGE_POINTS = (
    np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]),  # Flap chord / chord
    np.array([0, 10, 12, 14, 16, 18, 20, 23, 27, 30, 35, 40, 50, 60]),  # Deflection [deg]
)  # fmt: skip
_PLAIN_FLAP_LARGE = np.array([
    [1, 1, 0.994, 0.989, 0.970, 0.938, 0.900, 0.829, 0.755, 0.722, 0.672, 0.641, 0.596, 0.562],
    [1, 1, 0.994, 0.989, 0.970, 0.937, 0.890, 0.809, 0.737, 0.698, 0.650, 0.618, 0.569, 0.531],
    [1, 1, 0.994, 0.989, 0.968, 0.936, 0.870, 0.783, 0.710, 0.673, 0.630, 0.595, 0.542, 0.500],
    [1, 1, 0.994, 0.989, 0.965, 0.935, 0.850, 0.740, 0.677, 0.644, 0.600, 0.569, 0.518, 0.480],
    [1, 1, 0.994, 0.989, 0.963, 0.905, 0.800, 0.700, 0.643, 0.610, 0.570, 0.541, 0.496, 0.461],
    [1, 1, 0.993, 0.969, 0.924, 0.860, 0.750, 0.656, 0.606, 0.579, 0.540, 0.513, 0.471, 0.440],
    [1, 1, 0.981, 0.943, 0.880, 0.790, 0.695, 0.625, 0.571, 0.542, 0.512, 0.490, 0.450, 0.423],
])  # fmt: skip

# Figure 6.1.1.1-47: split flaps; the change in the angle of zero lift, per degree of deflection
_SPLIT_FLAP_POINTS = (
    np.array([0.1, 0.2, 0.3, 0.4]),  # Flap chord / chord
    np.array([5, 10, 15, 20, 30, 40, 50, 60, 70, 75]),  # Deflection [deg]
)
_SPLIT_FLAP = np.array([
    [0.360, 0.295, 0.240, 0.220, 0.195, 0.180, 0.170, 0.155, 0.140, 0.130],
    [0.435, 0.370, 0.320, 0.290, 0.260, 0.245, 0.230, 0.215, 0.195, 0.185],
    [0.570, 0.480, 0.415, 0.375, 0.330, 0.305, 0.280, 0.270, 0.255, 0.250],
    [0.600, 0.545, 0.480, 0.440, 0.378, 0.350, 0.325, 0.300, 0.275, 0.260],
])  # fmt: skip

# Figure 6.1.1.1-43a: the lift of slotted flaps, divided by its value in inviscid flow
_SLOTTED_FLAP_POINTS = (
    np.array(
        [0.1, 0.25, 0.4, 0.55]
    ),  # Flap chord / chord; above 0.4, there is no change
    np.array(
        [15, 20, 30, 40, 50, 60, 70]
    ),  # Deflection + slope of the flap's upper side [deg]
)
_SLOTTED_FLAP = np.array([
    [0.66, 0.66, 0.645, 0.595, 0.500, 0.400, 0.350],
    [0.73, 0.73, 0.700, 0.645, 0.550, 0.430, 0.380],
    [0.78, 0.78, 0.745, 0.680, 0.585, 0.475, 0.400],
    [0.78, 0.78, 0.745, 0.680, 0.585, 0.475, 0.400],
])  # fmt: skip

# Figure 6.1.7-22: the profile drag of plain and split flaps
_PLAIN_FLAP_DRAG_POINTS = (
    np.array([0, 10, 20, 30, 40, 50, 60, 75]),  # Deflection [deg]
    np.array([0, 0.1, 0.2, 0.28, 0.36, 0.42]),  # Flap chord / chord
)
_PLAIN_FLAP_DRAG = np.array([
    [0, 0, 0, 0, 0, 0],
    [0, 0.002, 0.004, 0.008, 0.016, 0.025],
    [0, 0.009, 0.020, 0.032, 0.048, 0.070],
    [0, 0.019, 0.043, 0.069, 0.110, 0.151],
    [0, 0.033, 0.071, 0.117, 0.187, 0.247],
    [0, 0.048, 0.104, 0.170, 0.264, 0.337],
    [0, 0.065, 0.140, 0.238, 0.366, 0.462],
    [0, 0.090, 0.199, 0.345, 0.520, 0.658],
])  # fmt: skip

# Figure 6.1.7-23: the profile drag of slotted flaps
_SLOTTED_FLAP_DRAG_POINTS = (
    np.array([0, 10, 20, 30, 40, 50]),  # Deflection [deg]
    np.array([0, 0.1, 0.23, 0.36, 0.4]),  # Flap chord / chord
)
_SLOTTED_FLAP_DRAG = np.array([
    [0, 0, 0, 0, 0],
    [0, 0.002, 0.004, 0.009, 0.012],
    [0, 0.004, 0.010, 0.018, 0.023],
    [0, 0.011, 0.029, 0.050, 0.058],
    [0, 0.020, 0.057, 0.101, 0.117],
    [0, 0.031, 0.088, 0.171, 0.205],
])  # fmt: skip

# Figure 6.1.1.3-12a: the largest increments in maximum lift, with a flap chord of 25% of the chord
_THICKNESSES = np.array([0, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.17, 0.18, 0.19, 0.20])
_FLAP_BASE = {
    "plain": np.array([1, 0.95, 0.82, 0.82, 0.91, 1.09, 1.31, 1.43, 1.51, 1.57, 1.60]),
    "slotted": np.array([1, 1, 1.08, 1.17, 1.30, 1.47, 1.67, 1.71, 1.73, 1.72, 1.68]),
    "fowler": np.array([1, 1.04, 1.13, 1.23, 1.37, 1.54, 1.73, 1.77, 1.80, 1.82, 1.82]),
}  # fmt: skip

# Figure 6.1.1.3-12b: the effect of the flap chord, on plain, split and slotted flaps. For Fowler and double-slotted
# flaps, it is a straight line.
_FLAP_CHORD_POINTS = np.array([0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.2, 0.24, 0.28, 0.3])  # fmt: skip
_FLAP_CHORD = np.array([0, 0.2, 0.34, 0.47, 0.57, 0.65, 0.72, 0.78, 0.83, 0.92, 0.99, 1.04, 1.06])  # fmt: skip

# Figures 6.1.1.3-13a and -13b: the effect of the deflection. The second one depends on the ratio to a reference angle.
_DEFLECTIONS = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60])
_FLAP_DEFLECTION = {
    "plain": np.array([0, 0.17, 0.33, 0.46, 0.57, 0.67, 0.76, 0.83, 0.87, 0.92, 0.95, 1]),
    "slotted": np.array([0.18, 0.33, 0.47, 0.59, 0.70, 0.79, 0.87, 0.93, 0.97, 1, 1, 1]),
    "fowler": np.array([0.4, 0.5, 0.61, 0.71, 0.79, 0.87, 0.94, 0.98, 1, 1, 1, 1]),
    "double-slotted": np.array([0.18, 0.32, 0.44, 0.56, 0.66, 0.76, 0.84, 0.90, 0.95, 0.99, 1, 1]),
}  # fmt: skip
_REFERENCE_DEFLECTIONS = {"slotted": 45, "fowler": 40, "double-slotted": 50}
_FLAP_MOTION_POINTS = np.array([0, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.8, 1])
_FLAP_MOTION = {
    "slotted": np.array([0, 0.26, 0.39, 0.50, 0.57, 0.66, 0.70, 0.87, 1]),
    "double-slotted": np.array([0, 0.11, 0.23, 0.40, 0.52, 0.66, 0.70, 0.87, 1]),
}

# Figure 6.1.1.3-15: the maximum lift of leading-edge devices, divided by that of thin-airfoil theory. For slats, the
# figure has a gap at 0.077, between older and newer tests; this curve goes through its middle.
_NOSE_POINTS = {  # Leading-edge radius / thickness
    "leading-edge flap": np.array([0, 0.04, 0.07, 0.087, 0.1, 0.12, 0.16, 0.2]),
    "slat": np.array([0, 0.04, 0.065, 0.09, 0.1, 0.12, 0.14, 0.2]),
}
_NOSE = {
    "leading-edge flap": np.array([0.56, 0.80, 0.98, 1.045, 0.97, 0.78, 0.39, 0]),
    "slat": np.array([0.56, 1.00, 1.28, 1.75, 1.73, 1.57, 1.38, 0.80]),
}

# Figure 6.1.1.3-16: the loss of maximum lift at large deflections of leading-edge devices
_NOSE_DEFLECTION_POINTS = {
    "leading-edge flap": np.array([0, 10, 22.5, 25, 30, 35, 40, 47.5]),
    "slat": np.array([0, 7.5, 15, 20, 25, 30, 35, 39]),
}
_NOSE_DEFLECTION = {
    "leading-edge flap": np.array([1, 1, 1, 0.97, 0.82, 0.65, 0.46, 0.15]),
    "slat": np.array([1, 1, 1, 0.92, 0.77, 0.58, 0.40, 0.25]),
}

# Figure 6.1.4.1-15: the share of the lift of a full-span flap that a flap has which begins at the middle of the wing
_FLAP_SPAN_POINTS = (
    np.array([0, 0.25, 0.5, 1]),  # Taper ratio
    np.array(
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1]
    ),  # Fraction of the semispan
)
_FLAP_SPAN = _with_fourth_row([
    [0, 0.160, 0.305, 0.440, 0.560, 0.670, 0.772, 0.860, 0.930, 0.960, 0.981, 1],
    [0, 0.140, 0.270, 0.400, 0.515, 0.630, 0.735, 0.830, 0.912, 0.947, 0.972, 1],
    [0, 0.125, 0.255, 0.370, 0.490, 0.600, 0.705, 0.800, 0.885, 0.921, 0.955, 1],
])  # fmt: skip


# Figure 6.1.4.1-14: flaps change the lift of a wing with a low aspect ratio by more than that of its airfoil, relative
# to the effect of the angle of attack
_ASPECT_RATIO_POINTS = (
    np.linspace(
        -1, -0.1, 10
    ),  # Angle of attack with the effect of 1 degree of the airfoil's flap
    np.array([0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 8]),  # Aspect ratio
)
_ASPECT_RATIO = np.array([
    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
    [1.11, 1.075, 1.06, 1.049, 1.03, 1.019, 1.011, 1.01, 1.009, 1.007],
    [1.20, 1.15, 1.125, 1.095, 1.06, 1.04, 1.03, 1.02, 1.019, 1.015],
    [1.365, 1.245, 1.20, 1.145, 1.095, 1.065, 1.05, 1.04, 1.032, 1.025],
    [1.50, 1.35, 1.285, 1.205, 1.132, 1.095, 1.072, 1.06, 1.05, 1.039],
    [1.70, 1.50, 1.40, 1.29, 1.185, 1.135, 1.10, 1.085, 1.071, 1.055],
    [2.00, 1.63, 1.53, 1.39, 1.25, 1.185, 1.145, 1.118, 1.10, 1.079],
    [2.40, 1.90, 1.70, 1.52, 1.35, 1.26, 1.20, 1.165, 1.142, 1.11],
    [2.73, 2.43, 2.10, 1.73, 1.49, 1.375, 1.30, 1.24, 1.20, 1.16],
    [3.08, 2.85, 2.55, 2.18, 1.79, 1.58, 1.46, 1.385, 1.325, 1.245],
])  # fmt: skip


##### How the charts continue beyond their edges
# Beyond an edge e, a chart is a * v + b * s + c * V, from its value v and slope s (outward) at the edge and a physical
# value V, with weights of the distance u >= 0 beyond the edge; h is the chart's interval at that edge. All have a = 1,
# b = 0, c = 0 and slope db/du = 1 at u = 0, and da/du = dc/du = 0, so the chart is C1 across its edge.
_Continuation = Callable[[Vectorizable, float, float], tuple]


def _linear(u: Vectorizable, e: float, h: float) -> tuple:
    """With the edge's value and slope."""
    return 1, u, 0, 0


def _level(u: Vectorizable, e: float, h: float) -> tuple:
    """With the edge's value and a slope that falls linearly to zero over the chart's interval at the edge: then level,
    s h / 2 beyond the edge's value."""
    r = np.fmin(u, h)
    return 1, r - r**2 / (2 * h), 0, 0


def _level_in_Re(u: Vectorizable, e: float, h: float) -> tuple:
    """For an axis of log10(Re): as `_reynolds_correction()` above its chart, a quadratic in 1 / Re, level as Re goes to
    infinity, s / (2 ln 10) beyond the edge's value."""
    return 1, (1 - 10 ** (-2 * u)) / (2 * onp.log(10)), 0, 0


def _to(value: float) -> _Continuation:
    """The cubic in Hermite form from the edge's value and slope to `value` with slope 0 one interval h of the chart
    beyond the edge, then `value`."""

    def weights(u: Vectorizable, e: float, h: float) -> tuple:
        t = np.fmin(u / h, 1)
        return (1 + 2 * t) * (1 - t) ** 2, h * t * (1 - t) ** 2, t**2 * (3 - 2 * t), value

    return weights


def _toward(value: float) -> _Continuation:
    """For an upper edge e > 0: the quadratic in 1 / x with the edge's value and slope that reaches `value` as x goes to
    infinity."""

    def weights(u: Vectorizable, e: float, h: float) -> tuple:
        r = e / (e + u)
        return r * (2 - r), e * r * (1 - r), (1 - r) ** 2, value

    return weights


def _times(p: Vectorizable, q: Vectorizable) -> Vectorizable:
    """p q, leaving out factors that are the number 1 or 0, so that an optimization gets no steps for them."""
    for one, other in ((p, q), (q, p)):
        if isinstance(one, int) and one in (0, 1):
            return other if one == 1 else 0
    return p * q


def _plus(p: Vectorizable, q: Vectorizable) -> Vectorizable:
    """p + q, leaving out terms that are the number 0."""
    return q if isinstance(p, int) and p == 0 else p if isinstance(q, int) and q == 0 else p + q


@functools.cache
def _tables(axes: tuple[bytes, ...], values: bytes, terms: tuple[tuple[int, ...], ...]) -> onp.ndarray:
    """
    A chart's values and the derivatives of its spline at its points along the axes of each term, stacked along a last
    axis, to look them up at once. The spline through the derivatives is the spline's derivative where these coordinates
    are at points, such as at the edges.
    """
    from scipy.interpolate import make_interp_spline

    grid = [onp.frombuffer(axis) for axis in axes]
    values_table = onp.frombuffer(values).reshape([len(axis) for axis in grid])
    tables = []
    for derivative_axes in terms:
        table = values_table
        for i in derivative_axes:
            table = make_interp_spline(grid[i], table, k=3, axis=i).derivative()(grid[i])
        tables.append(table)
    return onp.stack(tables, axis=-1)


def _look_up(
    points: tuple, values: np.ndarray, *x: Vectorizable, beyond: tuple | None = None
) -> Vectorizable:
    """
    Look up a chart, with cubic splines, at coordinates that broadcast together, as in NumPy: the result has their shape.

    Beyond its edges, it continues as `beyond` gives, for each axis (lower edge, upper edge), and `_level` where it
    gives none; inside, these are the spline's values to the last bit. Where several coordinates are beyond, the
    continuations are taken one axis after the other, with the mixed derivatives at the corner, so the chart is C1
    everywhere.
    """
    x = tuple(np.adopt(x_i) for x_i in x)  # So that the charts' constants take the precision of tensors
    shape = onp.broadcast_shapes(*(np.shape(x_i) for x_i in x))

    def column(x_i):  # The coordinates of one axis at all n points, as a column
        return np.reshape(x_i if np.shape(x_i) == shape else x_i * np.ones(shape), (-1, 1))

    points = tuple(onp.asarray(axis, float) for axis in points)
    values = onp.asarray(values, float)
    if beyond is None:
        beyond = ((_level, _level),) * len(points)
    if all(
        np.is_number(x_i) and onp.all((onp.asarray(x_i) >= axis[0]) & (onp.asarray(x_i) <= axis[-1]))
        for x_i, axis in zip(x, points)
    ):  # Numbers inside the chart: no continuation, the same steps as the plain spline
        xi = np.concatenate([column(x_i) for x_i in x], axis=1)
        result = np.interpn(points, values, xi, method="bspline", bounds_error=False, fill_value=None)
        return np.reshape(result, shape) if shape else np.reshape(result, -1)[0]

    terms: dict[tuple[int, ...], Vectorizable] = {(): 1}  # Coefficients of the derivatives along these axes
    constant: Vectorizable = 0
    at_edges = []
    for i, (x_i, axis, (lower, upper)) in enumerate(zip(x, points, beyond)):
        low, high = float(axis[0]), float(axis[-1])
        # At an edge too, so that its slope comes from b, not from the spline through a clip that splits it (PyTorch's
        # clip gives half the derivative there)
        is_low, is_high = x_i <= low, x_i >= high
        at_edge = np.where(is_low, low, np.where(is_high, high, x_i))  # Inside, x_i itself
        at_edges.append(at_edge)
        if np.is_number(x_i) and not onp.any(is_low | is_high):
            continue
        # The distance beyond each edge, 0 on the other side and inside, where every continuation has a = 1, b = c = 0. So
        # the two sides' weights combine without a switch.
        if lower is _linear and upper is _linear:
            a, b, c = 1, x_i - at_edge, 0
        elif lower in (_linear, _level) and upper in (_linear, _level):
            # One continuation, with the side's sign and interval picked first: r - r^2 / 2h, r = min(u, h), with h
            # infinite for a straight continuation
            intervals = [
                onp.inf if side is _linear else float(interval)
                for side, interval in ((lower, axis[1] - axis[0]), (upper, axis[-1] - axis[-2]))
            ]
            sign = np.where(is_low, -1.0, 1.0)
            r = sign * (x_i - at_edge)
            if intervals[0] == intervals[1]:
                h = intervals[0]
            else:
                h = np.where(is_low, intervals[0], intervals[1])
            if not (isinstance(h, float) and onp.isinf(h)):
                r = np.fmin(r, h)
                r = r - r**2 * (0.5 / h if isinstance(h, float) else np.where(is_low, *(0.5 / i for i in intervals)))
            a, b, c = 1, sign * r, 0
        else:
            (a0, b0, c0, v0), (a1, b1, c1, v1) = (
                continuation(u, edge, interval)
                for continuation, u, edge, interval in (
                    (lower, np.where(is_low, low - x_i, 0), low, axis[1] - axis[0]),
                    (upper, np.where(is_high, x_i - high, 0), high, axis[-1] - axis[-2]),
                )
            )
            a = _times(a0, a1)
            b = b1 - b0
            c = _plus(_times(c0, v0), _times(c1, v1))
        constant = _plus(_times(constant, a), c)
        terms = {
            **{axes: _times(coefficient, a) for axes, coefficient in terms.items()},
            **{(*axes, i): _times(coefficient, b) for axes, coefficient in terms.items()},
        }

    xi = np.concatenate([column(x_i) for x_i in at_edges], axis=1)
    if len(terms) == 1:  # Inside, with numbers: a = 1, b = c = 0 leave the values as they are
        result = np.reshape(np.interpn(points, values, xi, method="bspline", bounds_error=False, fill_value=None), shape)
    else:  # The values and the derivatives that the terms need, in one look-up: one evaluation of the basis for all
        tables = _tables(tuple(axis.tobytes() for axis in points), values.tobytes(), tuple(terms))
        looked_up = np.interpn(points, tables, xi, method="bspline", bounds_error=False, fill_value=None)
        result = constant
        for k, coefficient in enumerate(terms.values()):
            result = _plus(result, _times(coefficient, np.reshape(looked_up[:, k], shape)))
    return np.reshape(result, shape) if shape else np.reshape(result, -1)[0]


def _look_up_curve(
    x: Vectorizable, xp: np.ndarray, fp: np.ndarray, beyond: tuple = (_level, _level)
) -> Vectorizable:
    """Look up a curve of a chart, in the same way."""
    return _look_up((xp,), fp, x, beyond=(beyond,))


# Each chart's continuations, for each axis (lower edge, upper edge), where they are not `_level`. The comments give what
# changes against holding the edge, over the chart's other coordinates (probe `v5-chartedges/p4_numbers.py`). With
# `_level`, the change is at most half the edge's slope times the end interval, reached one interval beyond the edge.
_BEYOND = {
    # Below dy = 1 (airfoils thinner than about 4%), on as on the chart: -0.005 per 0.1, toward a flat plate's 0.75 at
    # dy = 0. Above dy = 5: -0.002 to +0.051. Forward of x_t = 0.30: -0.026 to +0.048; aft of 0.45: -0.067 to +0.051.
    "base": ((_linear, _level), (_level, _level)),
    # Negative camber: on as on the chart, -0.13 to +0.06 at -0.5% camber; positive (the wrong sign) where the spline
    # itself falls between 0 and 2% camber (dy 1 to 1.5, x_c from 0.30), as it does inside. Above 6%: -0.07 to +0.36.
    # Below dy = 1: -0.20 to +0.07; above 5: down to -0.10 (some increments then below zero, -0.065 at most).
    # x_c below 0.15: -0.43 to +0.18; above 0.5: -0.10 to +0.08.
    "camber": ((_level, _level), (_linear, _level), (_level, _level)),
    # The correction is zero for x_t = 0.30, and so it is forward of it, from one interval on (x_t = 0.25); between, the
    # cubic from the edge's slope gives -0.053 (dy 1.75) to +0.017 (dy 4.5) at x_t = 0.2875. Aft of 0.45: +0.012 to
    # +0.044. Below dy = 1: down to -0.036; above 4.5: down to -0.047.
    "thickness position": ((_level, _level), (_to(0), _level)),
    # Below Re = 1e6, the ratio falls on as on the chart (small airplanes and UAVs fly there): -0.035 to -0.064 at 3e5,
    # -0.067 to -0.12 at 1e5; it would reach zero near Re = 2. Above 1e8, it levels off, as a quadratic in 1 / Re: -0.0003
    # to +0.0034.
    "lift slope": ((_linear, _level_in_Re), (_level, _level)),
    # Flap chords below 0.1, on as on the chart: -0.005 to +0.030 at 0.05; above 0.5: -0.12 to +0.08 at 0.6, so on (at most
    # -0.49 to +0.32 at 0.9, where values stay within 0.25 to 1.32). Above 60 deg, on: -0.016 to -0.042 per 10 deg.
    # Below 0 deg (flaps up): -0.074 to +0.088.
    "plain flap large": ((_linear, _linear), (_level, _linear)),
    # A split flap's lift per degree vanishes with its chord: the cubic from 0.1 to 0 at a chord of 0, one interval on,
    # positive between (it is where 3 v >= 0.1 s, at least 0.39 >= 0.07). Above 0.4 it levels off: the data rise with the
    # chord at every deflection, but the spline's slope at 0.4 is below zero from 70 deg (-0.15 at 70, -0.39 at 75: it
    # overshoots between 0.3 and 0.4, so the lift falls with the chord there inside the chart already), and straight on,
    # a bigger flap would lose lift (0.26 at 0.4 to 0.10 at 0.8, 75 deg). Levelling, any fall stops at 0.5: against the
    # held edge, -0.039 (5 deg, where the slope is -0.78) to +0.022, and -0.020 at 75 deg. Below 5 deg, on as on the chart, to 0.42-0.70 at 0 deg (thin-airfoil theory:
    # 0.40-0.75); the lift itself vanishes with the deflection. Above 75 deg, down to -0.008.
    "split flap": ((_to(0), _level), (_linear, _level)),
    # Below 0.1 (the vane of a double-slotted flap), on as on the chart: -0.036 to +0.002 at 0.025. Above 0.55 (the chart
    # does not change from 0.4, but its spline ends at slope -0.23): -0.021 to -0.007. Below 15 deg, on as on the chart:
    # -0.0015 to -0.0076 per 5 deg. Above 70 deg: -0.028 to +0.015.
    "slotted flap": ((_linear, _level), (_linear, _level)),
    # The drag is zero at zero deflection: the cubic from 0 deg back to zero at minus one interval (-10 deg), between
    # -0.0033 and +0.0006 (the spline's slope at 0 deg). Above the largest deflection (75 and 50 deg) and chord (0.42
    # and 0.4), rising on as on the chart: up to +0.011 per degree and +0.023 per 0.01 chord.
    "plain flap drag": ((_to(0), _linear), (_level, _linear)),
    "slotted flap drag": ((_to(0), _linear), (_level, _linear)),
    # The factor goes to 1 as the aspect ratio grows, as a quadratic in 1 / AR: -0.069 to +0.013 at AR 12, -0.11 to +0.014
    # at AR 16. The limit 1 is the physics, and a C1 continuation that leaves AR 8 near 1 with a falling slope must dip
    # below it on the way: by at most 1.8%, near AR 19, for flaps of about 40% of the chord.
    "aspect ratio": ((_level, _level), (_level, _toward(1))),
    # Leading-edge flaps gain nothing on blunt noses (NACA 4-digit airfoils pass 0.2 near 20% thickness): from 0.2, the
    # cubic returns to 0 one interval on (0.24). The curve ends at 0 with slope -9.9, so between it is below zero: down to
    # -0.056 near 0.21, a small loss.
    "nose leading-edge flap": (_level, _to(0)),
    # Nor at large deflections: the cubic from 0.15 at 47.5 deg to 0 at 55 deg, one interval on, positive between.
    "nose deflection leading-edge flap": (_level, _to(0)),
}


def _lift_of_thin_airfoil(chord_fraction: Vectorizable) -> Vectorizable:
    """Compute the lift per radian of deflection of a hinged flap, by thin-airfoil theory."""
    angle = np.arccos(1 - 2 * chord_fraction)
    return 2 * (angle + np.sin(angle))


def _get_steepness(a: "WingXSec", b: "WingXSec") -> float:
    """
    Compute the absolute dihedral angle of the section between two cross-sections [degrees].

    If the geometry has optimization variables, the angle can still be a number, such as for a section with
    a fixed dihedral and a variable span. If their formulas do not show that, the result is NaN.
    """
    dy, dz = [b.xyz_le[i] - a.xyz_le[i] for i in (1, 2)]
    y, z = np.get_value(dy), np.get_value(dz)
    if np.known_value(dy) is None or np.known_value(dz) is None:
        # The angle is the same for all values of the variables if the section always stays on this line
        length = np.hypot(y, z)
        if not length > 0 or np.known_value((dz * y - dy * z) / length) is None:
            return onp.nan
    return np.arctan2d(np.abs(z), np.abs(y))


def _flatten(wing: "Wing") -> "Wing":
    """
    Project a wing on the x-y plane, without its winglets and control surfaces.

    Winglets are the sections at the tip that are steeper than 45 degrees.
    """
    xsecs = list(wing.xsecs)
    while len(xsecs) > 1:
        steepness = _get_steepness(xsecs[-2], xsecs[-1])
        if onp.isnan(steepness):
            raise ValueError(
                "The dihedral angle of the wing's last section depends on optimization variables, so there is no way "
                "to tell if it is a winglet (steeper than 45 degrees). If it is one, leave the winglet out of the "
                "wing. If not, give the wing without dihedral (z = 0): dihedral only multiplies the lift by the "
                "cosine of its angle."
            )
        if steepness <= 45:
            break
        xsecs = xsecs[:-1]

    ys = [xsec.xyz_le[1] for xsec in xsecs]
    runs_outboard = np.is_symbolic(ys) or onp.all(
        onp.diff([0, *ys]) >= -1e-9 * onp.max(onp.abs(ys))  # Allows rounding errors
    )
    if not (wing.symmetric and len(xsecs) > 1 and runs_outboard):
        raise ValueError(
            "The maximum lift can only be computed for a wing with `symmetric=True`, whose cross-sections run from "
            "the root to the tip, towards positive y, with a dihedral of at most 45 degrees."
        )

    flat_wing = wing.copy()
    flat_wing.xsecs = [xsec.copy() for xsec in xsecs]
    for xsec in flat_wing.xsecs:
        xsec.xyz_le = np.array([xsec.xyz_le[0], xsec.xyz_le[1], 0])
        xsec.control_surfaces = []
    return flat_wing


def _check_device(device: str) -> None:
    devices = get_args(_HighLiftDevice)
    if device not in devices:
        raise ValueError(
            f"Unknown high-lift device {device!r}. Choose one of: {', '.join(map(repr, devices))}."
        )


def _check_Cl_max_method(method: str) -> None:
    if method not in get_args(_ClMaxMethod):
        raise ValueError(
            f'The method for the maximum lift must be "neuralfoil" or "datcom", but it is {method!r}.'
        )


def _nose_and_tail(airfoil: "Airfoil") -> dict[str, Vectorizable]:
    """Get the dimensions of an airfoil that the charts use, as fractions of its chord, except angles."""
    from aerosandbox.geometry import KulfanAirfoil

    if not isinstance(airfoil, KulfanAirfoil):
        airfoil = airfoil.normalize().to_kulfan_airfoil()

    x = np.sinspace(0, 1, 101)
    thickness = airfoil.local_thickness(x)
    camber = airfoil.local_camber(x)

    def smooth_maximum(y):
        """Get the maximum and its position, as averages over the points close to the maximum."""
        weights = np.exp((y - np.max(y)) / 0.0002)
        weights = weights / np.sum(weights)
        return np.sum(weights * y), np.sum(weights * x)

    max_thickness, x_thickness = smooth_maximum(thickness)
    max_camber, x_camber = smooth_maximum(camber)

    def half_thickness(x):
        return airfoil.local_thickness(x) / 2

    return {
        "max_thickness": max_thickness,
        "x_thickness": x_thickness,
        "max_camber": max_camber,
        "x_camber": x_camber,
        "dy": 100 * (half_thickness(0.06) - half_thickness(0.0015)),
        "LE_radius": airfoil.LE_radius(),
        "TE_slope": (half_thickness(0.9) - half_thickness(0.99)) / 0.09,
        "TE_angle_upper": np.arctan2d(
            airfoil.upper_coordinates(0.9)[0, 1] - airfoil.upper_coordinates(1.0)[0, 1],
            0.1,
        ),
    }


def _smooth_step(t: Vectorizable) -> Vectorizable:
    """3 t^2 - 2 t^3 between 0 and 1, 0 below and 1 above: C1, with slope 0 at both ends."""
    t = np.clip(t, 0, 1)
    return t**2 * (3 - 2 * t)


def _Cl_max_from_charts(airfoil: "Airfoil", Re: Vectorizable) -> Vectorizable:
    """
    Compute the maximum lift coefficient of an airfoil by Datcom Section 4.1.1.4.

    It holds for smooth airfoils at low speed and Reynolds numbers of 3e6 to 25e6. Beyond these, the chart of the
    Reynolds number is continued smoothly (see `_reynolds_correction()`), and beyond the other charts' edges (in
    thickness, the positions of maximum thickness and camber, and camber), each chart continues with its value and slope
    there (see `_BEYOND`), so that the result is C1 everywhere.
    """
    shape = _nose_and_tail(airfoil)
    return (
        _look_up(_BASE_POINTS, _BASE, shape["dy"], shape["x_thickness"], beyond=_BEYOND["base"])
        + _look_up(
            _CAMBER_POINTS,
            _CAMBER,
            shape["dy"],
            shape["max_camber"],
            shape["x_camber"],
            beyond=_BEYOND["camber"],
        )
        + _look_up(
            _THICKNESS_POSITION_POINTS,
            _THICKNESS_POSITION,
            shape["dy"],
            shape["x_thickness"],
            beyond=_BEYOND["thickness position"],
        )
        # This is a correction to the effect of camber, so it must vanish without camber: 3 t^2 - 2 t^3 of t = camber / 1%,
        # 0 for no or negative camber and 1 from 1% (where it was t), with slope 0 at both ends
        * _smooth_step(shape["max_camber"] / 0.01)
        + _reynolds_correction(shape["dy"], Re)
    )


def _reference_Re(Re: Vectorizable) -> Vectorizable:
    """
    The Reynolds number at which `Cl_max_airfoil(method="datcom")` takes the charts and compares NeuralFoil with them: a
    smooth maximum of `Re` and 3e6, where the charts begin. It is 3e6 up to 3e6, `Re` itself from 6e6, the chart's second
    point, and in between its logarithm is the cubic in ln(Re) with the values and slopes of both: with t = ln(Re / 3e6)
    / ln(2), ln(3e6) + ln(2) (2 t^2 - t^3). So it is C1, rises with Re (slopes 0 and 1 at the ends: Fritsch & Carlson's
    alpha = 0, beta = 1), and is never above the larger of `Re` and 3e6.
    """
    t = (np.log(Re) - onp.log(_LOWEST_RE)) / onp.log(2)
    t_inside = np.where((t > 0) & (t < 1), t, 0)
    inside = _LOWEST_RE * np.exp(onp.log(2) * t_inside**2 * (2 - t_inside))
    return np.where(t <= 0, _LOWEST_RE, np.where(t >= 1, Re, inside))


def _cap_gain(ratio: Vectorizable) -> Vectorizable:
    """
    `ratio` itself where it is at most 1 (a loss), and 1 + w tanh((ratio - 1) / w) above (a gain), with w = 1%. It rises
    with `ratio`, and is C2 at 1 (value 1, slope 1, curvature 0 on both sides), so a gain passes with slope 1 where
    there is none, and is held under +1%. A cap that is C1 and exactly 1 at 1 must let some gain through, as its slope
    there is 1, so it needs a width: w = 1% is a choice, small against the gains of NeuralFoil at low Mach numbers
    (the NACA 2412 gets +0.96% at Mach 0.2 and Re 9e6, NeuralFoil's gain there being 4%).
    """
    width = 0.01
    return np.where(ratio <= 1, ratio, 1 + width * np.tanh((ratio - 1) / width))


# The angles of attack [degrees] at which NeuralFoil's lift is sampled, to find its maximum
_ALPHAS_FOR_CL_MAX = onp.arange(26)
# The most passes of the refinement: in tests of 14 airfoils at 40 Reynolds numbers from 2e4 to 2e7 each, all reach
# rounding errors within STEPS; for numbers, it stops as soon as all have.
_N_NEWTON_STEPS = 10
# The step of the first second point of each pass [degrees]. It only sets the path, not the result.
_FIRST_STEP = 1e-3


def _get_natural_spline_matrix(n: int) -> onp.ndarray:
    """The matrix that gives the second derivatives of the natural cubic spline through n samples, 1 apart, from them."""
    A, B = onp.eye(n), onp.zeros((n, n))
    for i in range(1, n - 1):
        A[i, i - 1 : i + 2] = [1, 4, 1]
        B[i, i - 1 : i + 2] = [6, -12, 6]
    return onp.linalg.solve(A, B)


_SPLINE_MATRIX = _get_natural_spline_matrix(len(_ALPHAS_FOR_CL_MAX))


def _find_local_maxima(*samples) -> onp.ndarray:
    """
    The indices of the local maxima of the samples, the two ends included where the lift falls from them, as an array
    (m, ...) of the shape of each sample: for each element its maxima in order, and then its best one again, so that all
    elements have m.
    """
    Y = onp.stack([onp.asarray(y, float) for y in samples])
    edge = onp.full((1, *Y.shape[1:]), -onp.inf)
    is_peak = (Y >= onp.concatenate([edge, Y[:-1]])) & (Y > onp.concatenate([Y[1:], edge]))
    counts = onp.sum(is_peak, axis=0)
    m = max(1, int(onp.max(counts)))
    order = onp.argsort(~is_peak, axis=0, kind="stable")[:m]  # The peaks first, in order
    rank = onp.arange(m).reshape((m,) + (1,) * (Y.ndim - 1))
    return onp.where(rank < counts, order, onp.argmax(Y, axis=0)).astype(float)


def _find_candidates(*rows) -> onp.ndarray:
    """
    From the lift at the samples (the first half of `rows`) and its slope there (the second half), the candidates for
    maxima, as codes [candidate, ...], each element its own first and then its first again, so that all have as many:

    - 2 p for a sample p that is a local maximum of the values, the ends included where the lift falls from them or the
      slope points out of the range;
    - 2 k + 1 for the interval from sample k to k + 1 where the slope changes from rising to falling, which holds a
      maximum also where no sample is one: a peak narrower than the samples.
    """
    n = len(rows) // 2
    Y, D = (onp.stack([onp.asarray(r, float) for r in part]) for part in (rows[:n], rows[n:]))
    edge = onp.full((1, *Y.shape[1:]), -onp.inf)
    is_peak = (Y >= onp.concatenate([edge, Y[:-1]])) & (Y > onp.concatenate([Y[1:], edge]))
    is_peak[0] |= D[0] < 0
    is_peak[-1] |= D[-1] > 0
    changes = (D[:-1] > 0) & (D[1:] <= 0)
    # A sample next to such an interval adds nothing: the maximum near it is in that interval
    is_peak[:-1] &= ~changes
    is_peak[1:] &= ~changes
    is_candidate = onp.concatenate([onp.stack([is_peak[:-1], changes], axis=1).reshape(-1, *Y.shape[1:]), is_peak[-1:]])
    counts = onp.sum(is_candidate, axis=0)
    m = max(1, int(onp.max(counts)))
    order = onp.argsort(~is_candidate, axis=0, kind="stable")[:m]
    rank = onp.arange(m).reshape((m,) + (1,) * (Y.ndim - 1))
    return onp.where(rank < counts, order, order[:1]).astype(float)


def _cubics(y0, s0, y1, s1) -> list:
    """The coefficients of t^0 ... t^3 of the cubics through the values and slopes at 0 and 1 (Hermite's)."""
    return [y0, s0, 3 * (y1 - y0) - 2 * s0 - s1, 2 * (y0 - y1) + s0 + s1]


def _roots_in_unit_interval(q: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """
    The real roots in (0, 1) of polynomials with the coefficients q [polynomial, power], from the eigenvalues of their
    companion matrices, each made exact by Newton steps: the roots [polynomial, root], and which are roots.
    """
    d = q.shape[1] - 1
    lead = q[:, d:]
    lead = onp.where(lead == 0, onp.finfo(float).tiny, lead)
    companion = onp.zeros((len(q), d, d))
    companion[:, 1:, : d - 1] = onp.eye(d - 1)
    companion[:, :, d - 1] = -q[:, :d] / lead
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = onp.clip(onp.linalg.eigvals(companion).real, 0, 1)
        for _ in range(3):  # Newton steps on the polynomial, which cost nothing next to a run of NeuralFoil
            value = sum(q[:, i, None] * t**i for i in range(d + 1))
            t = onp.clip(t - value / sum(i * q[:, i, None] * t ** (i - 1) for i in range(1, d + 1)), 0, 1)
    # No tolerance is needed for which are roots: they only give starts, from which each candidate climbs, so a spurious
    # one costs a step at most
    return t, (t > 0) & (t < 1)


def _find_maximum_from_derivatives(
    get_lift: Callable, n_elements: int, codes: onp.ndarray | None = None, warm: dict | None = None
) -> tuple[onp.ndarray, onp.ndarray, dict]:
    """
    `_find_maximum_of_lift()` for numbers, from the lift with its derivatives by the angle, which `get_lift(angles,
    elements, order)` gives at angles [degrees] of these elements (both 1D), up to this order, in one run.

    The samples at whole degrees, with their slopes and curvatures, give the candidates (`_find_candidates()`, unless
    `codes` gives them). Each starts at its sample, or in an interval where the slope changes sign, at the first maximum of
    the cubic through the values and slopes at its ends, and also at its last one if it has two; and two more climb from its
    ends, starting halfway to that maximum, as two maxima can share the interval where the cubic shows one: the one from
    the left end searches from the sample before the interval to its right end, and the one from the right end from its
    left end to the sample after it. Halley steps on the slope then only climb: a trial where the lift is
    lower than at the best angle so far is not taken, and the next one is halfway from the best angle toward it, as is a
    step outside the angles where the lift rises (`low`) and falls (`high`), or where the curvature is not below zero. A
    candidate is done where the Newton step from its best angle has the maximum to the rounding of the lift (its error,
    about the third derivative times the cube of the step, is below it), as would any angle in its bracket, or where a step
    would move the angle by less than its rounding. Each run takes only the candidates that are not done. The result for
    each element is the largest of its maxima, so never below a sample.

    With `warm`, the state that the last call returned for the same `codes`, each candidate starts from its last angle,
    without samples, and climbs in its window as above: one or two runs where the design moved little. (Its first trial
    is always taken; the climb and the rounding rule are the guard.)

    Returns the angles and the maxima [element], and the state for a warm start.
    """
    lowest, highest = _ALPHAS_FOR_CL_MAX[0], _ALPHAS_FOR_CL_MAX[-1]
    n_samples = len(_ALPHAS_FOR_CL_MAX)
    eps = onp.finfo(float).eps
    if warm is not None:
        state = {key: value.copy() for key, value in warm.items()}
        trial = state.pop("alpha")
        best = trial.copy()
        best_CL = onp.full(trial.shape, -onp.inf)
        best_slope, best_curvature, best_third = (onp.zeros(trial.shape) for _ in range(3))
        is_done = onp.zeros(trial.shape, bool)
    else:
        if codes is None:
            elements = onp.tile(onp.arange(n_elements), n_samples)
            # With slopes only, which costs a third less than with curvatures too
            Y, D1 = (
                onp.reshape(r, (n_samples, n_elements))
                for r in get_lift(onp.repeat(_ALPHAS_FOR_CL_MAX.astype(float), n_elements), elements, 1)
            )
            codes = _find_candidates(*Y, *D1)
        # The candidates, each once: [candidate] with their elements
        pairs = onp.unique(onp.asarray(codes, int) * n_elements + onp.arange(n_elements))
        code, element = pairs // n_elements, pairs % n_elements
        k = code // 2
        is_interval = code % 2 == 1
        j = onp.minimum(k + 1, n_samples - 1)
        if "Y" in locals():
            (y0, s0), (y1, s1) = ([Z[i, element] for Z in (Y, D1)] for i in (k, j))
        else:  # Given the candidates, only the samples at their ends
            m = len(code)
            Z = get_lift(onp.concatenate([k, j]).astype(float), onp.concatenate([element, element]), 1)
            (y0, s0), (y1, s1) = ([z[:m] for z in Z], [z[m:] for z in Z])
        c0 = c1 = onp.zeros(len(code))  # Not known: the first steps from samples bisect

        ### The starts, in an interval from the cubic through the values and slopes at its ends
        q = onp.stack(_cubics(y0, s0, y1, s1), axis=1)
        roots, is_root = _roots_in_unit_interval(q[:, 1:] * onp.arange(1, 4))  # Of its slope
        bends = sum(i * (i - 1) * q[:, i, None] * roots ** (i - 2) for i in range(2, 4))
        is_maximum = is_root & (bends < 0)
        better_end = onp.where(y1 > y0, 1.0, 0.0)
        first = onp.where(is_maximum.any(axis=1), onp.where(is_maximum, roots, onp.inf).min(axis=1), better_end)
        last = onp.where(is_maximum.any(axis=1), onp.where(is_maximum, roots, -onp.inf).max(axis=1), better_end)
        # Two maxima can share an interval also where a polynomial through its ends shows one: features finer than the
        # samples, which their ends do not show (goe417a at Mach 0.6 near Re 609,500 has humps at 6.52 and 6.85 degrees, and the quintic from 6
        # and 7 has one maximum and one change of the curvature's sign). So each interval also climbs from both its ends.
        from_ends = is_interval
        has_two = is_interval & (last > first)

        ### The candidates: kind 0 from the first maximum (or the sample), 1 from the last, 2 and 3 from the ends
        kinds = [onp.zeros(len(code), int), onp.where(has_two, 1, -1), onp.where(from_ends, 2, -1), onp.where(from_ends, 3, -1)]
        index = onp.concatenate([onp.flatnonzero(kind >= 0) for kind in kinds])
        kind = onp.concatenate([kind[kind >= 0] for kind in kinds])
        state = {
            "element": element[index],
            # The angles to search: the neighbouring intervals too, as a maximum that an `Opti` holds moves with the design;
            # the one from the left end from the sample before the interval to its right end, the one from the right end from
            # its left end to the sample after it
            "low": onp.where(kind == 3, k[index], onp.fmax(k[index] - 1, lowest)).astype(float),
            "high": onp.where(
                kind == 2, j[index], onp.fmin(onp.where(is_interval[index], k[index] + 2, k[index] + 1), highest)
            ).astype(float),
        }
        y0, s0, c0, y1, s1, c1, k, j, is_interval, first, last = (
            x[index] for x in (y0, s0, c0, y1, s1, c1, k, j, is_interval, first, last)
        )
        at_second = is_interval & onp.where(kind < 2, y1 > y0, kind == 3)
        best = onp.where(at_second, j, k).astype(float)
        best_CL, best_slope, best_curvature = (onp.where(at_second, b, a) for a, b in ((y0, y1), (s0, s1), (c0, c1)))
        best_third = onp.full(len(best), onp.inf)  # Not known until a run gives it
        # Those from the ends start halfway between their end and the cubic's maximum: a second maximum lies on one side
        trial = onp.select(
            [is_interval & (kind == 0), is_interval & (kind == 1), is_interval & (kind == 2), is_interval & (kind == 3)],
            [k + first, k + last, k + first / 2, k + (1 + first) / 2],
            best,
        )
        is_done = ((best == lowest) & (best_slope < 0)) | ((best == highest) & (best_slope > 0))
        from_sample = ~is_interval  # These start with a step from their sample
    low, high = state["low"].copy(), state["high"].copy()
    # Whether the edges of the window were tried: a step beyond the window goes to its edge first, as the maximum within
    # it can be there (where an `Opti` holds a candidate that the design has moved away from)
    tried_low, tried_high = onp.full(len(low), warm is None), onp.full(len(high), warm is None)  # Samples, without warm

    def next_trial():
        s, c, d = best_slope, best_curvature, best_third
        with onp.errstate(divide="ignore", invalid="ignore"):
            newton = best - s / c
            halley = best - 2 * s * c / (2 * c * c - s * d)
        is_step = (c < 0) & (newton > low) & (newton < high)
        is_halley = is_step & onp.isfinite(halley) & (halley > low) & (halley < high)
        rising = s > 0
        toward = onp.where(rising, high, low)
        to_edge = onp.where(rising, ~tried_high & (high == state["high"]), ~tried_low & (low == state["low"]))
        bisection = onp.where(to_edge, toward, (best + toward) / 2)
        return onp.where(is_halley, halley, onp.where(is_step, newton, bisection)), is_step

    if warm is None:  # The first trials of the candidates at samples: a step from there
        step_trial, _ = next_trial()
        trial = onp.where(from_sample, step_trial, trial)
    for _ in range(100):  # It ends long before: each step at least halves the bracket, or is a Halley or Newton step
        active = onp.flatnonzero(~is_done)
        if len(active) == 0:  # All at an end of the range already
            break
        tried_low[active] |= trial[active] == state["low"][active]
        tried_high[active] |= trial[active] == state["high"][active]
        CL, slope, curvature, third = get_lift(trial[active], state["element"][active], 3)
        is_taken = CL >= best_CL[active]
        taken = active[is_taken]
        best[taken], best_CL[taken], best_slope[taken] = trial[taken], CL[is_taken], slope[is_taken]
        best_curvature[taken], best_third[taken] = curvature[is_taken], third[is_taken]
        rejected = active[~is_taken]
        # Where the trial was not taken, the maximum is not beyond it
        rises = onp.zeros(len(trial), bool)
        rises[taken] = slope[is_taken] > 0
        rises[rejected] = trial[rejected] < best[rejected]
        low[active] = onp.where(rises[active], trial[active], low[active])
        high[active] = onp.where(rises[active], high[active], trial[active])
        low, high = onp.where(best_slope > 0, onp.fmax(low, best), low), onp.where(best_slope < 0, onp.fmin(high, best), high)
        trial, is_step = next_trial()
        # Done where the Newton step from the best angle has the maximum to rounding: the parabola of its slope and
        # curvature errs by about the third derivative times the cube of the step. Then its peak is the maximum.
        with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = onp.abs(best_slope / best_curvature)
            is_exact = is_step & ~is_done & (onp.abs(best_third) * step**3 <= eps * onp.abs(best_CL))
        peak = onp.where(is_exact, best_CL + best_slope * step / 2, best_CL)
        peak_alpha = onp.where(is_exact, best - best_slope / onp.where(is_exact, best_curvature, 1), best)
        best_CL, best = peak, peak_alpha
        is_done |= (
            is_exact
            | ((high - low) * onp.abs(best_slope) <= eps * onp.abs(best_CL))  # No angle in the bracket adds more
            | (onp.abs(trial - best) <= 2 * onp.spacing(onp.abs(best) + 1))
            | ((best == state["low"]) & (best_slope < 0))  # A maximum at an edge of the window, or of the range
            | ((best == state["high"]) & (best_slope > 0))
        )
        if onp.all(is_done):
            break
    state["alpha"] = best.copy()
    ### For each element, the largest of its maxima
    order = onp.lexsort((-best_CL, state["element"]))
    firsts = order[onp.r_[True, onp.diff(state["element"][order]) != 0]]
    alpha, CL_max = onp.empty(n_elements), onp.empty(n_elements)
    alpha[state["element"][firsts]], CL_max[state["element"][firsts]] = best[firsts], best_CL[firsts]
    return alpha, CL_max, state


def _find_maximum_of_lift(
    get_CLs: Callable[[list], list], CLs: list[Vectorizable], peaks: list | None = None
) -> tuple[Vectorizable, Vectorizable]:
    """
    Find the maximum of the lift coefficient of airfoils over the angle of attack, from 0 to 25 degrees, and its angle.

    Each local maximum of the samples at whole degrees, the ends included, is a candidate, and the result is the largest
    of their maxima. So it has no steps or kinks, except where two maxima of the lift are equal: there it has the kink of
    the larger of two smooth functions, which belongs to the quantity (Peter Sharpe's ruling: keep it). A peak narrower
    than the samples, 1 degree, can be missed. No candidate ends below its sample, also where the lift falls off a cliff
    next to it. At an end of the range, where the lift still rises there, a maximum is the lift at the end.

    `Cl_max_airfoil()` and `get_spanwise_loads()` take numbers to `_find_maximum_from_derivatives()` instead, except for
    airfoils with their own aerodynamics. Here, each starts at the maximum of the natural cubic spline through the
    samples, in closed form, and a fixed number of Newton steps on the slope of the lift, which is zero at a maximum, that
    only climb, find it to rounding errors; the curvature of each step comes from the exact slopes at two angles of the
    same pass. The derivatives come from the implicit function theorem (`np.differentiate_root()`); by the envelope
    theorem, the first derivatives of the maximum are those of the lift at its angle.

    Which samples are local maxima is a choice from the values: in an optimization, from the initial guess, held while the
    optimizer moves the design (`np._dispatch.hold()`, which warns if it changed). Arrays that JAX traces refine from every sample.

    Parameters
    ----------
    get_CLs : Callable
        Gives the lift coefficients at a list of arrays of angles of attack [degrees], each of the shape of each element of
        `CLs`, as a list of such arrays, in one pass. Each lift depends only on its own angle.
    CLs : list
        The lift coefficients at `_ALPHAS_FOR_CL_MAX`.
    peaks : list, optional
        The indices of the samples to refine from, as `_find_local_maxima()` gives them, if they were decided already.

    Returns
    -------
    tuple
        The angles of attack of the maxima [degrees], and the maxima [-].
    """
    values = [np.stop_derivatives(CL) for CL in CLs]
    n = len(values)
    lowest, highest = _ALPHAS_FOR_CL_MAX[0], _ALPHAS_FOR_CL_MAX[-1]

    ### The local maxima of the samples, from their values, unless given
    if peaks is not None:
        pass
    elif np.any(np.isnan(np.get_value(values[0]))):  # Traced by JAX: from all samples
        peaks = [0 * values[0] + i for i in range(n)]
    else:
        peaks = list(
            hold(
                _find_local_maxima,
                *values,
                message="which samples of the lift are local maxima, from which its maximum is found",
                same=lambda held, new, *_: onp.array_equal(held, new),
            )
        )

    ### The maximum of the natural cubic spline through the samples, next to each of them
    shape = np.shape(values[0])
    rows = _SPLINE_MATRIX @ np.stack([np.reshape(v, -1) for v in values])
    curvatures = [np.reshape(rows[i], shape) for i in range(n)]  # The second derivatives of the spline at the samples

    def at(index, quantities):  # The quantity at a sample, for each element
        return sum(np.where(index == i, quantities[i], 0) for i in range(n))

    def get_spline(k, t):  # The slope and curvature of the spline at k + t
        y_k, y_next, M_k, M_next = at(k, values), at(k + 1, values), at(k, curvatures), at(k + 1, curvatures)
        slope = -M_k * (1 - t) ** 2 / 2 + M_next * t**2 / 2 + (y_next - y_k) - (M_next - M_k) / 6
        return slope, M_k * (1 - t) + M_next * t

    def get_start(start):
        # The spline rises from the sample toward the interval that holds its maximum, unless that is at an end
        k = np.clip(start, lowest, highest - 1)
        slope_at_start, _ = get_spline(k, start - k)
        k = np.where((slope_at_start <= 0) & (start > lowest), start - 1, k)
        (slope_0, M_0), (slope_1, M_1) = get_spline(k, 0), get_spline(k, 1)
        # Its slope is a quadratic in t, a t^2 + b t + c; the root where it falls
        a, b, c = (M_1 - M_0) / 2, M_0, slope_0
        root = np.sqrt(np.fmax(b**2 - 4 * a * c, 0))
        t = np.clip(2 * c / np.where(root - b > 0, root - b, 1), 0, 1)
        t = np.where(slope_0 <= 0, 0, np.where(slope_1 >= 0, 1, t))  # At an end of the range
        _, curvature = get_spline(k, t)
        return k + t, np.where(curvature < 0, curvature, -1)

    alphas, curvatures_now = zip(*[get_start(p) for p in peaks])
    alphas, curvatures_now = list(alphas), list(curvatures_now)
    m = len(alphas)

    size = onp.prod(shape, dtype=int)

    def join(arrays):  # One vector of several arrays of the shape of the samples, as CasADi needs at most two axes
        return np.concatenate([np.reshape(a, -1) for a in arrays])

    def split(vector):
        return [np.reshape(vector[i * size : (i + 1) * size], shape) for i in range(np.length(vector) // size)]

    def get_slopes(alphas, with_values=False):  # In one pass, for all angles
        if np.library_of(values[0]) is None:  # In forward mode, with the values from the same run
            slopes, CL = jacobian_of(lambda t: (np.stack(get_CLs([a + t for a in alphas])),) * 2, 0.0, has_aux=True)
            return (list(slopes), list(CL)) if with_values else list(slopes)
        slopes = split(
            np.gradient_of(lambda x: sum(np.sum(c) for c in get_CLs(split(x))), join(alphas), like=values[0])
        )
        return (slopes, None) if with_values else slopes

    ### Newton steps that only climb, from both angles of each pass. They only give values: the derivatives come from the
    # implicit function theorem. Each candidate keeps the best angle so far, from its sample on, and a bracket around it
    # that holds a maximum: the angles where the lift rises (`low`) and falls (`high`), and where it was lower than the
    # best. A trial angle where the lift is lower than the best is not taken, and the next one is halfway from the best
    # angle to it, as is a step outside the bracket. So no candidate ends below its sample, also where the lift falls off a
    # cliff next to it. Where the curvature is not below zero, the last one that was, or the spline's.
    best = [np.stop_derivatives(p) for p in peaks]
    best_CL = [at(p, values) for p in peaks]
    best_slope = [a - p for a, p in zip(alphas, peaks)]  # Only its sign counts, until the first pass gives it
    low = [np.fmax(p - 1, lowest) for p in peaks]
    high = [np.fmin(p + 1, highest) for p in peaks]
    # The second angle of the first pass is the sample, for its slope
    steps = [np.where(p != a, p - a, _FIRST_STEP) for a, p in zip(alphas, peaks)]
    for _ in range(_N_NEWTON_STEPS):
        seconds = [np.clip(a + h, lowest, highest) for a, h in zip(alphas, steps)]
        slopes, CL = get_slopes(alphas + seconds, with_values=True)
        slopes = [np.stop_derivatives(s) for s in slopes]
        if CL is None:
            CL = get_CLs(alphas)
        CL = [np.stop_derivatives(c) for c in CL[:m]]
        new_alphas = []
        for j in range(m):
            slope, second_slope, trial = slopes[j], slopes[m + j], alphas[j]
            is_taken = CL[j] >= best_CL[j]
            moved = seconds[j] != trial
            secant = (second_slope - slope) / np.where(moved, seconds[j] - trial, 1)
            curvatures_now[j] = np.where(moved & (secant < 0), secant, curvatures_now[j])
            best_slope[j] = np.where(seconds[j] == best[j], second_slope, best_slope[j])
            rises = np.where(is_taken, slope > 0, trial < best[j])
            low[j] = np.where(rises, trial, low[j])
            high[j] = np.where(rises, high[j], trial)
            best[j] = np.where(is_taken, trial, best[j])
            best_CL[j] = np.where(is_taken, CL[j], best_CL[j])
            best_slope[j] = np.where(is_taken, slope, best_slope[j])
            step = best[j] - best_slope[j] / curvatures_now[j]
            toward = np.where(best_slope[j] > 0, high[j], low[j])
            new_alphas.append(
                np.where((step > low[j]) & (step < high[j]) & is_taken, step, (best[j] + toward) / 2)
            )
        steps = [new - old for new, old in zip(new_alphas, alphas)]
        alphas = new_alphas
    alphas = best
    inside = join([(a > lowest) & (a < highest) for a in alphas])
    alphas = split(
        np.differentiate_root(
            lambda x: np.where(inside, join(get_slopes(split(x))), x - np.stop_derivatives(x)),
            join(alphas),
        )
    )
    maxima = get_CLs(alphas)
    CL_max, alpha = maxima[0], alphas[0]
    for a, c in zip(alphas[1:], maxima[1:]):  # The larger of each two: a kink only where two maxima are equal
        alpha, CL_max = np.where(c > CL_max, a, alpha), np.fmax(CL_max, c)
    return alpha, CL_max


def _get_lift_function(airfoil, delta_alpha, Re: onp.ndarray, mach: onp.ndarray) -> Callable:
    """For numbers: the lift of the airfoil and its derivatives by the angle up to an order, at angles of the elements
    (the cases of `Re` and `mach`), in one run (`KulfanAirfoil._get_lift_with_derivatives()`)."""
    Re, mach = onp.ravel(Re), onp.ravel(mach)

    def get_lift(angles, elements, order):
        return airfoil._get_lift_with_derivatives(angles + delta_alpha, Re=Re[elements], mach=mach[elements], order=order)

    return get_lift


def _by_elements(get_lift: Callable, shape: tuple) -> Callable:
    """
    `get_lift(angles, elements, order)` for a function that takes the angles of all elements at once, [k, *shape]: the
    angles of the elements pack into the fewest such layers, and where an element has fewer, it repeats one.
    """
    n = int(onp.prod(shape))

    def by_elements(angles, elements, order):
        rank = onp.zeros(len(elements), int)
        counts = onp.zeros(n, int)
        for i, e in enumerate(elements):  # Few: the candidates that are not done
            rank[i], counts[e] = counts[e], counts[e] + 1
        X = onp.full((max(1, counts.max()), n), 10.0)
        X[:, elements] = angles  # A repeat where an element has fewer angles, below
        X[rank, elements] = angles
        results = get_lift(X.reshape(-1, *shape), order)
        return tuple(onp.reshape(r, (-1, n))[rank, elements] for r in results)

    return by_elements


def _get_Cl_max_from_numbers(kulfan_airfoil, inputs: list, get_CL: Callable) -> Vectorizable:
    """
    `Cl_max_airfoil()` for arrays of an `Opti`, PyTorch or JAX with values: the angle of the maximum is found with numbers,
    at each evaluation (in an `Opti`, as a black box without derivatives of its own), and gets its derivatives from the
    implicit function theorem (`np.differentiate_root()`), from the slope of the lift there. So the maximum has exact first
    and second derivatives, and the first ones are those of the lift at that angle (the envelope theorem). Where the maximum
    is at 0 or 25 degrees, the angle stays there.

    In an `Opti`, each evaluation starts from the angles of the last one (see `_find_maximum_from_derivatives()`). Where
    the held candidates no longer hold the maxima at the current design, the result then depends on the path that led
    there; `np._dispatch.hold()` warns of that at the solution.

    `inputs` are the 18 Kulfan parameters, the rotation and scale of a normalized airfoil, the Reynolds numbers and the
    Mach numbers; `get_CL` gives the lift at angles, of these inputs.
    """
    n = np.length(inputs[-1])
    lowest, highest = _ALPHAS_FOR_CL_MAX[0], _ALPHAS_FOR_CL_MAX[-1]

    def solve(*numbers):  # The angles of the maxima, for numbers of the inputs
        numbers = [onp.asarray(x, float) for x in numbers]
        airfoil = copy.copy(kulfan_airfoil)
        airfoil._blend = None
        airfoil.upper_weights, airfoil.lower_weights = numbers[:8], numbers[8:16]
        airfoil.leading_edge_weight, airfoil.TE_thickness = numbers[16], numbers[17]
        delta_alpha, scale, Re, mach = numbers[18:]
        Re, mach = onp.ravel(Re) * onp.ones(n), onp.ravel(mach) * onp.ones(n)

        get_lift = _get_lift_function(airfoil, delta_alpha, Re / scale, mach)
        angle, _, memory["state"] = _find_maximum_from_derivatives(get_lift, n, codes, memory.get("state"))
        return angle

    # The candidates' last angles, from which each evaluation of an `Opti` starts. Where the held candidates no longer hold
    # the maxima at the current design (the samples there would give other ones), the result then depends on the path that
    # led there, as a candidate climbs to the nearest maximum in its window (sd7037 at Mach 0.3, from Re 3e5 to 5e4: 0.971
    # warm, 1.101 from the samples); `np._dispatch.hold()` warns of that at the solution.
    memory = {}

    # The candidates for maxima: a choice from the values and slopes of the arrays themselves, so that in an `Opti` it is
    # held at the initial guess (and the `Opti` warns if it changed by the solution), not made anew in each evaluation
    k = len(_ALPHAS_FOR_CL_MAX)
    angles = np.repeat(_ALPHAS_FOR_CL_MAX.astype(float), n)
    samples = np.reshape(get_CL(angles), (k, n))
    slopes = np.reshape(np.gradient_of(lambda a: np.sum(get_CL(a)), angles, like=inputs[-2]), (k, n))
    codes = hold(
        _find_candidates,
        *[np.stop_derivatives(samples[i]) for i in range(k)],
        *[np.stop_derivatives(slopes[i]) for i in range(k)],
        message="which samples of the lift, or intervals between them, hold its local maxima, from which its maximum is found",
        same=lambda held, new, *_: onp.array_equal(held, new),
    )

    if np.library_of(inputs) == "unsolved":
        from aerosandbox.modeling.black_box import black_box

        solutions = {}

        def solve_vectors(scalars, conditions):  # The 20 scalar inputs, and the Reynolds and Mach numbers
            # The solver evaluates the values, gradient and Hessian at the same point, each with this: solve once
            key = onp.asarray(scalars, float).tobytes() + onp.asarray(conditions, float).tobytes()
            if key not in solutions:
                if len(solutions) > 8:
                    solutions.clear()
                solutions[key] = solve(*scalars, conditions[:n], conditions[n:])
            return solutions[key]

        angle = black_box(
            solve_vectors,
            n_in=[20, 2 * n],
            n_out=n,
            jacobian=lambda *_: [onp.zeros((n, 20)), onp.zeros((n, 2 * n))],
        )(
            np.stack([np.reshape(x, ()) for x in inputs[:20]]),
            np.concatenate([np.reshape(x, -1) for x in inputs[20:]]),
        )
        angle = np.reshape(angle, -1) * onp.ones(n)
    else:
        angle = solve(*[np.get_value(x) for x in inputs])
    # Decided at each evaluation, from the solution itself (which has no derivatives of its own). Where the maximum
    # reaches an end of the range, the slope of the lift there is zero, so the value and the slope of the maximum match on
    # both sides: the switch is C1 by construction.
    inside = (angle > lowest) & (angle < highest)
    angle = np.differentiate_root(
        lambda x: np.where(
            inside,
            np.gradient_of(lambda a: np.sum(get_CL(a)), x, like=inputs[-2]),
            x - np.stop_derivatives(x),
        ),
        angle,
    )
    return get_CL(angle)


def Cl_max_airfoil(
    airfoil: "Airfoil",
    Re: Vectorizable,
    mach: Vectorizable = 0.0,
    method: _ClMaxMethod = "neuralfoil",
) -> Vectorizable:
    """
    Compute the maximum lift coefficient of an airfoil without flaps.

    Parameters
    ----------
    airfoil : Airfoil
        The airfoil.
    Re : Vectorizable
        Reynolds number, based on the chord [-].
    mach : Vectorizable
        Mach number [-].
    method : str
        - "neuralfoil": the maximum of the lift from NeuralFoil. Use this for modern airfoils, such as
          those by NASA, Selig, Eppler or Wortmann, and for Reynolds numbers below about 5e5. For the
          older NACA airfoils it is too high, as XFoil is: for 55 of them at a Reynolds number of 9e6,
          the RMS error is 20%.
        - "datcom": charts for NACA 4-digit, 5-digit and 6-series airfoils, based on tests of them at
          Reynolds numbers of 3e6 to 25e6 (USAF Datcom, Section 4.1.1.4; Finck, 1978). For the same
          airfoils, the RMS error is 4.5%. NeuralFoil adds the loss of lift at lower Reynolds numbers
          and at high Mach numbers. Do not use this for modern airfoils: it is up to 30% too low.
          So that it has no kink at the edges of the charts, the chart of the Reynolds number, a
          monotone cubic, is continued beyond 25e6 by a quadratic in 1 / Re that levels off (from
          25e6 to 1e8, it adds +0.005 to +0.092, depending on the airfoil's nose; the NACA 2412
          +0.064). The charts and NeuralFoil's reference are taken at a smooth maximum of Re and 3e6
          (see `_reference_Re()`): 3e6 up to 3e6, Re from 6e6, the chart's second point, and a C1
          blend between. So below 3e6, the chart at 3e6 is scaled by NeuralFoil's loss from 3e6, and
          Cl_max falls with Re no more than NeuralFoil's own does (up to 0.001 for thin airfoils).
          From 6e6 up at Mach 0, it is the chart. A gain from NeuralFoil, as at Mach 0.1 to 0.3, and
          between 3e6 and 6e6 also at Mach 0, where the reference is below Re (up to +0.9% for the
          NACA 64A010), is held under +1% by a cap that rises with it (see `_cap_gain()`); a loss is
          kept as it is.
          So Cl_max falls with Re only where NeuralFoil's ratio falls, by at most the chart times
          that fall. Against a hard minimum of the ratio and 1, values are up to 0.019 higher (NACA
          2412 at Mach 0.3 and Re 1e9), and where the ratio falls from a gain to about 1, Cl_max
          falls with it, by up to 0.013 (NACA 0005 above 1.5e8 at Mach 0.3).

    Returns
    -------
    Vectorizable
        The maximum lift coefficient [-].

    Examples
    --------
    >>> Cl_max_airfoil(asb.Airfoil("sd7037"), Re=2e5)
    >>> Cl_max_airfoil(asb.Airfoil("naca2412"), Re=9e6, method="datcom")  # Measured: 1.68
    """
    _check_Cl_max_method(method)
    # Computed for the n elements of the batch in a row, as its shape (`np.broadcast_shapes()` of the inputs')
    shape = onp.broadcast_shapes(np.shape(Re), np.shape(mach))
    n = int(onp.prod(shape))
    if n == 0:  # An empty batch, in the library of its arrays
        return 0 * Re * mach
    Re, mach = (np.reshape(np.asarray(x) * onp.ones(shape), -1) if shape else np.asarray(x) for x in (Re, mach))
    alphas = _ALPHAS_FOR_CL_MAX
    k = len(alphas)
    # In Kulfan parameters once, as `Airfoil.get_aero_from_neuralfoil()` does it, and not for each of its runs here
    from aerosandbox.geometry.airfoil.kulfan_airfoil import KulfanAirfoil

    kulfan_airfoil, delta_alpha, scale = airfoil, 0.0, 1.0
    if not isinstance(airfoil, KulfanAirfoil):
        normalized = airfoil._normalize_to_kulfan_airfoil()
        kulfan_airfoil = normalized["airfoil"]
        delta_alpha, scale = normalized["rotation_angle_deg"], normalized["scale_factor"]
    # Only the lift is needed: NeuralFoil leaves out the pressures where the Mach number is known to be low
    kulfan_airfoil = copy.copy(kulfan_airfoil)
    kulfan_airfoil._only_forces = True
    parameters = [
        *(kulfan_airfoil.upper_weights[i] for i in range(8)),
        *(kulfan_airfoil.lower_weights[i] for i in range(8)),
        kulfan_airfoil.leading_edge_weight,
        kulfan_airfoil.TE_thickness,
    ]

    def get_Cl_max_from_neuralfoil(Re, mach):
        from aerosandbox.modeling.validity import _asking_for

        def get_CL(alpha):  # For n angles, or k angles for each of the n cases
            m = np.length(alpha) // n
            with _asking_for("the maximum lift of a section (`Cl_max_airfoil()`, along its lift curve)"):
                return kulfan_airfoil.get_aero_from_neuralfoil(
                    alpha_deg=alpha + delta_alpha,
                    Re=np.reshape(np.ones((m, 1)) * np.reshape(Re / scale * np.ones(n), (1, -1)), -1),
                    mach=np.reshape(np.ones((m, 1)) * np.reshape(mach * np.ones(n), (1, -1)), -1),
                )["CL"]

        def get_CLs(angles):  # For a list of arrays of n angles, in one pass
            CLs = np.reshape(get_CL(np.concatenate([np.reshape(a, -1) for a in angles])), (len(angles), n))
            return [CLs[i] for i in range(len(angles))]

        inputs = [*parameters, delta_alpha, scale, Re * np.ones(n), mach * np.ones(n)]
        if np.library_of(inputs) is None:
            get_lift = _get_lift_function(kulfan_airfoil, delta_alpha, Re / scale * onp.ones(n), mach * onp.ones(n))
            return _find_maximum_from_derivatives(get_lift, n)[1]
        if not np.any(np.isnan(np.get_value(np.ones(n) * Re))):
            return _get_Cl_max_from_numbers(kulfan_airfoil, inputs, get_CL)
        CLs = np.reshape(get_CL(np.repeat(alphas, n)), (k, n))
        return _find_maximum_of_lift(get_CLs, [CLs[i] for i in range(k)])[1]

    Cl_max = get_Cl_max_from_neuralfoil(Re, mach)
    if method == "datcom":
        Re_reference = _reference_Re(Re)
        ratio = Cl_max / get_Cl_max_from_neuralfoil(Re_reference, 0)
        Cl_max = _Cl_max_from_charts(airfoil, Re_reference) * _cap_gain(ratio)
    return np.reshape(Cl_max, shape) if shape else np.reshape(Cl_max, -1)[0]


@renamed_arguments
def high_lift_airfoil(
    airfoil: "Airfoil",
    device: _HighLiftDevice,
    *,
    deflection_deg: Vectorizable,
    chord_fraction: Vectorizable,
    chord_extension: Vectorizable = 0.0,
    Re: Vectorizable = 9e6,
) -> dict[str, Vectorizable]:
    """
    Compute what a flap or a slat adds to the lift, drag and moment of an airfoil.

    The methods are those of the USAF Datcom (Finck, 1978), Sections 6.1.1.1 (lift), 6.1.1.3 (maximum
    lift), 6.1.2.1 (moment) and 6.1.7 (drag).

    On average, the increments differ from the measurements that the Datcom lists by 14% in maximum lift,
    and by 5% (slotted flaps) to 11% (plain and split flaps) in lift at zero angle of attack. The
    maximum lift with leading-edge devices is off by about 0.15.

    Parameters
    ----------
    airfoil : Airfoil
        The airfoil without the device.
    device : str
        One of:

        - "plain": a hinged flap, without a gap.
        - "split": a flap on the lower side only.
        - "slotted": a flap behind one slot, which moves aft only a little.
        - "double-slotted": a flap with a vane ahead of it. This assumes that the chord of the vane is
          30% of that of the main flap, and that the vane turns by half of the deflection.
        - "fowler": a slotted flap that moves aft by most of its chord.
        - "leading-edge flap": a hinged nose, without a gap.
        - "slat": a slotted leading edge.
    deflection_deg : Vectorizable
        The deflection of the device [degrees]. Positive turns the trailing edge down, or the leading
        edge down. (This differs from the sign of a `ControlSurface` at the leading edge.) The charts
        end at 60 degrees for flaps (50 for the drag of slotted ones), and at about 40 degrees at the
        leading edge.
    chord_fraction : Vectorizable
        The chord of the device, divided by the airfoil's chord [-]. The charts end at about 0.4 for
        flaps, and at 0.3 at the leading edge.
    chord_extension : Vectorizable
        How much the device makes the chord longer when it is deflected, divided by the airfoil's
        chord [-]. For example, 0.03 to 0.1 for slotted flaps, and up to 0.3 for Fowler flaps. For
        flaps, this changes the lift and the moment at zero angle of attack, but not the maximum lift:
        the charts for that are for flaps that move aft as is usual for their type.
    Re : Vectorizable
        Reynolds number, based on the chord [-]. This matters for the lift of plain flaps only.

    Returns
    -------
    dict[str, Vectorizable]
        The increments, all based on the chord of the airfoil without extension:

        - 'delta_Cl_max' : in the maximum lift coefficient [-]
        - 'delta_Cl_0' : in the lift coefficient at zero angle of attack [-]. It is slightly negative
          for leading-edge devices.
        - 'delta_Cd' : in the profile drag coefficient [-]. For leading-edge devices, there is no
          method, and this is NaN.
        - 'delta_Cm' : in the pitching moment coefficient about the quarter-chord point, at zero angle
          of attack [-]

    Examples
    --------
    >>> flap = high_lift_airfoil(
    >>>     asb.Airfoil("naca23012"), "slotted", deflection_deg=40, chord_fraction=0.25
    >>> )
    >>> flap["delta_Cl_max"]
    """
    _check_device(device)
    # Tensors that keep their precision in these formulas, also in the forward derivatives of `torch.func` (pytorch#207479)
    deflection_deg, chord_fraction = np.adopt(deflection_deg), np.adopt(chord_fraction)
    chord_extension, Re = np.adopt(chord_extension), np.adopt(Re)
    if not np.is_symbolic(chord_fraction) and not np.all(
        (np.array(chord_fraction) > 0) & (np.array(chord_fraction) < 1)
    ):
        raise ValueError(
            f"`chord_fraction` must be between 0 and 1, but it is {chord_fraction}."
        )
    shape = _nose_and_tail(airfoil)
    is_flap = device not in _LEADING_EDGE_DEVICES
    extended_chord = 1 + chord_extension

    if not is_flap:
        hinge = np.arccos(1 - 2 * chord_fraction)
        # The nose sees the same flow as before if the lift rises by this much
        delta_Cl_max = (
            2
            * np.sin(hinge)
            * np.radians(deflection_deg)
            * extended_chord
            * _look_up_curve(
                shape["LE_radius"] / shape["max_thickness"],
                _NOSE_POINTS[device],
                _NOSE[device],
                _BEYOND.get(f"nose {device}", (_level, _level)),
            )
            * _look_up_curve(
                deflection_deg,
                _NOSE_DEFLECTION_POINTS[device],
                _NOSE_DEFLECTION[device],
                _BEYOND.get(f"nose deflection {device}", (_level, _level)),
            )
        )
        return {
            "delta_Cl_max": delta_Cl_max,
            "delta_Cl_0": -2 * (hinge - np.sin(hinge)) * np.radians(deflection_deg),
            "delta_Cd": np.nan * delta_Cl_max,
            "delta_Cm": -np.sin(hinge)
            * (1 - np.cos(hinge))
            / 2
            * np.radians(deflection_deg),
        }

    ### Lift at zero angle of attack
    if device == "plain":
        lift_slope_ratio = _look_up(
            _LIFT_SLOPE_POINTS, _LIFT_SLOPE, np.log10(Re), shape["TE_slope"], beyond=_BEYOND["lift slope"]
        )
        delta_Cl_0 = (
            _lift_of_thin_airfoil(chord_fraction)
            # The effect of thickness; this fits the curves of Figure 6.1.1.1-39a within 1%
            * (1 + 1.9 * chord_fraction**0.75 * shape["max_thickness"])
            * _look_up(
                _PLAIN_FLAP_POINTS, _PLAIN_FLAP, lift_slope_ratio, chord_fraction
            )
            * _look_up(
                _PLAIN_FLAP_LARGE_POINTS,
                _PLAIN_FLAP_LARGE,
                chord_fraction,
                deflection_deg,
                beyond=_BEYOND["plain flap large"],
            )
            * np.radians(deflection_deg)
        )
    elif device == "split":
        delta_Cl_0 = (
            2
            * np.pi
            * _look_up(
                _SPLIT_FLAP_POINTS, _SPLIT_FLAP, chord_fraction, deflection_deg, beyond=_BEYOND["split flap"]
            )
            * np.radians(deflection_deg)
        )
    else:

        def lift_of_slotted_flap(chord_fraction, deflection_deg):
            return (
                _lift_of_thin_airfoil(chord_fraction)
                * _look_up(
                    _SLOTTED_FLAP_POINTS,
                    _SLOTTED_FLAP,
                    chord_fraction,
                    deflection_deg + shape["TE_angle_upper"],
                    beyond=_BEYOND["slotted flap"],
                )
                * np.radians(deflection_deg)
            )

        if device == "double-slotted":
            # The vane and the main flap overlap a little
            vane, main = 0.24 * chord_fraction, 0.8 * chord_fraction
            delta_Cl_0 = (
                lift_of_slotted_flap(vane, deflection_deg / 2) * (1 + vane)
                + lift_of_slotted_flap(main, deflection_deg) * extended_chord
            )
        else:
            delta_Cl_0 = lift_of_slotted_flap(chord_fraction, deflection_deg)
            delta_Cl_0 = delta_Cl_0 * extended_chord

    ### Maximum lift
    if device in ("fowler", "double-slotted"):
        effect_of_chord = chord_fraction / 0.25
    else:
        effect_of_chord = _look_up_curve(
            chord_fraction, _FLAP_CHORD_POINTS, _FLAP_CHORD
        )

    base = {"split": "plain", "double-slotted": "fowler"}.get(device, device)
    delta_Cl_max = (
        effect_of_chord
        * _look_up_curve(shape["max_thickness"], _THICKNESSES, _FLAP_BASE[base])
        * _look_up_curve(
            deflection_deg,
            _DEFLECTIONS,
            _FLAP_DEFLECTION["plain" if device == "split" else device],
        )
    )
    if device in _REFERENCE_DEFLECTIONS:
        delta_Cl_max = delta_Cl_max * _look_up_curve(
            deflection_deg / _REFERENCE_DEFLECTIONS[device],
            _FLAP_MOTION_POINTS,
            _FLAP_MOTION["slotted" if device == "fowler" else device],
        )

    ### Drag and moment
    has_slot = device in ("slotted", "double-slotted", "fowler")
    delta_Cd = (
        _look_up(
            _SLOTTED_FLAP_DRAG_POINTS,
            _SLOTTED_FLAP_DRAG,
            deflection_deg,
            chord_fraction,
            beyond=_BEYOND["slotted flap drag"],
        )
        if has_slot
        else _look_up(
            _PLAIN_FLAP_DRAG_POINTS,
            _PLAIN_FLAP_DRAG,
            deflection_deg,
            chord_fraction,
            beyond=_BEYOND["plain flap drag"],
        )
    )

    # Figure 6.1.2.1-35a: the added lift acts here, as a fraction of the extended chord
    x_added_lift = 0.44 if has_slot else 0.5 - 0.25 * chord_fraction

    return {
        "delta_Cl_max": delta_Cl_max,
        "delta_Cl_0": delta_Cl_0,
        "delta_Cd": delta_Cd,
        "delta_Cm": delta_Cl_0 * (0.25 - x_added_lift * extended_chord),
    }


def high_lift_wing(
    wing: "Wing",
    op_point: "OperatingPoint",
    devices: dict[str, _HighLiftDevice] | None = None,
    chord_extensions: dict[str, Vectorizable] | None = None,
    Cl_max_method: _ClMaxMethod = "neuralfoil",
) -> dict[str, Vectorizable]:
    """
    Compute the maximum lift of a wing, with its flaps and slats as they are deflected now, and what
    these add to its lift, drag and moment.

    Without flaps, the wing reaches its maximum lift at the angle of attack where the first of its
    sections does (the critical-section method). The lift of each section is from
    `VortexLatticeMethod`, and its maximum is from `Cl_max_airfoil()`, times the cosine of the sweep.
    For the seven wings of NACA TN 1270, which have NACA airfoils, this is 7 to 14% below the
    measurements (taken as straight from the root to the "construction tip" of the report, which does not say how the
    sections in between were made) with `Cl_max_method="datcom"`, because a wing can still gain some lift after its first
    section has stalled, and 5 to 25% above with "neuralfoil". A wing can gain much more lift if it, or
    only its tip, is strongly swept: then, this is where the wing tip begins to stall.

    All of this is for the wing's projection on the x-y plane, without its winglets: dihedral lowers the
    maximum lift by the cosine of its angle, and winglets add area to `wing.area()`, but no lift.
    Winglets are the sections at the tip that are steeper than 45 degrees. Span and sweep can be
    optimization variables, but the dihedral angle of the last section must be a fixed number.

    The effects of flaps and slats are added to this, by the USAF Datcom (Finck, 1978), Sections
    6.1.4.1 and 6.1.4.3, from those on the airfoils (see `high_lift_airfoil()`). For four light
    airplanes with NACA airfoils in a full-scale wind tunnel (NASA TN D-4983, D-5857, D-6238 and D-7149),
    with flaps up and down, the RMS error of the maximum lift is 13% with "datcom" (at worst, -22%), and
    18% with "neuralfoil" (at worst, 28%).

    Fuselage, nacelles, propeller slipstream and the balancing load of the tail are not included. The
    increments of flaps and slats are added up, as if they did not affect each other.

    Parameters
    ----------
    wing : Wing
        The wing: with `symmetric=True`, and cross-sections from the root to the tip, towards positive
        y. Its control surfaces give the place, the chord and the deflection of the flaps and slats, the
        latter about their hinge line. A drooped slat or nose has a negative deflection. Control
        surfaces with `symmetric=False`, such as ailerons, are ignored.
    op_point : OperatingPoint
        Gives the airspeed and the atmosphere, for the Reynolds and Mach numbers. Its angles and rates
        are ignored. A batch of operating points gives each result in the shape of the batch.
    devices : dict[str, str] | None
        The type of each flap and slat, by the name of its `ControlSurface`: for example,
        `{"Flap": "slotted", "Slat": "slat"}`. See `high_lift_airfoil()` for the types. Those not given
        are "plain" at the trailing edge, and "leading-edge flap" at the leading edge.
    chord_extensions : dict[str, Vectorizable] | None
        How much each one makes the chord longer, as a fraction of the wing's chord, by name. The
        default is 0. For example, `{"Flap": 0.2}`. For flaps, this does not change the maximum lift; see
        `high_lift_airfoil()`.
    Cl_max_method : str
        Where the maximum lift of the airfoils without flaps comes from: "neuralfoil" or "datcom". Use
        "datcom" for NACA airfoils at Reynolds numbers above about 5e5. See `Cl_max_airfoil()`.

    Returns
    -------
    dict[str, Vectorizable]
        All coefficients are based on `wing.area()` and `wing.mean_aerodynamic_chord()`:

        - 'CL_max' : the maximum lift coefficient [-]
        - 'CL_max_clean' : the same without flaps and slats [-]
        - 'delta_CL_max' : the difference [-]
        - 'delta_CL_0' : the lift coefficient that flaps and slats add at zero angle of attack [-].
          Relative to the lift that they add to the airfoil, this is mostly within 10% of
          `VortexLatticeMethod`, but up to about 20% too high for inboard flaps on wings with forward
          sweep, or with an aspect ratio above 10.
        - 'delta_CD' : the profile drag coefficient that flaps add [-]. That of slats is not included,
          and the induced drag changes too.
        - 'delta_CM' : the pitching moment coefficient that they add at zero angle of attack [-], about
          `wing.aerodynamic_center()`. Compared with `VortexLatticeMethod`, the added lift
          acts within about 5% of the mean chord of the right place for inboard flaps on wings with little
          sweep, but 10 to 25% too far aft for outboard flaps, for full-span flaps on swept wings, and at
          low aspect ratios. With 45 degrees of sweep, inboard flaps are up to 15% off.
        - 'y_stall' : the y-location where the wing without flaps stalls first [m]

    Examples
    --------
    >>> airfoil = asb.Airfoil("naca2415")
    >>> flap = asb.ControlSurface(name="Flap", hinge_point=0.7, deflection_deg=35)
    >>> wing = asb.Wing(
    >>>     symmetric=True,
    >>>     xsecs=[
    >>>         asb.WingXSec([0, 0, 0], 1.6, airfoil=airfoil, control_surfaces=[flap]),
    >>>         asb.WingXSec([0, 3, 0], 1.6, airfoil=airfoil),  # The flap ends here
    >>>         asb.WingXSec([0.1, 5, 0], 1.2, airfoil=airfoil),
    >>>     ],
    >>> )
    >>> landing = high_lift_wing(wing, asb.OperatingPoint(velocity=30), devices={"Flap": "slotted"})
    >>> landing["CL_max"]
    """
    import aerosandbox as asb

    devices = devices or {}
    chord_extensions = chord_extensions or {}
    unknown = {*devices, *chord_extensions} - set(wing.get_control_surface_names())
    if unknown:
        raise ValueError(
            f"The wing has no control surfaces named {sorted(unknown)}. "
            f"It has {wing.get_control_surface_names()}."
        )
    for device in devices.values():
        _check_device(device)
    _check_Cl_max_method(Cl_max_method)

    shape = op_point._batch_shape()
    if shape:  # A batch of operating points: one at a time, with the results of each along the batch's axes
        from aerosandbox.common import _stack, _unflatten

        n = int(onp.prod(shape))
        flat = op_point._map_inputs(lambda x: np.reshape(np.broadcast_to(x, shape), n))
        each = [high_lift_wing(wing, flat[i], devices, chord_extensions, Cl_max_method) for i in range(n)]
        return _unflatten(_stack(each), n, shape)

    flat_wing = _flatten(wing)
    area = flat_wing.area()
    chord = flat_wing.mean_aerodynamic_chord()

    ### Find the angle of attack where the first section stalls. The lift of each is almost linear in this angle.
    alphas = np.array([5.0, 15.0])
    vlm = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            wings=[flat_wing], s_ref=area, c_ref=chord, b_ref=flat_wing.span()
        ),
        op_point=asb.OperatingPoint(
            atmosphere=op_point.atmosphere, velocity=op_point.velocity, alpha_deg=alphas
        ),
        spanwise_resolution=int(np.ceil(24 / (len(flat_wing.xsecs) - 1))),
        chordwise_resolution=4,
    )
    CLs = vlm.run()["CL"]
    loads = vlm.get_spanwise_loads()
    strips = range(*vlm._strips[0, "right"])
    margins = vlm._average_over_half_a_chord(
        vlm._compute_CL_max(strips, Cl_max_method)[0] - np.transpose(loads["CL"]),
        vlm._describe_strips(strips),
        symmetric=True,
    )

    margin_slopes = (margins[:, 1] - margins[:, 0]) / (alphas[1] - alphas[0])
    if not np.is_symbolic(margin_slopes) and np.any(margin_slopes >= 0):
        raise ValueError(
            "Some sections of this wing lose lift as the angle of attack rises, so there is no way to tell where the "
            "wing stalls first."
        )
    stall_alphas = alphas[0] - margins[:, 0] / margin_slopes
    # Smooth the change from one critical section to the next, over this angle [degrees]
    softness = 0.03
    first_stall_alpha = np.min(stall_alphas)
    weights = np.exp((first_stall_alpha - stall_alphas) / softness)
    stall_alpha = first_stall_alpha - softness * np.log(np.sum(weights))
    CL_slope = (CLs[1] - CLs[0]) / (alphas[1] - alphas[0])  # [1/degrees]
    CL_max_clean = CLs[0] + CL_slope * (stall_alpha - alphas[0])

    ### Add the flaps and slats
    def get_cos_sweep(a, b, x_over_c):
        """Get the cosine of the sweep of a line between two cross-sections, at a fraction of the chord."""
        dx, dy = [b.xyz_le[i] - a.xyz_le[i] for i in (0, 1)]
        dx = dx + x_over_c * (b.chord - a.chord)
        return dy / np.sqrt(dy**2 + dx**2)

    delta_CL_max = delta_CL_0 = delta_CD = delta_CM = 0
    areas = flat_wing.area(per_section=True)
    aerodynamic_centers = flat_wing.aerodynamic_center(per_section=True)
    x_aerodynamic_center = flat_wing.aerodynamic_center()[0]
    taper_ratio = flat_wing.taper_ratio()
    semispan = flat_wing.xsecs[-1].xyz_le[1]
    for i, (a, b) in enumerate(zip(flat_wing.xsecs[:-1], flat_wing.xsecs[1:])):
        if not flat_wing._section_has_span(i):  # A step in chord
            continue
        area_ratio = areas[i] / sum(areas)
        section_chord = (a.chord + b.chord) / 2

        for surf in wing.xsecs[i].control_surfaces:
            if not surf.symmetric:
                continue

            device = devices.get(
                surf.name, "plain" if surf.trailing_edge else "leading-edge flap"
            )
            if surf.trailing_edge == (device in _LEADING_EDGE_DEVICES):
                raise ValueError(
                    f"The device {device!r} does not fit the control surface {surf.name!r}, whose "
                    f"`trailing_edge` is {surf.trailing_edge}."
                )

            chord_fraction = (
                1 - surf.hinge_point if surf.trailing_edge else surf.hinge_point
            )
            # The Datcom takes angles parallel to the plane of symmetry, not perpendicular to the hinge line
            deflection = np.arctan2d(
                np.sind(surf.deflection_deg) * get_cos_sweep(a, b, surf.hinge_point),
                np.cosd(surf.deflection_deg),
            )
            section = high_lift_airfoil(
                a.airfoil,
                device,
                deflection_deg=deflection if surf.trailing_edge else -deflection,
                chord_fraction=chord_fraction,
                chord_extension=chord_extensions.get(surf.name, 0.0),
                Re=op_point.reynolds(section_chord),
            )

            # Equation 6.1.4.3-a, and Figure 6.1.4.3-10. The Datcom uses it for flaps only; its formula for slats has
            # neither the airfoil nor the deflection in it.
            cos_sweep = get_cos_sweep(a, b, 0.25)
            sweep_factor = (1 - 0.08 * cos_sweep**2) * cos_sweep**0.75
            delta_CL_max = delta_CL_max + (
                section["delta_Cl_max"] * area_ratio * sweep_factor
            )

            # Equation 6.1.4.1-a
            inner, outer = (
                _look_up(_FLAP_SPAN_POINTS, _FLAP_SPAN, taper_ratio, y / semispan)
                for y in (a.xyz_le[1], b.xyz_le[1])
            )
            section_CL_0 = (
                section["delta_Cl_0"]
                * np.degrees(CL_slope)
                / (2 * np.pi)
                * (outer - inner)
            )
            if surf.trailing_edge:
                section_CL_0 = section_CL_0 * _look_up(
                    _ASPECT_RATIO_POINTS,
                    _ASPECT_RATIO,
                    -_lift_of_thin_airfoil(chord_fraction) / (2 * np.pi),
                    flat_wing.aspect_ratio(),
                    beyond=_BEYOND["aspect ratio"],
                )
                delta_CD = delta_CD + section["delta_Cd"] * area_ratio
            delta_CL_0 = delta_CL_0 + section_CL_0
            delta_CM = (
                delta_CM
                + (
                    section["delta_Cm"] * area_ratio * section_chord
                    - section_CL_0 * (aerodynamic_centers[i][0] - x_aerodynamic_center)
                )
                / chord
            )

    ### Refer everything to the whole wing
    area_ratio = area / wing.area()
    # The whole wing's aerodynamic center can be further aft, because of winglets
    delta_CM = (
        delta_CM * chord
        + delta_CL_0 * (wing.aerodynamic_center()[0] - x_aerodynamic_center)
    ) / wing.mean_aerodynamic_chord()
    CL_max_clean, delta_CL_max, delta_CL_0, delta_CD, delta_CM = (
        coefficient * area_ratio
        for coefficient in (
            CL_max_clean,
            delta_CL_max,
            delta_CL_0,
            delta_CD,
            delta_CM,
        )
    )

    return {
        "CL_max": CL_max_clean + delta_CL_max,
        "CL_max_clean": CL_max_clean,
        "delta_CL_max": delta_CL_max,
        "delta_CL_0": delta_CL_0,
        "delta_CD": delta_CD,
        "delta_CM": delta_CM,
        "y_stall": np.sum(weights * loads["y"]) / np.sum(weights),
    }


__getattr__ = module_getattr(globals(), {"HighLiftDevice": f"{__name__}._HighLiftDevice"})
