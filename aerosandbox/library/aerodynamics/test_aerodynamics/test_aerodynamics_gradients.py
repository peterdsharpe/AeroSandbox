"""
The formulas of `aerosandbox.library.aerodynamics` with optimization variables: the values are the same as with NumPy,
and the gradients agree with finite differences.
"""

import inspect

import casadi as cas
import numpy as onp
import pytest

from aerosandbox.library.aerodynamics import (
    components,
    inviscid,
    normal_shock_relations,
    transonic,
    unsteady,
    viscous,
)


def by_position(function):
    """Take all arguments by position, also those in degrees, which the function takes by name only."""
    names = list(inspect.signature(function).parameters)

    def f(*args):
        return function(**dict(zip(names, args)))

    f.__name__ = function.__name__
    return f


# Each at points in different regimes. Drag at zero lift, Mach 1, and the ground matter most, because optimizers go there.
cases = [
    (viscous.Cd_cylinder, [(1e3, 0.1), (4e5, 0.55), (1e6, 1.0)]),
    (viscous.Cf_flat_plate, [(1e5,), (1e8,)]),
    (viscous.fuselage_upsweep_drag_area, [(0.2, 10.0), (0.0, 10.0)]),
    (inviscid.induced_drag, [(1e4, 10.0, 500.0, 0.9), (0.0, 10.0, 500.0, 0.9)]),
    (
        by_position(inviscid.oswalds_efficiency),
        [(0.4, 9.0, 5.0, 0.1), (0.4, 9.0, 30.0, 0.1)],
    ),
    (by_position(inviscid.optimal_taper_ratio), [(20.0,), (-20.0,), (-1e6,), (1e6,)]),
    (by_position(inviscid.CL_over_Cl), [(8.0, 0.3, 20.0), (8.0, 1.0, 20.0)]),
    (inviscid.induced_drag_ratio_from_ground_effect, [(0.0,), (0.2,), (3.0,)]),
    (transonic.sears_haack_drag, [(0.5, 10.0)]),
    (transonic.sears_haack_drag_from_volume, [(5.0, 10.0)]),
    (
        by_position(transonic.mach_crit_Korn),
        [(0.5, 0.12, 25.0, 0.95), (0.0, 0.12, 25.0, 0.95)],
    ),
    (
        by_position(transonic.Cd_wave_Korn),
        [(0.5, 0.12, 0.6, 20.0), (0.5, 0.12, 0.8, 20.0)],
    ),
    (
        transonic.approximate_CD_wave,
        [(mach, 0.7, 0.02) for mach in (0.6, 0.75, 0.95, 1.1, 1.3)],
    ),
    (components.CDA_control_linkage, [(3e4, 0.055)]),
    (components.CDA_control_surface_gaps, [(0.5, 2.0, 0.12)]),
    (components.CDA_protruding_bolt_or_rivet, [(0.005,)]),
    (components.CDA_perpendicular_sheet_metal_joint, [(2.0, 0.001)]),
    (normal_shock_relations.mach_number_after_normal_shock, [(2.0, 1.4)]),
    (normal_shock_relations.pressure_ratio_across_normal_shock, [(2.0, 1.4)]),
    (normal_shock_relations.density_ratio_across_normal_shock, [(2.0, 1.4)]),
    (normal_shock_relations.temperature_ratio_across_normal_shock, [(2.0, 1.4)]),
    (normal_shock_relations.total_pressure_ratio_across_normal_shock, [(2.0, 1.4)]),
    (unsteady.wagners_function, [(3.0,), (-3.0,), (-1e4,)]),
    (unsteady.kussners_function, [(3.0,), (-3.0,), (-1e4,)]),
    (by_position(unsteady.indicial_pitch_response), [(3.0, 5.0)]),
    (by_position(unsteady.indicial_gust_response), [(3.0, 1.0, 10.0, 5.0)]),
]


@pytest.mark.parametrize(
    "function, points", cases, ids=[function.__name__ for function, _ in cases]
)
def test_gradient(function, points):
    x = cas.MX.sym("x", len(points[0]))
    y = function(*[x[i] for i in range(len(points[0]))])
    get_value_and_gradient = cas.Function("f", [x], [y, cas.gradient(y, x)])

    for point in points:
        value, gradient = get_value_and_gradient(point)
        assert float(value) == pytest.approx(function(*point), rel=1e-9, abs=1e-12)

        for i, x_i in enumerate(point):
            step = onp.zeros(len(point))
            step[i] = 1e-5 * max(abs(x_i), 0.01)
            higher, lower = [function(*(point + s)) for s in (step, -step)]
            assert float(gradient[i]) == pytest.approx(
                (higher - lower) / (2 * step[i]),
                rel=1e-4,
                abs=1e-6 * abs(float(value)) + 1e-9,
            )
