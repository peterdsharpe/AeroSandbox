import aerosandbox as asb
import aerosandbox.numpy as np
import pytest

from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure


def test_construct_with_default_zero_load():
    """
    Regression test: with the default (zero) distributed force, the variable-scaling
    heuristic used to evaluate to 0, which made Opti.variable() raise
    `ValueError: The 'scale' argument must be a positive number.`
    """
    opti = asb.Opti()
    beam = TubeSparBendingStructure(
        opti=opti,
        length=10,
        diameter_function=0.1,
        wall_thickness_function=1e-3,
    )
    sol = opti.solve(verbose=False)
    beam = sol(beam)

    assert beam.u == pytest.approx(0, abs=1e-6)  # No load -> no deflection


def test_construct_and_solve_with_net_downward_load():
    """
    Regression test: a net-downward (negative) distributed force used to produce a
    negative variable scale, which made Opti.variable() raise ValueError.

    Also checks the solution against the analytic tip deflection of a uniformly-loaded
    cantilever beam, u_tip = q * L^4 / (8 * E * I).
    """
    length = 10
    diameter = 0.1
    wall_thickness = 1e-3
    elastic_modulus = 175e9
    q = -100.0  # Uniform distributed load [N/m], pointing down

    opti = asb.Opti()
    beam = TubeSparBendingStructure(
        opti=opti,
        length=length,
        diameter_function=diameter,
        wall_thickness_function=wall_thickness,
        bending_distributed_force_function=q,
        points_per_point_load=50,
    )
    sol = opti.solve(verbose=False)
    beam = sol(beam)

    moment_of_inertia = np.pi / 8 * diameter**3 * wall_thickness  # Thin-walled tube
    u_tip_analytic = q * length**4 / (8 * elastic_modulus * moment_of_inertia)

    assert beam.u[-1] == pytest.approx(u_tip_analytic, rel=0.01)


def test_solve_with_uniform_upward_load():
    """
    Checks the solution against the analytic tip deflection of a uniformly-loaded
    cantilever beam, u_tip = q * L^4 / (8 * E * I).
    """
    length = 17
    diameter = 0.12
    wall_thickness = 2e-3
    elastic_modulus = 228e9
    q = 150.0  # Uniform distributed load [N/m], pointing up

    opti = asb.Opti()
    beam = TubeSparBendingStructure(
        opti=opti,
        length=length,
        diameter_function=diameter,
        wall_thickness_function=wall_thickness,
        elastic_modulus_function=elastic_modulus,
        bending_distributed_force_function=q,
        points_per_point_load=50,
    )
    sol = opti.solve(verbose=False)
    beam = sol(beam)

    moment_of_inertia = np.pi / 8 * diameter**3 * wall_thickness  # Thin-walled tube
    u_tip_analytic = q * length**4 / (8 * elastic_modulus * moment_of_inertia)

    assert beam.u[-1] == pytest.approx(u_tip_analytic, rel=0.01)


def test_integrate_discrete_intervals_equivalent_to_legacy_trapz():
    """
    TubeSparBendingStructure historically integrated with `asb.numpy.trapz(f) * dy`
    (pending deprecation) and now uses `integrate_discrete_intervals`. This checks
    that the two formulations are numerically identical (bitwise), under both the
    NumPy backend and the CasADi backend.
    """
    import warnings
    import casadi as cas
    import numpy as onp
    from aerosandbox.numpy.integrate_discrete import integrate_discrete_intervals

    rng = onp.random.default_rng(0)
    f = rng.normal(size=50)
    y = onp.sort(rng.uniform(0, 10, size=50))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)

        ### NumPy backend
        legacy = np.trapz(f) * np.diff(y)
        new = integrate_discrete_intervals(f, x=y, method="trapezoidal")
        new_no_dx = integrate_discrete_intervals(
            f, multiply_by_dx=False, method="trapezoidal"
        ) * np.diff(y)
        assert onp.array_equal(legacy, new)
        assert onp.array_equal(legacy, new_no_dx)

        ### CasADi backend
        f_cas = cas.MX(cas.DM(f))
        legacy_cas = onp.array(cas.evalf(np.trapz(f_cas) * np.diff(y))).flatten()
        new_cas = onp.array(
            cas.evalf(integrate_discrete_intervals(f_cas, x=y, method="trapezoidal"))
        ).flatten()
        assert onp.array_equal(legacy_cas, new_cas)
        assert onp.array_equal(legacy, new_cas)


def test_volume_and_total_force_match_legacy_trapz_formulation():
    """
    Checks TubeSparBendingStructure.volume() and .total_force() (post-migration to
    integrate_discrete_intervals) against manual trapezoidal integration, for both
    the thin-tube and thick-tube formulations, and against analytic values.
    """
    import numpy as onp

    length = 10
    diameter = 0.1
    wall_thickness = 5e-3
    q = 100.0

    for assume_thin_tube in [True, False]:
        opti = asb.Opti()
        beam = TubeSparBendingStructure(
            opti=opti,
            length=length,
            diameter_function=diameter,
            wall_thickness_function=wall_thickness,
            bending_distributed_force_function=q,
            assume_thin_tube=assume_thin_tube,
        )
        sol = opti.solve(verbose=False)
        beam = sol(beam)

        ### Manual trapezoidal integration (the legacy `trapz(f) * dy` formulation)
        def manual_integral(f):
            return onp.sum((f[1:] + f[:-1]) / 2 * onp.diff(beam.y))

        if assume_thin_tube:
            section_area = onp.pi * beam.diameter * beam.wall_thickness
            section_area_analytic = onp.pi * diameter * wall_thickness
        else:
            section_area = (
                onp.pi
                / 4
                * (
                    (beam.diameter + beam.wall_thickness) ** 2
                    - (beam.diameter - beam.wall_thickness) ** 2
                )
            )
            section_area_analytic = (
                onp.pi
                / 4
                * ((diameter + wall_thickness) ** 2 - (diameter - wall_thickness) ** 2)
            )

        assert beam.volume() == pytest.approx(manual_integral(section_area), rel=1e-12)
        assert beam.volume() == pytest.approx(section_area_analytic * length, rel=1e-12)

        assert beam.total_force() == pytest.approx(
            manual_integral(beam.distributed_force), rel=1e-12
        )
        assert beam.total_force() == pytest.approx(q * length, rel=1e-12)


EI = 175e9 * np.pi / 8 * 0.1**3 * 1e-3  # Of the thin-walled tube below


def make_beam(opti, **kwargs):
    return TubeSparBendingStructure(
        opti=opti,
        **{
            "length": 10,
            "diameter_function": 0.1,
            "wall_thickness_function": 1e-3,
            "points_per_point_load": 100,
            **kwargs,
        },
    )


@pytest.mark.parametrize("uniform", [True, False])
def test_load_as_optimization_variable(uniform):
    """
    The largest load for 1 m of tip deflection. For a uniform load, this is q = 8 * E * I * u / L^4.
    For the load q * (1 - y / L), it is q = 30 * E * I * u / L^4.
    (Gere & Goodno, "Mechanics of Materials", 9th ed., Table H-1, cases 1 and 8.)
    """
    opti = asb.Opti()
    q = opti.variable(init_guess=100, lower_bound=0)
    beam = make_beam(
        opti,
        bending_distributed_force_function=(
            q if uniform else lambda y: q * (1 - y / 10)
        ),
    )
    opti.subject_to(beam.u[-1] <= 1)
    opti.maximize(q / 100)
    sol = opti.solve(verbose=False)
    assert sol(q) == pytest.approx((8 if uniform else 30) * EI / 10**4, rel=1e-3)


def test_length_as_optimization_variable():
    """The longest spar with 1 m of tip deflection: L = (8 * E * I * u / q)^(1/4)."""
    opti = asb.Opti()
    length = opti.variable(init_guess=5, lower_bound=1)
    beam = make_beam(opti, length=length, bending_distributed_force_function=100)
    opti.subject_to(beam.u[-1] <= 1)
    opti.maximize(length)
    sol = opti.solve(verbose=False)
    assert sol(length) == pytest.approx((8 * EI / 100) ** 0.25, rel=1e-3)


def test_sizing_with_elliptical_load():
    """As in the sizing of an airplane: the longest spar that carries 1000 N, with elliptical lift."""
    opti = asb.Opti()
    length = opti.variable(init_guess=5, lower_bound=1)
    beam = make_beam(
        opti,
        length=length,
        bending_distributed_force_function=lambda y: (
            1000 / length * 4 / np.pi * (1 - (y / length) ** 2 + 1e-6) ** 0.5
        ),
    )
    opti.subject_to(beam.stress_axial / 300e6 <= 1)
    opti.maximize(length)
    beam = opti.solve(verbose=False)(beam)
    # The lift acts at 4 / (3 * pi) of the length.
    max_moment = 300e6 * (EI / 175e9) / ((0.1 + 1e-3) / 2)
    assert beam.length == pytest.approx(max_moment / 1000 / (4 / (3 * np.pi)), rel=5e-3)


def test_elastic_modulus_as_optimization_variable():
    """The softest material with 1 m of tip deflection: E = q * L^4 / (8 * I * u)."""
    opti = asb.Opti()
    E = opti.variable(init_guess=70e9, lower_bound=1e9)
    beam = make_beam(
        opti, elastic_modulus_function=E, bending_distributed_force_function=100
    )
    opti.subject_to(beam.u[-1] <= 1)
    opti.minimize(E / 1e9)
    sol = opti.solve(verbose=False)
    assert sol(E) == pytest.approx(100 * 10**4 / (8 * EI / 175e9), rel=1e-3)


@pytest.mark.parametrize(
    "length, load, max_stress, min_thickness",
    [
        (17, 57.7, 500e6, 1e-3),  # A solar airplane
        (0.6, 60, 500e6, 5e-4),  # A small UAV
        (5, 300, 300e6, 1e-3),
    ],
)
def test_free_diameter_and_thickness(length, load, max_stress, min_thickness):
    """
    The solver used to give up on the small UAV, unless one gave a good `EI_guess`, since the first
    guess for the diameter was 1 m for a spar of any size.

    At the optimum, the wall is as thin as allowed. If the stress alone sizes the spar, its diameter
    follows from M = max_stress * I / ((D + t) / 2) at each point.
    """
    opti = asb.Opti()
    beam = make_beam(
        opti,
        length=length,
        diameter_function=None,
        wall_thickness_function=None,
        bending_distributed_force_function=load,
        points_per_point_load=40,
    )
    opti.subject_to(
        [
            beam.stress_axial / max_stress <= 1,
            beam.wall_thickness >= min_thickness,
            beam.diameter >= length / 500,
        ]
    )
    opti.minimize(beam.volume() / (length**2 / 30 * min_thickness))
    beam = opti.solve(verbose=False)(beam)

    moment = load * length**2 / 2  # At the root
    D = beam.diameter[0]
    I_required = moment * (D + min_thickness) / 2 / max_stress
    assert beam.wall_thickness[0] == pytest.approx(min_thickness, rel=1e-3)
    assert np.pi / 8 * D**3 * min_thickness == pytest.approx(I_required, rel=5e-3)


@pytest.mark.parametrize("tapered", [False, True])
def test_size_of_diameter_variable(tapered):
    """
    Spars of 0.3 to 30 m, sized by stress. Those under 1 m often failed to solve, since the scale of
    the variables assumed a diameter of 1 m whenever the diameter was not a number.

    At the root, stress = M * (D + t) / 2 / (pi / 8 * D^3 * t), with M = q * L^2 / 2 and t = D / 40.
    """
    for length, load in [(0.3, 5), (0.5, 100), (0.8, 2), (3, 50), (30, 300)]:
        opti = asb.Opti()
        D = opti.variable(init_guess=length / 30, lower_bound=length / 500)

        def diameter(y, D=D, length=length):
            return D * (1 - 0.3 * y / length)

        beam = make_beam(
            opti,
            length=length,
            diameter_function=diameter if tapered else D,
            wall_thickness_function=(lambda y: diameter(y) / 40) if tapered else D / 40,
            bending_distributed_force_function=load,
            points_per_point_load=40,
        )
        opti.subject_to(beam.stress_axial / 300e6 <= 1)
        opti.minimize(D / length * 30)
        D = opti.solve(verbose=False)(D)

        expected = (
            load * length**2 / 2 * (1 + 1 / 40) / 2 / (np.pi / 8 / 40) / 300e6
        ) ** (1 / 3)
        assert D == pytest.approx(expected, rel=1e-3)


def test_load_as_parameter():
    opti = asb.Opti()
    q = opti.parameter(100)
    beam = make_beam(opti, bending_distributed_force_function=q)
    sol = opti.solve(verbose=False)
    assert sol(beam.u[-1]) == pytest.approx(100 * 10**4 / (8 * EI), rel=1e-3)


def test_load_with_zero_net_force():
    """
    The scale of the variables used to come from the net force, so this load ended in
    "Maximum_Iterations_Exceeded". For q = q0 * sin(2 * pi * y / L), integrating four times gives
    u(L) = -q0 * L^4 / (E * I) * (1 / (6 * pi) + 1 / (8 * pi^3)).
    """
    opti = asb.Opti()
    beam = make_beam(
        opti,
        bending_distributed_force_function=lambda y: 100 * np.sin(2 * np.pi * y / 10),
    )
    sol = opti.solve(verbose=False)
    expected = -100 * 10**4 / EI * (1 / (6 * np.pi) + 1 / (8 * np.pi**3))
    assert sol(beam.u[-1]) == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("y_point", [10, 4.0404, 7.3])
def test_point_load(y_point):
    """
    For a force P at y = a, the tip deflection is P * a^2 * (3 * L - a) / (6 * E * I), and the bending
    moment at the root is P * a (Gere & Goodno, Table H-1, cases 4 and 5). The locations are
    at the tip, at a node, and between two nodes.
    """
    opti = asb.Opti()
    beam = make_beam(opti, bending_point_forces={y_point: -50})
    beam = opti.solve(verbose=False)(beam)

    expected = -50 * y_point**2 * (30 - y_point) / (6 * EI)
    assert beam.u[-1] == pytest.approx(expected, rel=1e-3)
    assert abs(beam.bending_moment[0]) == pytest.approx(50 * y_point, rel=1e-6)
    assert abs(beam.shear_force[0]) == pytest.approx(50, rel=1e-6)
    assert beam.shear_force[-1] == pytest.approx(0, abs=1e-6)
    assert beam.total_force() == pytest.approx(-50, rel=1e-6)


def test_point_loads_and_distributed_load_add_up():
    def tip_deflection(**loads):
        opti = asb.Opti()
        beam = make_beam(opti, **loads)
        return opti.solve(verbose=False)(beam.u[-1])

    points = {2.5: -200, 7: 30}
    assert tip_deflection(
        bending_distributed_force_function=20, bending_point_forces=points
    ) == pytest.approx(
        tip_deflection(bending_distributed_force_function=20)
        + sum(tip_deflection(bending_point_forces={k: v}) for k, v in points.items()),
        rel=1e-6,
    )


def test_point_load_and_its_location_as_optimization_variables():
    """
    A weight of 200 N at y = a offloads a spar with an upward load of 40 N/m. The bending moment at the
    root, 2000 - 200 * a, is 800 N*m at a = 6 m. Then, the smallest weight at y = 8 m
    that brings the moment down to 400 N*m is 50 N.
    """
    opti = asb.Opti()
    location = opti.variable(init_guess=2, lower_bound=0, upper_bound=10)
    weight = opti.variable(init_guess=10, lower_bound=0)
    beam = make_beam(
        opti,
        bending_distributed_force_function=40,
        bending_point_forces={location: -200, 8: -weight},
    )
    opti.subject_to([beam.bending_moment[0] ** 2 / 400**2 <= 1, location <= 6])
    opti.minimize(weight / 10 - location / 1000)
    sol = opti.solve(verbose=False)
    assert sol(location) == pytest.approx(6, rel=1e-3)
    assert sol(weight) == pytest.approx(50, rel=1e-3)
    assert sol(beam).total_force() == pytest.approx(400 - 200 - 50, rel=1e-3)


def test_point_load_beyond_the_tip_raises():
    with pytest.raises(ValueError, match="not on the spar"):
        make_beam(asb.Opti(), bending_point_forces={12: 100})


def test_draw_with_point_loads():
    import matplotlib.pyplot as plt

    opti = asb.Opti()
    beam = make_beam(opti, bending_point_forces={4: -50})
    opti.solve(verbose=False)(beam).draw(show=False)
    assert "-50 N" in [text.get_text() for text in plt.gcf().axes[1].texts]
    plt.close("all")


if __name__ == "__main__":
    pytest.main([__file__])
