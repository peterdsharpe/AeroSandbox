import inspect

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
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


@pytest.mark.parametrize("load", [150.0, -100.0])  # Downward loads used to fail
@pytest.mark.parametrize("assume_thin_tube", [True, False])
def test_uniform_load(load, assume_thin_tube):
    """
    Compare with the closed forms for a cantilever under a uniform load q: the bending moment q * (L - y)^2 / 2, the
    deflection q * L^4 / (8 * E * I) and slope q * L^3 / (6 * E * I) of the tip. The wall is thick, so that the formulas
    for thin and thick tubes differ. The diameter is that of the middle of the wall. The bending moment and the shear
    are positive if they bend the tip up, as in `CantileverBeam`; the stress is that of the bottom, positive in tension.
    """
    length, diameter, thickness, E = 17, 0.12, 0.03, 228e9
    opti = asb.Opti()
    beam = TubeSparBendingStructure(
        opti=opti,
        length=length,
        diameter_function=diameter,
        wall_thickness_function=thickness,
        elastic_modulus_function=E,
        force_per_length=load,
        n_points=50,
        assume_thin_tube=assume_thin_tube,
    )
    beam = opti.solve(verbose=False)(beam)

    if assume_thin_tube:
        moment_of_inertia = np.pi / 8 * diameter**3 * thickness
    else:
        moment_of_inertia = np.pi / 64 * (0.15**4 - 0.09**4)
    EI = E * moment_of_inertia
    assert beam.u[-1] == pytest.approx(load * length**4 / (8 * EI), rel=1e-3)
    assert beam.du[-1] == pytest.approx(load * length**3 / (6 * EI), rel=1e-3)

    moment = load * (length - beam.y) ** 2 / 2
    assert beam.bending_moment == pytest.approx(
        moment, rel=1e-3, abs=2e-3 * abs(moment[0])
    )
    assert beam.shear_force[0] == pytest.approx(load * length, rel=1e-3)
    assert beam.stress_axial[0] == pytest.approx(
        moment[0] * 0.075 / moment_of_inertia, rel=1e-3
    )
    # The area of the cross-section is the same with both formulas
    assert beam.volume() == pytest.approx(np.pi * diameter * thickness * length)
    assert beam.total_force() == pytest.approx(load * length)


EI = 175e9 * np.pi / 8 * 0.1**3 * 1e-3  # Of the thin-walled tube below


def make_beam(opti, **kwargs):
    return TubeSparBendingStructure(
        opti=opti,
        **{
            "length": 10,
            "diameter_function": 0.1,
            "wall_thickness_function": 1e-3,
            "n_points": 100,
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
    q = opti.variable(init_guess=100, lower=0)
    beam = make_beam(
        opti,
        force_per_length=(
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
    length = opti.variable(init_guess=5, lower=1)
    beam = make_beam(opti, length=length, force_per_length=100)
    opti.subject_to(beam.u[-1] <= 1)
    opti.maximize(length)
    sol = opti.solve(verbose=False)
    assert sol(length) == pytest.approx((8 * EI / 100) ** 0.25, rel=1e-3)


def test_sizing_with_elliptical_load():
    """As in the sizing of an airplane: the longest spar that carries 1000 N, with elliptical lift."""
    opti = asb.Opti()
    length = opti.variable(init_guess=5, lower=1)
    beam = make_beam(
        opti,
        length=length,
        force_per_length=lambda y: (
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
    E = opti.variable(init_guess=70e9, lower=1e9)
    beam = make_beam(
        opti, elastic_modulus_function=E, force_per_length=100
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
        force_per_length=load,
        n_points=40,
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


def test_free_diameter_and_thickness_are_the_design():
    """
    The diameter and the wall that the beam declares are variables of the design, not states: `explain()` of one works
    (it raised, with more unknowns than equations), and `analyze()` holds them and solves the deflections, as a beam
    with these numbers has them (it moved the wall to -1e-10).
    """
    kwargs = dict(length=5, force_per_length=300, n_points=40)  # As the third spar of the test above
    opti = asb.Opti()
    beam = make_beam(opti, diameter_function=None, wall_thickness_function=None, **kwargs)
    opti.subject_to([beam.stress_axial / 300e6 <= 1, beam.wall_thickness >= 1e-3, beam.diameter >= 5 / 500])
    opti.minimize(beam.volume() / (5**2 / 30 * 1e-3))
    marks = {v.name: (v.is_state, v.is_design) for v in opti._variables if v.name}
    assert marks == {"diameter": (False, True), "wall_thickness": (False, True), "u": (True, False)}
    sol = opti.solve(verbose=False)
    assert sol.explain(beam.diameter[3])["states"] == 4 * 40  # The deflections and their three derivatives

    diameter, wall = opti.initial()([beam.diameter, beam.wall_thickness])
    analyzed = opti.analyze()
    assert analyzed(beam.wall_thickness) == pytest.approx(wall, rel=1e-12)
    alone = make_beam(None, diameter_function=diameter, wall_thickness_function=wall, **kwargs)
    assert analyzed(beam.u) == pytest.approx(alone.u, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("tapered", [False, True])
def test_size_of_diameter_variable(tapered):
    """
    Spars of 0.3 to 30 m, sized by stress. Those under 1 m often failed to solve, since the scale of
    the variables assumed a diameter of 1 m whenever the diameter was not a number.

    At the root, stress = M * (D + t) / 2 / (pi / 8 * D^3 * t), with M = q * L^2 / 2 and t = D / 40.
    """
    for length, load in [(0.3, 5), (0.8, 2), (30, 300)]:
        opti = asb.Opti()
        D = opti.variable(init_guess=length / 30, lower=length / 500)

        def diameter(y, D=D, length=length):
            return D * (1 - 0.3 * y / length)

        beam = make_beam(
            opti,
            length=length,
            diameter_function=diameter if tapered else D,
            wall_thickness_function=(lambda y: diameter(y) / 40) if tapered else D / 40,
            force_per_length=load,
            n_points=40,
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
    beam = make_beam(opti, force_per_length=q)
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
        force_per_length=lambda y: 100 * np.sin(2 * np.pi * y / 10),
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
    beam = make_beam(opti, point_forces={y_point: -50})
    beam = opti.solve(verbose=False)(beam)

    expected = -50 * y_point**2 * (30 - y_point) / (6 * EI)
    assert beam.u[-1] == pytest.approx(expected, rel=1e-3)
    assert beam.bending_moment[0] == pytest.approx(-50 * y_point, rel=1e-6)  # A weight bends the tip down
    assert beam.shear_force[0] == pytest.approx(-50, rel=1e-6)
    assert beam.shear_force[-1] == pytest.approx(0, abs=1e-6)
    assert beam.total_force() == pytest.approx(-50, rel=1e-6)


def test_point_loads_and_distributed_load_add_up():
    def tip_deflection(**loads):
        opti = asb.Opti()
        beam = make_beam(opti, **loads)
        return opti.solve(verbose=False)(beam.u[-1])

    points = {2.5: -200, 7: 30}
    assert tip_deflection(
        force_per_length=20, point_forces=points
    ) == pytest.approx(
        tip_deflection(force_per_length=20)
        + sum(tip_deflection(point_forces={k: v}) for k, v in points.items()),
        rel=1e-6,
    )


def test_point_load_and_its_location_as_optimization_variables():
    """
    A weight of 200 N at y = a offloads a spar with an upward load of 40 N/m. The bending moment at the
    root, 2000 - 200 * a, is 800 N*m at a = 6 m. Then, the smallest weight at y = 8 m
    that brings the moment down to 400 N*m is 50 N.
    """
    opti = asb.Opti()
    location = opti.variable(init_guess=2, lower=0, upper=10)
    weight = opti.variable(init_guess=10, lower=0)
    beam = make_beam(
        opti,
        force_per_length=40,
        point_forces={location: -200, 8: -weight},
    )
    opti.subject_to([beam.bending_moment[0] ** 2 / 400**2 <= 1, location <= 6])
    opti.minimize(weight / 10 - location / 1000)
    sol = opti.solve(verbose=False)
    assert sol(location) == pytest.approx(6, rel=1e-3)
    assert sol(weight) == pytest.approx(50, rel=1e-3)
    assert sol(beam).total_force() == pytest.approx(400 - 200 - 50, rel=1e-3)


def test_point_load_beyond_the_tip_raises():
    with pytest.raises(ValueError, match="not on the spar"):
        make_beam(asb.Opti(), point_forces={12: 100})


def test_draw_with_point_loads():
    import matplotlib.pyplot as plt

    opti = asb.Opti()
    beam = make_beam(opti, point_forces={4: -50})
    _, given = plt.subplots(2, 3)
    axs = opti.solve(verbose=False)(beam).draw(show=False, axs=given)
    assert axs.shape == (2, 3) and axs[0, 1] is given[0, 1]
    assert "-50 N" in [text.get_text() for text in given[0, 1].texts]


def test_options_by_name_and_old_names():
    """
    The options are given by name. The old names of 4.6 work until version 6, with a warning that names the new one,
    but are not in the signature, nor in the reference.
    """
    by_position = r"(?m)give `diameter_function`, .* it takes `length` by position, and its options by name only\.$"
    with pytest.raises(TypeError, match=by_position):
        TubeSparBendingStructure(10, 0.1, 1e-3, opti=asb.Opti())
    with pytest.warns(DeprecationWarning, match="`points_per_point_load` is now `n_points`"):
        old = TubeSparBendingStructure(
            length=10, diameter_function=0.1, wall_thickness_function=1e-3, points_per_point_load=7, opti=asb.Opti()
        )
    with pytest.warns(DeprecationWarning, match="`bending_distributed_force_function` is now `force_per_length`"):
        assert make_beam(asb.Opti(), bending_distributed_force_function=100).force_per_length == 100
    assert old.n_points == 7 and len(old.y) == 7
    with pytest.raises(TypeError, match="give `n_points` alone"):
        make_beam(asb.Opti(), points_per_point_load=7)  # `make_beam()` gives `n_points`, too
    assert set(inspect.signature(TubeSparBendingStructure.__init__).parameters).isdisjoint(TubeSparBendingStructure._old_names)
    with pytest.raises(TypeError, match="unexpected keyword"):
        TubeSparBendingStructure(length=10, diameter_function=0.1, points_per_load=7, opti=asb.Opti())  # A typo
