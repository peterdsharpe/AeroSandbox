import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest

from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _stack_control_surfaces,
)

airfoils = [
    asb.Airfoil("naca0012"),
    asb.Airfoil("naca4412").rotate(0.1).scale(1.3, 1.3).translate(0.3, 0.02),
    asb.KulfanAirfoil("sd7037"),
    asb.Airfoil("e216"),
]
control_surfaces = [
    [asb.ControlSurface(deflection=5, hinge_point=0.7)],
    [],
    [
        asb.ControlSurface(deflection=-3),
        asb.ControlSurface(deflection=8, hinge_point=0.9),
    ],
    [],
]
alphas = np.array([3.0, -4.0, 12.0, 25.0])
Res = np.array([1e6, 2e5, 3e5, 5e6])
machs = np.array([0.1, 0.75, 0.3, 0.6])


def test_stack_gives_the_same_results_as_each_airfoil():
    aero = _AirfoilStack(airfoils).get_aero_from_neuralfoil(
        alpha=alphas,
        Re=Res,
        mach=machs,
        control_surfaces=_stack_control_surfaces(control_surfaces),
    )
    for i, airfoil in enumerate(airfoils):
        expected = airfoil.get_aero_from_neuralfoil(
            alpha=alphas[i],
            Re=Res[i],
            mach=machs[i],
            control_surfaces=control_surfaces[i],
        )
        assert {"CL", "CD", "CM", "CD_wave", "analysis_confidence"} == aero.keys()
        for key, value in aero.items():
            assert value[i] == pytest.approx(expected[key], rel=1e-8), key


def test_no_boundary_layer_at_low_mach_numbers():
    """
    Where the Mach number is known to be low, only the forces are evaluated, which is faster. That changes the results
    by next to nothing, and the results do not jump at the limit.
    """
    alpha = np.arange(-20.0, 31.0)
    flap = asb.ControlSurface(hinge_point=0.75, deflection=20)

    for airfoil in (asb.Airfoil("naca4412"), asb.Airfoil("naca0008")):

        def get_aero(mach):
            stack = _AirfoilStack([airfoil] * len(alpha))
            return stack.get_aero_from_neuralfoil(
                alpha=alpha, Re=1e6, mach=mach, control_surfaces=[flap]
            )

        below, above = get_aero(0.2), get_aero(0.2 + 1e-9)
        for key in ("CL", "CD", "CM", "CD_wave"):
            assert below[key] == pytest.approx(above[key], abs=3e-5)
            assert np.any(below[key] != above[key])  # The limit is still at Mach 0.2


def test_scaled_camber():
    aero = _AirfoilStack(
        [asb.Airfoil("naca2412"), asb.Airfoil("naca2412")],
        camber_scales=np.array([1, 1.5]),
    ).get_aero_from_neuralfoil(alpha=2, Re=1e6, mach=0.7)
    expected = asb.Airfoil("naca3412").get_aero_from_neuralfoil(
        alpha=2, Re=1e6, mach=0.7
    )
    for key in ["CL", "CD", "CM"]:
        assert aero[key][1] == pytest.approx(expected[key], rel=0.03)


def test_stack_with_casadi_inputs():
    alphas_sym = cas.MX.sym("alphas", 4)
    deflection_sym = cas.MX.sym("deflection")
    surfaces = [[asb.ControlSurface(deflection=deflection_sym)], [], [], []]

    def get_CL(alphas, surfaces):
        return _AirfoilStack(airfoils).get_aero_from_neuralfoil(
            alpha=alphas, Re=1e6, control_surfaces=_stack_control_surfaces(surfaces)
        )["CL"]

    CL = get_CL(alphas_sym, surfaces)
    function = cas.Function(
        "f", [alphas_sym, deflection_sym], [CL, cas.jacobian(CL, deflection_sym)]
    )
    CL_value, gradient = [x.full().reshape(-1) for x in function(alphas, 5)]

    CL_low, CL_mid, CL_high = [
        get_CL(alphas, [[asb.ControlSurface(deflection=d)], [], [], []])
        for d in (4.99, 5.0, 5.01)
    ]
    assert CL_value == pytest.approx(CL_mid)
    assert gradient == pytest.approx((CL_high - CL_low) / 0.02, abs=1e-6)


def test_unsupported_airfoil():
    airfoil = asb.KulfanAirfoil(
        lower_weights=-0.1 * np.ones(6), upper_weights=0.1 * np.ones(6)
    )
    with pytest.raises(NotImplementedError, match="8 weights per side"):
        _AirfoilStack([airfoil])


def test_leading_edge_control_surfaces():
    """These used to act as trailing-edge ones in the lifting-line methods."""
    airfoil = asb.Airfoil("naca2412")
    surfaces = [
        [asb.ControlSurface(deflection=-10, hinge_point=0.15, trailing_edge=False)],
        [asb.ControlSurface(deflection=5)],
        [],
    ]
    together = _AirfoilStack([airfoil] * 3).get_aero_from_neuralfoil(
        alpha=np.full(3, 4.0),
        Re=1e6,
        control_surfaces=_stack_control_surfaces(surfaces),
    )
    for i, surfs in enumerate(surfaces):
        alone = airfoil.get_aero_from_neuralfoil(
            alpha=4.0, Re=1e6, control_surfaces=surfs
        )
        for key in ("CL", "CD", "CM"):
            assert together[key][i] == pytest.approx(alone[key], rel=1e-6, abs=1e-9)


if __name__ == "__main__":
    pytest.main([__file__])
