import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def fluid_like(atmosphere: asb.Atmosphere) -> asb.UniformFluid:
    return asb.UniformFluid(
        density=atmosphere.density(),
        dynamic_viscosity=atmosphere.dynamic_viscosity(),
        speed_of_sound=atmosphere.speed_of_sound(),
        pressure=atmosphere.pressure(),
    )


@pytest.fixture
def water() -> asb.UniformFluid:
    return asb.UniformFluid(
        density=1026,
        dynamic_viscosity=1.22e-3,
        speed_of_sound=1507,
        pressure=101325,
    )


@pytest.fixture
def airplane() -> asb.Airplane:
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, y, 0], chord=0.12, airfoil=asb.Airfoil("naca0012")
                    )
                    for y in [0, 0.5]
                ],
            )
        ]
    )


def test_same_as_atmosphere(airplane):
    """With the properties of the air, everything is the same as with an `Atmosphere`."""
    air = asb.Atmosphere(altitude=np.array([0.0, 11e3]), temperature_deviation=10)
    op_points = [
        asb.OperatingPoint(atmosphere=atmosphere, velocity=100, alpha_deg=3)
        for atmosphere in [air, fluid_like(air)]
    ]
    for method in [
        "total_pressure",
        "mach",
        "dynamic_pressure",
        "indicated_airspeed",
        "equivalent_airspeed",
    ]:
        a, b = [getattr(op_point, method)() for op_point in op_points]
        assert b == pytest.approx(a, rel=1e-12)

    assert len(op_points[1]) == 2
    for run in [
        lambda op_point: asb.AeroBuildup(airplane, op_point).run(),
        lambda op_point: asb.LiftingLine(
            airplane, op_point[1], spanwise_resolution=3
        ).run_with_stability_derivatives(),
        lambda op_point: asb.VortexLatticeMethod(airplane, op_point[1]).run(),
    ]:
        a, b = [run(op_point) for op_point in op_points]
        for key in ["L", "D", "Cm"]:
            assert b[key] == pytest.approx(a[key], rel=1e-9, abs=1e-12)


def test_water(water):
    """Bernoulli's equation gives the total pressure in water, which is almost incompressible."""
    op_point = asb.OperatingPoint(atmosphere=water, velocity=10)
    assert op_point.dynamic_pressure() == pytest.approx(51300)
    assert op_point.total_pressure() == pytest.approx(101325 + 51300, rel=1e-4)
    assert op_point.reynolds(0.12) == pytest.approx(1026 * 10 * 0.12 / 1.22e-3)
    assert water.kinematic_viscosity() == pytest.approx(1.22e-3 / 1026)

    for f in [
        op_point.total_temperature,
        op_point.energy_altitude,
        water.temperature,
        water.density_altitude,
    ]:
        with pytest.raises((NotImplementedError, AttributeError), match="UniformFluid"):
            f()
    assert not hasattr(water, "altitude")


def test_vectorization(water):
    fluid = asb.UniformFluid(
        density=np.array([1000.0, 1026.0]),
        dynamic_viscosity=1.22e-3,
        speed_of_sound=np.array([1507.0]),
        pressure=101325,
    )
    assert len(water) == 1
    assert len(fluid) == 2
    assert fluid[1] == water
    assert "1026" in repr(water)


def test_bad_input():
    with pytest.raises(ValueError, match="`pressure` must be positive"):
        asb.UniformFluid(
            density=1.2, dynamic_viscosity=1.8e-5, speed_of_sound=340, pressure=0
        )


def test_optimization():
    """The density can be an optimization variable, and the gradient of the drag is right."""

    def get_op_point(density):
        return asb.OperatingPoint(
            atmosphere=asb.UniformFluid(
                density=density,
                dynamic_viscosity=1.8e-5,
                speed_of_sound=340,
                pressure=1e5,
            ),
            velocity=50,
        )

    def drag(op_point):
        aero = asb.Airfoil("naca0012").get_aero_from_neuralfoil(
            alpha_deg=2,
            Re=op_point.reynolds(1),
            mach=op_point.mach(),
            model_size="small",
        )
        return aero["CD"] * op_point.dynamic_pressure()

    opti = asb.Opti()
    density = opti.variable(init_guess=1.0, lower_bound=0.1)
    op_point = get_op_point(density)
    opti.minimize((op_point.total_pressure() - 101500) ** 2 / 1e6)
    sol = opti.solve(verbose=False)

    assert isinstance(sol(op_point).atmosphere, asb.UniformFluid)
    assert sol(op_point).total_pressure() == pytest.approx(101500)

    rho = sol(density)
    finite_difference = (
        drag(get_op_point(rho + 1e-4)) - drag(get_op_point(rho - 1e-4))
    ) / 2e-4
    assert sol(cas.jacobian(drag(op_point), density)) == pytest.approx(
        finite_difference, rel=1e-5
    )
