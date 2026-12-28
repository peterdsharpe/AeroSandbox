"""A wing's volume and mass by one formula in every array library: the joined airfoil points decide nothing by value."""

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

AIRFOILS = {
    "one": lambda i: asb.Airfoil("naca2412"),  # Equal, as separate objects (which JAX's trees always are)
    "mixed": lambda i: asb.Airfoil(["sd7037", "e423", "sd7037"][i]),  # Different spacing
}


def make_wing(chord=0.08, loft: str = "smooth", airfoils: str = "one") -> asb.Wing:
    return asb.Wing(
        symmetric=True,
        loft=loft,
        xsecs=[
            asb.WingXSec(xyz_le=[0.01 * i, y, 0], chord=c, airfoil=AIRFOILS[airfoils](i))
            for i, (y, c) in enumerate([(0, 0.1), (0.3, chord), (0.6, 0.05)])
        ],
    )


def quantities(wing: asb.Wing) -> list:
    mass = wing.mass_properties(density=1.0)
    return [wing.volume(), mass.x_cg, mass.Ixx]


@pytest.mark.parametrize("loft", ["smooth", "straight"])
@pytest.mark.parametrize("airfoils", ["one", "mixed"])
def test_wing_volume_and_mass_in_jax_and_torch(loft, airfoils):
    """Before, JAX (whose airfoils are traced) took the airfoils resampled: volumes 1.8e-4 off."""
    numbers = quantities(make_wing(loft=loft, airfoils=airfoils))
    h = 1e-6
    central = [
        (a - b) / (2 * h)
        for a, b in zip(*(quantities(make_wing(0.08 + s, loft, airfoils)) for s in (h, -h)))
    ]

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    for k in range(len(numbers)):
        value, gradient = jax.value_and_grad(lambda w: jax.numpy.asarray(quantities(w)[k]))(
            make_wing(loft=loft, airfoils=airfoils)
        )
        assert float(value) == pytest.approx(numbers[k], rel=1e-12)
        assert float(gradient.xsecs[1].chord) == pytest.approx(central[k], rel=1e-7)

    torch = pytest.importorskip("torch")
    chord = torch.tensor(0.08, dtype=torch.float64, requires_grad=True)
    values = quantities(make_wing(chord, loft, airfoils))
    for k, value in enumerate(values):
        (derivative,) = torch.autograd.grad(value, chord, retain_graph=True)
        assert float(value) == pytest.approx(numbers[k], rel=1e-12)
        assert float(derivative) == pytest.approx(central[k], rel=1e-7)


def test_wing_of_kulfan_unknowns_in_opti():
    """Different Kulfan airfoils join their own points, also where their weights are unknowns."""
    airfoils = [asb.KulfanAirfoil(name) for name in ("naca2412", "naca0012", "naca2412")]

    def wing(weights) -> asb.Wing:
        return asb.Wing(
            loft="smooth",
            xsecs=[
                asb.WingXSec(
                    xyz_le=[0, y, 0],
                    chord=c,
                    airfoil=asb.KulfanAirfoil(
                        upper_weights=w,
                        lower_weights=a.lower_weights,
                        leading_edge_weight=a.leading_edge_weight,
                        TE_thickness=a.TE_thickness,
                    ),
                )
                for (y, c), a, w in zip([(0, 0.1), (0.3, 0.08), (0.6, 0.05)], airfoils, weights)
            ],
        )

    weights = [a.upper_weights for a in airfoils]
    opti = asb.Opti()
    unknowns = [opti.variable(init_guess=w) for w in weights]
    assert float(np.get_value(wing(unknowns).volume())) == pytest.approx(wing(weights).volume(), rel=1e-12)
