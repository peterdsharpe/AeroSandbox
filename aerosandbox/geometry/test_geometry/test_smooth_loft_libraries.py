"""A wing's volume by one formula in every array library: the airfoils joined at the union of their x/c."""

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

# Of few points: eager JAX compiles several operations for each point of a traced airfoil (naca2412's 199 took 165 s)
AIRFOILS = {
    "one": lambda i: asb.Airfoil("naca2412").repanel(12),  # Equal, as separate objects (which JAX's trees always are)
    "mixed": lambda i: [asb.Airfoil("sd7037").repanel(9), asb.Airfoil("e423").repanel(13)][i % 2],  # Different spacing
}


def make_wing(chord=0.08, airfoils: str = "one") -> asb.Wing:
    return asb.Wing(
        symmetric=True,
        loft="smooth",
        xsecs=[
            asb.WingXSec(xyz_le=[0.01 * i, y, 0], chord=c, airfoil=AIRFOILS[airfoils](i))
            for i, (y, c) in enumerate([(0, 0.1), (0.3, chord), (0.6, 0.05)])
        ],
    )


@pytest.mark.parametrize("airfoils", ["one", "mixed"])
def test_wing_volume_in_jax(airfoils, jax_with_double_precision):
    """Before, JAX (whose airfoils are traced) took the airfoils resampled: volumes 1.8e-4 off."""
    jax = jax_with_double_precision
    h = 1e-6
    central = (make_wing(0.08 + h, airfoils=airfoils).volume() - make_wing(0.08 - h, airfoils=airfoils).volume()) / (2 * h)
    value, gradient = jax.value_and_grad(lambda w: jax.numpy.asarray(w.volume()))(make_wing(airfoils=airfoils))
    assert float(value) == pytest.approx(make_wing(airfoils=airfoils).volume(), rel=1e-12)
    assert float(gradient.xsecs[1].chord) == pytest.approx(central, rel=1e-7)


def test_wing_of_kulfan_unknowns_in_opti():
    """Kulfan airfoils join their own points where their weights are unknowns too (before: resampled)."""
    airfoils = [asb.KulfanAirfoil("naca2412")] * 3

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
