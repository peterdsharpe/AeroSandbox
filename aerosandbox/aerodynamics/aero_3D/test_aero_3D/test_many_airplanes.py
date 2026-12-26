"""
Many different airplanes at once, with `torch.vmap()` and `jax.vmap()`: each analysis gives the same as a loop.

What cannot run in a batch, such as a solver under `torch.vmap()`, must raise an error, never give a wrong number.
"""

import warnings

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

# Span, chord, sweep, tail length, alpha, change of the camber: one row for each airplane
P = onp.array([[3.0, 0.3, 0.1, 1.2, 2.0, 0.0], [2.4, 0.25, 0.3, 1.0, 4.0, 0.03]])
FOIL = asb.KulfanAirfoil("naca2412")


def make_airplane(p):
    span, chord, sweep, tail, _, camber = np.asarray(p)
    foil = asb.KulfanAirfoil(
        upper_weights=FOIL.upper_weights + camber,
        lower_weights=FOIL.lower_weights + camber,
        leading_edge_weight=FOIL.leading_edge_weight,
        TE_thickness=FOIL.TE_thickness,
    )
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                [sweep * k, k * span / 2, 0.05 * k], chord * (1 - k / 2), airfoil=foil
            )
            for k in (0, 1)
        ],
    )
    # A fin has one side only, and the cases of the batch agree on it
    fin = asb.Wing(
        name="Fin",
        xsecs=[asb.WingXSec([tail, 0, z], 0.6 * chord, airfoil=FOIL) for z in (0, 0.3)],
    )
    return asb.Airplane(wings=[wing, fin], xyz_ref=[0.3 * chord, 0, 0])


def get_op_point(p):
    return asb.OperatingPoint(velocity=15.0, alpha=np.asarray(p)[4], beta=2.0)


def get_coefficients(results):
    return np.stack(
        [np.reshape(results[k], ()) for k in ("CL", "CY", "CD", "Cl", "Cm", "Cn")]
    )


CASES = {
    "mesh": lambda p: np.ravel(make_airplane(p).mesh_body(method="tri")[0]),
    "geometry": lambda p: np.stack(
        [
            (wing := make_airplane(p).wings[0]).area(),
            wing.span(),
            wing.mean_aerodynamic_chord(),
            wing.aerodynamic_center()[0],
            wing.volume(),
        ]
    ),
    "airfoil": lambda p: np.stack(
        [
            (foil := make_airplane(p).wings[0].xsecs[0].airfoil).max_thickness(),
            foil.max_camber(),
            foil.to_airfoil().LE_radius(),
        ]
    ),
    "AeroBuildup": lambda p: get_coefficients(
        asb.AeroBuildup(make_airplane(p), get_op_point(p)).run()
    ),
    "VortexLatticeMethod": lambda p: get_coefficients(
        asb.VortexLatticeMethod(
            make_airplane(p),
            get_op_point(p),
            spanwise_resolution=2,
            chordwise_resolution=2,
        ).run()
    ),
}


def run_in_a_loop(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return onp.stack([onp.asarray(f(p), float) for p in P])


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("name", CASES)
def test_torch_vmap_against_a_loop(name, precision):
    torch = pytest.importorskip("torch")
    f = CASES[name]
    batch = torch.vmap(f)(torch.tensor(P, dtype=getattr(torch, precision)))
    assert batch.dtype == getattr(torch, precision)
    tolerance = 1e-5 if precision == "float32" else 1e-11
    expected = run_in_a_loop(f)
    assert batch.numpy() == pytest.approx(expected, rel=tolerance, abs=tolerance)


def test_torch_gradients_of_many_airplanes():
    torch = pytest.importorskip("torch")

    def get_drag(p):
        return asb.AeroBuildup(make_airplane(p), get_op_point(p)).run()["CD"]

    gradients = torch.vmap(torch.func.grad(get_drag))(torch.tensor(P))
    step = 1e-6
    for p, gradient in zip(P, gradients):
        for i in (0, 5):
            change = step * onp.eye(len(p))[i]
            slope = (get_drag(p + change) - get_drag(p - change)) / (2 * step)
            assert float(gradient[i]) == pytest.approx(slope, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize(
    "f",
    [
        lambda p: (
            asb.Trim(
                make_airplane(p),
                asb.OperatingPoint(velocity=15.0),
                asb.MassProperties(mass=1.0, x_cg=0.05),
                controls=[],
            ).op_point.alpha
        ),
        lambda p: asb.NonlinearLiftingLine(
            make_airplane(p), get_op_point(p), verbose=False
        ).run()["CL"],
    ],
    ids=["Trim", "NonlinearLiftingLine"],
)
def test_torch_vmap_refuses_solvers(f):
    torch = pytest.importorskip("torch")
    with pytest.raises(NotImplementedError, match="solver"):
        torch.vmap(f)(torch.tensor(P))


def test_values_that_all_cases_share_are_known():
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")

    def get_known(x):
        same, different = np.known_value(x * 0 + 2), np.known_value(x)
        assert same == 2 and different is None
        return x

    torch.vmap(get_known)(torch.tensor([1.0, 3.0]))
    jax.vmap(get_known)(jax.numpy.array([1.0, 3.0]))


def test_jax_vmap_against_a_loop():
    jax = pytest.importorskip("jax")
    f = CASES["geometry"]
    batch = jax.jit(jax.vmap(f))(jax.numpy.asarray(P, "float32"))
    assert batch == pytest.approx(run_in_a_loop(f), rel=1e-5, abs=1e-5)
