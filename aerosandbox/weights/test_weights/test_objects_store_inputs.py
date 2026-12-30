"""
Objects store only their inputs: what follows from them is computed where it is used. So a gradient through an object
that JAX or PyTorch rebuilt from its numbers (see `common._to_tree()`) reaches the inputs, and an edit after
construction shows in the results.
"""

import pickle
from typing import Any

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.structures import (
    BoxSection,
    Material,
    SkinSection,
    TubeSection,
    laminate,
)

aluminum = {
    "elastic_modulus": 71e9,
    "shear_modulus": 27e9,
    "density": 2810.0,
    "axial_strength": 460e6,
    "shear_strength": 270e6,
    "poissons_ratio": 0.33,
}


def gradients_through_the_object(f, build, libraries=("jax", "torch")) -> list:
    """
    The gradients of `f(build())` by the object's numbers, by JAX and by PyTorch, as objects of the same kind. (The object
    is built after their import, so that it is a tree of them.)
    """
    modules = {library: pytest.importorskip(library) for library in libraries}
    gradients = []
    if "jax" in modules:
        jax = modules["jax"]
        with jax_in_double_precision():
            gradients.append(jax.grad(lambda o: jax.numpy.asarray(f(o)))(build()))
    if "torch" in modules:
        torch = modules["torch"]
        tensors = torch.utils._pytree.tree_map(
            lambda x: torch.tensor(x, dtype=torch.float64), build()
        )
        gradients.append(torch.func.grad(lambda o: torch.as_tensor(f(o)))(tensors))
    return gradients


def central_difference(f, build, x: float, step: float = 1e-6) -> float:
    """The derivative of `f(build(x))` by x, each object built anew."""
    h = step * x
    return (f(build(x + h)) - f(build(x - h))) / (2 * h)


def test_sections_differentiate_by_their_dimensions():
    """The area, mass and stiffnesses of a section, and the default of `Material.transverse_modulus`, follow the inputs."""
    loads = {"bending_moment": 1000.0, "torque": 200.0, "shear": 500.0}

    def f(section):
        indices = section.get_failure_indices(**loads)
        key = "buckling" if "buckling" in indices else "cap_buckling"
        return np.sum(indices[key]) + section.mass_per_length + section.EI * 1e-4

    def tube(diameter=0.1, elastic_modulus=71e9):
        material = Material(**{**aluminum, "elastic_modulus": elastic_modulus})
        return TubeSection(diameter=diameter, wall_thickness=1e-3, material=material)

    def box(height):  # The webs are of the material of the caps, by default
        return BoxSection(
            width=0.05,
            height=height,
            cap_thickness=2e-3,
            web_thickness=1e-3,
            cap_material=laminate(0.6, 0.3, allowable_strain=0.004),
        )

    for g in gradients_through_the_object(f, tube):
        assert float(g.diameter) == pytest.approx(
            central_difference(f, tube, 0.1), rel=1e-5
        )
        assert float(g.material.elastic_modulus) == pytest.approx(
            central_difference(f, lambda E: tube(elastic_modulus=E), 71e9), rel=1e-5
        )
    for g in gradients_through_the_object(f, lambda: box(0.04)):
        assert float(g.height) == pytest.approx(
            central_difference(f, box, 0.04), rel=1e-5
        )


def test_sections_follow_edits():
    loads = {
        "bending_moment": 1000.0,
        "torque": 200.0,
        "chordwise_bending_moment": 100.0,
    }

    def assert_same(a, b):
        for name in ("area", "mass_per_length", "EI", "EI_chordwise", "GJ"):
            assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-12)
        for k, v in a.get_failure_indices(**loads).items():
            assert v == pytest.approx(b.get_failure_indices(**loads)[k], rel=1e-12)

    # An input that was not given equals the value that it follows
    assert Material(**aluminum) == Material(**aluminum, transverse_modulus=71e9)
    assert Material(**aluminum) != Material(**aluminum, transverse_modulus=70e9)

    tube = TubeSection(diameter=0.1, wall_thickness=1e-3, material=Material(**aluminum))
    tube.diameter = 0.2
    tube.material.elastic_modulus = 140e9  # The transverse modulus follows
    assert tube.material.transverse_modulus == 140e9
    assert_same(
        tube,
        TubeSection(
            diameter=0.2,
            wall_thickness=1e-3,
            material=Material(**{**aluminum, "elastic_modulus": 140e9}),
        ),
    )

    dimensions: dict[str, Any] = {
        "width": 0.05,
        "height": 0.04,
        "cap_thickness": 2e-3,
        "web_thickness": 1e-3,
    }
    box = BoxSection(**dimensions, cap_material=Material(**aluminum))
    box.cap_material = laminate(0.6, 0.3, allowable_strain=0.004)  # The webs follow
    assert_same(box, BoxSection(**dimensions, cap_material=box.cap_material))

    def skin(chord, thickness):
        return SkinSection(
            airfoil=asb.Airfoil("naca2412"),
            chord=chord,
            skin_thickness=thickness,
            material=Material(**aluminum),
            x_over_c_end=0.3,
        )

    section = skin(1.0, 0.5e-3)
    section.chord = 0.5  # The panel width follows, and the thickness of the webs follows that of the skin
    section.skin_thickness = 1e-3
    assert_same(section, skin(0.5, 1e-3))
    assert section.enclosed_area == pytest.approx(skin(0.5, 1e-3).enclosed_area)


def make_wing(span: float = 0.6) -> asb.Wing:
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[-0.03, y, 0], chord=0.1, airfoil=asb.Airfoil("naca2412")
            )
            for y in (0, span)
        ],
    )


def test_aeroelastic_analysis_follows_its_inputs():
    """The beam is made from the inputs as they are when the analysis runs."""

    def analysis(EI=200.0, span=0.6):
        return asb.AeroelasticAnalysis(
            airplane=asb.Airplane(wings=[make_wing(span)]),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
            EI=EI,
            GJ=100.0,
            axis_x_over_c=0.3,
            mass_per_length=0.2,
            spanwise_resolution=4,
            chordwise_resolution=2,
        )

    def tip_heave(a):
        return a.run()["heave"][-1]

    a = analysis()
    a.EI = 400.0
    a.airplane = asb.Airplane(wings=[make_wing(1.2)])
    assert tip_heave(a) == pytest.approx(tip_heave(analysis(400.0, 1.2)), rel=1e-9)
    assert vars(a).keys() == vars(analysis()).keys()  # `run()` keeps no results

    expected = central_difference(tip_heave, analysis, 200.0, step=1e-5)
    # (JAX takes ~20 times longer without `jit()`; it gives the same.)
    for g in gradients_through_the_object(tip_heave, analysis, libraries=["torch"]):
        assert float(g.EI) == pytest.approx(expected, rel=1e-4)


def test_analyses_without_xyz_ref_follow_that_of_the_airplane():
    def airplane(x_ref=0.02):
        return asb.Airplane(wings=[make_wing()], xyz_ref=[x_ref, 0, 0])

    op_point = asb.OperatingPoint(velocity=20, alpha_deg=5)

    def Cm(analysis):
        return analysis.run()["Cm"]

    def lifting_line(x_ref):
        return asb.LiftingLine(airplane=airplane(x_ref), op_point=op_point)

    # (JAX takes ~20 times longer without `jit()`; it gives the same.)
    (g,) = gradients_through_the_object(Cm, lambda: lifting_line(0.02), ["torch"])
    assert float(g.airplane.xyz_ref[0]) == pytest.approx(
        central_difference(Cm, lifting_line, 0.02), rel=1e-6
    )

    structure: dict[str, Any] = {"EI": 1.0, "GJ": 1.0, "axis_x_over_c": 0.3}
    cases: list[tuple[type, dict[str, Any]]] = [
        (asb.VortexLatticeMethod, {}),
        (asb.AeroBuildup, {}),
        (asb.LiftingLine, {}),
        (asb.NonlinearLiftingLine, {}),
        (asb.AVL, {}),
        (asb.AeroelasticAnalysis, structure),
    ]
    for cls, kwargs in cases:
        analysis = cls(airplane=airplane(), op_point=op_point, **kwargs)
        analysis.airplane = airplane(0.05)
        assert analysis.xyz_ref[0] == 0.05
        assert vars(analysis)["xyz_ref"] is None  # Not one of its numbers
        if cls in (asb.VortexLatticeMethod, asb.AeroBuildup):
            assert Cm(analysis) == pytest.approx(
                Cm(cls(airplane=airplane(0.05), op_point=op_point)), rel=1e-12
            )
        given = cls(
            airplane=airplane(), op_point=op_point, xyz_ref=[0.1, 0, 0], **kwargs
        )
        assert given.xyz_ref == [0.1, 0, 0]


def test_interpolated_model_follows_its_data():
    a, b = onp.linspace(0, 5, 11), onp.linspace(0, 10, 21)
    A, B = onp.meshgrid(a, b, indexing="ij")
    model = asb.InterpolatedModel({"a": a, "b": b}, onp.sin(A) * B)
    model.x_data_coordinates = {"a": 2 * a, "b": b}
    model.y_data_structured = 2 * model.y_data_structured
    new = asb.InterpolatedModel({"a": 2 * a, "b": b}, 2 * onp.sin(A) * B)
    x = {"a": onp.array([1.3, 6.2]), "b": onp.array([3.1, 7.7])}
    assert model(x) == pytest.approx(new(x), rel=1e-12)
    assert model.x_data["a"] == pytest.approx(new.x_data["a"])
    assert model.y_data == pytest.approx(new.y_data)


def test_files_and_pickles_of_earlier_versions_load(tmp_path):
    """
    Files and pickles of earlier versions, which stored values that now follow the inputs, load without them. These were
    written by AeroSandbox 5.0 in development (10b2a53a); AeroSandbox 4.5.0 wrote the same attributes.
    """
    tube_file, interpolation_file = (
        tmp_path / "tube.asb",
        tmp_path / "interpolation.asb",
    )
    tube_file.write_text(
        """{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.3.1",
 "python_version": "3.13.18",
 "object": {
  "$object": "TubeSection",
  "diameter": 0.1,
  "wall_thickness": 0.001,
  "material": {
   "$object": "Material",
   "elastic_modulus": 71000000000.0,
   "shear_modulus": 27000000000.0,
   "density": 2810.0,
   "axial_strength": 460000000.0,
   "shear_strength": 270000000.0,
   "transverse_modulus": 71000000000.0,
   "poissons_ratio": 0.3
  },
  "area": 0.0003141592653589793,
  "mass_per_length": 0.8827875356587318,
  "EI": 27884.422964089477,
  "EI_chordwise": 27884.422964089477,
  "GJ": 21207.87098677228
 }
}
"""
    )
    interpolation_file.write_text(
        """{
 "format": "AeroSandbox",
 "format_version": 1,
 "asb_version": "4.3.1",
 "python_version": "3.13.18",
 "object": {
  "$object": "InterpolatedModel",
  "x_data_coordinates": {
   "a": {"$array": [0.0, 1.0], "dtype": "float64", "shape": [2]},
   "b": {"$array": [0.0, 2.0], "dtype": "float64", "shape": [2]}
  },
  "x_data_coordinates_values": {
   "$tuple": [
    {"$array": [0.0, 1.0], "dtype": "float64", "shape": [2]},
    {"$array": [0.0, 2.0], "dtype": "float64", "shape": [2]}
   ]
  },
  "y_data_structured": {"$array": [[1.0, 2.0], [3.0, 4.0]], "dtype": "float64", "shape": [2, 2]},
  "method": "linear",
  "fill_value": NaN,
  "x_data": {
   "a": {"$array": [0.0, 0.0, 1.0, 1.0], "dtype": "float64", "shape": [4]},
   "b": {"$array": [0.0, 2.0, 0.0, 2.0], "dtype": "float64", "shape": [4]}
  },
  "y_data": {"$array": [1.0, 2.0, 3.0, 4.0], "dtype": "float64", "shape": [4]}
 }
}
"""
    )
    # `pickle.dumps(tube, protocol=4)` of the same tube
    pickled = (
        b"\x80\x04\x95\x9d\x01\x00\x00\x00\x00\x00\x00\x8c\x1faerosandbox.structures.sections\x94\x8c\x0bTubeSection\x94\x93\x94)\x81\x94}\x94(\x8c\x08diameter\x94G?\xb9\x99\x99\x99\x99\x99\x9a\x8c\x0ewall_thickn"
        b"ess\x94G?PbM\xd2\xf1\xa9\xfc\x8c\x08material\x94h\x00\x8c\x08Material\x94\x93\x94)\x81\x94}\x94(\x8c\x0felastic_modulus\x94GB0\x87\xee\x06\x00\x00\x00\x8c\rshear_modulus\x94GB\x19%M8\x00\x00\x00\x8c\x07d"
        b"ensity\x94G@\xa5\xf4\x00\x00\x00\x00\x00\x8c\x0eaxial_strength\x94GA\xbbk\x0b\x00\x00\x00\x00\x8c\x0eshear_strength\x94GA\xb0\x17\xdf\x80\x00\x00\x00\x8c\x12transverse_modulus\x94GB0\x87\xee\x06\x00\x00\x00\x8c\x0e"
        b"poissons_ratio\x94G?\xd3333333ub\x8c\x04area\x94G?4\x96\xb7\xc5<[\x02\x8c\x0fmass_per_length\x94G?\xec?\xcb\xa5_\x0f\xde\x8c\x02EI\x94G@\xdb;\x1b\x11\xd7\xf8\xec\x8c\x0cEI_chordwise\x94G@"
        b"\xdb;\x1b\x11\xd7\xf8\xec\x8c\x02GJ\x94G@\xd4\xb5\xf7\xbe?M\x8cub."
    )
    new = TubeSection(
        diameter=0.1,
        wall_thickness=1e-3,
        material=Material(**{**aluminum, "poissons_ratio": 0.3}),
    )
    for tube in (asb.load(tube_file, verbose=False), pickle.loads(pickled)):
        assert "EI" not in vars(tube) and "area" not in vars(tube)
        assert tube == new and tube.EI == pytest.approx(new.EI, rel=1e-15)
        tube.save(tmp_path / "again.asb", verbose=False)

    model = asb.load(interpolation_file, verbose=False)
    assert isinstance(model, asb.InterpolatedModel)
    assert {"x_data", "y_data", "x_data_coordinates_values"}.isdisjoint(vars(model))
    assert model({"a": 0.5, "b": 1.0}) == pytest.approx(2.5)

    # A skin section did not keep the ends of its cell, so it can't be made again from its file
    skin = SkinSection(
        airfoil=asb.KulfanAirfoil("naca0012"),
        chord=1.0,
        skin_thickness=1e-3,
        material=Material(**aluminum),
    )
    old = object.__new__(SkinSection)
    old.__setstate__(
        {k: v for k, v in vars(skin).items() if not k.startswith("x_over_c")}
        | {"EI": 1.0, "_z_max": 0.1}
    )
    assert "EI" not in vars(old) and "_z_max" not in vars(old)
    with pytest.raises(AttributeError, match="did not keep `x_over_c_start`"):
        _ = old.EI
