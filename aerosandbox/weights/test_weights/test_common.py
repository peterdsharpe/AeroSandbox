"""
Tests for base-class and package-level behavior defined in
aerosandbox/common.py and aerosandbox/__init__.py.

These are placed here since there is no dedicated test folder for
aerosandbox/common.py; MassProperties (in this folder) is the canonical
concrete AeroSandboxObject used elsewhere to exercise base-class behavior.
"""

import inspect
import warnings

import aerosandbox as asb
import aerosandbox.numpy as np
import dill
import pytest


class MyExplicitAnalysis(asb.ExplicitAnalysis):
    def __init__(self):
        pass


def test_get_options_returns_a_copy_of_geometry_options():
    """
    get_options() should never return the geometry object's stored options
    dict by reference; mutating the returned dict must not corrupt the
    geometry object.
    """
    wing = asb.Wing(
        name="Test Wing",
        analysis_specific_options={MyExplicitAnalysis: dict(foo=1)},
    )
    analysis = MyExplicitAnalysis()

    options = analysis.get_options(wing)
    assert options == {"foo": 1}

    options["foo"] = 999

    assert wing.analysis_specific_options[MyExplicitAnalysis]["foo"] == 1


def test_implicit_analysis_initialize_preserves_signature_and_docstring():
    """
    The @ImplicitAnalysis.initialize decorator should preserve the wrapped
    __init__'s signature and docstring (for help(), autodoc, and IDEs).
    """

    class MyImplicitAnalysis(asb.ImplicitAnalysis):
        @asb.ImplicitAnalysis.initialize
        def __init__(self, alpha: float = 5.0):
            """MyImplicitAnalysis docstring."""
            self.alpha = alpha

    parameters = inspect.signature(MyImplicitAnalysis.__init__).parameters
    assert "alpha" in parameters
    assert MyImplicitAnalysis.__init__.__doc__ == "MyImplicitAnalysis docstring."

    ### The decorator's injected behavior should be unchanged:
    analysis = MyImplicitAnalysis(alpha=2.0)
    assert analysis.alpha == 2.0
    assert analysis.opti_provided is False

    opti = asb.Opti()
    analysis = MyImplicitAnalysis(alpha=3.0, opti=opti)
    assert analysis.alpha == 3.0
    assert analysis.opti_provided is True
    assert analysis.opti is opti


def test_equality_with_arrays_in_containers():
    """
    Objects whose options contain arrays are equal if all items are equal.
    """

    def make_wing(*values):
        return asb.Wing(
            analysis_specific_options={"a": {"b": [np.array(values), 1], "c": 2}}
        )

    assert make_wing(1, 2) == make_wing(1, 2)
    assert make_wing(1, 2) != make_wing(1, 3)
    assert make_wing(1, 2) != make_wing(1, 2, 3)


def test_save_and_load(tmp_path):
    """
    Saving does not make an object unequal to its copies, and a file without metadata loads with
    a warning.
    """
    wing = asb.Wing(name="Wing")
    copy_of_wing = wing.deepcopy()
    wing.save(tmp_path / "wing.asb", verbose=False)
    assert wing == copy_of_wing
    assert asb.load(tmp_path / "wing.asb", verbose=False) == wing

    with open(tmp_path / "old.asb", "wb") as f:
        dill.dump(copy_of_wing, f)
    with pytest.warns(UserWarning, match="without metadata"):
        assert asb.load(tmp_path / "old.asb", verbose=False) == wing


def test_save_implicit_analysis(tmp_path):
    """
    A solved ImplicitAnalysis can be saved, and keeps its results. It can still be used.
    """
    analysis = asb.AirfoilInviscid(
        asb.Airfoil("naca2412").repanel(20), asb.OperatingPoint(velocity=1, alpha=3)
    )
    opti = analysis.opti
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    assert analysis.opti is opti

    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.Cl == analysis.Cl
    assert loaded.airfoils == analysis.airfoils
    assert isinstance(loaded.opti, asb.Opti)


def test_substitute_solution_deprecation_warning_points_at_caller():
    """
    substitute_solution's DeprecationWarning should carry stacklevel=2, so
    that it is attributed to the calling code (this file), not to
    aerosandbox/common.py.
    """
    mp = asb.MassProperties(mass=1.0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mp.substitute_solution(sol=None)

    deprecations = [wi for wi in w if issubclass(wi.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__


def test_docs_opens_hosted_documentation(monkeypatch):
    """
    asb.docs() should open the hosted documentation site (the Homepage
    declared in pyproject.toml), not the GitHub source tree.
    """
    import webbrowser

    opened_urls = []
    monkeypatch.setattr(webbrowser, "open_new", opened_urls.append)

    asb.docs()

    assert opened_urls == ["https://peterdsharpe.github.io/AeroSandbox/"]


@pytest.mark.parametrize(
    "cls, options, valid",
    [
        (asb.Airplane, {"S_ref": 1.0}, "s_ref"),
        (asb.Wing, {"chord": 1.0}, "xsecs"),
        (asb.WingXSec, {"tw_dihedral": 1.0, "airfoil": asb.Airfoil("sd7037")}, "twist"),
        (asb.ControlSurface, {"angle": 1.0}, "deflection"),
        (asb.Fuselage, {"length": 1.0}, "xsecs"),
        (asb.FuselageXSec, {"x_c": 1.0}, "xyz_c"),
        (asb.Propulsor, {"diameter": 1.0}, "radius"),
        (asb.Airfoil, {"name": "sd7037", "thickness": 0.1}, "coordinates"),
        (asb.KulfanAirfoil, {"name": "sd7037", "thickness": 0.1}, "TE_thickness"),
        (asb.OperatingPoint, {"airspeed": 1.0}, "velocity"),
    ],
)
def test_unexpected_argument_names_the_valid_ones(cls, options, valid):
    wrong = next(name for name in options if name not in ("name", "airfoil"))
    with pytest.raises(
        TypeError, match=rf"'{wrong}'.* Its arguments are: .*\b{valid}\b"
    ):
        cls(**options)


def test_subclass_with_more_arguments():
    """A subclass can pass arguments on, and unexpected ones still raise the error."""

    class MyWing(asb.Wing):
        def __init__(self, my_argument, **kwargs):
            super().__init__(**kwargs)
            self.my_argument = my_argument

    assert MyWing(my_argument=1, name="My wing").copy().my_argument == 1
    with pytest.raises(TypeError, match="Its arguments are: name, xsecs"):
        MyWing(my_argument=1, nam="My wing")


if __name__ == "__main__":
    pytest.main([__file__])
