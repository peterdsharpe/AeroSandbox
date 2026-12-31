import importlib.util
import sys


def lazy_import(name):
    """
    Lazily import a module.

    Parameters
    ----------
    name
        The package name.

    Returns
    -------
    module
        The module itself, to be loaded on first use.

    Examples
    --------
    >>> asb = lazy_import("aerosandbox")  # Runs instantly
    >>> asb.Airfoil("naca2412")  # When this is called, ASB will be loaded.
    """
    if name in sys.modules:  # A second copy would replace the one that is in use
        return sys.modules[name]

    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)
    if spec.loader is None:
        raise ImportError(f"No loader for module {name!r}", name=name)
    loader = importlib.util.LazyLoader(spec.loader)
    spec.loader = loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module
