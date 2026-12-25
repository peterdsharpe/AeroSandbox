"""
Turn unsolved arrays into a graph of CasADi.

Each array becomes one column, with its elements in the order in which CasADi stores a matrix (Fortran's). So changing
between the column and the matrix costs nothing, and the graph is the same as if CasADi's own matrices were used. NumPy
itself says which element goes where when an array is reshaped, indexed or joined: it moves the numbers of the elements.
"""

import collections
import functools
import operator

import casadi as cas
import numpy as np

from aerosandbox.numpy import _unsolved as u

# `Opti` itself uses NumPy's functions on expressions of CasADi. By default, CasADi 3.8 warns about that.
if hasattr(cas.GlobalOptions, "getNumpyMode") and cas.GlobalOptions.getNumpyMode() == 0:
    cas.GlobalOptions.setNumpyMode(-1)

u.Unsolved.reported_class = cas.MX

MOVES = set(
    "getitem put reshape ravel transpose moveaxis swapaxes squeeze expand_dims stack concatenate vstack hstack dstack "
    "column_stack broadcast_to broadcast_arrays tile repeat roll flip flipud fliplr rot90 diag diagonal tril triu "
    "atleast_1d atleast_2d split array_split copy take meshgrid delete".split()
)


def _maximum(x, y):  # `cas.fmax()` would ignore NaN.
    return cas.if_else(x >= y, x, cas.if_else(y > x, y, x + y))


def _minimum(x, y):
    return cas.if_else(x <= y, x, cas.if_else(y < x, y, x + y))


def _mod(x, y):
    out = cas.fmod(x, y)
    return cas.if_else(out * cas.sign(y) < 0, out + y, out)


ELEMENTWISE = {
    **{n: getattr(operator, o) for n, o in dict(add="add", subtract="sub", multiply="mul", divide="truediv", less="lt", less_equal="le", greater="gt", greater_equal="ge", equal="eq", not_equal="ne", negative="neg").items()},
    **{n: getattr(cas, n) for n in "sin cos tan sinh cosh tanh arcsinh arccosh arctanh exp log log10 log1p expm1 sqrt floor ceil sign fmin fmax hypot".split()},
    "power": lambda x, y: x**y, "float_power": lambda x, y: x**y, "square": lambda x: x**2,
    "reciprocal": lambda x: 1 / x, "absolute": cas.fabs, "fabs": cas.fabs, "positive": lambda x: x,
    "arcsin": cas.asin, "arccos": cas.acos, "arctan": cas.atan, "arctan2": cas.atan2,
    "maximum": _maximum, "minimum": _minimum, "where": cas.if_else, "remainder": _mod, "fmod": cas.fmod,
    "floor_divide": lambda x, y: cas.floor(x / y), "cbrt": lambda x: cas.sign(x) * cas.fabs(x) ** (1 / 3),
    "logical_and": cas.logic_and, "logical_or": cas.logic_or, "logical_not": cas.logic_not, "invert": cas.logic_not,
    "bitwise_and": cas.logic_and, "bitwise_or": cas.logic_or,
    "deg2rad": lambda x: x * (np.pi / 180), "radians": lambda x: x * (np.pi / 180),
    "rad2deg": lambda x: x * (180 / np.pi), "degrees": lambda x: x * (180 / np.pi),
    "isnan": lambda x: x != x, "sinc": lambda x: cas.if_else(x == 0, 1, cas.sin(np.pi * x) / (np.pi * x)),
}  # fmt: skip


def _constant(x):
    x = np.asarray(x)
    return float(x.item()) if x.size == 1 else cas.DM(np.asarray(x, float).ravel("F"))


def _shape(x):
    return np.shape(x.value) if type(x) is u.Node else np.shape(x)


def _column(x):
    return x.translation if type(x) is u.Node else _constant(x)


def _matrix(x):
    """Return a matrix of CasADi. (An array with one dimension is a column.)"""
    if type(x) is not u.Node:
        return cas.DM(np.asarray(x, float)) if np.ndim(x) else float(x)
    shape = _shape(x)
    if len(shape) > 2:
        raise ValueError(f"CasADi has no arrays with {len(shape)} dimensions.")
    return cas.reshape(x.translation, *shape) if len(shape) == 2 else x.translation


def _spread(x, shape):  # Broadcast. CasADi does it itself for single numbers.
    own = _shape(x)
    if own == shape or np.prod(own) == 1:
        return _column(x)
    if type(x) is not u.Node:
        return _constant(np.broadcast_to(x, shape))
    if (
        len(shape) == 2
    ):  # Without a list of numbers, which would need as much memory as a result, in each derivative
        if own[-1:] == shape[1:]:  # A row
            return cas.vec(cas.repmat(x.translation, 1, shape[0]).T)
        return cas.vec(cas.repmat(x.translation, 1, shape[1]))
    return _take(x.translation, np.broadcast_to(_numbers(own), shape).ravel("F"))


def _take(column, numbers):  # (CasADi returns a row if the column has one element.)
    return cas.vec(column[numbers.tolist()])


def _numbers(shape, start=0):
    return np.arange(start, start + int(np.prod(shape))).reshape(shape, order="F")


def _move(fn, args, kwargs):
    name = fn.__name__
    if name == "getitem" and u.nodes_of(args[1]):  # The index is computed, too
        if len(_shape(args[0])) != 1 or type(args[1]) is not u.Node:
            raise NotImplementedError(
                "Only 1D tables can be read at an index that depends on variables."
            )
        return cas.MX(_column(args[0]))[args[1].translation]
    columns, start = [], [1]

    def number(x):
        """Number the elements of all arrays, from 1. Zero stands for zeros that functions such as `np.diag` add."""
        columns.append(_column(x))
        start.append(start[-1] + int(np.prod(_shape(x))))
        return _numbers(_shape(x), start[-2])

    if fn is u.put:
        index = u.put(number(args[0]), args[1], number(args[2])).astype(int)
    elif name in ("broadcast_arrays", "meshgrid"):
        index = fn(*map(number, args), **kwargs)
    elif name in u._dispatch.JOINS:
        index = fn([number(x) for x in args[0]], *args[1:], **kwargs)
    else:
        index = fn(number(args[0]), *args[1:], **kwargs)
    everything = columns[0] if len(columns) == 1 else cas.vertcat(*columns)

    def read(numbers):
        numbers = np.ravel(numbers, "F")
        if np.array_equal(numbers, np.arange(1, start[-1])):
            return everything  # Only the shape changes
        if numbers.size and numbers.min() == 0:
            return _take(cas.vertcat(0, everything), numbers)
        return _take(everything, numbers - 1)

    return [read(i) for i in index] if isinstance(index, (list, tuple)) else read(index)


def _matmul(a, b):
    if max(len(_shape(a)), len(_shape(b))) > 2:
        raise NotImplementedError("Products of stacked matrices")
    a, b = (_matrix(a).T if len(_shape(a)) == 1 else _matrix(a)), _matrix(b)
    return cas.vec(a @ b)


def _reduce(x, axis, along):
    """Apply `along`, which works on each column of a matrix, along one or more axes."""
    shape = _shape(x)
    n = len(shape)
    if axis is None or n <= 1:
        return along(_column(x))
    axes = [a % n for a in (axis if isinstance(axis, tuple) else (axis,))]
    if n == 2 and axes == [0]:
        return along(_matrix(x)).T
    order = axes + [a for a in range(n) if a not in axes]
    index = _numbers(shape).transpose(order).ravel("F")
    return along(
        cas.reshape(
            _take(_column(x), index), int(np.prod([shape[a] for a in axes])), -1
        )
    ).T


def _each_column(f):
    return lambda x: cas.horzcat(*map(f, cas.horzsplit(x)))


REDUCTIONS = {
    "sum": cas.sum1, "max": _each_column(cas.mmax), "amax": _each_column(cas.mmax),
    "min": _each_column(cas.mmin), "amin": _each_column(cas.mmin),
    "prod": _each_column(lambda x: functools.reduce(operator.mul, cas.vertsplit(x))),
    "any": lambda x: cas.sum1(x != 0) > 0, "all": lambda x: cas.sum1(x == 0) == 0,
}  # fmt: skip


def _interp(x, xp, fp):
    if type(x) is u.Node or type(xp) is u.Node:
        table = cas.interpolant(
            "cs_interp", "linear", [int(np.prod(_shape(xp)))], 1, {"inline": True}
        )
        xp = cas.MX(_column(xp))
        x = _column(x)
        x = cas.if_else(x < xp[0], xp[0], cas.if_else(x > xp[-1], xp[-1], x))
        return table(cas.MX(x).T, xp, _column(fp)).T
    # The result is linear in `fp`, with weights for the two data points around each `x`. NumPy finds these: it
    # interpolates the index of the data points.
    import scipy.sparse

    index = np.interp(np.ravel(x, "F"), xp, np.arange(len(xp)))
    weight = index - np.floor(index)  # Stays NaN if `x` is NaN
    index = np.nan_to_num(index)
    rows = np.tile(np.arange(len(index)), 2)
    columns = np.concatenate([np.floor(index), np.ceil(index)]).astype(int)
    weights = scipy.sparse.csc_matrix(
        (np.concatenate([1 - weight, weight]), (rows, columns)),
        shape=(len(index), len(xp)),
    )
    return cas.DM(weights) @ _column(fp)


def _cumsum(x, axis=None):
    n = len(_shape(x))
    if axis is None and n > 1:
        return cas.cumsum(_column(x)[_numbers(_shape(x)).ravel("C").tolist()])
    return cas.vec(cas.cumsum(_matrix(x), 0 if axis is None else axis % n))


def _det(A):
    symbol = cas.SX.sym("A", *_shape(A))
    return cas.Function("det", [symbol], [cas.det(symbol)])(_matrix(A))


OTHERS = {
    "matmul": _matmul,
    "solve": lambda a, b: cas.vec(cas.solve(cas.MX(_matrix(a)), cas.MX(_matrix(b)))),
    "inv": lambda a: cas.vec(cas.inv(_matrix(a))),
    "pinv": lambda a: cas.vec(cas.pinv(_matrix(a))),
    "det": _det,
    "cumsum": _cumsum,
    "_interp_plain": _interp,
}


def _translate(node):
    fn, args, kwargs = node.fn, node.args, node.kwargs
    name = fn.__name__
    if isinstance(fn, u.Operation):
        get = functools.partial(
            u.tree, lambda x: _matrix(x) if type(x) is u.Node else x
        )
        result = fn.to_casadi(*get(args), **get(kwargs))
        return cas.vec(result)
    if (
        name == "getitem"
        and type(args[0]) is u.Node
        and isinstance(args[0].value, (list, tuple))
    ):
        return args[0].translation[args[1]]
    unknown = kwargs.keys() - {"axis", "keepdims", "dtype"}
    if name in ELEMENTWISE | REDUCTIONS and (unknown or len(args) > 3):
        raise NotImplementedError(
            f"`np.{name}()` does not work with these arguments in an optimization yet: {sorted(unknown)}."
        )
    if name in ELEMENTWISE:
        shape = np.shape(node.value)
        if name == "add" and np.asarray(node.value).dtype == bool:
            name = "logical_or"  # In NumPy, True + True is True
        return ELEMENTWISE[name](*[_spread(x, shape) for x in args])
    if name in MOVES:
        return _move(fn, args, kwargs)
    if name in REDUCTIONS:
        return _reduce(
            args[0],
            kwargs.get("axis", args[1] if len(args) > 1 else None),
            REDUCTIONS[name],
        )
    if name in OTHERS:
        return OTHERS[name](*args, **kwargs)
    raise NotImplementedError(
        f"`np.{name}()` does not work with CasADi yet, so the optimizer cannot use it."
    )


def to_casadi(x, flat=False):
    """Return an unsolved array, or a list that contains some, as a matrix of CasADi. Anything else stays."""
    x = u.as_array(x)
    if type(x) is not u.Unsolved:
        return x
    for node in u.in_order(x, is_done=lambda n: n.translation is not None):
        if node.fn is None:
            raise ValueError(
                "This depends on something that belongs to no `Opti` problem."
            )
        node.translation = _translate(node)
    if type(x.node.translation) is not cas.MX:
        x.node.translation = cas.MX(x.node.translation)
    return x.node.translation if flat else _matrix(x.node)


# What an expression with constant derivatives may contain, so that it is a sum of multiples of its variables. (The
# derivatives of `floor(x)` or `x > 1` are constant, too.)
ARITHMETIC = {
    getattr(cas, f"OP_{name}")
    for name in "INPUT OUTPUT CONST ASSIGN ADD SUB MUL DIV NEG TWICE SQ INV".split()
}


def known_value(x: u.Unsolved, n_steps: int = 200) -> np.ndarray | None:
    """
    Return the value of an array if its formula shows that it does not depend on unknowns, and None otherwise.

    This looks at the last steps of the formula only, so that it takes no longer for the result of a long calculation.
    """
    ### Find these steps. Everything before them, such as the variables, can have any value.
    steps, queue = set(), collections.deque(u.nodes_of(x))
    while queue and len(steps) < n_steps:
        node = queue.popleft()
        if node not in steps and _is_simple(node):
            steps.add(node)
            queue.extend(u.nodes_of([node.args, node.kwargs]))

    depth = cas.SX.get_max_depth()
    cas.SX.set_max_depth(5)  # Also if the same formula was written twice
    try:
        ### Repeat them with a symbol for each number that comes before them. CasADi simplifies scalar formulas.
        symbols, copies = [], {}

        def make_symbol(value):
            symbols.append(cas.SX.sym("x", int(np.prod(np.shape(value)))))
            return symbols[-1]

        def copy(node):
            if node not in copies:
                if isinstance(node.value, (list, tuple)):  # As from `np.split()`
                    translation = [make_symbol(part) for part in node.value]
                else:
                    translation = make_symbol(node.value)
                copies[node] = u.Node(node.value, translation=translation)
            return copies[node]

        def copy_nodes(x):
            return u.tree(lambda i: copy(i) if type(i) is u.Node else i, x)

        for node in u.in_order(x, is_done=lambda n: n not in steps):
            step = u.Node(
                node.value, node.fn, copy_nodes(node.args), copy_nodes(node.kwargs)
            )
            step.translation = _translate(step)
            copies[node] = step
        column = cas.SX(copy(x.node).translation)

        ### In sums, such as `0.7 * x - 0.5 * x - 0.2 * x`, only the derivatives simplify to numbers
        f = cas.Function("f", symbols, [column])
        operations = [f.instruction_id(i) for i in range(f.n_instructions())]
        if not column.is_constant() and ARITHMETIC.issuperset(operations):
            slopes = cas.jacobian(column, cas.veccat(*symbols))
            constants = [
                abs(f.instruction_constant(i))
                for i, operation in enumerate(operations)
                if operation == cas.OP_CONST
            ]
            limit = 1e-12 * min([1, *filter(None, constants)])
            if slopes.is_constant() and np.all(np.abs(cas.DM(slopes)) <= limit):
                column = cas.substitute(column, cas.veccat(*symbols), 0)
    finally:
        cas.SX.set_max_depth(depth)
    if not column.is_constant():
        return None
    return cas.DM(column).full().reshape(x.shape, order="F").astype(x.dtype)[()]


def _is_simple(node: u.Node) -> bool:
    """Return whether CasADi has a scalar formula for a step."""
    if node.fn is None or isinstance(node.fn, u.Operation):
        return False
    name = node.fn.__name__
    if name in MOVES:
        return not (name == "getitem" and u.nodes_of(node.args[1]))
    others = ELEMENTWISE.keys() | REDUCTIONS.keys() | {"matmul", "cumsum"}
    return name in others and node.kwargs.keys() <= {"axis", "keepdims"}


def adopt(x: cas.MX | cas.DM) -> u.Unsolved | np.ndarray:
    """Turn a matrix of CasADi into an array. A column gets one dimension, and a single number none."""
    if isinstance(x, cas.SX):
        raise TypeError(
            "`aerosandbox.numpy` takes variables of CasADi's type `MX`, but not `SX`."
        )
    rows, columns = x.shape
    shape = (
        (rows, columns)
        if columns > 1 and rows > 1
        else (rows * columns,)
        if rows * columns != 1
        else ()
    )
    if isinstance(x, cas.DM):
        return x.full().reshape(shape)[()]
    return from_casadi(x, np.full(shape, np.nan), name="expression of CasADi")


def from_casadi(expression, value, name=None) -> u.Unsolved:
    """Return an unsolved array with the elements of a CasADi expression, and the shape of `value`, its initial guess."""
    return u.Unsolved(
        u.Node(
            np.array(value, float)[()],
            name=name,
            translation=cas.vec(cas.MX(expression)),
        )
    )


##### Graphs for functions of `aerosandbox.numpy`


@functools.lru_cache(maxsize=16)
def make_interpolant(
    axes: tuple[bytes, ...], values: bytes, degree: int
) -> cas.Function:
    """Return a function that interpolates in a table, see `aerosandbox.numpy.interpolate`."""
    if degree == 1:
        return cas.interpolant(
            "interpolant",
            "linear",
            [np.frombuffer(axis) for axis in axes],
            np.frombuffer(values),
        )
    from aerosandbox.numpy.interpolate import _get_spline

    knots, coefficients = _get_spline(axes, values, degree)
    return cas.Function.bspline(
        "interpolant", knots, coefficients.ravel("F"), [degree] * len(knots), 1
    )


def solve_ode(
    rates, t: u.Unsolved, y: u.Unsolved, y0, t0, tf, fractions: np.ndarray
) -> cas.MX:
    """Integrate `rates`, which depend on `t` and `y`, and return `y` at some fractions of the time from `t0` to `tf`."""
    fraction, state = cas.MX.sym("fraction"), cas.MX.sym("state", y.size)
    t.node.translation, y.node.translation = t0 + (tf - t0) * fraction, state
    ode = to_casadi(rates) * (tf - t0)
    # CasADi 3.8 crashes if the rates do not depend on the state
    ode = ode + 1e-100 * state
    parameters = [
        x
        for x in cas.symvar(ode)
        if not cas.is_equal(x, fraction) and not cas.is_equal(x, state)
    ]
    problem = {"x": state, "p": cas.vertcat(*parameters), "t": fraction, "ode": ode}
    options = {"abstol": 1e-8, "reltol": 1e-6}
    integrator = cas.integrator("integrator", "cvodes", problem, 0, fractions, options)
    return integrator(x0=y0, p=cas.vertcat(*parameters))["xf"]
