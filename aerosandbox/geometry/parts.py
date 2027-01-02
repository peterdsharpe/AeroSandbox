"""
An airplane as a tree of parts.

Each part (a `Wing`, a `Fuselage`, a `Propulsor`, a `Volume`, or a `Group`) has a `frame`: where it sits in its parent,
and how it is turned there. Its `parts` follow it: a rotor on a nacelle on a tilting wing, a wheel on a gear leg that
folds. The analyses, mass properties, drawings, meshes and exports never see the tree: an airplane gives them its parts
placed in airplane axes, without frames or children (`airplane.wings`, `.fuselages`, `.propulsors`, `.volumes`).

A kind of part takes part in the tree with two methods: `_placed(pose, mirror, parent)`, which returns its copies in
airplane axes (itself and, if `mirror`, its mirror image about the airplane's XZ plane), and `_frame_on(on)` if other
parts may be attached `On` it. A kind of part whose volumes its parent defines (`mfg.WingStructure`, under a wing) has
`_volumes_in(parent, pose, mirror, kind, out)`, which places them when volumes are placed; placing the whole tree places
it as one part, whose `_placed_volumes()` builds them when they are read (see `_of_kind()`).
"""

import weakref
from typing import Any, Literal, NamedTuple, Sequence, TYPE_CHECKING

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox._renamed import with_guide
from aerosandbox.numpy.typing import Scalar
from aerosandbox.common import (
    AeroSandboxObject,
    _copy,
    _make,
    _add_read_only,
    _is_read_only,
    _ReadOnlyDict,
    _ReadOnlyList,
    _Default,
)

if TYPE_CHECKING:
    from aerosandbox.weights.mass_properties import MassProperties

_FLIP = onp.array([1.0, -1.0, 1.0])  # The mirror image about the XZ plane
_AXES = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}


##### Frames


def _vector(v):
    """A vector of 3 numbers (or a batch of them, (..., 3)) as an array, also if its items are variables or tensors."""
    if isinstance(v, str):
        v = _AXES[v]
    if isinstance(v, (list, tuple)):
        if all(isinstance(c, (int, float)) for c in v):
            return np.array(v, dtype=float)
        return np.stack([c + 0.0 for c in v], axis=-1)
    return v


def _apply(R, v):
    """R @ v, for matrices (..., 3, 3) and vectors (..., 3) with any batch axes in front."""
    return np.sum(R * v[..., None, :], axis=-1)


def _matmul(A, B):
    """A @ B, for matrices (..., 3, 3) with any batch axes in front."""
    return np.sum(A[..., :, :, None] * B[..., None, :, :], axis=-2)


def _rotation(axis, angle_deg):
    """
    The matrix (..., 3, 3) of a turn by `angle_deg` [degrees] about `axis` ("x", "y", "z", or a vector (..., 3)), by the
    right-hand rule. Batch axes of the angle and the axis lead. Smooth in both, so either may be a variable or a tensor.
    """
    u = _vector(axis)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    s, c = np.sind(angle_deg), np.cosd(angle_deg)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    t = 1 - c
    # Rodrigues: c I + s [u]x + (1 - c) u u^T, by rows, without writes into arrays, so that it works for every library
    rows = [
        [c + t * x * x, t * x * y - s * z, t * x * z + s * y],
        [t * y * x + s * z, c + t * y * y, t * y * z - s * x],
        [t * z * x - s * y, t * z * y + s * x, c + t * z * z],
    ]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


class _Pose(NamedTuple):
    """
    Where a part's own axes are, in its parent's or in airplane axes: their origin `xyz` (..., 3), and the axes as the
    columns of `axes` (..., 3, 3), or None if they are not turned (so that a part that is only moved stays bit for bit
    the same as one written there by hand).
    """

    xyz: Any
    axes: Any = None

    def apply(self, point):
        """A point given in these axes, in the outer ones."""
        return self.xyz + (point if self.axes is None else _apply(self.axes, point))

    def turn(self, direction):
        """A direction given in these axes, in the outer ones."""
        return direction if self.axes is None else _apply(self.axes, direction)


def _compose(outer: _Pose | None, inner: _Pose) -> _Pose:
    """The pose `inner`, given in the axes of `outer`, in the axes that `outer` is given in."""
    if outer is None:
        return inner
    if inner is None:
        return outer
    if outer.axes is None:
        return _Pose(outer.xyz + inner.xyz, inner.axes)
    axes = outer.axes if inner.axes is None else _matmul(outer.axes, inner.axes)
    return _Pose(outer.apply(inner.xyz), axes)


class On(AeroSandboxObject):
    """
    A place on the parent part, to attach a part to (`asb.Frame(on=asb.On(...))`). It is found anew each time the
    airplane is placed, so it follows the parent when that changes.

    On a wing: `span_fraction` from its first (0) to its last cross-section (1), by the length of its leading edge
    across the span; `x_over_c` from the leading (0) to the trailing edge (1), as a fraction of the chord; `side`:
    "chord" (the chord line), "camber" (the mean camber line), "upper" or "lower" (the surfaces). The part's axes there
    are the wing's: x along the twisted chord, z normal to the wing, y = z × x, along the span.

    `span_fraction` and `x_over_c` may be optimization variables or tensors; for a batch, see `Frame`.
    """

    def __init__(
        self,
        span_fraction: Scalar,
        x_over_c: Scalar = 0.0,
        *,
        side: Literal["chord", "camber", "upper", "lower"] = "chord",
    ):
        if side not in ("chord", "camber", "upper", "lower"):
            raise ValueError(
                f'`side` must be "chord", "camber", "upper" or "lower", not {side!r}.'
            )
        self.span_fraction = span_fraction
        self.x_over_c = x_over_c
        self.side = side

    def __repr__(self) -> str:
        return f"On(span_fraction={self.span_fraction}, x_over_c={self.x_over_c}, side={self.side!r})"


class Frame(AeroSandboxObject):
    """
    Where a part sits in its parent: turned by `angle_deg` about the line along `axis` through the point `about`, then
    moved by `xyz`. All of these are in the parent's axes, or with `on`, in the parent's axes at that place on it (see
    `On`): a nacelle at the tip of a wing, tilted about the wing's own span axis there.

    One turn per frame: for two, put the part in a `Group` with the other turn.

    Parameters
    ----------
    xyz : array-like
        How far the part is moved [m], after the turn: [x, y, z].
    axis : str | array-like | None
        The axis of the turn: "x", "y", "z", or a vector [x, y, z]. None (the default): not turned.
    angle_deg : float
        The angle of the turn [degrees], by the right-hand rule about `axis`.
    about : array-like
        A point on the axis of the turn [m]: a hinge. Default: the origin of the parent's axes (or of `on`).
    on : On | None
        A place on the parent to attach the part to. None (the default): the parent's own origin and axes.

    Angles, positions, and places may be optimization variables, tensors of PyTorch, or arrays of JAX. A batch of them
    (batch axes first) places the parts of a batch of airplanes, but areas and analyses need one airplane: for many,
    run a function of one airplane with `torch.vmap()` or `jax.vmap()`, as in the guide "Thousands of different
    airplanes at once".
    """

    def __init__(
        self,
        xyz=(0.0, 0.0, 0.0),
        *,
        axis=None,
        angle_deg=0.0,
        about=(0.0, 0.0, 0.0),
        on: On | None = None,
    ):
        if axis is None and not (
            isinstance(angle_deg, (int, float)) and angle_deg == 0
        ):
            raise ValueError(
                "A `Frame` with an `angle_deg` needs an `axis` to turn about."
            )
        self.xyz = xyz
        self.axis = axis
        self.angle_deg = angle_deg
        self.about = about
        self.on = on

    def __repr__(self) -> str:
        turn = (
            ""
            if self.axis is None
            else f", axis={self.axis!r}, angle_deg={self.angle_deg}"
        )
        return (
            f"Frame(xyz={self.xyz}{turn}{'' if self.on is None else f', on={self.on}'})"
        )

    def _pose(self, parent) -> _Pose:
        """This frame in the parent's axes."""
        xyz = _vector(self.xyz)
        if self.axis is None:
            pose = _Pose(xyz)
        else:
            axes = _rotation(self.axis, self.angle_deg)
            about = _vector(self.about)
            pose = _Pose(xyz + about - _apply(axes, about), axes)
        if self.on is not None:
            if not hasattr(parent, "_frame_on"):
                raise TypeError(
                    f"A part is attached `On` a {type(parent).__name__}, but parts can only be attached `On` a Wing. "
                    "Give its place as `Frame(xyz=...)` instead."
                )
            pose = _compose(parent._frame_on(self.on), pose)
        return pose


class Group(AeroSandboxObject):
    """
    A frame without a shape, to move or turn some parts together: the hinge of a landing gear leg, a mount that tilts.

    Parameters
    ----------
    name : str
        A name.
    frame : Frame | None
        Where the group sits in its parent.
    parts : list
        The parts that follow it.
    symmetric : bool | None
        Whether the group and its parts also have a mirror image about the airplane's XZ plane. None (the default):
        as its parent.
    """

    def __init__(
        self,
        name: str = "Untitled",
        *,
        frame: Frame | None = None,
        parts: Sequence | None = None,
        symmetric: bool | None = None,
    ):
        self.name = name
        self.frame = frame
        self.parts = list(parts or [])
        self.symmetric = symmetric

    symmetric = _Default(lambda self: False, compared_as_given=True)  # Not given (None): as its parent part

    def __repr__(self) -> str:
        return f"Group '{self.name}' ({len(self.parts)} parts)"

    def _placed(self, pose, mirror, parent) -> list:
        return []  # Nothing to see


##### Placing a tree in airplane axes


def _make_read_only(part) -> None:
    """
    Make a placed copy read-only: it and the objects in it raise an error when changed, and so do their lists,
    dictionaries, and NumPy arrays. A copy shares nothing with others, so this needs no memory of what it has seen.
    """
    pending = [part]
    while pending:
        x = pending.pop()
        if _is_read_only(x):
            continue
        _add_read_only(x)
        attributes = x.__dict__
        for name, value in attributes.items():
            kind = type(value)
            if kind is list:
                attributes[name] = value = _ReadOnlyList(value)
            elif kind is dict:
                attributes[name] = value = _ReadOnlyDict(value)
            elif kind is onp.ndarray:
                value.flags.writeable = False
                continue
            elif isinstance(value, AeroSandboxObject):
                pending.append(value)
                continue
            else:
                continue
            _add_objects(value, pending)


def _add_objects(x, pending: list) -> None:
    """Add the AeroSandbox objects in a list or dictionary (also in those within it) to `pending`."""
    for item in x.values() if isinstance(x, dict) else x:
        if isinstance(item, AeroSandboxObject):
            pending.append(item)
        elif isinstance(item, (list, tuple, dict)):
            _add_objects(item, pending)


# The ids of the objects and arrays that the placement under way made (see `_place()`): the only ones that `_put()` may
# change. None: no placement is under way.
_made: set | None = None


def _copy_without_tree(part):
    """A read-only copy of a part that shares nothing with it, without its frame and its children; see `_put()`."""
    shallow = _make(type(part))
    shallow.__dict__.update(
        {k: v for k, v in vars(part).items() if k not in ("frame", "parts")}
    )
    return _made_copy(shallow)


def _frozen_copy(part):
    """A read-only copy of a placed part, such as for its mirror image; see `_put()`."""
    return _made_copy(part)


def _made_copy(part):
    copies = {}
    new = _copy(part, copies, freeze=True)
    if _made is not None:
        _made.update(id(x) for x in copies.values())
    return new


def _put(obj, name: str, value) -> None:
    """
    Set an attribute of a new read-only copy, while it is placed. The value must be new, too: it is frozen. Only what
    this placement made can be set: any other read-only part may be shared by others, such as an analysis.
    """
    if _made is None or id(obj) not in _made:
        raise RuntimeError(
            f"A placement may only change the copies that it made, but not this {type(obj).__name__}."
        )
    value = np.adopt(value)
    if type(value) is onp.ndarray:
        value.flags.writeable = False
    elif isinstance(value, AeroSandboxObject):
        _make_read_only(value)
    obj.__dict__[name] = value


# The part that each placed copy was placed from, while the copy lives: id of the copy -> (weak reference to it, part)
_sources = {}


def _source(part):
    """The part that a placed copy was placed from (such as a wing of `airplane.parts`), or else the part itself."""
    entry = _sources.get(id(part))
    return entry[1] if entry is not None and entry[0]() is part else part


def _forget(reference, key) -> None:
    entry = _sources.get(key)
    if entry is not None and entry[0] is reference:
        del _sources[key]


def _symmetric_as_given(part) -> bool | None:
    """A part's `symmetric` as given: None (not given) follows its parent, which `wing.symmetric` reads as False."""
    return vars(part).get("symmetric", getattr(type(part), "symmetric", None))


def _place(parts, kind=None, parent=None, pose=None, mirror=False, out=None) -> list:
    """
    Every part of a tree in airplane axes, depth first, each followed by its mirror image if it has one; with `kind`,
    only those of that kind (the others are placed only as far as their children need).
    """
    out = [] if out is None else out
    for part in parts:
        here = pose
        frame = getattr(part, "frame", None)
        if frame is not None:
            here = _compose(pose, frame._pose(parent))
        symmetric = _symmetric_as_given(part)
        mirrored = mirror if symmetric is None else bool(symmetric)
        if kind is None or isinstance(part, kind):
            source = _source(part)
            for copy in part._placed(here, mirrored, parent):
                key = id(copy)
                _sources[key] = (
                    weakref.ref(copy, lambda r, k=key: _forget(r, k)),
                    source,
                )
                out.append(copy)
        # A kind of part whose volumes its parent defines, such as a structure: built only when volumes are placed.
        # Placing the whole tree places it as one part, which builds them when they are read (see `_of_kind()`).
        if hasattr(part, "_volumes_in") and kind is not None and issubclass(Volume, kind):
            part._volumes_in(parent, here, mirrored, kind, out)
        children = getattr(part, "parts", ())
        if children:
            _place(children, kind, part, here, mirrored, out)
    return out


class _PlacedParts(tuple):
    """The placed parts of an airplane, such as `airplane.wings`: a tuple, whose errors say how to change the parts."""

    def _refuse(self, *args, **kwargs):
        error = TypeError(
            "The parts of an airplane by kind, such as `airplane.wings`, are a tuple of read-only copies, placed in "
            "airplane axes. To add or remove a part, change `airplane.parts` (or a part's `parts`), or on an airplane "
            "without frames or children, set `airplane.wings = [...]`."
        )
        raise with_guide(error)

    append = extend = insert = pop = remove = clear = __setitem__ = __delitem__ = (
        _refuse
    )


def _placed_parts(parts, kind=None, pose=None) -> list:
    """The parts of a tree (of a kind) in airplane axes (or placed by `pose`, a `_Pose`), as read-only copies that share
    nothing with it."""
    global _made
    outer = _made
    _made = set() if outer is None else outer
    try:
        return _place(parts, kind, pose=pose)
    finally:
        _made = outer


def _builds_volumes(part, kind) -> bool:
    """Whether a placed part builds volumes of this kind when they are read: a placed structure, for `Volume`."""
    return hasattr(part, "_placed_volumes") and issubclass(Volume, kind)


def _of_kind(placed, kind) -> list:
    """
    The parts of a kind among parts placed in airplane axes. A placed structure gives its volumes, built now from the
    wing that it was placed with (so with unknowns, its error of `numbers_only()`): it is never left out.
    """
    out = []
    for part in placed:
        if isinstance(part, kind):
            out.append(part)
        if _builds_volumes(part, kind):
            out.extend(part._placed_volumes())
    return out


def _placed_structure_volumes(structure, pose, mirror: bool) -> list:
    """The volumes of a structure placed at `pose` (see `_place()`), built from the wing that it was placed with."""
    global _made
    outer = _made
    _made = set() if outer is None else outer
    try:
        return _place(structure._parts_in(structure._wing), Volume, structure, pose, mirror)
    finally:
        _made = outer


def _as_placed(new, old):
    """`new`, a changed copy of the placed part `old` (or `old` itself), as a placed part of the same part as `old`."""
    if new is not old:
        _make_read_only(new)
        key = id(new)
        _sources[key] = (weakref.ref(new, lambda r, k=key: _forget(r, k)), _source(old))
    return new


def _is_as_given(part) -> bool:
    """
    Whether a part placed in airplane axes has the numbers of the part as given: no frame, children, or image, and not
    a smooth loft (which is placed as its straight pieces).
    """
    return (
        getattr(part, "frame", None) is None
        and not getattr(part, "parts", ())
        and not (getattr(part, "symmetric", None) and not hasattr(part, "_frame_on"))
        and not isinstance(part, Group)
        and not (isinstance(part, Volume) and isinstance(part.shape, SparBox))
        and getattr(part, "loft", "straight") == "straight"
    )


def _walk(parts):
    """Every part of a tree as it was given (not placed), depth first."""
    for part in parts:
        yield part
        yield from _walk(getattr(part, "parts", ()))


def _is_flat(parts) -> bool:
    """Whether no part has a frame or children, so that each part is already in airplane axes."""
    return all(
        getattr(part, "frame", None) is None and not getattr(part, "parts", ())
        for part in parts
    )


##### Volumes: what the air never sees


class Volume(AeroSandboxObject):
    """
    A space in the airplane that the air never sees: a payload bay, a battery, a fuel tank, room kept free for a pilot.

    It has a volume, a mass (`mass`, or `density` times its volume, or none), mass properties, a signed distance, and a
    mesh, and it is drawn. The aerodynamics, `closed_surface()`, and the aerodynamic exports leave it out.

    Parameters
    ----------
    name : str
        A name.
    shape : Box | Cylinder | Ellipsoid | Mesh | SparBox | Extrusion | Sweep | BRep | FormedSheet
        Its shape, in its own axes.
    mass : float | None
        Its mass [kg]. Give this or `density`, or neither for a volume without mass (a space kept free). It overrides
        the density of `stock`, as for a bought part, or a printed one at partial infill.
    density : float | None
        Its mass per volume [kg/m^3].
    frame : Frame | None
        Where it sits in its parent.
    parts : list
        The parts that follow it.
    symmetric : bool | None
        Whether it also has a mirror image about the airplane's XZ plane. None (the default): as its parent. With
        `True`, its `volume()` and `mass_properties()` include the mirror image, as a symmetric wing's do; `mass` is
        that of each. The airplane's totals count each once: `airplane.volumes` has the two as parts of their own.
    color : str | tuple | None
        Its color in drawings. Default: that of `stock`.
    stock : aerosandbox.manufacturing.Stock | None
        What it is made from, which gives its density and color: give this or `density`.
        Experimental: may change in any 5.x release.
    group : str | None
        What the part is, such as "rib" or "spar_cap", for the bill of materials and the mass check.
    """

    def __init__(
        self,
        name: str = "Untitled",
        shape=None,
        *,
        mass: float | None = None,
        density: float | None = None,
        frame: Frame | None = None,
        parts: Sequence | None = None,
        symmetric: bool | None = None,
        color: str | tuple | None = None,
        stock=None,
        group: str | None = None,
    ):
        if shape is None:
            raise ValueError(
                "A `Volume` needs a `shape`, such as `asb.Box([1, 0.5, 0.5])`."
            )
        if mass is not None and density is not None:
            raise ValueError("Give a `Volume` a `mass` or a `density`, not both.")
        if stock is not None and density is not None:
            raise ValueError("Give a `Volume` a `stock` or a `density`, not both.")
        self.name = name
        self.shape = shape
        self.mass = mass
        self.density = density
        self.frame = frame
        self.parts: list = list(parts or [])
        self.symmetric = symmetric
        self.color = color
        self.stock = stock
        self.group = group

    # Objects as placed have no frame and no children
    frame = None
    parts = ()
    # Where its own axes are in airplane axes, once placed; at first, airplane axes
    _xyz: Any = None
    _axes: Any = None
    stock = None
    group = None
    color = _Default(lambda self: None if self.stock is None else self.stock.color)
    symmetric = _Default(lambda self: False, compared_as_given=True)  # Not given (None): as its parent part
    _mirrored = False  # Whether its axes are a mirror image, which turns the faces of its mesh inside out
    _private_data = ("_xyz", "_axes", "_mirrored")  # What files hold of these; see `AeroSandboxObject`

    def __repr__(self) -> str:
        return f"Volume '{self.name}' ({type(self.shape).__name__})"

    def _get_shape(self):
        if isinstance(self.shape, SparBox):
            raise ValueError(
                f"The shape of the volume '{self.name}' is a `SparBox`, which its parent wing defines. Use the volume "
                "as placed in the airplane: `airplane.volumes`."
            )
        return self.shape

    def _to_own_axes(self, points):
        if self._xyz is None:
            return points
        return np.sum((points - self._xyz)[..., :, None] * self._axes, axis=-2)

    def volume(self):
        """The volume [m^3], with that of its mirror image if `symmetric`."""
        volume = self._get_shape().volume()
        return 2 * volume if self.symmetric else volume

    def mass_properties(self) -> "MassProperties":
        """
        The mass, center of gravity and inertia, in airplane axes once placed; see `asb.MassProperties`. If `symmetric`,
        with its mirror image about the XZ plane of these axes.
        """
        from aerosandbox.weights.mass_properties import MassProperties
        from aerosandbox.weights.mass_properties_of_shapes import _with_mirror_image

        shape = self._get_shape()
        if self.mass is not None:
            mass = self.mass
        elif self.density is not None:
            mass = self.density * shape.volume()
        elif self.stock is not None:
            mass = self.stock.density * shape.volume()
        else:
            mass = 0.0
        center = shape._centroid()
        inertia = shape._inertia_per_mass()
        if self._xyz is not None:
            center = self._xyz + _apply(self._axes, center)
            inertia = _matmul(
                _matmul(self._axes, inertia), np.swapaxes(self._axes, -1, -2)
            )
        inertia = mass * inertia
        mass_props = MassProperties(
            mass=mass,
            x_cg=center[..., 0],
            y_cg=center[..., 1],
            z_cg=center[..., 2],
            Ixx=inertia[..., 0, 0],
            Iyy=inertia[..., 1, 1],
            Izz=inertia[..., 2, 2],
            Ixy=inertia[..., 0, 1],
            Iyz=inertia[..., 1, 2],
            Ixz=inertia[..., 0, 2],
        )
        return _with_mirror_image(mass_props) if self.symmetric else mass_props

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """
        A mesh of triangles of its surface, whose faces point out: points (n, 3) [m] and faces (m, 3) (indices of the
        points), in airplane axes once placed.
        """
        points, faces = self._get_shape().mesh()
        if self._xyz is None:
            return points, faces
        if self._mirrored:
            faces = faces[:, ::-1]
        return self._xyz + np.sum(points[..., None, :] * self._axes, axis=-1), faces

    def signed_distance(self, points):
        """
        The distance from points (..., 3) [m] to its surface [m]: negative inside, positive outside. Its derivatives by
        the points and by the volume's own numbers (size, frame) are exact. It has kinks where two points of the surface
        are equally near, which belong to the distance: along the edges and corners of a box or a mesh, the rims of a
        cylinder, and inside, midway between faces. For several volumes, constrain the distance to each one (see
        `Airplane.signed_distance()`), not their minimum, which has a kink where two are equally near.
        """
        return self._get_shape().signed_distance(self._to_own_axes(np.adopt(points)))

    def _placed(self, pose, mirror, parent) -> list:
        new = _copy_without_tree(self)
        if isinstance(self.shape, SparBox):
            _put(new, "shape", self.shape._mesh_in(parent, self.name))
        if pose is not None:
            _put(
                new, "_xyz", pose.xyz + 0.0
            )  # Not the array of a frame, which the user may change
            _put(new, "_axes", np.eye(3) if pose.axes is None else pose.axes + 0.0)
        _put(new, "symmetric", False)
        if not mirror:
            return [new]
        image = _frozen_copy(new)
        _put(image, "_xyz", (0.0 if new._xyz is None else new._xyz) * _FLIP)
        _put(
            image,
            "_axes",
            (np.eye(3) if new._axes is None else new._axes) * _FLIP[:, None],
        )
        _put(image, "_mirrored", not new._mirrored)
        return [new, image]


class Box(AeroSandboxObject):
    """A box of `size` [length along x, width along y, height along z] [m], centered on the origin of its axes."""

    def __init__(self, size):
        self.size = size

    def volume(self):
        x, y, z = _components(self.size)
        return x * y * z

    def _centroid(self):
        return np.zeros(3)

    def _inertia_per_mass(self):
        x, y, z = _components(self.size)
        return _diagonal((y**2 + z**2) / 12, (x**2 + z**2) / 12, (x**2 + y**2) / 12)

    def mesh(self):
        corners = onp.array(
            [[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)]
        )
        faces = onp.array(
            [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        )  # fmt: skip
        return corners * _vector(self.size), faces

    def signed_distance(self, points):
        q = np.abs(points) - _vector(self.size) / 2
        outside = _smooth_norm(np.maximum(q, 0))
        return outside + np.minimum(np.max(q, axis=-1), 0)


class Cylinder(AeroSandboxObject):
    """A cylinder of `radius` and `length` [m] along the x-axis of its axes, centered on their origin."""

    def __init__(self, radius, length):
        self.radius = radius
        self.length = length

    def volume(self):
        return np.pi * self.radius**2 * self.length

    def _centroid(self):
        return np.zeros(3)

    def _inertia_per_mass(self):
        r, length = self.radius, self.length
        across = (3 * r**2 + length**2) / 12
        return _diagonal(r**2 / 2 + 0 * length, across, across)

    def mesh(self, *, n: int = 32):
        theta = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
        ring = onp.stack([0 * theta, onp.cos(theta), onp.sin(theta)], axis=-1)
        scale = np.stack([self.length / 2 + 0 * self.radius, self.radius, self.radius])
        points = np.concatenate([ring - [1, 0, 0], ring + [1, 0, 0]], axis=0) * scale
        i = onp.arange(n)
        j = (i + 1) % n
        sides = onp.concatenate(
            [onp.stack([i, j, j + n], 1), onp.stack([i, j + n, i + n], 1)]
        )
        fan = i[1:-1]
        ends = onp.concatenate(
            [
                onp.stack([0 * fan, fan + 1, fan], 1),
                onp.stack([0 * fan + n, fan + n, fan + 1 + n], 1),
            ]
        )
        return points, onp.concatenate([sides, ends])

    def signed_distance(self, points):
        across = _smooth_norm(points[..., 1:]) - self.radius
        along = np.abs(points[..., 0]) - self.length / 2
        q = np.stack([across, along], axis=-1)
        return _smooth_norm(np.maximum(q, 0)) + np.minimum(np.maximum(across, along), 0)


class Ellipsoid(AeroSandboxObject):
    """An ellipsoid with semi-axes [a, b, c] [m] along x, y and z of its axes, centered on their origin."""

    def __init__(self, semi_axes):
        self.semi_axes = semi_axes

    def volume(self):
        a, b, c = _components(self.semi_axes)
        return 4 / 3 * np.pi * a * b * c

    def _centroid(self):
        return np.zeros(3)

    def _inertia_per_mass(self):
        a, b, c = _components(self.semi_axes)
        return _diagonal((b**2 + c**2) / 5, (a**2 + c**2) / 5, (a**2 + b**2) / 5)

    def mesh(self, *, n: int = 24):
        polar = onp.linspace(0, onp.pi, n // 2 + 1)[1:-1]
        around = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
        u, v = onp.meshgrid(polar, around, indexing="ij")
        unit = onp.stack(
            [onp.cos(u), onp.sin(u) * onp.cos(v), onp.sin(u) * onp.sin(v)], axis=-1
        ).reshape(-1, 3)
        unit = onp.concatenate(
            [[[1.0, 0, 0]], unit, [[-1.0, 0, 0]]]
        )  # The poles: 0 and the last
        rings, last = len(polar), len(unit) - 1
        k = onp.arange(n)
        at = lambda ring, k: 1 + ring * n + k % n
        faces = [onp.stack([0 * k, at(0, k + 1), at(0, k)], 1)]
        for r in range(rings - 1):
            faces += [
                onp.stack([at(r, k), at(r, k + 1), at(r + 1, k + 1)], 1),
                onp.stack([at(r, k), at(r + 1, k + 1), at(r + 1, k)], 1),
            ]
        faces.append(
            onp.stack([0 * k + last, at(rings - 1, k), at(rings - 1, k + 1)], 1)
        )
        return unit * _vector(self.semi_axes), onp.concatenate(faces)[:, ::-1]

    def signed_distance(self, points):
        """Not the exact distance (which has no formula), but within a few percent of it near the surface, and exact
        on it: zero there, negative inside."""
        points = np.adopt(points)
        r = _vector(self.semi_axes)
        k0 = _smooth_norm(points / r)
        k1 = _smooth_norm(points / r**2)
        at_center = -np.minimum(np.minimum(r[..., 0], r[..., 1]), r[..., 2])
        return np.where(k1 == 0, at_center, k0 * (k0 - 1) / np.where(k1 == 0, 1, k1))


class Mesh(AeroSandboxObject):
    """
    Any closed mesh of triangles, whose faces point out: `points` (n, 3) [m] in its own axes, and `faces` (m, 3), the
    indices of the points of each triangle, counterclockwise seen from outside.
    """

    _decides_the_model = ("faces",)

    def __init__(self, points, faces):
        self.points = points
        self.faces = onp.asarray(faces, dtype=int)

    def _corners(self):
        points = (
            self.points if not isinstance(self.points, list) else np.array(self.points)
        )
        return tuple(points[self.faces[:, k]] for k in range(3))

    def _six_volumes(self):
        a, b, c = self._corners()
        return (
            a,
            b,
            c,
            np.sum(a * np.cross(b, c), axis=-1),
        )  # Six times the signed volume of each tetrahedron

    def volume(self):
        return np.sum(self._six_volumes()[3]) / 6

    def _centroid(self):
        a, b, c, six = self._six_volumes()
        return np.sum(six[:, None] * (a + b + c), axis=0) / 24 / self.volume()

    def _inertia_per_mass(self):
        a, b, c, six = self._six_volumes()
        s = a + b + c
        # The second moments of each tetrahedron from the origin: six * (a a^T + b b^T + c c^T + s s^T) / 120
        outer = lambda v: v[:, :, None] * v[:, None, :]
        second = (
            np.sum(
                six[:, None, None] * (outer(a) + outer(b) + outer(c) + outer(s)), axis=0
            )
            / 120
        )
        center = self._centroid()
        covariance = second / self.volume() - center[:, None] * center[None, :]
        trace = covariance[0, 0] + covariance[1, 1] + covariance[2, 2]
        return trace * np.eye(3) - covariance

    def mesh(self):
        return self.points, self.faces

    def signed_distance(self, points):
        """The distance to the nearest triangle, negative inside (where the triangles wind around the point)."""
        p = np.adopt(points)[..., None, :]  # (..., 1, 3), against each triangle
        a, b, c = self._corners()
        normal = np.cross(b - a, c - a)
        normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
        # The face, where the point is over it, and else the nearest of its edges
        inside = [
            np.sum(np.cross(q - p_, normal) * (p - p_), axis=-1)
            for p_, q in ((a, b), (b, c), (c, a))
        ]
        over = (inside[0] <= 0) & (inside[1] <= 0) & (inside[2] <= 0)
        to_plane = np.abs(np.sum((p - a) * normal, axis=-1))
        to_edges = [_to_segment(p, p_, q) for p_, q in ((a, b), (b, c), (c, a))]
        to_edge = np.minimum(np.minimum(to_edges[0], to_edges[1]), to_edges[2])
        distance = np.min(
            np.where(over, np.minimum(to_plane, to_edge), to_edge), axis=-1
        )
        # The winding number: the sum of the solid angles of the triangles seen from the point, over 4 pi
        A, B, C = a - p, b - p, c - p
        la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (A, B, C))
        numerator = np.sum(A * np.cross(B, C), axis=-1)
        denominator = (
            la * lb * lc
            + np.sum(A * B, axis=-1) * lc
            + np.sum(B * C, axis=-1) * la
            + np.sum(C * A, axis=-1) * lb
        )
        winding = np.sum(np.arctan2(numerator, denominator), axis=-1) / (2 * np.pi)
        return np.where(winding > 0.5, -distance, distance)


class SparBox(AeroSandboxObject):
    """
    What fills a wing between two spars, at `front_x_over_c` and `rear_x_over_c` (fractions of the chord), from its
    cross-section `xsec_indices[0]` to `xsec_indices[1]`: a fuel tank, a wing box. A volume with this shape must be a
    part of the wing, which defines it, so it follows the wing when that changes. Placed in an airplane, it is a `Mesh`.

    Parameters
    ----------
    front_x_over_c, rear_x_over_c : float
        Where the spars are, as fractions of the chord.
    xsec_indices : tuple[int, int]
        The indices of the first and the last cross-section of the wing that it spans. Default: all of them, (0, -1).
    n : int
        Points along the chord, on each surface.
    """

    _decides_the_model = ("xsec_indices", "n")

    def __init__(
        self,
        front_x_over_c: float,
        rear_x_over_c: float,
        *,
        xsec_indices: tuple[int, int] = (0, -1),
        n: int = 8,
    ):
        self.front_x_over_c = front_x_over_c
        self.rear_x_over_c = rear_x_over_c
        self.xsec_indices = tuple(xsec_indices)
        self.n = n

    def _mesh_in(self, wing, name: str) -> Mesh:
        """This shape as a mesh, in the wing's own axes."""
        if not hasattr(wing, "_compute_points"):
            raise TypeError(
                f"The volume '{name}' has the shape of a `SparBox`, so it must be a part of a Wing."
            )
        first, last = sorted(i % len(wing.xsecs) for i in self.xsec_indices)  # In either order
        if first == last:
            raise ValueError(
                f"The volume '{name}' is a `SparBox` from the cross-section {first} of the wing to the same one, so it "
                f"has no volume: `xsec_indices` is {self.xsec_indices}. Give two different cross-sections."
            )
        x = np.linspace(self.front_x_over_c, self.rear_x_over_c, self.n)
        rings = []
        for i in range(first, last + 1):
            foil = wing.xsecs[i].airfoil
            camber, thickness = foil.local_camber(x), foil.local_thickness(x)
            # The upper surface from front to rear, then the lower one back
            xs = np.concatenate([x, x[::-1]])
            zs = np.concatenate(
                [camber + thickness / 2, (camber - thickness / 2)[::-1]]
            )
            rings.append(wing._compute_points(xs[:, None], zs[:, None])[:, i, :])
        # Rings in between, on the straight lines of the wing's surface, so that the triangles follow its twist
        rings = [
            (1 - f) * a + f * b
            for a, b in zip(rings[:-1], rings[1:])
            for f in onp.linspace(0, 1, 9)[:-1]
        ] + rings[-1:]
        m, k = 2 * self.n, len(rings)
        faces = []
        for r in range(k - 1):
            for q in range(m):
                a, b = r * m + q, r * m + (q + 1) % m
                faces += [[a, b + m, b], [a, a + m, b + m]]
        for q in range(1, m - 1):  # The two ends
            faces += [
                [0, q, q + 1],
                [(k - 1) * m, (k - 1) * m + q + 1, (k - 1) * m + q],
            ]
        mesh = Mesh(np.concatenate(rings, axis=0), faces)
        if (
            onp.asarray(np.get_value(mesh.volume()), dtype=float) < 0
        ):  # The faces point in
            mesh.faces = mesh.faces[:, ::-1]
        return mesh


def _components(v):
    v = _vector(v)
    return v[..., 0], v[..., 1], v[..., 2]


def _diagonal(a, b, c):
    zero = 0 * (a + b + c)
    return np.stack(
        [
            np.stack([a + zero, zero, zero], axis=-1),
            np.stack([zero, b + zero, zero], axis=-1),
            np.stack([zero, zero, c + zero], axis=-1),
        ],
        axis=-2,
    )


def _smooth_norm(v):
    """The length of vectors along the last axis, with a derivative of zero (not NaN) at zero."""
    squared = np.sum(v**2, axis=-1)
    return np.where(squared == 0, 0, np.where(squared == 0, 1, squared) ** 0.5)


def _to_segment(p, a, b):
    """The distance from points p to the segments from a to b."""
    d = b - a
    t = np.clip(np.sum((p - a) * d, axis=-1) / np.sum(d * d, axis=-1), 0, 1)
    return _smooth_norm(p - a - t[..., None] * d)
