import warnings
from aerosandbox._callers import _user_stacklevel
from pathlib import Path
from aerosandbox._files import _to_write
from typing import TYPE_CHECKING

import numpy as onp
from scipy.spatial import KDTree

import aerosandbox.numpy as np
from aerosandbox._optional_packages import optional_package
from aerosandbox.numpy._dispatch import scan
from aerosandbox.geometry._common import square_root
from aerosandbox.numpy.typing import Array, ArrayLike

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane


class ClosedSurface:
    """
    The surface of a whole airplane as one closed mesh of triangles, whose points follow the airplane's dimensions.

    Each wing and fuselage gives a closed skin; the library `manifold3d` joins them, and removes what lies inside. Each
    point of the result is then written as a formula of the points of the skins: a corner of a skin, or where an edge of
    one skin goes through a triangle of another. So if the airplane's dimensions are PyTorch tensors, JAX arrays, or
    unknowns of an `asb.Opti`, so are the points, with derivatives also at the seams.

    Make it with `Airplane.closed_surface()`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    points : np.ndarray
        The points, an array of (n, 3), in the array library of the airplane's dimensions [m].
    faces : np.ndarray
        The triangles, an array of (m, 3) integers. Seen from outside, their corners go counterclockwise.
    parts : np.ndarray
        For each triangle, which part of the airplane it belongs to, an index into `part_names`.
    part_names : list[str]
        The names of the wings and fuselages, in this order.
    """

    def __init__(self, airplane: "Airplane", size: float):
        """
        Parameters
        ----------
        airplane : Airplane
            The airplane.
        size : float
            About how far apart the points are along the middle of the chords, and around the fuselages [m].
        """
        parts = self._get_parts(airplane)
        self.part_names = [part.name for part in parts]
        self._size = size
        skins = [part._closed_skin(size) for part in parts]
        self._skins = [faces for faces, _, _ in skins]
        self._point_functions = [get_points for _, get_points, _ in skins]
        self._skin_ends = [ends for _, _, ends in skins]
        self._join(airplane)

    def _join(self, airplane: "Airplane") -> None:
        """Join the skins of the parts, and find the formula of each point."""
        with optional_package():
            import manifold3d

        parts = self._get_parts(airplane)
        x = [np.get_value(f(part)) for f, part in zip(self._point_functions, parts)]
        starts = np.cumsum([0] + [len(p) for p in x])
        x = np.concatenate(x)
        tolerance = 1e-10 * np.max(np.ptp(x, axis=0))  # For rounding errors
        mirrored = KDTree(x).query(x * [1, -1, 1])[0]  # Fuselages, too
        known = [  # Fuselages that unknowns can't move sideways
            np.known_value(xsec.xyz_c[1]) is not None
            for fuselage in airplane.fuselages
            for xsec in fuselage.xsecs
        ]
        self._symmetric = (
            airplane.is_entirely_symmetric()
            and all(known)
            and bool(np.max(mirrored) < 10 * tolerance)
        )

        ### Join them
        solids, faces_of_parts, ends_of_parts, ids, flat = [], [], [], {}, []
        first_id = manifold3d.Manifold.reserve_ids(len(parts))
        for i, (faces, ends) in enumerate(zip(self._skins, self._skin_ends)):
            # Points in the same place become one, and triangles without area go
            own = x[starts[i] : starts[i + 1]]
            pairs = KDTree(own).query_pairs(tolerance, output_type="ndarray")
            pairs = pairs[np.argsort(-pairs[:, 0])]  # Each point i < j, the lowest last
            same = np.arange(len(own))
            same[pairs[:, 1]] = pairs[:, 0]
            faces = starts[i] + same[same][faces]
            has_area = np.all(faces != np.roll(faces, 1, axis=1), axis=1)
            faces, ends = faces[has_area], ends[has_area]
            volume = np.sum(x[faces[:, 0]] * _get_normals(x, faces)) / 6
            if np.abs(volume) < 1e-9 * np.max(np.ptp(own, axis=0)) ** 3:  # Flat
                flat.append(self.part_names[i])
                faces, ends = faces[:0], ends[:0]
            faces_of_parts.append(faces if volume > 0 else faces[:, ::-1])
            ends_of_parts.append(ends)
            used, local = np.unique(faces_of_parts[-1], return_inverse=True)
            if len(faces):
                ids[first_id + i] = i
                mesh = manifold3d.Mesh64(
                    x[used],
                    local.reshape(-1, 3).astype(np.uint64),
                    run_original_id=np.array([first_id + i], dtype=np.uint32),
                    face_id=np.arange(len(faces), dtype=np.uint64),
                )
                solids += manifold3d.Manifold(mesh).decompose()  # Overlapping halves
        if flat:
            message = f"These parts have no volume, so the surface leaves them out: {', '.join(flat)}."
            warnings.warn(message, stacklevel=_user_stacklevel())
        if not solids:
            raise ValueError("The airplane has no wing or fuselage with a volume.")
        solid = manifold3d.Manifold.batch_boolean(solids, manifold3d.OpType.Add)
        pieces = sorted(solid.decompose(), key=lambda piece: -piece.num_tri())
        apart = set()
        for piece in pieces[1:]:  # Which have empty runs for all parts
            mesh = piece.to_mesh64()
            has_triangles = np.diff(np.asarray(mesh.run_index, dtype=int)) > 0
            apart.update(
                ids[i] for i in np.asarray(mesh.run_original_id)[has_triangles]
            )
        if apart:
            message = f"The surface has {len(pieces)} pieces that don't touch. These parts are not in the largest one: "
            names = ", ".join(self.part_names[i] for i in sorted(apart))
            warnings.warn(message + names, stacklevel=_user_stacklevel())
        mesh = solid.to_mesh64()
        points = np.asarray(mesh.vert_properties)[:, :3]
        self.faces = np.asarray(mesh.tri_verts, dtype=int)
        run_lengths = np.diff(np.asarray(mesh.run_index, dtype=int)) // 3
        self.parts = np.repeat([ids[i] for i in mesh.run_original_id], run_lengths)
        offsets = np.cumsum([0] + [len(faces) for faces in faces_of_parts])
        skin_rows = np.asarray(mesh.face_id, dtype=int) + offsets[self.parts]
        sources = np.concatenate(faces_of_parts)[skin_rows]
        self._ends = np.concatenate(ends_of_parts)[skin_rows]  # Of `Fuselage._closed_skin()`

        ### The formula of each point, from the triangle of a skin that each triangle of the result is a piece of
        vertices = np.ravel(self.faces)
        sources, parts = np.repeat(sources, 3, axis=0), np.repeat(self.parts, 3)
        # 1. A corner of a skin
        distances = np.linalg.norm(x[sources] - points[vertices][:, None], axis=2)
        rows = _get_best_rows(np.repeat(vertices, 3), np.ravel(distances))
        is_corner = np.ravel(distances)[rows] < 10 * tolerance
        self._corners = np.flatnonzero(is_corner)
        self._corner_sources = np.ravel(sources)[rows][is_corner]
        # 2. Where an edge of a skin goes through a triangle of another
        new = ~is_corner[vertices]
        vertices, sources, parts = vertices[new], sources[new], parts[new]
        edges = np.stack([sources, np.roll(sources, -1, axis=1)], axis=-1).reshape(
            -1, 2
        )
        directions = x[edges[:, 1]] - x[edges[:, 0]]
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        offsets = np.repeat(points[vertices], 3, axis=0) - x[edges[:, 0]]
        distances = np.linalg.norm(np.cross(offsets, directions), axis=1)
        edge_rows = _get_best_rows(np.repeat(vertices, 3), distances)
        of_vertex = np.unique(vertices, return_inverse=True)[1]
        normals = _get_normals(x, sources)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        sines = np.abs(np.sum(normals * directions[edge_rows][of_vertex], axis=1))
        sines *= parts != parts[edge_rows // 3][of_vertex]
        rows = _get_best_rows(vertices, -sines)
        is_pierced = (distances[edge_rows] < 10 * tolerance) & (sines[rows] > 1e-6)
        self._pierced = vertices[rows][is_pierced]
        self._edges, self._planes = (
            edges[edge_rows][is_pierced],
            sources[rows][is_pierced],
        )
        # 3. Else, such as where two parts are flush, or three meet: a point that moves with a triangle of a skin
        self._others, triangles = (
            vertices[rows][~is_pierced],
            sources[rows][~is_pierced],
        )
        ones = np.ones((len(triangles), 1))
        a = np.concatenate(
            [np.swapaxes(x[triangles], 1, 2), ones[:, None].repeat(3, 2)], axis=1
        )
        b = np.concatenate([points[self._others], ones], axis=1)
        self._weights, self._triangles = (
            (np.linalg.pinv(a) @ b[:, :, None])[:, :, 0],
            triangles,
        )

        self._order = np.argsort(
            np.concatenate([self._corners, self._pierced, self._others])
        )
        self.points = self.points_of(airplane)

    @staticmethod
    def _get_parts(airplane: "Airplane") -> list:
        return [*airplane.wings, *airplane.fuselages]

    def points_of(self, airplane: "Airplane") -> np.ndarray:
        """
        Return the points for an airplane with other dimensions, but with the same triangles.

        The parts stay joined along the same triangles, so the result is right only for small changes: a 1% longer span
        can already make the surface cut itself. So never export these points. In an optimization, make a new surface
        from the solution, solve again, and repeat until the result stops changing.

        Parameters
        ----------
        airplane : Airplane
            An airplane with the same parts, and the same numbers of cross-sections.

        Returns
        -------
        np.ndarray
            The points, an array of (n, 3), in the array library of the airplane's dimensions [m].
        """
        x = np.concatenate(
            [
                f(part)
                for f, part in zip(self._point_functions, self._get_parts(airplane))
            ]
        )
        start = x[self._edges[:, 0]]
        along = x[self._edges[:, 1]] - start
        normals = _get_normals(x, self._planes)
        height = np.sum(
            normals * (x[self._planes[:, 0]] - start), axis=1, keepdims=True
        )
        pierced = start + along * height / np.sum(
            normals * along, axis=1, keepdims=True
        )
        others = np.sum(self._weights[:, :, None] * x[self._triangles], axis=1)
        return np.concatenate([x[self._corner_sources], pierced, others])[self._order]

    def area(self) -> Array:
        """Return the area of the surface, i.e., the wetted area of the airplane [m^2]. Exact for the triangles."""
        return (
            np.sum(
                square_root(np.sum(_get_normals(self.points, self.faces) ** 2, axis=1))
            )
            / 2
        )

    def volume(self) -> Array:
        """Return the volume inside the surface [m^3]. Exact for the triangles."""
        corners = self.points[self.faces[:, 0]]
        return np.sum(corners * _get_normals(self.points, self.faces)) / 6

    def area_series(
        self, mach: float, *, roll_angles_deg: ArrayLike, n_terms: int
    ) -> tuple[Array, Array, Array]:
        """
        Return the sine series of the area distribution of each equivalent body of the supersonic area rule.

        At the roll angle theta, the Mach planes are X = x - beta * (y * cos(theta) + z * sin(theta)) = constant, with
        beta = sqrt(mach^2 - 1). The equivalent body's area S(X) is the area of the cut of the surface by such a plane,
        projected on the y-z plane (Lomax, NACA RM A55A18, 1955). With X = X0 + (L / 2) * (1 - cos(phi)), the series is
        dS/dX = sum over n of A_n * sin(n * phi), as in `wave_drag_area_from_series()`.

        No cuts are made: each A_n is an integral over the triangles, by the divergence theorem, and exact for them. X0
        and X0 + L are smooth bounds of the points' X (log-sum-exp, a bit beyond them; any interval that holds the
        surface gives the same drag as n_terms grows; at 64 terms, within about 2% for a blunt nose), so the
        coefficients are smooth functions of the points.

        The flat ends of fuselages are open: their triangles are left out of the integrals. This gives exactly the
        series of the body continued by a cylinder of each end's section along x, to infinity (forward from the first
        cross-section, aft from the last), at every roll angle; so A_1 = 4 (S_base - S_nose) / (pi L), from their
        areas S. See `wave_drag_area()`.

        Parameters
        ----------
        mach : float
            The Mach number, 1 or more: a number, as in `wave_drag_area()`.
        roll_angles_deg : ArrayLike
            The roll angles theta of the Mach planes [deg]. At 0, the planes are inclined along y; at 90, along z.
        n_terms : int
            The number of terms of each series.

        Returns
        -------
        tuple[Array, Array, Array]
            The coefficients A_1 to A_N, an array of (roll angles, n_terms) [m]; and X0 and L for each roll angle [m].
        """
        if mach < 1:
            raise ValueError("The area rule is for Mach numbers of 1 and more.")
        theta = onp.radians(onp.atleast_1d(onp.asarray(roll_angles_deg, dtype=float)))
        beta = onp.sqrt(mach**2 - 1)
        directions = onp.stack(
            [onp.ones_like(theta), -beta * onp.cos(theta), -beta * onp.sin(theta)],
            axis=1,
        )  # Of X, for each roll angle
        # The ends: smooth bounds of X, as sharp as the series resolves near them, about L / n_terms^2
        along = np.sum(self.points[:, None, :] * directions, axis=2)
        spread = np.mean((along - np.mean(along, axis=0)) ** 2, axis=0) ** 0.5
        softness = spread / n_terms**2
        start = -np.softmax(-along, softness=softness, axis=0)
        length = np.softmax(along, softness=softness, axis=0) - start
        tau = 1 - 2 * (along - start) / length  # From 1 to -1

        # The mean of U_{n-1}(tau) over each triangle is 2 G[tau_a, tau_b, tau_c], a divided difference of G, where
        # G'' = U_{n-1}: G = (T_{n+1} / (n + 1) - T_{n-1} / (n - 1)) / (2 n). The divided differences of the Chebyshev
        # polynomials T_k follow from theirs, T_{k+1} = 2 tau T_k - T_{k-1}, with Leibniz's rule: exact, also where
        # corners have the same tau. The sums over the triangles are taken of the T_k[tau_a, tau_b, tau_c], and combined
        # into those of G afterwards, on the small arrays.
        faces = self.faces[self._ends == 0]  # Open at the flat ends of fuselages
        tau_a, tau_b, tau_c = (2 * tau[faces[:, i]] for i in range(3))  # Twice tau
        normals = _get_normals(self.points, faces)[:, 0]  # x-components
        # 4 T_k[tau_c], 2 T_k[tau_b, tau_c], T_k[tau_a, tau_b, tau_c]: scaled by powers of 2, so the same numbers exactly

        def step(carry, _):
            a, b, c = carry
            a, b, c = (
                [a[1], tau_c * a[1] - a[0]],
                [b[1], tau_b * b[1] + a[1] - b[0]],
                [c[1], tau_a * c[1] + b[1] - c[0]],
            )  # Now of T_k and T_{k+1}
            return (a, b, c), normals @ c[1]

        # Of the normals times T_k[tau_a, tau_b, tau_c], which is 0 for T_0 and T_1; a `scan()`, which JAX compiles as one step
        sums = [0, 0, *scan(step, ([4, 2 * tau_c], [0, 2], [0, 0]), length=n_terms)[1]]
        means = [np.sum(normals) * onp.ones(len(theta))] + [  # Of U_0 = 1, then U_{k-1}
            (sums[k + 1] / (k + 1) - sums[k - 1] / (k - 1)) / k
            for k in range(2, n_terms + 1)
        ]
        coefficients = -2 / (np.pi * length[:, None]) * np.stack(means, axis=1)
        return coefficients, start, length

    def wave_drag_area(
        self, mach: float, *, n_roll_angles: int = 16, n_terms: int = 64
    ) -> Array:
        """
        Return the zero-lift wave drag area D/q of the airplane, by the supersonic area rule [m^2].

        For each roll angle, the equivalent body has the areas of the cuts by Mach planes (see `area_series()`), and the
        drag of slender-body theory, `wave_drag_area_from_series()`. The drag is their mean over the roll angles (Lomax,
        NACA RM A55A18, 1955; Harris, NASA TM X-947, 1964), by the midpoint rule, from -90 to 90 degrees. For an
        airplane that is not symmetric (by `Airplane.is_entirely_symmetric()`, and its fuselages), the mean is over the
        whole circle, with twice as many angles. Overlapping parts count once, since the surface is their union.

        It is a smooth function of the points, with exact derivatives, so it can be the objective of an optimization:
        then make a new surface from the solution and solve again, as for `area()`. It costs about n_roll_angles *
        n_terms passes over the triangles: about 0.3 s for 20,000 triangles at the defaults, with NumPy on one core.
        Under automatic differentiation, memory is about 3 * n_terms * triangles * roll angles numbers (0.5 GB with
        PyTorch at 20,000 triangles and the defaults; an `Opti` problem of 3,000 triangles takes about 0.65 GB in all), so in an
        `Opti` problem, use a few thousand triangles. With fewer triangles, the surface has less volume, and so less drag:
        11% less with 2,000 than with 50,000 triangles for a delta-wing airplane. Whether the airplane is symmetric is
        judged when the surface is made, and holds for other points of the same surface, too.

        It leaves out the drag due to lift, friction, and the base drag. The flat ends of fuselages, a first or last
        cross-section with an area, are open, as in Harris's program: "the body continues with constant area in the
        appropriate direction to infinity" (NASA TM X-947, 1964; also Craidon, NASA TM 85670, 1983). Their triangles
        that the union keeps are left out (see `area_series()`). This gives the base's term of slender-body theory, 4
        (S_base - S_nose)^2 / (pi L^2) (Eminton and Lord), and no drag of the base itself, as in measured wave drags,
        which take the base pressure as the free stream's. A nacelle that air flows through is a fuselage with an area
        at both ends, both open (its duct and spillage are left out). Wing tips stay closed.

        Against wind-tunnel data for bodies of fineness ratio 7 to 13 with a base (Harris and Landrum, NASA TN D-3163,
        1965), it is within 10% at Mach 1.2, 20% to 30% too high at Mach 2, and up to 2.5 times too high at Mach 4 for
        fineness 7 (`studies/WaveDragAreaRule/tn_d3163.py`): linear theory needs beta * diameter / length to be small,
        and a nose blunter than the Mach cone makes it worse.

        - Where the area's slope dS/dx = J at an open end is not zero, as at a base that cuts off a tail cone, the drag
          grows as ln(n_terms) at Mach 1: by J^2 ln(2) / pi with each doubling, where the base is the aft end of the
          airplane, and half that where other parts reach behind it (10% per doubling for a Sears-Haack forebody cut
          at 75% of its length). Above Mach 1, it stays finite (1.6% more from 64 to 128 terms at Mach 2 for the same
          body).
        - A flat nose is open, too: a cylinder ahead of it, as a sting, gives too little drag; linear theory fails at
          such a nose anyway. Close noses to a point.
        - Only the end sections open: a step, two cross-sections at the same x, stays a sudden closure. End the
          fuselage at the outer section.
        - The cylinders are not joined with the parts behind them: where the wake of a nacelle runs over a tail, both
          count, as in Harris's program.
        - Blunt edges where the flow normal to them is supersonic, such as the round leading edge and the blunt
          trailing edge of a straight wing of a NACA airfoil, have an infinite drag in this theory: there, the drag
          grows with `n_terms` without converging. So does it at Mach 1, by the kinks of the fuselages'
          cross-sections.
        - Edges near the Mach cone converge slowly in `n_terms`, such as a fin's leading edge at the Mach angle.

        Parameters
        ----------
        mach : float
            The Mach number, 1 or more: a number, not an unknown of an optimization, as the drag has an infinite
            slope by the Mach number at 1 (it depends on beta = sqrt(mach^2 - 1)). At Mach 1, this is the transonic
            area rule, with all roll angles alike.
        n_roll_angles : int
            The number of roll angles from -90 to 90 degrees. A resolution, whose default comes from a convergence test
            (`studies/WaveDragAreaRule/convergence.py`): 16 angles are within 0.7% of 64 for a delta-wing airplane, and
            a body needs 1. A straight wing with supersonic edges needs many more: the drag has a peak, about chord /
            (beta * span) wide, where the Mach planes contain an edge, and converges as 1 / n_roll_angles.
        n_terms : int
            The number of terms of each series. A resolution, whose default comes from the same convergence test: 64
            terms give 0.6% less drag than 128 for a Sears-Haack body at Mach 1.5 and 2, and 1% to 5% less for a
            delta-wing airplane from Mach 1.2 to 2; 64 and not 128, because the cases where 64 falls short converge so
            slowly that 128 does too (the delta at Mach 1.6, whose fin's leading edge is near the Mach cone: 10% less
            than 1024 terms with 64, 6% with 128). Fewer terms give less drag. The drag with half as many terms
            estimates the error only when such differences shrink with n_terms; where each doubling adds about the
            same, the series does not converge: check with `n_terms=256`.

        Returns
        -------
        Array
            The drag area D/q [m^2]. To get the drag force, multiply by the dynamic pressure.
        """
        from aerosandbox.library.aerodynamics.transonic import wave_drag_area_from_series

        if self._symmetric:  # Then D(theta) = D(180 deg - theta)
            angles = -90 + (onp.arange(n_roll_angles) + 0.5) * 180 / n_roll_angles
        else:
            angles = -90 + (onp.arange(2 * n_roll_angles) + 0.5) * 180 / n_roll_angles
        coefficients = self.area_series(mach, roll_angles_deg=angles, n_terms=n_terms)[0]
        return np.mean(wave_drag_area_from_series(coefficients))

    def export(self, filename: Path | str) -> None:
        """
        Write the surface to a file: STL, OBJ, PLY, GLB, or VTP, by the file's extension.

        Parameters
        ----------
        filename : Path | str
            The name of the file. VTP files also have the part of each triangle, as cell data "part".
        """
        filename = _to_write(filename)
        points = np.get_value(self.points)
        if filename.suffix.lower() == ".vtp":
            with optional_package():
                import pyvista as pv
            mesh = pv.PolyData.from_regular_faces(points, self.faces)
            mesh.cell_data["part"] = self.parts
            mesh.save(filename)
        else:
            with optional_package():
                import trimesh
            trimesh.Trimesh(points, self.faces, process=False).export(filename)


def _get_best_rows(groups: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Return the row with the lowest cost of each group, in the order of the groups."""
    order = np.lexsort((costs, groups))
    return order[np.unique(groups[order], return_index=True)[1]]


def _get_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return a normal vector of each triangle, twice as long as its area."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    return np.cross(b - a, c - a)
