"""
What is seen in an orthographic view of solids, computed exactly in object space, so that no draw order matters.

The solids are closed meshes of triangles: a polygon loft (a wing's half, a fuselage) with its quads split along one
diagonal and its end sections closed by a constrained triangulation in their planes, or a part's own mesh. On a
triangle, depth is linear on the sheet, so everything follows from linear predicates and polygon set operations:

- the candidate lines are each solid's silhouette (its edges between triangles that face the viewer and triangles that
  do not), the edges it draws besides (a wing's tips), and the curves where two solids' surfaces meet;
- each line is split, by intervals along it, into what is seen, what only other solids hide (a drafter's hidden
  line), and what its own solid hides (never drawn: so the far half of a wing behind the near one adds nothing);
- the sheet is cut by the lines that are not hidden by their own solid into faces, each labeled by one depth query
  at a point inside it: the solid seen there and the solids behind it, in depth order.

Exactness: to the polygon loft, within `TOLERANCE` on the sheet: a loft's sections are simplified by at most
`_SIMPLIFY`, and its quads are split further (sections added along its rulings, which lie on the loft) until the
diagonal departs from the bilinear quad by at most the rest. The predicates use `_EPS` [mm].
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as onp

TOLERANCE = 0.1  # [mm] On the sheet: the most that the faces drawn depart from the polygon loft
_SIMPLIFY = 0.02  # [mm] Of it, what simplifying a loft's sections may take; the rest is the quads' split
_GRID = 1e-6  # [mm] Shapely's precision grid for noding lines and joining faces
_TINY = 1e-4  # [mm^2] Faces and holes smaller than this, round-off, are left out
_EPS = 1e-6  # [mm] Of the predicates: inside a triangle, in front of it


##### Solids


def _kept(points: onp.ndarray, tol: float) -> onp.ndarray:
    """
    The indices of the points of a loft's rings (point, xsec, 3) to keep: Douglas-Peucker on all sections at once, so
    that every section keeps the same points; a point goes if no section departs by more than `tol` [m] without it.
    """
    n = len(points)
    if n <= 4 or tol <= 0:
        return onp.arange(n)
    far = int(onp.argmax(onp.linalg.norm(points - points[:1], axis=-1).max(axis=1)))
    keep = onp.zeros(n, bool)
    keep[[0, far]] = True
    stack = [(0, far), (far, n)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = points[i], points[j % n]
        p = points[i + 1 : j]
        ab = b - a
        t = onp.clip(onp.sum((p - a) * ab, axis=-1) / onp.maximum(onp.sum(ab * ab, axis=-1), 1e-300), 0, 1)
        d = onp.linalg.norm(p - a - t[..., None] * ab, axis=-1).max(axis=1)
        m = int(onp.argmax(d))
        if d[m] > tol:
            keep[i + 1 + m] = True
            stack += [(i, i + 1 + m), (i + 1 + m, j)]
    return onp.flatnonzero(keep)


def _refined(points: onp.ndarray, tol: float) -> onp.ndarray:
    """A loft (point, xsec, 3) with sections added along its rulings until no quad's diagonal departs from the
    bilinear quad by more than `tol` [m]: |p00 + p11 - p10 - p01| / 4, which n sections between two halve n-fold."""
    a, b = points[:, :-1], points[:, 1:]
    warp = onp.linalg.norm(a + onp.roll(b, -1, axis=0) - onp.roll(a, -1, axis=0) - b, axis=-1).max(axis=0) / 4
    counts = onp.maximum(onp.ceil(warp / tol), 1).astype(int) if tol > 0 else onp.ones(len(warp), int)
    if (counts == 1).all():
        return points
    out = [points[:, :1]]
    for i, k in enumerate(counts):
        s = (onp.arange(1, k + 1) / k)[None, :, None]
        out.append(points[:, i : i + 1] + s * (points[:, i + 1 : i + 2] - points[:, i : i + 1]))
    return onp.concatenate(out, axis=1)


def _warp(points: onp.ndarray) -> float:
    """The most that a loft's quads' diagonals depart from the bilinear quads [m]."""
    a, b = points[:, :-1], points[:, 1:]
    return float(onp.linalg.norm(a + onp.roll(b, -1, axis=0) - onp.roll(a, -1, axis=0) - b, axis=-1).max() / 4)


def _cap(ring: onp.ndarray) -> onp.ndarray:
    """
    Triangles (k, 3, 3) that close a section's ring (n, 3), wound as the ring: a constrained Delaunay triangulation in
    the section's plane, or for a ring that is not a simple polygon there, a strip from both ends toward the middle.
    """
    import shapely

    normal = onp.sum(onp.cross(ring, onp.roll(ring, -1, axis=0)), axis=0)  # Newell's: along the ring's winding
    size = float(onp.linalg.norm(normal))
    if size < 1e-300:
        return onp.zeros((0, 3, 3))
    normal = normal / size
    u = onp.cross(normal, onp.eye(3)[int(onp.argmin(onp.abs(normal)))])
    u /= onp.linalg.norm(u)
    v = onp.cross(normal, u)
    flat = onp.stack([ring @ u, ring @ v], axis=-1)
    polygon = shapely.Polygon(flat)
    if polygon.is_valid and polygon.area > 0:
        index = {tuple(p): i for i, p in enumerate(flat.tolist())}
        triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
        corners = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
        try:
            tris = ring[onp.array([[index[tuple(p)] for p in t] for t in corners.tolist()])]
        except KeyError:
            tris = None
    else:
        tris = None
    if tris is None:
        i, j, out = 0, len(ring) - 1, []
        while j - i > 1:
            out.append((i, i + 1, j))
            i += 1
            if j - i > 1:
                out.append((i, j - 1, j))
                j -= 1
        tris = ring[onp.array(out)] if out else onp.zeros((0, 3, 3))
    turned = onp.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]) @ normal < 0
    tris[turned] = tris[turned][:, ::-1]
    return tris


class Solid:
    """
    A closed solid of triangles (n, 3, 3) [m]; `lines` (k, 2, 3) [m], its edges drawn besides its silhouette (a wing's
    tip); `fill`, its color (None: white); `zones`, areas on its surface of their own colors [(polygon (m, 3) [m],
    color)], such as a control surface's. Its triangles are turned to face out, and its points that coincide welded,
    for its silhouettes: the edges between its triangles that face the viewer and those that do not.
    """

    def __init__(self, triangles: onp.ndarray, lines: onp.ndarray | None = None, fill: str | None = None,
                 zones: Sequence[tuple[onp.ndarray, str | None]] = (), name: str = ""):
        tris = onp.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        size = float(onp.ptp(tris.reshape(-1, 3), axis=0).max()) if len(tris) else 1.0
        # Welded on a grid of 1e-7 of its size: halves of a wing that meet on their plane of symmetry join there
        keys = onp.round(tris.reshape(-1, 3) / (1e-7 * size + 1e-300)).astype(onp.int64)
        _, first, index = onp.unique(keys, axis=0, return_index=True, return_inverse=True)
        index = index.reshape(-1, 3)
        points = tris.reshape(-1, 3)[first]
        tris = points[index]
        area = onp.linalg.norm(onp.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=-1)
        ok = (area > 1e-12 * size**2) & (index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (
            index[:, 0] != index[:, 2])
        tris, index = tris[ok], index[ok]
        if onp.einsum("ij,ij->i", tris[:, 0], onp.cross(tris[:, 1], tris[:, 2])).sum() < 0:
            tris, index = tris[:, ::-1], index[:, ::-1]
        self.triangles, self.points = tris, points
        edges = onp.sort(onp.concatenate([index[:, [0, 1]], index[:, [1, 2]], index[:, [2, 0]]]), axis=1)
        self.edges, self._edge_of = onp.unique(edges, axis=0, return_inverse=True)  # Each triangle's 3 edges
        self._edge_of = self._edge_of.reshape(-1)
        self._count = onp.bincount(self._edge_of, minlength=len(self.edges))
        self.lines = onp.zeros((0, 2, 3)) if lines is None else onp.asarray(lines, dtype=float).reshape(-1, 2, 3)
        self.fill, self.zones, self.name = fill, list(zones), name
        volume = abs(float(onp.einsum("ij,ij->i", tris[:, 0], onp.cross(tris[:, 1], tris[:, 2])).sum())) / 6
        self.flat = volume <= 1e-9 * size**3  # Of no thickness (a flat plate, a disc), its sides on each other
        # Where two sides lie on each other (welded), an edge has four triangles: the two of each side, across it, are
        # those whose normals agree
        four = onp.flatnonzero(self._count == 4)
        order = onp.argsort(self._edge_of, kind="stable") % len(tris)
        start = onp.cumsum(self._count) - self._count
        quad = order[start[four][:, None] + onp.arange(4)]  # (m, 4) triangles of each such edge
        normal = onp.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        dots = onp.einsum("mj,mkj->mk", normal[quad[:, 0]], normal[quad[:, 1:]])
        j = onp.argmax(dots, axis=1) + 1
        rest = onp.sort(onp.where(onp.arange(1, 4)[None, :] == j[:, None], 4, onp.arange(1, 4)[None, :]), axis=1)[:, :2]
        self._four = four
        self._sides = onp.stack([onp.stack([quad[:, 0], quad[onp.arange(len(quad)), j]], 1),
                                 onp.take_along_axis(quad, rest, axis=1)], 1)  # (m, 2 sides, 2 triangles)

    def silhouette(self, area2: onp.ndarray, tol: float) -> onp.ndarray:
        """
        Its edges (k, 2, 3) [m] between two triangles of one side, one that faces the viewer (projected area `area2`
        above `tol`) and one that does not; of a solid with no thickness, also every edge seen edge on, as a line.
        """
        front, edge_on = onp.tile(area2 > tol, 3), onp.tile(onp.abs(area2) <= tol, 3)
        n = onp.bincount(self._edge_of, weights=front.astype(float), minlength=len(self.edges))
        out = (self._count == 2) & (n == 1)
        facing = area2 > tol
        turns = facing[self._sides[..., 0]] != facing[self._sides[..., 1]]  # A side turning away over a welded edge
        out[self._four[turns.any(axis=1)]] = True
        if self.flat:
            out |= onp.bincount(self._edge_of, weights=edge_on.astype(float), minlength=len(self.edges)) == self._count
        return self.points[self.edges[out]]

    @classmethod
    def of_lofts(cls, lofts: Sequence[tuple[onp.ndarray, tuple[bool, bool]]], mm_per_m: float, fill: str | None = None,
                 zones: Sequence[tuple[onp.ndarray, str | None]] = (), name: str = "") -> "Solid":
        """
        A solid of polygon lofts (point, xsec, 3) [m], such as both halves of a wing, at `mm_per_m` on the sheet: each
        end that is an outline (`ends`) is closed and drawn; an end that is not (where a half meets its mirror image)
        is left open, for the other half to close.
        """
        tris, lines = [], []
        tol = TOLERANCE / mm_per_m
        for points, ends in lofts:
            points = onp.asarray(points, dtype=float)
            points = _refined(points[_kept(points, _SIMPLIFY / mm_per_m)], tol - _SIMPLIFY / mm_per_m)
            a, b = points, onp.roll(points, -1, axis=0)
            p00, p10, p11, p01 = a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]
            own = [onp.stack([p00, p10, p11], axis=-2).reshape(-1, 3, 3), onp.stack([p00, p11, p01], axis=-2).reshape(-1, 3, 3)]
            caps = [_cap(points[:, 0])[:, ::-1], _cap(points[:, -1])]  # Of one section: the same triangles, back to back
            closed = onp.concatenate(own + caps)
            # Out, by the volume it closes with both ends: a mirror image (the other half of a wing) is wound the other way
            turn = onp.einsum("ij,ij->i", closed[:, 0], onp.cross(closed[:, 1], closed[:, 2])).sum() < 0
            own += [cap for cap, end in zip(caps, ends) if end]
            tris += [t[:, ::-1] if turn else t for t in own]
            for col, end in zip((0, -1), ends):
                if end and not (col == -1 and points.shape[1] == 1):  # A loft of one section: its ring once
                    ring = points[:, col]
                    lines.append(onp.stack([ring, onp.roll(ring, -1, axis=0)], axis=1))
        return cls(onp.concatenate(tris), onp.concatenate(lines) if lines else None, fill, zones, name)

    @classmethod
    def of_mesh(cls, points: Any, faces: Any, fill: str | None = None, name: str = "") -> "Solid":
        """A solid of a closed mesh: points (n, 3) [m] and faces (m, 3)."""
        return cls(onp.asarray(points, dtype=float)[onp.asarray(faces)], fill=fill, name=name)


##### A view


class Scene:
    """
    What is seen of solids in one view (an `mfg.View`). `seen` and `hidden` are its lines' pieces (k, 2, 2) [mm]: the
    seen ones, and those only other solids hide; `visible(b)` is what solid b shows, `cover(b)` all it covers, and
    `layers()` the sheet's regions with the solids at each, nearest first.
    """

    def __init__(self, view: Any, solids: Sequence[Solid], see_through: bool = False):
        import shapely

        self.view, self.solids = view, list(solids)
        k = view.mm_per_m
        uvs, ds, owners, fronts = [], [], [], []
        for b, solid in enumerate(self.solids):
            uv = view(solid.triangles)
            d = solid.triangles @ view.toward * k
            area2 = _area2(uv)
            uvs.append(uv), ds.append(d), owners.append(onp.full(len(uv), b)), fronts.append(area2)
        self._area2 = fronts
        if not self.solids:
            raise ValueError("A scene needs a solid.")
        uv, d, owner, area2 = (onp.concatenate(x) for x in (uvs, ds, owners, fronts))
        size = float(onp.ptp(uv.reshape(-1, 2), axis=0).max()) if len(uv) else 1.0
        self.area_tol = 1e-10 * size**2
        front = area2 > self.area_tol
        self.uv, self.d, self.owner = uv[front], d[front], owner[front].astype(int)
        (u0, u1, u2), (v0, v1, v2), (d0, d1, d2) = self.uv[..., 0].T, self.uv[..., 1].T, self.d.T
        det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        self.pa = ((d1 - d0) * (v2 - v0) - (d2 - d0) * (v1 - v0)) / det  # Depth = pa u + pb v + pc
        self.pb = ((u1 - u0) * (d2 - d0) - (u2 - u0) * (d1 - d0)) / det
        self.pc = d0 - self.pa * u0 - self.pb * v0
        self.polys = shapely.polygons(self.uv)
        self.tree = shapely.STRtree(self.polys)
        self.see_through = see_through
        self._lines()
        self._regions()

    def _depth_at(self, xy: onp.ndarray, triangles: onp.ndarray) -> onp.ndarray:
        return self.pa[triangles] * xy[:, 0] + self.pb[triangles] * xy[:, 1] + self.pc[triangles]

    ##### Lines

    def _intersections(self) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray]:
        """Where two solids' surfaces that face the viewer meet: sheet segments (k, 2, 2) [mm], their depths (k, 2)
        [mm], and the two solids of each."""
        import shapely

        lo = onp.array([self.uv[self.owner == b].reshape(-1, 2).min(axis=0) if (self.owner == b).any() else [onp.inf] * 2
                        for b in range(len(self.solids))])
        hi = onp.array([self.uv[self.owner == b].reshape(-1, 2).max(axis=0) if (self.owner == b).any() else [-onp.inf] * 2
                        for b in range(len(self.solids))])
        ts, ss = [], []
        for b in range(len(self.solids)):  # Each solid's triangles against those of the later solids whose box meets its
            others = [c for c in range(b + 1, len(self.solids)) if (lo[c] <= hi[b]).all() and (lo[b] <= hi[c]).all()]
            mine, later = onp.flatnonzero(self.owner == b), onp.flatnonzero(onp.isin(self.owner, others))
            if len(mine) and len(later):
                i, j = shapely.STRtree(self.polys[later]).query(self.polys[mine])
                ts.append(mine[i]), ss.append(later[j])
        empty = onp.zeros((0, 2, 2)), onp.zeros((0, 2)), onp.zeros(0, int), onp.zeros(0, int)
        if not ts:
            return empty
        t, s = onp.concatenate(ts), onp.concatenate(ss)
        dmin, dmax = self.d.min(axis=1), self.d.max(axis=1)
        keep = (dmin[t] <= dmax[s]) & (dmin[s] <= dmax[t])
        t, s = t[keep], s[keep]
        poly, count = self.uv[t].copy(), onp.full(len(t), 3)
        edges = self._edges(s)
        for e in range(3):
            poly, count = _clip(poly, count, edges[:, e, 0], edges[:, e, 1], edges[:, e, 2])
        a, b, c = self.pa[s] - self.pa[t], self.pb[s] - self.pb[t], self.pc[s] - self.pc[t]
        idx = onp.arange(poly.shape[1])
        nxt = onp.where(idx[None, :] + 1 < count[:, None], idx[None, :] + 1, 0)
        q = onp.take_along_axis(poly, nxt[..., None], axis=1)
        fp = a[:, None] * poly[..., 0] + b[:, None] * poly[..., 1] + c[:, None]
        fq = a[:, None] * q[..., 0] + b[:, None] * q[..., 1] + c[:, None]
        valid = idx[None, :] < count[:, None]
        apart = onp.where(valid, onp.abs(fp), 0).max(axis=1) > 10 * _EPS  # Not two faces in one plane (equal wings)
        cross = ((fp >= 0) != (fq >= 0)) & valid & apart[:, None]
        with onp.errstate(divide="ignore", invalid="ignore"):
            w = onp.where(cross, fp / (fp - fq), 0.0)
        x = poly + w[..., None] * (q - poly)
        two = cross.sum(axis=1) == 2
        if not two.any():
            return empty
        order = onp.argsort(~cross, axis=1, kind="stable")[:, :2]
        ends = onp.take_along_axis(x, order[..., None], axis=1)[two]
        t, s = t[two], s[two]
        depth = self.pa[t, None] * ends[..., 0] + self.pb[t, None] * ends[..., 1] + self.pc[t, None]
        long = onp.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-9
        return ends[long], depth[long], self.owner[t][long], self.owner[s][long]

    def _edges(self, idx: onp.ndarray) -> onp.ndarray:
        """Each triangle's three inward edge functions (n, 3, 3): a u + b v + c >= 0 inside."""
        uv = self.uv[idx]
        s = onp.sign(_area2(uv))[:, None]
        p, q = uv, onp.roll(uv, -1, axis=1)
        e = q - p
        return onp.stack([-e[..., 1] * s, e[..., 0] * s, (e[..., 1] * p[..., 0] - e[..., 0] * p[..., 1]) * s], axis=-1)

    def split(self, uv: onp.ndarray, d: onp.ndarray, owner: onp.ndarray, partner: onp.ndarray | None = None
              ) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray, onp.ndarray]:
        """
        Sheet segments (k, 2, 2) [mm] at depths (k, 2) [mm] on solids `owner` (and `partner`, for a curve where two
        meet): their seen pieces and their pieces that only other solids hide, (m, 2, 2) [mm] each, and the segment
        each piece is of.
        """
        import shapely

        partner = owner if partner is None else partner
        length = onp.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)
        live = onp.flatnonzero(length > 1e-9)
        sg, tr = self.tree.query(shapely.linestrings(uv[live]))  # By boxes: the intervals below find the rest
        sg = live[sg]
        near = self.d.max(axis=1)[tr] > d[sg].min(axis=1) + _EPS  # Only what is nearer somewhere can hide
        sg, tr = sg[near], tr[near]
        a, b = uv[sg, 0], uv[sg, 1]
        edges = self._edges(tr)
        h = onp.hypot(edges[..., 0], edges[..., 1])
        fa = edges[..., 0] * a[:, None, 0] + edges[..., 1] * a[:, None, 1] + edges[..., 2]
        fb = edges[..., 0] * b[:, None, 0] + edges[..., 1] * b[:, None, 1] + edges[..., 2]
        # A line along an edge of another solid's triangle (as a wing's chord line along a nose cone's ruling): the
        # triangle shrunk by _EPS misses it, but the middles' rule counts it between two; grown by _EPS, it gives the
        # line its events
        along = ((onp.abs(fa) <= _EPS * h) & (onp.abs(fb) <= _EPS * h)).any(axis=1)
        along &= (self.owner[tr] != owner[sg]) & (self.owner[tr] != partner[sg])
        events_t, events_seg = [], []
        for margin, which in ((_EPS, onp.ones(len(sg), bool)), (-_EPS, along)):  # Shrunk, then grown
            lo, hi = onp.zeros(len(sg)), onp.ones(len(sg))
            for e in range(3):  # Where each triangle starts and stops being over it, and in front
                lo, hi = _bound(lo, hi, fa[:, e] - margin * h[:, e], fb[:, e] - fa[:, e])
            lo, hi = _bound(lo, hi, self.pa[tr] * a[:, 0] + self.pb[tr] * a[:, 1] + self.pc[tr] - d[sg, 0] - _EPS,
                            self.pa[tr] * (b[:, 0] - a[:, 0]) + self.pb[tr] * (b[:, 1] - a[:, 1]) - (d[sg, 1] - d[sg, 0]))
            ok = which & (hi - lo > 1e-9)
            events_t += [lo[ok], hi[ok]]
            events_seg += [sg[ok], sg[ok]]
        # The pieces between every two events along each segment (where a triangle that might hide it starts or ends),
        # each classed at its middle: seen, hidden only by other solids, or hidden by its own (left out)
        t = onp.concatenate([*events_t, onp.zeros(len(live)), onp.ones(len(live))])
        seg = onp.concatenate([*events_seg, live, live])
        order = onp.lexsort((t, seg))
        t, seg = t[order], seg[order]
        keep = (seg[:-1] == seg[1:]) & ((t[1:] - t[:-1]) * length[seg[:-1]] > 1e-9)
        k, t0, t1 = seg[:-1][keep], t[:-1][keep], t[1:][keep]
        if not len(k):
            empty = onp.zeros((0, 2, 2)), onp.zeros(0, int)
            return *empty, *empty
        mid = uv[k, 0] + ((t0 + t1) / 2)[:, None] * (uv[k, 1] - uv[k, 0])
        depth = d[k, 0] + (t0 + t1) / 2 * (d[k, 1] - d[k, 0])
        # One rule with the events: a solid covers a middle that lies inside one of its triangles shrunk by _EPS, or
        # within _EPS of two of them (on the edge between them); not one on the edge of its outline (a wing's root on a
        # fuselage's flat side)
        pi, ti = self.tree.query(shapely.points(mid), predicate="dwithin", distance=_EPS)
        e = self._edges(ti)
        inside = ((e[..., 0] * mid[pi, None, 0] + e[..., 1] * mid[pi, None, 1] + e[..., 2]) /
                  onp.hypot(e[..., 0], e[..., 1])).min(axis=1)
        nearer = (self._depth_at(mid[pi], ti) > depth[pi] + 10 * _EPS) & (inside > -_EPS)
        pi, ti, inside = pi[nearer], ti[nearer], inside[nearer]
        key = pi * len(self.solids) + self.owner[ti]
        size = len(k) * len(self.solids)
        covered = (onp.bincount(key, weights=(inside > _EPS).astype(float), minlength=size) > 0) | (
            onp.bincount(key, minlength=size) >= 2)
        covered = covered[key]
        mine = (self.owner[ti] == owner[k[pi]]) | (self.owner[ti] == partner[k[pi]])
        by_own, by_other = onp.zeros(len(k), bool), onp.zeros(len(k), bool)
        by_own[pi[covered & mine]] = True
        by_other[pi[covered & ~mine]] = True
        kind = onp.where(by_own, 2, onp.where(by_other, 1, 0))  # 0 seen, 1 hidden by others, 2 by its own
        # Runs of one kind along a segment, joined into one piece each
        start = onp.r_[True, (k[1:] != k[:-1]) | (kind[1:] != kind[:-1]) | (t0[1:] > t1[:-1] + 1e-12)]
        first = onp.flatnonzero(start)
        last = onp.r_[first[1:], len(k)] - 1
        k, kind, t0, t1 = k[first], kind[first], t0[first], t1[last]
        long = (t1 - t0) * length[k] > 10 * _EPS
        k, kind, t0, t1 = k[long], kind[long], t0[long], t1[long]
        xy = onp.stack([uv[k, 0] + t0[:, None] * (uv[k, 1] - uv[k, 0]), uv[k, 0] + t1[:, None] * (uv[k, 1] - uv[k, 0])],
                       axis=1)
        return xy[kind == 0], k[kind == 0], xy[kind == 1], k[kind == 1]

    def _lines(self) -> None:
        """Every solid's silhouette and drawn edges, and where solids meet, split into what is seen and what only other
        solids hide (`seen`, `hidden`)."""
        k = self.view.mm_per_m
        segs, owners = [], []
        for b, solid in enumerate(self.solids):
            for s in (solid.silhouette(self._area2[b], self.area_tol), solid.lines):
                segs.append(s), owners.append(onp.full(len(s), b))
        segs = onp.concatenate(segs) if segs else onp.zeros((0, 2, 3))
        owner = onp.concatenate(owners) if owners else onp.zeros(0, int)
        iuv, idd, iown, ipart = self._intersections()
        uv = onp.concatenate([self.view(segs), iuv])
        d = onp.concatenate([segs @ self.view.toward * k, idd])
        seen, seen_k, hidden, hidden_k = self.split(uv, d, onp.concatenate([owner, iown]),
                                                    onp.concatenate([owner, ipart]))
        self.seen, self.hidden = seen, hidden
        self.n_lines, self.n_meets = len(uv), len(iuv)

    ##### Regions

    def _regions(self) -> None:
        """The faces between the lines that are not hidden by their own solid, each labeled by the depth of each solid
        at a point inside it."""
        import shapely

        n = len(self.solids)
        lines = onp.concatenate([self.seen, self.hidden])  # Hidden too: a face closes where a seen line meets one
        if not len(lines):
            faces = onp.zeros(0, object)
        else:
            net = shapely.union_all(shapely.linestrings(lines), grid_size=_GRID)
            faces = onp.asarray(shapely.get_parts(shapely.polygonize(shapely.get_parts(net))))
            faces = faces[shapely.area(faces) > 0]
        points = shapely.point_on_surface(faces)
        pi, ti = self.tree.query(points, predicate="intersects")
        xy = shapely.get_coordinates(points)[pi]
        nearest = onp.full((len(faces), n), -onp.inf)  # Each solid's nearest surface at each face's point
        onp.maximum.at(nearest, (pi, self.owner[ti]), self._depth_at(xy, ti))
        self.faces = faces
        self.stacks = [tuple(int(b) for b in onp.argsort(-row, kind="stable") if onp.isfinite(row[b])) for row in nearest]
        self._visible: dict = {}
        self._cover: dict = {}

    def visible(self, b: int) -> Any:
        """What solid b shows: a (multi)polygon [mm]."""
        if b not in self._visible:
            self._visible[b] = self._union([f for f, s in zip(self.faces, self.stacks) if s and s[0] == b])
        return self._visible[b]

    def cover(self, b: int) -> Any:
        """All that solid b covers, seen or not (see-through only; else what it shows)."""
        if not self.see_through:
            return self.visible(b)
        if b not in self._cover:
            self._cover[b] = self._union([f for f, s in zip(self.faces, self.stacks) if b in s])
        return self._cover[b]

    @staticmethod
    def _union(faces: list) -> Any:
        import shapely

        return _clean(shapely.union_all(faces, grid_size=_GRID)) if faces else shapely.Polygon()

    def layers(self, zones: bool = True) -> list[tuple[Any, list[str | None]]]:
        """The sheet as regions [(polygon [mm], [the color of each solid there, nearest first])], each solid's
        `zones` (with `zones`) in their colors."""
        import shapely

        groups: dict = {}
        for face, stack in zip(self.faces, self.stacks):
            if stack:
                groups.setdefault(stack if self.see_through else stack[:1], []).append(face)
        out = []
        for stack, faces in groups.items():
            pieces = [(self._union(faces), [])]
            for b in stack:
                solid = self.solids[b]
                split = []
                for region, colors in pieces:
                    rest = region
                    for polygon, color in (solid.zones if zones else []):
                        z = shapely.make_valid(shapely.Polygon(self.view(polygon)))
                        x = _clean(shapely.intersection(rest, z, grid_size=_GRID))
                        if not x.is_empty:
                            split.append((x, colors + [color]))
                            rest = _clean(shapely.difference(rest, z, grid_size=_GRID))
                    if not rest.is_empty:
                        split.append((rest, colors + [solid.fill]))
                pieces = split
            out += pieces
        return out

    def lines_on(self, b: int, segments: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
        """Segments (k, 2, 3) [m] on solid b's surface, such as a part's edges: their seen pieces and their pieces that
        only other solids hide, (m, 2, 2) [mm] each."""
        segments = onp.asarray(segments, dtype=float).reshape(-1, 2, 3)
        seen, _, hidden, _ = self.split(self.view(segments), segments @ self.view.toward * self.view.mm_per_m,
                                        onp.full(len(segments), b))
        return seen, hidden

    def on(self, b: int, polyline: onp.ndarray) -> tuple[list[onp.ndarray], list[onp.ndarray]]:
        """A polyline (n, 3) [m] on solid b's surface, such as a control surface's outline: its seen pieces and its
        pieces that other solids hide, as polylines [mm]."""
        import shapely

        line = shapely.LineString(self.view(polyline))
        region = self.visible(b)
        return _polylines(shapely.intersection(line, region)), _polylines(shapely.difference(line, region))


##### Helpers


def _area2(uv: onp.ndarray) -> onp.ndarray:
    d1, d2 = uv[..., 1, :] - uv[..., 0, :], uv[..., 2, :] - uv[..., 0, :]
    return d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]


def _clip(poly: onp.ndarray, count: onp.ndarray, a: onp.ndarray, b: onp.ndarray, c: onp.ndarray
          ) -> tuple[onp.ndarray, onp.ndarray]:
    """Clip convex polygons (k, m, 2) of `count` points each to a u + b v + c >= 0 (Sutherland-Hodgman, all at once)."""
    k, m, _ = poly.shape
    idx = onp.arange(m)
    valid = idx[None, :] < count[:, None]
    nxt = onp.where(idx[None, :] + 1 < count[:, None], idx[None, :] + 1, 0)
    q = onp.take_along_axis(poly, nxt[..., None], axis=1)
    fp = a[:, None] * poly[..., 0] + b[:, None] * poly[..., 1] + c[:, None]
    fq = a[:, None] * q[..., 0] + b[:, None] * q[..., 1] + c[:, None]
    inside, cross = fp >= 0, (fp >= 0) != (fq >= 0)
    with onp.errstate(divide="ignore", invalid="ignore"):
        w = onp.where(cross, fp / (fp - fq), 0.0)
    x = poly + w[..., None] * (q - poly)
    cand = onp.stack([poly, x], axis=2).reshape(k, 2 * m, 2)
    mask = onp.stack([inside & valid, cross & valid], axis=2).reshape(k, 2 * m)
    order = onp.argsort(~mask, axis=1, kind="stable")
    cand = onp.take_along_axis(cand, order[..., None], axis=1)
    count = mask.sum(axis=1)
    return cand[:, : max(int(count.max()) if len(count) else 0, 1)], count


def _bound(lo: onp.ndarray, hi: onp.ndarray, alpha: onp.ndarray, beta: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """Narrow each interval [lo, hi] of t to where alpha + beta t > 0."""
    with onp.errstate(divide="ignore", invalid="ignore"):
        t = -alpha / beta
    lo = onp.where(beta > 0, onp.maximum(lo, t), lo)
    hi = onp.where(beta < 0, onp.minimum(hi, t), hi)
    return lo, onp.where((beta == 0) & (alpha <= 0), -1.0, hi)


def _clean(geom: Any) -> Any:
    """The polygons of a geometry, without slivers and pinholes of round-off."""
    import shapely

    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type == "Polygon" and g.area > _TINY:
            out.append(shapely.Polygon(g.exterior, [h for h in g.interiors if shapely.Polygon(h).area > _TINY]))
        elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
            c = _clean(g)
            out += list(getattr(c, "geoms", [c])) if not c.is_empty else []
    return shapely.MultiPolygon(out) if len(out) != 1 else out[0]


def _polylines(geom: Any) -> list[onp.ndarray]:
    """The lines of a geometry, as polylines (n, 2)."""
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        if g.geom_type in ("LineString", "LinearRing"):
            out.append(onp.asarray(g.coords))
        elif g.geom_type in ("MultiLineString", "GeometryCollection"):
            out += _polylines(g)
    return out
