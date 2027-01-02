"""
A built-up wing along its span as thin walls: the model of `_Sections.deflections()` and `_Sections.divergence_margin()`.

The sections of `WingStructure.sections()` give the walls: the graph of the walls that carry shear (its nodes and each
wall piece's Gauss points, where the section integrates), the webs, the caps and edge stock as booms, and the tubes.
Each contour point warps along the span on its own (u); each station's section, in a streamwise plane (the ribs'), is
rigid in its plane (v aft, w up, theta nose up, about the root's leading edge); all are linear between the stations.
The energy: the walls' and booms' E A (du/dy along their fibres)^2 at the section's own Gauss points (so a plane section
has the section's EA and EI), each wall element's G t gamma^2 (gamma the shear strain of the rigid motions and the
warping, with each fibre's slope where the wing tapers or sweeps; t in the stations' planes, as for E A: round a swept
nose 1 / cos of the sweep its own), and the open walls' and caps' own Saint-Venant torsion. A boom hangs on its node by
a link of its own material's shear stiffness across its width. At the root, the plane of symmetry, the members joined across
it have their warping held (films hold nothing), and the section is held.

Lane "walls" (2 January 2027) checked this idealization against a shell model with real ribs and Feather's own wall
code (fe.py): divergence within 5% on metal boxes with flat ribs, within 1% on Feather's wing as built.

One sparse symmetric solve gives every load case: SciPy's LU for numbers (with Jacobi scaling), CasADi's LDL in an
`Opti` (exact derivatives, by the same factorization), a dense solve for PyTorch and JAX. In double precision whatever
comes in, the results in the precision that came (JAX needs it enabled): the stiffnesses of Feather's carbon strip and
Mylar film differ by 4.5e8 after the scaling, and in single precision, the divergence margin of a balsa box read 0.14
for 0.42.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.common import _find_in, _get_single_precision, _map_tensors
from aerosandbox.numpy._dispatch import call_later, check_at_solution, hold
from aerosandbox.structures._built_up import _interpolant_at, _quadrature, _rectangle_torsion, _solve_spd, _values

_GRAVITY = 9.81  # [m/s^2], as AeroSandbox's dynamics


def _norm(a, b):
    return np.sqrt(a**2 + b**2)


def _double(x, name: str):
    """`x` in double precision, if it is of PyTorch or JAX (numbers and unknowns are)."""
    if np.library_of(x) == "jax":
        import jax

        if not jax.config.jax_enable_x64:
            raise ValueError(f"The walls along the span of the structure '{name}' (`deflections()`, `divergence_margin()`) are "
                             "solved in double precision, as its members' stiffnesses span decades that single precision "
                             "loses. JAX allows it once enabled: `jax.config.update(\"jax_enable_x64\", True)` at the start "
                             "of the script.")  # fmt: skip
    return _map_tensors(np.change_precision, x)


def _back(x, single):
    """`x` of PyTorch or JAX in `single`, the type of single precision that came in (`_get_single_precision()`), if any."""
    return x if single is None else _map_tensors(lambda v: np.change_precision(v, single), x)


class _Walls:
    """
    The walls of sections `secs` (`_Sections`) in streamwise planes, of their section `s` there (`_BuiltUp`), the members
    named in `cut_names` free at the root: the stiffness as groups of
    terms, and the places (stations at one place share their unknowns: where a layer ends).
    """

    def __init__(self, secs, s, cut_names=()):
        # A section of unknowns made its choices again from a list, now used up: which node a member lies at, as it chose
        # them, by the values at the initial guess
        replay, s._replay = s._replay, None
        try:
            self._build(secs, s, cut_names)
        finally:
            s._replay = replay

    def _build(self, secs, s, cut_names):
        self.name = secs.name
        S = onp.shape(_values(secs.y))[-1]
        places = secs._places
        self.places, self.P = places, int(places[-1]) + 1
        self.first = onp.array([int(onp.flatnonzero(places == p)[0]) for p in range(self.P)])  # A station of each place
        e0 = onp.flatnonzero(onp.diff(places) > 0)  # Each element from station e0 to e0 + 1, of their own properties
        self.e0 = e0
        y = self.y = secs.eta * secs._span  # Along the span, in the y-z plane (as the sections' `eta`)
        dy = (y[..., e0 + 1] - y[..., e0])[..., None]  # (..., ne, 1)
        chord_n = secs.chord
        shift = secs._le[0] - secs._le[0][..., :1]  # Aft from the root's leading edge
        self.section, self.shift = s, shift
        full = lambda v: v + 0 * chord_n  # noqa: E731  (..., S)
        X, Z = [], []  # Of each contour point (..., S)
        members: dict[int, set] = {}  # Of each point: the names of the members it belongs to
        EA: dict[int, Any] = {}  # Axial stiffness at a point [N], in the stations' planes
        own: list = []  # (member, point, share of its EA) for the forces of members
        positive: list = []  # What must be positive for a stiffness that is (see `_definite()`)
        elements = []  # Shear: (a, b, arc, twice the area about the origin, G t), each (..., S)
        thick = []  # Of the pieces' and webs' elements, in order: their thickness in the stations' planes per their own
        walls = s._walls
        place = walls["place"] if walls is not None else {}
        n_graph = len(s.nodes) if walls is not None else 0
        for k in range(n_graph):
            X.append(full(place[k][0] + shift)), Z.append(full(place[k][1]))
            members[k] = set()
        _, weights, Smat = _quadrature(s.n_points)
        G_ = s.n_points
        names_of_piece = []
        self.point_of: dict = {}  # Of each piece, cap, stock and tube (by the keys of `_BuiltUp._margin_data()`): its points
        self.element_of: dict = {}  # Of each piece, its elements in order, and of each web, its element
        for j, p in enumerate(s.wall_pieces):
            side, i = s.pieces[p]
            covers = [(k, c) for k, c in enumerate(s.covers) if s.mask[k, p] and c.material is not None]
            names = [c.name + ("" if c.side != "both" else f" ({side})") for _, c in covers]
            names_of_piece.append(names)
            a, b = s.edge_nodes[j]
            members[a] |= set(names)
            members[b] |= set(names)
            Xg, Zg, ds = walls["X"][..., j, :] + shift[..., None], walls["Z"][..., j, :], walls["ds"][..., j, :]
            chain = [a]
            for g in range(G_):
                k = len(X)
                X.append(Xg[..., g]), Z.append(Zg[..., g])
                members[k] = set(names)
                EA[k] = 0.0
                for (m, c), name in zip(covers, names):
                    Xl, Zl, dsl, t, E, G = s._layers[m]
                    if E is not None:  # Its area in the stations' planes, as the section's
                        cut = 1.0 if isinstance(s.cut, float) else s.cut[..., p, g]
                        part = full(E * t[..., p, 0] * dsl[..., p, g] * cut)
                        EA[k] = EA[k] + part
                        own.append((name, k, part))
                        positive.append((part, name, "at a point of its wall an axial stiffness E A of", "N"))
                chain.append(k)
            chain.append(b)
            self.point_of["piece", j] = chain
            # The running arc from the piece's start to each point, half its own (so each element has the halves of the
            # points' arcs beside it, positive as they are: the polynomial's running integral dipped below 0 between the
            # points where a cover is cut round a thin nose), and twice the area about the origin (its own quadrature),
            # and the rigid links from the nodes' places to the wall's ends (as the section's paths)
            tx, tz = s.tx[..., p, :], s.tz[..., p, :]
            per = ds / weights  # d(arc) / d(theta) at the points
            arc_to = np.cumsum(ds, axis=-1) - ds / 2
            area_to = ((Xg * tz - Zg * tx) * per) @ Smat.T
            arc_all, area_all = np.sum(ds, axis=-1), np.sum((Xg * tz - Zg * tx) * ds, axis=-1)
            link0 = self._link(place[a], walls["ends"][j][0], shift, f"{names[0]}'s start")
            link1 = self._link(walls["ends"][j][1], place[b], shift, f"{names[0]}'s end")
            # Its G t in the stations' planes, as its E A: its thickness there is t cut (1 / cos of the angle between
            # the sheet's normal and the plane), as an element's area of sheet is its arc times its length along the span
            # times cut (a cover where it runs up and down across a swept wing's stations, as round its nose)
            Gt, cuts = walls["Gt"][..., j], [1.0 if isinstance(s.cut, float) else s.cut[..., p, g] for g in range(G_)]
            for q in range(G_ + 1):
                cut = cuts[0] if q == 0 else cuts[-1] if q == G_ else (cuts[q - 1] + cuts[q]) / 2
                lo_arc = 0.0 if q == 0 else arc_to[..., q - 1]
                hi_arc = arc_all if q == G_ else arc_to[..., q]
                lo_area = 0.0 if q == 0 else area_to[..., q - 1]
                hi_area = area_all if q == G_ else area_to[..., q]
                arc, area = hi_arc - lo_arc, hi_area - lo_area
                if q == 0:
                    arc, area = arc + link0[0], area + link0[1]
                if q == G_:
                    arc, area = arc + link1[0], area + link1[1]
                self.element_of.setdefault(("piece", j), []).append(len(elements))
                elements.append([chain[q], chain[q + 1], full(arc), full(area), full(Gt * cut), j])
                thick.append(full(cut))
                positive.append((full(arc), ", ".join(names), "a wall element of length", "m"))
            positive.append((full(Gt), ", ".join(names), "a shear stiffness G t of", "N/m"))
        self.names_of_piece = names_of_piece
        webs = []  # (a, b, E t h, its members' name) for the webs' axial terms
        for k_web, (w, (a, b)) in enumerate(zip(s._webs, s.web_nodes)):
            Lw = _norm(X[a] - X[b], Z[a] - Z[b])
            # Its height between the caps, none where they overlap (the sections warn there: no room), and in series with
            # its shear, that of the caps it ends on, to their centers
            h = full(w["h"])
            room = hold(lambda h: tuple(bool(v) for v in onp.ravel(h > 0)), h, message=f"where the {w['web'].name} of the structure '{self.name}' has room")
            h = np.where(onp.reshape(onp.array(room), onp.shape(_values(h))), h, 0 * h)
            flexibility = h / (w["G"] * w["t"])
            for key, cap in s._caps.items():
                if s._web_of_cap.get(key) == k_web:
                    flexibility = flexibility + cap["h"] / 2 / (s._cap_of[key[0]].material.shear_modulus * cap["w"])
            E = w["E_stress"] * w["web"].cut ** 2  # Its material's modulus (the fibre rule below counts the slope)
            webs.append((a, b, full(E * w["t"] * h), w["web"].name, full(w["X"] + shift), full(w["top"]), full(w["bottom"])))
            self.element_of["web", k_web] = len(elements)
            elements.append([a, b, Lw, X[a] * Z[b] - Z[a] * X[b], Lw / full(flexibility), None])
            thick.append(full(w["web"].cut))
            members[a].add(w["web"].name), members[b].add(w["web"].name)
        self.webs = webs
        booms = []  # (node, member name, its own point)
        for (i, side), cap in s._caps.items():
            member = s._cap_of[i]
            k = s._node_of(side, member.x_over_c)
            if cap["E"] is None or k is None:
                continue
            name = member.name + ("" if member.side != "both" else f" ({side})")
            link = member.material.shear_modulus * cap["w"]
            booms.append((k, name, cap["X"], cap["Z"], cap["E_stress"] * member.cut**2 * cap["A"], link, ("cap", i, side)))
        for j_stock, stock in enumerate(s._stock):
            k = s._stock_node(stock["item"])
            if stock["E"] is None or k is None:
                continue
            link = stock["item"].material.shear_modulus * stock["t"]
            booms.append((k, stock["item"].name, stock["X"], stock["Z"], stock["E_stress"] * stock["item"].cut ** 2 * stock["A"], link, ("stock", j_stock)))
        for k, name, Xb, Zb, EAb, link, key in booms:
            i = self.point_of[key] = len(X)
            X.append(full(Xb + shift)), Z.append(full(Zb))
            members[i] = {name}
            EA[i] = full(EAb)
            own.append((name, i, EA[i]))
            L = _norm(X[i] - X[k], Z[i] - Z[k])
            elements.append([k, i, L, X[k] * Z[i] - Z[k] * X[i], full(link), None])
        for j_tube, tube in enumerate(s._tubes):  # A ring of walls about its center, of EA and EI exact (by the points' weights) and Bredt's GJ
            item = tube["tube"]
            D, d = np.asarray(item.diameter), np.asarray(item.inner_diameter)
            r = (D + d) / 4
            N_ = max(s.n_points, 4)
            phi = 2 * onp.pi * onp.arange(N_) / N_
            first = len(X)
            self.point_of["tube", j_tube] = list(range(first, first + N_))
            for q in range(N_):
                X.append(full(tube["X"] + shift + r * onp.cos(phi[q]))), Z.append(full(tube["Z"] + r * onp.sin(phi[q])))
                members[first + q] = {item.name}
                EA[first + q] = full(tube["E_stress"] * item.cut**2 * onp.pi / 4 * (D**2 - d**2) * item.cut / N_)
                own.append((item.name, first + q, EA[first + q]))
            side = 2 * r * onp.sin(onp.pi / N_)
            area = N_ / 2 * r**2 * onp.sin(2 * onp.pi / N_)
            Gt = full(tube["G"] * tube["J"] * N_ * side / (4 * area**2))
            for q in range(N_):
                a, b = first + q, first + (q + 1) % N_
                elements.append([a, b, full(side), X[a] * Z[b] - Z[a] * X[b], Gt, None])
        n = len(X)
        self.n, self.nd = n, n + 3
        self.X, self.Z = np.stack(X, axis=-1), np.stack(Z, axis=-1)  # (..., S, n)
        self.EA = np.stack([EA.get(k, 0 * chord_n) + 0 * chord_n for k in range(n)], axis=-1)
        self.own = own
        self.members = members
        # A cap bonded to a wall shares its shear over its half-width beside its node, as the section: the flexibility
        # of the elements it covers falls (which elements: held)
        Gt_of = [e[4] for e in elements]
        for (i, side), cap in s._caps.items():
            member = s._cap_of[i]
            k = s._node_of(side, member.x_over_c)
            if member.material is None or k is None:
                continue
            Gc = member.material.shear_modulus * full(cap["h"])
            half = full(cap["w"] / 2)
            for j, (a, b) in enumerate(s.edge_nodes):
                if k not in (a, b):
                    continue
                els = [q for q, e in enumerate(elements) if e[5] == j]
                els = els if k == a else els[::-1]
                arcs = [elements[q][2] for q in els]
                reach = hold(_covered, half, *arcs, message=f"which wall elements the {member.name}'s width covers, for the walls along the span")
                reach = onp.reshape(onp.array(reach, dtype=int), onp.shape(_values(half)))
                left = half
                for q, last in zip(els, range(len(els))):
                    whole, part = (reach > last).astype(float), (reach == last).astype(float)  # Covered wholly, or in part
                    o = whole * elements[q][2] + part * left
                    left = left - whole * elements[q][2]
                    Gt = elements[q][4]
                    Gt_of[q] = elements[q][2] / ((elements[q][2] - o) / Gt + o / (Gt + Gc))
        self.elements = [(e[0], e[1]) for e in elements]
        arc = np.stack([e[2] for e in elements], axis=-1)
        area = np.stack([e[3] for e in elements], axis=-1)
        Gt = np.stack(Gt_of, axis=-1)
        GJ = _own_GJ(s) + 0 * chord_n
        # Held at the root: the points of members joined there
        known = set().union(*members.values())
        unknown = [c for c in cut_names if c not in known and c not in {m.split(" (")[0] for m in known}]
        if unknown:
            raise ValueError(f"The structure '{self.name}' has no member {', '.join(map(repr, unknown))} to cut at the root: "
                             f"its members are {', '.join(sorted(known))}.")  # fmt: skip
        # Films hold nothing: too soft to hold their points, which would hold what hangs on them (a strip cut at the root)
        films = {c.name + suffix for c in s.covers if c.film for suffix in ("", " (upper)", " (lower)")}
        loose = lambda x: x in films or x in cut_names or x.split(" (")[0] in cut_names  # noqa: E731
        free_at_root = [k for k, m in members.items() if m and all(loose(x) for x in m)]
        held = [k for k in range(n) if k not in free_at_root]
        if not held:
            raise ValueError(f"The structure '{self.name}': `cut_at_root` names every member, so nothing holds the wing at its root.")
        nd = self.nd
        fixed = onp.array([n, n + 1, n + 2, *held])
        self.free = onp.setdiff1d(onp.arange(self.P * nd), fixed)
        # In double precision, whatever comes in (the results go back to that): the members' stiffnesses span decades
        # (Feather's carbon strip and its film 4.5e8 apart, after the scaling), which single precision loses
        self.single = _find_in([self.X, self.Z, self.EA, arc, area, Gt, GJ], _get_single_precision)
        double = functools.partial(_double, name=self.name)
        self.X, self.Z, self.EA, self.y, self.shift = map(double, (self.X, self.Z, self.EA, y, shift))
        self.thick = double(np.stack(thick, axis=-1))
        self.webs = [tuple(double(v) if k in (2, 4, 5, 6) else v for k, v in enumerate(w)) for w in self.webs]
        dy = (self.y[..., e0 + 1] - self.y[..., e0])[..., None]
        self._groups(self.y, dy, *map(double, (arc, area, Gt, GJ)))
        self.factor = self._definite(secs, [(double(v), *rest) for v, *rest in positive])

    def _definite(self, secs, positive):
        """
        Each point's E A, each wall element's length and each wall's G t must be positive (`positive`: of each, its value
        (..., S), its member and what it is), or the stiffness is indefinite, as a cover of no thickness makes: with values (an optimizer's start too), an error that names
        the member and the station. The factor of the stiffness (...): 1, and NaN for a design where one is not positive,
        as an optimizer's step (which IPOPT then takes back) or a trace.
        """
        y = _values(secs.y)
        found = []
        for value, member, what, unit in positive:
            v = _values(value)  # (NaN where traced: not known)
            if onp.any(v <= 0):
                k = tuple(onp.argwhere(v <= 0)[0])
                found.append((float(onp.broadcast_to(y, onp.shape(v))[k]), member, what, float(v[k]), unit))
        if found:
            y_, member, what, v, unit = min(found)
            amount = f"{v * 1e3:.3g} mm" if unit == "m" else f"{v:.3g} {unit}"
            raise ValueError(f"The structure '{self.name}': at {y_:.3g} m along the spar, its {member} has {what} {amount}, as a "
                             "thickness of 0 or less gives, where it must be above 0. So its walls along the span have nothing "
                             "there that holds them, and `deflections()` and `divergence_margin()` can't solve them: give each "
                             "member a thickness above 0.")  # fmt: skip
        if np.library_of([v for v, *_ in positive]) is None:
            return 1.0
        smallest = functools.reduce(np.minimum, [np.min(v, axis=-1) for v, *_ in positive])  # (NaN stays NaN)
        return np.where(smallest > 0, 1.0, onp.nan)

    @staticmethod
    def _link(A, B, shift, what):
        """The length and twice the area about the origin of the rigid link from place A to place B (0 where they are one)."""
        if A is B:
            return 0.0, 0.0
        dx, dz = A[0] - B[0], A[1] - B[1]
        apart = hold(lambda dx, dz: bool(onp.any(onp.hypot(dx, dz) > 0)), dx, dz, message=f"whether a wall's path ends off its node ({what})")
        if not apart:
            return 0.0, 0.0
        return _norm(dx, dz), (A[0] + shift) * B[1] - A[1] * (B[0] + shift)

    def _groups(self, y, dy, arc, area, Gt, GJ):
        """The stiffness as groups of (columns (M, k) of an element's 2 (n + 3) unknowns, coefficients (..., ne, M, k), weights (..., ne, M))."""
        n, nd, e0 = self.n, self.nd, self.e0
        X, Z = self.X, self.Z
        XA, XB, ZA, ZB = X[..., e0, :], X[..., e0 + 1, :], Z[..., e0, :], Z[..., e0 + 1, :]
        mid = lambda v: (v[..., e0, :] + v[..., e0 + 1, :]) / 2  # noqa: E731
        st = lambda *cs: np.stack(cs, axis=-1)  # noqa: E731
        rigid = onp.array([n, n + 1, n + 2, nd + n, nd + n + 1, nd + n + 2])
        groups = []
        # The points' axial stiffness: strain along a fibre (X', 1, Z') of d/dy(u + X' dx + Z' dz) / g^2, its area normal to
        # it that in the plane / g, its length g dy
        Xs, Zs = (XB - XA) / dy, (ZB - ZA) / dy
        one = 0 * Xs + 1
        c = st(-one / dy, one / dy, -Xs / dy, -Zs / dy, -(Xs * ZA - Zs * XA) / dy, Xs / dy, Zs / dy, (Xs * ZB - Zs * XB) / dy)
        g2 = 1 + Xs**2 + Zs**2
        cols = onp.concatenate([onp.arange(n)[:, None], nd + onp.arange(n)[:, None], onp.broadcast_to(rigid, (n, 6))], axis=-1)
        groups.append((cols, c, mid(self.EA) * dy / g2**2))
        self._axial = (c, mid(self.EA) / g2**1.5)  # Its force along the fibre per (c . unknowns)
        # The webs' axial stiffness, at two Gauss points up each (linear between its nodes)
        self._web_axial = None
        if self.webs:
            a = onp.array([w[0] for w in self.webs])
            b = onp.array([w[1] for w in self.webs])
            EAw, Xw_, top, bottom = (np.stack([w[k] for w in self.webs], axis=-1) for k in (2, 4, 5, 6))
            cs, ws, colss = [], [], []
            for g in (-1 / onp.sqrt(3), 1 / onp.sqrt(3)):  # At the web's own points, its warping linear between its nodes
                z = top + (bottom - top) * (1 + g) / 2
                sb = (Z[..., a] - z) / (Z[..., a] - Z[..., b])  # At each station, so that rigid turns strain nothing
                sbA, sbB = sb[..., e0, :], sb[..., e0 + 1, :]
                x0, x1, z0, z1 = Xw_[..., e0, :], Xw_[..., e0 + 1, :], z[..., e0, :], z[..., e0 + 1, :]
                Xw, Zw = (x1 - x0) / dy, (z1 - z0) / dy
                o = 0 * Xw + 1
                cs.append(st(-(1 - sbA) / dy, -sbA / dy, (1 - sbB) / dy, sbB / dy, -Xw / dy, -Zw / dy, -(Xw * z0 - Zw * x0) / dy,
                             Xw / dy, Zw / dy, (Xw * z1 - Zw * x1) / dy))  # fmt: skip
                g2w = 1 + Xw**2 + Zw**2
                ws.append((mid(EAw) / 2, g2w))
                colss.append(onp.concatenate([a[:, None], b[:, None], nd + a[:, None], nd + b[:, None], onp.broadcast_to(rigid, (len(a), 6))], axis=-1))
            c = np.concatenate(cs, axis=-2)
            EAm = np.concatenate([w_ for w_, _ in ws], axis=-1)
            g2w = np.concatenate([g_ for _, g_ in ws], axis=-1)
            groups.append((onp.concatenate(colss), c, EAm * dy / g2w**2))
            self._web_axial = (c, EAm / g2w**1.5)
        # Shear of each wall element at its middle: du/ds + d(t . in-plane displacement)/dy, the tangent t of the chord
        # from a to b over the arc (so |t| <= 1), its twice-area the path's (rigid turns strain nothing), the fibres oblique
        a = onp.array([e[0] for e in self.elements])
        b = onp.array([e[1] for e in self.elements])
        xa, xb, za, zb = (XA[..., a] + XB[..., a]) / 2, (XA[..., b] + XB[..., b]) / 2, (ZA[..., a] + ZB[..., a]) / 2, (ZA[..., b] + ZB[..., b]) / 2
        ds = mid(arc)
        tx, tz = (xb - xa) / ds, (zb - za) / ds
        Xs = ((XB[..., a] - XA[..., a]) + (XB[..., b] - XA[..., b])) / 2 / dy
        Zs = ((ZB[..., a] - ZA[..., a]) + (ZB[..., b] - ZA[..., b])) / 2 / dy
        x0, x1 = (XA[..., a] + XA[..., b]) / 2, (XB[..., a] + XB[..., b]) / 2
        z0, z1 = (ZA[..., a] + ZA[..., b]) / 2, (ZB[..., a] + ZB[..., b]) / 2
        r = (tz * Xs - tx * Zs) / 2
        rho0, rho1 = tx * z0 - tz * x0, tx * z1 - tz * x1
        delta = -mid(area) / ds - (rho0 + rho1) / 2  # Its mean along the true path, the same at both stations
        rho0, rho1 = rho0 + delta, rho1 + delta
        o = 0 * ds + 1
        c = st(-0.5 / ds, 0.5 / ds, -0.5 / ds, 0.5 / ds, -tx / dy, -tz / dy, -rho0 / dy + r, tx / dy, tz / dy, rho1 / dy + r)
        gg = np.sqrt(1 + Xs**2 + Zs**2)
        sn = (tx * Xs + tz * Zs) / gg
        cn = np.sqrt(1 - sn**2)
        Bn = st(-0.5 / dy * o, -0.5 / dy * o, 0.5 / dy * o, 0.5 / dy * o, -Xs / dy, -Zs / dy, -(Xs * z0 - Zs * x0) / dy,
                Xs / dy, Zs / dy, (Xs * z1 - Zs * x1) / dy)  # fmt: skip
        c = c / (gg * cn)[..., None] - (2 * sn / cn / gg**2)[..., None] * Bn  # Between the fibre and its normal in the sheet
        cols = onp.concatenate([a[:, None], b[:, None], nd + a[:, None], nd + b[:, None], onp.broadcast_to(rigid, (len(a), 6))], axis=-1)
        groups.append((cols, c, mid(Gt) * ds * dy))
        self._shear = (c, mid(Gt))
        # Own torsion
        cols = onp.array([[n + 2, nd + n + 2]])
        c = st(-1 / dy, 1 / dy)
        GJm = ((GJ[..., e0] + GJ[..., e0 + 1]) / 2)[..., None]
        groups.append((cols, c, GJm * dy))
        self.groups = groups

    ##### The solve

    def _triplets(self):
        """Rows, columns (numbers) and values (..., T) of the stiffness, in the order of the groups (made once)."""
        if getattr(self, "_stiffness", None) is not None:
            return self._stiffness
        nd, ne = self.nd, len(self.e0)
        offset = (nd * onp.arange(ne))[:, None, None]
        rows, columns, values = [], [], []
        for cols, c, w in self.groups:
            k = cols.shape[-1]
            glob = offset + cols[None]  # (ne, M, k)
            rows.append(onp.repeat(glob[..., :, None], k, -1).ravel())
            columns.append(onp.repeat(glob[..., None, :], k, -2).ravel())
            v = w[..., None, None] * c[..., :, None] * c[..., None, :]
            values.append(np.reshape(v, (*np.shape(v)[:-4], -1)))
        factor = self.factor if np.ndim(self.factor) == 0 else self.factor[..., None]
        self._stiffness = onp.concatenate(rows), onp.concatenate(columns), np.concatenate(values, axis=-1) * factor
        return self._stiffness

    def solve(self, F, values=None):
        """
        The unknowns (..., P, n + 3) under generalized forces F (..., P, 3) at the places' v, w, theta; by numbers with the
        stiffness's `values` of `_triplets()`, if given.
        """
        nd, P, n = self.nd, self.P, self.n
        F = _double(F, self.name)
        every = np.concatenate([0 * F[..., :1] * onp.zeros(n), F], axis=-1)  # No forces along the span
        Ff = np.reshape(every, (*np.shape(F)[:-2], P * nd))[..., self.free]
        library = np.library_of([F, *[g[1] for g in self.groups], *[g[2] for g in self.groups]])
        if values is not None:
            uf = self._solve_numbers(Ff, values)
        elif library is None:
            uf = self._solve_numbers(Ff, self._triplets()[2])
        elif library == "unsolved":
            uf = self._solve_unsolved(Ff)
        else:
            uf = self._solve_dense(Ff)
        # Back into all unknowns, by their places among the free ones: the held ones are zero
        position = onp.full(P * nd, len(self.free))
        position[self.free] = onp.arange(len(self.free))
        u = np.concatenate([uf, 0 * uf[..., :1]], axis=-1)[..., position]
        return np.reshape(u, (*np.shape(u)[:-1], P, nd))

    def _solve_numbers(self, Ff, values):
        from scipy import sparse
        from scipy.sparse import linalg

        if getattr(self, "_nonzeros", None) is None:  # Where the triplets go among the free unknowns' nonzeros
            rows, columns = self._triplets()[:2]
            keep, unique, where = _pattern(rows.tobytes(), columns.tobytes(), self.free.tobytes(), self.P * self.nd)
            n = len(self.free)
            pointers = onp.concatenate([[0], onp.cumsum(onp.bincount(unique // n, minlength=n))])
            self._nonzeros = keep, where, len(unique), unique % n, pointers, onp.flatnonzero(unique % n == unique // n)
        keep, where, nnz, r, pointers, diagonal = self._nonzeros
        values = onp.asarray(values, dtype=float)
        batch_K = values.shape[:-1]
        Ff = onp.asarray(Ff, dtype=float)
        out = onp.array(onp.broadcast_to(Ff, onp.broadcast_shapes(batch_K, Ff.shape[:-1]) + Ff.shape[-1:]))
        for index in onp.ndindex(*batch_K):  # One factorization for each design, for all its load cases
            data = onp.bincount(where, weights=values[index][keep], minlength=nnz)
            if not onp.all(onp.isfinite(data)):  # (An optimizer's step where it is not positive definite: `_definite()`)
                (out[index] if batch_K else out)[...] = onp.nan
                continue
            scale = 1 / onp.sqrt(data[diagonal])  # Jacobi: the members' stiffnesses span decades
            lu = linalg.splu(sparse.csc_matrix((data * scale[r] * onp.repeat(scale, onp.diff(pointers)), r, pointers), shape=(len(scale),) * 2))
            here = out[index] if batch_K else out
            flat = here.reshape(-1, here.shape[-1]).T
            here[...] = (scale[:, None] * lu.solve(scale[:, None] * flat)).T.reshape(here.shape)
        return out

    def _solve_dense(self, Ff):
        """For PyTorch and JAX: the dense stiffness from each element's own (2 (n + 3))^2 block, by `np.linalg.solve()`."""
        nd, P = self.nd, self.P
        Ke: Any = 0.0
        for cols, c, w in self.groups:
            M, k = cols.shape
            one_hot = onp.zeros((M, k, 2 * nd))
            one_hot[onp.arange(M)[:, None], onp.arange(k)[None, :], cols] = 1.0
            A = (c[..., None, :] @ one_hot)[..., 0, :]  # (..., ne, M, 2 nd)
            Ke = Ke + np.swapaxes(A, -1, -2) @ (w[..., None] * A)
        zero = 0 * Ke[..., 0, :nd, :nd]
        rows = []
        for p in range(P):
            blocks = [zero] * P
            blocks[p] = (Ke[..., p - 1, nd:, nd:] if p else zero) + (Ke[..., p, :nd, :nd] if p < P - 1 else zero)
            if p < P - 1:
                blocks[p + 1] = Ke[..., p, :nd, nd:]
            if p:
                blocks[p - 1] = Ke[..., p - 1, nd:, :nd]
            rows.append(np.concatenate(blocks, axis=-1))
        K = np.concatenate(rows, axis=-2)
        K = K[..., self.free, :][..., :, self.free] * (self.factor if np.ndim(self.factor) == 0 else self.factor[..., None, None])
        return np.linalg.solve(K, Ff[..., None])[..., 0]

    def _solve_unsolved(self, Ff):
        """In an `Opti`: one step for the optimizer, CasADi's sparse LDL of the stiffness, whose entries are unknowns."""
        rows, columns, values = self._triplets()
        if np.ndim(values) > 1:
            raise ValueError(f"The structure '{self.name}': in an optimization, the walls along the span take one design, not a batch.")
        operation = _sparse_solve(rows, columns, self.free, self.P * self.nd, np.get_value(values))
        batch = np.shape(Ff)[:-1]
        flat = np.reshape(Ff, (-1, np.shape(Ff)[-1])).T if batch else np.reshape(Ff, (-1, 1))
        solved = operation(values, flat)
        return np.reshape(solved.T, (*batch, len(self.free))) if batch else np.reshape(solved, (len(self.free),))

    ##### What the unknowns give

    def _strains(self, u):
        """
        Of unknowns u (..., P, n + 3): at the elements' middles, the strain along the span of each point (..., ne, n) and of
        each web's two points (..., ne, 2 W: its upper ones, then its lower; None without webs), of the stress E / g, and
        the shear flow of each wall element (..., ne, elements).
        """
        n = self.n
        A, B = u[..., :-1, :], u[..., 1:, :]  # Of each element's two places (..., ne, nd)
        rA, rB = A[..., n : n + 3], B[..., n : n + 3]
        rigid = lambda c, k: np.sum(c[..., k : k + 3] * rA[..., None, :], axis=-1) + np.sum(c[..., k + 3 : k + 6] * rB[..., None, :], axis=-1)  # noqa: E731
        c, _ = self._axial
        strain = c[..., 0] * A[..., :n] + c[..., 1] * B[..., :n] + rigid(c, 2)
        webs = None
        if self._web_axial is not None:
            cw, _ = self._web_axial
            a = onp.array([w[0] for w in self.webs] * 2)
            b = onp.array([w[1] for w in self.webs] * 2)
            webs = cw[..., 0] * A[..., a] + cw[..., 1] * A[..., b] + cw[..., 2] * B[..., a] + cw[..., 3] * B[..., b] + rigid(cw, 4)
        cs, Gt = self._shear
        a = onp.array([e[0] for e in self.elements])
        b = onp.array([e[1] for e in self.elements])
        gamma = cs[..., 0] * A[..., a] + cs[..., 1] * A[..., b] + cs[..., 2] * B[..., a] + cs[..., 3] * B[..., b] + rigid(cs, 4)
        return strain, webs, Gt * gamma

    def member_forces(self, u):
        """The axial force [N] of each member along its fibres, tension positive, at the stations (..., S), by name."""
        e0 = self.e0
        strain, web_strain, _ = self._strains(u)
        force = self._axial[1] * strain  # (..., ne, n)
        out: dict[str, Any] = {}
        for name, point, part in self.own:
            share = part / self.EA[..., point]
            share_m = (share[..., e0] + share[..., e0 + 1]) / 2
            out[name] = out.get(name, 0.0) + share_m * force[..., point]
        if self._web_axial is not None:
            fw = self._web_axial[1] * web_strain
            W = len(self.webs)
            for i, w in enumerate(self.webs):
                out[w[3]] = out.get(w[3], 0.0) + fw[..., i] + fw[..., W + i]
        return {name: self._at_stations(f) for name, f in out.items()}

    def _at_stations(self, v):
        """Of values at the elements' middles (..., ne): at the stations (..., S), the mean of the two beside each, and
        linear to the ends."""
        ne = np.shape(v)[-1]
        if ne == 1:
            at_places = np.concatenate([v, v], axis=-1)
        else:
            inner = (v[..., :-1] + v[..., 1:]) / 2
            at_places = np.concatenate([1.5 * v[..., :1] - 0.5 * v[..., 1:2], inner, 1.5 * v[..., -1:] - 0.5 * v[..., -2:-1]], axis=-1)
        return at_places[..., self.places]


def _own_GJ(s) -> Any:
    """Of a section `s` (`_BuiltUp`): its own torsion, the open walls' G b t^3 / 3, the webs', the caps' (without its closed cells)."""
    GJ: Any = 0.0
    for Xl, Zl, dsl, t, E, G in s._layers:
        if G is not None:
            GJ = GJ + G * np.sum(np.sum(t**3 * dsl, axis=-1), axis=-1) / 3
    for w in s._webs:
        GJ = GJ + w["G"] * w["h"] * w["t"] ** 3 / 3
    for (i, side), cap in s._caps.items():
        member = s._cap_of[i]
        if member.material is not None:
            J = _rectangle_torsion(cap["w"], cap["h"]) if member.own_torsion is None else np.asarray(member.own_torsion)
            GJ = GJ + member.material.shear_modulus * J
    return GJ


def _covered(half, *arcs) -> Any:
    """Of values: at each station, the index of the element (from the node) where a cap's half-width ends."""
    total = onp.zeros_like(onp.asarray(half, dtype=float))
    reach = onp.full(onp.shape(total), len(arcs), dtype=int)
    for q, a in enumerate(arcs):
        ends_here = (reach == len(arcs)) & (total + a >= half)
        reach = onp.where(ends_here, q, reach)
        total = total + a
    return tuple(onp.ravel(reach).tolist()) if reach.ndim else int(reach)


@functools.lru_cache(maxsize=8)
def _pattern(rows: bytes, columns: bytes, free: bytes, N: int):
    r, c, f = (onp.frombuffer(x, dtype=onp.int64) for x in (rows, columns, free))
    position = -onp.ones(N, dtype=onp.int64)
    position[f] = onp.arange(len(f))
    keep = (position[r] >= 0) & (position[c] >= 0)
    fr, fc = position[r[keep]], position[c[keep]]
    key = fc * len(f) + fr  # Column-major: CasADi's order
    unique, where = onp.unique(key, return_inverse=True)
    return keep, unique, where


def _sparse_solve(rows, columns, free, N, values):
    """
    An `Operation` x = K_ff^-1 F of the free unknowns, K from the triplets (rows, columns, values) whose duplicates add,
    Jacobi-scaled by its diagonal at `values` (a constant): in CasADi, a sparse matrix of the fixed pattern and `solve(K,
    F, "ldl")`, whose derivatives are exact; for numbers, SciPy's LU.
    """
    from scipy import sparse
    from scipy.sparse import linalg

    from aerosandbox.numpy._unsolved import Operation

    rows, columns, free = (onp.asarray(x, dtype=onp.int64) for x in (rows, columns, free))
    keep, unique, where = _pattern(rows.tobytes(), columns.tobytes(), free.tobytes(), N)
    n = len(free)
    r, c = (unique % n).astype(int), (unique // n).astype(int)
    pointers = onp.concatenate([[0], onp.cumsum(onp.bincount(c, minlength=n))]).astype(int)
    K = sparse.csc_matrix((onp.asarray(values, dtype=float), (rows, columns)), shape=(N, N))[free][:, free]
    scale = 1 / onp.sqrt(K.diagonal())
    # P (nonzeros, triplets): the kept triplets summed into the nonzeros, times the scaling
    P = sparse.csc_matrix(((scale[r] * scale[c])[where], (where, onp.flatnonzero(keep))), shape=(len(unique), len(rows)))
    P.sort_indices()
    cache: dict = {}

    def compute(values, F):
        K = sparse.csc_matrix((P @ onp.asarray(values, dtype=float), r, pointers), shape=(n, n))
        F = onp.asarray(F, dtype=float)
        return scale[:, None] * linalg.splu(K).solve(scale[:, None] * F)

    def to_casadi(values, F):
        import casadi as cas

        if "P" not in cache:
            cache["pattern"] = cas.Sparsity(n, n, pointers.tolist(), r.tolist())
            cache["P"] = cas.DM(cas.Sparsity(P.shape[0], P.shape[1], P.indptr.tolist(), P.indices.tolist()), P.data)
        K = cas.MX(cache["pattern"], cas.mtimes(cache["P"], cas.vec(cas.MX(values))))
        D = cas.diag(cas.DM(scale))
        return cas.mtimes(D, cas.solve(K, cas.mtimes(D, cas.MX(F)), "ldl"))

    return Operation("walls_solve", compute, to_casadi)



##### Where loads lie on the structure


def _dot(a, b):
    return np.sum(a * b, axis=-1)


class _Span:
    """
    The wing's span in the y-z plane (through its cross-sections' quarter chords, as `Wing.span()`): where a point lies
    along it, how far aft of the root's leading edge, and how far up from it (normal to the span in the y-z plane), and
    the forces at a point aft and up. A wing that runs to the left, or loads of the other half of a symmetric wing, are
    taken in their mirror image.
    """

    def __init__(self, secs):
        wing = secs._wing
        quarter = wing._compute_points(0.25, 0.0)
        yz = quarter[..., 1:]
        steps = yz[1:] - yz[:-1]
        self.lengths = np.sqrt(_dot(steps, steps))
        along = [0.0 * self.lengths[0]]
        for k in range(len(wing.xsecs) - 1):
            along.append(along[-1] + self.lengths[k])
        self.start, self.along, self.name = yz[:-1], np.stack(along, axis=-1), wing.name
        self.direction = steps / self.lengths[..., None]
        self.x0 = secs._le[0][..., 0]
        ends = [wing._compute_points(f, 0.0)[..., 0] for f in (0.0, 1.0)]  # The x of each cross-section's chord's ends
        self.fore, self.aft, self.structure = np.fmin(*ends), np.fmax(*ends), secs.name
        self.left = hold(lambda d: bool(onp.sum(d[..., 0]) < 0), steps, message=f"whether the wing '{wing.name}' runs to the left")
        if self.left:
            self.start, self.direction = self.start * onp.array([-1.0, 1.0]), self.direction * onp.array([-1.0, 1.0])
        self.up = np.stack([-self.direction[..., 1], self.direction[..., 0]], axis=-1)  # Normal to the span, in the y-z plane

    def bay(self, s):
        """Of places `s` along the span (numbers or unknowns): the index of the bay of each (held)."""
        def find(s, along):
            k = onp.searchsorted(onp.asarray(along, dtype=float)[1:-1], onp.asarray(s, dtype=float), side="right")
            return tuple(int(i) for i in onp.ravel(k))

        return onp.array(hold(find, s, self.along, message=f"in which bay of the wing '{self.name}' a load lies"), dtype=int)

    def local(self, points, forces=None):
        """Points (N, 3) in the wing's axes: along the span, aft and up (and the forces (..., N, 3): aft and up)."""
        yz = points[..., 1:]
        other = hold(lambda yz, start: bool(onp.mean(yz[..., 0]) * (-1 if onp.mean(start[..., 0]) < 0 else 1) < -1e-12), yz, self.start,
                     message="which half of a symmetric wing the loads are of")  # fmt: skip
        flip = onp.array([-1.0, 1.0]) if other != self.left else 1.0
        yz = yz * flip

        def nearest(yz, start, direction, lengths, x, along, fore, aft):  # The bay that each point lies over (least distance to
            d = yz[:, None, :] - start[None]  # its segment), where it lies within a chord of the wing's chord there
            t = onp.clip(onp.sum(d * direction[None], axis=-1), 0, lengths[None])
            off = onp.linalg.norm(d - t[..., None] * direction[None], axis=-1)
            k = onp.argmin(off, axis=-1)
            i = onp.arange(len(k))
            s = along[k] + onp.sum(d[i, k] * direction[k], axis=-1)
            f = t[i, k] / lengths[k]
            fore_k, aft_k = fore[k] + f * (fore[k + 1] - fore[k]), aft[k] + f * (aft[k + 1] - aft[k])
            chord = aft_k - fore_k
            misses = [(fore_k - x, "ahead of its leading edge"), (x - aft_k, "aft of its trailing edge"), (s - along[-1], "beyond its tip"),
                      (-s, "inboard of its root")]  # fmt: skip
            for distance, where in misses:
                if onp.any(distance > chord):
                    j = int(onp.argmax(distance - chord))
                    raise ValueError(f"The loads given to the structure '{self.structure}' lie off its wing '{self.name}': the load at "
                                     f"x = {x[j]:.3g} m, {s[j]:.3g} m along the span, lies {distance[j]:.3g} m {where} there, more than "
                                     f"a chord ({chord[j]:.3g} m). Are they of another wing? `get_spanwise_loads(wing)` takes the "
                                     "wing, by default the airplane's first.")  # fmt: skip
            return tuple(int(j) for j in k)

        k = onp.array(hold(nearest, yz, self.start, self.direction, self.lengths, points[..., 0], self.along, self.fore, self.aft,
                           message=f"in which bay of the wing '{self.name}' each load lies"), dtype=int)  # fmt: skip
        d = yz - self.start[k]
        s = self.along[k] + _dot(d, self.direction[k])
        out = [s, points[..., 0] - self.x0, _dot(d, self.up[k])]
        if forces is not None:
            out += [forces[..., 0], _dot(forces[..., 1:] * flip, self.up[k])]
        return out


def _hats(yq, yp):
    """
    The weights (N, P) of linear interpolation at yq (N,) between the places yp (P,): nothing inboard of the root (that
    goes into the clamp), and outboard of the tip, its last element's extended, so that a load there keeps its moment
    about the chord's direction (kept at the tip, a force e aft of a swept line's tip point, normal to it, lost e sin^2
    of the sweep of its arm about the line). Which interval each lies in: held.
    """
    P = np.shape(yp)[-1]

    def interval(q, p):
        return tuple(int(k) for k in onp.clip(onp.searchsorted(onp.asarray(p, dtype=float), onp.asarray(q, dtype=float), side="right") - 1, -1, P - 1).ravel())

    k = onp.array(hold(interval, yq, yp, message="between which stations of a structure each load lies"), dtype=int)
    inside = k >= 0
    lo, hi = onp.clip(k, 0, P - 2), onp.clip(k + 1, 1, P - 1)
    t = (yq - yp[..., lo]) / (yp[..., hi] - yp[..., lo])
    eye = onp.eye(P)
    return (inside * (1 - t))[..., None] * eye[lo] + (inside * t)[..., None] * eye[hi]


def _generalized(walls, span, points, forces, couples=None):
    """
    The forces (..., N, 3) at points (N, 3) in the wing's axes, and nose-up couples (..., N) about the span: at the places'
    chordwise, upward and nose-up unknowns (..., P, 3). The force along the span is left out.
    """
    yq, xq, zq, Fx, Fz = span.local(points, forces)
    W = _hats(yq, walls.y[..., walls.first])
    torque = -xq * Fz + zq * Fx + (0.0 if couples is None else couples)
    return np.stack([Fx @ W, Fz @ W, torque @ W], axis=-1)


def _weight(walls, span, load_factor):
    """The structure's weight times the load factor, at its centers of gravity: at the places (..., P, 3)."""
    s, e0, y = walls.section, walls.e0, walls.y
    dy = y[..., e0 + 1] - y[..., e0]
    S = np.shape(y)[-1]
    ends = onp.zeros((len(e0), S))
    ends[onp.arange(len(e0)), e0] = 0.5
    ends[onp.arange(len(e0)), e0 + 1] += 0.5
    weights = dy @ ends  # Of each station, for a load per length linear along each element
    up = span.up[span.bay(y)]  # The sections' up, of their bays
    f = -np.asarray(load_factor)[..., None] * _GRAVITY * s.mass_per_length  # [N/m] down, (..., S)
    fz = f * up[..., 1]  # (Gravity's part along the span is left out; none of it is aft)
    at = onp.eye(walls.P)[walls.places]  # (S, P)
    return np.stack([0 * fz @ at, (fz * weights) @ at, ((-(s.x_cg + walls.shift) * fz) * weights) @ at], axis=-1)


##### The results


class _State:
    """
    The walls' strains along the span and shear flows at the stations, under unknowns u (..., P, n + 3) of `walls`, as the
    rows of the margins of the sections `secs` take them (`_BuiltUp._margin_data(state=)` of their section normal to the
    line, the rows of `margins()`): at each station, the plane e + kx X + kz Z fitted to the points' strains by their EA
    (in that section's axes) and each point's departure from it, where members lag behind plane sections (near the root,
    where members end, on open walls); the pieces' and webs' shear flows (as the section's of a unit shear: start flows
    "q", and "running" ones along the pieces, of their Gauss points' polynomial); and the twist rate [rad/m].

    The walls lie in the stations' streamwise planes, the rows in the planes normal to the line (where a panel's width,
    thickness and curvature are those across its fibres), at the same x/c: its X the walls' times the cosine of the
    line's sweep. Strains: the sections' along the line are a fibre's times 1 / cos^2 of its angle to the line (as their
    moduli E / cut^2 take them), so the walls' along the span times (1 + T^2) / (1 + X' T)^2, X' the fibre's slope aft per
    span and T the line's. Shear flows: the walls' are their G t gamma, of the thickness in the stations' planes (that of
    a web swept 30 degrees 1.15 times its own), so a sheet's flow is theirs times its thickness in the normal planes over
    that (swept 30 degrees, read as the walls' own, a web's buckling read 0.55 times, the skins' 2.0 to 2.5 times and
    their shear up to 1.27 times those of `margins()`).
    """

    def __init__(self, walls, u, secs):
        self.walls = walls
        s, normal = walls.section, secs._results["section"]
        stations = lambda v: np.swapaxes(walls._at_stations(np.swapaxes(v, -1, -2)), -1, -2)  # noqa: E731  (..., S, m)
        strain, webs, flows = walls._strains(u)
        e0, y = walls.e0, walls.y
        mid = lambda v: (v[..., e0, :] + v[..., e0 + 1, :]) / 2  # noqa: E731  At the elements' middles
        slope = lambda X: (X[..., e0 + 1, :] - X[..., e0, :]) / (y[..., e0 + 1] - y[..., e0])[..., None]  # noqa: E731
        T = slope((secs._f0 * secs.chord + walls.shift)[..., None])
        turned = lambda X: (1 + T**2) / (1 + slope(X) * T) ** 2  # noqa: E731
        strain = strain * turned(walls.X)
        if webs is not None:
            webs = webs * np.concatenate([turned(np.stack([w[4] for w in walls.webs], axis=-1))] * 2, axis=-1)
        k = np.shape(walls.thick)[-1]
        thick = mid(walls.thick)  # Of the pieces' elements, then the webs'
        if normal._webs:
            cut = np.stack([np.asarray(w["web"].cut) + 0 * secs.chord for w in normal._webs], axis=-1)
            thick = thick / np.concatenate([1 + 0 * thick[..., : k - len(normal._webs)], mid(cut)], axis=-1)
        flows = np.concatenate([flows[..., :k] / thick, flows[..., k:]], axis=-1)
        strain, flows, webs = stations(strain), stations(flows), None if webs is None else stations(webs)
        self.points, self.webs = strain, webs
        self._keys = {("cap", *a): ("cap", *b) for a, b in zip(normal._caps, s._caps)}  # The normal section's caps: the walls'
        X, Z, w = (walls.X - walls.shift[..., None]) * secs.cos_sweep[..., None], walls.Z, walls.EA
        basis = [1.0 + 0 * X, X, Z]
        M = np.stack([np.stack([np.sum(w * f * g, axis=-1) for g in basis], axis=-1) for f in basis], axis=-2)
        fit = _solve_spd(M, np.stack([np.sum(w * strain * f, axis=-1) for f in basis], axis=-1))
        self.e, self.kx, self.kz = fit[..., 0], fit[..., 1], fit[..., 2]
        self.rest = strain - (self.e[..., None] + self.kx[..., None] * X + self.kz[..., None] * Z)
        # The flows at each piece's Gauss points, the mean of the elements beside each, as a polynomial in theta
        G = s.n_points
        theta, _, _ = _quadrature(G)
        start, slope = _interpolant_at(G, onp.zeros(1))[0][0], _interpolant_at(G, theta)[1]
        q0, integrand = [], []
        for j in range(len(s.wall_pieces)):
            q = flows[..., walls.element_of["piece", j]]
            at_points = (q[..., :-1] + q[..., 1:]) / 2
            q0.append(at_points @ start)
            integrand.append(at_points @ slope.T)
        q0 += [flows[..., walls.element_of["web", k]] for k in range(len(s._webs))]
        self.flows = dict(q=np.stack(q0, axis=-1) if q0 else None, running=dict(
            integrand=np.stack(integrand, axis=-2) if integrand else None, mid_web=[0.0] * len(s._webs)))  # fmt: skip
        # The twist rate about the line, per length along it: that of the stations' rotation about the span, plus the
        # bending's curvature (-kz) times the tangent of the line's sweep, of which a station's rotation has its part
        A, B = u[..., :-1, walls.n + 2], u[..., 1:, walls.n + 2]
        self.twist_rate = walls._at_stations((B - A) / (y[..., e0 + 1] - y[..., e0])) - self.kz * walls._at_stations(T[..., 0])

    def strain(self, member, X, Z):
        """The strain along the span at points X, Z (..., S, ...) of a member, by its key of `_margin_data()`."""
        walls, s = self.walls, self.walls.section
        ex = lambda v: v[(...,) + (None,) * (np.ndim(X) - np.ndim(s.chord))]  # noqa: E731  To the points' own axes
        plane = ex(self.e) + ex(self.kx) * X + ex(self.kz) * Z
        kind = member[0]
        if kind == "web":  # Linear between its two points, 0.21 and 0.79 of its height down
            _, k, bottom = member
            W, u = len(s._webs), (1 - 1 / onp.sqrt(3)) / 2
            assert self.webs is not None  # (A web has its points)
            upper, lower = self.webs[..., k], self.webs[..., W + k]
            return upper + (lower - upper) * (bottom - u) / (1 - 2 * u)
        if kind == "covers":  # Its departure at the pieces' Gauss points, as their polynomial in theta
            theta = member[1]
            rest = [0.0 * self.rest[..., :1] + onp.zeros(s.n_points)] * len(s.pieces)
            for j, p in enumerate(s.wall_pieces):
                rest[p] = self.rest[..., walls.point_of["piece", j][1:-1]]
            weights = _interpolant_at(s.n_points, theta)[0]
            return plane + np.sum(weights * np.stack(rest, axis=-2)[..., None, :], axis=-1)
        points = walls.point_of.get(self._keys.get(member, member))
        if points is None:  # (A member on no node: plane sections)
            return plane
        return plane + ex(np.mean(self.rest[..., onp.atleast_1d(points)], axis=-1))

    def plane(self, pieces):
        """
        Of a cover's buckling on its pieces (`_BuiltUp._buckling(plane=)`): the station's plane for each piece, and the
        departure from it at each piece's points (..., P, n_points), whose polynomial is the walls' strain along the
        piece, so that the search reads the index where the walls' strain makes it largest. (A plane for each piece
        moved to bound that strain read 1.5 to 5.4 times the compression of open walls near the root; the least-squares
        plane alone, Feather's skin 4% low in its root bay.)
        """
        walls, s = self.walls, self.walls.section
        none = 0.0 * self.rest[..., :1] + onp.zeros(s.n_points)
        rest = [self.rest[..., walls.point_of["piece", s.wall_pieces.index(p)][1:-1]] if p in s.wall_pieces else none for p in pieces]
        return self.e[..., None] + onp.zeros(len(pieces)), self.kx, self.kz, np.stack(rest, axis=-2)


class _Deflections:
    """
    How a wing's structure bends and twists under loads (see `_Sections.deflections()`): at the sections' stations `y` [m]
    along its line, each (..., n_stations), the load cases first: `deflection` [m] up, `twist` [rad] nose up (of the
    streamwise chord, as `twist_deg`), and `forces`, each member's axial force [N] along its fibres (tension positive), by
    name.
    """

    def __init__(self, name, y, deflection, twist, forces, axis, solved=None):
        self.y, self.deflection, self.twist, self.forces = y, deflection, twist, forces
        self._name, self._axis = name, axis  # Where a lift as these loads' twists each station not at all [x/c]
        self._solved: Any = solved  # The sections, their walls, the unknowns and the single precision that came in, for `margins()`

    def margins(self):
        """
        The margins of each member at the stations under these loads, by the walls' own strains and shear flows: the
        rows of `sections.margins()`, read on the same sections normal to the line (the same members and modes, and
        `constraints()` and `sizing()`). The loads are those of `get_spanwise_loads()` as they come: the walls take each
        force at its point, so on a swept wing nothing needs turning by hand.

        Size with these. `sections.margins(loads)`, of plane sections, is the quick check: far from the root, on a closed
        section whose skins are stiff in shear (metal, carbon), it reads the same within 2%. Elsewhere the two differ:

        - Near the root, where members end, and where a stiff member lies on an open wall, plane sections are off; these
          are not.
        - Wood skins (E / G about 30) under loads spread along the span: the walls' shear lag moves stress between the
          caps and the skins, which plane sections lack. On a closed balsa box, its half span 8 chords, under Schrenk's
          lift: at three quarters of the span, the skins' stress 22% above `margins(loads)` and the caps' 21% below; at a
          quarter, the skins' buckling 24% below. So `margins(loads)` can read wood skins about 20% low. With skins ten
          times stiffer in shear, within 2%.
        - Open walls (no web closes the cell): the two differ by up to a factor of 2 (Feather's wing at 1 g, its D-box
          skin's buckling 5.5 here and 9.5 by `margins(loads)` at a quarter of the span, 1.18 and 2.12 at half), and no
          shell model has checked either.
        - Swept wings: the walls' sections are rigid in the ribs' streamwise planes at every station, as if ribs were
          everywhere, where a beam's bending and twist distort those planes. So between the ribs these read the skins'
          shear high: under a lift at the tip, up to 18% at 30 degrees of sweep and 4% at 15, and their buckling up to
          42% and 9%; under a lift spread along the span, 0.15 chord ahead of or aft of the line, the skins' shear up to
          25% high, their buckling from 11% low to 57% high, a web's buckling up to 9% low and strength 3 to 5% low.
          Shells of a closed box with ribs one or two chords apart, under a lift at the tip, read within 4% of
          `margins(loads)` between the ribs; beside a rib, the true shear is up to 1.45 times that, which neither reads:
          a margin for that is the designer's. On the open walls of a swept wing, their own torsion adds a twist under
          bending, and a shear on their faces, that the wing has not: a warning says where that matters.

        A cover's buckling is read where the walls' own strain along it makes its index largest: within 0.6% of a dense
        reading of that index.

        In an optimization, hold these `constraints()` for the members it sizes, and `divergence_margin() >= 0` at the
        fastest speed. `margins(loads).constraints()` cost a tenth as much: enough for a first sizing, or for a closed
        section with skins stiff in shear away from the root. The walls' limits are listed in `deflections()`. On
        Feather's wing at the default stations, an IPOPT iteration spent about 35 ms more on the skins' rows of
        `margins(loads)`, 0.29 s more on those of these margins, and 0.34 s more on `divergence_margin()`, beside 30 ms
        for the rest.

        Experimental: its names, arguments and results may change in any 5.x release.
        """
        from aerosandbox.structures._built_up import _Margins

        secs, walls, u, single = self._solved
        s = secs._results["section"]  # Normal to the line, as the rows of `margins()`
        state = _State(walls, u, secs)
        replay, s._replay = s._replay, None  # (Its choices were made: again by the values, as they were)
        try:
            rows = s._margin_data(state)
        finally:
            s._replay = replay
        margins = _Margins(secs, 1.0, 1.0, state.twist_rate * s.GJ, rows)
        margins.rows = [{**row, "failure_index": _back(row["failure_index"], single)} for row in margins.rows]
        _own_torsion(secs, walls, state, s, margins.rows)
        return margins

    def __repr__(self) -> str:
        values = [self.y, self.deflection, self.twist, self._axis, *self.forces.values()]
        if np.library_of(values) == "unsolved":
            return f"Deflections of the structure '{self._name}', of unknowns: print `sol(deflections)` for numbers"
        y, w, tw, axis = (onp.asarray(np.get_value(v), dtype=float) for v in values[:4])
        forces = {k: onp.asarray(np.get_value(v), dtype=float) for k, v in self.forces.items()}
        cases = w.shape[:-1]
        k = onp.unravel_index(int(onp.argmax(onp.abs(tw[..., -1]))), cases) if cases else ()
        which = f" (of {int(onp.prod(cases))} load cases, case {tuple(int(i) for i in k)}, whose tip twists most)" if cases else ""
        twist = float(onp.degrees(tw[k][-1]))
        kind = "nose up: wash-in" if twist > 0 else "nose down: wash-out"
        at = [int(onp.argmin(onp.abs(y - f * y[-1]))) for f in (0.1, 0.5, 1.0)]
        axis_k = onp.broadcast_to(axis, w.shape)[k]
        at_root = {name: float(onp.broadcast_to(f, w.shape)[k][0]) for name, f in forces.items()}
        largest = max((abs(f) for f in at_root.values()), default=0.0)
        root = ", ".join(f"{name} {f:+.3g} N" for name, f in at_root.items() if abs(f) >= 1e-3 * largest)
        if any(abs(f) < 1e-3 * largest for f in at_root.values()):
            root += " (the others below 0.1% of the largest)"
        if onp.all((axis_k[at] >= 0) & (axis_k[at] <= 1)):
            about = f"{axis_k[at[0]]:.3f} c at a tenth of the span, {axis_k[at[1]]:.3f} c at half, {axis_k[at[2]]:.3f} c at the tip"
        else:  # As on a swept wing, whose bending twists it too
            about = "no line within the chord: its bending twists it, too"
        return "\n".join([
            f"Deflections of the structure '{self._name}' under these loads{which}, along its line from y = 0 to {y[-1]:.3g} m:",
            f"  at the tip: {float(w[k][-1]) * 1e3:.3g} mm up, twisted {twist:+.3g} deg ({kind})",
            f"  its lift twists it about {about}",
            f"  forces at the root: {root}",
        ])  # fmt: skip

    __str__ = __repr__


def deflections(secs, loads: dict, load_factor=None) -> _Deflections:
    """See `_Sections.deflections()`."""
    for key in ("x", "y", "z", "width", "F_g_per_span", "torque_per_span"):
        if key not in loads:
            raise ValueError(f"`deflections()` takes the dictionary of `get_spanwise_loads()` as it comes; this one has no '{key}'.")
    walls = secs._walls_model()
    span = _Span(secs)
    points = np.stack([np.asarray(loads[k]) for k in ("x", "y", "z")], axis=-1)
    width = np.asarray(loads["width"])
    forces = np.asarray(loads["F_g_per_span"]) * width[..., None]
    F = _generalized(walls, span, points, forces, np.asarray(loads["torque_per_span"]) * width)
    if load_factor is not None:
        F = F + _weight(walls, span, load_factor)
    # Where this lift twists the wing about: the same lifts at the structure's line, and the torque of a chord more aft
    yq, _, _, _, Fz = span.local(points, forces)
    W = _hats(yq, walls.y[..., walls.first])
    first = walls.first
    line = (secs._f0 * secs.chord + walls.shift)[..., first]  # Aft of the root's leading edge, at the places
    zero = 0 * (Fz @ W)
    lift = np.stack([zero, Fz @ W, (-(W @ line) * Fz) @ W], axis=-1)
    aft = np.stack([zero, zero, (-(W @ secs.chord[..., first]) * Fz) @ W], axis=-1)
    u = walls.solve(np.stack([F, lift + 0 * F, aft + 0 * F], axis=0))
    n, at = walls.n, walls.places
    w, th = (u[..., at, n + i] for i in (1, 2))
    with onp.errstate(divide="ignore", invalid="ignore"):  # (0 / 0 at the root, which holds it)
        axis = secs._f0 - th[1] / th[2]
    x_line = secs._f0 * secs.chord + walls.shift
    single = walls.single if walls.single is not None else _find_in(loads, _get_single_precision)
    back = functools.partial(_back, single=single)
    forces = {name: back(f) for name, f in walls.member_forces(u[0]).items()}
    return _Deflections(secs.name, secs.y, back(w[0] - x_line * th[0]), back(th[0]), forces, back(axis), (secs, walls, u[0], single))


def line_loads(secs, loads: dict):
    """
    See `_Sections.margins(loads)`: of the strips of `get_spanwise_loads()` (either half), the bending moment (tip up),
    shear (up) and torque (nose up) about the sections' line at the stations (..., S), of the strips outboard of each
    station's plane normal to the line (which, held), each force at its point and each couple about the span.
    """
    for key in ("x", "y", "z", "width", "F_g_per_span", "torque_per_span"):
        if key not in loads:
            raise ValueError(f"`margins(loads)` takes the dictionary of `get_spanwise_loads()` as it comes; this one has no '{key}'.")
    walls, span = secs._walls_model(), _Span(secs)
    width = np.asarray(loads["width"])
    points = np.stack([np.asarray(loads[k]) for k in ("x", "y", "z")], axis=-1)
    s, x, z, Fx, Fz = span.local(points, np.asarray(loads["F_g_per_span"]) * width[..., None])
    couple = np.asarray(loads["torque_per_span"]) * width
    # The line at the stations, in the wing's axes (aft, along the span, up): its place and its slope aft per span
    S, X = walls.y, secs._f0 * secs.chord + walls.shift
    e0 = walls.e0
    slope = walls._at_stations((X[..., e0 + 1] - X[..., e0]) / (S[..., e0 + 1] - S[..., e0]))
    g = np.sqrt(1 + slope**2)
    dx, ds = x[..., None, :] - X[..., :, None], s[..., None, :] - S[..., :, None]  # (..., S, N)
    past = hold(lambda dx, ds, t: tuple(bool(v) for v in onp.ravel(dx * t[..., None] + ds > 0)), dx, ds, slope,
                message=f"which strips lie outboard of each station of the structure '{secs.name}'")  # fmt: skip
    outboard = onp.reshape(onp.array(past, dtype=float), onp.shape(_values(dx)))
    Fx, Fz, z, couple = (v[..., None, :] for v in (Fx, Fz, z, couple))
    m_x, m_s = ds * Fz, z * Fx - dx * Fz + couple  # The moment about the station's point (its component up is of drag)
    along = lambda v: np.sum(outboard * v, axis=-1)  # noqa: E731
    return along(m_x - m_s * slope[..., None]) / g, along(Fz + 0 * dx), along(m_x * slope[..., None] + m_s) / g


##### Divergence

def _lattice(airplane, op_point):
    """
    The vortex lattice of the airplane (`VortexLatticeMethod` with its lattice made, not run) and its aerodynamic
    matrix: the normal velocity at each panel's collocation point per unit strength of each panel's horseshoe.
    """
    from aerosandbox.aerodynamics.aero_3D import vortex_lattice_method
    from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import _components

    vlm = vortex_lattice_method.VortexLatticeMethod(airplane=airplane, op_point=op_point)
    vlm._make_lattice()
    AIC = sum(influence * normal for influence, normal in zip(
        vlm._compute_influences_on_panels(vlm.collocation_points, op_point.mach()), _components(vlm.normal_directions)))  # fmt: skip
    return vlm, AIC


def _feedback(secs, airplane, op_point):
    """
    G (P - 1, P, 3): the forces at the places per unit dynamic pressure and per radian of twist at each place but the
    root, which is held (both halves alike), by the vortex lattice's lift on the wing's strips (`_lattice()`), for the
    feedback of `_twists()`; and the single precision of these air loads, if any (`_get_single_precision()`).
    """
    found = [i for i, w in enumerate(airplane.wings) if w is secs._wing]
    if not found:
        found = [i for i, w in enumerate(airplane.wings) if w.name == secs._wing.name]
    if len(found) != 1:
        raise ValueError(f"The airplane has {'no' if not found else 'several'} wing '{secs._wing.name}', of the structure "
                         f"'{secs.name}': give `divergence_margin()` the airplane with the wing of its sections.")  # fmt: skip
    index = found[0]
    walls = secs._walls_model()
    span = _Span(secs)
    vlm, AIC = _lattice(airplane, op_point)
    per = vlm.chordwise_resolution
    start, stop = vlm._strips[index, "right"]
    n = stop - start
    panels = onp.arange(start * per, stop * per)
    normal = onp.zeros((len(vlm.collocation_points), n))
    for (i, _), (a, b) in vlm._strips.items():
        if i == index:
            normal[a * per : b * per] = onp.repeat(onp.eye(n), per, axis=0)
    strengths = np.linalg.solve(AIC, -normal)[panels]  # Per radian of each strip and per unit airspeed
    forces = 2 * np.cross(onp.array([1.0, 0.0, 0.0]), vlm.vortex_bound_leg[panels])  # Per unit dynamic pressure
    F = _generalized(walls, span, vlm.vortex_centers[panels], np.swapaxes(strengths, 0, 1)[..., None] * forces)  # (n, P, 3)
    # Each strip's angle: the mean over its panels' collocation points of its sections' twist, linear between the places
    yp = walls.y[..., walls.first]
    T = onp.kron(onp.eye(n), onp.ones((1, per)) / per) @ _hats(span.local(vlm.collocation_points[panels])[0], yp)  # (n, P)
    # The forces at the places per radian of twist at each place but the root, which is held (P - 1, P, 3): the feedback on
    # the places' twist (`_twists()`) has the eigenvalues of that on the strips'
    return np.sum(F[:, None] * T[:, 1:, None, None], axis=0), _find_in(F, _get_single_precision)


def _twists(walls, G, V=None, values=None):
    """
    The twist [rad] at the places but the root (..., P - 1, k) under the forces G (..., P - 1, P, 3) of `_feedback()` per
    unit dynamic pressure combined by the columns of V (..., P - 1, k); without V, the feedback M itself. By numbers with
    the stiffness's `values`, if given.
    """
    F = G if V is None else np.sum(G[..., :, None, :, :] * V[..., :, :, None, None], axis=-4)
    u = walls.solve(F, values)  # (..., k, P, n + 3)
    return np.swapaxes(u[..., 1:, walls.n + 2], -1, -2)


def _leading(inputs: list, numbers, times, shape: tuple, spectrum: list | None = None):
    """
    The eigenvalue of a matrix M (..., P, P) of the largest real part, a + b i with b >= 0: (a, b), each (...,), of `shape`
    (..., P); `numbers(*inputs)` gives M by numbers, `times(V)` gives M V (..., P, k), with derivatives. Found by numbers
    from the whole spectrum wherever it is evaluated (at each iterate of an `Opti`), with exact derivatives by the implicit
    function theorem on M r = lambda r, r = x + y i normalized as found (`np.differentiate_root()`). Where two eigenvalues
    meet, the derivative has no bound; exactly there, the direction in which the equations are singular (to rounding) is
    left out, so that it stays a number. `spectrum`, if given, keeps the inputs and all eigenvalues of the last call.
    """
    P, batch = shape[-1], tuple(shape[:-1])
    last: list = []  # The inputs and results of the last call: an optimizer evaluates one point several times

    def found(*values):  # Of M / s, s its spectral radius: the root (x, y, a, b), the normalization, s, the Jacobian
        if last and all(onp.array_equal(a, b) for a, b in zip(last[0], values)):
            return last[1]
        M = onp.asarray(numbers(*values), dtype=float)
        if not onp.all(onp.isfinite(M)):  # An optimizer's step where the walls are not positive definite: NaN, which it steps back from
            last[:] = [[onp.array(v) for v in values], tuple(onp.full(shape, onp.nan) for shape in ((*batch, n), (*batch, 2 * P), batch, (*batch, n, n)))]
            if spectrum is not None:
                spectrum[:] = [last[0], onp.full((*batch, P), onp.nan)]
            return last[1]
        lam, R = onp.linalg.eig(M)
        if spectrum is not None:
            spectrum[:] = [[onp.array(v) for v in values], lam]
        s = onp.max(onp.abs(lam), axis=-1, initial=0.0)
        s = onp.where(s > 0, s, 1.0)
        k = onp.argmax(lam.real, axis=-1)[..., None]
        lam, r = onp.take_along_axis(lam, k, -1)[..., 0], onp.take_along_axis(R, k[..., None, :], -1)[..., 0]
        flip = lam.imag < 0  # Of a pair, the one with b > 0; |r| = 1
        lam, r = onp.where(flip, lam.conj(), lam) / s, onp.where(flip[..., None], r.conj(), r)
        x, y, a, b = r.real, r.imag, lam.real[..., None, None], lam.imag[..., None, None]
        N, eye = M / s[..., None, None], onp.eye(P)
        column, row, zeros = x[..., :, None], x[..., None, :], onp.zeros((*onp.shape(s), 1, 2))
        J = onp.concatenate([
            onp.concatenate([N - a * eye, b * eye, -column, y[..., :, None]], axis=-1),
            onp.concatenate([-b * eye, N - a * eye, -y[..., :, None], -column], axis=-1),
            onp.concatenate([row, y[..., None, :], zeros], axis=-1),
            onp.concatenate([-y[..., None, :], row, zeros], axis=-1),
        ], axis=-2)  # fmt: skip
        U, S, Vt = onp.linalg.svd(J)
        S = onp.where(S > S[..., :1] * (2 * P + 2) * onp.finfo(float).eps, S, S[..., :1])
        last[:] = [[onp.array(v) for v in values], (onp.concatenate([x, y, a[..., 0], b[..., 0]], axis=-1), onp.concatenate([x, y], axis=-1), s,
                                                     (U * S[..., None, :]) @ Vt)]  # fmt: skip
        return last[1]

    n = 2 * P + 2
    root, c, s, J = call_later(found, ((*batch, n), (*batch, 2 * P), batch, (*batch, n, n)), inputs)

    def residual(root):
        x, y, a, b = root[..., :P], root[..., P : 2 * P], root[..., 2 * P : 2 * P + 1], root[..., 2 * P + 1 :]
        NV = times(np.stack([x, y], axis=-1)) / s[..., None, None]
        Nx, Ny = NV[..., 0], NV[..., 1]
        cx, cy = c[..., :P], c[..., P:]
        return np.concatenate([Nx - a * x + b * y, Ny - b * x - a * y, np.sum(cx * x + cy * y, axis=-1, keepdims=True) - 1,
                               np.sum(cx * y - cy * x, axis=-1, keepdims=True)], axis=-1)  # fmt: skip

    root = np.differentiate_root(residual, root, jacobian=J)
    return root[..., 2 * P] * s, root[..., 2 * P + 1] * s


def _pair_check(name: str, in_opti: bool, numbers, spectrum: list):
    """
    Of numbers: where a pair of complex eigenvalues of M (`numbers(values, G)`, or those that `_leading()` kept in
    `spectrum` for these values) leads, the margin matters (below 0; at a solution of an `Opti`, below 0.5, as a factor
    on the speed would hold it), and it lies more than 0.02 below that of the real eigenvalues alone, a sentence that
    says so.
    """

    def check(values, G, q, velocity, margin):
        kept = spectrum and all(onp.array_equal(a, b) for a, b in zip(spectrum[0], (values, G)))
        lam = spectrum[1] if kept else onp.linalg.eigvals(onp.asarray(numbers(values, G), dtype=float))
        lead = onp.take_along_axis(lam, onp.argmax(lam.real, axis=-1)[..., None], -1)[..., 0]
        real = onp.max(onp.where(lam.imag == 0, lam.real, -onp.inf), axis=-1)
        margin = onp.asarray(margin, dtype=float)
        alone = onp.broadcast_to(1 - onp.asarray(q, dtype=float) * real, onp.shape(margin))
        said = (onp.broadcast_to(lead.imag, onp.shape(margin)) != 0) & (alone > margin + 0.02) & (margin < (0.5 if in_opti else 0.0))
        if not onp.any(said):
            return None
        k = onp.unravel_index(int(onp.argmax(onp.where(said, alone - margin, -onp.inf))), onp.shape(margin)) if onp.ndim(margin) else ()
        alone_, speed = float(alone[k]), float(onp.broadcast_to(velocity, onp.shape(margin))[k])
        if alone_ < 1:
            real_ = f"by its real eigenvalues alone it is {alone_:.2f} (it diverges at {speed / onp.sqrt(1 - alone_):.3g} m/s)"
        elif onp.isfinite(alone_):
            real_ = f"by its real eigenvalues alone it is {alone_:.2f} (none of them makes it diverge)"
        else:
            real_ = "it has no real eigenvalue, so it does not diverge"
        return (f"The divergence margin of the structure '{name}' reads {float(margin[k]):.2f}: a pair of complex eigenvalues "
                "of its aeroelastic feedback leads, which does not make the wing diverge, so this margin is on the safe "
                f"side; {real_}.")  # fmt: skip

    return check


def _own_torsion(secs, walls, state, s, rows) -> None:
    """
    A warning where the walls' own torsion spoils a cover's shear in `rows` (of `_Deflections.margins()`, on the section
    `s` normal to the line): their stations, rigid in the ribs' streamwise planes, are held in their rotation about the
    span by the open walls' own (Saint-Venant) torsion G J_own, not in the twist about the line, so a bending's curvature
    kappa on a swept line adds a twist rate of r kappa tan(sweep), r = G J_own / G J (with G J_own 1000 times, a swept
    open C-nose's stations did not turn), and to a cover's faces a shear of G t times that, which a beam has not. Told
    where that is more than 10% of the row's index, in a row above a tenth of the largest index.
    """
    import warnings

    from aerosandbox._callers import _user_stacklevel
    from aerosandbox.structures._built_up import _sides

    line = _values(secs._f0 * secs.chord + walls.shift)
    y = _values(walls.y)
    tan = onp.gradient(line, y, axis=-1) if onp.shape(y)[-1] > 1 else 0 * y
    share = _values(_own_GJ(s)) / _values(secs.GJ)  # r, of the section normal to the line
    rate = onp.abs(share * _values(state.kz) * tan)  # (..., S) [rad/m]

    def largest(row):  # Of each station (..., S), of its worst sign and point
        r = _values(row["failure_index"])
        r = r.max(axis=-1) if row["points"] else r
        return r.max(axis=0) if row["signs"] else r

    indices = [largest(row) for row in rows]
    top = max((float(onp.nanmax(i)) for i in indices if onp.size(i)), default=0.0)
    told = []
    for k, cover in enumerate(s.covers):
        _, _, _, _, _, G = s._layers[k]
        if G is None or cover.film:
            continue
        added = _values(G * np.asarray(cover.thickness)) * rate / _values(cover.material.shear_strength)
        for side in _sides(cover.side):
            name = cover.name + ("" if cover.side != "both" else f" ({side})")
            for row, index in zip(rows, indices):
                if row["member"] == name and row["mode"] == "shear strength":
                    with onp.errstate(all="ignore"):
                        where = (added > 0.1 * index) & (index > 0.1 * top)
                    if onp.any(where):
                        at = onp.broadcast_to(_values(secs.y), onp.shape(where))[where]
                        told.append((name, float(onp.nanmax(onp.where(where, added / index, 0))), float(at.min()), float(at.max())))
    if told:
        r = float(onp.nanmax(share))
        parts = "; ".join(f"the {name}'s up to {part:.0%} of its index, from {a:.3g} to {b:.3g} m along the line" for name, part, a, b in told)
        warnings.warn(f"The structure '{secs.name}': on this swept wing, its walls along the span are held in their turning by the "
                      f"open walls' own torsion ({r:.0%} of its GJ), not in their twist about the line, as a beam is: so its "
                      f"bending adds a twist, and a shear on these walls' faces, that the wing has not: {parts}. Take "
                      "`sections.margins(loads)` for their shear, or close the cell (a `ShearWeb` and covers on both sides).",
                      stacklevel=_user_stacklevel())  # fmt: skip


def divergence_margin(secs, airplane, op_point):
    """See `_Sections.divergence_margin()`."""
    q = op_point.dynamic_pressure()
    shape = op_point._batch_shape()
    if shape:  # The air's influence depends on the Mach number of each case
        feedback = [_feedback(secs, airplane, op_point[index]) for index in onp.ndindex(*shape)]
        G = np.reshape(np.stack([f[0] for f in feedback], axis=0), (*shape, *np.shape(feedback[0][0])))
        single = feedback[0][1]
    else:
        G, single = _feedback(secs, airplane, op_point)
    # The feedback M by numbers (one solve with a column for each place), and its products with derivatives, with the two
    # columns of the eigenvector only (through M, an optimizer's second derivatives at 65 stations took 0.9 s a call)
    walls = secs._walls_model()
    values = walls._triplets()[2]
    numbers = lambda values, G: _twists(walls, G, values=values)  # noqa: E731
    spectrum: list = []
    margin = 1 - q * _leading([values, G], numbers, lambda V: _twists(walls, G, V), np.shape(G)[:-2], spectrum)[0]
    in_opti = np.library_of([values, G, q]) == "unsolved"
    check_at_solution(_pair_check(secs.name, in_opti, numbers, spectrum), values, G, q, op_point.velocity, margin)
    return _back(margin, next((s for s in (walls.single, single, _find_in(q, _get_single_precision)) if s is not None), None))
