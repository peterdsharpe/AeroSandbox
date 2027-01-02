"""
The parts of an airplane as a tree: frames that stack, mirror images that children follow, read-only placed copies,
volumes, and derivatives through all of it. The six cases of the design study are in `make_airplane()`.
"""

import copy

import numpy as onp
import pytest

import aerosandbox as asb

X, W, F, FX, P = asb.WingXSec, asb.Wing, asb.Fuselage, asb.FuselageXSec, asb.Propulsor
Frame, On = asb.Frame, asb.On

N12, N4 = asb.Airfoil("naca0012"), asb.Airfoil("naca4412")
ROOT, TWIST_ROOT, CHORD_ROOT = onp.array([3.0, 0.0, 0.5]), 2.0, 1.6
TIP_OFFSET, TWIST_TIP, CHORD_TIP = onp.array([0.4, 0.0, 0.3]), -3.0, 1.0


def nacelle(**kwargs):
    """In its own axes: the pivot at the origin, the nose ahead (-x)."""
    sections = [(-0.9, 0.12), (-0.6, 0.28), (0.3, 0.26), (0.9, 0.06)]
    return F(
        name="nacelle", xsecs=[FX([x, 0, 0], radius=r) for x, r in sections], **kwargs
    )


def rotor(**kwargs):
    return P(name="rotor", radius=0.6, **kwargs)


def make_airplane(tilt=0.0, fold=0.0, delta=0.0, half_span=5.0, cases="123456"):
    """
    The six cases of the study, in one airplane:
    1. a tiltrotor: a nacelle at each wing tip, a rotor on each, the nacelle's tilt a variable;
    2. a pylon under the wing at 30% of its half span, with a nacelle and a rotor;
    3. landing gear: a leg that folds about a hinge, with a wheel that follows;
    4. a payload bay: a box in the fuselage;
    5. a battery (a cylinder) in the wing, and a fuel tank between two spars;
    6. a winglet at the tip of a wing whose span is a variable, and an all-moving tail turned about its hinge line.
    """
    main_parts = []
    if (
        "1" in cases
    ):  # Tilted about the wing's own span axis at the tip; the rotor follows the nacelle
        main_parts.append(
            nacelle(
                frame=Frame(on=On(span_fraction=1.0, x_over_c=0.25), axis="y", angle_deg=tilt),
                parts=[rotor(frame=Frame([-0.95, 0, 0]))],
            )
        )
    if (
        "2" in cases
    ):  # A wing whose span points down, with a nacelle and a rotor, all following the wing
        main_parts.append(
            W(
                name="pylon",
                xsecs=[
                    X([0, 0, 0], 0.7, airfoil=N12),
                    X([-0.2, 0, -0.45], 0.7, airfoil=N12),
                ],
                frame=Frame(on=On(span_fraction=0.3, x_over_c=0.2, side="lower")),
                parts=[
                    nacelle(
                        frame=Frame([-0.5, 0, -0.6]),
                        parts=[rotor(frame=Frame([-0.95, 0, 0]))],
                    )
                ],
            )
        )
    if "5" in cases:
        main_parts += [
            asb.Volume(
                name="battery",
                shape=asb.Cylinder(radius=0.035, length=1.2),
                mass=12.0,
                frame=Frame(
                    on=On(span_fraction=0.3, x_over_c=0.7, side="camber"), axis="z", angle_deg=90
                ),
            ),
            asb.Volume(
                name="fuel", shape=asb.SparBox(front_x_over_c=0.15, rear_x_over_c=0.6), density=800.0
            ),
        ]
    if (
        "6" in cases
    ):  # At the tip: it follows the tip's position, dihedral and twist when the span changes
        main_parts.append(
            W(
                name="winglet",
                xsecs=[
                    X([0, 0, 0], 1.0, airfoil=N12),
                    X([0.5, 0.1, 0.6], 0.4, airfoil=N12),
                ],
                frame=Frame(on=On(span_fraction=1.0)),
            )
        )
    main = W(
        name="main",
        symmetric=True,
        xsecs=[
            X(ROOT, CHORD_ROOT, twist_deg=TWIST_ROOT, airfoil=N4),
            X(
                ROOT + TIP_OFFSET + [0, half_span, 0],
                CHORD_TIP,
                twist_deg=TWIST_TIP,
                airfoil=N4,
            ),
        ],
        parts=main_parts,
    )
    wings = [main]
    if "6" in cases:
        wings.append(
            W(
                name="htail",
                symmetric=True,  # In its own axes: the hinge line through the origin, along y
                xsecs=[
                    X([-0.25, 0, 0], 1.0, airfoil=N12),
                    X([0.05, 1.6, 0], 0.6, airfoil=N12),
                ],
                frame=Frame([8.9, 0, 0.3], axis="y", angle_deg=delta),
            )
        )
    wings.append(
        W(
            name="fin",
            xsecs=[
                X([8.6, 0, 0.4], 1.2, airfoil=N12),
                X([9.4, 0, 1.8], 0.6, airfoil=N12),
            ],
        )
    )

    body_parts = []
    if (
        "3" in cases
    ):  # The hinge is a group: turning it turns the leg and the wheel; mirrored to both sides
        body_parts.append(
            asb.Group(
                name="main gear",
                symmetric=True,
                frame=Frame([3.9, 0.55, -0.5], axis=[-1, 0, 0], angle_deg=fold),
                parts=[
                    F(
                        name="leg",
                        xsecs=[
                            FX([0, 0, z], [0, 0, -1], radius=0.05) for z in (0, -0.8)
                        ],
                    ),
                    F(
                        name="wheel",
                        frame=Frame([0, 0.1, -0.8]),
                        xsecs=[
                            FX([0, y, 0], [0, 1, 0], radius=0.18) for y in (-0.06, 0.06)
                        ],
                    ),
                ],
            )
        )
    if "4" in cases:
        body_parts.append(
            asb.Volume(
                name="payload bay",
                shape=asb.Box([2.5, 0.7, 0.7]),
                density=150.0,
                frame=Frame([4.0, 0, 0]),
            )
        )
    s = onp.linspace(0, 1, 21)
    body = F(
        name="body",
        xsecs=[
            FX([10 * q, 0, 0], radius=max(0.6 * (4 * q * (1 - q)) ** 0.75, 0.01))
            for q in s
        ],
        parts=body_parts,
    )
    return asb.Airplane(
        name="six cases", xyz_ref=[3.4, 0, 0.5], wings=wings, fuselages=[body]
    )


def by_name(parts, name):
    return [part for part in parts if part.name == name]


def turn(axis, angle_deg):
    """A rotation matrix, by hand."""
    c, s = onp.cos(onp.radians(angle_deg)), onp.sin(onp.radians(angle_deg))
    return {
        "x": onp.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": onp.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": onp.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def main_wing_by_hand(half_span=5.0):
    """The leading edges, the chord vectors and the span direction of the main wing, worked out by hand."""
    le = [ROOT, ROOT + TIP_OFFSET + [0, half_span, 0]]
    span = (le[1] - le[0]) * [0, 1, 1]
    span = span / onp.linalg.norm(span)
    normal = onp.cross([1, 0, 0], span)
    chords = [
        c
        * (
            onp.cos(onp.radians(t)) * onp.array([1.0, 0, 0])
            - onp.sin(onp.radians(t)) * normal
        )
        for c, t in ((CHORD_ROOT, TWIST_ROOT), (CHORD_TIP, TWIST_TIP))
    ]
    return le, chords, span


def frame_by_hand(fraction, chord_fraction, half_span=5.0):
    """The place and the axes of the main wing at a fraction of its span, by hand: x along the chord there."""
    le, chords, span = main_wing_by_hand(half_span)
    chord = (1 - fraction) * chords[0] + fraction * chords[1]
    point = (1 - fraction) * le[0] + fraction * le[1] + chord_fraction * chord
    x = chord / onp.linalg.norm(chord)
    return point, onp.stack([x, span, onp.cross(x, span)], axis=1)


##### The six cases


def test_six_cases_place_every_part():
    airplane = make_airplane(tilt=30, fold=40, delta=-5)
    placed = airplane._placed().parts
    names = [(type(part).__name__, part.name) for part in placed]
    # Children follow their parent's mirror image: two of each on the symmetric wing, and of the gear
    assert (
        names.count(("Fuselage", "nacelle")) == 4
        and names.count(("Propulsor", "rotor")) == 4
    )
    assert names.count(("Fuselage", "leg")) == names.count(("Fuselage", "wheel")) == 2
    assert names.count(("Volume", "battery")) == names.count(("Volume", "fuel")) == 2
    assert [(w.name, w.symmetric) for w in airplane.wings] == [
        ("main", True),
        ("pylon", True),
        ("winglet", True),
        ("htail", True),
        ("fin", False),
    ]
    assert len(airplane.volumes) == 5 and isinstance(airplane.wings, tuple)

    # 2: the pylon hangs from the lower surface at 30% of the half span, and its nacelle and rotor follow it
    pylon = by_name(airplane.wings, "pylon")[0]
    le, chords, span = main_wing_by_hand()
    below = (
        N4.local_camber(0.2) - N4.local_thickness(0.2) / 2
    )  # The lower surface, in chords
    on_lower = [
        le[i] + 0.2 * chords[i] + below * onp.cross(chords[i], span) for i in (0, 1)
    ]
    assert pylon.xsecs[0].xyz_le == pytest.approx(
        0.7 * on_lower[0] + 0.3 * on_lower[1], abs=1e-12
    )
    under = by_name(airplane.fuselages, "nacelle")[2]
    axes = frame_by_hand(0.3, 0.2)[1]  # The pylon's axes: those of the wing there
    assert under.xsecs[0].xyz_c == pytest.approx(
        pylon.xsecs[0].xyz_le + axes @ [-0.9 - 0.5, 0, -0.6], abs=1e-12
    )

    # 3: the wheel follows the folding leg, on both sides
    hinge = onp.array([3.9, 0.55, -0.5])
    for fold in (0, 40, 90):
        wheels = by_name(make_airplane(fold=fold, cases="3").fuselages, "wheel")
        center = hinge + turn("x", -fold) @ [0, 0.1, -0.8]
        assert onp.mean([x.xyz_c for x in wheels[0].xsecs], axis=0) == pytest.approx(
            center, abs=1e-12
        )
        assert onp.mean([x.xyz_c for x in wheels[1].xsecs], axis=0) == pytest.approx(
            center * [1, -1, 1], abs=1e-12
        )

    # 4: the payload bay is in the mass properties, with its own density, and in the drawing
    bay = by_name(airplane.volumes, "payload bay")[0]
    mass = bay.mass_properties()
    assert mass.mass == pytest.approx(
        150 * 2.5 * 0.7 * 0.7
    ) and mass.x_cg == pytest.approx(4)
    four = make_airplane(cases="4")
    shapes = sum(
        part.mass_properties(density=1).mass for part in (*four.wings, *four.fuselages)
    )
    assert four.mass_properties(density=1).mass == pytest.approx(
        shapes + mass.mass, rel=1e-12
    )

    # 5: the battery lies along the span, and the tank fills the wing between its spars (by hand: the area between
    # the spars of the airfoil times the chord squared, integrated over the span, for chords that taper linearly)
    battery = by_name(airplane.volumes, "battery")[0]
    points, _ = battery.mesh()
    extent = onp.ptp(points, axis=0)
    assert extent[1] > 1.1 and extent[0] < 0.1
    tank = by_name(airplane.volumes, "fuel")[0]
    x = onp.linspace(0.15, 0.6, 8)
    area = onp.trapezoid(N4.local_thickness(x), x)
    span = onp.linalg.norm((TIP_OFFSET + [0, 5, 0])[1:])
    by_hand = area * span * (CHORD_ROOT**2 + CHORD_ROOT * CHORD_TIP + CHORD_TIP**2) / 3
    assert tank.volume() == pytest.approx(by_hand, rel=2e-3)
    assert tank.mass_properties().mass == pytest.approx(800 * tank.volume())

    # Its cross-sections in either order; from one to itself, an error that names `xsec_indices` (before, NumPy's "need
    # at least one array to concatenate", also for the reversed order)
    def tank_of(indices):
        box = asb.Volume("tank", asb.SparBox(0.2, 0.6, xsec_indices=indices))
        return asb.Airplane(wings=[W(xsecs=[X([0, y, 0], 1, airfoil=N4) for y in (0, 1, 2)], parts=[box])]).volumes[0]

    assert tank_of((-1, 0)).volume() == pytest.approx(tank_of((0, -1)).volume()) and tank_of((0, -1)).volume() > 0
    with pytest.raises(ValueError, match=r"`xsec_indices` is \(1, 1\)"):
        tank_of((1, 1))

    # 6: the tail is turned rigidly about its hinge line
    tail = by_name(airplane.wings, "htail")[0]
    hinge = onp.array([8.9, 0, 0.3])
    for i, (le, chord) in enumerate([([-0.25, 0, 0], 1.0), ([0.05, 1.6, 0], 0.6)]):
        for f in (0, 1):
            expected = hinge + turn("y", -5) @ (onp.array(le) + [f * chord, 0, 0])
            assert tail._compute_points(f)[i] == pytest.approx(expected, abs=1e-12)

    # It draws, with the volumes
    ax = make_airplane(tilt=30, fold=40, delta=-5).draw(
        backend="matplotlib", show=False
    )
    import matplotlib.pyplot as plt

    plt.close(ax.figure)


def test_cases_1_and_6_by_hand():
    """
    The nacelles, rotors and the winglet at a twisted tip, and a pod between the cross-sections, are where rotation
    matrices by hand put them; and the analyses give the same results as for the airplane written without a tree.
    """
    for tilt, half_span in [(0, 5.0), (30, 5.0), (90, 6.5)]:
        tree = make_airplane(tilt=tilt, half_span=half_span, cases="16")
        tip, axes = frame_by_hand(1, 0, half_span)
        pivot = tip + 0.25 * axes[:, 0] * onp.linalg.norm(
            main_wing_by_hand(half_span)[1][1]
        )
        R = axes @ turn("y", tilt)
        nacelles = by_name(tree.fuselages, "nacelle")
        rotors = by_name(tree.propulsors, "rotor")
        for side, (n, r) in enumerate(zip(nacelles, rotors)):
            S = onp.array([1, 1 - 2 * side, 1])  # The second is the mirror image
            for xsec, x in zip(n.xsecs, (-0.9, -0.6, 0.3, 0.9)):
                assert xsec.xyz_c == pytest.approx(
                    S * (pivot + R @ [x, 0, 0]), abs=1e-12
                )
                assert xsec.xyz_normal == pytest.approx(S * (R @ [1, 0, 0]), abs=1e-12)
            assert r.xyz_c == pytest.approx(S * (pivot + R @ [-0.95, 0, 0]), abs=1e-12)
            assert r.xyz_normal == pytest.approx(S * (R @ [-1, 0, 0]), abs=1e-12)

        # The winglet is a rigid copy, in the axes of the twisted tip
        winglet = by_name(tree.wings, "winglet")[0]
        for i, (le, chord) in enumerate([([0, 0, 0], 1.0), ([0.5, 0.1, 0.6], 0.4)]):
            for f in (0, 0.5, 1):
                expected = tip + axes @ (onp.array(le) + [f * chord, 0, 0])
                assert winglet._compute_points(f)[i] == pytest.approx(
                    expected, abs=1e-12
                )

        # The analyses: the same airplane, with the nacelles and rotors written by hand
        hand = asb.Airplane(
            xyz_ref=[3.4, 0, 0.5],
            wings=[w for w in tree.wings if w.name in ("main", "fin")],
            fuselages=[
                F(
                    xsecs=[
                        FX(xsec.xyz_c, xsec.xyz_normal, radius=xsec.width / 2)
                        for xsec in f.xsecs
                    ]
                )
                for f in tree.fuselages
            ],
            propulsors=[
                P(xyz_c=p.xyz_c, xyz_normal=p.xyz_normal, radius=0.6)
                for p in tree.propulsors
            ],
        )
        without = make_airplane(tilt=tilt, half_span=half_span, cases="1")
        op = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
        for analysis in (
            lambda a: asb.AeroBuildup(a, op).run(),
            lambda a: asb.VortexLatticeMethod(
                a, op, spanwise_resolution=3, chordwise_resolution=3
            ).run(),
        ):
            a, b = analysis(without), analysis(hand)
            for key in ("CL", "CY", "Cm", "Cn", "CD"):
                assert a[key] == pytest.approx(b[key], rel=1e-10, abs=1e-12)

    # A pod between the cross-sections: the chord there runs straight between those of the cross-sections
    pod = nacelle(frame=Frame(on=On(span_fraction=0.6, x_over_c=0.3)))
    main = make_airplane(cases="").parts[0]
    main.parts = [pod]
    placed = by_name(asb.Airplane(wings=[main]).fuselages, "nacelle")[0]
    point, axes = frame_by_hand(0.6, 0.3)
    assert placed.xsecs[0].xyz_c == pytest.approx(
        point + axes @ [-0.9, 0, 0], abs=1e-12
    )
    assert placed.xsecs[0].xyz_normal == pytest.approx(axes[:, 0], abs=1e-12)


##### The faults of the review of the prototype


def test_parts_by_kind_are_read_only_copies():
    """`airplane.wings` and the others are tuples of copies in airplane axes, which raise an error when changed."""
    flat = asb.Airplane(wings=[W(xsecs=[X([0, y, 0], 1, airfoil=N12) for y in (0, 1)])])
    for airplane in (flat, make_airplane(tilt=30)):
        wings = airplane.wings
        assert type(wings) is not list and isinstance(wings, tuple)
        with pytest.raises(TypeError, match="airplane.parts"):
            wings.append(wings[0])  # ty: ignore[missing-union-attribute]  # On purpose
        with pytest.raises(TypeError, match="airplane.parts"):
            wings[0].xsecs.append(wings[0].xsecs[0])
        with pytest.raises(TypeError, match="airplane.parts"):
            wings[0].analysis_specific_options[asb.AVL] = {"spanwise_resolution": 24}
        for change in (
            lambda: setattr(wings[0], "name", "other"),
            lambda: setattr(wings[0].xsecs[0], "chord", 3),
            lambda: setattr(wings[0].xsecs[0].airfoil, "name", "other"),
        ):
            with pytest.raises(AttributeError, match="read-only copy of a part"):
                change()
        with pytest.raises(ValueError, match="read-only"):
            wings[0].xsecs[0].xyz_le[2] = 1  # Its arrays, too
        assert wings[0] is not airplane.parts[0]
        copy = wings[0].copy()  # A copy is yours to change
        copy.name = "mine"
        copy.xsecs.append(copy.xsecs[0])
        copy.analysis_specific_options[asb.AVL] = {}
        copy.xsecs[0].xyz_le[2] = 1

    # Changes go to the parts as given, and the next placing sees them
    airplane = make_airplane(cases="6")
    airplane.parts[0].parts[0].xsecs[1].chord = 0.3  # The winglet
    assert by_name(airplane.wings, "winglet")[0].xsecs[1].chord == 0.3

    # Setting a kind replaces its parts of an airplane without frames or children, as in AeroSandbox 4. On one with them
    # it raises, since it would drop the frames, so that the children no longer follow their parents.
    with pytest.raises(TypeError, match=r"`airplane.wings = \[...\]`.*airplane.replace\(name, part\)"):
        airplane.wings = airplane.wings[:1]
    flat = asb.Airplane(parts=[part.copy() for part in (*airplane.wings, *airplane.fuselages)])
    before = flat.fuselages
    flat.wings = flat.wings[:1]
    assert [w.name for w in flat.wings] == ["main"] and flat.fuselages == before
    flat.parts[0].name = "editable"


def test_setting_a_kind_keeps_the_order_and_refuses_other_kinds():
    """
    The new parts of a kind take the place of the old ones, or that of their kind (wings first, then fuselages, then
    propulsors), so that `parts[0]` stays the first wing; a part of another kind where one kind goes raises an error.
    """
    w = W(name="w", xsecs=[X([0, y, 0], 0.2, airfoil=N12) for y in (0, 1)])
    f, p = nacelle(), rotor()
    names = lambda airplane: [part.name for part in airplane.parts]  # noqa: E731
    airplane = asb.Airplane(wings=[w], fuselages=[f], propulsors=[p])
    for change, expected in (
        (lambda a: setattr(a, "wings", [w.copy()]), ["w", "nacelle", "rotor"]),
        (lambda a: setattr(a, "propulsors", [p.copy()]), ["w", "nacelle", "rotor"]),
        (lambda a: setattr(a, "fuselages", []), ["w", "rotor"]),
    ):
        for edited in (airplane.copy(), copy.copy(airplane)):
            change(edited)
            assert names(edited) == expected
    bare = asb.Airplane(fuselages=[f], propulsors=[p])
    bare.wings = [w]  # No wing before: the place of wings, first
    bare.propulsors = []
    bare.fuselages = [f, f.copy()]  # In the place of the old one
    assert names(bare) == ["w", "nacelle", "nacelle"]
    bare.propulsors = [p]  # After the fuselages
    assert names(bare) == ["w", "nacelle", "nacelle", "rotor"]
    assert asb.Airplane(wings=[bare.parts[0]]).wings[0].name == "w"

    for make, message in (
        (lambda: asb.Airplane(wings=[w, f]), r"`wings=` takes a list of `Wing` objects, but item 1 \('nacelle'\) is of class `Fuselage`\.$"),
        (lambda: asb.Airplane(fuselages=[w]), r"`fuselages=` takes a list of `Fuselage`.*item 0 .* is of class `Wing`"),  # ty: ignore[invalid-argument-type]
        (lambda: asb.Airplane(propulsors=p), r"`propulsors=` takes a list.*got one object, of class `Propulsor`: put it in a list"),
        (lambda: setattr(bare, "wings", [f]), r"`airplane.wings` takes a list of `Wing`.*`Fuselage`"),
        (lambda: asb.Airplane(wings=[asb.Group("Gear")]), r"is of class `Group`\. A group goes in `parts`\."),  # ty: ignore[invalid-argument-type]
        (lambda: W(xsecs=[FX([0, 0, 0], radius=1)]), r"`xsecs=` takes a list of `WingXSec`.*`FuselageXSec`"),  # ty: ignore[invalid-argument-type]
        (lambda: F(xsecs=[X([0, 0, 0], 1, airfoil=N12)]), r"`xsecs=` takes a list of `FuselageXSec`.*`WingXSec`"),  # ty: ignore[invalid-argument-type]
        (lambda: X(airfoil=N12, control_surfaces=[N12]), r"`control_surfaces=` takes.*`ControlSurface`.*`Airfoil`"),  # ty: ignore[invalid-argument-type]
    ):
        with pytest.raises(TypeError, match=message):
            make()
    assert names(bare) == ["w", "nacelle", "nacelle", "rotor"]  # A refused change changes nothing

    class MyWing(W):  # Subclasses and objects of other libraries are left to their use
        pass

    stand_in = type("StandIn", (), {"name": "s"})()
    assert names(asb.Airplane(wings=[MyWing(name="mine"), stand_in])) == ["mine", "s"]  # ty: ignore[invalid-argument-type]


def test_batch_axes_lead():
    """A batch of angles gives a batch of places, (n, 3), each as one at a time."""
    tilts = onp.array([0.0, 30.0, 60.0])
    batch = make_airplane(tilt=tilts, cases="1").fuselages[0].xsecs[0].xyz_c
    one_at_a_time = [
        make_airplane(tilt=t, cases="1").fuselages[0].xsecs[0].xyz_c for t in tilts
    ]
    assert onp.shape(batch) == (3, 3)
    assert batch == pytest.approx(onp.array(one_at_a_time), abs=1e-14)
    from aerosandbox.geometry.parts import _rotation

    assert onp.shape(_rotation("y", onp.zeros((4, 2)))) == (4, 2, 3, 3)
    with pytest.raises(
        ValueError, match="vmap"
    ):  # Areas and analyses need one airplane
        make_airplane(tilt=tilts, cases="1").fuselages[0].area_wetted()


def test_batch_of_spans_as_long_as_the_sections_in_opti():
    """
    In an `Opti`, a batch of 3 spans `On` a wing of 3 sections places the pod as numbers do: a column of the spans and a
    vector of the sections' starts would be an ambiguous pair, which arrays of an optimization refuse.
    """
    spans = onp.array([0.2, 0.5, 0.9])

    def pod_on(span):
        pod = nacelle(frame=Frame(on=On(span_fraction=span, x_over_c=0.25)))
        main = W(
            name="main",
            xsecs=[X([0.1 * i, 1.0 * i, 0.05 * i], 1 - 0.1 * i, airfoil=N12) for i in range(4)],
            parts=[pod],
        )
        return asb.Airplane(wings=[main]).fuselages[0].xsecs[0].xyz_c

    opti = asb.Opti()
    batch = pod_on(opti.parameter(spans))
    assert onp.shape(batch) == (3, 3)
    assert opti.value(batch) == pytest.approx(pod_on(spans), abs=1e-12)


def test_children_follow_the_mirror_image():
    """A child of a symmetric wing has a mirror image, unless it says `symmetric=False` (a pod on the center line)."""

    def pods(**kwargs):
        pod = nacelle(frame=Frame(on=On(0.0)), **kwargs)
        wing = W(
            symmetric=True,
            xsecs=[X([0, y, 0], 1, airfoil=N12) for y in (0, 5)],
            parts=[pod],
        )
        return asb.Airplane(wings=[wing]).fuselages

    assert len(pods()) == 2 and len(pods(symmetric=False)) == 1
    # A group with `symmetric=True` on a part without one: only its subtree is mirrored
    assert len(make_airplane(cases="3").fuselages) == 1 + 2 * 2


def test_rolled_bodies_of_any_outline():
    """A fuselage that a frame rolls takes its cross-sections with it: each has an up direction."""
    flat = F(
        xsecs=[FX([x, 0, 0], width=1.0, height=0.2) for x in (0, 2)],
        frame=Frame(axis="x", angle_deg=90),
    )
    points, _ = asb.Airplane(fuselages=[flat]).fuselages[0].mesh_body()
    assert onp.ptp(points, axis=0)[1:] == pytest.approx([0.2, 1.0])
    # A cross-section in two places of a part is placed once in each
    xsec = FX([0, 0, 0], radius=0.1)
    twice = F(
        xsecs=[xsec, FX([1, 0, 0], radius=0.1), xsec],
        frame=Frame([0, 0, 1]),
        symmetric=True,
    )
    for placed in asb.Airplane(fuselages=[twice]).fuselages:
        assert [x.xyz_c[2] for x in placed.xsecs] == [1, 1, 1]
    # The up direction of a cross-section, given by hand
    xsec = FX([0, 0, 0], width=1.0, height=0.2, xyz_up=[0, -1, 0.0])
    assert onp.array(xsec.compute_frame()) == pytest.approx(
        onp.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    )


def test_mirrored_volumes():
    """The image of a volume is a mirror image: its mesh points out, and its distances and mass properties mirror."""
    volume = asb.Volume(
        shape=asb.Box([1, 2, 3]),
        mass=1,
        frame=Frame([0, 2, 0], axis="z", angle_deg=30),
        symmetric=True,
    )
    right, left = asb.Airplane(parts=[volume]).volumes
    for v in (right, left):
        points, faces = v.mesh()
        a, b, c = (points[faces[:, k]] for k in range(3))
        assert onp.sum(a * onp.cross(b, c)) / 6 == pytest.approx(6)
    p = onp.array([[0.3, 2.4, 0.5], [2, 3, 0]])
    assert left.signed_distance(p * [1, -1, 1]) == pytest.approx(
        right.signed_distance(p)
    )
    m, n = right.mass_properties(), left.mass_properties()
    assert [float(n.y_cg), float(n.Ixy), float(n.Iyz), float(n.Ixx)] == pytest.approx(
        [-float(m.y_cg), -float(m.Ixy), -float(m.Iyz), float(m.Ixx)]
    )
    # By itself, a symmetric volume or propulsor measures itself and its mirror image, as a symmetric wing does; the
    # airplane, which has the two as parts of their own, counts each once
    points, faces = asb.Box([1, 2, 3]).mesh()
    pair = asb.Volume(shape=asb.Mesh(points + [0.5, 2, 0.3], faces), mass=1, symmetric=True)
    placed = asb.Airplane(parts=[pair]).volumes
    both, total = pair.mass_properties(), sum(v.mass_properties() for v in placed)
    keys = ("mass", "x_cg", "y_cg", "z_cg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Ixz")
    assert [float(getattr(both, k)) for k in keys] == pytest.approx([float(getattr(total, k)) for k in keys], abs=1e-12)
    assert [float(both.mass), float(both.y_cg), float(both.Ixx)] == pytest.approx([2, 0, 2 * 13 / 12 + 2 * 2**2])
    assert pair.volume() == pytest.approx(12) == sum(v.volume() for v in placed)
    assert asb.Airplane(parts=[pair]).mass_properties().mass == pytest.approx(2)
    rotors = P(xyz_c=[0, 2, 0], radius=0.5, length=0.2, symmetric=True)
    placed_rotors = asb.Airplane(propulsors=[rotors]).propulsors
    for measure, by_hand in (("xsec_area", 2 * onp.pi * 0.5**2), ("xsec_perimeter", 2 * 2 * onp.pi * 0.5),
                             ("volume", 2 * onp.pi * 0.5**2 * 0.2)):  # fmt: skip
        assert getattr(rotors, measure)() == pytest.approx(by_hand) == sum(getattr(p, measure)() for p in placed_rotors)


def test_options_by_name():
    """What defines a part is given by position, its options by name, and an angle in degrees always by name."""
    box = asb.Box([1, 0.5, 0.5])
    assert asb.Volume("Tank", box, mass=12).mass == 12
    assert asb.On(0.5, 0.25, side="upper").x_over_c == 0.25
    # Options by position, on purpose
    for make, names in [
        (lambda: Frame([0, 0, 1], "y", 30), "axis, angle_deg"),  # ty: ignore[too-many-positional-arguments]
        (lambda: asb.Volume("Tank", box, 12), "mass"),  # ty: ignore[too-many-positional-arguments]
        (lambda: asb.Group("Leg", Frame()), "frame"),  # ty: ignore[too-many-positional-arguments]
        (lambda: asb.On(0.5, 0.25, "upper"), "side"),  # ty: ignore[too-many-positional-arguments]
        (lambda: asb.SparBox(0.2, 0.6, (0, 1)), "xsec_indices"),  # ty: ignore[too-many-positional-arguments]
        (lambda: W("Wing", [], None, None, None, Frame()), "frame"),  # ty: ignore[too-many-positional-arguments]
        (lambda: F("Body", [], None, None, Frame()), "frame"),  # ty: ignore[too-many-positional-arguments]
        (
            lambda: P("Rotor", None, None, 1, 0, None, None, Frame()),  # ty: ignore[too-many-positional-arguments]
            "frame",
        ),
        (
            lambda: asb.Airplane("P", None, [], [], [], 1, 1, 1, {}, "W"),  # ty: ignore[too-many-positional-arguments]
            "main_wing",
        ),
        (lambda: asb.Sweep(0.01, [[0, 0, 0], [1, 0, 0]], "z"), "up"),  # ty: ignore[too-many-positional-arguments]
    ]:
        with pytest.raises(TypeError, match="give " + ", ".join(f"`{name}`" for name in names.split(", "))):
            make()


def test_symmetric_reads_as_a_bool():
    """Not given, `symmetric` follows the parent part, but reads False, as in AeroSandbox 4, where 4.x code tests it."""
    assert W().symmetric is False and nacelle().symmetric is False and rotor().symmetric is False
    xsecs = [X([0, y, 0], chord=1, airfoil=N12) for y in (0, 1)]
    for pod, n_placed in ((nacelle(), 2), (nacelle(symmetric=False), 1)):
        airplane = asb.Airplane(parts=[W(xsecs=xsecs, symmetric=True, parts=[pod])])
        assert len(airplane.fuselages) == n_placed
    # So parts compare, and print, as given: under a symmetric part, None and False differ
    assert nacelle() != nacelle(symmetric=False) and W() == W(symmetric=None) != W(symmetric=False)
    assert "symmetry of its parent" in repr(W()) and "asymmetric" in repr(W(symmetric=False))
    box = asb.Box([1, 1, 1])
    for part, asymmetric in (
        (asb.Group("Mount"), asb.Group("Mount", symmetric=False)),
        (asb.Volume("Box", box), asb.Volume("Box", box, symmetric=False)),
    ):
        assert part.symmetric is False and part != asymmetric


def test_save_and_load_a_tree(tmp_path):
    airplane = make_airplane(tilt=30, fold=40, delta=-5)
    airplane.save(tmp_path / "tree.asb", verbose=False)
    loaded = asb.load(tmp_path / "tree.asb", verbose=False)
    assert loaded == airplane
    assert (
        loaded.mass_properties(density=1).x_cg
        == airplane.mass_properties(density=1).x_cg
    )
    # An analysis saves the placed airplane, with what its class declares of a turned wing and a placed volume, and
    # loads it as it was
    analysis = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30))
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.airplane == analysis.airplane
    assert loaded.run()["CL"] == analysis.run()["CL"]
    text = (tmp_path / "analysis.asb").read_text()
    assert all(f'"{name}"' in text for name in ("_x_axis", "_span_sign_given", "_xyz", "_axes"))
    # A file whose internal attributes are another version's raises an error, not loads another airplane
    (tmp_path / "other.asb").write_text(text.replace('"_x_axis"', '"_chord_direction"'))
    with pytest.raises(ValueError, match="internal attribute '_chord_direction'"):
        asb.load(tmp_path / "other.asb", verbose=False)


def test_analyses_place_the_airplane_once():
    airplane = make_airplane(tilt=30)
    analysis = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30))
    assert analysis.airplane is not airplane
    assert analysis.airplane.wings[0] is analysis.airplane.wings[0]
    assert all(part.frame is None for part in analysis.airplane.parts)
    # Its spanwise loads take a wing as given, or any placed copy of it
    vlm = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=30, alpha_deg=3), spanwise_resolution=2
    )
    loads = [
        vlm.get_spanwise_loads(wing)["root_F_g"]
        for wing in (airplane.parts[0], airplane.wings[0], 0)
    ]
    assert loads[0] == pytest.approx(loads[1]) and loads[0] == pytest.approx(loads[2])


def test_placed_airplanes_share_nothing_with_the_given_one():
    """An analysis has its own copy of the airplane, placed once: also of its reference point and options."""
    airplane = make_airplane(tilt=30)
    analysis = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30))
    placed = analysis.airplane
    assert placed.xyz_ref is not airplane.xyz_ref
    assert placed.analysis_specific_options is not airplane.analysis_specific_options
    airplane.xyz_ref[0] = 5.0
    airplane.parts[0].xsecs[1].chord = 3.0
    assert placed.xyz_ref[0] == 3.4 and placed.wings[0].xsecs[1].chord == CHORD_TIP
    # Airplanes made from a placed one share its read-only parts, and are placed already
    assert placed.copy().parts[0] is placed.parts[0]
    assert placed._with_fixed_references()._placed().parts[0] is placed.parts[0]
    assert placed.wings[0] is placed.wings[0]
    # But a copy of one of these parts can change
    wing = placed.wings[0].copy()
    wing.xsecs[0].chord = 2.0


def test_copies_share_nothing():
    airplane = make_airplane(tilt=30)
    copy = airplane.copy()
    copy.parts[0].parts[0].frame.angle_deg = 60  # The nacelle's tilt
    nose = lambda a: by_name(a.fuselages, "nacelle")[0].xsecs[0].xyz_c
    assert nose(airplane) == pytest.approx(nose(make_airplane(tilt=30)))
    assert nose(copy) == pytest.approx(nose(make_airplane(tilt=60)))


##### Configurations: copies with changes


def test_find_searches_the_whole_tree():
    airplane = make_airplane()
    main, body = airplane.parts[0], airplane.parts[-1]
    assert airplane.find("pylon") is main.parts[1]
    assert airplane.find("wheel") is body.parts[0].parts[1]  # In a group on the body
    for name, count in (("nacelle", 2), ("tail", 0)):
        message = rf"but {count} have the name '{name}'\. The names are: .*'wheel'"
        with pytest.raises(ValueError, match=message):
            airplane.find(name)


def test_replace_swaps_a_subtree_in_a_copy():
    airplane = make_airplane()
    bare = W(
        name="bare pylon",
        xsecs=[X([0, 0, 0], 0.7, airfoil=N12), X([0, 0, -0.3], 0.7, airfoil=N12)],
    )
    new = airplane.replace("pylon", bare)
    # The base and the part given are as they were; the old part's nacelle and rotor
    # went with it
    names = lambda a: [part.name for part in a._placed().parts]
    assert names(airplane) == names(make_airplane()) and bare.frame is None
    assert names(new).count("nacelle") == names(new).count("rotor") == 2
    assert "pylon" not in names(new)
    assert new.find("bare pylon") is new.parts[0].parts[1]
    # Without a frame of its own, it sits where the old part sat
    root = lambda a, name: by_name(a.wings, name)[0].xsecs[0].xyz_le
    assert root(new, "bare pylon") == pytest.approx(root(airplane, "pylon"), abs=1e-12)
    # A part's children may be a tuple
    tupled = make_airplane()
    tupled.parts[0].parts = tuple(tupled.parts[0].parts)
    assert root(tupled.replace("pylon", bare), "bare pylon") == pytest.approx(
        root(airplane, "pylon"), abs=1e-12
    )
    assert isinstance(tupled.parts[0].parts, tuple)
    # With one, it keeps it: a winglet at half the span
    winglet = W(
        name="mid",
        xsecs=[X([0, 0, 0], 0.5, airfoil=N12), X([0, 0, 0.5], 0.3, airfoil=N12)],
        frame=Frame(on=On(span_fraction=0.5)),
    )
    assert root(airplane.replace("winglet", winglet), "mid") == pytest.approx(
        frame_by_hand(0.5, 0.0)[0], abs=1e-12
    )
    # On an analysis's airplane, whose parts are read-only and in airplane axes
    given = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30)).airplane
    fin = W(
        name="fin",
        xsecs=[X([8.0, 0, 0.4], 1.4, airfoil=N12), X([9.0, 0, 2.0], 0.7, airfoil=N12)],
    )
    swapped = given.replace("fin", fin)
    assert root(swapped, "fin") == pytest.approx([8.0, 0, 0.4])
    assert root(given, "fin") == pytest.approx([8.6, 0, 0.4])
    assert len(swapped.wings) == len(given.wings)
    with pytest.raises(AttributeError, match="Cannot set"):
        given.find("fin").name = "other"
    # There, the parts that hung from the old part are parts of their own, and stay;
    # the copy is not placed, so its parts can change
    kept = given.replace("pylon", bare)
    names_of = lambda a: [part.name for part in a.parts]
    assert names_of(kept).count("nacelle") == names_of(given).count("nacelle") == 4
    assert "bare pylon" in names_of(kept) and "pylon" not in names_of(kept)
    kept.find("fin").name = "other"


##### Derivatives and optimization


def test_opti_solves_a_tilt_and_a_place():
    """The tilt of a nacelle, and the place of a pod along the span, as variables of an optimization."""
    opti = asb.Opti()
    tilt = opti.variable(init_guess=10)
    span = opti.variable(init_guess=0.5, lower=0, upper=1)
    airplane = make_airplane(tilt=tilt, cases="1")
    airplane.parts[0].parts.append(P(name="pod", frame=Frame(on=On(span))))
    nose = by_name(airplane.fuselages, "nacelle")[0].xsecs[0].xyz_c
    pod = by_name(airplane.propulsors, "pod")[0].xyz_c
    opti.subject_to([nose[2] == 1.2, pod[1] == 2.0])
    sol = opti.solve(verbose=False)

    tip, axes = frame_by_hand(1, 0)
    pivot = tip + 0.25 * axes[:, 0] * onp.linalg.norm(main_wing_by_hand()[1][1])
    assert (pivot + axes @ turn("y", sol(tilt)) @ [-0.9, 0, 0])[2] == pytest.approx(
        1.2, abs=1e-8
    )
    assert sol(span) == pytest.approx(2.0 / 5.0, abs=1e-8)
    solved = sol(airplane)
    assert by_name(solved.propulsors, "pod")[0].xyz_c[1] == pytest.approx(2.0, abs=1e-8)


def test_jax_grad_by_an_angle_and_a_span(jax_with_double_precision):
    jax = jax_with_double_precision

    def nose_x(tilt):
        return (
            by_name(make_airplane(tilt=tilt, cases="1").fuselages, "nacelle")[0]
            .xsecs[0]
            .xyz_c[0]
        )

    _, axes = frame_by_hand(1, 0)
    for tilt in (0.0, 30.0):
        derivative = axes @ (
            0.9 * onp.array([onp.sin(onp.radians(tilt)), 0, onp.cos(onp.radians(tilt))])
        )
        assert jax.grad(nose_x)(tilt) == pytest.approx(
            derivative[0] * onp.pi / 180, rel=1e-12
        )

    def winglet_root(span):
        airplane = make_airplane(cases="6")
        airplane.parts[0].parts[0].frame = Frame(on=On(span))
        return by_name(airplane.wings, "winglet")[0].xsecs[0].xyz_le

    jacobian = jax.jacobian(winglet_root)(0.4)
    assert jacobian == pytest.approx(TIP_OFFSET + [0, 5, 0], rel=1e-12)

    # Through the airplane itself, as a tree: by the angle in its frame
    def tail_tip_z(airplane):
        return by_name(airplane.wings, "htail")[0].xsecs[1].xyz_le[2]

    airplane = make_airplane(delta=5.0, cases="6")
    gradient = jax.grad(tail_tip_z)(airplane)
    angle = onp.radians(5)
    expected = (
        -(0.05 * onp.cos(angle)) * onp.pi / 180
    )  # z = -0.05 sin(delta) for x = 0.05
    assert gradient.parts[1].frame.angle_deg == pytest.approx(expected, rel=1e-12)


def test_torch_vmap_over_a_tilt():
    torch = pytest.importorskip("torch")

    def nose(tilt):
        return (
            by_name(make_airplane(tilt=tilt, cases="1").fuselages, "nacelle")[0]
            .xsecs[0]
            .xyz_c
        )

    tilts = torch.tensor([0.0, 30.0, 60.0], dtype=torch.float64)
    batch = torch.vmap(nose)(tilts)
    for t, row in zip(tilts, batch):
        assert row.detach().numpy() == pytest.approx(
            onp.asarray(nose(float(t))), abs=1e-12
        )

    def winglet_root(span):  # By the place along the span
        airplane = make_airplane(cases="6")
        airplane.parts[0].parts[0].frame = Frame(on=On(span))
        return by_name(airplane.wings, "winglet")[0].xsecs[0].xyz_le

    spans = torch.tensor([0.2, 0.5, 1.0], dtype=torch.float64)
    expected = onp.array([ROOT + s * (TIP_OFFSET + [0, 5, 0]) for s in spans.numpy()])
    assert torch.vmap(winglet_root)(spans).detach().numpy() == pytest.approx(
        expected, abs=1e-12
    )


##### Volumes


@pytest.mark.parametrize(
    "shape",
    [
        asb.Box([1.0, 2.0, 3.0]),
        asb.Cylinder(radius=0.5, length=2.0),
        asb.Ellipsoid([1.0, 0.5, 0.25]),
    ],
    ids=["box", "cylinder", "ellipsoid"],
)
def test_shapes(shape):
    """Each shape's volume and inertia match those of its own mesh, and its distance is zero on the mesh."""
    points, faces = shape.mesh()
    mesh = asb.Mesh(points, faces)
    exact = isinstance(shape, asb.Box)
    rel = 1e-12 if exact else 0.05
    assert mesh.volume() == pytest.approx(shape.volume(), rel=rel)
    assert mesh._inertia_per_mass() == pytest.approx(
        onp.asarray(shape._inertia_per_mass()), rel=rel, abs=1e-12
    )
    assert shape.signed_distance(onp.asarray(points)) == pytest.approx(0, abs=1e-12)
    assert (
        shape.signed_distance(onp.zeros(3))
        < 0
        < shape.signed_distance(onp.array([5.0, 0, 0]))
    )
    if exact:  # The distance to any mesh, inside and outside
        p = onp.array(
            [[0.1, 0.2, 0.3], [2.0, 0.5, -0.4], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
        )
        assert mesh.signed_distance(p) == pytest.approx(
            shape.signed_distance(p), abs=1e-12
        )


def test_turned_wings_in_analyses_and_files(tmp_path):
    """
    A tail turned about its leading edge is the same as one with that twist, in the analyses and in files, which
    describe wings by twists; a winglet turned out of those planes warns there.
    """
    xsecs = lambda twist: [
        X([0, y, 0], 1.0, twist_deg=twist, airfoil=N12) for y in (0, 2)
    ]
    turned = W(
        name="tail",
        symmetric=True,
        xsecs=xsecs(0),
        frame=Frame([5, 0, 0], axis="y", angle_deg=-4),
    )
    hand = W(
        name="tail", symmetric=True, xsecs=[x.translate([5, 0, 0]) for x in xsecs(-4)]
    )
    main = make_airplane(cases="").parts[0]
    airplanes = [
        asb.Airplane(wings=[main, tail], xyz_ref=[3.4, 0, 0.5])
        for tail in (turned, hand)
    ]
    op = asb.OperatingPoint(velocity=40, alpha_deg=3, beta_deg=2)
    a, b = (
        asb.VortexLatticeMethod(
            x, op, spanwise_resolution=3, chordwise_resolution=3
        ).run()
        for x in airplanes
    )
    for key in ("CL", "CY", "Cm", "Cn", "CD"):
        assert a[key] == pytest.approx(b[key], rel=1e-10, abs=1e-14)
    a, b = (asb.AeroBuildup(x, op).run() for x in airplanes)
    # The neutral point of each strip moves along its own chord, which the turn and the twist turn alike
    for key in ("CL", "CY", "CD", "Cm", "Cn", "Cl"):
        assert a[key] == pytest.approx(b[key], rel=1e-10, abs=1e-14)
    in_file = airplanes[0].wings[1]._in_file_axes("AVL")
    assert [x.twist_deg for x in in_file.xsecs] == pytest.approx([-4, -4], abs=1e-12)
    for i in (0, 1):
        airplanes[i].export_AVL(tmp_path / f"{i}.avl")
    files = [
        (tmp_path / f"{i}.avl").read_text().replace(f"{i}.avl", "") for i in (0, 1)
    ]
    assert files[0] == files[1]
    with pytest.warns(UserWarning, match="out of the planes across its span"):
        make_airplane(cases="6").export_AVL(tmp_path / "winglet.avl")


def test_rolled_bodies_in_openvsp_files_and_wireframes(tmp_path):
    """A rolled flat body keeps its roll when read from OpenVSP, and the wireframe draws the volumes."""
    flat = F(name="Pod", xsecs=[FX([x, 0, 0], width=1.0, height=0.2) for x in (0, 2)])
    rolled = F(name="Pod", xsecs=flat.xsecs, frame=Frame(axis="x", angle_deg=90))
    with pytest.warns(
        UserWarning, match="rolled about the body's axis; written upright"
    ):
        asb.Airplane(fuselages=[rolled]).export_OpenVSP(tmp_path / "rolled.vsp3")
    # The file has the same body upright, as before; rolled in the file, it reads rolled
    import xml.etree.ElementTree as ET

    tree = ET.parse(tmp_path / "rolled.vsp3")
    for xform in tree.getroot().iter("XForm"):
        for tag in ("X_Rotation", "X_Rel_Rotation"):
            element = xform.find(tag)
            assert element is not None
            element.set("Value", "90.0")
    tree.write(tmp_path / "rolled_in_file.vsp3")
    back = asb.Airplane.from_OpenVSP(tmp_path / "rolled_in_file.vsp3").fuselages[0]
    points, _ = back.mesh_body()
    assert onp.ptp(points, axis=0)[1:] == pytest.approx([0.2, 1.0], rel=1e-6)

    import matplotlib.pyplot as plt

    airplane = make_airplane(cases="45")
    ax = airplane.draw_wireframe(show=False)
    oranges = [line for line in ax.lines if line.get_color() == "orange"]
    assert (
        len(oranges) == len(airplane.volumes) == 5
    )  # The bay, and a battery and a tank on each side
    box = oranges[
        -1
    ].get_data_3d()  # The bay: its 12 edges, without the diagonals of its faces
    assert onp.sum(onp.isnan(box[0])) == 12
    plt.close(ax.figure)


def test_placing_never_changes_the_parts_of_another_airplane():
    """A part made of the read-only sections of an analysis's airplane is placed from copies of them."""
    wing = W(xsecs=[X([1, y, 0], 1.0, airfoil=N12) for y in (0, 3)])
    body = F(xsecs=[FX([x, 0, 0], radius=0.2) for x in (0, 2)])
    vlm = asb.VortexLatticeMethod(
        asb.Airplane(wings=[wing], fuselages=[body]),
        asb.OperatingPoint(velocity=30, alpha_deg=3),
    )
    placed = vlm.airplane
    new = asb.Airplane(
        parts=[
            W(xsecs=placed.wings[0].xsecs, frame=Frame([5, 0, 0])),
            F(xsecs=placed.fuselages[0].xsecs, frame=Frame([0, 0, 1])),
        ]
    )
    for _ in range(2):
        assert new.wings[0].xsecs[0].xyz_le == pytest.approx([6, 0, 0])
        assert new.fuselages[0].xsecs[0].xyz_c == pytest.approx([0, 0, 1])
    assert placed.wings[0].xsecs[0].xyz_le == pytest.approx([1, 0, 0])
    assert placed.fuselages[0].xsecs[0].xyz_c == pytest.approx([0, 0, 0])
    from aerosandbox.geometry.parts import _put

    with pytest.raises(RuntimeError, match="only change the copies that it made"):
        _put(placed.wings[0].xsecs[0], "xyz_le", onp.zeros(3))
