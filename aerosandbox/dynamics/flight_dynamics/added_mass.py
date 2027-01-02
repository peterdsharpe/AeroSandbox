"""The mass of the air that an airplane sets moving when it accelerates: its added mass."""

import numpy as _onp

import aerosandbox.numpy as np
from aerosandbox.geometry import Airplane, Fuselage, Wing
from aerosandbox.geometry._common import stack_attribute
from aerosandbox.numpy.typing import Array, PointLike, Vectorizable

# Gauss-Legendre quadrature on [0, 1] with three points: exact for polynomials of the fifth degree, such as the square
# of a chord that changes linearly along a section times the square of the distance from the reference point
_GAUSS_POINTS = (0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5)
_GAUSS_WEIGHTS = (5 / 18, 8 / 18, 5 / 18)
_TO_BODY = _onp.array([-1.0, 1.0, -1.0])  # From geometry axes (x aft, z up) to body axes (x forward, z down)


def added_mass(
    airplane: Airplane,
    *,
    density: Vectorizable = 1.225,
    xyz_ref: PointLike | None = None,
) -> Array:
    """
    Compute the added mass of an airplane: the 6 x 6 matrix of the mass and inertia of the air that moves with it as it
    accelerates, in body axes, for the velocity and the angular velocity [u, v, w, p, q, r].
    Experimental: its names, arguments and results may change in any 5.x release.

    Give it to `asb.DynamicsRigidBody3DBodyEuler(added_mass=...)`, whose equations of motion then add it to the
    airplane's own mass and inertia where these multiply the accelerations. `Trim.linearize()` uses it, at the density of
    the trim and about its center of gravity.

    It matters for light airplanes, and for the roll mode of all but large ones: the air's added inertia in roll is 13%
    of a light airplane's own (of 635 kg, with a wing of 10 m), which makes its roll mode 11% slower, and its short
    period oscillates 13% more slowly (3.24 rad/s against 3.72 in level flight at 45 m/s), mostly from the heave and the
    pitch of the wing and the tail together; for a glider of 67 g, the added inertia in roll is 1.5 times the glider's
    own, which makes its roll mode 2.7 times slower. In heave, it is 5% and 61% of their masses.

    **What it counts, so that nothing counts twice.** Only the forces of the air's acceleration: -M_a times the
    accelerations in body axes. An analysis of AeroSandbox, such as `AeroBuildup` or `VortexLatticeMethod`, gives the
    forces of the steady flow at each instant, with the rates: the lift at the angle of the three-quarter-chord point and
    its moment. Theodorsen's lift and moment of a plate that plunges and pitches are exactly these and the added mass's
    terms (without the lag of the wake, C(k) = 1). The other terms of the air's inertia in Kirchhoff's equations,
    omega x (M_a nu), such as the Munk moment, are steady forces of the same flow, so they are in what the analysis gives:
    adding them too would count them twice. So the dynamics add `added_mass` to the airplane's mass where it multiplies
    the accelerations, and the rigid body's own terms of its velocity use its own mass only. Derivatives from data, such
    as a measured `CLadot`, may hold a part of the added mass already.

    **How.**

    * Wings: strips, each with the added mass of its section, pi * rho * c^2 / 4 per span at its mid-chord, normal to
      the surface, and pi * rho * c^4 / 128 about its spanwise axis. Each wing's strips get the factors by which the
      exact added masses of an elliptic plate of the wing's aspect ratio differ from strips: Lamb's thin ellipsoid
      (Hydrodynamics, 6th ed., 1932, secs. 114 and 373), one factor for the motion of the wing as a whole, one for its
      rotation about its middle (roll), and one for the strips' own pitch. They are 0.86, 0.71 and 0.96 at an aspect
      ratio of 3, and 0.95, 0.87 and 0.99 at 6; strips are exact as the aspect ratio grows. For an elliptic wing, this is
      exact. For rectangular wings of aspect ratios 1 to 8, the added mass in heave is within 4% of the exact one
      (DNV-RP-C205, Table A-2), and in roll 10% to 17% above a vortex lattice's at aspect ratios of 4 to 8: strips put
      too much of it at square tips. A fin counts with its own aspect ratio, without the image that a fuselage or a
      tail gives it: against a vortex lattice of a fin and its image, its added mass is 21% low in sway and 10% low in
      yaw.
    * Fuselages: slender bodies, rho times the area of the cross-section per length for the motions across the axis, in
      each straight section between two cross-sections, whose cross-sections count as circles of the same area. As for
      the wings, the motion of the fuselage as a whole and the rest get the factors of Lamb's prolate spheroid of the
      same length and volume (from the alpha_0 and beta_0 of `munk_apparent_mass_factor()`), and the spheroid's added
      mass along its axis counts, too. The factors are 0.86 across the axis and 0.65 in rotation at a fineness ratio of
      4, and 0.96 and 0.89 at 10. For a spheroid, this is exact; slender bodies alone are 16% high across the axis and
      55% high in pitch at a fineness ratio of 4.

    The parts count each by itself, without their influence on each other.

    Parameters
    ----------
    airplane : Airplane
        The airplane.
    density : Vectorizable
        The density of the air [kg/m^3], such as `op_point.atmosphere.density()`: sea level by default.
    xyz_ref : PointLike | None
        The point about which the moments are taken, such as the center of gravity, `mass_props.xyz_cg`, in geometry
        axes [m]. By default, `airplane.xyz_ref`.

    Returns
    -------
    Array
        The matrix, of shape (..., 6, 6), with the axes of a batch of `density` and `xyz_ref` first, in body axes (x
        forward, y right, z down), about `xyz_ref`. Its units are those of a mass [kg] for [u, v, w], kg m for the
        couplings, and kg m^2 for [p, q, r].

    Examples
    --------
    >>> M_a = asb.added_mass(airplane, density=op_point.atmosphere.density(), xyz_ref=mass_props.xyz_cg)
    >>> dyn = asb.DynamicsRigidBody3DBodyEuler(mass_props=mass_props, u_b=30, added_mass=M_a)
    """
    reference = airplane.xyz_ref if xyz_ref is None else xyz_ref
    if isinstance(reference, (list, tuple)):  # Of x, y and z, as `mass_props.xyz_cg`
        reference = np.stack(np.broadcast_arrays(*reference), axis=-1)
    total = sum(
        [_of_wing(wing, reference) for wing in airplane.wings]
        + [_of_fuselage(fuselage, reference) for fuselage in airplane.fuselages],
        np.zeros((6, 6)),
    )
    return np.asarray(density)[..., None, None] * total


def _outer(a, b):
    return a[..., :, None] * b[..., None, :]


def _carlson_rd(x, y, z):
    """
    Carlson's symmetric elliptic integral R_D(x, y, z), 3/2 times the integral of dt / (sqrt(t + x) sqrt(t + y)
    (t + z)^(3/2)) from 0 to infinity, by duplication (B. C. Carlson, "Numerical computation of real or complex elliptic
    integrals", Numerical Algorithms 10, 1995; DLMF 19.36.2). Each step divides the differences of the arguments from
    their mean by 4, from at most 4 times the mean, so 8 steps leave a relative error below 1e-25 in the series.
    """
    x0, y0 = x, y
    mean_0 = (x + y + 3 * z) / 5
    mean, power, total = mean_0, 1.0, 0.0
    for _ in range(8):
        root_x, root_y, root_z = np.sqrt(x), np.sqrt(y), np.sqrt(z)
        step = root_x * root_y + root_x * root_z + root_y * root_z
        total = total + power / (root_z * (z + step))
        x, y, z, mean = (x + step) / 4, (y + step) / 4, (z + step) / 4, (mean + step) / 4
        power = power / 4
    X = (mean_0 - x0) * power / mean
    Y = (mean_0 - y0) * power / mean
    Z = -(X + Y) / 3
    E2 = X * Y - 6 * Z**2
    E3 = (3 * X * Y - 8 * Z**2) * Z
    E4 = 3 * (X * Y - Z**2) * Z**2
    E5 = X * Y * Z**3
    series = 1 - 3 * E2 / 14 + E3 / 6 + 9 * E2**2 / 88 - 3 * E4 / 22 - 9 * E2 * E3 / 52 + 3 * E5 / 26
    return power * mean**-1.5 * series + 3 * total


def _lamb_factors(aspect_ratio: Vectorizable) -> tuple:
    """
    For an elliptic plate of this aspect ratio, how many times those of strips its exact added mass is: in a motion of the
    plate as a whole (heave), in a rotation about its chord line through its middle (roll), and in a rotation about its
    span line (pitch). From Lamb's ellipsoid with its third axis zero: of the semi-axes a along the span and b along the
    chord, the added mass in heave is 4 pi rho / (D_b + D_a), in roll (4/5) pi rho a^2 / (D_b + 2 D_a), and in pitch
    (4/5) pi rho b^2 / (2 D_b + D_a), with D_b = R_D(a^2, 0, b^2) and D_a = R_D(b^2, 0, a^2). These are 8/3 rho a^3 and
    16/45 rho a^5 for a disk, and tend to the strips' as the aspect ratio grows.
    """
    b = 4 / (np.pi * aspect_ratio)  # The semi-chord of the root, for a semi-span of 1
    along_chord = _carlson_rd(1.0, 0.0, b**2)
    along_span = _carlson_rd(b**2, 0.0, 1.0)
    return (
        3 / (b**2 * (along_chord + along_span)),
        3 / (b**2 * (along_chord + 2 * along_span)),
        6 / (b**2 * (2 * along_chord + along_span)),
    )


def _strips(wing: Wing) -> tuple:
    """
    The strips of a wing, at the points of Gauss-Legendre quadrature over the span of each straight section between its
    cross-sections (with both sides, if symmetric): their mid-chord points and unit normals (up, as the wing's frames),
    in geometry axes, their added masses per density of the air and their own added inertias about their spanwise axes,
    and those axes.
    """
    leading = stack_attribute(wing.xsecs, "xyz_le")
    trailing = wing._compute_points(1)
    sections = _onp.flatnonzero(wing._get_span_directions()[1])
    start, end = sections, sections + 1
    along = (leading[end] + trailing[end] - leading[start] - trailing[start]) / 2  # Of the mid-chord point
    parts: list[list] = [[], [], [], [], []]
    for s, weight in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
        chord_vector = (1 - s) * (trailing[start] - leading[start]) + s * (trailing[end] - leading[end])
        middle = (1 - s) * (leading[start] + trailing[start]) / 2 + s * (leading[end] + trailing[end]) / 2
        normal = np.cross(chord_vector, along) * wing._span_sign()  # Its length: the chord times the width across it
        area = np.linalg.norm(normal, axis=-1)
        chord = np.linalg.norm(chord_vector, axis=-1)
        width = weight * area / chord
        normal = normal / area[:, None]
        for part, value in zip(
            parts,
            [
                middle,
                normal,
                np.pi * chord**2 / 4 * width,
                np.pi * chord**4 / 128 * width,
                np.cross(normal, chord_vector) / chord[:, None],
            ],
        ):
            part.append(value)
    points, normals, masses, inertias, axes = [np.concatenate(part) for part in parts]
    if wing.symmetric:
        mirror = _onp.array([1.0, -1.0, 1.0])
        points, normals, axes = [np.concatenate([x, x * mirror]) for x in (points, normals, axes)]
        masses, inertias = np.concatenate([masses, masses]), np.concatenate([inertias, inertias])
    return points, normals, masses, inertias, axes


def _directions(points, normals, reference) -> Array:
    """
    For points and directions (J, 3) in geometry axes: the rows g (..., J, 6) in body axes, about `reference` (..., 3),
    such that g @ [u, v, w, p, q, r] is the velocity of each point along its direction.
    """
    arms = (points - reference[..., None, :]) * _TO_BODY
    normals = normals * _TO_BODY
    return np.concatenate([np.broadcast_to(normals, np.shape(arms)), np.cross(arms, normals)], axis=-1)


def _of_wing(wing: Wing, reference) -> Array:
    """
    The added mass of a wing per density of the air, in body axes about `reference` (..., 3): its strips' added masses,
    split into the motion of the wing as a whole (of their mean direction, weighted by their added masses) and the rest,
    each with its factor of Lamb's elliptic plate.
    """
    points, normals, masses, inertias, axes = _strips(wing)
    heave, roll, pitch = _lamb_factors(wing.aspect_ratio())
    directions = _directions(points, normals, reference)
    total = np.sum(masses)
    mean = np.sum(masses[:, None] * directions, axis=-2) / total
    deviations = directions - mean[..., None, :]
    rotations = np.concatenate([np.zeros(np.shape(axes)), axes * _TO_BODY], axis=-1)
    return (
        heave * total * _outer(mean, mean)
        + roll * np.sum(masses[:, None, None] * _outer(deviations, deviations), axis=-3)
        + pitch * np.sum(inertias[:, None, None] * _outer(rotations, rotations), axis=0)
    )


def _of_fuselage(fuselage: Fuselage, reference) -> Array:
    """
    The added mass of a fuselage per density of the air, in body axes about `reference` (..., 3): as a slender body, at
    the points of Gauss-Legendre quadrature along each straight section, its volume there (the area of the cross-section,
    exact: quadratic along the section, as in `Fuselage.volume()`), for the motions of its axis across the section; split
    into the motion of the fuselage as a whole (of the mean of these motions, weighted by the volumes) and the rest, with
    the factors of Lamb's prolate spheroid of the same length and volume for each, and the spheroid's along its axis.
    """
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
        _spheroid_coefficients,
    )
    from aerosandbox.geometry._superellipse import mixed_area_factor

    xsecs = fuselage._stack_xsecs()
    xg, yg, zg = fuselage._compute_frames()
    widths, heights = xsecs.width, xsecs.height
    shapes = xsecs.shape * np.ones(len(fuselage.xsecs))
    areas = xsecs.xsec_area()[:, None] * xg
    mixed = (
        (widths[:-1] * heights[1:])[:, None] * np.cross(yg[:-1], zg[1:])
        + (widths[1:] * heights[:-1])[:, None] * np.cross(yg[1:], zg[:-1])
    ) * (mixed_area_factor(shapes[:-1], shapes[1:]) / 2)[:, None]
    centers = xsecs.xyz_c
    steps = centers[1:] - centers[:-1]
    lengths = np.linalg.norm(steps, axis=1)
    along = np.where((lengths > 0)[:, None], steps / np.where(lengths > 0, lengths, 1.0)[:, None], 0.0)
    volumes = [
        weight * np.sum(steps * ((1 - s) ** 2 * areas[:-1] + 2 * s * (1 - s) * mixed + s**2 * areas[1:]), axis=1)
        for s, weight in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS)
    ]
    total = sum(np.sum(v) for v in volumes)  # Of the sign of each, however the cross-sections run
    total = np.where(total == 0, 1.0, total)  # (Where the fuselage has no volume: then nothing counts)
    shares = np.concatenate(volumes) / total
    points = np.concatenate([centers[:-1] + s * steps for s in _GAUSS_POINTS])
    along = np.concatenate([along] * len(_GAUSS_POINTS))

    # The velocity of each point along the axes (..., J, 3, 6), along its axis (..., J, 6), and across it
    velocities = np.stack(
        [_directions(points, _onp.broadcast_to(unit, np.shape(points)), reference) for unit in _onp.eye(3)], axis=-2
    )
    axial = _directions(points, along, reference)
    across = velocities - along[:, :, None] * axial[..., None, :]
    mean_across = np.sum(shares[:, None, None] * across, axis=-3)
    mean_axial = np.sum(shares[:, None] * axial, axis=-2)
    deviations = across - mean_across[..., None, :, :]

    volume = np.abs(total)
    x, alpha_0, beta_0, difference = _spheroid_coefficients((np.pi / 6 * np.sum(lengths) ** 3 / volume) ** 0.5)
    # Lamb's k' (a^2 + b^2) / a^2, with a / b the fineness, x = 1 - b^2 / a^2, and difference = (beta_0 - alpha_0) / x
    rotation = x**2 * difference / (2 - (2 - x) * difference)
    return volume * (
        beta_0 / (2 - beta_0) * np.sum(_outer(mean_across, mean_across), axis=-3)
        + rotation * np.sum(shares[:, None, None] * np.sum(_outer(deviations, deviations), axis=-3), axis=-3)
        + alpha_0 / (2 - alpha_0) * _outer(mean_axial, mean_axial)
    )
