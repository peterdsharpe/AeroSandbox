"""
The lift-curve slope of a wing in the slipstreams of two propellers, from `PropellerSlipstream` with the vortex lattice and
the lifting lines, against the wind tunnel data of NACA TR 1263.

Data: R. E. Kuhn and J. W. Draper, "Investigation of the aerodynamic characteristics of a model wing-propeller combination
and of the wing and propeller separately at angles of attack up to 90 degrees", NACA Report 1263, 1956
(https://ntrs.nasa.gov/citations/19930092264; a work of the US government, in the public domain). Digitized here:

* The model (Fig. 2): a semispan wing on the tunnel's ceiling, 41 in long, chords of 21 in at the root and 15 in at the
  tip, its 40% chord line straight and square to the root, NACA 0015. Two propellers of 24 in, with 3 blades, Clark Y,
  with their disks 18 in (inboard, at 15 in from the root) and 16 in (outboard, at 32 in) ahead of the 40% chord line, on
  the chord plane. Seen from behind, the outboard one turns clockwise and the inboard one counterclockwise. Nacelles of 4
  in, not modeled here.

* The blades (Fig. 4): chord / diameter and blade angle from r/R = 0.25 to 0.9, read from the figure to about 1%;
  extended linearly to the tip, which the figure does not give. The blade angle at 0.75 R was 20 degrees for Tc'' = 0.2
  and 8 degrees from Tc'' = 0.5 on (the table on p. 3); the rpm here is the one that gives the measured thrust.

* The operating points (the table on p. 3): the slipstream's dynamic pressure q'' = q + T / (pi D^2 / 4) was 8 lb/ft^2
  throughout, and Tc'' = T / (q'' pi D^2 / 4).

* The lift-curve slope near alpha = 0 (Fig. 22, the circles; "experimental minus direct thrust effect (T sin alpha)"),
  per degree, based on q'' and the area of the semispan. It still contains the propellers' normal force, which
  `BladeElementMomentum` does not give. Read to about +-0.0003. Tc'' = 0 is the wing with the propellers removed, but
  with its nacelles.

The wing here is the right one of a symmetric wing (the ceiling as a plane of symmetry), so the mirror images of the
propellers turn the other way. Run: python tr1263_lift_curve_slope.py [spanwise resolution] (a few minutes), or with
"n_terms" for the convergence with the number of terms of `PropellerSlipstream`'s radial profiles, which picks its
default: of the lift slope here, and of the lift that one propeller adds to a wing behind it and the rolling moment of its
swirl (a 12-inch propeller ahead of a tapered wing of 2 m, at alpha = 4 deg, in cruise and near static thrust), all with
the vortex lattice.
"""

import numpy as onp
from scipy.optimize import brentq

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u

##### Fig. 22, two propellers: Tc'' and dCL''/dalpha [1/deg]
measured = onp.array(
    [
        [0.00, 0.0656],
        [0.50, 0.0471],
        [0.71, 0.0340],
        [0.91, 0.0149],
    ]
)
##### The table on p. 3: Tc'', thrust of each propeller [lb], V / (V + dV), blade angle at 0.75 R [deg]
conditions = {
    0.50: (12.5, 0.707, 8.0),
    0.71: (17.6, 0.539, 8.0),
    0.91: (22.6, 0.300, 8.0),
}
slipstream_speed = 82 * u.foot  # V + dV [m/s]

##### Fig. 4: r/R, chord / diameter, blade angle [deg]
blade = onp.array(
    [
        [0.25, 0.0398, 32.5],
        [0.30, 0.0496, 27.5],
        [0.35, 0.0572, 23.8],
        [0.40, 0.0636, 21.0],
        [0.45, 0.0690, 18.8],
        [0.50, 0.0730, 17.0],
        [0.55, 0.0750, 15.7],
        [0.60, 0.0755, 14.6],
        [0.70, 0.0730, 12.9],
        [0.80, 0.0675, 11.6],
        [0.90, 0.0598, 10.4],
    ]
)
blade = onp.concatenate([blade, [2 * blade[-1] - blade[-2]]])  # To the tip, r/R = 1
blade_angle_at_75 = onp.interp(0.75, blade[:, 0], blade[:, 2])

inch = u.inch
diameter = 24 * inch
wing = asb.Wing(
    name="Wing",
    symmetric=True,
    xsecs=[
        asb.WingXSec(xyz_le=[-0.4 * c * inch, y * inch, 0], chord=c * inch, airfoil=asb.Airfoil("naca0015"))
        for y, c in [(0, 21), (41, 15)]
    ],
)


def make_propeller(xyz_c, rotation, blade_angle):
    return asb.Propeller(
        xyz_c=xyz_c,
        n_blades=3,
        rotation=rotation,
        xsecs=[
            asb.PropellerXSec(
                radius=r * diameter / 2,
                chord=c * diameter,
                twist_deg=beta + blade_angle - blade_angle_at_75,
                airfoil=asb.Airfoil("clarky"),
            )
            for r, c, beta in blade
        ],
    )


def analyze(AnalysisClass, thrust_coefficient, alpha_deg, resolution, n_terms=48):
    """The lift coefficient based on q and the wing's area, and the thrust of one propeller [N]."""
    if thrust_coefficient == 0:
        airplane, rpm = asb.Airplane(wings=[wing]), None
        velocity = slipstream_speed
    else:
        thrust, speed_ratio, blade_angle = conditions[thrust_coefficient]
        velocity = slipstream_speed * speed_ratio
        propellers = [
            make_propeller([-18 * inch, 15 * inch, 0], "left", blade_angle),
            make_propeller([-16 * inch, 32 * inch, 0], "right", blade_angle),
        ]
        airplane = asb.Airplane(wings=[wing], parts=[asb.Group(parts=propellers, symmetric=True)])
    op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=alpha_deg)

    added_velocity, thrust = None, 0.0
    if thrust_coefficient > 0:
        target = conditions[thrust_coefficient][0] * u.lbf
        placed = airplane.propulsors
        bem = lambda rpm: asb.BladeElementMomentum(propeller=placed[0], op_point=op_point, rpm=rpm)
        rpm = brentq(lambda rpm: bem(rpm).run()["thrust"] - target, 1000, 12000, xtol=1e-6)
        slipstreams = []
        for propeller in placed:
            results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=rpm).run()
            slipstreams.append(asb.PropellerSlipstream(propeller, op_point, results, n_terms=n_terms))
        thrust = results["thrust"]
        added_velocity = lambda points: sum(s(points) for s in slipstreams)

    options = {"spanwise_resolution": resolution}
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 8
    aero = AnalysisClass(airplane=airplane, op_point=op_point, added_velocity=added_velocity, **options).run()
    return aero["CL"], thrust, rpm


def one_propeller(velocity, rpm, n_terms):
    """The lift that one propeller adds to a wing behind it, and the rolling moment, of the vortex lattice."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.05, 1.0, 0], chord=0.2, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=velocity, alpha_deg=4)
    propeller = asb.Propeller.from_diameter_and_pitch(diameter=0.3, pitch=0.2, xyz_c=[-0.15, 0.4, 0])
    results = asb.BladeElementMomentum(propeller=propeller, op_point=op_point, rpm=rpm, radial_resolution=4).run()
    slipstream = asb.PropellerSlipstream(propeller, op_point, results, n_terms=n_terms)
    without = asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=24).run()
    aero = asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=24, added_velocity=slipstream).run()
    return aero["CL"] - without["CL"], aero["Cl"]


def slope(AnalysisClass, thrust_coefficient, resolution, n_terms=48):
    """dCL''/dalpha [1/deg], based on q'' = q / (1 - Tc''), by a central difference of 1 degree."""
    high, low = (
        analyze(AnalysisClass, thrust_coefficient, a, resolution, n_terms)[0] for a in (1.0, -1.0)
    )
    return (1 - thrust_coefficient) * (high - low) / 2


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["n_terms"]:
        print("n_terms  dCL''/dalpha at Tc'' = 0.50, 0.71, 0.91 (spanwise resolution 24)   one propeller: dCL and Cl in")
        print("                                                                     cruise (12 m/s)  near static (4 m/s)")
        for n_terms in (6, 8, 10, 12, 16, 24, 32, 40, 48, 64, 96, 120):
            values = [slope(asb.VortexLatticeMethod, t, 24, n_terms) for t in (0.50, 0.71, 0.91)]
            values += [x for case in ((12.0, 5000), (4.0, 6000)) for x in one_propeller(*case, n_terms)]
            print(f"{n_terms:7d}  " + "  ".join(f"{v:.5f}" for v in values[:3]) + "  " + "  ".join(f"{v:+.6f}" for v in values[3:]), flush=True)
        sys.exit()

    resolution = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    print(f"Spanwise resolution {resolution}; blade angle at 0.75 R of Fig. 4: {blade_angle_at_75:.1f} deg")
    print("Tc''   measured  " + "  ".join(f"{c.__name__:>22}" for c in (asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine)))
    for thrust_coefficient, measured_slope in measured:
        row = []
        for AnalysisClass in (asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine):
            computed = slope(AnalysisClass, thrust_coefficient, resolution)
            row.append(f"{computed:.4f} ({100 * (computed / measured_slope - 1):+5.1f}%)")
        rpm = analyze(asb.VortexLatticeMethod, thrust_coefficient, 0.0, 4)[2] if thrust_coefficient else None
        print(
            f"{thrust_coefficient:4.2f}   {measured_slope:.4f}    "
            + "  ".join(f"{r:>22}" for r in row)
            + (f"   rpm {rpm:.0f}" if rpm else ""),
            flush=True,
        )
