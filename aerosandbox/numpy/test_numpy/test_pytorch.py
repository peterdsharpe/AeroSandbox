"""
Tensors of PyTorch go into every part of AeroSandbox, and results with the right derivatives come out.

Each case is a function of a list of numbers, such as the span and the chords of a wing. For tensors, it must give the values
that it gives for floats, and the derivative of each result by each input must match finite differences. `NOT_YET` lists
the cases that do not work.

Each analysis also has cases at zeros and at equal values. There, a shortcut such as "zero, so skip this" gives the right
value, but loses the derivative.

The physics itself is tested with NumPy elsewhere. To cover a new function, add a case here.
"""

import inspect
import subprocess
import sys
from typing import Any, Literal
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.library.aerodynamics as lib_aero
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_2D.airfoil_inviscid import AirfoilInviscid
from aerosandbox.dynamics.flight_dynamics.airplane import get_modes
from aerosandbox.geometry.polygon import Polygon
from aerosandbox.library import (
    airfoils,
    costs,
    field_lengths,
    landing_gear,
    mass_structural,
    power_gas,
    power_human,
    power_solar,
    power_turboshaft,
    propulsion_electric,
    propulsion_propeller,
    propulsion_small_solid_rocket,
    propulsion_turbofan,
    winds,
)
from aerosandbox.library.aerodynamics import (
    components,
    high_lift,
    inviscid,
    normal_shock_relations,
    transonic,
    unsteady,
    viscous,
)
from aerosandbox.library.gust_pitch_control import TransverseGustPitchControl
from aerosandbox.library.regulations import far_part_23, far_part_25
from aerosandbox.library.weights import (
    raymer_cargo_transport_weights,
    raymer_general_aviation_weights,
    torenbeek_weights,
)
from aerosandbox.modeling.splines import bezier, hermite
from aerosandbox.structures import buckling, sections
from aerosandbox.structures.tube_spar_bending import TubeSparBendingStructure
from aerosandbox.weights import mass_properties_of_shapes as shapes

torch = pytest.importorskip("torch")

CASES = {}
NOT_YET = {"black_box"}  # Its derivatives come from CasADi
# No CUDA graph can be captured with these
NOT_IN_A_GRAPH = {
    "Airfoil.to_kulfan_airfoil",  # A fit, by a pseudoinverse
    "AirfoilInviscid", "TransverseGustPitchControl", "TubeSparBendingStructure",  # Each solves an `Opti`
    "simulate", "solve_ivp",  # Their numbers of steps depend on values
}  # fmt: skip


def case(x0: list[float], name: str | None = None):
    """Add a function to `CASES`, with the values `x0` of its inputs."""

    def add(function):
        CASES[name or function.__name__] = function, x0
        return function

    return add


def add_function(function, x0: list[float], *args, **kwargs):
    """Add a function whose first arguments are `x0`. All are given by name, since angles in degrees must be."""
    names = list(inspect.signature(function).parameters)
    case(x0, function.__name__)(
        lambda x: function(**dict(zip(names, [*x, *args])), **kwargs)
    )


##### Atmosphere and operating point


@case([3000, 5])
def atmosphere(x):
    atmo = asb.Atmosphere(altitude=x[0], temperature_deviation=x[1])
    return [
        atmo.pressure(),
        atmo.density(),
        atmo.speed_of_sound(),
        atmo.dynamic_viscosity(),
        atmo.density_altitude(),
    ]


@case([3000, 12500])
def atmosphere_at_a_vector(x):
    atmo = asb.Atmosphere(altitude=np.array(x))
    return [atmo.pressure(), atmo.temperature(), atmo.kinematic_viscosity()]


@case([3000, 12500])
def isa_atmosphere(x):
    atmo = asb.Atmosphere(altitude=np.array(x), method="isa")
    return [atmo.pressure(), atmo.temperature(), atmo.density()]


def make_op_point(x, **kwargs):
    atmo = asb.Atmosphere(altitude=x[0])
    return asb.OperatingPoint(atmo, velocity=x[1], alpha_deg=x[2], **kwargs)


OPERATING_POINT = [1500, 40, 3]


@case([*OPERATING_POINT, 2])
def operating_point(x):
    op_point = make_op_point(x, beta_deg=x[3], p=0.1, q=0.05, r=0.02)
    points = np.array([[1.0, 2, 3], [4, 5, 6]])
    return [
        op_point.dynamic_pressure(),
        op_point.mach(),
        op_point.reynolds(1),
        op_point.total_pressure(),
        op_point.total_temperature(),
        op_point.indicated_airspeed(),
        op_point.energy_altitude(),
        op_point.compute_freestream_direction_geometry_axes(),
        op_point.compute_rotation_velocity_geometry_axes(points),
        op_point.convert_axes(1, x[2], 3, "wind", "body"),
    ]


##### Airfoils

NACA2412 = asb.KulfanAirfoil("naca2412")
COORDINATES = asb.Airfoil("naca2412").coordinates


def make_airfoil(upper=1.0, lower=1.0) -> asb.KulfanAirfoil:
    return asb.KulfanAirfoil(
        upper_weights=np.multiply(NACA2412.upper_weights, upper),
        lower_weights=np.multiply(NACA2412.lower_weights, lower),
        leading_edge_weight=NACA2412.leading_edge_weight,
        TE_thickness=0.002 * upper,
    )


def make_airfoil_from_coordinates(thickness) -> asb.Airfoil:
    y = np.multiply(COORDINATES[:, 1], thickness)
    return asb.Airfoil(coordinates=np.stack([COORDINATES[:, 0], y], axis=1))


@case([3, 1e6, 0.2, 1.05, 7])
def neuralfoil(x):
    flap = asb.ControlSurface(deflection_deg=x[4], hinge_point=0.7)
    return make_airfoil(x[3]).get_aero_from_neuralfoil(
        alpha_deg=x[0], Re=x[1], mach=x[2], model_size="xsmall", control_surfaces=[flap]
    )


@case([3, 1e6])
def neuralfoil_at_a_vector(x):
    return asb.Airfoil("naca2412").get_aero_from_neuralfoil(
        alpha_deg=np.array([x[0], 5]), Re=x[1], mach=0.1, model_size="xsmall"
    )


@case([1.05, 0.8])
def kulfan_airfoil(x):
    airfoil = make_airfoil(*x)
    return [
        airfoil.coordinates,
        airfoil.max_thickness(),
        airfoil.max_camber(),
        airfoil.area(),
        airfoil.LE_radius(),
        airfoil.local_thickness(0.3),
        airfoil.local_thickness(0.3 * x[0]),
        airfoil.slope(np.array([0.2, 0.8]), side="upper"),
        airfoil.curvature(np.array([0.2, 0.8]), side="lower"),
        airfoil.scale(1, x[1]).coordinates,
        airfoil.normalize().upper_weights,
    ]


@case([1.05, 0.1, 0.05])
def airfoil_from_coordinates(x):
    airfoil = make_airfoil_from_coordinates(x[0])
    airfoil = airfoil.translate(x[1], x[2]).rotate(x[1]).scale(x[0], 1)
    return [
        airfoil.coordinates,
        airfoil.set_TE_thickness(x[2]).coordinates,
        airfoil.area(),
        airfoil.centroid(),
        airfoil.Ixx(),
        airfoil.max_thickness(),
        airfoil.TE_angle_deg(),
        airfoil.TE_thickness,
    ]


case([1.05], "Airfoil.to_kulfan_airfoil")(
    lambda x: make_airfoil_from_coordinates(x[0]).to_kulfan_airfoil(8).upper_weights
)
case([1.05], "Airfoil.repanel")(
    lambda x: make_airfoil_from_coordinates(x[0]).repanel(40).coordinates
)
case([5], "AirfoilInviscid")(
    lambda x: (
        AirfoilInviscid(
            airfoil=asb.Airfoil("naca2412").repanel(30),
            op_point=asb.OperatingPoint(velocity=1, alpha_deg=x[0]),
        ).CL
    )
)

##### Geometry

AIRPLANE = [9, 1.2, 0.8, 0.3, 0.4, -2, 4.5, -1]


def make_airplane(
    x, airfoil=NACA2412, flap_deflection=None, aileron_deflection=None, tip_airfoil=None
) -> asb.Airplane:
    span, root_chord, tip_chord, x_tip, z_tip, twist, x_tail, tail_incidence = x
    flaps = []
    if flap_deflection is not None:
        flaps = [asb.ControlSurface("flap", True, deflection_deg=flap_deflection)]
    if aileron_deflection is not None:
        flaps += [
            asb.ControlSurface(
                "aileron", False, deflection_deg=aileron_deflection, hinge_point=0.8
            )
        ]
    tail_airfoil = asb.KulfanAirfoil("naca0010")
    return asb.Airplane(
        xyz_ref=[0.3, 0, 0],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        [0, 0, 0],
                        root_chord,
                        twist_deg=0,
                        airfoil=airfoil,
                        control_surfaces=flaps,
                    ),
                    asb.WingXSec(
                        [x_tip, span / 2, z_tip],
                        tip_chord,
                        twist_deg=twist,
                        airfoil=airfoil if tip_airfoil is None else tip_airfoil,
                    ),
                ],
            ),
            asb.Wing(
                name="Tail",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        [x_tail, 0, 0.3],
                        0.5,
                        twist_deg=tail_incidence,
                        airfoil=tail_airfoil,
                    ),
                    asb.WingXSec(
                        [x_tail + 0.1, 1.2, 0.3],
                        0.35,
                        twist_deg=tail_incidence,
                        airfoil=tail_airfoil,
                    ),
                ],
            ),
        ],
        fuselages=[
            asb.Fuselage(
                name="Fuselage",
                xsecs=[
                    asb.FuselageXSec([s * (x_tail + 0.5) - 1, 0, 0], radius=radius)
                    for s, radius in ((0, 0), (0.2, 0.25), (0.6, 0.25), (1, 0.05))
                ],
            )
        ],
    )


@case(AIRPLANE)
def wing(x):
    wing = make_airplane(x).wings[0]
    return [
        wing.span(),
        wing.area(),
        wing.area("wetted"),
        wing.mean_aerodynamic_chord(),
        wing.mean_twist_angle_deg(),
        wing.mean_sweep_angle_deg(),
        wing.mean_dihedral_angle_deg(),
        wing.aerodynamic_center(),
        wing.taper_ratio(),
        wing.volume(),
    ]


@case(AIRPLANE)
def wing_mesh(x):
    wing = make_airplane(x).wings[0]
    return [
        wing.mesh_body(chordwise_resolution=6)[0],
        wing.mesh_thin_surface(chordwise_resolution=4)[0],
        wing.mesh_line(x_nondim=0.25),
        wing.subdivide_sections(3).xsecs[1].chord,
        wing.translate([x[0], 0, 1]).xsecs[0].xyz_le,
    ]


@case(AIRPLANE)
def wing_mass_properties(x):
    mass_props = make_airplane(x).wings[0].mass_properties(density=100)
    return [mass_props.mass, mass_props.xyz_cg, mass_props.inertia_tensor]


@case(AIRPLANE)
def fuselage(x):
    fuselage = make_airplane(x).fuselages[0]
    mass_props = fuselage.mass_properties(density=50)
    return [
        fuselage.volume(),
        fuselage.area_wetted(),
        fuselage.area_projected(),
        fuselage.fineness_ratio(),
        fuselage.x_centroid_projected(),
        mass_props.inertia_tensor,
        fuselage.mesh_body(tangential_resolution=6)[0],
        fuselage.subdivide_sections(2).volume(),
    ]


@case(AIRPLANE)
def airplane(x):
    airplane = make_airplane(x)
    points, _ = airplane.mesh_body()
    references = [airplane.s_ref, airplane.c_ref, airplane.b_ref]
    return [references, airplane.aerodynamic_center(), np.sum(points)]


@case([1.2, 0.5])
def polygon(x):
    corners = [[0, 0], [x[0], 0], [x[0], x[1]], [0, 2 * x[1]]]
    polygon = Polygon(coordinates=np.array(corners))
    return [
        polygon.area(),
        polygon.perimeter(),
        polygon.centroid(),
        polygon.Ixx(),
        polygon.Ixy(),
        polygon.J(),
    ]


##### Aerodynamics of airplanes


def make_gust(x):
    """A field of the air's velocity: an upwash of x[0] around y = x[1], of a width x[2], and a headwind of x[3]."""
    amplitude, y, width, headwind = x

    def gust(points):
        w = np.multiply(
            amplitude, np.exp(-(np.multiply(np.add(points[:, 1], -y), 1 / width) ** 2))
        )
        return np.stack([np.add(0 * w, headwind), 0 * w, w], axis=1)

    return gust


def add_analysis(analysis: type, n_operating_points=3, **options) -> None:
    name = analysis.__name__
    sideslip = asb.OperatingPoint(
        velocity=40, alpha_deg=3, beta_deg=2, p=0.05, q=0.02, r=0.03
    )

    def run(airplane, op_point=sideslip, **more_options):
        aero = analysis(airplane, op_point, **options, **more_options).run()
        return [aero[key] for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn")]

    case([*OPERATING_POINT, 1, 0.05], f"{name}, operating point")(
        lambda x: run(
            make_airplane(AIRPLANE), make_op_point(x[:3], beta_deg=x[3], p=x[4])
        )
    )
    case(AIRPLANE, f"{name}, geometry")(lambda x: run(make_airplane(x)))
    case([1.05], f"{name}, airfoil")(
        lambda x: run(make_airplane(AIRPLANE, airfoil=make_airfoil(x[0])))
    )
    case([5], f"{name}, flap")(
        lambda x: run(make_airplane(AIRPLANE, flap_deflection=x[0]))
    )
    if "added_velocity" in inspect.signature(analysis).parameters:
        case([3, 1, 0.8, 0.5], f"{name}, added velocity")(
            lambda x: run(make_airplane(AIRPLANE), added_velocity=make_gust(x))
        )

    ### At zeros, and at equal values
    symmetric = asb.OperatingPoint(velocity=40, alpha_deg=3)

    @case([40, 0, 0, 0, 0, 0], f"{name}, symmetric flow")
    def _(x):
        velocity, alpha, beta, p, q, r = x
        op_point = asb.OperatingPoint(
            velocity=velocity, alpha_deg=alpha, beta_deg=beta, p=p, q=q, r=r
        )
        return run(make_airplane(AIRPLANE), op_point)

    case([0, 0], f"{name}, zero deflections")(
        lambda x: run(
            make_airplane(AIRPLANE, flap_deflection=x[0], aileron_deflection=x[1]),
            symmetric,
        )
    )
    case([9, 1, 1, 0, 0, 0, 4.5, 0], f"{name}, flat rectangular wing")(
        lambda x: run(make_airplane(x), symmetric)
    )
    case([1, 1], f"{name}, equal airfoils")(
        lambda x: run(
            make_airplane(
                AIRPLANE, airfoil=make_airfoil(x[0]), tip_airfoil=make_airfoil(x[1])
            )
        )
    )

    @case(AIRPLANE, f"{name}, stability derivatives")
    def _(x):
        aero = analysis(
            make_airplane(x), sideslip, **options
        ).run_with_stability_derivatives()
        return [aero[key] for key in ("CLa", "Cma", "Cnb", "Clp", "x_np")]

    if n_operating_points > 1:

        @case([30, 2], f"{name}, {n_operating_points} operating points")
        def _(x):
            velocity, alpha = np.array([x[0], 40, 50]), np.array([x[1], 3, 4])
            return run(
                make_airplane(AIRPLANE),
                asb.OperatingPoint(velocity=velocity, alpha_deg=alpha),
            )

        @case([40, 40, 3, 3], f"{name}, equal operating points")
        def _(x):
            op_point = asb.OperatingPoint(
                velocity=np.array(x[:2]), alpha_deg=np.array(x[2:])
            )
            return run(make_airplane(AIRPLANE), op_point)


add_analysis(asb.AeroBuildup, model_size="xsmall")
add_analysis(asb.VortexLatticeMethod, spanwise_resolution=3, chordwise_resolution=3)
add_analysis(asb.LiftingLine, 1, model_size="xsmall", spanwise_resolution=3)
add_analysis(asb.NonlinearLiftingLine, 1, spanwise_resolution=2)


@case([1.2, 3], "VortexLatticeMethod, streamlines")
def _(x):
    """Streamlines from points behind the wing and the tail, by the root chord and the angle of attack."""
    airplane = make_airplane([9, x[0], *AIRPLANE[2:]])
    op_point = asb.OperatingPoint(velocity=40, alpha_deg=x[1])
    analysis = asb.VortexLatticeMethod(
        airplane, op_point, spanwise_resolution=3, chordwise_resolution=3
    )
    analysis.run()
    seeds = np.array([[1.5, 2, 0], [5, 1, 0.3]])
    return analysis.trace_streamlines(seeds, n_steps=4, length=2)

##### Mass properties and dynamics


@case([2, 0.3, 1.1, 0.4])
def mass_properties(x):
    mass_props = asb.MassProperties(x[0], x_cg=x[1], Ixx=x[2], Iyy=2, Izz=3, Ixz=0.1)
    mass_props += 2 * asb.mass_properties_from_radius_of_gyration(
        mass=x[3], x_cg=1, radius_of_gyration_x=0.2
    )
    return [
        mass_props.xyz_cg,
        mass_props.inertia_tensor,
        mass_props.inv_inertia_tensor(),
        mass_props.get_inertia_tensor_about_point(x=x[1]),
    ]


@case([2, 0.3, 0.4])
def mass_properties_of_solids(x):
    solids = [
        shapes.mass_properties_of_ellipsoid(*x, 0.5),
        shapes.mass_properties_of_sphere(x[0], x[1]),
        shapes.mass_properties_of_rectangular_prism(*x, 1),
    ]
    return [solid.inertia_tensor for solid in solids]


def add_dynamics(name: str, **state: float) -> None:
    is_at_zero = 0 in state.values()

    @case([2, *state.values()], name + (", at zeros" if is_at_zero else ""))
    def _(x):
        mass_props = asb.MassProperties(mass=x[0], Ixx=1, Iyy=2, Izz=3, Ixz=0.1)
        dyn = getattr(asb, name)(mass_props, **dict(zip(state, x[1:])))
        dyn.add_gravity_force()
        if "1D" in name:
            dyn.add_force(x[1])
            return list(dyn.state_derivatives().values())
        dyn.add_force(
            x[1], **({"Fz": 2} if "2D" in name else {"Fy": 2, "Fz": 3}), axes="wind"
        )
        if "3DBody" in name:
            dyn.add_moment(1, x[1], 2, axes="stability")
        return [
            *dyn.state_derivatives().values(),
            dyn.altitude,
            dyn.op_point.mach(),
            dyn.kinetic_energy,
            dyn.potential_energy,
        ]


add_dynamics("DynamicsPointMass1DHorizontal", u_e=10)
add_dynamics(
    "DynamicsPointMass2DSpeedGamma", speed=10, gamma=0.1, alpha_deg=2, z_e=-100
)
add_dynamics("DynamicsPointMass2DCartesian", u_e=10, w_e=1, alpha_deg=2, z_e=-100)
add_dynamics("DynamicsPointMass3DSpeedGammaTrack", speed=10, gamma=0.1, track=0.2, bank=0.3, alpha_deg=2)  # fmt: skip
add_dynamics(
    "DynamicsPointMass3DCartesian", u_e=10, v_e=1, w_e=2, bank=0.3, alpha_deg=2
)
add_dynamics("DynamicsRigidBody2DBody", u_b=10, w_b=1, theta=0.1, q=0.2)
add_dynamics("DynamicsRigidBody3DBodyEuler", u_b=10, v_b=1, w_b=2, phi=0.3, theta=0.1, p=0.2, q=0.1)  # fmt: skip
add_dynamics("DynamicsRigidBody3DBodyQuaternion", u_b=10, v_b=1, w_b=2, q0=0.9, q1=0.3, q2=0.1, q3=0.2, p=0.2, q=0.1)  # fmt: skip
add_dynamics("DynamicsPointMass2DSpeedGamma", speed=10, gamma=0, alpha_deg=0, z_e=0)
add_dynamics("DynamicsPointMass3DSpeedGammaTrack", speed=10, gamma=0, track=0, bank=0, alpha_deg=0)  # fmt: skip
add_dynamics("DynamicsRigidBody2DBody", u_b=10, w_b=0, theta=0, q=0)
add_dynamics("DynamicsRigidBody3DBodyEuler", u_b=10, v_b=0, w_b=0, phi=0, theta=0, psi=0, p=0, q=0, r=0)  # fmt: skip
add_dynamics("DynamicsRigidBody3DBodyQuaternion", u_b=10, v_b=0, w_b=0, q0=1, q1=0, q2=0, q3=0, p=0, q=0, r=0)  # fmt: skip


@case([0.3, 0.2, -0.4])
def quaternion_from_and_to_euler_angles(x):
    dyn = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(
        phi=x[0], theta=x[1], psi=x[2]
    )
    return [dyn.q0, dyn.q1, dyn.q2, dyn.q3, dyn.phi, dyn.theta, dyn.psi]


@case([10, 0.1])
def simulate(x):
    def add_forces(dyn):
        dyn.add_gravity_force()
        dyn.add_force(Fx=-0.01 * dyn.speed**2, axes="wind")

    dyn = asb.DynamicsPointMass2DSpeedGamma(
        asb.MassProperties(1), speed=x[0], gamma=x[1]
    )
    return dyn.simulate(np.linspace(0, 1, 5), add_forces=add_forces).x_e


MASS_PROPS = asb.MassProperties(mass=300, x_cg=0.35, Ixx=400, Iyy=500, Izz=800)


@case(AIRPLANE)
def flight_dynamics_modes(x):
    airplane, op_point = make_airplane(x), asb.OperatingPoint(velocity=40, alpha_deg=3)
    analysis = asb.AeroBuildup(airplane, op_point, model_size="xsmall")
    aero = analysis.run_with_stability_derivatives(u=True)
    return get_modes(airplane, op_point, MASS_PROPS, aero=aero)


@case([-0.7634339, -0.125])
def characteristic_polynomials_where_eigenvalues_merge(x):
    """At the Cnr where the Dutch roll of a Navion stops to oscillate (two eigenvalues merge), and at its own."""
    aero = dict(CL=0.41, CD=0.05, CLa=4.44, CDa=0.33, Cma=-0.683, Cmadot=-4.36)
    aero |= dict(Cmq=-9.96, CYb=-0.514, Clb=-0.074, Cnb=0.0701, Clp=-0.41)
    aero |= dict(Cnp=-0.0575, CYr=0, Clr=0.107)
    inputs: dict[str, Any] = dict(
        airplane=asb.Airplane(s_ref=17.09, c_ref=1.737, b_ref=10.18, wings=[]),
        op_point=asb.OperatingPoint(velocity=53.6),
        mass_props=asb.MassProperties(mass=1247, Ixx=1421, Iyy=4067, Izz=4786),
    )
    return [
        asb.get_characteristic_polynomials(**inputs, aero=aero | dict(Cnr=Cnr))[
            "lateral"
        ]
        for Cnr in x
    ]



case(AIRPLANE, "Trim")(
    lambda x: (
        asb.Trim(
            make_airplane(x, flap_deflection=0.0),
            asb.OperatingPoint(velocity=40),
            MASS_PROPS,
            controls=["flap"],
            analysis=asb.AeroBuildup,
        ).op_point.alpha_deg
    )
)

##### Propulsion and structures


@case([0.25, 0.12, 6000, 8])
def blade_element_momentum(x):
    diameter, pitch, rpm, velocity = x
    propeller = asb.Propeller.from_diameter_and_pitch(diameter, pitch)
    op_point = asb.OperatingPoint(velocity=velocity)
    analysis = asb.BladeElementMomentum(propeller, op_point, rpm, model_size="xsmall")
    aero = analysis.run()
    return [aero["thrust"], aero["torque"], aero["power"]]


@case([1, 1, 1])
def blade_element_momentum_with_equal_airfoils(x):
    xsecs = [
        asb.PropellerXSec(
            radius=radius, chord=0.03, twist_deg=20, airfoil=make_airfoil(xi)
        )
        for radius, xi in zip((0.03, 0.09, 0.15), x)
    ]
    propeller = asb.Propeller(xsecs=xsecs, n_blades=2)
    op_point = asb.OperatingPoint(velocity=10)
    analysis = asb.BladeElementMomentum(propeller, op_point, 6000, model_size="xsmall")
    aero = analysis.run()
    return [aero["thrust"], aero["torque"]]


@case([6000, 0.03])
def rotor_noise(x):
    rpm, chord = x
    xsecs = [
        asb.PropellerXSec(radius=r, chord=c, twist_deg=twist, airfoil=NACA2412)
        for r, c, twist in ((0.02, 0.02, 35), (0.07, chord, 22), (0.13, 0.012, 12))
    ]
    propeller = asb.Propeller(xsecs=xsecs, n_blades=3)
    op_point = asb.OperatingPoint(velocity=5)
    analysis = asb.BladeElementMomentum(propeller, op_point, rpm, model_size="xsmall")
    noise = asb.RotorNoise(
        analysis,
        observer_positions=onp.array([[1, 0, 1], [-0.5, 0, 1.5]]),
        n_harmonics=3,
        azimuth_resolution=8,
    ).run()
    return [noise["tone_SPL"], noise["tonal_OASPL"], noise["OASPL"], noise["dBA"]]


@case([0.05, 0.002, 1000, 50])
def tube_section(x):
    tube = asb.structures.TubeSection(
        diameter=x[0], wall_thickness=x[1], material=sections.laminate(0.5, 0.3, 0.004)
    )
    indices = tube.get_failure_indices(bending_moment=x[2], shear=x[3])
    # The worst case: a load of NumPy gives one case, by its magnitude, and one of PyTorch two, the
    # load and its negative. No two cases are equal here, so the worst one is smooth.
    worst = [np.max(index, axis=-1) for index in indices.values()]
    return [tube.EI, tube.GJ, tube.mass_per_length, *worst]


@case([2e4, 1e4, 100, 50])
def cantilever_beam(x):
    y = np.linspace(0, 6, 21)
    beam = asb.structures.CantileverBeam(
        y=y,
        EI=np.multiply(1 - y / 10, x[0]),
        GJ=x[1],
        force_per_length=x[2],
        torque_per_length=5 * x[2],
        point_forces={3.0: x[3]},
    )
    return [beam.heave, beam.slope, beam.twist_deg, beam.bending_moment, beam.shear]


@case([2e5, 1e5, 3])
def aeroelastic_analysis(x):
    analysis = asb.AeroelasticAnalysis(
        make_airplane(AIRPLANE),
        asb.OperatingPoint(velocity=40, alpha_deg=x[2]),
        EI=x[0],
        GJ=x[1],
        axis_x_over_c=0.35,
        mass_per_length=3,
        spanwise_resolution=5,
        chordwise_resolution=2,
    ).run()
    return [analysis["CL"], analysis["heave"], analysis["twist_deg"]]


case([0.1, 1e-3, 10], "TubeSparBendingStructure")(
    lambda x: TubeSparBendingStructure(
        length=10,
        diameter_function=x[0],
        wall_thickness_function=x[1],
        force_per_length=x[2],
    ).u[-1]
)
add_function(buckling.column_buckling_critical_load, [70e9, 1e-7, 2])
add_function(buckling.thin_walled_tube_crippling_buckling_critical_load, [70e9, 0.002, 0.1])  # fmt: skip
add_function(buckling.plate_buckling_critical_load, [2, 0.1, 0.002, 70e9])

##### Models


def make_table(
    method: Literal["bspline", "linear", "nearest"],
) -> asb.InterpolatedModel:
    a, b = np.linspace(0, 1, 6), np.linspace(1, 2, 7)
    return asb.InterpolatedModel(
        {"a": a, "b": b}, np.outer(np.sin(3 * a), b**2), method=method
    )


for method in ("bspline", "linear"):
    case([0.3, 1.4], f"InterpolatedModel, {method}")(
        lambda x, method=method: make_table(method)({"a": x[0], "b": x[1]})
    )


@case([0.3])
def fitted_model(x):
    t = np.linspace(0, 1, 20)
    model = asb.FittedModel(
        model=lambda x, p: p["a"] * x**2 + p["b"],
        x_data=t,
        y_data=3 * t**2 + 1,
        parameter_guesses={"a": 1, "b": 0},
        verbose=False,
    )
    return model(x[0])


@case([0.3, 0.5])
def splines(x):
    return [
        hermite.cubic_hermite_patch(x[0], 0, 1, x[1], 2, 0, 1),
        hermite.cosine_hermite_patch(x[0], 0, 1, x[1], 2, 0, 1),
        hermite.linear_hermite_patch(x[0], 0, 1, x[1], 2),
        *bezier.quadratic_bezier_patch_from_tangents(x[0], 0, 1, 0, x[1], 1, 0),
    ]


case([0.3], "black_box")(lambda x: asb.black_box(lambda v: v**2 + 1)(x[0]))
case([0.3, 1], "solve_ivp")(
    lambda x: (
        np.solve_ivp(
            lambda t, y: -y * x[0],
            (0, 1),
            np.array([x[1]]),
            t_eval=[0.5, 1],
            rtol=1e-8,
            atol=1e-8,
        ).y
    )
)
case([3], "linspace from an integer")(lambda x: np.linspace(0, x[0], 5))
case([0.3, 1], "quad")(lambda x: np.quad(lambda t: t**2 * x[0], 0, x[1])[0])


##### Library


@case([9, 1.2, 1000])
def weights_of_raymer_general_aviation(x):
    lib, op_point = raymer_general_aviation_weights, asb.OperatingPoint(velocity=60)
    airplane = make_airplane([*x[:2], *AIRPLANE[2:]], flap_deflection=5)
    (wing, tail), (fuselage,) = airplane.wings, airplane.fuselages
    return [
        lib.mass_wing(wing, x[2], 5, 100, op_point),
        lib.mass_hstab(tail, x[2], 5, op_point),
        lib.mass_vstab(tail, x[2], 5, op_point),
        lib.mass_fuselage(fuselage, x[2], 5, 12, op_point, 3),
        # Unpressurized, the default: the derivatives by the size of the fuselage were 0 * infinity
        lib.mass_fuselage(make_fuselage(x[1] / 8, 0.1), x[2], 5, 12, op_point, 3),
        lib.mass_main_landing_gear(x[0] / 9, x[2]),
        lib.mass_nose_landing_gear(x[0] / 9, x[2]),
        lib.mass_fuel_system(x[1], 2, 1),
        lib.mass_flight_controls(airplane, x[2], 5, main_wing=wing),
    ]


@case([9, 1.2, 1000])
def weights_of_raymer_cargo_transport(x):
    lib = raymer_cargo_transport_weights
    airplane = make_airplane([*x[:2], *AIRPLANE[2:]], flap_deflection=5)
    (wing, tail), (fuselage,) = airplane.wings, airplane.fuselages
    return [
        lib.mass_wing(wing, x[2], 5, control_surface_area=1),
        lib.mass_hstab(tail, x[2], 5, 3, 0.2),
        lib.mass_vstab(tail, x[2], 5, 3),
        lib.mass_fuselage(fuselage, x[2], 5, 12, wing),
        lib.mass_main_landing_gear(x[0] / 9, 30, x[2]),
        lib.mass_nacelles(1, x[1], 1, 5, 100, 2),
        lib.mass_hydraulics(airplane, fuselage, wing),
        lib.mass_flight_controls(airplane, x[2]),
        lib.mass_electrical(x[2], 5, 2),
    ]


@case([9, 1.2, 1000])
def weights_of_torenbeek(x):
    lib = torenbeek_weights
    airplane = make_airplane([*x[:2], *AIRPLANE[2:]], flap_deflection=5)
    wing = airplane.wings[0]
    return [
        lib.mass_wing_simple(wing, x[2], 5, 800),
        lib.mass_wing(wing, x[2], 5, 800, 80, 40),
        lib.mass_wing(wing, x[2], 5, 800, 80, 40, flap_area=0.0),  # No flaps: the derivatives by the span were NaN
        lib.mass_wing_high_lift_devices(wing, 40),
        lib.mass_fuselage_simple(airplane.fuselages[0], 80, 3),
        lib.mass_propeller(x[1], x[2], 3),
    ]


@case([8, 11])
def motor_propeller_battery(x):
    performance = propulsion_electric.motor_propeller_battery_performance(
        asb.Propeller.from_diameter_and_pitch(0.25, 0.12),
        asb.OperatingPoint(velocity=x[0]),
        battery_voltage=x[1],
        kv=900,
        resistance=0.05,
        no_load_current=0.5,
        throttle=0.9,
    )
    return [performance["thrust"], performance["rpm"]]


@case([100, 1, 15])
def electric_propeller_propulsion(x):
    results = propulsion_electric.electric_propeller_propulsion_analysis(
        x[0], 2, x[1], asb.OperatingPoint(velocity=x[2]), 150, 0.5, 0.05, 0.01, 48
    )
    return [result for result in results.values() if not callable(result)]


case([*OPERATING_POINT, 1e5], "piston_engine_performance")(
    lambda x: power_gas.piston_engine_performance(make_op_point(x), x[3])
)
case([*OPERATING_POINT, 1e5], "turbofan_performance")(
    lambda x: propulsion_turbofan.turbofan_performance(make_op_point(x), x[3], 6)
)
case([1e6], "Cl_max_airfoil")(lambda x: high_lift.Cl_max_airfoil(NACA2412, x[0]))
case([20, 0.25], "high_lift_airfoil")(
    lambda x: high_lift.high_lift_airfoil(
        NACA2412, "plain", deflection_deg=x[0], chord_fraction=x[1]
    )
)
add_function(unsteady.airplane_response_to_gust, [600, 12, 1.05, 5.5, 55, 15, 13])


@case([100, 8e5, 3000, 2000, 5])
def mission(x):
    mission = asb.Mission(
        drag=lambda op_point, lift: lift / 15 + 0.01 * op_point.dynamic_pressure(),
        fuel_flow=lambda op_point, thrust: thrust * x[4] * 1e-5,
    )
    mission.climb(altitude=x[3], climb_rate=3, velocity=(90, x[0]))
    mission.cruise(mach=0.35)
    mission.descend(altitude=0, velocity=90)
    result = mission.run(mass_initial=x[2], distance=x[1])
    return [result["fuel"], result["time"]]


@pytest.mark.parametrize(
    "analyze",
    [
        lambda x: asb.XFoil(NACA2412, Re=x).alpha(alpha_deg=3),
        lambda x: asb.XFoil(NACA2412, Re=1e6).cl(x),
        lambda x: asb.MSES(NACA2412).run(alpha_deg=x),
        lambda x: asb.AVL(
            make_airplane(AIRPLANE), asb.OperatingPoint(velocity=x)
        ).run(),
    ],
)
def test_other_programs_have_no_derivatives(analyze):
    with pytest.raises(NotImplementedError, match="is another program"):
        analyze(torch.tensor(1.0, requires_grad=True))


case([1, 10], "calculate_lift_due_to_transverse_gust")(
    lambda x: unsteady.calculate_lift_due_to_transverse_gust(
        np.linspace(0, 5, 9), lambda s: x[0] * (1 + 0.1 * s), x[1]
    )
)
case([1], "TransverseGustPitchControl")(
    lambda x: (
        TransverseGustPitchControl(
            np.linspace(0, 5, 9), np.multiply(np.linspace(0, 1, 9), x[0]), 10
        ).angles_of_attack
    )
)
case([0.1], "diamond_airfoil")(lambda x: airfoils.diamond_airfoil(x[0]).coordinates)
case([3000, 150], "modified_DAPCA_IV_production_cost_analysis")(
    lambda x: costs.modified_DAPCA_IV_production_cost_analysis(
        *x,
        n_airplanes_produced=100,
        n_engines_per_aircraft=2,
        cost_per_engine=1e5,
        cost_avionics_per_airplane=1e5,
        n_pax=10,
    )
)

add_function(lib_aero.Cf_flat_plate, [1e6])
add_function(viscous.Cd_cylinder, [1e5, 0.3])
add_function(viscous.Cd_profile_2412, [3, 1e6])
add_function(components.CDA_control_surface_gaps, [1, 2])
add_function(transonic.sears_haack_drag, [1, 10])
add_function(transonic.Cd_wave_Korn, [0.5, 0.12, 0.75])
add_function(transonic.approximate_CD_wave, [0.75, 0.7, 0.1])
add_function(unsteady.wagners_function, [2])
add_function(unsteady.kussners_function, [2])
add_function(inviscid.induced_drag, [1e3, 10, 500])
add_function(inviscid.oswalds_efficiency, [0.5, 8, 10])
add_function(inviscid.CL_over_Cl, [8, 0.3, 20])
add_function(normal_shock_relations.total_pressure_ratio_across_normal_shock, [1.5])
add_function(mass_structural.mass_hpa_wing, [30, 1, 100, 40])
add_function(mass_structural.mass_wing_spar, [30, 100])
add_function(mass_structural.mass_surface_balsa_monokote_cf, [1, 10])
add_function(power_turboshaft.power_turboshaft, [100])
add_function(power_turboshaft.thermal_efficiency_turboshaft, [100])
add_function(power_gas.mass_gas_engine, [1e5])
add_function(landing_gear.tire_size, [500])
add_function(propulsion_turbofan.thrust_turbofan, [2000])
add_function(propulsion_turbofan.mass_turbofan, [500, 30, 8, 2])
add_function(winds.wind_speed_conus_summer_99, [10000, 40])
add_function(winds.wind_speed_world_95, [10000, 40, 100])
add_function(winds.tropopause_altitude, [40, 100])
add_function(power_solar.solar_flux, [40, 100, 3600], 1000, panel_tilt_angle_deg=10)
add_function(power_solar.solar_azimuth_angle_deg, [40, 100, 3600])
add_function(power_solar.length_day, [40, 100])
add_function(power_solar.airmass, [40, 100])
add_function(power_solar.mass_MPPT, [1000])
add_function(power_human.power_human, [60])
add_function(field_lengths.field_length_analysis_torenbeek, [1000, 3000, 12, 1.8, 15], 1)  # fmt: skip
add_function(field_lengths.field_length_analysis, [1000, 3000, 12, 1.8, 15], 2, 30)
add_function(propulsion_electric.motor_electric_performance, [10, 5], kv=900)
add_function(propulsion_electric.motor_electric_constants, [900, 1])
add_function(propulsion_electric.mass_motor_electric, [1000])
add_function(propulsion_electric.mass_wires, [3, 20, 0.5])
add_function(propulsion_electric.mass_battery_pack, [500])
add_function(propulsion_propeller.mass_gearbox, [1e4, 8000, 2000])
add_function(propulsion_propeller.propeller_shaft_power_from_thrust, [100, 1, 15, 1.2])
add_function(propulsion_small_solid_rocket.expansion_ratio_from_pressure, [5e6, 1e5, 1.2])  # fmt: skip
add_function(propulsion_small_solid_rocket.thrust_coefficient, [5e6, 1e5, 1.2])
add_function(costs.jet_transport_direct_operating_cost_analysis, [7e4, 6e4, 4e4, 8e7], 2, 1e5, 1e7, 150, 7200, 5000, 1500)  # fmt: skip
add_function(far_part_23.gust_load_factors, [1000, 15, 1.5, 5, 60, 15])
add_function(far_part_23.limit_load_factors, [1000])
add_function(far_part_25.limit_load_factors, [30000])


def get_arrays(result) -> list:
    """Return all numbers and arrays in lists and dictionaries of results, in a fixed order."""
    if isinstance(result, dict):
        result = list(result.values())
    if isinstance(result, (list, tuple)):
        return [array for item in result for array in get_arrays(item)]
    return [result] if hasattr(result, "shape") or isinstance(result, float) else []


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True))
        if name in NOT_YET
        else name
        for name in CASES
    ],
)
@pytest.mark.filterwarnings("ignore")
def test_tensors(name, as_captured):
    function, x0 = CASES[name]
    x0 = onp.array(x0, dtype=float)

    def evaluate(x) -> onp.ndarray:
        arrays = get_arrays(function([float(xi) for xi in x]))
        return onp.concatenate([onp.ravel(array) for array in arrays]).astype(float)

    expected = evaluate(x0)
    x = torch.tensor(x0, requires_grad=True)
    results = torch.cat(
        [torch.as_tensor(array).reshape(-1) for array in get_arrays(function(list(x)))]
    )
    assert results.requires_grad
    scale = onp.max(onp.abs(expected[onp.isfinite(expected)]))
    assert results.detach().numpy() == pytest.approx(
        expected, rel=1e-8, abs=1e-9 * scale, nan_ok=True
    )

    ### Compare the derivative of each result by each input, multiplied by the size of the input
    sizes = onp.maximum(onp.abs(x0), 0.1)
    h = 1e-4  # With a formula of fourth order
    slopes = [
        8 * (evaluate(x0 + step) - evaluate(x0 - step))
        - (evaluate(x0 + 2 * step) - evaluate(x0 - 2 * step))
        for step in onp.diag(h * sizes)
    ]
    slopes = onp.stack(slopes, axis=1) / (12 * h)
    for i in onp.flatnonzero(onp.isfinite(expected)):
        (gradient,) = torch.autograd.grad(results[i], x, retain_graph=True)
        gradient = gradient.numpy() * sizes
        tolerance = 1e-5 * onp.sum(onp.abs(gradient)) + 1e-8 * onp.abs(expected[i])
        assert gradient == pytest.approx(
            slopes[i], abs=tolerance + 1e-9 * min(scale, 1)
        )

    ### The same values and derivatives where nobody can read a value, as while a CUDA graph is captured
    weights = torch.tensor(onp.where(onp.isfinite(expected), 1 / (onp.abs(expected) + 1e-3 * scale), 0))

    def get_results_and_gradient(x):
        x = x.detach().clone().requires_grad_()
        arrays = [torch.as_tensor(array).reshape(-1) for array in get_arrays(function(list(x)))]
        results = torch.cat(arrays)
        total = (torch.nan_to_num(results, 0, 0, 0) * weights).sum()
        return results.detach(), torch.autograd.grad(total, x)[0] * torch.tensor(sizes)

    in_graph = np.hold_at(get_results_and_gradient, x0)
    if name in NOT_IN_A_GRAPH:
        with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
            as_captured(in_graph, x)
        return
    results, gradient = as_captured(in_graph, x)
    assert results.numpy() == pytest.approx(expected, rel=1e-8, abs=1e-9 * scale, nan_ok=True)
    expected_gradient = get_results_and_gradient(x)[1].numpy()
    assert gradient.numpy() == pytest.approx(expected_gradient, rel=1e-7, abs=1e-8 * onp.max(onp.abs(expected_gradient)))


def make_fuselage(nose_radius, tail_radius) -> asb.Fuselage:
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([x, 0, 0.1 * x], radius=radius)
            for x, radius in ((-1, nose_radius), (0, 0.3), (2, 0.3), (4, tail_radius))
        ]
    )


def make_pointed_wing(tip_chord) -> asb.Wing:
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec([0, 0, 0], 1, twist_deg=0, airfoil=NACA2412),
            asb.WingXSec([0.3, 3, 0], tip_chord, twist_deg=0, airfoil=NACA2412),
        ],
    )


def run_all_analyses(**kwargs) -> list:
    airplane = asb.Airplane(s_ref=3, c_ref=1, b_ref=6, **kwargs)
    op_point = asb.OperatingPoint(velocity=40, alpha_deg=3, beta_deg=2, p=0.05)
    analyses: list[Any] = [asb.AeroBuildup(airplane, op_point, model_size="xsmall")]
    if airplane.wings:
        options: dict[str, Any] = {"spanwise_resolution": 3}
        analyses += [
            asb.VortexLatticeMethod(
                airplane, op_point, chordwise_resolution=3, **options
            ),
            asb.LiftingLine(airplane, op_point, model_size="xsmall", **options),
        ]
    return [a.run()[k] for a in analyses for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")]


POINTED_SHAPES = {
    "AeroBuildup of a fuselage": (
        2,
        lambda x: run_all_analyses(fuselages=[make_fuselage(*x)]),
    ),
    "analyses of a wing": (
        1,
        lambda x: run_all_analyses(wings=[make_pointed_wing(*x)]),
    ),
    "geometry of a fuselage": (
        2,
        lambda x: [
            make_fuselage(*x).volume(),
            make_fuselage(*x).area_wetted(),
            make_fuselage(*x).area_projected(),
            make_fuselage(*x).x_centroid_projected(),
            make_fuselage(*x).xsecs[0].equivalent_radius(),
        ],
    ),
    "geometry of a wing": (
        1,
        lambda x: [
            make_pointed_wing(*x).volume(),
            make_pointed_wing(*x).mean_aerodynamic_chord(),
        ],
    ),
}


@pytest.mark.parametrize("name", POINTED_SHAPES)
@pytest.mark.filterwarnings("ignore")
def test_gradients_where_a_shape_ends_in_a_point(name):
    """The derivatives at a radius or a chord of zero are those next to it."""
    n, function = POINTED_SHAPES[name]

    def get_jacobian(value: float):
        x = torch.full((n,), value, dtype=torch.float64, requires_grad=True)
        results = function(list(x))
        rows = [torch.autograd.grad(r, x, retain_graph=True)[0] for r in results]
        return torch.stack(rows).numpy()

    expected = get_jacobian(1e-9)
    assert onp.any(expected != 0, axis=0).all()
    assert get_jacobian(0.0) == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_derivatives_by_a_number_of_a_function_that_holds_a_tensor():
    """
    Without `like`, a tensor in `f` gives the library, as `like` would: not a formula of an `Opti`, nor an error. Of
    several, that of the widest floats, in whatever order `f` uses them.
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    t = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    t32 = torch.tensor(1.3, dtype=torch.float32)
    cases = {
        "gradient_of": lambda like: np.gradient_of(lambda s: np.sin(t * s) * s**3 + t32 * s, 2.0, **like),
        "jacobian_of": lambda like: jacobian_of(lambda s: np.stack([t32 * s[0], t * s[0] ** 2]), onp.array([2.0]), **like),
    }
    for case, derivatives in cases.items():
        got, want = derivatives({}), derivatives({"like": t})
        assert isinstance(got, torch.Tensor), case
        torch.testing.assert_close(got, want, msg=case)
        torch.testing.assert_close(torch.autograd.grad(got.sum(), t)[0], torch.autograd.grad(want.sum(), t)[0])


@pytest.mark.parametrize(
    "case", ["step in chord", "step at a winglet", "pointed tips, drawn tip to tip", "V of two wings"]
)
@pytest.mark.filterwarnings("ignore")
def test_aerobuildup_gradients_at_a_step_in_chord(case):
    """
    A step in chord (two cross-sections at one station, a section without span) has no width, a wing drawn tip to tip
    with both tips pointed has no end chord, and the bridge between the roots of a V drawn as two wings has no width:
    the derivatives of AeroBuildup by the geometry there are finite, and those of CasADi.
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    def run(x):
        if case == "V of two wings":  # x: the tips' y and chord; two fins that meet at their roots
            wings = [
                asb.Wing(xsecs=[asb.WingXSec([0, 0, 0], 0.5, airfoil=NACA2412), asb.WingXSec([0, side * x[0], 1], x[1], airfoil=NACA2412)])
                for side in (1, -1)
            ]
            op_point = asb.OperatingPoint(velocity=50, alpha_deg=4, beta_deg=3)
            aero = asb.AeroBuildup(asb.Airplane(wings=wings, s_ref=1, c_ref=0.5, b_ref=1), op_point).run()
            return np.stack([aero[k] * 1.0 for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
        if case == "pointed tips, drawn tip to tip":  # x: the tips' y and chord
            xsecs = [([0.2, -x[0], 0], x[1]), ([0, 0, 0], 1.0), ([0.2, x[0], 0], x[1])]
        else:
            step = 3 if case == "step at a winglet" else 1
            tip = [0.4, 3, x[0]] if step == 3 else [0.2, x[0], 0]  # A winglet folds up from the step
            xsecs = [([0, 0, 0], 1.0), ([0, step, 0], 1.0), ([0, step, 0], x[1]), (tip, 0.4)]
        wing = asb.Wing(
            symmetric=case != "pointed tips, drawn tip to tip",
            xsecs=[asb.WingXSec(xyz, chord, airfoil=NACA2412) for xyz, chord in xsecs],
        )
        op_point = asb.OperatingPoint(velocity=30, alpha_deg=4, beta_deg=3, p=0.05)
        aero = asb.AeroBuildup(asb.Airplane(wings=[wing], s_ref=3, c_ref=1, b_ref=6), op_point).run()
        return np.stack([aero[k] * 1.0 for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])

    x0 = {"step in chord": [3.0, 0.7], "step at a winglet": [0.5, 0.7], "V of two wings": [0.05, 0.5]}.get(case, [3.0, 0.0])
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.array(x0))
    expected = onp.asarray(np.get_value(jacobian_of(lambda x: run([x[0], x[1]]), x)), dtype=float).reshape(6, 2)
    jacobian = torch.autograd.functional.jacobian(lambda x: run(list(x)), torch.tensor(x0, dtype=torch.float64))
    assert jacobian.numpy() == pytest.approx(expected, rel=1e-10, abs=1e-12)
    assert onp.any(expected != 0, axis=0).all()


@pytest.mark.parametrize(
    "name",
    [
        "AeroBuildup, geometry",
        "AeroBuildup, stability derivatives",
        "LiftingLine, geometry",
        "LiftingLine, airfoil",
        "LiftingLine, stability derivatives",
        "blade_element_momentum",
        "motor_propeller_battery",
        "Trim",
        "flight_dynamics_modes",
        "mission",
        "airplane_response_to_gust",
    ],
)
def test_single_precision(name):
    """Solvers and finite differences inside of an analysis need more digits. Gradients were off by up to 42%."""
    function, x0 = CASES[name]
    results = []
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor(x0, dtype=dtype, requires_grad=True)
        arrays = get_arrays(function(list(x)))
        assert all(array.dtype == dtype for array in arrays if isinstance(array, torch.Tensor))
        arrays = [torch.as_tensor(array) for array in arrays]
        # The sizes of the results differ by orders of magnitude
        total = torch.stack(
            [(torch.abs(array) + 1e-3).log().sum() for array in arrays]
        ).sum()
        (gradient,) = torch.autograd.grad(total, x)
        results.append(onp.array([total.item(), *(gradient.numpy() * x0)]))
    assert results[0] == pytest.approx(results[1], rel=1e-3, abs=1e-3)


def test_second_derivatives_of_solve_and_products(as_captured):
    """
    PyTorch gave wrong derivatives of the derivatives in forward mode: until 2.14 of `torch.linalg.solve()`, as in the
    gradient of a stability derivative (https://github.com/pytorch/pytorch/issues/192540), and in 2.16 still of
    `torch.cumprod()` where a factor is zero (https://github.com/pytorch/pytorch/issues/196701).
    """

    def compute(x):
        a, b = np.stack([np.stack([2 + x[0], x[1] ** 2]), np.stack([x[2] * x[0], 3 - x[1]])]), np.stack([x[2], x[0] * x[1]])
        factors = np.stack([x[0], x[1] - 0.7, x[2], x[0] * x[2], x[1]])  # The second one is zero
        products = [np.prod(factors), np.prod(factors[None], axis=(0, 1)), *np.cumprod(factors)]
        return np.stack([*np.linalg.solve(a, b), *np.linalg.solve(a, b[:, None])[:, 0], *products])

    def compute_by_hand(x):
        a, b, c, d = 2 + x[0], x[1] ** 2, x[2] * x[0], 3 - x[1]
        e, f, det = x[2], x[0] * x[1], a * d - b * c
        solution = [(d * e - b * f) / det, (a * f - c * e) / det]
        products = [x[0]]
        for factor in (x[1] - 0.7, x[2], x[0] * x[2], x[1]):
            products.append(products[-1] * factor)
        return torch.stack([*solution, *solution, products[-1], products[-1], *products])

    x = torch.tensor([0.4, 0.7, 1.3], dtype=torch.float64)
    forward, reverse = torch.func.jacfwd, torch.func.jacrev
    expected = reverse(reverse(compute_by_hand))(x).numpy()
    for outer, inner in [(forward, forward), (reverse, forward), (forward, reverse), (reverse, reverse)]:
        second = outer(inner(compute))
        assert second(x).numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)
        assert as_captured(second, x).numpy() == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        "blade_element_momentum",
        "motor_propeller_battery",
        "Trim",
        "NonlinearLiftingLine, operating point",
        "aeroelastic_analysis",
    ],
)
@pytest.mark.filterwarnings("ignore")
def test_solvers_in_a_graph_away_from_their_reference(name, as_captured):
    """They start at the solution at the reference. Where their steps are not enough, they give NaN, not a wrong number."""
    function, x0 = CASES[name]

    def get_results_and_gradient(x):
        x = x.detach().clone().requires_grad_()
        results = torch.cat([torch.as_tensor(array).reshape(-1) for array in get_arrays(function(list(x)))])
        return results.detach(), torch.autograd.grad((results / (results.detach().abs() + 1)).sum(), x)[0]

    in_graph = np.hold_at(get_results_and_gradient, onp.array(x0, dtype=float))
    signs = onp.array([1, -1] * len(x0))[: len(x0)]
    for change, may_fail in [(0.1, False), (0.5, True), (0.8, True)]:
        x = torch.tensor(onp.array(x0) * (1 + change * signs), dtype=torch.float64)
        results, gradient = as_captured(in_graph, x)
        if may_fail and torch.isnan(results).any():
            continue
        for actual, expected in zip((results, gradient), get_results_and_gradient(x)):
            scale = expected.abs().max().item()
            assert actual.numpy() == pytest.approx(expected.numpy(), rel=1e-6, abs=1e-7 * scale)


def test_solve_ivp_in_a_graph_raises(as_captured):
    """Also where only the rates depend on a tensor: with steps of NaN, SciPy never stopped."""
    k = np.adopt(torch.tensor(2.0, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="CUDA graph"):
        as_captured(lambda: np.solve_ivp(lambda t, y: -k * y, (0.0, 1.0), [1.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
def test_constants_on_a_gpu():
    """Arrays of NumPy in formulas are copied to the card once, so nobody may get these copies to write to, or fake ones."""
    from torch._subclasses import FakeTensorMode

    c, x = onp.array([1.25, 2.5]), np.adopt(torch.tensor([3.0, 4.0], device="cuda"))
    for function in (np.atleast_1d, np.atleast_2d, np.broadcast_arrays):
        function(c, x)[0][...] = 7
        assert (x * c).tolist() == [3.75, 10]
    with FakeTensorMode():
        for constant in (c, c + 1):  # One that is on the card already, and a new one
            np.multiply(torch.empty(2, device="cuda"), constant)
    assert (x * c).tolist() == [3.75, 10] and (x * (c + 1)).tolist() == [6.75, 14]
    with pytest.raises(IndexError):
        x[onp.array([True, False, True])]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
def test_first_cuda_graph_of_a_process():
    """cuSOLVER can't start while a graph is captured, so the call before starts it, also one that solves with numbers."""
    code = """
import torch, aerosandbox as asb, aerosandbox.numpy as np
wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec([0, y, 0], 0.2, airfoil=asb.Airfoil("naca2412")) for y in (0, 1)])
def get_lift(alpha):
    return asb.LiftingLine(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=15, alpha_deg=alpha)).run()["CL"]
get_lift = np.hold_at(get_lift, torch.tensor(3.0, device="cuda"))  # Its solver starts from the solution there
alpha, graph = torch.tensor(3.0, device="cuda"), torch.cuda.CUDAGraph()
get_lift(alpha)
with torch.cuda.graph(graph):
    CL = get_lift(alpha)
alpha += 1
graph.replay()
assert abs(CL.item() - get_lift(alpha).item()) < 1e-5
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_linear_algebra_of_batches_with_several_threads():
    """
    Once `torch.set_num_threads()` has been called, with more than one, PyTorch 2.16 factors a batch of matrices of 150 rows
    or more wrongly on a processor (pytorch/pytorch#142815): solutions, inverses and determinants, and their derivatives in
    each transform, also those of a single matrix, came out wrong by up to 1e28 without an error, or the solve raised.
    """
    code = """
import torch
from torch.func import grad, hessian, jacfwd, jacrev, vmap
import aerosandbox.numpy as np
torch.set_num_threads(4)
g = torch.Generator().manual_seed(0)
n = 200
a = torch.randn(4, n, n, generator=g, dtype=torch.float64) / n**0.5 + 2 * torch.eye(n, dtype=torch.float64)
a = a[:, torch.randperm(n, generator=g)]
b, c = torch.randn(2, 4, n, generator=g, dtype=torch.float64)
def solve(a, b):
    return np.linalg.solve(a, b[..., None])[..., 0]
def of_t(t):
    return a[0] + t[0] * a[1] + t[1] * a[2].T
def energy(t):
    return (solve(of_t(t), b[0]) * c[0]).sum()
def gradient_of_a_batch():
    x = a.clone().requires_grad_()
    return torch.autograd.grad((solve(x, b) * c).sum(), x)[0]
t = torch.tensor([0.1, -0.2], dtype=torch.float64)
ac = a + 1j * torch.randn(4, n, n, generator=g, dtype=torch.float64) / n**0.5
bc = b.to(ac.dtype)
singular = a.clone()
singular[1, :, 0] = 0
ways = [
    lambda: solve(a, b),
    lambda: np.linalg.inv(a),
    lambda: np.linalg.slogdet(a)[1],
    lambda: np.linalg.det(a / 2),
    gradient_of_a_batch,
    lambda: vmap(vmap(solve))(a.reshape(2, 2, n, n), b.reshape(2, 2, n)),
    lambda: vmap(grad(lambda a, b: (solve(a, b) * c[0]).sum()))(a, b),
    lambda: jacrev(lambda b: solve(a[0], b))(b[0]),
    lambda: jacfwd(lambda t: solve(of_t(t), b[0]))(t),
    lambda: hessian(energy)(t),
    lambda: jacrev(jacfwd(jacrev(energy)))(t),
    lambda: vmap(grad(lambda a: np.linalg.slogdet(a)[1]))(a),
    lambda: solve(ac, bc),
    lambda: np.linalg.slogdet(ac)[0],
    lambda: (lambda x: torch.autograd.grad(solve(x, bc).abs().sum(), x)[0])(ac.clone().requires_grad_()),
    lambda: np.linalg.cond(singular, 1),
]
results = [[f() for f in ways] for _ in range(2)]
torch.set_num_threads(1)  # Right
for i, f in enumerate(ways):
    expected = f()
    for result in results:
        assert torch.allclose(result[i], expected, rtol=1e-10, atol=1e-10 * float(expected[torch.isfinite(expected)].abs().max())), i
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
def test_python_ends_well_after_the_gradient_of_a_solution_on_a_gpu():
    """SciPy's factors belong to the thread that made them: from `backward()`'s, they leaked, and the exit code was 120."""
    code = """
import torch, aerosandbox as asb
p = torch.tensor(3.0, device="cuda", requires_grad=True)
opti = asb.Opti()
x = opti.variable(init_guess=0.0)
opti.minimize((x - p) ** 2)
opti.solve(verbose=False)(x).backward()
assert abs(p.grad.item() - 1) < 1e-5
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
@pytest.mark.parametrize(
    "name",
    [
        "AeroBuildup, geometry",
        "VortexLatticeMethod, geometry",
        "LiftingLine, geometry",
        "blade_element_momentum",
        "Trim",
    ],
)
def test_cuda_graphs(name):
    """A replay of a captured graph gives the results and the gradient of a call at the same inputs."""
    function, x0 = CASES[name]

    def get_results_and_gradient(x):
        x = x.detach().clone().requires_grad_()
        results = torch.cat([array.reshape(-1) for array in get_arrays(function(list(x)))])
        return results.detach(), torch.autograd.grad(results.square().sum().sqrt(), x)[0]

    in_graph = np.hold_at(get_results_and_gradient, onp.array(x0, dtype=float))
    x = torch.tensor(x0, dtype=torch.float32, device="cuda")
    in_graph(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = in_graph(x)
    x *= 1.002
    graph.replay()
    for output, expected in zip(outputs, get_results_and_gradient(x)):
        scale = expected.abs().max().item()
        assert output.cpu().numpy() == pytest.approx(expected.cpu().numpy(), rel=1e-3, abs=1e-4 * scale)


def test_single_and_double_precision_together():
    """
    They give double precision, as in NumPy: a wing of single precision with an airfoil of double precision (the default
    dtype) gave an error in a product of matrices.
    """
    naca2412 = asb.KulfanAirfoil("naca2412")
    upper, lower = (torch.as_tensor(w, dtype=torch.float64) for w in (naca2412.upper_weights, naca2412.lower_weights))

    def CD(dtype):
        span = torch.tensor(10.0, dtype=dtype)
        airfoil = asb.KulfanAirfoil(upper_weights=upper, lower_weights=lower, leading_edge_weight=0, TE_thickness=0)
        wing = asb.Wing(symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.1, span / 2, 0], chord=0.6, airfoil=airfoil),
        ])  # fmt: skip
        return asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=30, alpha_deg=4)).run()["CD"]

    mixed = CD(torch.float32)
    assert mixed.dtype == torch.float64
    assert mixed.item() == pytest.approx(CD(torch.float64).item(), rel=1e-5)
    a, b = np.reshape(torch.ones(6, dtype=torch.float32), (2, 3)), np.reshape(torch.ones(3, dtype=torch.float64), (3, 1))
    assert (a @ b).dtype == (b.T @ a.T).dtype == torch.float64


def test_counts_of_numpy_as_shapes_and_axes():
    """A shape or an axis given as a NumPy integer, as NumPy takes it: these raised 'object is not iterable'."""
    x = torch.arange(6.0)
    assert np.reshape(x, onp.int64(6)).shape == (6,)
    assert np.moveaxis(np.reshape(x, (2, 3)), onp.int64(0), onp.int64(1)).shape == (3, 2)
    assert np.broadcast_to(torch.ones(()), onp.int64(3)).shape == (3,)


@pytest.mark.parametrize("i", range(4))
def test_second_derivatives_through_a_solver(i):
    """A propeller's inflow comes from a solver, so its derivatives do, too."""
    function, x0 = CASES["blade_element_momentum"]

    def get_slope(value: float):
        x = [torch.tensor(float(xi), dtype=torch.float64) for xi in x0]
        x[i] = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(function(x)[0], x[i], create_graph=True)
        return slope, x[i]

    slope, x = get_slope(x0[i])
    (second,) = torch.autograd.grad(slope, x)
    h = 1e-4 * x0[i]
    difference = (get_slope(x0[i] + h)[0] - get_slope(x0[i] - h)[0]).item() / (2 * h)
    assert second.item() == pytest.approx(difference, rel=1e-4)


@pytest.mark.parametrize("analysis, runs", [(asb.LiftingLine, 2), (asb.NonlinearLiftingLine, 5)])
def test_stability_derivatives_take_few_runs(analysis, runs, monkeypatch):
    """
    With tensors and their gradient, LiftingLine gets all five stability derivatives from one run on a batch of points,
    and its results from one more. NonlinearLiftingLine runs once for each, and its residual, which runs again for the
    derivatives of derivatives, is that of the vortex strengths alone, without the mesh and its influences (they took 5
    and 15 runs of those).
    """
    original, found = analysis._compute_lifting_line_influences, []

    def counted(self, **kwargs):
        influences = original(self, **kwargs)
        found.append(np.library_of(influences) == "torch")
        return influences

    monkeypatch.setattr(analysis, "_compute_lifting_line_influences", counted)
    function, x0 = CASES[f"{analysis.__name__}, stability derivatives"]
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    torch.autograd.grad(torch.stack([torch.sum(a) for a in function(list(x))]).sum(), x)
    assert sum(found) == runs


@pytest.mark.parametrize("name", ["AeroBuildup", "VortexLatticeMethod", "LiftingLine", "NonlinearLiftingLine"])
def test_stability_derivatives_by_tensors_of_a_field(name):
    """Tensors only in `added_velocity`, a function that holds them: as with a tensor in the operating point, too. (They
    took numbers with derivatives there, which raised.)"""
    results = []
    for velocity in (40.0, torch.tensor(40.0, dtype=torch.float64)):
        x = torch.tensor([3, 1, 0.8, 0.5], dtype=torch.float64, requires_grad=True)
        aero = getattr(asb, name)(
            make_airplane(AIRPLANE), asb.OperatingPoint(velocity=velocity, alpha_deg=3, beta_deg=2), added_velocity=make_gust(x)
        ).run_with_stability_derivatives(p=False, r=False)
        y = torch.stack([aero[key] for key in ("CLa", "Cma", "Cnb", "CLq")])
        results.append(torch.cat([y, torch.autograd.grad(y.sum(), x)[0]]).detach().numpy())
    assert results[0] == pytest.approx(results[1], rel=1e-12, abs=1e-14)


if __name__ == "__main__":
    pytest.main([__file__])
