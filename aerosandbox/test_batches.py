"""
Arrays in, arrays out, by one rule in all of AeroSandbox (Peter, 2026-12-26): the axes of a batch lead and an item's own
axes trail, so a point is `(..., 3)`; batches broadcast as in NumPy; no batch in gives no batch out, and a batch of one
stays `(1,)`; what can't be a batch raises one clear error.

Each row of `ROWS` is a public callable of the API reference, with a sample call whose batched arguments have three
values each. The test calls it with arrays of these values: each batched argument alone as `(3,)`, the first also as
`(1,)` and `(3, 1)`, the first two across as `(3, 1)` and `(2,)`, and as `(3, 1)` and `(3,)` (all pairs too), and all
together as `(3,)`. Each result must have the shape of the batch followed by that of the single call, and equal the
single calls element by element. A row with
`errors` expects, for a batch of those arguments, an error that says why it can't be one. A public callable without a
row needs a reason in `NO_ROW`, so that new functions keep the rule.

A batch given as a pandas Series must work as an array does. A list is one vector [x, y, z] (see
`aerosandbox.common._check_vectors()`), so a batch given as a list may raise an error instead, as in version 4, but never
give a wrong or an empty result (as `0 * [0.5]` is `[]`).

The test checks every row in numbers, lists and pandas, but the `slow` ones, and the rows of `IN_SUITE` also in an
`Opti` and with PyTorch, and those of `IN_SUITE_32` with PyTorch in single precision, which the results and their
derivatives in forward mode must keep, and on a GPU in single precision ("cuda32"), where there is one.
Tensors need derivatives, as for a gradient, so that a formula that passes them through NumPy raises an error. With
tensors, each result that depends on an argument must be a tensor on the arguments' device, with derivatives by each
argument that it depends on.
Run as a script, `python -m aerosandbox.test_batches [names...]`, it checks all rows in numbers, in an `Opti`, with
PyTorch (in double and single precision), with JAX, as lists and as pandas, and prints a table;
`--libraries=cuda32` checks them on a GPU.
"""

import functools
import importlib
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

LIBRARIES = ("numpy", "Opti", "torch", "torch32", "jax")
TENSORS = ("torch", "torch32", "cuda32")  # Of PyTorch; "cuda32" on a GPU, for the rows that take "torch32"
KINDS = ("list", "pandas")  # Batches of numbers in other containers: of the rows that take numbers


@dataclass
class Row:
    """A public callable, with a sample call: `call(**arguments)`, each batched argument one of its three values."""

    name: str
    call: Callable[..., Any]
    batch: dict[str, tuple]
    errors: dict[str, str] = field(default_factory=dict)  # Argument: a part of the error that a batch of it raises
    libraries: tuple[str, ...] = LIBRARIES  # Those that it takes at all
    tolerance: float = 1e-9
    slow: bool = False  # Only in the script, not in the test
    derivatives: bool = True  # Whether results of tensors keep their derivatives (False: it drops them, on purpose)


def get_object(name: str) -> Any:
    """The object of a name in the API reference, such as "library.costs.some_function" or "Atmosphere"."""
    obj, module = asb, "aerosandbox"
    for part in name.split("."):
        module += f".{part}"
        if not hasattr(obj, part):
            importlib.import_module(module)
        obj = getattr(obj, part)
    return obj


def three(sample: Any) -> tuple:
    """Three values of an argument: those given as a tuple, or the sample and two others near it."""
    if isinstance(sample, tuple):
        assert len(sample) == 3
        return sample
    sample = onp.asarray(sample, float)
    if not onp.any(sample):
        return sample, sample + 0.1, sample - 0.1
    return sample, sample * 1.1, sample * 0.8


def row(
    name: str, call: Callable | None = None, *, errors=None, libraries=LIBRARIES, tolerance=1e-9, slow=False,
    derivatives=True, **batch
) -> Row:
    """A row; without `call`, the object of `name` itself, with the batched arguments by name."""
    return Row(
        name,
        call or (lambda **kwargs: get_object(name)(**kwargs)),
        {k: three(v) for k, v in batch.items()},
        errors or {},
        libraries,
        tolerance,
        slow,
        derivatives,
    )


# Objects that the rows share, made once
@functools.cache
def airfoil() -> asb.Airfoil:
    return asb.Airfoil("naca2412")


@functools.cache
def wing() -> asb.Wing:
    return asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, twist_deg=2, airfoil=airfoil(),
                         control_surfaces=[asb.ControlSurface("Flap", deflection_deg=5)]),
            asb.WingXSec(xyz_le=[0.2, 4, 0.3], chord=0.5, airfoil=airfoil()),
        ],
    )


@functools.cache
def fuselage() -> asb.Fuselage:
    return asb.Fuselage(
        name="Fuselage",
        xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(-1, 0.05), (0, 0.4), (3, 0.4), (5, 0.1)]],
    )


@functools.cache
def airplane() -> asb.Airplane:
    return asb.Airplane(wings=[wing()], fuselages=[fuselage()])


@functools.cache
def propeller() -> asb.Propeller:
    return asb.Propeller.from_diameter_and_pitch(diameter=0.254, pitch=0.127)


def op(velocity=20.0, altitude=0.0, alpha_deg=0.0) -> asb.OperatingPoint:
    return asb.OperatingPoint(asb.Atmosphere(altitude=altitude), velocity=velocity, alpha_deg=alpha_deg)


def members(obj: Any, names: str, *calls: tuple) -> dict[str, Any]:
    """The results of an object's methods and properties: those without arguments by name, and `(name, *args)`."""
    out = {}
    for name in names.split():
        member = getattr(obj, name)
        out[name] = member() if callable(member) else member
    for name, *args in calls:
        out[name] = getattr(obj, name)(*args)
    return out


def relative_to_the_loudest(noise: dict[str, Any]) -> dict[str, Any]:
    """
    The results of `RotorNoise`, with the tones' levels as mean squares relative to the loudest tone: in single precision,
    a tone's error is relative to that one (see "tone_SPL" there), so a tone 70 dB below it keeps few digits. (In all
    libraries, so that they compare the same.)
    """
    levels = noise["tone_SPL"]
    return noise | {"tone_SPL": 10 ** ((levels - np.max(levels, axis=-1, keepdims=True)) / 10)}


def section_results(section: Any, names: str, bending_moment: Any) -> dict[str, Any]:
    """
    What a section of a beam has to say: its properties, stresses and failure indices, each the worst of its load cases,
    whose number depends on whether the loads are numbers (one case) or unknowns (two: Peter's ruling of 2026-12-28).
    """
    failure = section.get_failure_indices(bending_moment, 100.0, 10.0)
    return members(section, names, ("get_stresses", bending_moment, 100.0, 10.0)) | {
        "get_failure_indices": {k: np.max(v, axis=-1) if np.ndim(v) else v for k, v in failure.items()}
    }


M = "library.propulsion_electric."
W = "library.weights."
U = "library.aerodynamics.unsteady."
S = "library.power_solar."

ROWS: list[Row] = [
    # Flight conditions
    row("Atmosphere", lambda altitude, temperature_deviation: members(
        asb.Atmosphere(altitude, temperature_deviation=temperature_deviation),
        "pressure temperature density density_altitude speed_of_sound dynamic_viscosity kinematic_viscosity "
        "ratio_of_specific_heats mean_free_path", ("knudsen", 0.1)), altitude=3000.0, temperature_deviation=5.0),
    row("UniformFluid", lambda density, pressure: members(
        asb.UniformFluid(density=density, dynamic_viscosity=1e-3, speed_of_sound=1500, pressure=pressure),
        "pressure density speed_of_sound dynamic_viscosity kinematic_viscosity"), density=1000.0, pressure=2e5),
    row("atmosphere.thermodynamics.gas.PerfectGas", lambda pressure, temperature: members(
        (gas := get_object("atmosphere.thermodynamics.gas.PerfectGas")(pressure=pressure, temperature=temperature)),
        "density speed_of_sound specific_gas_constant ratio_of_specific_heats specific_volume specific_enthalpy "
        "specific_internal_energy", ("specific_enthalpy_change", 300.0, 400.0),
        ("specific_internal_energy_change", 300.0, 400.0)) | {"process": vars(gas.process("isentropic", new_pressure=2e5))},
        pressure=1e5, temperature=300.0),
    *[row(f"atmosphere.thermodynamics.isentropic_flow.{f}", mach=0.8, gamma=1.4) for f in (
        "temperature_over_total_temperature", "pressure_over_total_pressure", "density_over_total_density",
        "area_over_choked_area")],
    row("atmosphere.thermodynamics.choked_flow.mass_flow_rate", mach=0.5, area=0.1, total_pressure=1e5,
        total_temperature=300.0),
    *[row(f"library.aerodynamics.normal_shock_relations.{f}", mach_upstream=2.0, gamma=1.4) for f in (
        "mach_number_after_normal_shock", "density_ratio_across_normal_shock", "temperature_ratio_across_normal_shock",
        "pressure_ratio_across_normal_shock", "total_pressure_ratio_across_normal_shock")],
    # Formulas for one effect
    row("library.aerodynamics.high_lift.Cl_max_airfoil", lambda Re, mach: get_object(
        "library.aerodynamics.high_lift.Cl_max_airfoil")(airfoil(), Re=Re, mach=mach, method="datcom"), Re=1e6, mach=0.2),
    row("library.aerodynamics.high_lift.high_lift_airfoil", lambda deflection_deg, chord_fraction, Re: get_object(
        "library.aerodynamics.high_lift.high_lift_airfoil")(airfoil(), "slotted", deflection_deg=deflection_deg,
        chord_fraction=chord_fraction, Re=Re), deflection_deg=20.0, chord_fraction=0.25, Re=3e6),
    row("library.aerodynamics.high_lift.high_lift_wing", lambda velocity, alpha_deg: get_object(
        "library.aerodynamics.high_lift.high_lift_wing")(wing(), op(velocity, alpha_deg=alpha_deg), {"Flap": "plain"},
        Cl_max_method="datcom"), velocity=30.0, alpha_deg=3.0, slow=True),
    row("library.aerodynamics.inviscid.induced_drag", lift=1000.0, span=10.0, dynamic_pressure=500.0, oswalds_efficiency=0.9),
    row("library.aerodynamics.inviscid.oswalds_efficiency", taper_ratio=0.5, aspect_ratio=8.0, sweep_deg=10.0,
        fuselage_diameter_to_span_ratio=0.1),
    row("library.aerodynamics.inviscid.optimal_taper_ratio", sweep_deg=(0.0, 20.0, -10.0)),
    row("library.aerodynamics.inviscid.CL_over_Cl", aspect_ratio=8.0, mach=0.3, sweep_deg=10.0),
    row("library.aerodynamics.inviscid.induced_drag_ratio_from_ground_effect", h_over_b=0.2),
    row("library.aerodynamics.viscous.Cf_flat_plate", Re_L=1e6),
    row("library.aerodynamics.viscous.Cl_flat_plate", alpha_deg=5.0, Re_c=1e5),
    row("library.aerodynamics.viscous.Cd_cylinder", Re_D=1e5, mach=0.2),
    row("library.aerodynamics.viscous.fuselage_upsweep_drag_area", upsweep_angle_rad=0.1, fuselage_xsec_area_max=1.0),
    row("library.aerodynamics.transonic.mach_crit_Korn", CL=0.5, t_over_c=0.12, sweep_deg=20.0),
    row("library.aerodynamics.transonic.Cd_wave_Korn", Cl=0.5, t_over_c=0.12, mach=0.8, sweep_deg=20.0),
    row("library.aerodynamics.transonic.approximate_CD_wave", mach=0.9, mach_crit=0.7, CD_wave_at_fully_supersonic=0.05),
    row("library.aerodynamics.transonic.sears_haack_drag", radius_max=0.5, length=10.0),
    row("library.aerodynamics.transonic.sears_haack_drag_from_volume", volume=5.0, length=10.0),
    row("library.aerodynamics.transonic.wave_drag_area_from_series", coefficients=onp.array([0.1, 0.02, 0.01])),
    row("library.aerodynamics.components.CDA_control_linkage", Re_l=1e4, linkage_length=0.01),
    row("library.aerodynamics.components.CDA_control_surface_gaps", local_chord=0.5, control_surface_span=2.0,
        local_thickness_over_chord=0.12),
    row("library.aerodynamics.components.CDA_protruding_bolt_or_rivet", diameter=0.005),
    row("library.aerodynamics.components.CDA_perpendicular_sheet_metal_joint", joint_width=1.0,
        sheet_metal_thickness=0.001),
    row(f"{U}airplane_response_to_gust", mass=1000.0, wing_area=15.0, mean_geometric_chord=1.5, CLa=5.0,
        velocity=50.0, gust_velocity=10.0, tolerance=1e-7),
    row(f"{U}calculate_lift_due_to_transverse_gust", lambda plate_velocity, chord: get_object(
        f"{U}calculate_lift_due_to_transverse_gust")(onp.linspace(0, 10, 11), get_object(f"{U}top_hat_gust"),
        plate_velocity, chord=chord), plate_velocity=20.0, chord=1.0),
    row(f"{U}calculate_lift_due_to_pitching_profile", lambda angle_of_attack_deg: get_object(
        f"{U}calculate_lift_due_to_pitching_profile")(onp.linspace(0, 10, 11),
        angle_of_attack_deg=angle_of_attack_deg), angle_of_attack_deg=5.0),
    row(f"{U}pitching_through_transverse_gust", lambda plate_velocity, chord: get_object(
        f"{U}pitching_through_transverse_gust")(onp.linspace(0, 10, 11), get_object(f"{U}sine_squared_gust"),
        plate_velocity, angle_of_attack_deg=get_object(f"{U}gaussian_pitch_deg"), chord=chord),
        plate_velocity=20.0, chord=1.0),
    row(f"{U}added_mass_due_to_pitching", lambda scale: get_object(f"{U}added_mass_due_to_pitching")(
        np.asarray(scale)[..., None] * onp.linspace(0, 10, 11), angle_of_attack_deg=get_object(f"{U}linear_ramp_pitch_deg")), scale=1.0,
        errors={"scale": "one time history"}),
    row(f"{U}calculate_reduced_time", lambda time, chord: get_object(f"{U}calculate_reduced_time")(time, 20.0, chord),
        time=0.5, chord=1.0),
    row(f"{U}calculate_reduced_time", lambda chord: get_object(f"{U}calculate_reduced_time")(
        onp.linspace(0, 1, 5), onp.array([20.0, 21, 23, 22, 20]), chord), chord=1.0),  # A history of the velocity
    row(f"{U}wagners_function", reduced_time=2.0),
    row(f"{U}kussners_function", reduced_time=2.0),
    row(f"{U}indicial_pitch_response", reduced_time=2.0, angle_of_attack_deg=5.0),
    row(f"{U}indicial_gust_response", reduced_time=2.0, gust_velocity=5.0, plate_velocity=20.0),
    *[row(f"{U}{f}", reduced_time=3.0) for f in ("top_hat_gust", "sine_squared_gust", "gaussian_pitch_deg",
                                               "linear_ramp_pitch_deg")],
    row("library.gust_pitch_control.TransverseGustPitchControl", lambda velocity: vars(
        get_object("library.gust_pitch_control.TransverseGustPitchControl")(
            onp.linspace(0, 10, 11), onp.linspace(0, 1, 11), velocity)), velocity=20.0,
        libraries=("numpy",), errors={"velocity": "finds one maneuver"}, slow=True),
    row("aerodynamics.aero_2D.singularities.calculate_induced_velocity_line_singularities",
        lambda x_field, y_field: get_object(
            "aerodynamics.aero_2D.singularities.calculate_induced_velocity_line_singularities")(
            x_field, y_field, onp.array([0.0, 1.0, 2.0]), onp.array([0.0, 0.1, 0.0]), onp.array([1.0, 2.0, 3.0]),
            onp.array([0.5, 0.0, 1.0])), x_field=0.5, y_field=1.0),
    row("aerodynamics.aero_3D.singularities.calculate_induced_velocity_horseshoe", lambda x_field, gamma: get_object(
        "aerodynamics.aero_3D.singularities.calculate_induced_velocity_horseshoe")(
        x_field, 0.5 + 0 * x_field, 0.3 + 0 * x_field, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, gamma), x_field=1.0, gamma=2.0),
    row("aerodynamics.aero_3D.singularities.calculate_induced_velocity_point_source", lambda x_field, sigma: get_object(
        "aerodynamics.aero_3D.singularities.calculate_induced_velocity_point_source")(
        x_field, 1.0, 0.5, 0.0, 0.0, 0.0, sigma), x_field=1.0, sigma=2.0),
    # Airfoils
    row("Airfoil", lambda x_over_c, deflection_deg: members(airfoil(), "", ("local_thickness", x_over_c),
        ("local_camber", x_over_c)) | {"add_control_surface": airfoil().add_control_surface(
            deflection_deg=deflection_deg).coordinates}, x_over_c=0.3, deflection_deg=(0.0, 5.0, 10.0),
        errors={"deflection_deg": "An airfoil is one shape"}),
    row("KulfanAirfoil", lambda x_over_c, TE_thickness: members(asb.KulfanAirfoil(
        lower_weights=-0.1 * onp.ones(8), upper_weights=0.2 * onp.ones(8), TE_thickness=TE_thickness),
        "", ("local_thickness", x_over_c), ("local_camber", x_over_c), ("upper_coordinates", x_over_c),
        ("lower_coordinates", x_over_c), ("slope", x_over_c, "upper"), ("curvature", x_over_c, "lower")),
        x_over_c=onp.array([0.3, 0.6]), TE_thickness=(0.0, 0.01, 0.02),
        errors={"TE_thickness": "An airfoil is one shape"}),
    row("geometry.airfoil.airfoil_families.get_NACA_coordinates", lambda thickness: get_object(
        "geometry.airfoil.airfoil_families.get_NACA_coordinates")(max_camber=0.02, camber_loc=0.4, thickness=thickness,
        n_points_per_side=20), thickness=0.12),
    row("geometry.airfoil.airfoil_families.get_kulfan_coordinates", lambda lower_weights: get_object(
        "geometry.airfoil.airfoil_families.get_kulfan_coordinates")(lower_weights=lower_weights,
        upper_weights=onp.full(8, 0.2), n_points_per_side=20), lower_weights=onp.full(8, -0.1)),
    row("aerodynamics.aero_2D.airfoil_polar_functions.airfoil_coefficients_post_stall", lambda alpha_deg: get_object(
        "aerodynamics.aero_2D.airfoil_polar_functions.airfoil_coefficients_post_stall")(airfoil(),
        alpha_deg=alpha_deg), alpha_deg=30.0),
    # Propulsion and power
    row("BladeElementMomentum", lambda velocity, rpm: asb.BladeElementMomentum(propeller(), op(velocity), rpm).run(),
        velocity=10.0, rpm=6000.0, tolerance=1e-6),
    row("RotorNoise", lambda observer_positions: relative_to_the_loudest(asb.RotorNoise(
        asb.BladeElementMomentum(propeller(), op(0.0), 6000.0), observer_positions, n_harmonics=3).run()),
        observer_positions=onp.array([2.0, 0.0, -1.0]), tolerance=1e-6),
    row("PropellerSlipstream", lambda points: asb.PropellerSlipstream(propeller(), op(10.0),
        asb.BladeElementMomentum(propeller(), op(10.0), 6000.0).run())(points), points=onp.array([0.2, 0.05, 0.0]),
        tolerance=1e-6),
    row(f"{M}motor_propeller_battery_performance", lambda velocity, battery_voltage: get_object(
        f"{M}motor_propeller_battery_performance")(propeller(), op(velocity), battery_voltage=battery_voltage, kv=920,
        resistance=0.12, no_load_current=0.5, throttle=0.8), velocity=5.0, battery_voltage=11.1, tolerance=1e-6,
        slow=True),
    row(f"{M}motor_electric_performance", voltage=10.0, current=5.0),
    row(f"{M}motor_electric_constants", kv_rpm_volt=1000.0, max_torque=0.5),
    row(f"{M}motor_resistance_from_no_load_current", no_load_current=0.5),
    row(f"{M}electric_propeller_propulsion_analysis", lambda total_thrust, velocity: get_object(
        f"{M}electric_propeller_propulsion_analysis")(total_thrust, 2, 0.3, op(velocity), 1000.0, 0.5, 0.1, 0.01, 12.0),
        total_thrust=20.0, velocity=15.0),
    row(f"{M}mass_motor_electric", max_power=500.0),
    row(f"{M}mass_ESC", max_power=500.0),
    row(f"{M}mass_battery_pack", battery_capacity_Wh=100.0),
    row(f"{M}mass_wires", wire_length=2.0, max_current=20.0, allowable_voltage_drop=0.5),
    row("library.propulsion_propeller.propeller_shaft_power_from_thrust", thrust_force=20.0, area_propulsive=0.1,
        airspeed=15.0, rho=1.2),
    row("library.propulsion_propeller.mass_hpa_propeller", diameter=3.0, max_power=400.0),
    row("library.propulsion_propeller.mass_gearbox", power=400.0, rpm_in=3000.0, rpm_out=200.0),
    row("library.propulsion_turbofan.turbofan_performance", lambda velocity, altitude, throttle: get_object(
        "library.propulsion_turbofan.turbofan_performance")(op(velocity, altitude), 117e3, 5.1, throttle),
        velocity=200.0, altitude=10000.0, throttle=0.8),
    row("library.propulsion_turbofan.thrust_turbofan", mass_turbofan=2000.0),
    row("library.propulsion_turbofan.thrust_specific_fuel_consumption_turbofan", mass_turbofan=2000.0, bypass_ratio=5.0),
    row("library.propulsion_turbofan.mass_turbofan", m_dot_core_corrected=20.0, overall_pressure_ratio=30.0,
        bypass_ratio=5.0, diameter_fan=1.5),
    row("library.propulsion_turbofan.m_dot_corrected_over_m_dot", temperature_total_2=300.0, pressure_total_2=1e5),
    row("library.power_turboshaft.turboshaft_performance", lambda velocity, altitude, throttle: get_object(
        "library.power_turboshaft.turboshaft_performance")(op(velocity, altitude), 1e6, throttle),
        velocity=100.0, altitude=3000.0, throttle=0.8),
    row("library.power_turboshaft.power_turboshaft", mass_turboshaft=200.0, overall_pressure_ratio=15.0),
    row("library.power_turboshaft.thermal_efficiency_turboshaft", mass_turboshaft=200.0, overall_pressure_ratio=15.0,
        throttle_setting=0.8),
    row("library.power_turboshaft.overall_pressure_ratio_turboshaft_technology_limit", mass_turboshaft=200.0),
    row("library.power_gas.piston_engine_performance", lambda velocity, altitude, throttle: get_object(
        "library.power_gas.piston_engine_performance")(op(velocity, altitude), 1e5, throttle, critical_altitude=2000.0),
        velocity=60.0, altitude=3000.0, throttle=0.8),
    row("library.power_gas.mass_gas_engine", max_power=1e5),
    row(f"{S}solar_flux", latitude_deg=40.0, day_of_year=100.0, time=43200.0, altitude=1000.0,
        panel_tilt_angle_deg=10.0, tolerance=1e-7),
    row(f"{S}solar_energy_per_day", latitude_deg=40.0, day_of_year=100.0, altitude=1000.0, panel_tilt_angle_deg=10.0,
        tolerance=1e-7),
    row(f"{S}solar_elevation_angle_deg", latitude_deg=40.0, day_of_year=100.0, time=43200.0),
    row(f"{S}solar_azimuth_angle_deg", latitude_deg=40.0, day_of_year=100.0, time=40000.0),
    row(f"{S}length_day", latitude_deg=40.0, day_of_year=100.0),
    row(f"{S}declination_angle_deg", day_of_year=100.0),
    row(f"{S}airmass", solar_elevation_angle_deg=30.0, altitude=1000.0),
    row(f"{S}solar_flux_outside_atmosphere_normal", day_of_year=100.0),
    row(f"{S}mass_MPPT", power=500.0),
    row("library.power_human.power_human", duration=600.0),
    row("library.power_nuclear_rtg.po210_specific_power", days_after_formation=100.0),
    *[row(f"library.propulsion_small_solid_rocket.{f}", oxamide_fraction=0.1) for f in (
        "burn_rate_coefficient", "c_star", "gamma")],
    row("library.propulsion_small_solid_rocket.expansion_ratio_from_pressure", chamber_pressure=2e6, exit_pressure=1e5,
        gamma=1.2, oxamide_fraction=0.1),
    row("library.propulsion_small_solid_rocket.thrust_coefficient", chamber_pressure=2e6, exit_pressure=1e5, gamma=1.2),
    row("library.aeroacoustics.airfoil_self_noise", lambda frequency, velocity: get_object(
        "library.aeroacoustics.airfoil_self_noise")(frequency, velocity, 0.2, 1.0, alpha_deg=3.0,
        displacement_thickness_pressure=1e-3, displacement_thickness_suction=2e-3,
        boundary_layer_thickness_pressure=4e-3, boundary_layer_thickness_suction=6e-3, distance=1.2),
        frequency=1000.0, velocity=30.0),
    row("library.aeroacoustics.naca0012_boundary_layer_thicknesses", lambda reynolds_number, alpha_deg: get_object(
        "library.aeroacoustics.naca0012_boundary_layer_thicknesses")(reynolds_number, alpha_deg=alpha_deg, chord=0.2,
        tripped=True), reynolds_number=5e5, alpha_deg=3.0),
    row("library.aeroacoustics.a_weighting_dB", frequency=1000.0),
    row("library.aeroacoustics.third_octave_band_weights", lambda frequency: get_object(
        "library.aeroacoustics.third_octave_band_weights")(frequency, onp.array([500.0, 1000.0, 2000.0])),
        frequency=900.0),
    row("library.power_battery.BatteryCell", lambda current, state_of_charge: get_object(
        "library.power_battery.LG_M50").performance(current, state_of_charge, 298.15, [0.02],
        ambient_temperature=298.15, thermal_conductance=0.1), current=5.0, state_of_charge=0.5),
    row("library.power_battery.open_circuit_voltage_LG_M50", state_of_charge=0.5),
    # Structures
    row("AeroelasticAnalysis", lambda velocity: asb.AeroelasticAnalysis(
        asb.Airplane(wings=[wing()]), op(velocity, alpha_deg=4.0), EI=1e5, GJ=1e5, axis_x_over_c=0.3).run()
        | {"deformed_airplane": None}, velocity=20.0, tolerance=1e-6),
    row("structures.CantileverBeam", lambda force_per_length, load_factor: vars(asb.structures.CantileverBeam(
        y=onp.linspace(0, 5, 11), EI=1e5, GJ=1e5, force_per_length=force_per_length, mass_per_length=0.5,
        load_factor=load_factor)), force_per_length=onp.linspace(150.0, 50.0, 11), load_factor=2.0),
    *[row(f"structures.{c}", lambda bending_moment, height, c=c: section_results(
        getattr(asb.structures, c)(width=0.1, height=height, cap_thickness=0.003, web_thickness=0.002,
                                   cap_material=asb.structures.laminate(0.6, 0.4, 0.004)),
        "area mass_per_length EI EI_chordwise GJ", bending_moment), bending_moment=500.0, height=0.05)
      for c in ("BoxSection", "IBeamSection")],
    row("structures.TubeSection", lambda bending_moment, diameter: section_results(asb.structures.TubeSection(
        diameter, 1e-3, asb.structures.laminate(0.6, 0.4, 0.004)), "area mass_per_length EI EI_chordwise GJ",
        bending_moment), bending_moment=500.0, diameter=0.05),
    row("structures.SkinSection", lambda bending_moment, chord: section_results(asb.structures.SkinSection(
        airfoil(), chord, 1e-3, asb.structures.laminate(0.6, 0.4, 0.004)), "enclosed_area area mass_per_length EI "
        "EI_chordwise GJ", bending_moment), bending_moment=500.0, chord=0.3),
    row("structures.laminate", lambda fraction_0, allowable_strain: vars(asb.structures.laminate(
        fraction_0, 1 - fraction_0, allowable_strain)), fraction_0=(0.6, 0.5, 0.7), allowable_strain=0.004),
    row("structures.buckling.column_buckling_critical_load", elastic_modulus=7e10, moment_of_inertia=1e-8, length=1.0),
    row("structures.buckling.thin_walled_tube_crippling_buckling_critical_load", elastic_modulus=7e10,
        wall_thickness=1e-3, radius=0.05),
    row("structures.buckling.plate_buckling_critical_load", length=0.5, width=0.2, wall_thickness=1e-3,
        elastic_modulus=7e10),
    # Weights and mass properties
    row("MassProperties", lambda mass, x_cg, Iyy: members(
        asb.MassProperties(mass=mass, x_cg=x_cg, y_cg=0.1, z_cg=-0.2, Ixx=2.0, Iyy=Iyy, Izz=4.0, Ixz=0.1),
        "xyz_cg inertia_tensor inv_inertia_tensor is_point_mass",
        ("get_inertia_tensor_about_point", 0.5, 0.0, 0.1)), mass=10.0, x_cg=0.5, Iyy=3.0),
    row("MassProperties", lambda mass: asb.MassProperties(mass=mass, Ixx=2.0, Iyy=3.0, Izz=4.0).is_physically_possible(),
        mass=10.0, libraries=("numpy",)),  # A check of numbers, with eigenvalues
    row("mass_properties_from_radius_of_gyration", mass=10.0, x_cg=0.5, radius_of_gyration_x=0.3),
    row("mass_properties_of_ellipsoid", mass=10.0, radius_x=1.0, radius_y=0.5, radius_z=0.3),
    row("mass_properties_of_sphere", mass=10.0, radius=0.5),
    row("mass_properties_of_rectangular_prism", mass=10.0, length_x=1.0, length_y=0.5, length_z=0.3),
    row("mass_properties_of_cube", mass=10.0, side_length=0.5),
    row("mass_properties_of_rod", mass=10.0, start=onp.array([0.0, 0.0, 0.0]), end=onp.array([1.0, 0.5, 0.2])),
    row(f"{W}raymer_general_aviation_weights.mass_wing", lambda design_mass_TOGW, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_wing")(wing(), design_mass_TOGW, 5.7, 100.0, op(velocity, 3000.0)),
        design_mass_TOGW=1000.0, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_hstab", lambda design_mass_TOGW, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_hstab")(wing(), design_mass_TOGW, 5.7, op(velocity, 3000.0)),
        design_mass_TOGW=1000.0, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_vstab", lambda design_mass_TOGW, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_vstab")(wing(), design_mass_TOGW, 5.7, op(velocity, 3000.0)),
        design_mass_TOGW=1000.0, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_fuselage", lambda design_mass_TOGW, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_fuselage")(fuselage(), design_mass_TOGW, 5.7, 12.0,
        op(velocity, 3000.0), 4.0), design_mass_TOGW=1000.0, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_main_landing_gear", main_gear_length=0.5, design_mass_TOGW=1000.0),
    row(f"{W}raymer_general_aviation_weights.mass_nose_landing_gear", nose_gear_length=0.5, design_mass_TOGW=1000.0),
    row(f"{W}raymer_general_aviation_weights.mass_engines_installed", lambda mass_per_engine: get_object(
        f"{W}raymer_general_aviation_weights.mass_engines_installed")(2, mass_per_engine), mass_per_engine=100.0),
    row(f"{W}raymer_general_aviation_weights.mass_fuel_system", lambda fuel_volume: get_object(
        f"{W}raymer_general_aviation_weights.mass_fuel_system")(fuel_volume, 2, 1), fuel_volume=0.2),
    row(f"{W}raymer_general_aviation_weights.mass_flight_controls", lambda design_mass_TOGW: get_object(
        f"{W}raymer_general_aviation_weights.mass_flight_controls")(airplane(), design_mass_TOGW, 5.7),
        design_mass_TOGW=1000.0),
    row(f"{W}raymer_general_aviation_weights.mass_hydraulics", lambda fuselage_width, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_hydraulics")(fuselage_width, op(velocity, 3000.0), 1000.0),
        fuselage_width=1.2, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_avionics", mass_uninstalled_avionics=20.0),
    row(f"{W}raymer_general_aviation_weights.mass_electrical", fuel_system_mass=20.0, avionics_mass=30.0),
    row(f"{W}raymer_general_aviation_weights.mass_air_conditioning_and_anti_ice", lambda design_mass_TOGW, velocity: get_object(
        f"{W}raymer_general_aviation_weights.mass_air_conditioning_and_anti_ice")(design_mass_TOGW, 1, 3, 30.0,
        op(velocity, 3000.0)), design_mass_TOGW=1000.0, velocity=60.0),
    row(f"{W}raymer_general_aviation_weights.mass_furnishings", design_mass_TOGW=1000.0),
    row(f"{W}raymer_cargo_transport_weights.mass_wing", lambda design_mass_TOGW, ultimate_load_factor: get_object(
        f"{W}raymer_cargo_transport_weights.mass_wing")(wing(), design_mass_TOGW, ultimate_load_factor),
        design_mass_TOGW=5e4, ultimate_load_factor=3.75),
    row(f"{W}raymer_cargo_transport_weights.mass_hstab", lambda design_mass_TOGW, wing_to_hstab_distance: get_object(
        f"{W}raymer_cargo_transport_weights.mass_hstab")(wing(), design_mass_TOGW, 3.75, wing_to_hstab_distance, 1.0),
        design_mass_TOGW=5e4, wing_to_hstab_distance=15.0),
    row(f"{W}raymer_cargo_transport_weights.mass_vstab", lambda design_mass_TOGW, wing_to_vstab_distance: get_object(
        f"{W}raymer_cargo_transport_weights.mass_vstab")(wing(), design_mass_TOGW, 3.75, wing_to_vstab_distance),
        design_mass_TOGW=5e4, wing_to_vstab_distance=15.0),
    row(f"{W}raymer_cargo_transport_weights.mass_fuselage", lambda design_mass_TOGW, L_over_D: get_object(
        f"{W}raymer_cargo_transport_weights.mass_fuselage")(fuselage(), design_mass_TOGW, 3.75, L_over_D, wing()),
        design_mass_TOGW=5e4, L_over_D=15.0),
    row(f"{W}raymer_cargo_transport_weights.mass_main_landing_gear", main_gear_length=1.5, landing_speed=70.0,
        design_mass_TOGW=5e4),
    row(f"{W}raymer_cargo_transport_weights.mass_nose_landing_gear", nose_gear_length=1.2, design_mass_TOGW=5e4),
    row(f"{W}raymer_cargo_transport_weights.mass_nacelles", lambda nacelle_length, mass_per_engine: get_object(
        f"{W}raymer_cargo_transport_weights.mass_nacelles")(nacelle_length, 1.5, 1.5, 3.75, mass_per_engine, 2),
        nacelle_length=3.0, mass_per_engine=2000.0),
    row(f"{W}raymer_cargo_transport_weights.mass_engine_controls", lambda cockpit_to_engine_length: get_object(
        f"{W}raymer_cargo_transport_weights.mass_engine_controls")(2, cockpit_to_engine_length),
        cockpit_to_engine_length=10.0),
    row(f"{W}raymer_cargo_transport_weights.mass_starter", lambda mass_per_engine: get_object(
        f"{W}raymer_cargo_transport_weights.mass_starter")(2, mass_per_engine), mass_per_engine=2000.0),
    row(f"{W}raymer_cargo_transport_weights.mass_fuel_system", lambda fuel_volume: get_object(
        f"{W}raymer_cargo_transport_weights.mass_fuel_system")(fuel_volume, 3), fuel_volume=10.0),
    row(f"{W}raymer_cargo_transport_weights.mass_flight_controls", lambda aircraft_Iyy: get_object(
        f"{W}raymer_cargo_transport_weights.mass_flight_controls")(airplane(), aircraft_Iyy), aircraft_Iyy=1e6),
    row(f"{W}raymer_cargo_transport_weights.mass_APU", mass_APU_uninstalled=100.0),
    row(f"{W}raymer_cargo_transport_weights.mass_instruments", lambda n_crew: get_object(
        f"{W}raymer_cargo_transport_weights.mass_instruments")(fuselage(), wing(), 2, n_crew), n_crew=2.0),
    row(f"{W}raymer_cargo_transport_weights.mass_hydraulics", lambda scale: get_object(
        f"{W}raymer_cargo_transport_weights.mass_hydraulics")(airplane(), fuselage(), wing()) * scale, scale=1.0),
    row(f"{W}raymer_cargo_transport_weights.mass_electrical", lambda system_electrical_power_rating,
        electrical_routing_distance: get_object(f"{W}raymer_cargo_transport_weights.mass_electrical")(
        system_electrical_power_rating, electrical_routing_distance, 2), system_electrical_power_rating=50.0,
        electrical_routing_distance=20.0),
    row(f"{W}raymer_cargo_transport_weights.mass_avionics", mass_uninstalled_avionics=500.0),
    row(f"{W}raymer_cargo_transport_weights.mass_furnishings", lambda n_crew, mass_cargo: get_object(
        f"{W}raymer_cargo_transport_weights.mass_furnishings")(n_crew, mass_cargo, fuselage()), n_crew=2.0,
        mass_cargo=1000.0),
    row(f"{W}raymer_cargo_transport_weights.mass_air_conditioning", lambda volume_pressurized: get_object(
        f"{W}raymer_cargo_transport_weights.mass_air_conditioning")(2, 100, volume_pressurized, 500.0),
        volume_pressurized=200.0),
    row(f"{W}raymer_cargo_transport_weights.mass_anti_ice", design_mass_TOGW=5e4),
    row(f"{W}raymer_cargo_transport_weights.mass_handling_gear", design_mass_TOGW=5e4),
    row(f"{W}raymer_cargo_transport_weights.mass_military_cargo_handling_system", cargo_floor_area=50.0),
    row(f"{W}torenbeek_weights.mass_wing", lambda design_mass_TOGW, never_exceed_airspeed: get_object(
        f"{W}torenbeek_weights.mass_wing")(wing(), design_mass_TOGW, 3.75, 500.0, never_exceed_airspeed, 60.0),
        design_mass_TOGW=5000.0, never_exceed_airspeed=120.0),
    row(f"{W}torenbeek_weights.mass_wing_simple", lambda design_mass_TOGW, suspended_mass: get_object(
        f"{W}torenbeek_weights.mass_wing_simple")(wing(), design_mass_TOGW, 3.75, suspended_mass),
        design_mass_TOGW=5000.0, suspended_mass=500.0),
    row(f"{W}torenbeek_weights.mass_wing_basic_structure", lambda design_mass_TOGW, never_exceed_airspeed: get_object(
        f"{W}torenbeek_weights.mass_wing_basic_structure")(wing(), design_mass_TOGW, 3.75, 500.0,
        never_exceed_airspeed), design_mass_TOGW=5000.0, never_exceed_airspeed=120.0),
    row(f"{W}torenbeek_weights.mass_wing_high_lift_devices", lambda max_airspeed_for_flaps, flap_deflection_angle_deg:
        get_object(f"{W}torenbeek_weights.mass_wing_high_lift_devices")(wing(), max_airspeed_for_flaps,
        flap_deflection_angle_deg=flap_deflection_angle_deg), max_airspeed_for_flaps=60.0,
        flap_deflection_angle_deg=30.0),
    row(f"{W}torenbeek_weights.mass_wing_spoilers_and_speedbrakes", lambda mass_basic_wing: get_object(
        f"{W}torenbeek_weights.mass_wing_spoilers_and_speedbrakes")(wing(), mass_basic_wing), mass_basic_wing=300.0),
    row(f"{W}torenbeek_weights.mass_fuselage_simple", lambda never_exceed_airspeed, wing_to_tail_distance: get_object(
        f"{W}torenbeek_weights.mass_fuselage_simple")(fuselage(), never_exceed_airspeed, wing_to_tail_distance),
        never_exceed_airspeed=120.0, wing_to_tail_distance=4.0),
    row(f"{W}torenbeek_weights.mass_propeller", lambda propeller_diameter, propeller_power: get_object(
        f"{W}torenbeek_weights.mass_propeller")(propeller_diameter, propeller_power, 3), propeller_diameter=2.0,
        propeller_power=2e5),
    row(f"{W}raymer_miscellaneous.mass_lavatories", n_pax=100.0),
    row(f"{W}nicolai_weights_light_metal_utility.mass_landing_gear", gear_length=0.5, design_mass_TOGW=1000.0,
        ultimate_load_factor=5.7),
    row("library.landing_gear.tire_size", mass_supported_by_each_tire=500.0),
    row("library.mass_structural.mass_wing_spar", span=10.0, mass_supported=100.0),
    row("library.mass_structural.mass_surface_balsa_monokote_cf", chord=0.3, span=2.0),
    row("library.mass_structural.mass_surface_solid", chord=0.3, span=2.0),
    row("library.mass_structural.mass_hpa_wing", lambda span, chord: get_object(
        "library.mass_structural.mass_hpa_wing")(span, chord, 100.0, 40), span=30.0, chord=1.0),
    row("library.mass_structural.mass_hpa_stabilizer", lambda span, chord: get_object(
        "library.mass_structural.mass_hpa_stabilizer")(span, chord, 100.0, 20), span=4.0, chord=0.5),
    row("library.mass_structural.mass_hpa_tail_boom", length_tail_boom=5.0, dynamic_pressure_at_manuever_speed=100.0,
        mean_tail_surface_area=2.0),
    # Missions, rules and costs
    row("library.field_lengths.field_length_analysis_torenbeek", lambda design_mass_TOGW, thrust_at_liftoff: get_object(
        "library.field_lengths.field_length_analysis_torenbeek")(design_mass_TOGW, thrust_at_liftoff, 12.0, 1.8, 20.0,
        1), design_mass_TOGW=2000.0, thrust_at_liftoff=4000.0),
    row("library.field_lengths.field_length_analysis", lambda design_mass_TOGW, thrust_at_liftoff: get_object(
        "library.field_lengths.field_length_analysis")(design_mass_TOGW, thrust_at_liftoff, 12.0, 1.8, 20.0, 2, 30.0),
        design_mass_TOGW=2000.0, thrust_at_liftoff=4000.0),
    row("library.regulations.far_part_23.flight_envelope", mass=1000.0, wing_area=15.0, mean_geometric_chord=1.5,
        CL_max=1.6, CL_min=-1.0, CLa=5.0, V_cruise_EAS=60.0, V_dive_EAS=80.0),
    row("library.regulations.far_part_23.limit_load_factors", design_mass_TOGW=1000.0),
    row("library.regulations.far_part_23.gust_load_factors", mass=1000.0, wing_area=15.0, mean_geometric_chord=1.5,
        CLa=5.0, airspeed_EAS=60.0, gust_velocity_EAS=15.0),
    row("library.regulations.far_part_23.design_gust_velocity", altitude=5000.0),
    row("library.regulations.far_part_25.limit_load_factors", design_mass_TOGW=5e4),
    row("library.winds.wind_speed_world_95", altitude=12000.0, latitude_deg=40.0, day_of_year=100.0),
    row("library.winds.wind_speed_conus_summer_99", altitude=10000.0, latitude_deg=40.0),
    row("library.winds.tropopause_altitude", latitude_deg=40.0, day_of_year=100.0),
    row("library.costs.modified_DAPCA_IV_production_cost_analysis", lambda design_empty_weight, design_maximum_airspeed:
        get_object("library.costs.modified_DAPCA_IV_production_cost_analysis")(design_empty_weight,
        design_maximum_airspeed, 500, 1, 1e5, 2e4, 4), design_empty_weight=1000.0, design_maximum_airspeed=80.0),
    row("library.costs.jet_transport_direct_operating_cost_analysis", lambda mass_takeoff_max, flight_time: get_object(
        "library.costs.jet_transport_direct_operating_cost_analysis")(mass_takeoff_max, 6e4, 4e4, 5e7, 2, 1.2e5, 1e7,
        150, flight_time, 5000.0, 1500.0), mass_takeoff_max=7e4, flight_time=7200.0),
    row("library.costs.electric_aircraft_direct_operating_cost_analysis", lambda production_cost_per_airframe,
        nominal_mission_range: get_object("library.costs.electric_aircraft_direct_operating_cost_analysis")(
        production_cost_per_airframe, 70.0, nominal_mission_range, 3.6e8, 4), production_cost_per_airframe=2e6,
        nominal_mission_range=2e5),
    # Models from data
    row("FittedModel", lambda x: get_object("FittedModel")(model=lambda x, p: p["a"] * x ** p["b"],
        x_data=onp.linspace(1, 10, 20), y_data=2 * onp.linspace(1, 10, 20) ** 1.5, parameter_guesses={"a": 1, "b": 1},
        verbose=False)(x), x=4.0, tolerance=1e-6),
    row("InterpolatedModel", lambda x: asb.InterpolatedModel(onp.linspace(0, 10, 11), onp.sin(onp.linspace(0, 10, 11)))(x),
        x=2.5),
    row("UnstructuredInterpolatedModel", lambda x1, x2: asb.UnstructuredInterpolatedModel(
        x_data={"x1": onp.array([0.0, 5, 0, 5, 2, 3]), "x2": onp.array([0.0, 0, 5, 5, 3, 1])},
        y_data=onp.array([0.0, 1, 2, 3, 1.5, 1.0]))({"x1": x1, "x2": x2}), x1=2.5, x2=1.5),
    row("black_box", lambda x: asb.black_box(lambda x: x**2 + 1, n_in=1)(x), x=2.0, tolerance=1e-6,
        libraries=("numpy", "Opti")),  # Refuses tensors, by design
    row("modeling.splines.cubic_hermite_patch", lambda x: get_object("modeling.splines.cubic_hermite_patch")(
        x, 0.0, 1.0, 0.0, 1.0, 0.5, 0.5), x=0.3),
    row("modeling.splines.linear_hermite_patch", lambda x: get_object("modeling.splines.linear_hermite_patch")(
        x, 0.0, 1.0, 0.0, 1.0), x=0.3),
    row("modeling.splines.cosine_hermite_patch", lambda x: get_object("modeling.splines.cosine_hermite_patch")(
        x, 0.0, 1.0, 0.0, 1.0, 0.5, 0.5), x=0.3),
    row("modeling.splines.quadratic_bezier_patch_from_tangents", t=0.3, x_a=0.0, x_b=1.0, y_a=0.0, y_b=1.0,
        dydx_a=0.5, dydx_b=2.0),
    # Geometry that takes points or numbers
    row("reflect_over_XZ_plane", input_vector=onp.array([1.0, 2.0, 3.0])),
    row("Polygon", lambda x, y: asb.Polygon(airfoil().coordinates).contains_points(x, y), x=0.3, y=0.01,
        libraries=("numpy", "torch", "torch32", "jax")),  # Booleans, of numbers: a clear error for unknowns
    *[row(f"geometry.nosecone_shapes.{f}", x_over_L=0.3) for f in ("haack_series", "karman", "LV_haack", "tangent")],
    row("Wing", lambda points: wing().signed_distance(points), points=onp.array([0.3, 1.0, 0.1])),
    row("Wing", lambda span_fraction: wing().section_at(span_fraction)[0].coordinates, span_fraction=(0.5, 0.3, 0.7),
        errors={"span_fraction": "cuts one section"}, libraries=("numpy",)),  # Numbers only, as for a rib: see its test
    row("Fuselage", lambda points: fuselage().signed_distance(points), points=onp.array([1.0, 0.2, 0.1])),
    row("Airplane", lambda points: airplane().signed_distance(points), points=onp.array([1.0, 0.2, 0.1])),
    row("Propeller", lambda points: propeller().signed_distance(points), points=onp.array([0.0, 0.05, 0.0])),
    row("Box", lambda points: asb.Box([1.0, 0.5, 0.2]).signed_distance(points), points=onp.array([0.3, 0.1, 0.0])),
    row("Cylinder", lambda points: asb.Cylinder(0.2, 1.0).signed_distance(points), points=onp.array([0.3, 0.1, 0.0])),
    row("Ellipsoid", lambda points: asb.Ellipsoid([1.0, 0.5, 0.2]).signed_distance(points),
        points=onp.array([0.3, 0.1, 0.0])),
    row("WingXSec", lambda chord: asb.Wing(xsecs=[asb.WingXSec([0, 0, 0], chord), asb.WingXSec([0, 1, 0], 0.5)]).area(),
        chord=1.0, errors={"chord": "one"}),
    row("FuselageXSec", lambda radius: asb.FuselageXSec(radius=radius).xsec_area(), radius=0.5),
    # aerosandbox.numpy
    *[row(f"numpy.{f}", x=0.3) for f in ("sind", "cosd", "tand", "arcsind", "arccosd", "softplus", "swish", "sigmoid")],
    row("numpy.arctan2d", y=0.3, x=0.5),
    *[row(f"numpy.{f}", lambda a, b, f=f: getattr(np, f)(a, b, softness=0.1), a=1.0, b=1.2)
      for f in ("softmax", "softmin")],
    *[row(f"numpy.{f}", lambda a, b, f=f: getattr(np, f)(a, b, relative_softness=0.1), a=1.0, b=1.2)
      for f in ("softmax_scalefree", "softmin_scalefree")],
    row("numpy.blend", switch=0.3, value_switch_high=2.0, value_switch_low=1.0),
    row("numpy.rotation_matrix_2D", angle=0.3),
    row("numpy.rotation_matrix_3D", angle=0.3, axis=onp.array([0.0, 0.6, 0.8])),
    row("numpy.rotation_matrix_from_euler_angles", roll_angle=0.1, pitch_angle=0.2, yaw_angle=0.3),
    row("numpy.is_valid_rotation_matrix", lambda angle: np.is_valid_rotation_matrix(np.rotation_matrix_2D(angle), 1e-6),
        angle=0.3, libraries=("numpy", "torch", "torch32", "jax")),  # A check of numbers
    row("numpy.gradient_of", lambda x: np.gradient_of(lambda x: x**3, x), x=2.0,
        errors=dict.fromkeys(["x (3,)", "x (3, 1)", "x (2, 1)", "x (0,)"], "must be one number")),
    row("numpy.quad", lambda b: np.quad(lambda x: x**2, 0.0, b)[0], b=2.0),
    row("numpy.solve_ivp", lambda y0: np.solve_ivp(lambda t, y: -y, (0.0, 1.0), y0, t_eval=onp.linspace(0, 1, 3)).y,
        y0=onp.array([1.0]), tolerance=1e-3, errors={"y0": "1-dimensional"}),
    row("numpy.cumulative_trapezoid", y=onp.array([1.0, 2.0, 4.0, 3.0])),
    row("numpy.integrate_discrete_intervals", lambda f: np.integrate_discrete_intervals(f, onp.arange(4.0)),
        f=onp.array([1.0, 2.0, 4.0, 3.0])),
    row("numpy.integrate_discrete_intervals", f=onp.array([1.0, 2.0, 4.0, 3.0]),
        errors={"f": "without `x`"}),  # Without `x`, version 4 integrated the columns
    row("numpy.integrate_discrete_squared_curvature", f=onp.array([1.0, 2.0, 4.0, 3.0, 1.0])),
    row("numpy.finite_difference_coefficients", lambda x0: np.finite_difference_coefficients(
        onp.array([-1.0, 0.0, 1.0]), x0), x0=0.2),
    row("numpy.interpn", lambda xi: np.interpn((onp.array([0.0, 1, 2]), onp.array([0.0, 1])), onp.array([[0.0, 1], [1, 2], [4, 3]]), xi,
        bounds_error=False), xi=onp.array([0.5, 0.3])),
    row("numpy.interpolate_cubic", lambda x: np.interpolate_cubic(x, onp.array([0.0, 1, 2, 3]),
        onp.array([[0.0], [1], [4], [9]]), bc_type=((1, 0.0), (1, 6.0))), x=1.5),
    row("numpy.centered_mod", x1=5.0, x2=3.0),
    row("numpy.linalg.inv_symmetric_3x3", m11=2.0, m22=3.0, m33=4.0, m12=0.1, m23=0.2, m13=0.3),
    *[row(f"numpy.{f}", x=2.0, derivatives=f == "adopt") for f in ("get_value", "stop_derivatives", "adopt")],
    row("numpy.change_precision", x=2.0, libraries=("numpy", "Opti", "torch", "jax")),  # To double precision, by default
    row("numpy.known_value", x=2.0, libraries=("numpy", "torch", "torch32", "jax"),
        derivatives=False),  # None for unknowns, by design
    row("numpy.hold_at", lambda x: np.hold_at(lambda x: x**2, x)(x), x=2.0),
    row("numpy.differentiate_root", lambda c: np.differentiate_root(lambda x: x**2 - c, np.sqrt(np.stop_derivatives(c))),
        c=4.0),
    row("numpy.diff", a=onp.array([1.0, 2.0, 4.0, 3.0])),
    row("numpy.gradient", lambda f: np.gradient(f, 0.5, axis=-1, period=10.0), f=onp.array([1.0, 2.0, 4.0, 3.0])),
    row("numpy.cross", a=onp.array([1.0, 2.0, 3.0]), b=onp.array([0.5, -1.0, 2.0])),
    row("numpy.sort", lambda a: np.sort(a, descending=True), a=onp.array([1.0, 3.0, 2.0])),
]


def mission(mass_final, velocity):
    def drag(op_point, lift):
        qS = op_point.dynamic_pressure() * 20
        return qS * (0.02 + 0.05 * (lift / qS) ** 2)

    flight = asb.Mission(drag=drag, fuel_flow=lambda op_point, thrust: 1e-5 * thrust, altitude=1000.0)
    flight.cruise(distance=5e5, velocity=velocity)
    return flight.run(mass_final=mass_final, points_per_segment=5)


DYNAMICS = {  # A state of each class, and what it has to say
    "DynamicsPointMass1DHorizontal": dict(u_e=20.0),
    "DynamicsPointMass1DVertical": dict(w_e=-2.0),
    "DynamicsPointMass2DCartesian": dict(u_e=20.0, w_e=-1.0, alpha_deg=3.0),
    "DynamicsPointMass2DSpeedGamma": dict(speed=20.0, gamma=0.1, alpha_deg=3.0),
    "DynamicsPointMass3DCartesian": dict(u_e=20.0, v_e=1.0, w_e=-1.0, alpha_deg=3.0, bank=0.2),
    "DynamicsPointMass3DSpeedGammaTrack": dict(speed=20.0, gamma=0.1, track=0.3, alpha_deg=3.0, bank=0.2),
    "DynamicsRigidBody2DBody": dict(u_b=20.0, w_b=1.0, theta=0.1, q=0.05),
    "DynamicsRigidBody3DBodyEuler": dict(u_b=20.0, v_b=1.0, w_b=1.0, phi=0.2, theta=0.1, psi=0.3, p=0.1, q=0.05, r=0.02),
    "DynamicsRigidBody3DBodyQuaternion": dict(u_b=20.0, v_b=1.0, w_b=1.0, q0=0.98, q1=0.1, q2=0.1, q3=0.1, p=0.1),
}
DYNAMICS_MEMBERS = (
    "state control_variables state_derivatives speed gamma track altitude u_e v_e w_e alpha_deg beta_deg phi theta psi "
    "translational_kinetic_energy rotational_kinetic_energy kinetic_energy potential_energy"
)


def dynamics(name, mass, first):
    state = dict(DYNAMICS[name])
    state[next(iter(state))] = first
    dyn = get_object(name)(mass_props=asb.MassProperties(mass=mass, Ixx=1.0, Iyy=2.0, Izz=3.0), **state)
    dyn.add_gravity_force()
    dyn.add_force(Fx=10.0, Fz=-5.0, axes="body" if "RigidBody" in name else "earth")
    if "RigidBody" in name:
        dyn.add_moment(My=1.0, axes="body")
    out = {m: getattr(dyn, m) for m in DYNAMICS_MEMBERS.split() if hasattr(dyn, m)}
    out = {m: v() if callable(v) else v for m, v in out.items()}
    return out | {"convert_axes": dyn.convert_axes(1.0, 2.0, 3.0, "body", "earth"), "op_point": vars(dyn.op_point)}


ROWS += [
    row("Mission", mission, mass_final=1000.0, velocity=60.0, tolerance=1e-6),
    # Deprecated
    *[row(f"library.aerodynamics.viscous.{f}", alpha_deg=3.0, Re_c=1e6) for f in (
        "Cl_2412", "Cd_profile_2412", "Cl_e216", "Cd_profile_e216", "Cl_rae2822", "Cd_profile_rae2822")],
    *[row(f"library.aerodynamics.viscous.{f}", Cl=0.5, mach=0.7) for f in ("Cd_wave_e216", "Cd_wave_rae2822")],
    row(f"{S}peak_sun_hours_per_day_on_horizontal", latitude_deg=40.0, day_of_year=100.0),
    *[row(name, functools.partial(dynamics, name), mass=10.0, first=next(iter(state.values())))
      for name, state in DYNAMICS.items()],
]



@functools.cache
def tailed() -> asb.Airplane:
    """An airplane with a tail, which trims."""
    tail = asb.Airfoil("naca0010")
    return asb.Airplane(
        xyz_ref=[0.3, 0, 0],
        wings=[
            wing(),
            asb.Wing(name="HT", symmetric=True, xsecs=[
                asb.WingXSec([4, 0, 0], 0.6, airfoil=tail, control_surfaces=[asb.ControlSurface("Elevator")]),
                asb.WingXSec([4.1, 1.2, 0], 0.4, airfoil=tail)]),
            asb.Wing(name="VT", xsecs=[asb.WingXSec([4, 0, 0], 0.6, airfoil=tail), asb.WingXSec([4.2, 0, 1], 0.4, airfoil=tail)]),
        ],
    )


def mass_of(mass):
    return asb.MassProperties(mass=mass, x_cg=0.3, Ixx=0.2 * mass, Iyy=0.5 * mass, Izz=0.6 * mass)


def analysis(cls, velocity, alpha_deg, x_ref, **options):
    """The results of an analysis of the airplane with a tail, about a reference point of a batch."""
    return cls(tailed(), op(velocity, alpha_deg=alpha_deg), xyz_ref=[x_ref, 0, 0], **options).run()


ROWS += [
    row("OperatingPoint", lambda velocity, altitude, alpha_deg: members(
        op(velocity, altitude, alpha_deg), "dynamic_pressure total_pressure total_temperature mach "
        "equivalent_airspeed indicated_airspeed energy_altitude compute_rotation_matrix_wind_to_geometry "
        "compute_freestream_velocity_geometry_axes", ("reynolds", 1.0), ("convert_axes", 1.0, 2.0, 3.0, "wind", "geometry")),
        velocity=30.0, altitude=1000.0, alpha_deg=3.0),
    row("AeroBuildup", functools.partial(analysis, asb.AeroBuildup), velocity=30.0, alpha_deg=3.0, x_ref=0.3,
        tolerance=1e-7),
    row("VortexLatticeMethod", functools.partial(analysis, asb.VortexLatticeMethod, spanwise_resolution=3,
        chordwise_resolution=3), velocity=30.0, alpha_deg=3.0, x_ref=0.3, tolerance=1e-7),
    row("LiftingLine", functools.partial(analysis, asb.LiftingLine), velocity=30.0, alpha_deg=3.0, x_ref=0.3,
        tolerance=1e-7),
    row("NonlinearLiftingLine", functools.partial(analysis, asb.NonlinearLiftingLine, spanwise_resolution=2),
        velocity=30.0, alpha_deg=3.0, x_ref=0.3, tolerance=1e-6, libraries=("numpy",), slow=True),
    row("Trim", lambda velocity, mass: (lambda trim: {"alpha_deg": trim.op_point.alpha_deg,
        "static_margin": trim.static_margin})(asb.Trim(tailed(), asb.OperatingPoint(velocity=velocity), mass_of(mass),
        controls=["Elevator"], thrust=0)), velocity=30.0, mass=50.0, tolerance=1e-6),
    row("LinearizedFlight", lambda velocity, mass, sigma_w: (lambda lin: {"A": lin.A, **lin.turbulence_response(
        sigma_w, 100.0)})(asb.Trim(tailed(), asb.OperatingPoint(velocity=velocity), mass_of(mass), controls=["Elevator"],
        thrust=0).linearize()), velocity=30.0, mass=50.0, sigma_w=1.0, tolerance=1e-6),
    row("added_mass", lambda density: asb.added_mass(tailed(), density=density), density=1.225),
    *[row(name, lambda alpha_deg, Re, name=name: get_object(name)("naca2412").get_aero_from_neuralfoil(
        alpha_deg=alpha_deg, Re=Re, model_size="xsmall"), alpha_deg=3.0, Re=1e6, tolerance=1e-7)
      for name in ("Airfoil", "KulfanAirfoil")],
    row("AirfoilInviscid", lambda x_field, alpha_deg: asb.AirfoilInviscid(asb.Airfoil("naca0012").repanel(30),
        asb.OperatingPoint(velocity=1.0, alpha_deg=alpha_deg)).calculate_velocity(x_field, 0.2), x_field=0.4,
        alpha_deg=4.0, libraries=("numpy", "torch")),
    *[row(name, lambda velocity, mass, name=name: get_object(name)(tailed(), op(velocity, alpha_deg=3.0), mass_of(mass),
        asb.AeroBuildup(tailed(), op(velocity, alpha_deg=3.0)).run_with_stability_derivatives()),
        velocity=30.0, mass=50.0, tolerance=1e-7) for name in ("get_modes", "get_linearized_dynamics")],
]
NOT_QUANTITIES = "takes no quantity that could be a batch"
ONE_THING = (
    "an airplane, its parts and their sections are one thing each, on purpose; for many, see the guide "
    "many-airplanes (torch.vmap)"
)
NO_ROW: dict[str, str] = {
    "get_characteristic_polynomials": "keeps its coefficients first, (5, ...), as `np.polyval()` takes them",
    **dict.fromkeys(
        ["review", "design_review.DesignReview"],
        "reviews one design: its findings are a report, not quantities; a batch of states gives each quantity's worst "
        "state and its range, not a result for each",
    ),
    "AVL": "runs another program, with numbers only",
    "XFoil": "runs another program, with numbers only",
    "MSES": "runs another program, with numbers only",
    # One thing each, on purpose
    **dict.fromkeys(
        "Frame On Group Volume Mesh SparBox Extrusion Sweep BRep FormedSheet PropellerXSec Propulsor "
        "geometry.closed_surface.ClosedSurface structures.Material library.airfoils.diamond_airfoil".split(),
        ONE_THING,
    ),
    "ControlSurface": f"{ONE_THING}; its `deflection_limits_deg` are the least and the greatest deflection of the one "
    "surface, which drawings, checks of parts and AVL read as numbers",
    # Not quantities
    **dict.fromkeys(
        "airfoil_names find_airfoils geometry.airfoil.airfoil_families.get_UIUC_coordinates "
        "geometry.airfoil.airfoil_families.get_file_coordinates "
        "geometry.airfoil.airfoil_families.get_coordinates_from_raw_dat library.aeroacoustics.third_octave_band_centers "
        "library.aerodynamics.viscous.Cd_flat_plate_normal library.weights.raymer_miscellaneous.mass_seat "
        "library.regulations.far_part_23.plot_flight_envelope declare_domain load AeroSandboxObject ExplicitAnalysis "
        "ImplicitAnalysis AeroSandboxFutureWarning docs run_tests modeling.surrogate_model.SurrogateModel numpy.length "
        "numpy.is_iterable numpy.assert_equal_shape numpy.is_data_structured numpy.is_number numpy.is_symbolic "
        "numpy.library_of numpy.needs_derivatives numpy.is_casadi_type".split(),
        NOT_QUANTITIES,
    ),
    "geometry.airfoil.airfoil_families.get_kulfan_parameters": "fits one airfoil to its coordinates",
    "structures.tube_spar_bending.TubeSparBendingStructure": "builds and solves its own optimization problem",
    "library.power_battery.LG_M50": "a BatteryCell: see its row",
    **dict.fromkeys(
        "numpy.dot numpy.inner numpy.outer".split(),
        "NumPy's own meaning for arrays, which sums over the axes of a batch, as in NumPy; `np.sum(a * b, axis=-1)` "
        "is a dot product of each",
    ),
    "numpy.trapz": "deprecated: numpy.integrate_discrete_intervals has its row",
    **dict.fromkeys(
        ["numpy.cosspace", "numpy.sinspace"],
        "as NumPy's `linspace()`, whose points go along a new first axis for arrays of `start` and `stop`",
    ),
}
# Whole sections of the reference that are not about quantities
NO_ROW_PREFIXES = {
    "manufacturing.": "drawings, parts and files of one solved airplane",
    "tools.": "plots, text and timers",
    "visualization.": "plots",
    "numpy.typing.": "type hints",
    "Opti": "the optimization itself: its variables are arrays of any shape, and `analyze()` solves for all of its "
    "unknowns at once (see aerosandbox/optimization)",
    "optimization.": "the optimization itself",
    "load_records": "records of solves",
    "atmosphere.atmosphere.": "constants",
    "library.weights.raymer_fudge_factors.": "constants",
    "library.mass_structural.material_": "tables of constants",
    "library.weights.raymer_miscellaneous.mass_passenger": "a constant",
}


def to_library(value: Any, library: str, opti: Any, batched: bool = False) -> Any:
    """A value, as an array of the library; a batch of numbers, as a list or a pandas Series for those kinds."""
    value = onp.asarray(value, float)
    if library == "list" and batched:
        return value.tolist()
    if library == "pandas" and batched:
        import pandas as pd

        return pd.Series(value)
    if library == "Opti":
        return opti.parameter(value)
    if library in TENSORS:
        import torch

        return torch.tensor(value, dtype=torch.float64 if library == "torch" else torch.float32,
                            device="cuda" if library == "cuda32" else "cpu", requires_grad=True)
    if library == "jax":
        return pytest.importorskip("jax.numpy").asarray(value)
    return float(value) if value.ndim == 0 else value


def get_leaves(x: Any, path: str = "", lists: bool = False, tensors: bool = False) -> dict[str, Any]:
    """
    The arrays in a result, by where they are, such as `["CL"]` or `[0].F_g`. With `lists`, a list of numbers is an
    array: a batch given as a list, which an object keeps as it is. With `tensors`, tensors stay as they are.
    """
    if isinstance(x, dict):
        return {k: v for key, value in x.items()
                for k, v in get_leaves(value, f"{path}[{key!r}]", lists, tensors).items()}
    if lists and isinstance(x, list) and x and all(type(v) in (int, float) for v in x):
        return {path: onp.asarray(x, float)}
    if isinstance(x, (list, tuple)):
        return {k: v for i, value in enumerate(x) for k, v in get_leaves(value, f"{path}[{i}]", lists, tensors).items()}
    if isinstance(x, asb.AeroSandboxObject):
        return get_leaves({k: v for k, v in vars(x).items() if not k.startswith("_")}, path, lists, tensors)
    if x is None or isinstance(x, (str, type)) or callable(x) and not hasattr(x, "shape"):
        return {}
    if hasattr(x, "detach"):
        if tensors:
            return {path: x}
        x = x.detach().cpu().numpy()
    x = onp.asarray(x)
    return {} if x.dtype.kind in "OUS" and x.ndim == 0 else {path: x}


def run(
    row_: Row, library: str, arguments: dict[str, Any], batched=(), kept: dict | None = None
) -> dict[str, onp.ndarray]:
    """
    The results of a call, as NumPy arrays by where they are: each argument an array of the library, or a value. `kept`
    gets the arguments ("inputs") and the results as they are ("leaves").
    """
    opti = asb.Opti() if library == "Opti" else None
    inputs = {k: to_library(v, library, opti, k in batched) for k, v in arguments.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = row_.call(**inputs)
        if kept is not None:
            kept.update(inputs=inputs, leaves=get_leaves(result, tensors=True))
        if opti is not None:  # Checked (it must not fail on any problem), and solved if the call added unknowns
            opti.check()
            result = opti.solve(verbose=False)(result) if opti.nx > 0 else opti.value(result)
    return get_leaves(result, lists=library == "list")


def get_cases(names: list[str], quick: bool = False, kinds: bool = False) -> list[tuple[str, dict[str, onp.ndarray]]]:
    """
    The batches to try, by name: for each batched argument, the indices of its values, of the shape of its batch. Quick:
    a batch of one, and two axes, of the first two arguments across (the test; the script tries all), of sizes that
    differ and of equal ones, since a column and a vector of one length are all pairs too, which an `Opti` refuses in
    the user's code. For lists and pandas (`kinds`), batches of one axis: of one, of each argument alone (not quick),
    and of all.
    """
    if not names:
        return []
    first = names[0]
    if kinds:
        every = [("all (3,)" if len(names) > 1 else f"{first} (3,)", {n: onp.arange(3) for n in names})]
        alone = [] if quick or len(names) == 1 else [(f"{n} (3,)", {n: onp.arange(3)}) for n in names]
        return [(f"{first} (1,)", {first: onp.arange(1)}), *alone, *every]
    if quick:
        twos = [{first: onp.arange(2)[:, None]} | ({names[1]: onp.arange(m)} if len(names) > 1 else {}) for m in (3, 2)]
        twos = twos if len(names) > 1 else twos[:1]
        return [(f"{first} (1,)", {first: onp.arange(1)}),
                *[(" and ".join(f"{n} {i.shape}" for n, i in two.items()), two) for two in twos]]  # fmt: skip
    cases = [("()", {})]
    cases += [(f"{n} (3,)", {n: onp.arange(3)}) for n in names]
    cases += [(f"{first} (1,)", {first: onp.arange(1)}), (f"{first} (3, 1)", {first: onp.arange(3)[:, None]})]
    if len(names) > 1:
        cases += [(f"{first} (3, 1), {names[1]} ({m},)", {first: onp.arange(3)[:, None], names[1]: onp.arange(m)})
                  for m in (2, 3)]  # fmt: skip
        cases += [("all (3,)", {n: onp.arange(3) for n in names})]
    return cases + [(f"{first} (0,)", {first: onp.zeros(0, int)})]  # Empty: an empty result, or an error that says so


GUARD = "all pairs of their elements"  # Of the error of `_unsolved._check_shapes()`
SINGLES: dict[tuple, dict[str, onp.ndarray]] = {}  # The results of single calls, by row and indices of the values


def check(row_: Row, library: str, quick: bool = False) -> list[tuple[str, str, str]]:
    """
    Each case of a row in a library: (the case, "ok" or "error" or "wrong", or "raises" for a list, what happened).
    """
    names = list(row_.batch)

    def single(indices: tuple) -> dict[str, onp.ndarray]:
        key = (id(row_), indices)
        if key not in SINGLES:
            SINGLES[key] = run(row_, "numpy", {n: row_.batch[n][i] for n, i in zip(names, indices)})
        return SINGLES[key]

    reference = single((0,) * len(names))
    single_precision = library in ("torch32", "cuda32")
    rtol = 1e-3 if single_precision else row_.tolerance
    results = []
    kinds = library in KINDS
    numbers = [n for n in names if onp.ndim(row_.batch[n][0]) == 0] if kinds else names
    for number, (case, indices) in enumerate(get_cases(numbers, quick, kinds)):
        shape = onp.broadcast_shapes(*[i.shape for i in indices.values()]) if indices else ()
        arguments = {
            n: onp.reshape([row_.batch[n][i] for i in indices[n].ravel()], indices[n].shape + onp.shape(row_.batch[n][0]))
            if n in indices else row_.batch[n][0]
            for n in names
        }
        expected_error = [t for k, t in row_.errors.items() if k in indices or k in case]
        kept = {} if library in TENSORS and row_.derivatives else None
        try:
            got = run(row_, library, arguments, batched=indices, kept=kept)
        except Exception as e:
            message = f"{type(e).__name__}: {' '.join(str(e).split())}"
            status = "ok" if expected_error and any(t in str(e) for t in expected_error) else "error"
            status = "ok" if 0 in shape and "empty" in str(e) else status
            # A call of the array layer is the user's own step: a column and a vector of one length are refused in an
            # `Opti`, as version 4 took them element by element (`_unsolved._check_shapes()`); all else takes them
            status = "ok" if library == "Opti" and row_.name.startswith("numpy.") and GUARD in str(e) else status
            status = "raises" if library == "list" and status == "error" else status
            results.append((case, status, message))
            continue
        problems = []
        for path, want in reference.items():
            if path not in got:
                problems.append(f"{path} missing")
                continue
            have, k = got[path], len(shape)
            # Its batch: that of the arguments that it depends on, or all of the batch
            depends_on = [n for n in names if any(
                not is_close(single(tuple(i if m == n else 0 for m in names)).get(path), want, 1e-12) for i in ((1,) if quick else (1, 2)))]
            depends = [n for n in indices if n in depends_on]
            needed = onp.broadcast_shapes(*[indices[n].shape for n in depends])
            batch = have.shape[: have.ndim - want.ndim]
            padded = (1,) * (k - len(batch)) + batch
            if (
                have.ndim < want.ndim
                or have.shape[have.ndim - want.ndim:] != want.shape
                or len(batch) > k
                or len(batch) < max([indices[n].ndim for n in depends], default=0)
                or not broadcasts(batch, shape)
                or any(d != 1 and padded[j] != d for j, d in enumerate((1,) * (k - len(needed)) + needed))
            ):
                problems.append(f"{path} of shape {have.shape}, not {shape + want.shape}")
                continue
            have = onp.broadcast_to(have, shape + want.shape)
            if single_precision and depends_on and have.dtype.kind == "f" and have.dtype != onp.float32:
                problems.append(f"{path} in {have.dtype}")
            if kept is not None and depends_on and have.dtype.kind == "f":
                problems += tensor_problems(path, kept, depends_on, by_each=number == 0)
            for position in onp.ndindex(*shape):
                one = single(tuple(int(onp.broadcast_to(indices.get(n, onp.zeros((), int)), shape)[position])
                                   for n in names))[path]
                if not is_close(have[position], one, rtol, 1.0 if single_precision else 1e-3):
                    problems.append(f"{path}{list(position)} is {have[position]}, not {one}")
                    break
        if expected_error:
            results.append((case, "error", "no error: " + "; ".join(problems)[:300] if problems else "no error, and right"))
        else:
            results.append((case, "wrong" if problems else "ok", "; ".join(problems)[:400]))
    if library == "torch32":
        results.append(forward_derivatives(row_))
    return results


def tensor_problems(path: str, kept: dict, depends_on: list[str], by_each: bool) -> list[str]:
    """
    What is wrong with a result of tensors that depends on the arguments `depends_on`: it must be a tensor on their
    device, with derivatives (not NumPy, nor a tensor cut off from them); `by_each`: by each of them (it takes longer).
    """
    import torch

    x, inputs = kept["leaves"][path], kept["inputs"]
    device = inputs[depends_on[0]].device
    if not isinstance(x, torch.Tensor):
        return [f"{path} is of type {type(x).__name__}, not a tensor"]
    if x.device != device:
        return [f"{path} is on {x.device}, not {device}"]
    if not x.requires_grad:
        return [f"{path} has no derivatives"]
    if not by_each:
        return []
    gradients = torch.autograd.grad(torch.nan_to_num(x).sum(), [inputs[n] for n in depends_on], allow_unused=True,
                                    retain_graph=True)
    return [f"{path} has no derivatives by {n}" for n, g in zip(depends_on, gradients) if g is None]


def forward_derivatives(row_: Row) -> tuple[str, str, str]:
    """
    The derivatives of a single call by its first batched argument in forward mode, `torch.func.jacfwd()`, in single
    precision: they must keep it. The inputs are AeroSandbox's tensors, `np.adopt(x)`, as the guide "Gradients with
    PyTorch and JAX" says for this mode (PyTorch gives a plain tensor of no axes derivatives in double precision).
    """
    import torch

    names = list(row_.batch)
    arguments = {n: np.adopt(to_library(row_.batch[n][0], "torch32", None)) for n in names}

    def tensors_in(x: Any) -> list:
        if isinstance(x, asb.AeroSandboxObject):
            x = [v for k, v in vars(x).items() if not k.startswith("_")]
        if isinstance(x, dict):
            x = list(x.values())
        if isinstance(x, (list, tuple)):
            return [t for v in x for t in tensors_in(v)]
        return [x] if isinstance(x, torch.Tensor) and x.is_floating_point() else []

    def total(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            leaves = tensors_in(row_.call(**(arguments | {names[0]: x})))
        return torch.stack([torch.nan_to_num(t).sum() for t in leaves]) if leaves else torch.zeros(1)

    try:
        dtype = torch.func.jacfwd(total)(arguments[names[0]]).dtype
    except Exception as e:
        return "jacfwd", "error", f"{type(e).__name__}: {' '.join(str(e).split())}"
    return ("jacfwd", "ok", "") if dtype == torch.float32 else ("jacfwd", "wrong", f"forward derivatives in {dtype}")


def broadcasts(a: tuple, b: tuple) -> bool:
    try:
        return onp.broadcast_shapes(a, b) == b
    except ValueError:
        return False


def is_close(a, b, rtol: float, atol: float = 1e-3) -> bool:
    """Whether two arrays are equal, to `rtol`, or to `rtol * atol` of the largest of `b`."""
    if a is None or b is None:
        return False
    try:
        a, b = onp.asarray(a, float), onp.asarray(b, float)
    except (TypeError, ValueError):
        return False
    scale = 1 + onp.max(onp.abs(b), initial=0)
    return a.shape == b.shape and bool(onp.allclose(a, b, rtol=rtol, atol=rtol * atol * scale, equal_nan=True))


def get_reference_names() -> list[str]:
    sys.path.insert(0, str(Path(__file__).parent.parent / "docs"))
    return importlib.import_module("test_reference").get_shown_names()


def is_excused(name: str) -> bool:
    return name in NO_ROW or any(name.startswith(p) for p in NO_ROW_PREFIXES)


@pytest.mark.skipif(not (Path(__file__).parent.parent / "docs" / "great-docs.yml").exists(), reason="no docs")
def test_every_public_callable_has_a_row():
    rows, shown = {r.name for r in ROWS}, set(get_reference_names())
    missing = [n for n in sorted(shown) if n not in rows and not is_excused(n)]
    assert not missing, (
        f"In {Path(__file__).relative_to(Path(__file__).parent.parent)}, give each of these public callables a row in "
        'ROWS, such as `row("<name>", <argument>=<a sample value>)` (the docstring says how), or a reason in NO_ROW why '
        "it takes no batch: " + ", ".join(missing)
    )
    unknown = [n for n in rows | set(NO_ROW) if n not in shown]
    assert not unknown, unknown


@pytest.mark.parametrize("row_", ROWS, ids=lambda r: r.name)
def test_batches_equal_single_calls(row_):
    if "numpy" not in row_.libraries or row_.slow:
        pytest.skip("slow, or takes no numbers: in the script only")
    failed = [(library, *c) for library in ("numpy", *KINDS) for c in check(row_, library, quick=True)
              if c[1] not in ("ok", "raises")]
    assert not failed, failed


IN_SUITE = (  # Rows that the test also checks in an `Opti` and with PyTorch, one of each kind of repair
    "Atmosphere", "OperatingPoint", "VortexLatticeMethod", "library.aerodynamics.high_lift.high_lift_airfoil",
    f"{U}calculate_lift_due_to_transverse_gust", "KulfanAirfoil", "geometry.airfoil.airfoil_families.get_NACA_coordinates",
    "mass_properties_of_rod", "DynamicsRigidBody3DBodyEuler", "numpy.integrate_discrete_intervals",
    "numpy.finite_difference_coefficients", "numpy.interpolate_cubic", "Trim",
)


IN_SUITE_32 = (  # And in single precision: rows whose results were of double precision, one of each kind of repair
    "library.aerodynamics.high_lift.high_lift_airfoil", "Airfoil", "structures.CantileverBeam", "numpy.quad",
)


@pytest.mark.parametrize("library", ["Opti", "torch", "torch32", "cuda32"])
def test_batches_in_other_libraries(library):  # All rows in one test: PyTorch loads once
    if library in TENSORS:
        torch = pytest.importorskip("torch")
        if library == "cuda32" and not torch.cuda.is_available():
            pytest.skip("No GPU")
    names = {"torch32": IN_SUITE_32, "cuda32": IN_SUITE + IN_SUITE_32}.get(library, IN_SUITE)
    failed = [(r.name, *c) for r in ROWS if r.name in names for c in check(r, library, quick=True) if c[1] != "ok"]
    assert not failed, failed


@pytest.mark.parametrize("name", ["LiftingLine", "VortexLatticeMethod", "AeroBuildup"])
def test_stability_derivatives_of_a_batch_of_tensors(name):
    """
    As for one point at a time: batches of as many points as derivatives and of others, of two axes, of the atmosphere
    and the rates, and with deflections. PyTorch's derivatives come from a batch of points in front of these (see
    `_StabilityDerivatives._get_derivatives()`), which once took the batch's own points.
    """
    torch = pytest.importorskip("torch")
    cls, options = getattr(asb, name), {"VortexLatticeMethod": dict(spanwise_resolution=3, chordwise_resolution=3)}
    t = functools.partial(torch.tensor, dtype=torch.float64)
    two = dict(alpha=True, beta=False, p=False, q=True, r=False)
    cases = [  # The operating point, the elevator's deflection, and which derivatives
        (dict(velocity=t([30.0, 40.0]), alpha_deg=3.0, beta_deg=2.0), 0.0, two),
        (dict(velocity=t([[30.0], [40.0]]), alpha_deg=t([2.0, 4.0]), beta_deg=2.0), 0.0, {}),
        (dict(atmosphere=asb.Atmosphere(altitude=t([0.0, 2000.0])), velocity=30.0, alpha_deg=3.0, q=t([0.0, 0.1])), 0.0,
         dict(alpha=True, beta=True, p=False, q=False, r=False)),
        (dict(velocity=t([25.0, 40.0]), alpha_deg=3.0, beta_deg=2.0, p=0.05), t([0.0, 10.0]), {}),
    ]  # fmt: skip
    for inputs, deflection, flags in cases:

        def run(inputs, deflection):
            airplane = tailed().with_control_deflections(deflections_deg={"Elevator": deflection})
            return cls(airplane, asb.OperatingPoint(**inputs), **options.get(name, {})).run_with_stability_derivatives(
                **flags
            )

        results = run(inputs, deflection)
        shape = np.shape(results["CL"])
        for index in onp.ndindex(shape):

            def at(x):
                if isinstance(x, asb.Atmosphere):
                    return asb.Atmosphere(altitude=at(x.altitude))
                return torch.broadcast_to(x, shape)[index] if isinstance(x, torch.Tensor) else x

            expected = run({k: at(v) for k, v in inputs.items()}, at(deflection))
            for key in ("CL", "CLa", "Cma", "CYb", "Cnb", "Clp", "Cmq", "Cnr", "x_np"):
                if key in expected:
                    assert float(results[key][index]) == pytest.approx(float(expected[key]), rel=1e-9, abs=1e-12), (
                        inputs, flags, index, key)


def table(names: list[str], libraries: tuple[str, ...] = LIBRARIES) -> str:
    lines = ["| Callable | Library | Status | Cases that fail |", "|---|---|---|---|"]
    for row_ in ROWS:
        if names and not any(row_.name.startswith(n) for n in names):
            continue
        for library in libraries:
            if library not in row_.libraries and not (library in KINDS and "numpy" in row_.libraries) and not (
                library == "cuda32" and "torch32" in row_.libraries
            ):
                continue
            start = time.perf_counter()
            try:
                results = check(row_, library)
            except Exception as e:
                results = [("sample call", "error", f"{type(e).__name__}: {' '.join(str(e).split())[:300]}")]
            bad = [r for r in results if r[1] != "ok"]
            status = next((s for s in ("wrong", "error", "raises") if any(r[1] == s for r in bad)), "works")
            detail = "; ".join(f"{c}: {m}" for c, _, m in bad)[:600].replace("|", "/")
            lines.append(f"| {row_.name} | {library} | {status} | {detail} ({time.perf_counter() - start:.1f} s) |")
            print(lines[-1], flush=True)
    return "\n".join(lines)


if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)
    arguments = sys.argv[1:]
    output, libraries = None, LIBRARIES + KINDS
    while arguments and arguments[0].startswith("--"):
        key, _, value = arguments.pop(0).partition("=")
        if key == "--out":
            output = Path(value)
        elif key == "--libraries":
            libraries = tuple(value.split(","))
    text = table(arguments, libraries)
    if output:
        output.write_text(text + "\n")
