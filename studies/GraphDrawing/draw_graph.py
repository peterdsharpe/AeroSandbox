import aerosandbox as asb
import aerosandbox.numpy as np

CL_multipoint_targets = np.array([0.8, 1.0, 1.2, 1.4, 1.5, 1.6])
CL_multipoint_weights = np.array([5, 6, 7, 8, 9, 10])

Re = 500e3 * (CL_multipoint_targets / 1.25) ** -0.5
mach = 0.03

initial_guess_airfoil = asb.KulfanAirfoil("naca0012")
initial_guess_airfoil.name = "Initial Guess (NACA0012)"

### Create CasADi symbolic variables for graph visualization
# This study specifically uses CasADi's low-level symbolic framework
# to visualize computational graphs - inherently backend-specific.
import casadi as cas

optimized_airfoil = asb.KulfanAirfoil(
    name="Optimized",
    lower_weights=cas.MX.sym("lower_weights", 8, 1),
    upper_weights=cas.MX.sym("upper_weights", 8, 1),
    leading_edge_weight=cas.MX.sym("leading_edge_weight", 1, 1),
    TE_thickness=cas.MX.sym("TE_thickness", 1, 1),
)

alpha = cas.MX.sym("alpha", 1, 1)

aero = optimized_airfoil.get_aero_from_neuralfoil(
    alpha_deg=alpha,
    Re=Re,
    mach=mach,
    # model_size="xsmall",
    model_size="xlarge",
)


# dotdraw(cas.cse(aero["CL"]))

# optimized_airfoil = sol(optimized_airfoil)
# aero = sol(aero)
