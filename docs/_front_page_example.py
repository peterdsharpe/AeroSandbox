import aerosandbox as asb
import aerosandbox.numpy as np

opti = asb.Opti()
y = np.linspace(0, 1, 16)  # root to tip [m]
chord = opti.variable(init_guess=0.25 * np.ones(16), lower_bound=0)
alpha = opti.variable(init_guess=5)  # angle of attack [deg]

wing = asb.Wing(symmetric=True, xsecs=[
    asb.WingXSec(xyz_le=[-chord[i] / 4, y[i], 0], chord=chord[i],
                 airfoil=asb.Airfoil("naca0012"))
    for i in range(16)
])
aero = asb.VortexLatticeMethod(
    asb.Airplane(wings=[wing]),
    asb.OperatingPoint(velocity=10, alpha_deg=alpha),
    spanwise_resolution=2, chordwise_resolution=1,
).run()

opti.subject_to([
    wing.area() == 0.5,  # [m²]
    aero["L"] == 10,  # lift [N]
    np.diff(chord) <= 0,  # never wider toward the tip
])
opti.minimize(aero["D"])
sol = opti.solve(verbose=False)  # a few seconds

print(f"Induced drag: {sol(aero['D']):.4f} N")
sol(wing).draw_three_view()
