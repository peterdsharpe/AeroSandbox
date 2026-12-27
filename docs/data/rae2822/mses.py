import aerosandbox as asb
import aerosandbox.numpy as np
import json
import pandas as pd
from pathlib import Path

airfoil = asb.Airfoil("rae2822")
Re = 6.5e6
alpha = 1

machs = np.concatenate(
    [
        np.arange(0.1, 0.5, 0.05),
        np.arange(0.5, 0.6, 0.01),
        np.arange(0.6, 0.8, 0.003),
    ]
)

ms = asb.MSES(
    airfoil=airfoil,
    behavior_after_unconverged_run="reinitialize",
    mset_n=280,
    mset_io=40,
    verbosity=1,
)
mses = ms.run(
    alpha_deg=alpha,
    Re=Re,
    mach=machs,
)

# One line of JSON per converged run, as `mses.csv` has them, with the angle of attack as `alpha`
runs = pd.DataFrame(mses).rename(columns={"alpha_deg": "alpha"})
with open(Path(__file__).with_name("mses.csv"), "w") as f:
    for run in runs.to_dict("records"):
        f.write(json.dumps(run) + "\n")
