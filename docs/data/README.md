# Data for the documentation

The pages load these files from GitHub, so that copied code works anywhere:

```python
"https://raw.githubusercontent.com/peterdsharpe/AeroSandbox/HEAD/docs/data/gps_flight_data.csv"
```

So a file must be on `main` before a page can use it, and its name must not change.

- `gps_flight_data.csv`: position and speed, once per second, from a phone in the cabin of an airliner that landed in Boston. Recorded by Peter Sharpe with the app [phyphox](https://phyphox.org).
- `drela_opt6_90_dof.dat`: the airfoil "optimized at 6 points with 90 degrees of freedom" from a figure in Mark Drela's paper [Pros & Cons of Airfoil Optimization](https://web.mit.edu/drela/Public/papers/Pros_Cons_Airfoil_Optimization.pdf) (1998), digitized by Peter Sharpe. The program was LINDOP.
- `rae2822/`: lift and drag of the RAE 2822 airfoil over the Mach number, at an angle of attack of 1° and a Reynolds number of 6.5 million. One JSON object per line. All by Peter Sharpe, 2023:
  - `xfoil6.csv`: XFoil 6.99.
  - `mses.csv`: MSES (Euler equations and a boundary layer), with `mses.py`.
  - `su2.csv`: SU2 (Reynolds-averaged Navier-Stokes equations, Spalart-Allmaras turbulence model), with the settings in `su2.cfg`. A mesh by PyAero, with a wall distance y+ of about 1 and 300 points around the airfoil. No mesh study was done. At medium Mach numbers, its drag is higher than that of the others, probably by an error of these runs; [other users of SU2 report this, too](https://www.cfd-online.com/Forums/su2/167046-high-drag-airfoil-compared-xfoil-wind-tunnel-data.html).
- `optimizer_speed.csv`: computing times of AeroSandbox, SciPy, GPkit and OpenMDAO on the same problems, measured by `optimizer_speed.py` in December 2026.
