# Airfoil Self-Noise

`airfoil_self_noise.dat`: the UCI Machine Learning Repository's "Airfoil Self-Noise" dataset (T. Brooks, D. Pope and
M. Marcolini, 1989), doi:[10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data are unchanged; three comment lines with this credit
are added at the top.

These are the measured 1/3-octave spectra of the tripped NACA 0012 models of NASA RP-1218 (figs. 11 to 43): 106
spectra, 1,503 bands. Columns:

1. Frequency [Hz]
2. Angle of attack [deg]: RP-1218's effective angle alpha*, corrected for the open jet of the wind tunnel
3. Chord [m]
4. Free-stream velocity [m/s]
5. Suction-side displacement thickness [m]: RP-1218's correlation for tripped boundary layers (eqs. 3 and 12), exactly
6. Scaled sound pressure level [dB]: SPL_1/3 - 10 log10(delta*_s M^5 L / r_e^2), with the span L = 0.4572 m, the
   observer at r_e = 1.22 m and the speed of sound 340.46 m/s

`studies/AirfoilSelfNoise/uci_validation.py` compares `aerosandbox.library.aeroacoustics.airfoil_self_noise()` with them.
