"""
BPM's airfoil self-noise model as published, piecewise: NASA RP-1218 (Brooks, Pope and Marcolini, 1989), eqs. 2 to 16,
24 to 60, 70 to 82, B1 and B2, in plain NumPy (tip-vortex noise, eqs. 61 to 65, has no pieces).

This is the reference for the smooth forms of `aerosandbox.library.aeroacoustics`: `smooth_forms.py` sets their widths
against it, and the tests and `uci_validation.py` compare with it. Where RP-1218's text and its Fortran listing
(appendix D) differ, this follows the text: the suction side's shape A peaks at the mean of St1 and St2 (eq. 26), the
pressure- and suction-side terms vanish past stall (eqs. 28, 29), and the tripped boundary layer thickness has the
constant 1.892 (eq. 2). For bluntness noise it follows the listing: mu = 0.1211 below h / delta*_avg = 0.25 (eq. 78's
0.1221 is a typo: 0.1211 makes it continuous), and G5 is capped at 0 and at its value for h / delta*_avg = 0.25, as for
RP-1218's figs. 98 and 99. Angles of attack are positive, as RP-1218 has them.
"""

import numpy as np

log10 = np.log10


def piecewise(x, breaks, pieces):
    """pieces[i] on breaks[i - 1] < x <= breaks[i]."""
    x = np.asarray(x, dtype=float)
    conditions = [x <= b for b in breaks] + [np.ones_like(x, dtype=bool)]
    with np.errstate(invalid="ignore"):
        return np.select(conditions, [np.broadcast_to(p(x), x.shape) for p in pieces])


def A_min(a):
    a = np.abs(a)
    return piecewise(
        a,
        [0.204, 0.244],
        [
            lambda a: np.sqrt(67.552 - 886.788 * a**2) - 8.219,
            lambda a: -32.665 * a + 3.981,
            lambda a: -142.795 * a**3 + 103.656 * a**2 - 57.757 * a + 6.006,
        ],
    )


def A_max(a):
    a = np.abs(a)
    return piecewise(
        a,
        [0.13, 0.321],
        [
            lambda a: np.sqrt(67.552 - 886.788 * a**2) - 8.219,
            lambda a: -15.901 * a + 1.098,
            lambda a: -4.669 * a**3 + 3.491 * a**2 - 16.699 * a + 1.149,
        ],
    )


def B_min(b):
    b = np.abs(b)
    return piecewise(
        b,
        [0.13, 0.145],
        [
            lambda b: np.sqrt(16.888 - 886.788 * b**2) - 4.109,
            lambda b: -83.607 * b + 8.138,
            lambda b: -817.810 * b**3 + 355.210 * b**2 - 135.024 * b + 10.619,
        ],
    )


def B_max(b):
    b = np.abs(b)
    return piecewise(
        b,
        [0.10, 0.187],
        [
            lambda b: np.sqrt(16.888 - 886.788 * b**2) - 4.109,
            lambda b: -31.330 * b + 1.854,
            lambda b: -80.541 * b**3 + 44.174 * b**2 - 39.381 * b + 2.344,
        ],
    )


def a0(Rc):
    return piecewise(
        Rc,
        [9.52e4, 8.57e5],
        [
            lambda R: 0.57 + 0 * R,
            lambda R: -9.57e-13 * (R - 8.57e5) ** 2 + 1.13,
            lambda R: 1.13 + 0 * R,
        ],
    )


def b0(Rc):
    return piecewise(
        Rc,
        [9.52e4, 8.57e5],
        [
            lambda R: 0.30 + 0 * R,
            lambda R: -4.48e-13 * (R - 8.57e5) ** 2 + 0.56,
            lambda R: 0.56 + 0 * R,
        ],
    )


def A(a, Rc):
    a_0 = a0(Rc)
    ratio = (-20 - A_min(a_0)) / (A_max(a_0) - A_min(a_0))
    return A_min(a) + ratio * (A_max(a) - A_min(a))


def B(b, Rc):
    b_0 = b0(Rc)
    ratio = (-20 - B_min(b_0)) / (B_max(b_0) - B_min(b_0))
    return B_min(b) + ratio * (B_max(b) - B_min(b))


def K1(Rc):
    return piecewise(
        Rc,
        [2.47e5, 8.0e5],
        [
            lambda R: -4.31 * log10(R) + 156.3,
            lambda R: -9.0 * log10(R) + 181.6,
            lambda R: 128.5 + 0 * R,
        ],
    )


def delta_K1(alpha, R_delta_star_p):
    return alpha * piecewise(
        R_delta_star_p, [5000], [lambda R: 1.43 * log10(R) - 5.29, lambda R: 0 * R]
    )


def St2_over_St1(alpha):
    return piecewise(
        alpha,
        [1.33, 12.5],
        [
            lambda a: 1 + 0 * a,
            lambda a: 10 ** (0.0054 * (a - 1.33) ** 2),
            lambda a: 4.72 + 0 * a,
        ],
    )


def K2_minus_K1(alpha, M):
    gamma = 27.094 * M + 3.31
    gamma0 = 23.43 * M + 4.651
    beta = 72.65 * M + 10.74
    beta0 = -34.19 * M - 13.82
    with np.errstate(invalid="ignore"):
        ellipse = np.sqrt(beta**2 - (beta / gamma) ** 2 * (alpha - gamma0) ** 2) + beta0
    return np.where(
        alpha < gamma0 - gamma,
        -1000.0,
        np.where(alpha <= gamma0 + gamma, ellipse, -12.0),
    )


def alpha0(M):
    return np.minimum(23.43 * M + 4.651, 12.5)


def St1_prime(Rc):
    return piecewise(
        Rc,
        [1.3e5, 4.0e5],
        [
            lambda R: 0.18 + 0 * R,
            lambda R: 0.001756 * R**0.3931,
            lambda R: 0.28 + 0 * R,
        ],
    )


def Rc0(alpha):
    return piecewise(
        alpha,
        [3.0],
        [lambda a: 10 ** (0.215 * a + 4.978), lambda a: 10 ** (0.120 * a + 5.263)],
    )


def G1(e):
    return piecewise(
        e,
        [0.5974, 0.8545, 1.17, 1.674],
        [
            lambda e: 39.8 * log10(e) - 11.12,
            lambda e: 98.409 * log10(e) + 2.0,
            lambda e: -5.076 + np.sqrt(2.484 - 506.25 * log10(e) ** 2),
            lambda e: -98.409 * log10(e) + 2.0,
            lambda e: -39.8 * log10(e) - 11.12,
        ],
    )


def G2(d):
    return piecewise(
        d,
        [0.3237, 0.5689, 1.7579, 3.0889],
        [
            lambda d: 77.852 * log10(d) + 15.328,
            lambda d: 65.188 * log10(d) + 9.125,
            lambda d: -114.052 * log10(d) ** 2,
            lambda d: -65.188 * log10(d) + 9.125,
            lambda d: -77.852 * log10(d) + 15.328,
        ],
    )


def St3_peak(hd, psi):
    """Eq. 72, of hd = h / delta*_avg."""
    hd = np.asarray(hd, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(
            hd < 0.2,
            0.1 * hd + 0.095 - 0.00243 * psi,
            (0.212 - 0.0045 * psi) / (1 + 0.235 / hd - 0.0132 / hd**2),
        )


def G4(hd, psi):
    return np.where(hd <= 5, 17.5 * log10(hd) + 157.5, 169.7) - 1.114 * psi


def mu(hd):
    return piecewise(
        hd,
        [0.25, 0.62, 1.15],
        [
            lambda h: 0.1211 + 0 * h,
            lambda h: -0.2175 * h + 0.1755,
            lambda h: -0.0308 * h + 0.0596,
            lambda h: 0.0242 + 0 * h,
        ],
    )


def m(hd):
    return piecewise(
        hd,
        [0.02, 0.5, 0.62, 1.15, 1.2],
        [
            lambda h: 0 * h,
            lambda h: 68.724 * h - 1.35,
            lambda h: 308.475 * h - 121.23,
            lambda h: 224.811 * h - 69.35,
            lambda h: 1583.28 * h - 1631.59,
            lambda h: 268.344 + 0 * h,
        ],
    )


def G5_shape(eta, m, mu):
    """Eqs. 76, 80 and 81, for given m and mu."""
    eta0 = -np.sqrt(m**2 * mu**4 / (6.25 + m**2 * mu**2))
    k = 2.5 * np.sqrt(1 - (eta0 / mu) ** 2) - 2.5 - m * eta0
    with np.errstate(invalid="ignore"):
        return np.where(
            eta < eta0,
            m * eta + k,
            np.where(
                eta < 0,
                2.5 * np.sqrt(1 - (eta / mu) ** 2) - 2.5,
                np.where(
                    eta < 0.03616,
                    np.sqrt(1.5625 - 1194.99 * eta**2) - 1.25,
                    -155.543 * eta + 4.375,
                ),
            ),
        )


def G5(eta, hd, psi):
    """Eqs. 75 and 82, with the caps of the listing."""
    hd_psi0 = 6.724 * hd**2 - 4.019 * hd + 1.107
    G5_psi0 = G5_shape(eta, m(hd_psi0), mu(hd_psi0))
    G5 = G5_psi0 + 0.0714 * psi * (G5_shape(eta, m(hd), mu(hd)) - G5_psi0)
    return np.minimum(
        np.minimum(G5, 0), G5_shape(eta, m(0.25), mu(0.25))
    )  # The listing's caps


def directivity_high(M, theta_deg, phi_deg):
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return (
        2
        * np.sin(theta / 2) ** 2
        * np.sin(phi) ** 2
        / ((1 + M * np.cos(theta)) * (1 + 0.2 * M * np.cos(theta)) ** 2)
    )


def directivity_low(M, theta_deg, phi_deg):
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return (np.sin(theta) * np.sin(phi)) ** 2 / (1 + M * np.cos(theta)) ** 4


def boundary_layer_thicknesses(Rc, alpha, chord, tripped):
    """Eqs. 2 to 16: (delta*_p, delta*_s, delta_p, delta_s) [m]."""
    x = log10(Rc)
    if tripped:
        delta0 = 10 ** (1.892 - 0.9045 * x + 0.0596 * x**2)
        delta_star0 = piecewise(
            Rc,
            [0.3e6],
            [
                lambda R: 0.0601 * R**-0.114,
                lambda R: 10 ** (3.411 - 1.5397 * log10(R) + 0.1059 * log10(R) ** 2),
            ],
        )
        delta_suction = piecewise(
            alpha,
            [5.0, 12.5],
            [
                lambda a: 10 ** (0.0311 * a),
                lambda a: 0.3468 * 10 ** (0.1231 * a),
                lambda a: 5.718 * 10 ** (0.0258 * a),
            ],
        )
        suction = piecewise(
            alpha,
            [5.0, 12.5],
            [
                lambda a: 10 ** (0.0679 * a),
                lambda a: 0.381 * 10 ** (0.1516 * a),
                lambda a: 14.296 * 10 ** (0.0258 * a),
            ],
        )
    else:
        delta0 = 10 ** (1.6569 - 0.9045 * x + 0.0596 * x**2)
        delta_star0 = 10 ** (3.0187 - 1.5397 * x + 0.1059 * x**2)
        delta_suction = piecewise(
            alpha,
            [7.5, 12.5],
            [
                lambda a: 10 ** (0.03114 * a),
                lambda a: 0.0303 * 10 ** (0.2336 * a),
                lambda a: 12 * 10 ** (0.0258 * a),
            ],
        )
        suction = piecewise(
            alpha,
            [7.5, 12.5],
            [
                lambda a: 10 ** (0.0679 * a),
                lambda a: 0.0162 * 10 ** (0.3066 * a),
                lambda a: 52.42 * 10 ** (0.0258 * a),
            ],
        )
    return (
        chord * delta_star0 * 10 ** (-0.0432 * alpha + 0.00113 * alpha**2),
        chord * delta_star0 * suction,
        chord * delta0 * 10 ** (-0.04175 * alpha + 0.00106 * alpha**2),
        chord * delta0 * delta_suction,
    )


def airfoil_self_noise(
    f,
    U,
    chord,
    span,
    alpha,
    delta_star_p,
    delta_star_s,
    delta_p,
    r,
    theta_deg=90.0,
    phi_deg=90.0,
    tripped=True,
    h=None,
    psi=None,
    c0=340.46,
    nu=1.4529e-5,
):
    """Eqs. 24 to 60 and 70 to 82: 1/3-octave band levels [dB] by mechanism, as `aeroacoustics.airfoil_self_noise()` gives them."""
    M = U / c0
    Rc = U * chord / nu
    Dh = directivity_high(M, theta_deg, phi_deg)
    Dl = directivity_low(M, theta_deg, phi_deg)
    St_p = f * delta_star_p / U
    St_s = f * delta_star_s / U
    St1 = 0.02 * M**-0.6
    St2 = St1 * St2_over_St1(alpha)
    St1_mean = (St1 + St2) / 2
    k1 = K1(Rc)
    k2 = k1 + K2_minus_K1(alpha, M)
    with np.errstate(divide="ignore"):
        scale_p = 10 * log10(delta_star_p * M**5 * span * Dh / r**2)
        scale_s = 10 * log10(delta_star_s * M**5 * span * Dh / r**2)
        scale_s_low = 10 * log10(delta_star_s * M**5 * span * Dl / r**2)
    stalled = alpha >= alpha0(M)
    out = {
        "pressure_side": np.where(
            stalled,
            -np.inf,
            scale_p
            + A(log10(St_p / St1), Rc)
            + k1
            - 3
            + delta_K1(alpha, U * delta_star_p / nu),
        ),
        "suction_side": np.where(
            stalled, -np.inf, scale_s + A(log10(St_s / St1_mean), Rc) + k1 - 3
        ),
        "separation": np.where(
            stalled,
            scale_s_low + A(log10(St_s / St2), 3 * Rc) + k2,
            scale_s + B(log10(St_s / St2), Rc) + k2,
        ),
    }
    if not tripped:
        St_peak = St1_prime(Rc) * 10 ** (-0.04 * alpha)
        out["laminar_vortex_shedding"] = (
            10 * log10(delta_p * M**5 * span * Dh / r**2)
            + G1(f * delta_p / U / St_peak)
            + G2(Rc / Rc0(alpha))
            + 171.04
            - 3.03 * alpha
        )
    if h is not None:
        hd = 2 * h / (delta_star_p + delta_star_s)
        out["bluntness"] = (
            10 * log10(h * M**5.5 * span * Dh / r**2)
            + G4(hd, psi)
            + G5(log10(f * h / U / St3_peak(hd, psi)), hd, psi)
        )
    with np.errstate(divide="ignore"):
        out["total"] = 10 * log10(sum(10 ** (v / 10) for v in out.values()))
    return out
