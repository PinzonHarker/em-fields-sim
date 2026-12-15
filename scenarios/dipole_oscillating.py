"""Oscillating electric dipole made of two charges (+1 and -1).

Both charges lie on, and move along, the same horizontal line (the dipole axis x), which is
what Hecht (Optics, sec. 3.4.3) describes: "two charges, one plus and one minus, vibrating to
and fro along a straight line". They move in opposition (both outwards, then both inwards),
about x = +/-D0/2, so the separation is d(t) = D0 + 2 a cos(w t) and the dipole moment
(pointing from - to +) is p(t) = d(t), in units q = 1:

    static part      p0 = D0              -> static dipole field (no B)
    oscillating part 2 a cos(w t)         -> dipole radiation (E and B waves)

    D0 = 0 (default): pure oscillating dipole, p(t) = 2 a cos(w t) changes sign (Hecht's
        Fig. 3.32): the two charges pass through each other twice per period (their fields
        cancel outside; only the points right on the charges are singular).
    D0 > 0 (e.g. 0.6): the dipole never reverses; a static dipole field is added.

    a = 0.05 (amplitude of each charge), lambda = 3 (c = 1) -> beta_max ~ 0.10

The radiated field is that of a short dipole with moment amplitude p1 = 2a:
    |E_psi| = |B_z| = p1 w^2 sin(psi) / R      (psi from the dipole axis x)

Suggested renders (charge 0 is the positive one: its lines end on the negative charge):
    python render.py scenarios/dipole_oscillating.py --height 720 --grid 400 --square --seeding angle   (best with D0 > 0)
    python render.py scenarios/dipole_oscillating.py --height 720 --grid 400 --square --no-lines \
           --e-mode signed --vmax 0.03
"""
import numpy as np

from lw import Charge, Scenario, Trajectory

WAVELENGTH = 3.0
OMEGA = 2 * np.pi / WAVELENGTH
AMPLITUDE = 0.05            # of each charge
D0 = 0.0                    # equilibrium separation (0: pure oscillating dipole)
PERIODS = 8.0


def _charge(q, x_center, s):
    # s = +1 / -1: the + / - charge starts at its outer turning point (moves inwards first)
    tr = Trajectory(x0=(x_center + s * AMPLITUDE, 0.0, 0.0))
    tr.rest(0.5)
    tr.restoring(k=OMEGA ** 2, center=(x_center, 0.0, 0.0),
                 duration=PERIODS * 2 * np.pi / OMEGA, label="restoring force")
    return Charge(q, tr)


plus = _charge(+1.0, +D0 / 2, +1)
minus = _charge(-1.0, -D0 / 2, -1)

scenario = Scenario(
    charges=[plus, minus],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),
    duration=plus.traj.t_end,
    title="Oscillating electric dipole: +q and -q",
)
