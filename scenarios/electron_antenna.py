"""Electron oscillating like the charges in a small dipole antenna (Hertzian dipole).

Same machinery as electron_oscillating.py; only the parameters change:
a small, almost non-relativistic oscillation, with the amplitude much smaller than
the wavelength (a / λ ≈ 0.017), which is the regime of a short dipole antenna.

    λ = 3           (ω = 2π/λ, in units where c = 1)
    amplitude 0.05  -> peak speed β = aω ≈ 0.10 c
    8 periods       -> 24 time units of oscillation

In this regime the radiated field follows the textbook dipole formulas:
    |E_ψ| = |B_z| = a ω² sin ψ / R      (ψ measured from the oscillation axis x)
(checked against the exact fields to <1 %). Real antennas have the electrons
oscillating against fixed positive ions: the radiation is the same, the extra static
charge only adds a static Coulomb field.

Suggested render:
    python render.py scenarios/electron_antenna.py --height 720 --grid 400 --no-lines --square --e-mode signed
"""
import numpy as np

from lw import Charge, Scenario, Trajectory

WAVELENGTH = 3.0
OMEGA = 2 * np.pi / WAVELENGTH
AMPLITUDE = 0.05
PERIODS = 8.0

traj = Trajectory(x0=(AMPLITUDE, 0.0, 0.0))             # at rest at the turning point
traj.rest(0.5)
traj.restoring(k=OMEGA ** 2, center=(0.0, 0.0, 0.0),
               duration=PERIODS * 2 * np.pi / OMEGA,
               label="restoring force")

electron = Charge(-1.0, traj)

scenario = Scenario(
    charges=[electron],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),
    duration=traj.t_end,
    title="Short dipole antenna: oscillating electron",
)
