"""Electron oscillating along x under a restoring force (dipole radiation).

The electron starts at rest, displaced from the centre, and is pulled back by a
force proportional to the displacement: A = d(γβ)/dt = -k (x - x_centre), k = ω².
Units: c = 1, lengths in units of c·T.

Design choices (so the waves are easy to see):
    ω = π/2         -> small-amplitude period 4; the relativistic period is ~4.16 (4 % longer),
                       so the wavelength is λ ≈ 4.2 (about 6-7 wavelengths across the window)
    amplitude 0.30  -> peak speed ≈ 0.44 c (well below c, mildly relativistic)
    6.4 periods     -> a train of ~6 wavelengths leaves the charge

What to look for:
    * E: closed loops of field lines pinch off and travel outward (the radiation).
    * B: alternating blue/red rings; they are strongest at ±y (perpendicular to the
      oscillation) and vanish along the x axis: a dipole radiates nothing along its axis.
"""
import numpy as np

from lw import Charge, Scenario, Trajectory

OMEGA = np.pi / 2          # angular frequency (rad per time unit)
AMPLITUDE = 0.30           # displacement from the centre
PERIODS = 6.4

traj = Trajectory(x0=(AMPLITUDE, 0.0, 0.0))             # at rest, at the turning point
traj.rest(0.5)                                          # 0-0.5: static Coulomb field
traj.restoring(k=OMEGA ** 2, center=(0.0, 0.0, 0.0),
               duration=PERIODS * 2 * np.pi / OMEGA,    # 25.6
               label="restoring force")

electron = Charge(-1.0, traj)

scenario = Scenario(
    charges=[electron],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),
    duration=traj.t_end,
    title="Oscillating electron: restoring force and dipole radiation",
)
