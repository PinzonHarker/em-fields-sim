"""RELATIVISTIC electron in uniform circular motion (a "synchrotron" in 2D), for comparison
with electron_circular.py (classical, beta = 0.1).

Radius 0.8 and speed beta = 0.7 c  ->  angular speed w = beta / radius = 0.875, period
T = 2 pi / w = 7.2 (also the wavelength of the radiation, lambda = 2 pi c / w = 7.2, in units
c = 1), gamma = 1.40, centripetal force A = gamma beta w = 0.86.

The charge starts at rest at (0.8, 0), and its angular speed grows smoothly for 4 time units
(smoothstep) until the motion is uniform, so there is no abrupt start. Afterwards the field
pattern is a rigid spiral that rotates with the charge (helical symmetry), and the radiated
power is the relativistic Larmor value  P = (2/3) q^2 gamma^4 a^2  with a = beta w.

    python render.py scenarios/electron_circular_relativistic.py --height 720 --grid 400 --square --no-lines \
           --e-mode signed --vmax 0.08
    python render.py scenarios/electron_circular_relativistic.py --height 720 --grid 400 --square --vmax 0.08
"""
from lw import Charge, Scenario, Trajectory

RADIUS = 0.8
OMEGA = 0.875            # beta = RADIUS * OMEGA = 0.7
RAMP = 4.0               # smooth spin-up time
T_CIRCLE = 28.0

traj = Trajectory(x0=(RADIUS, 0.0, 0.0))        # at rest on the circle
traj.rest(0.5)
traj.circular(RADIUS, OMEGA, T_CIRCLE, center=(0.0, 0.0, 0.0), ramp=RAMP)

scenario = Scenario(
    charges=[Charge(-1.0, traj)],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),
    duration=traj.t_end,
    title="Electron in uniform circular motion (beta = 0.7)",
)
