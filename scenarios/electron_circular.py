"""Electron in uniform circular motion, classical regime (beta = 0.1).

Radius 0.1 and angular speed w = 1  ->  speed beta = w * radius = 0.1 c, period T = 2 pi / w = 6.28
(also the wavelength of the radiation, lambda = 2 pi c / w = 6.28, in units c = 1), gamma = 1.005,
centripetal acceleration a = beta w = 0.1. The orbit is much smaller than the wavelength
(radius / lambda = 0.016), as in the antenna scenario: the charge radiates like two perpendicular
dipoles in quadrature.

What to expect (non-relativistic):
  * in the orbit plane the radiated field is a plain sinusoidal spiral, with the SAME amplitude
    in every direction (no beaming): |E_psi| = |B_z| ~ a / R, times a small Doppler correction
    1 + O(beta) (+24 % at beta = 0.1, +2.5 % at beta = 0.01; it tends to 1 as beta -> 0);
  * radiated power P = (2/3) q^2 gamma^4 a^2 (= Larmor (2/3) q^2 a^2 up to gamma^4 = 1.02),
    emitted mostly along the z axis (circularly polarised).

The charge starts at rest at (0.1, 0), and its angular speed grows smoothly for 4 time units
(smoothstep) until the motion is uniform, so there is no abrupt start.
For the relativistic case (beta = 0.7, searchlight spiral) see electron_circular_relativistic.py.

    python render.py scenarios/electron_circular.py --height 720 --grid 400 --square --no-lines \
           --e-mode signed --vmax 0.02
"""
from lw import Charge, Scenario, Trajectory

RADIUS = 0.1
OMEGA = 1.0              # beta = RADIUS * OMEGA = 0.1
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
    title="Electron in uniform circular motion (beta = 0.1)",
)
