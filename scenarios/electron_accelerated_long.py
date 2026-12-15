"""One electron at rest, then under a constant force along +x for a long time.

Built from electron_accelerated.py, with a longer run and a wider window.

Model: A = d(γβ)/dt = 0.35 (constant). Starting from rest, γβ = 0.35·t grows
without limit, but β = γβ / sqrt(1 + (γβ)²) always stays below 1, so the charge
approaches c and never exceeds it. Because the force is parallel to the motion,
A is also the constant *proper* acceleration (hyperbolic motion), while the
ordinary acceleration dβ/dt = A/γ³ fades as the charge gets closer to c.

Units: c = 1 (light travels 1 length unit per time unit).
"""
from lw import Charge, Scenario, Trajectory

traj = Trajectory(x0=(-8.0, 0.0, 0.0), beta0=(0.0, 0.0, 0.0))
traj.rest(2.0)                                                       # 0–2   static Coulomb field
traj.force((0.35, 0.0, 0.0), 18.0, "constant force along +x")        # 2–20  accelerates, β → 1

electron = Charge(-1.0, traj)            # q = -1 in model units

scenario = Scenario(
    charges=[electron],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),                # 16:9 window
    duration=20.0,
    title="Electron under constant force (never exceeds c)",
)
