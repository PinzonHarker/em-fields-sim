"""One electron at rest, then under a force along +x and then -x to stop.

Model: A = d(γβ)/dt = 0.35 (constant). Starting from rest, γβ = 0.35·t grows then decreases to rest. Because the force is parallel to the motion,
A is also the constant *proper* acceleration (hyperbolic motion), while the
ordinary acceleration dβ/dt = A/γ³ fades as the charge gets closer to c.

Units: c = 1 (light travels 1 length unit per time unit).
"""
from lw import Charge, Scenario, Trajectory

traj = Trajectory(x0=(-8.0, 0.0, 0.0), beta0=(0.0, 0.0, 0.0))
traj.rest(0.5)                                                       # 0–0.5   static Coulomb field
traj.force((0.35, 0.0, 0.0), 9.0, "constant force along +x")        # 0.5-9.5  accelerates, β → 0.5
traj.brake(9.0)                                                 # 9.5-18.5  accelerates, β → 0
traj.rest(6)                                                         # 18.5-20  static Coulomb field  

electron = Charge(-1.0, traj)            # q = -1 in model units

scenario = Scenario(
    charges=[electron],
    xlim=(-14.0, 14.0),
    ylim=(-7.875, 7.875),                # 16:9 window
    duration=24.5,
    title="Electron under constant force (never exceeds c)",
)
