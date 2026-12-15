"""One charge in uniform straight-line motion (β = 0.8 along +x).

The electric field is the Lorentz-contracted Coulomb field, and 
the magnetic field circles the line of motion.
Units: c = 1 (light travels 1 length unit per time unit).
"""
from lw import Charge, Scenario, Trajectory

traj = Trajectory(x0=(-6.0, 0.0, 0.0), beta0=(0.8, 0.0, 0.0))
traj.coast(14.0, "constant velocity β = 0.8")

electron = Charge(-1.0, traj)            # q = -1 in model units

scenario = Scenario(
    charges=[electron],
    xlim=(-8.0, 8.0),
    ylim=(-6.0, 6.0),
    duration=14.0,
    title="Charge in uniform motion (β = 0.8)",
)
