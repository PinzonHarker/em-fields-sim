"""One electron: rest -> accelerate -> constant velocity -> turn -> brake -> rest.

Units: c = 1 (light travels 1 length unit per time unit).
Force vectors A = d(γβ)/dt are (Ax, Ay, Az); in 2D use Az = 0.
At low speeds A equals the acceleration.
"""
from lw import Charge, Scenario, Trajectory

traj = Trajectory(x0=(-3.0, 0.0, 0.0))
traj.rest(2.0)                                       # 0–2    static
traj.force((0.40, 0.0, 0.0), 3.0, "accelerate +x")   # 2–5    accelerate toward +x
traj.coast(3.0)                                      # 5–8    constant velocity
traj.force((0.0, 0.35, 0.0), 2.0, "turn +y")         # 8–10   lateral force
traj.coast(2.0)                                      # 10–12  constant velocity
traj.brake(3.0)                                      # 12–15  brake to rest
traj.rest(4.0)                                       # 15–19  static again

electron = Charge(-1.0, traj)                        # q = -1 in model units

scenario = Scenario(
    charges=[electron],
    xlim=(-9.0, 13.0),
    ylim=(-6.2, 6.2),
    duration=traj.t_end + 8.0,                       # let the radiation leave
    title="Electron: electric and magnetic fields",
)
