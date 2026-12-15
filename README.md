# em-fields-sim

Electric and magnetic fields of point charges on arbitrary trajectories, computed
with the exact **Liénard–Wiechert** solution (retarded time), not a Maxwell grid
solver. Units: c = 1 and q/(4πε₀) = 1 (an electron is q = −1).
The core works with 3D vectors; the current renderer shows the z = 0 plane.

## Install (once)

    conda install numpy matplotlib ffmpeg      # or: pip install -r requirements.txt

## Usage

    # 1) Verify the physics (7 tests, ~1 s)
    python tests/test_physics.py               # or: pytest tests/

    # 2) Quick stills at specific times
    python render.py scenarios/electron_example.py --still 4 9 14 --height 720 --grid 480

    # 3) Quick test video
    python render.py scenarios/electron_example.py --height 540 --grid 260 --fps 20 --speed 2

    # 4) Final video
    python render.py scenarios/electron_example.py --height 1080 --grid 720 --fps 30

Videos go to `output/`. The computation uses all CPU cores (`--processes N` to limit them).

## Defining the motion

Edit `scenarios/electron_example.py` (or copy it):

    traj = Trajectory(x0=(-3, 0, 0))
    traj.rest(2.0)                          # stay still
    traj.force((0.4, 0, 0), 3.0)            # accelerate toward +x for 3
    traj.coast(3.0)                         # constant velocity
    traj.force((0, 0.35, 0), 2.0)           # lateral force (bends the path)
    traj.brake(3.0)                         # brake to exact rest
    traj.rest(4.0)

`force(A, duration)` uses A = d(γβ)/dt; at low speeds A is the acceleration, and
|β| never reaches 1. There is also `change_velocity(beta_final, duration)`.

## Layout

    lw/trajectory.py    piecewise trajectory, exact closed-form position
    lw/fields.py        retarded time + E and B fields (superposition of charges)
    lw/scenario.py      charges + visualization window
    render.py           fields → frames → MP4 (ffmpeg)
    tests/              checks against Coulomb, Heaviside, Gauss and Larmor

## Planned

- Several charges in one scenario (the fields already superpose).
- 3D grid and arbitrary slicing planes.
- Own field-line integrator (RK4 on the exact field) instead of `streamplot`.
- Manim output.
- Charge–charge interaction (Lorentz force from retarded fields).
