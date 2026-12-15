# em-fields-sim

Electric and magnetic fields of point charges on arbitrary trajectories, computed
with the exact **Liénard–Wiechert** solution (retarded time). Units: $c = 1$ and $q/(4πε₀) = 1$ (an electron is q = −1).
The core works with 3D vectors; the current renderer shows the $z = 0$ plane.

## Install (once)

    conda install numpy matplotlib ffmpeg      # or: pip install -r requirements.txt

## Workflow: fields once, summary for free

    # 1) Verify the physics (7 tests, ~1 s)
    python tests/test_physics.py               # or: pytest tests/

    # 2) Quick stills at specific times
    python render.py scenarios/uniform_motion.py --still 3 8 12 --height 540 --grid 300

    # 3) Render the fields: ONE pass writes two videos (E and B)
    python render.py scenarios/uniform_motion.py --height 720 --grid 400 --fps 30
    #    -> output/uniform_motion/uniform_motion_E.mp4, ..._B.mp4, ..._meta.json  (one subfolder per scenario)

    # 4) Summary video from those two videos (no field is recomputed, takes seconds)
    python compose.py output/uniform_motion/uniform_motion_meta.json
    #    -> output/uniform_motion/uniform_motion_summary.mp4   [ E | B ] over [ trajectory, arrows, |β|(t), |A|(t) ]

`render.py` computes the retarded-time solution once per frame and feeds both panels, so
E and B cost a single pass. `compose.py` only draws the cheap info strip and stacks the
videos with ffmpeg. The computation uses all CPU cores (`--processes N` to limit them). With numba installed
(`pip install numba`) the compiled backend is used by default (`--backend numpy` to force the
pure NumPy one); it also traces the field lines with the exact field instead of the interpolated grid.

## Defining the motion

Edit a file in `scenarios/` (or copy one):

    traj = Trajectory(x0=(-3, 0, 0))
    traj.rest(2.0)                          # stay still
    traj.force((0.4, 0, 0), 3.0)            # accelerate toward +x for 3
    traj.coast(3.0)                         # constant velocity
    traj.force((0, 0.35, 0), 2.0)           # lateral force (bends the path)
    traj.brake(3.0)                         # brake to exact rest
    traj.rest(4.0)

`force(A, duration)` uses A = d(γβ)/dt; at low speeds A is the acceleration, and
|β| never reaches 1. There is also `change_velocity(beta_final, duration)`, and
`Trajectory(x0, beta0)` starts the charge already moving (uniform motion).

Included scenarios: `uniform_motion.py` (β = 0.8 straight line) and
`electron_example.py` (rest → accelerate → coast → turn → brake → rest).

## Layout

    lw/trajectory.py    piecewise trajectory, exact closed-form position
    lw/fields.py        retarded time + E and B fields (superposition of charges)
    lw/scenario.py      charges + visualization window
    viz.py              light theme, field panels, own RK4 field lines, info strip
    render.py           fields → E.mp4 and B.mp4 (one pass)
    compose.py          E.mp4 + B.mp4 + info strip → summary.mp4 (ffmpeg)
    tests/              checks against Coulomb, Heaviside, Gauss and Larmor

## Planned

- Several charges in one scenario (the fields already superpose).
- 3D grid and arbitrary slicing planes.
- Faster kernel (Numba / GPU) once profiling says the field solve dominates.
- Manim output.
- Charge–charge interaction (Lorentz force from retarded fields).
