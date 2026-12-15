#!/usr/bin/env python3
"""Compute the fields once and save the electric and magnetic fields as two separate videos.

Usage (examples):
    python render.py scenarios/uniform_motion.py --still 3 8 12          # PNG test images
    python render.py scenarios/uniform_motion.py --height 360 --grid 240  # quick videos
    python render.py scenarios/uniform_motion.py --height 720 --grid 480 --fps 30

Outputs go to its own subfolder, <output-dir>/<name>/ (default output/<name>/):
    <name>_E.mp4      electric field panel
    <name>_B.mp4      magnetic field panel
    <name>_meta.json  time sampling, used by compose.py to build the summary video

Then:  python compose.py output/<name>/<name>_meta.json     (no field recomputation)

The retarded-time solve is shared by E and B, so both videos cost one pass.
Each worker process computes AND draws its frames; the main process only feeds ffmpeg,
so everything is spread across all processor cores.

Useful options:
    --no-lines   omit the electric field lines (also ~30 % faster)
    --e-mode signed   E panel shows the signed component E_psi (red/blue) instead of |E|
    --square     square window (y range = x range); the 1:1 scale of the axes is always kept
    --still t..  PNG images at those times only (no video, no other frame is computed)

Backends (--backend):
    numba  (default if numba is installed) compiled field solver + field lines traced
           with the exact field at every RK4 stage (no grid interpolation, less jitter)
    numpy  pure NumPy; lines are traced on the interpolated grid
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lw import total_field  # noqa: E402
from viz import (BG, FieldPanel, close_writer, load_scenario, make_grid,  # noqa: E402
                 open_writer)

_SCENARIO = None
_POINTS = None
_ENGINE = None          # FastEngine when the numba backend is used
_PANELS = None          # per-process matplotlib panels
_XS = _YS = None
_LINES = True         # draw E field lines
_EMODE = "magnitude"   # E panel: "magnitude" (|E|) or "signed" (E_psi)
_SEEDING = "flux"     # field-line seeding: "flux" (equal flux per line) or "angle"
_SCALE = "linear"      # colour scale: "linear" or "log" (log10|E| / symlog)
_VMAX = 0.15          # linear colour limit


def compute(t):
    """Fields on the plane at time t (runs in each worker process)."""
    if _ENGINE is not None:
        E, B = _ENGINE.fields(_POINTS, t)
    else:
        E, B = total_field(_SCENARIO.charges, _POINTS, t)
    Emag = np.linalg.norm(E, axis=-1)
    # signed azimuthal component of E around the charge: E_psi = E . (z_hat x r_hat)
    # (for a radiating charge this is the transverse part of the wave; Coulomb's radial
    # part does not contribute)
    xc = _SCENARIO.charges[0].traj.state(np.array(t))[0]
    dx, dy = _POINTS[..., 0] - xc[0], _POINTS[..., 1] - xc[1]
    Epsi = (-dy * E[..., 0] + dx * E[..., 1]) / np.maximum(np.hypot(dx, dy), 1e-9)
    return (E[..., 0].astype(np.float32), E[..., 1].astype(np.float32),
            np.log10(np.maximum(Emag, 1e-9)).astype(np.float32),
            B[..., 2].astype(np.float32), Epsi.astype(np.float32), Emag.astype(np.float32))


def _make_panels(kinds, height):
    line_fn = None
    if _ENGINE is not None and _LINES:
        sc = _SCENARIO
        def line_fn(t, c, axial):
            ang = None
            if axial:
                from lw.seeding import flux_seed_angles
                ang = flux_seed_angles(lambda P: _ENGINE.plane_field(P, t), c, 0.45, 28)
            return _ENGINE.field_lines(t, c, sc.xlim, sc.ylim, angles=ang)
    return {k: FieldPanel(_SCENARIO, _XS, _YS, k, height, line_fn=line_fn, show_lines=_LINES,
                           e_mode=_EMODE, scale=_SCALE, vmax=_VMAX, seeding=_SEEDING) for k in kinds}


def _init(scenario, pts, xs, ys, backend, kinds, height, lines=True, e_mode="magnitude",
          scale="linear", vmax=0.15, seeding="flux"):
    global _SCENARIO, _POINTS, _ENGINE, _PANELS, _XS, _YS, _LINES, _EMODE, _SCALE, _VMAX, _SEEDING
    _SCENARIO, _POINTS, _XS, _YS, _LINES, _EMODE = scenario, pts, xs, ys, lines, e_mode
    _SCALE, _VMAX, _SEEDING = scale, vmax, seeding
    if backend == "numba":
        from lw.fast import FastEngine
        _ENGINE = FastEngine(scenario.charges)
    _PANELS = _make_panels(kinds, height)


def render_frame(t):
    """Compute and draw one frame; returns the RGBA bytes of each panel."""
    data = compute(t)
    out = {}
    for k, p in _PANELS.items():
        p.draw(t, data)
        out[k] = bytes(p.frame_rgba())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--name", default=None, help="output prefix (default: scenario file name)")
    ap.add_argument("--output-dir", default="output",
                    help="parent folder; files go to <output-dir>/<name>/")
    ap.add_argument("--fields", choices=["E", "B", "both"], default="both")
    ap.add_argument("--height", type=int, default=720, help="height in px of each field panel")
    ap.add_argument("--grid", type=int, default=360, help="number of grid points along x")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="simulation time units per second of video")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    ap.add_argument("--backend", choices=["numba", "numpy"], default=None,
                    help="field solver (default: numba if installed, else numpy)")
    ap.add_argument("--lines", action=argparse.BooleanOptionalAction, default=True,
                    help="draw the electric field lines (--no-lines to omit them; also faster)")
    ap.add_argument("--e-mode", choices=["magnitude", "signed"], default="magnitude",
                    help="E panel: magnitude = |E| (always positive); "
                         "signed = azimuthal component E_psi, red/blue like B (shows the wave oscillating)")
    ap.add_argument("--scale", choices=["linear", "log"], default="linear",
                    help="colour scale of E (magnitude and signed) and B: linear (default) or "
                         "logarithmic (log10|E|, symmetric-log for signed fields)")
    ap.add_argument("--seeding", choices=["flux", "angle"], default="flux",
                    help="field-line seeding: flux = equal electric flux per line (lines crowd "
                         "towards the perpendicular when the charge moves and the undisturbed "
                         "outer field stays fixed; needs motion along x); angle = uniform in angle")
    ap.add_argument("--vmax", type=float, default=0.15,
                    help="linear scale only: field value at full colour (|E| or +-E_psi, B_z); "
                         "lower it to see weak far-field waves, raise it to see the near field")
    ap.add_argument("--square", action="store_true",
                    help="make the window square: y range = x range (same centre in y)")
    ap.add_argument("--still", type=float, nargs="+",
                    help="only save PNG images at these simulation times")
    a = ap.parse_args()

    scenario = load_scenario(a.scenario)
    if a.square:
        yc = 0.5 * (scenario.ylim[0] + scenario.ylim[1])
        half = 0.5 * (scenario.xlim[1] - scenario.xlim[0])
        scenario.ylim = (yc - half, yc + half)
    name = a.name or os.path.splitext(os.path.basename(a.scenario))[0]
    out_dir = os.path.join(a.output_dir, name)           # one subfolder per scenario
    os.makedirs(out_dir, exist_ok=True)
    kinds = ["E", "B"] if a.fields == "both" else [a.fields]
    xs, ys, pts = make_grid(scenario, a.grid)
    backend = a.backend
    if backend is None:
        try:
            import numba  # noqa: F401
            backend = "numba"
        except ImportError:
            backend = "numpy"
            print("numba not found: using the (slower) numpy backend")
    print(f"backend: {backend}")
    _init(scenario, pts, xs, ys, backend, kinds, a.height, a.lines, a.e_mode, a.scale, a.vmax, a.seeding)
    panels = _PANELS

    if a.still:
        for t in a.still:
            data = compute(t)
            for k, p in panels.items():
                p.draw(t, data)
                path = os.path.join(out_dir, f"{name}_{k}_t{t:g}.png")
                p.fig.savefig(path, dpi=100, facecolor=BG)
                print("saved", path)
        return

    end = scenario.duration if a.end is None else a.end
    step = a.speed / a.fps
    times = np.arange(a.start, end, step)
    size = next(iter(panels.values())).size
    writers = {k: open_writer(os.path.join(out_dir, f"{name}_{k}.mp4"), size, a.fps)
               for k in kinds}
    t0 = time.time()
    with Pool(a.processes, initializer=_init,
              initargs=(scenario, pts, xs, ys, backend, kinds, a.height, a.lines, a.e_mode, a.scale, a.vmax, a.seeding)) as pool:
        for i, frames in enumerate(pool.imap(render_frame, times, chunksize=1)):
            for k in kinds:
                writers[k].stdin.write(frames[k])
            if i % 10 == 0:
                el = time.time() - t0
                left = el / (i + 1) * (len(times) - i - 1)
                print(f"\rframe {i+1}/{len(times)}  ~{left/60:4.1f} min left", end="", flush=True)
    for w in writers.values():
        close_writer(w)

    meta = dict(name=name, scenario=os.path.abspath(a.scenario), height=a.height, fps=a.fps,
                xlim=list(scenario.xlim), ylim=list(scenario.ylim), lines=a.lines, e_mode=a.e_mode, scale=a.scale, vmax=a.vmax, seeding=a.seeding,
                start=a.start, step=step, n_frames=len(times), fields=kinds,
                panel_size=list(size))
    meta_path = os.path.join(out_dir, f"{name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min: "
          + ", ".join(f"{name}_{k}.mp4" for k in kinds) + f", {os.path.basename(meta_path)}")


if __name__ == "__main__":
    main()
