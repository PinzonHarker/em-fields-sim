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
The computation is spread across all processor cores.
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


def compute(t):
    """Fields on the plane at time t (runs in each worker process)."""
    E, B = total_field(_SCENARIO.charges, _POINTS, t)
    Emag = np.linalg.norm(E, axis=-1)
    return (E[..., 0].astype(np.float32), E[..., 1].astype(np.float32),
            np.log10(np.maximum(Emag, 1e-9)).astype(np.float32),
            B[..., 2].astype(np.float32))


def _init(scenario, pts):
    global _SCENARIO, _POINTS
    _SCENARIO, _POINTS = scenario, pts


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
    ap.add_argument("--still", type=float, nargs="+",
                    help="only save PNG images at these simulation times")
    a = ap.parse_args()

    scenario = load_scenario(a.scenario)
    name = a.name or os.path.splitext(os.path.basename(a.scenario))[0]
    out_dir = os.path.join(a.output_dir, name)           # one subfolder per scenario
    os.makedirs(out_dir, exist_ok=True)
    kinds = ["E", "B"] if a.fields == "both" else [a.fields]
    xs, ys, pts = make_grid(scenario, a.grid)
    panels = {k: FieldPanel(scenario, xs, ys, k, a.height) for k in kinds}
    _init(scenario, pts)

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
    with Pool(a.processes, initializer=_init, initargs=(scenario, pts)) as pool:
        for i, data in enumerate(pool.imap(compute, times, chunksize=1)):
            for k, p in panels.items():
                p.draw(times[i], data)
                writers[k].stdin.write(p.frame_rgba())
            if i % 10 == 0:
                el = time.time() - t0
                left = el / (i + 1) * (len(times) - i - 1)
                print(f"\rframe {i+1}/{len(times)}  ~{left/60:4.1f} min left", end="", flush=True)
    for w in writers.values():
        close_writer(w)

    meta = dict(name=name, scenario=os.path.abspath(a.scenario), height=a.height, fps=a.fps,
                start=a.start, step=step, n_frames=len(times), fields=kinds,
                panel_size=list(size))
    meta_path = os.path.join(out_dir, f"{name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min: "
          + ", ".join(f"{name}_{k}.mp4" for k in kinds) + f", {os.path.basename(meta_path)}")


if __name__ == "__main__":
    main()
