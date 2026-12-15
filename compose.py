#!/usr/bin/env python3
"""Build the summary video from the already-rendered E and B videos.

    python compose.py output/uniform_motion_meta.json

No field is recomputed. Only the cheap info strip (trajectory, arrows, |β|(t),
|A|(t), clock) is drawn, and ffmpeg stacks:

        [ E video | B video ]
        [      info       ]

Output: <name>_summary.mp4 next to the inputs.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz import InfoPanel, close_writer, load_scenario, open_writer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", help="<name>_meta.json written by render.py")
    ap.add_argument("--crf", type=int, default=17, help="x264 quality (lower = better)")
    a = ap.parse_args()

    with open(a.meta) as f:
        meta = json.load(f)
    if sorted(meta["fields"]) != ["B", "E"]:
        sys.exit("render.py must have produced both E and B videos (use --fields both)")
    folder = os.path.dirname(os.path.abspath(a.meta))
    name = meta["name"]
    path = {k: os.path.join(folder, f"{name}_{k}.mp4") for k in ("E", "B")}
    info_path = os.path.join(folder, f"{name}_info.mp4")
    out_path = os.path.join(folder, f"{name}_summary.mp4")

    # 1) info strip (cheap: no field computation)
    scenario = load_scenario(meta["scenario"])
    if "xlim" in meta:                       # window used by render.py (e.g. with --square)
        scenario.xlim, scenario.ylim = tuple(meta["xlim"]), tuple(meta["ylim"])
    info = InfoPanel(scenario, meta["height"])
    w = open_writer(info_path, info.size, meta["fps"])
    times = meta["start"] + meta["step"] * np.arange(meta["n_frames"])
    for i, t in enumerate(times):
        info.draw(float(t))
        w.stdin.write(info.frame_rgba())
        if i % 20 == 0:
            print(f"\rinfo strip {i+1}/{len(times)}", end="", flush=True)
    close_writer(w)
    print()

    # 2) stack with ffmpeg: [E | B] over [info]
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-i", path["E"], "-i", path["B"], "-i", info_path,
           "-filter_complex", "[0:v][1:v]hstack=inputs=2[top];[top][2:v]vstack=inputs=2[v]",
           "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
           "-preset", "medium", out_path]
    subprocess.run(cmd, check=True)
    print("Done:", out_path)


if __name__ == "__main__":
    main()
