#!/usr/bin/env python3
"""Compute the fields frame by frame and save them as an MP4 video.

Usage (examples):
    python render.py scenarios/electron_example.py --still 4 9 14       # test images
    python render.py scenarios/electron_example.py --height 540         # quick video
    python render.py scenarios/electron_example.py --height 1080 --grid 700 --fps 30

The computation is spread across all processor cores.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lw import total_field  # noqa: E402

BG = "#0b0e14"
FG = "#c9d1d9"
CMAP_E = LinearSegmentedColormap.from_list(
    "fieldE", ["#0b0e14", "#12203f", "#1d4e89", "#2a9d8f", "#e9c46a", "#fff3d6"])
CMAP_B = LinearSegmentedColormap.from_list(
    "fieldB", ["#59c3ff", "#1f5fa8", "#0b0e14", "#b8431f", "#ff9f43"])
LOGE_MIN, LOGE_MAX = -2.2, 0.8        # fixed range of log10|E| (comparable across frames)
B_LIM, B_LINTHRESH = 1.0, 2e-3

_SCENARIO = None
_POINTS = None


def load_scenario(path):
    spec = importlib.util.spec_from_file_location("user_scenario", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.scenario


def make_grid(scenario, nx):
    width = scenario.xlim[1] - scenario.xlim[0]
    height = scenario.ylim[1] - scenario.ylim[0]
    ny = int(round(nx * height / width))
    xs = np.linspace(*scenario.xlim, nx)
    ys = np.linspace(*scenario.ylim, ny)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X, Y, np.zeros_like(X)], axis=-1)      # plane z = 0
    return xs, ys, pts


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


class FieldFigure:
    def __init__(self, scenario, xs, ys, height_px):
        self.scenario, self.xs, self.ys = scenario, xs, ys
        dpi = height_px / 9.0
        self.fig = plt.figure(figsize=(16, 9), dpi=dpi, facecolor=BG)
        gs = self.fig.add_gridspec(
            3, 2, height_ratios=[8, 1.35, 1.0], left=0.04, right=0.985,
            top=0.89, bottom=0.075, wspace=0.07, hspace=0.42)
        self.axE = self.fig.add_subplot(gs[0, 0])
        self.axB = self.fig.add_subplot(gs[0, 1])
        self.axV = self.fig.add_subplot(gs[1, :])
        self.axF = self.fig.add_subplot(gs[2, :], sharex=self.axV)
        ext = (*scenario.xlim, *scenario.ylim)
        empty = np.zeros((len(ys), len(xs)))
        self.imE = self.axE.imshow(empty, origin="lower", extent=ext, cmap=CMAP_E,
                                   vmin=LOGE_MIN, vmax=LOGE_MAX,
                                   interpolation="bilinear")
        self.imB = self.axB.imshow(empty, origin="lower", extent=ext, cmap=CMAP_B,
                                   norm=SymLogNorm(B_LINTHRESH, vmin=-B_LIM, vmax=B_LIM,
                                                   linscale=0.35, base=10),
                                   interpolation="bilinear")
        for ax, title in ((self.axE, "Electric field  E   (color: log₁₀|E|, field lines)"),
                          (self.axB, "Magnetic field  B_z   (perpendicular to the plane)")):
            ax.set_facecolor(BG)
            ax.set_xlim(scenario.xlim); ax.set_ylim(scenario.ylim); ax.set_aspect("equal")
            ax.set_title(title, color=FG, fontsize=11, pad=6)
            ax.tick_params(colors="#6e7681", labelsize=8)
            for s in ax.spines.values():
                s.set_color("#30363d")
        self.axB.set_yticklabels([])
        self._colorbar(self.axE, self.imE, "log₁₀|E|", [-2, -1, 0])
        self._colorbar(self.axB, self.imB, "B_z", [-1, -0.1, 0, 0.1, 1])

        self.markers = []
        for ax in (self.axE, self.axB):
            glow, = ax.plot([], [], "o", ms=15, color="#ffffff", alpha=0.18, zorder=5)
            dot, = ax.plot([], [], "o", ms=6.5, color="#ffffff", mec="#0b0e14", mew=0.8, zorder=6)
            self.markers += [glow, dot]
        self.streams = None

        # Bottom strips: motion program
        traj = scenario.charges[0].traj
        tt = np.linspace(0, scenario.duration, 1500)
        b, A = traj.profile(tt)
        self.axV.plot(tt, b, color="#e9c46a", lw=1.4)
        self.axF.plot(tt, A, color="#59c3ff", lw=1.4)
        self.axV.set_ylim(0, 1.05); self.axF.set_ylim(0, max(0.1, A.max() * 1.25))
        self.axV.set_ylabel("|β|", color=FG, fontsize=9)
        self.axF.set_ylabel("|A|", color=FG, fontsize=9)
        self.axF.set_xlabel("time  (c = 1)", color=FG, fontsize=9)
        self.axV.set_xlim(0, scenario.duration)
        for ax in (self.axV, self.axF):
            ax.set_facecolor(BG)
            ax.tick_params(colors="#6e7681", labelsize=8)
            for s in ax.spines.values():
                s.set_color("#30363d")
        self.axV.tick_params(labelbottom=False)
        for seg in traj.segments:
            for ax in (self.axV, self.axF):
                ax.axvspan(seg["t0"], seg["t1"], color="#ffffff", alpha=0.035, lw=0)
            self.axV.text((seg["t0"] + seg["t1"]) / 2, 1.0, seg["label"], color="#8b949e",
                          fontsize=7.5, ha="center", va="top")
        self.cursors = [ax.axvline(0, color="#ffffff", lw=1.0, alpha=0.9)
                        for ax in (self.axV, self.axF)]

        self.fig.text(0.04, 0.955, scenario.title, color="#ffffff", fontsize=17,
                      fontweight="bold", va="center")
        self.readout = self.fig.text(0.985, 0.955, "", color=FG, fontsize=12,
                                     ha="right", va="center", family="monospace")
        self.fig.text(0.04, 0.925,
                      "Liénard–Wiechert fields (exact, retarded time) · units c = 1, q/4πε₀ = 1",
                      color="#8b949e", fontsize=9, va="center")

    def _colorbar(self, ax, im, label, ticks):
        cax = ax.inset_axes([0.03, 0.93, 0.28, 0.022])
        cb = self.fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks)
        cb.ax.tick_params(colors=FG, labelsize=7, length=2)
        cb.outline.set_edgecolor("#30363d")
        cax.set_title(label, color=FG, fontsize=7.5, pad=2)

    def draw(self, t, data, n_lines=28):
        Ex, Ey, logE, Bz = data
        traj = self.scenario.charges[0].traj
        xc, beta, _ = traj.state(np.array(t))
        self.imE.set_data(logE)
        self.imB.set_data(Bz)
        for m in self.markers:
            m.set_data([xc[0]], [xc[1]])
        if self.streams is not None:
            for obj in (self.streams.lines, self.streams.arrows):
                try:
                    obj.remove()
                except Exception:
                    pass
        ang = 2 * np.pi * (np.arange(n_lines) + 0.5) / n_lines
        seeds = np.column_stack([xc[0] + 0.6 * np.cos(ang), xc[1] + 0.6 * np.sin(ang)])
        self.streams = self.axE.streamplot(
            self.xs, self.ys, Ex, Ey, color="#f4f1e8", linewidth=0.55, density=8,
            arrowstyle="-", start_points=seeds, maxlength=40, zorder=3)
        self.streams.lines.set_alpha(0.55)
        for c in self.cursors:
            c.set_xdata([t, t])
        b = np.linalg.norm(beta)
        self.readout.set_text(f"t = {t:6.2f}    |β| = {b:5.3f}    γ = {1/np.sqrt(1-b*b):5.3f}")

    def frame_rgba(self):
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--output", default="output/video.mp4")
    ap.add_argument("--height", type=int, default=720, help="video height in px (width = 16/9)")
    ap.add_argument("--grid", type=int, default=320, help="number of grid points along x")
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
    xs, ys, pts = make_grid(scenario, a.grid)
    fig = FieldFigure(scenario, xs, ys, a.height)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)

    if a.still:
        _init(scenario, pts)
        for t in a.still:
            fig.draw(t, compute(t))
            path = os.path.splitext(a.output)[0] + f"_t{t:g}.png"
            fig.fig.savefig(path, dpi=a.height / 9.0, facecolor=BG)
            print("saved", path)
        return

    end = scenario.duration if a.end is None else a.end
    times = np.arange(a.start, end, a.speed / a.fps)
    _init(scenario, pts)
    fig.draw(times[0], compute(times[0]))              # sets the canvas size
    W, H = fig.fig.canvas.get_width_height()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", a.output]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with Pool(a.processes, initializer=_init, initargs=(scenario, pts)) as pool:
        for k, data in enumerate(pool.imap(compute, times, chunksize=1)):
            fig.draw(times[k], data)
            ff.stdin.write(fig.frame_rgba())
            if k % 10 == 0:
                elapsed = time.time() - t0
                left = elapsed / (k + 1) * (len(times) - k - 1)
                print(f"\rframe {k+1}/{len(times)}  ~{left/60:4.1f} min left", end="", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"\nDone: {a.output}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
