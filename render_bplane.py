"""Magnetic field lines in the plane perpendicular to the motion.

For a charge moving along the x axis, B is azimuthal around that axis: its lines are
closed circles around it. In the plane z = 0 of render.py they cross the plane (only B_z),
so they are shown here in a plane x = x0, perpendicular to the motion, where they are
whole loops.

Colour: B_phi, the azimuthal component (signed; red = counter-clockwise seen from +x).
Lines:  B field lines traced in 3D with the exact field (lw.fast.FastEngine.trace3d),
        seeded along the +y direction with equal magnetic flux per line, so their
        density is proportional to |B|. Each line is integrated until it closes; the
        closure error is reported.

Examples:
    python render_bplane.py scenarios/electron_antenna.py --still 20 --x0 0 --vmax 0.03
    python render_bplane.py scenarios/electron_antenna.py --x0 0 --vmax 0.03 --height 720
    python render_bplane.py scenarios/electron_moving.py --follow --vmax 0.15
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from matplotlib.colors import Normalize, SymLogNorm

import viz
from lw.fast import FastEngine
from lw.seeding import is_axial
from viz import (BG, CMAP_B, FG, MUTED, B_LINTHRESH, close_writer, load_scenario,
                 open_writer)

_G = {}


def plane_x(t):
    """x position of the plane at time t."""
    if _G["follow"]:
        return float(_G["sc"].charges[0].traj.state(np.array(t))[0][0])
    return _G["x0"]


def equal_flux_radii(eng, t, x0, yc, zc, rmin, rmax, flux, max_lines, n=3000):
    """Radii of the loops: equal magnetic flux |B_phi| dρ between consecutive lines."""
    rho = np.linspace(rmin, rmax, n)
    P = np.stack([np.full(n, x0), yc + rho, np.full(n, zc)], -1)
    _, B = eng.fields(P, t)
    bphi = B[:, 2]                                   # on the +y ray, phi_hat = +z
    F = np.concatenate([[0.0], np.cumsum(0.5 * (np.abs(bphi[1:]) + np.abs(bphi[:-1]))
                                         * np.diff(rho))])
    k = np.arange(int(F[-1] / flux + 0.5))
    targets = (k + 0.5) * flux
    targets = targets[targets < F[-1]]
    if len(targets) > max_lines:
        _G["capped"] = True
    targets = targets[:max_lines]
    radii = np.interp(targets, F, rho)
    # no loop where B vanishes (a direction is undefined there)
    bmax = np.abs(bphi).max()
    keep = np.abs(np.interp(radii, rho, bphi)) > 1e-6 * max(bmax, 1e-300)
    return radii[keep]


def compute(t):
    sc, eng = _G["sc"], _G["eng"]
    x0 = plane_x(t)
    yc, zc = _G["yc"], _G["zc"]
    U, V = _G["U"], _G["V"]
    P = np.stack([np.full(U.shape, x0), U, V], -1)
    _, B = eng.fields(P, t)
    du, dv = U - yc, V - zc
    rr = np.maximum(np.hypot(du, dv), 1e-9)
    bphi = (-dv * B[..., 1] + du * B[..., 2]) / rr           # azimuthal component around the axis
    loops, gaps = [], []
    if _G["lines"]:
        L = _G["ext"]
        radii = equal_flux_radii(eng, t, x0, yc, zc, _G["rmin"], np.sqrt(2) * L,
                                 _G["flux"], _G["max_lines"])
        for r in radii:
            h = float(np.clip(0.03 * r, 0.01, 0.3))
            line, info = eng.trace3d([[x0, yc + r, zc]], t, "B", h=h,
                                     max_length=2.5 * np.pi * r)
            if len(line[0]) < 3:
                continue
            loops.append(line[0][:, 1:3])
            gaps.append(info[0, 1] if info[0, 0] else np.inf)
    return bphi.astype(np.float32), loops, np.array(gaps)


class PlanePanel:
    def __init__(self, height, scale, vmax):
        W = H = height
        s = H / 720.0
        self.s, self.size = s, (W, H)
        self.fig = viz._new_figure(W, H)
        m = dict(left=62 * s, right=24 * s, top=86 * s, bottom=48 * s)
        side = min(W - m["left"] - m["right"], H - m["top"] - m["bottom"])
        self.ax = self.fig.add_axes([m["left"] / W, m["bottom"] / H, side / W, side / H])
        L, yc, zc = _G["ext"], _G["yc"], _G["zc"]
        ext = (yc - L, yc + L, zc - L, zc + L)
        norm = (Normalize(-vmax, vmax) if scale == "linear"
                else SymLogNorm(B_LINTHRESH, vmin=-1, vmax=1, linscale=0.35, base=10))
        self.im = self.ax.imshow(np.zeros(_G["U"].shape), origin="lower", extent=ext,
                                 cmap=CMAP_B, norm=norm, interpolation="bilinear")
        viz._style_axes(self.ax, s)
        self.ax.set_xlim(ext[:2]); self.ax.set_ylim(ext[2:]); self.ax.set_aspect("equal")
        self.ax.set_xlabel("y", color=MUTED, fontsize=9 * s, labelpad=1)
        self.ax.set_ylabel("z", color=MUTED, fontsize=9 * s, labelpad=1)
        cax = self.ax.inset_axes([0.03, 0.925, 0.30, 0.024])
        cb = self.fig.colorbar(self.im, cax=cax, orientation="horizontal")
        cb.set_ticks([-vmax, 0, vmax] if scale == "linear" else [-1, -0.1, 0, 0.1, 1])
        cb.ax.xaxis.set_major_formatter(lambda x, _: f"{x:.3g}")
        cb.ax.tick_params(colors=FG, labelsize=7.5 * s, length=2)
        cb.outline.set_edgecolor(viz.GRID)
        cax.set_title("B_φ", color=FG, fontsize=8 * s, pad=2)
        x0 = m["left"] / W
        self.fig.text(x0, 1 - 0.035 * s * 720 / H, "Magnetic field  B",
                      color=FG, fontsize=15 * s, fontweight="bold", va="center")
        self.fig.text(x0, 1 - 0.080 * s * 720 / H,
                      f"plane x = const, perpendicular to the motion   ·   color: B_φ ({scale})   ·   lines: closed B loops, equal flux",
                      color=MUTED, fontsize=9 * s, va="center")
        self.clock = self.fig.text(1 - m["right"] / W, 1 - 0.035 * s * 720 / H, "", color=FG,
                                   fontsize=11 * s, ha="right", va="center", family="monospace")
        self.axis_mark, = self.ax.plot([yc], [zc], "+", ms=9 * s, mew=1.2 * s, color=FG, zorder=6)
        self.dot, = self.ax.plot([], [], "o", ms=7.5 * s, color="#111111", mec="#ffffff",
                                 mew=1.4 * s, zorder=7)
        from matplotlib.collections import LineCollection
        self.lines = LineCollection([], colors=FG, linewidths=0.8 * s, alpha=0.7, zorder=4)
        self.ax.add_collection(self.lines)
        self.arrows = []

    def draw(self, t, data):
        bphi, loops, _ = data
        x0 = plane_x(t)
        xc = _G["sc"].charges[0].traj.state(np.array(t))[0]
        self.im.set_data(bphi)
        self.lines.set_segments(loops)
        for a in self.arrows:
            a.remove()
        self.arrows = []
        s = self.s
        last_r = -np.inf
        for lp in loops:                         # arrowheads at 45°, not too crowded
            if len(lp) < 4:
                continue
            r = np.hypot(lp[0, 0] - _G["yc"], lp[0, 1] - _G["zc"])
            if r - last_r < 0.05 * _G["ext"]:
                continue
            last_r = r
            ang = np.arctan2(lp[:, 1] - _G["zc"], lp[:, 0] - _G["yc"])
            i = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - np.pi / 4))))))
            i = min(i, len(lp) - 2)
            self.arrows.append(self.ax.annotate(
                "", xy=lp[i + 1], xytext=lp[i], zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=FG, lw=0.8 * s,
                                mutation_scale=9 * s, shrinkA=0, shrinkB=0)))
        near = abs(xc[0] - x0) < 0.25
        self.dot.set_data(([xc[1]], [xc[2]]) if near else ([], []))
        self.clock.set_text(f"t = {t:6.2f}   x_plane = {x0:5.2f}")

    def rgba(self):
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba()


def _init(args):
    sc = load_scenario(args.scenario)
    if not is_axial(sc.charges, sc.duration):
        raise SystemExit("render_bplane.py needs motion along the x axis (B loops around it).")
    xc0 = sc.charges[0].traj.state(np.array(0.0))[0]
    L = args.extent or max(abs(sc.ylim[0] - xc0[1]), abs(sc.ylim[1] - xc0[1]),
                           0.5 * (sc.xlim[1] - sc.xlim[0]))
    n = args.grid
    g = np.linspace(-L, L, n)
    U, V = np.meshgrid(xc0[1] + g, xc0[2] + g)
    _G.update(sc=sc, eng=FastEngine(sc.charges), follow=args.follow, x0=args.x0,
              yc=float(xc0[1]), zc=float(xc0[2]), ext=L, U=U, V=V, lines=args.lines,
              rmin=args.rmin, flux=args.flux_per_line or args.vmax * L / 16.0,
              max_lines=args.max_lines)
    _G["panel"] = PlanePanel(args.height, args.scale, args.vmax)


def frame(t):
    data = compute(t)
    _G["panel"].draw(t, data)
    gaps = data[2]
    return bytes(_G["panel"].rgba()), (float(gaps.max()) if len(gaps) else 0.0), len(gaps)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--x0", type=float, default=0.0, help="x of the plane (default 0)")
    ap.add_argument("--follow", action="store_true", help="plane moves with the charge")
    ap.add_argument("--extent", type=float, default=None, help="half width of the view")
    ap.add_argument("--grid", type=int, default=300)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--scale", choices=["linear", "log"], default="linear")
    ap.add_argument("--vmax", type=float, default=0.15)
    ap.add_argument("--lines", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--flux-per-line", type=float, default=None,
                    help="magnetic flux per drawn line (default vmax*extent/16, fixed in time)")
    ap.add_argument("--max-lines", type=int, default=60)
    ap.add_argument("--rmin", type=float, default=0.6, help="no loops inside this radius")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--still", type=float, nargs="+")
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    ap.add_argument("--name", default=None)
    ap.add_argument("--output-dir", default="output")
    a = ap.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.scenario))[0]
    out_dir = os.path.join(a.output_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    tag = "follow" if a.follow else f"x{a.x0:g}"
    _init(a)

    if a.still:
        for t in a.still:
            data = compute(t)
            _G["panel"].draw(t, data)
            path = os.path.join(out_dir, f"{name}_Bplane_{tag}_t{t:g}.png")
            _G["panel"].fig.savefig(path, dpi=100, facecolor=BG)
            g = data[2]
            if _G.get("capped"):
                print("  note: --max-lines reached; raise --flux-per-line or --rmin")
            print(f"saved {path}   loops: {len(g)}, all closed: {bool(np.all(np.isfinite(g)))},"
                  f" max closure error: {g.max() if len(g) else 0:.1e}")
        return

    end = _G["sc"].duration if a.end is None else a.end
    times = np.arange(a.start, end, a.speed / a.fps)
    path = os.path.join(out_dir, f"{name}_Bplane_{tag}.mp4")
    w = open_writer(path, _G["panel"].size, a.fps)
    worst, t0 = 0.0, time.time()
    with Pool(a.processes, initializer=_init, initargs=(a,)) as pool:
        for i, (buf, gmax, _) in enumerate(pool.imap(frame, times, chunksize=1)):
            w.stdin.write(buf)
            worst = max(worst, gmax)
            if i % 10 == 0:
                left = (time.time() - t0) / (i + 1) * (len(times) - i - 1)
                print(f"\rframe {i+1}/{len(times)}  ~{left/60:4.1f} min left", end="", flush=True)
    close_writer(w)
    print(f"\nsaved {path}   worst closure error of any loop: {worst:.1e}")
    with open(os.path.join(out_dir, f"{name}_Bplane_{tag}_meta.json"), "w") as f:
        json.dump(dict(scenario=os.path.abspath(a.scenario), x0=a.x0, follow=a.follow,
                       fps=a.fps, speed=a.speed, n_frames=len(times),
                       worst_closure_error=worst), f, indent=1)


if __name__ == "__main__":
    main()
