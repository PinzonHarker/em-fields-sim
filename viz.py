"""Shared visualization helpers: light theme, field panels, info panel, ffmpeg writer.

Three kinds of frames are produced, all with the same time sampling:
  * FieldPanel(kind="E")  electric field  (log|E| map + field lines)
  * FieldPanel(kind="B")  magnetic field  (B_z map)
  * InfoPanel             trajectory map, velocity/acceleration arrows, |β|(t), |A|(t)
The panels are written as separate videos; the summary video is assembled from
them with ffmpeg (see compose.py), so the fields are never recomputed.
"""
import importlib.util
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm  # noqa: E402

from lw.seeding import flux_seed_angles, is_axial  # noqa: E402

DPI = 100
BG = "#ffffff"
FG = "#1f2328"
MUTED = "#656d76"
GRID = "#d8dee4"
CMAP_E = LinearSegmentedColormap.from_list(
    "fieldE", ["#ffffff", "#e6f0fa", "#abcfe9", "#5b9fd1", "#2166ac", "#0b2a5b"])
CMAP_B = LinearSegmentedColormap.from_list(          # pure-white centre, blue (−) / red (+)
    "fieldB", ["#053061", "#2166ac", "#67a9cf", "#d1e5f0", "#ffffff",
               "#fddbc7", "#ef8a62", "#b2182b", "#67001f"])
LOGE_MIN, LOGE_MAX = -2.2, 0.8                       # fixed log10|E| range (comparable frames)
B_LIM, B_LINTHRESH = 1.0, 2e-3
LIN_VMAX = 0.15                                      # default linear colour limit (|field| units)
V_ARROW, A_ARROW = 3.0, 6.0                          # arrow lengths per unit β and β̇ (map units)


# ----------------------------------------------------------------------
# Scenario and grid helpers
# ----------------------------------------------------------------------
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


def panel_geometry(scenario, height):
    """Pixel size of one field panel and its axes margins (all even sizes)."""
    H = int(height) // 2 * 2
    left, right, bottom, top = 0.075 * H, 0.02 * H, 0.07 * H, 0.11 * H
    ax_h = H - bottom - top
    aspect = (scenario.xlim[1] - scenario.xlim[0]) / (scenario.ylim[1] - scenario.ylim[0])
    W = int(round(left + ax_h * aspect + right))
    W += W % 2
    return W, H, dict(left=left, right=right, bottom=bottom, top=top)


def _new_figure(W, H):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    w, h = fig.canvas.get_width_height()
    assert (w, h) == (W, H), f"canvas {w}x{h} != requested {W}x{H}"
    return fig


def _style_axes(ax, s):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=8 * s, length=3 * s)
    for sp in ax.spines.values():
        sp.set_color(GRID)


# ----------------------------------------------------------------------
# Field lines (own RK4 integrator on the gridded field)
# ----------------------------------------------------------------------
def _bilinear(F, xs, ys, x, y):
    """Bilinear interpolation of F (Ny, Nx) at points (x, y)."""
    fx = (x - xs[0]) / (xs[1] - xs[0])
    fy = (y - ys[0]) / (ys[1] - ys[0])
    ix = np.clip(np.floor(fx).astype(int), 0, len(xs) - 2)
    iy = np.clip(np.floor(fy).astype(int), 0, len(ys) - 2)
    tx, ty = fx - ix, fy - iy
    return (F[iy, ix] * (1 - tx) * (1 - ty) + F[iy, ix + 1] * tx * (1 - ty)
            + F[iy + 1, ix] * (1 - tx) * ty + F[iy + 1, ix + 1] * tx * ty)


def field_lines(Ex, Ey, xs, ys, center, n_lines=28, r0=0.45, h=0.06, max_steps=700,
                angles=None):
    """Field lines of E (in the plane) that start on a small ring around `center`
    and are followed outward with RK4 until they leave the window.

    Seeds are equally spaced in angle unless `angles` is given. The lines are exact lines of the in-plane
    field; their spacing is only a visual aid (the colour map carries |E|).
    """
    ang = 2 * np.pi * (np.arange(n_lines) + 0.5) / n_lines if angles is None else angles
    rhat = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    p = np.asarray(center)[None, :2] + r0 * rhat
    e0 = np.stack([_bilinear(Ex, xs, ys, p[:, 0], p[:, 1]),
                   _bilinear(Ey, xs, ys, p[:, 0], p[:, 1])], axis=-1)
    sign = np.where(np.sum(e0 * rhat, axis=-1) >= 0, 1.0, -1.0)     # follow outward

    def direction(q):
        ex = _bilinear(Ex, xs, ys, q[:, 0], q[:, 1])
        ey = _bilinear(Ey, xs, ys, q[:, 0], q[:, 1])
        m = np.hypot(ex, ey) + 1e-30
        return sign[:, None] * np.stack([ex, ey], axis=-1) / m[:, None]

    alive = np.ones(n_lines, bool)
    path = [p.copy()]
    for _ in range(max_steps):
        k1 = direction(p)
        k2 = direction(p + 0.5 * h * k1)
        k3 = direction(p + 0.5 * h * k2)
        k4 = direction(p + h * k3)
        pn = p + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        alive &= ((pn[:, 0] >= xs[0]) & (pn[:, 0] <= xs[-1])
                  & (pn[:, 1] >= ys[0]) & (pn[:, 1] <= ys[-1]))
        if not alive.any():
            break
        p = np.where(alive[:, None], pn, p)
        path.append(np.where(alive[:, None], p, np.nan))
    path = np.array(path)                                            # (steps, n, 2)
    lines = []
    for i in range(n_lines):
        pts = path[:, i, :]
        pts = pts[~np.isnan(pts[:, 0])]
        if len(pts) > 1:
            lines.append(pts)
    return lines


# ----------------------------------------------------------------------
# ffmpeg
# ----------------------------------------------------------------------
def open_writer(path, size, fps, crf=18):
    W, H = size
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def close_writer(proc):
    proc.stdin.close()
    proc.wait()


# ----------------------------------------------------------------------
# Field panel (E or B)
# ----------------------------------------------------------------------
class FieldPanel:
    def __init__(self, scenario, xs, ys, kind, height, n_lines=28, line_fn=None, show_lines=True,
                 e_mode="magnitude", scale="linear", vmax=LIN_VMAX, seeding="flux"):
        assert kind in ("E", "B") and e_mode in ("magnitude", "signed")
        assert scale in ("linear", "log")
        self.scale, self.vmax = scale, vmax
        self.seeding = seeding
        self.axial = seeding == "flux" and is_axial(scenario.charges, scenario.duration)
        lin = scale == "linear"
        self.signed_E = (kind == "E" and e_mode == "signed")   # show E_psi with sign
        self.show_lines = show_lines            # draw E field lines (E panel only)
        self.scenario, self.xs, self.ys, self.kind, self.n_lines = scenario, xs, ys, kind, n_lines
        self.line_fn = line_fn      # optional: line_fn(t, center) -> list of (n,2) arrays (exact lines)
        W, H, m = panel_geometry(scenario, height)
        self.size = (W, H)
        s = H / 720.0
        self.s = s
        self.fig = _new_figure(W, H)
        self.ax = self.fig.add_axes([m["left"] / W, m["bottom"] / H,
                                     (W - m["left"] - m["right"]) / W,
                                     (H - m["bottom"] - m["top"]) / H])
        ext = (*scenario.xlim, *scenario.ylim)
        empty = np.zeros((len(ys), len(xs)))
        def signed_norm():
            if lin:
                return Normalize(vmin=-vmax, vmax=vmax)
            return SymLogNorm(B_LINTHRESH, vmin=-B_LIM, vmax=B_LIM, linscale=0.35, base=10)

        signed_ticks = [-vmax, -vmax / 2, 0, vmax / 2, vmax] if lin else [-1, -0.1, 0, 0.1, 1]
        tag = "linear" if lin else "symlog"
        if self.signed_E:
            self.im = self.ax.imshow(empty, origin="lower", extent=ext, cmap=CMAP_B,
                                     norm=signed_norm(), interpolation="bilinear")
            title = "Electric field  E (signed)"
            sub = f"color: E_ψ ({tag}), azimuthal component around the charge" + (
                "   ·   lines: field lines" if show_lines else "")
            ticks, label = signed_ticks, "E_ψ"
        elif kind == "E":
            if lin:
                self.im = self.ax.imshow(empty, origin="lower", extent=ext, cmap=CMAP_E,
                                         vmin=0.0, vmax=vmax, interpolation="bilinear")
                title, sub = "Electric field  E", ("color: |E| (linear)   ·   lines: field lines"
                                                  if show_lines else "color: |E| (linear)")
                ticks, label = [0, vmax / 2, vmax], "|E|"
            else:
                self.im = self.ax.imshow(empty, origin="lower", extent=ext, cmap=CMAP_E,
                                         vmin=LOGE_MIN, vmax=LOGE_MAX, interpolation="bilinear")
                title, sub = "Electric field  E", ("color: log₁₀|E|   ·   lines: field lines"
                                                  if show_lines else "color: log₁₀|E|")
                ticks, label = [-2, -1, 0], "log₁₀|E|"
        else:
            self.im = self.ax.imshow(empty, origin="lower", extent=ext, cmap=CMAP_B,
                                     norm=signed_norm(), interpolation="bilinear")
            title, sub = "Magnetic field  B", f"color: B_z ({tag}, perpendicular to the plane)"
            ticks, label = signed_ticks, "B_z"
        _style_axes(self.ax, s)
        self.ax.set_xlim(scenario.xlim); self.ax.set_ylim(scenario.ylim)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x", color=MUTED, fontsize=9 * s, labelpad=1)
        self.ax.set_ylabel("y", color=MUTED, fontsize=9 * s, labelpad=1)

        cax = self.ax.inset_axes([0.03, 0.925, 0.30, 0.024])
        cb = self.fig.colorbar(self.im, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks)
        if lin:
            cb.ax.xaxis.set_major_formatter(lambda x, _: f"{x:.3g}")
        cb.ax.tick_params(colors=FG, labelsize=7.5 * s, length=2)
        cb.outline.set_edgecolor(GRID)
        cax.set_title(label, color=FG, fontsize=8 * s, pad=2)

        x0 = m["left"] / W
        self.fig.text(x0, 1 - 0.035 * s * 720 / H, title, color=FG, fontsize=17 * s,
                      fontweight="bold", va="center")
        self.fig.text(x0, 1 - 0.080 * s * 720 / H, sub, color=MUTED, fontsize=9.5 * s, va="center")
        self.clock = self.fig.text(1 - m["right"] / W, 1 - 0.035 * s * 720 / H, "", color=FG,
                                   fontsize=12 * s, ha="right", va="center", family="monospace")

        self.glow, = self.ax.plot([], [], "o", ms=17 * s, color="#000000", alpha=0.12, zorder=5)
        self.dot, = self.ax.plot([], [], "o", ms=7.5 * s, color="#111111", mec="#ffffff",
                                 mew=1.4 * s, zorder=6)
        self.lines = LineCollection([], colors=FG, linewidths=0.8 * s, alpha=0.6, zorder=3)
        if kind == "E" and show_lines:
            self.ax.add_collection(self.lines)

    def draw(self, t, data):
        Ex, Ey, logE, Bz, Epsi, Emag = data
        traj = self.scenario.charges[0].traj
        xc, _, _ = traj.state(np.array(t))
        self.glow.set_data([xc[0]], [xc[1]])
        self.dot.set_data([xc[0]], [xc[1]])
        self.clock.set_text(f"t = {t:6.2f}")
        if self.kind == "B":
            self.im.set_data(Bz)
            return
        self.im.set_data(Epsi if self.signed_E else (Emag if self.scale == "linear" else logE))
        if not self.show_lines:
            return
        if self.line_fn is not None:
            self.lines.set_segments(self.line_fn(t, xc[:2], self.axial))
        else:
            ang = None
            if self.axial:
                efn = lambda P: np.stack([_bilinear(Ex, self.xs, self.ys, P[:, 0], P[:, 1]),  # noqa: E731
                                          _bilinear(Ey, self.xs, self.ys, P[:, 0], P[:, 1])], -1)
                ang = flux_seed_angles(efn, xc[:2], 0.45, self.n_lines)
            self.lines.set_segments(field_lines(Ex, Ey, self.xs, self.ys, xc, self.n_lines,
                                                angles=ang))

    def frame_rgba(self):
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba()


# ----------------------------------------------------------------------
# Info panel: trajectory, arrows, |β|(t) and |A|(t)
# ----------------------------------------------------------------------
class InfoPanel:
    def __init__(self, scenario, panel_height):
        Wp, Hp, _ = panel_geometry(scenario, panel_height)
        W, H = 2 * Wp, (Hp // 2) // 2 * 2
        self.size = (W, H)
        s = Hp / 720.0
        self.scenario = scenario
        self.fig = _new_figure(W, H)

        def rect(l, b, w, h):
            return [l * s / W, b * s / H, w * s / W, h * s / H]

        Hs = H / s
        aspect = (scenario.xlim[1] - scenario.xlim[0]) / (scenario.ylim[1] - scenario.ylim[0])
        map_h = Hs - 78 - 34
        map_w = map_h * aspect
        traj = scenario.charges[0].traj
        self.traj = traj

        # --- trajectory map (same window and scale as the field panels)
        self.axM = self.fig.add_axes(rect(48, 34, map_w, map_h))
        _style_axes(self.axM, s)
        self.axM.set_xlim(scenario.xlim); self.axM.set_ylim(scenario.ylim)
        self.axM.set_aspect("equal")
        self.axM.grid(color=GRID, lw=0.5 * s)
        self.axM.set_title("Trajectory (same scale as the panels)", color=FG,
                           fontsize=9 * s, loc="left", pad=3)
        self.tt = np.linspace(0, scenario.duration, 2000)
        path = traj.state(self.tt)[0][:, :2]
        self.path = path
        self.axM.plot(path[:, 0], path[:, 1], color=GRID, lw=2.2 * s, zorder=1)
        self.progress, = self.axM.plot([], [], color="#0969da", lw=2.2 * s, zorder=2)
        self.axM.plot([path[0, 0]], [path[0, 1]], "o", ms=5 * s, mfc="#ffffff", mec=MUTED,
                      zorder=3)
        self.dot, = self.axM.plot([], [], "o", ms=8 * s, color="#111111", mec="#ffffff",
                                  mew=1.2 * s, zorder=6)
        qk = dict(angles="xy", scale_units="xy", zorder=5, width=0.012, headwidth=4, headlength=5)
        self.qv = self.axM.quiver([0], [0], [0], [0], scale=1 / V_ARROW, color="#bf8700", **qk)
        self.qa = self.axM.quiver([0], [0], [0], [0], scale=1 / A_ARROW, color="#cf222e", **qk)
        self.axM.text(0.02, 0.04, "→ velocity β (×3)", color="#bf8700", fontsize=7.5 * s,
                      transform=self.axM.transAxes)
        self.axM.text(0.02, 0.11, "→ acceleration dβ/dt (×6)", color="#cf222e",
                      fontsize=7.5 * s, transform=self.axM.transAxes)

        # --- |β|(t) and |A|(t) strips
        left = 48 + map_w + 90
        width = W / s - left - 30
        self.axV = self.fig.add_axes(rect(left, 178, width, 100))
        self.axF = self.fig.add_axes(rect(left, 58, width, 100), sharex=self.axV)
        b, A = traj.profile(self.tt)
        self.axV.plot(self.tt, b, color="#bf8700", lw=1.6 * s)
        self.axF.plot(self.tt, A, color="#0969da", lw=1.6 * s)
        self.axV.set_ylim(0, 1.05)
        self.axF.set_ylim(0, max(0.1, A.max() * 1.3))
        self.axV.set_xlim(0, scenario.duration)
        self.axV.set_ylabel("|β|", color=FG, fontsize=9 * s)
        self.axF.set_ylabel("|A|", color=FG, fontsize=9 * s)
        self.axF.set_xlabel("time  (c = 1)", color=FG, fontsize=9 * s, labelpad=1)
        for ax in (self.axV, self.axF):
            _style_axes(ax, s)
        self.axV.tick_params(labelbottom=False)
        merged = []                           # consecutive segments with the same label -> one band
        for seg in traj.segments:
            if merged and merged[-1]["label"] == seg["label"] and abs(merged[-1]["t1"] - seg["t0"]) < 1e-9:
                merged[-1]["t1"] = seg["t1"]
            else:
                merged.append(dict(t0=seg["t0"], t1=seg["t1"], label=seg["label"]))
        for seg in merged:
            for ax in (self.axV, self.axF):
                ax.axvspan(seg["t0"], seg["t1"], color="#000000", alpha=0.045, lw=0)
            self.axV.text((seg["t0"] + seg["t1"]) / 2, 1.02, seg["label"], color=MUTED,
                          fontsize=7.5 * s, ha="center", va="top")
        self.cursors = [ax.axvline(0, color=FG, lw=1.0 * s) for ax in (self.axV, self.axF)]

        # --- title and readout
        self.fig.text(48 * s / W, 1 - 18 * s / H, scenario.title, color=FG, fontsize=16 * s,
                      fontweight="bold", va="center")
        self.fig.text(48 * s / W, 1 - 40 * s / H,
                      "Liénard–Wiechert fields (exact, retarded time) · units c = 1, q/4πε₀ = 1",
                      color=MUTED, fontsize=9 * s, va="center")
        self.readout = self.fig.text(1 - 30 * s / W, 1 - 22 * s / H, "", color=FG, fontsize=13 * s,
                                     ha="right", va="center", family="monospace")

    def draw(self, t):
        x, beta, bdot = self.traj.state(np.array(t))
        k = int(np.searchsorted(self.tt, t))
        self.progress.set_data(self.path[:k, 0], self.path[:k, 1])
        self.dot.set_data([x[0]], [x[1]])
        self.qv.set_offsets([[x[0], x[1]]]); self.qv.set_UVC([beta[0]], [beta[1]])
        self.qa.set_offsets([[x[0], x[1]]]); self.qa.set_UVC([bdot[0]], [bdot[1]])
        for c in self.cursors:
            c.set_xdata([t, t])
        b = float(np.linalg.norm(beta))
        self.readout.set_text(f"t = {t:6.2f}    |β| = {b:5.3f}    γ = {1/np.sqrt(1-b*b):5.3f}")

    def frame_rgba(self):
        self.fig.canvas.draw()
        return self.fig.canvas.buffer_rgba()
